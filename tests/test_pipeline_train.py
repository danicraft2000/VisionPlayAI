"""Gerador de vídeo com modelos minúsculos aleatórios, treino com retomada e o teste completo."""
import json
import os

import numpy as np
import pytest

from conftest import needs_ffmpeg

torch = pytest.importorskip("torch")

from visionengine import pipeline as P  # noqa: E402
from visionengine.config import load_config  # noqa: E402
from visionengine.models import build_dit, build_text_encoder, build_vae  # noqa: E402
from visionengine.tokenizer import BPETokenizer  # noqa: E402

SHOTS = [{"prompt": "telejornal: apresentador no estúdio", "genre": "telejornal", "seconds": 1.0},
         {"prompt": "esportes: campo de futebol", "genre": "esportes", "seconds": 2.5}]  # 8 + 20 quadros a 8 qps


@pytest.fixture(scope="module")
def pipe():
    torch.manual_seed(0)
    m = load_config("train/smoke_cpu.yaml")["model"]
    tok = BPETokenizer.train(["telejornal apresentador estúdio", "esportes campo futebol bola"] * 4, vocab_size=300,
                             min_freq=1)
    vae = build_vae(m["vae"])
    text = build_text_encoder(m["text"], tok.vocab_size)
    dit = build_dit(m["dit"], in_ch=vae.z_ch, text_dim=int(m["text"]["dim"]))
    for p_ in dit.parameters():  # tira o zero do adaLN-Zero para a saída depender do texto e do contexto
        p_.data.add_(0.02 * torch.randn_like(p_))
    for mod in (vae, text, dit):
        mod.eval().requires_grad_(False)
    conf = {"data": {"size": [64, 32], "fps": 8, "frames": 9}, "text": m["text"]}
    return P.VisionPipeline(vae, text, dit, tok, conf, device=torch.device("cpu"))


class FakeWriter:
    last = None

    def __init__(self, path, size, fps, out_size=None, quiet=True, fps_out=None):
        self.frames, self.size, self.out_size, self.fps_out = [], size, out_size, fps_out
        FakeWriter.last = self

    def write(self, frame):
        self.frames.append(frame.copy())

    def close(self):
        pass


@pytest.fixture
def fake_io(monkeypatch):
    thumbs = []
    monkeypatch.setattr(P, "VideoWriter", FakeWriter)
    monkeypatch.setattr(P, "write_image", lambda frame, path, size=None: thumbs.append(frame.copy()) or path)
    FakeWriter.last = None
    return thumbs


def test_frames_progress_and_thumbnail(pipe, fake_io):
    calls = []
    r = pipe.generate_shots(SHOTS, out="x.mp4", steps=2, method="euler", quiet=True,
                            progress_cb=lambda d, t: calls.append((d, t)))
    frames = FakeWriter.last.frames
    assert r["frames"] == len(frames) == 28 and r["seconds"] == 3.5 and r["shots"] == 2
    assert frames[0].shape == (32, 64, 3) and frames[0].dtype == np.uint8
    assert calls[-1] == (28, 28) and all(a <= b for (a, _), (b, _) in zip(calls, calls[1:]))
    assert np.array_equal(fake_io[0], frames[8])  # miniatura: 1º quadro do 2º plano (depois da abertura)


def test_same_seed_same_video(pipe, fake_io):
    def run(seed):
        pipe.generate_shots(SHOTS, out="x.mp4", steps=2, method="euler", seed=seed, quiet=True)
        return np.stack(FakeWriter.last.frames)
    a, b, c = run(5), run(5), run(6)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_long_shot_uses_windows_with_context(pipe, fake_io, monkeypatch):
    seen = []
    real = P.sample

    def spy(model_fn, shape, cond, uncond, cfg, device, generator=None, context=None, ctx_mask=None):
        seen.append(None if ctx_mask is None else int(ctx_mask.sum()))
        return real(model_fn, shape, cond, uncond, cfg, device, generator=generator, context=context, ctx_mask=ctx_mask)
    monkeypatch.setattr(P, "sample", spy)
    r = pipe.generate_shots([SHOTS[1]], out=None, steps=1, method="euler", quiet=True, context=2)
    # 20 quadros = 6 quadros latentes; janela de 3: a 1ª sem contexto, depois +1 latente novo por janela
    assert r["frames"] == 20 and seen == [None, 2, 2, 2]
    seen.clear()
    pipe.generate_shots(SHOTS, out=None, steps=1, method="euler", quiet=True, context=2)
    assert seen == [None, None, 2, 2, 2]  # o 2º plano começa com corte seco (sem contexto do 1º)


def test_single_clip_default_length_and_size_rules(pipe, fake_io):
    r = pipe.generate("telejornal: estúdio", genre="telejornal", steps=1, method="euler", quiet=True)
    assert r["frames"] == 9 and r["mp4"] is None
    with pytest.raises(ValueError, match="múltiplos de 16"):
        pipe.generate_shots(SHOTS, size=(72, 32), steps=1, quiet=True)


@needs_ffmpeg
def test_real_mp4_hls_and_upscale(pipe, tmp_path):
    from visionengine.media import probe
    out = str(tmp_path / "ep" / "video.mp4")
    r = pipe.generate_shots(SHOTS, out=out, steps=1, method="euler", quiet=True, out_size=(128, 64), hls=True,
                            hls_dir=str(tmp_path / "ep"))
    info = probe(out)
    assert (info["width"], info["height"]) == (128, 64) and abs(info["duration"] - 3.5) < 0.2
    assert r["hls"].endswith("index.m3u8") and os.path.exists(r["hls"]) and os.path.getsize(r["thumb"]) > 0


@pytest.mark.slow
def test_train_resume_lora_and_load(tmp_path):
    from visionengine.channel import package
    from visionengine.safetensors_io import load_file
    from visionengine.train.train_dit import train_dit
    from visionengine.train.train_vae import train_vae

    cfg = load_config("train/smoke_cpu.yaml", ["data.synthetic_n=16", "train.calib_batches=1", "train.log_every=1"])
    vae_dir = train_vae(cfg, str(tmp_path / "vae"), max_steps=3, quiet=True)
    first = load_file(os.path.join(vae_dir, "vae.safetensors"))
    train_vae(cfg, vae_dir, resume=True, max_steps=5, quiet=True)  # continua do passo 3
    steps = [json.loads(line)["step"] for line in open(os.path.join(vae_dir, "log.jsonl"))]
    assert steps == [1, 2, 3, 4, 5]  # sem buraco nem repetição na retomada
    assert torch.load(os.path.join(vae_dir, "trainer_state.pt"), weights_only=False)["step"] == 5
    second = load_file(os.path.join(vae_dir, "vae.safetensors"))
    assert any(not torch.equal(first[k], second[k]) for k in first)

    dit_dir = train_dit(cfg, str(tmp_path / "dit"), vae_dir=vae_dir, max_steps=2, quiet=True)
    conf = json.load(open(os.path.join(dit_dir, "config.json")))
    assert conf["format"] == "visionengine.model/1"
    for name in ("tokenizer.json", "vae.safetensors", "text_encoder.safetensors", "dit.safetensors"):
        assert os.path.exists(os.path.join(dit_dir, name))

    pkg = package.from_dict(package.example())
    lora_dir = train_dit(cfg, str(tmp_path / "canal"), channel_pkg=pkg, base_dir=dit_dir, max_steps=2, quiet=True)
    lconf = json.load(open(os.path.join(lora_dir, "config.json")))
    assert lconf["lora"]["rank"] == 4 and os.path.isabs(lconf["base"])
    assert os.path.getsize(os.path.join(lora_dir, "lora.safetensors")) < os.path.getsize(os.path.join(dit_dir, "dit.safetensors"))
    lp = P.VisionPipeline.from_checkpoint(lora_dir, device="cpu")
    assert lp.default_channel > 0 and lp.channel_id("horizonte") == lp.default_channel
    r = lp.generate("telejornal: Jornal da Serra", genre="telejornal", seconds=1.0, steps=1, method="euler", quiet=True)
    assert r["frames"] == 8 and r["channel"] == lp.default_channel


@pytest.mark.slow
@needs_ffmpeg
def test_smoke_end_to_end(tmp_path):
    from visionengine.smoke import run_smoke
    res = run_smoke(str(tmp_path / "smoke"))
    w = res["worker"]
    assert len(w["gerados"]) == 1 and w["spots"] == ["s-cafe"] and w["creditos"]["registro_integro"]
    st = json.load(open(tmp_path / "smoke" / "out" / "horizonte" / "state.json", encoding="utf-8"))
    eid = w["gerados"][0]
    hls = tmp_path / "smoke" / "out" / "horizonte" / st["episodes"][eid]["hls"]
    assert hls.exists() and "#EXTM3U" in hls.read_text()
