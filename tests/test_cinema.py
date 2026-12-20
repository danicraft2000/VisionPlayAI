"""Receita cinema: licenças das fontes, cortes de cena, legendas, leitura por cena e treino em etapas."""
import json
import os
import subprocess

import numpy as np
import pytest

from conftest import needs_ffmpeg
from visionengine.data import fontes, prep
from visionengine.data.manifest import merge_manifests


# ---------- fontes ----------
def test_license_parsing():
    url = fontes.license_from_url
    assert url("http://creativecommons.org/licenses/by/3.0/") == (True, "cc-by")
    assert url("https://creativecommons.org/licenses/by-sa/4.0/") == (True, "cc-by-sa")
    assert url("http://creativecommons.org/publicdomain/zero/1.0/") == (True, "cc0")
    assert url("http://creativecommons.org/licenses/publicdomain/") == (True, "public-domain")
    for bad in ("http://creativecommons.org/licenses/by-nc/3.0/", "https://creativecommons.org/licenses/by-nd/4.0/",
                "https://creativecommons.org/licenses/by-nc-sa/2.0/", "", "https://example.com/termos"):
        assert url(bad)[0] is False, bad
    name = fontes.license_from_name
    assert name("CC BY-SA 4.0") == (True, "cc-by-sa")
    assert name("CC BY 3.0") == (True, "cc-by")
    assert name("CC0") == (True, "cc0")
    assert name("Public domain") == (True, "public-domain")
    for bad in ("CC BY-NC-SA 4.0", "CC BY-ND 2.0", "GFDL", ""):
        assert name(bad)[0] is False, bad


def test_pick_archive_file_prefers_360p_h264_and_skips_extras():
    files = [{"name": "filme.mp4", "format": "h.264", "height": "1080", "size": "900000000"},
             {"name": "filme_512kb.mp4", "format": "512Kb MPEG4", "height": "240", "size": "50000000"},
             {"name": "filme.ogv", "format": "Ogg Video", "height": "360", "size": "80000000"},
             {"name": "filme_trailer.mp4", "format": "h.264", "height": "360", "size": "1000"},
             {"name": "filme.jpg", "format": "JPEG", "height": "360", "size": "10"}]
    assert fontes.pick_archive_file(files)["name"] == "filme.ogv"
    files.append({"name": "filme_360.mp4", "format": "h.264", "height": "360", "size": "70000000"})
    assert fontes.pick_archive_file(files)["name"] == "filme_360.mp4"
    assert fontes.pick_archive_file([{"name": "making-of.mp4", "format": "h.264", "height": "360"}]) is None


def test_user_agent_contact_is_opt_in(monkeypatch):
    monkeypatch.delenv("VISIONENGINE_CONTACT", raising=False)
    assert fontes.user_agent() == fontes.UA and "@" not in fontes.UA
    monkeypatch.setenv("VISIONENGINE_CONTACT", "https://meu-site.exemplo")
    assert fontes.user_agent().endswith("; https://meu-site.exemplo)")


# ---------- cenas e legendas ----------
def _feats(n, **cols):
    f = np.zeros((n, 10), np.float32)
    f[:, prep.F_Y], f[:, prep.F_STD], f[:, prep.F_SAT] = 0.4, 0.2, 0.3
    f[:, prep.F_DIFF], f[:, prep.F_RES] = 0.01, 0.03
    for k, v in cols.items():
        f[:, getattr(prep, k)] = v
    return f


def test_find_cuts_and_scenes_respect_cuts_and_black_frames():
    f = _feats(120)
    f[30, prep.F_DIFF] = f[70, prep.F_DIFF] = 0.3           # dois cortes secos
    f[100:110, prep.F_Y], f[100:110, prep.F_DARK], f[100:110, prep.F_STD] = 0.01, 0.99, 0.005  # tela preta
    assert list(np.where(prep.find_cuts(f))[0]) == [30, 70]
    an = {"afps": 6.0, "duration": 20.0, "feats": f.tolist()}
    scs = prep.scenes(an)
    assert scs and all(prep.MIN_SCENE <= s["end"] - s["start"] <= prep.MAX_SCENE + 1e-6 for s in scs)
    for s in scs:  # (os tempos vêm arredondados em centésimos)
        for cut in (5.0, 70 / 6):
            assert not (s["start"] < cut - 0.01 and s["end"] > cut + 0.01)  # nenhuma cena cruza um corte
        assert s["end"] <= 100 / 6 + 0.01 or s["start"] >= 110 / 6 - 0.01   # nem pega a tela preta
    # uma cena calma e sem corte de 120 quadros (20 s) vira pedaços de até 10 s
    assert [(s["start"], s["end"]) for s in prep.scenes({"afps": 6.0, "duration": 20.0, "feats": _feats(120).tolist()})] \
        == [(0.0, 10.0), (10.0, 20.0)]


def test_find_cuts_inside_action_scenes():
    """Em cena de ação a diferença entre quadros já é alta e o corte não se destaca nela: vale a troca de
    cores bem acima da vizinhança, se a imagem muda de vez. Um clarão (volta ao que era) não é corte."""
    rng = np.random.default_rng(0)
    f = _feats(80)
    f[:, prep.F_DIFF] = 0.2 + rng.uniform(-0.03, 0.03, 80)     # tudo se mexendo muito
    f[:, prep.F_TV] = 0.1 + rng.uniform(-0.03, 0.03, 80)
    f[30, prep.F_DIFF], f[30, prep.F_TV] = 0.32, 0.42          # corte: outra luz e outra cor dali em diante
    f[30:, prep.F_Y], f[30:, prep.F_WARM] = 0.25, -0.2
    f[60, prep.F_DIFF], f[60, prep.F_TV] = 0.32, 0.42          # clarão: um quadro só, depois volta
    f[60, prep.F_Y] = 0.6
    assert list(np.where(prep.find_cuts(f))[0]) == [30]


def _scene(**kw):
    stats = [0.0] * 10
    stats[prep.F_Y], stats[prep.F_STD], stats[prep.F_SAT], stats[prep.F_WARM] = 0.45, 0.2, 0.3, 0.0
    sc = {"stats": stats, "pan": 0.0, "tilt": 0.0, "resid": 0.03}
    for k, v in kw.items():
        if k in ("pan", "tilt", "resid"):
            sc[k] = v
        else:
            stats[getattr(prep, k)] = v
    return sc


def test_describe_tags():
    assert prep.describe(_scene(F_SAT=0.01), 1.33)[:2] == ["luz equilibrada", "preto e branco"]
    tags = prep.describe(_scene(F_Y=0.1, F_WARM=0.12, pan=-0.08), 2.39)
    assert {"cena escura", "tons quentes", "câmera panorâmica para a direita", "formato widescreen de cinema"} <= set(tags)
    assert "câmera panorâmica para a esquerda" in prep.describe(_scene(pan=0.08), 1.78)
    assert "câmera subindo" in prep.describe(_scene(tilt=0.06), 1.78)
    calm = prep.describe(_scene(F_SAT=0.1, F_WARM=-0.1, resid=0.005), 1.78)
    assert {"câmera parada", "movimento lento", "tons frios azulados", "cores suaves"} <= set(calm)
    assert "muito movimento" in prep.describe(_scene(resid=0.12), 1.78)


def test_caption_uses_genre_part_of_blender_desc_and_prelinger_decade():
    sc = _scene()
    rec = {"kind": "blender", "desc": "animação 3D, fantasia: uma jovem procura um dragão", "title": "Sintel"}
    cap = prep.caption(sc, rec, 2.39)
    assert cap.startswith("cinematográfico, ") and cap.endswith("; animação 3D, fantasia; Sintel")
    old = {"kind": "prelinger", "desc": "filme antigo do acervo Prelinger", "year": "1952", "title": "Duck and Cover"}
    assert prep.caption(_scene(F_SAT=0.0), old, 1.33).endswith("filme antigo do acervo Prelinger, anos 1950; Duck and Cover")


def test_merge_keeps_scenes_of_the_same_file():
    old = {"schema": "visionengine.dataset/1", "root": "/base", "items": [
        {"path": "a.mp4", "start": 0.0, "end": 4.0, "caption": "x", "genre": "", "license": "cc0"}]}
    new = {"schema": "visionengine.dataset/1", "root": "/base", "items": [
        {"path": "a.mp4", "start": 4.0, "end": 8.0, "caption": "y", "genre": "", "license": "cc0"},
        {"path": "a.mp4", "start": 0.0, "end": 4.0, "caption": "x2", "genre": "", "license": "cc0"}]}
    man, added = merge_manifests(old, new)
    assert added == 1 and sorted(it["caption"] for it in man["items"]) == ["x2", "y"]


# ---------- vídeo de teste: tarjas pretas e um corte seco no meio ----------
@pytest.fixture(scope="module")
def cinema_video(tmp_path_factory):
    from conftest import HAS_FFMPEG
    if not HAS_FFMPEG:
        pytest.skip("precisa do FFmpeg")
    out = str(tmp_path_factory.mktemp("cinema") / "filme.mp4")
    graph = ("[0]format=yuv420p[a];[1]trim=duration=3,setpts=PTS-STARTPTS,format=yuv420p[b];"
             "[a][b]concat=n=2:v=1,pad=320:240:0:52:black")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x136:rate=24:duration=3",
                    "-f", "lavfi", "-i", "smptehdbars=size=320x136:rate=24", "-filter_complex", graph,
                    "-c:v", "libx264", "-g", "12", "-pix_fmt", "yuv420p", out], check=True)
    return out


def test_analyze_video_finds_bars_and_the_cut(cinema_video):
    an = prep.analyze_video(cinema_video)
    w, h, x, y = an["crop"]
    assert w == 320 and x == 0 and 128 <= h <= 136 and 52 <= y <= 56
    assert 2.2 < an["aspect"] < 2.6
    cuts = np.where(prep.find_cuts(np.asarray(an["feats"], np.float32)))[0] / an["afps"]
    assert len(cuts) == 1 and abs(cuts[0] - 3.0) < 0.35
    scs = prep.scenes(an)
    assert len(scs) == 2 and all(not (s["start"] < 2.8 and s["end"] > 3.2) for s in scs)


@needs_ffmpeg
def test_read_frames_crop_and_anchor(cinema_video):
    from visionengine.media import read_frames
    top = (0.5, 0.0)  # corte de preenchimento encostado no topo
    raw = read_frames(cinema_video, (192, 80), fps=12, start=0.5, max_frames=3, anchor=top)
    cut = read_frames(cinema_video, (192, 80), fps=12, start=0.5, max_frames=3, crop=(320, 136, 0, 52), anchor=top)
    assert raw.shape == cut.shape == (3, 80, 192, 3)
    assert raw[:, :4].mean() < 5 and cut[:, :4].mean() > 20  # sem o recorte, a tarja preta aparece no topo
    left = read_frames(cinema_video, (96, 96), fps=12, start=0.5, max_frames=1, anchor=(0.0, 0.5))
    right = read_frames(cinema_video, (96, 96), fps=12, start=0.5, max_frames=1, anchor=(1.0, 0.5))
    assert not np.array_equal(left, right)


# ---------- dados para o treino ----------
def _manifest(tmp_path, video, items):
    man = {"schema": "visionengine.dataset/1", "root": "/pasta/que/nao/existe", "items": items}
    os.symlink(video, tmp_path / "filme.mp4")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(man), encoding="utf-8")
    return str(path)


def test_clip_dataset_scenes_weights_patch_and_flip(tmp_path, cinema_video):
    torch = pytest.importorskip("torch")
    from visionengine.data.dataset import VideoClipDataset, collate
    base = {"path": "filme.mp4", "crop": [320, 136, 0, 52], "genre": "entretenimento", "license": "cc-by"}
    man = _manifest(tmp_path, cinema_video, [dict(base, start=0.0, end=2.9, caption="testes", weight=2),
                                             dict(base, start=3.1, end=6.0, caption="barras", weight=0.5)])
    ds = VideoClipDataset(man, frames=9, size=(96, 40), fps=12, seed=1)  # raiz inexistente: usa a pasta do manifesto
    caps = [ds.items[j]["caption"] for j in ds.index]
    assert caps.count("testes") == 2 and caps.count("barras") in (0, 1)
    assert VideoClipDataset(man, frames=9, size=(96, 40), fps=12, seed=1).index == ds.index  # sempre o mesmo sorteio
    for i in range(len(ds)):
        it, start, _ = ds.clip_span(i)
        assert it["start"] <= start <= it["end"] - 9 / 12 + 1e-6
    x = ds[0]
    assert x["video"].shape == (3, 9, 40, 96) and x["video"].min() >= -1 and x["video"].max() <= 1
    assert x["video"][:, :, :2].mean() > -0.9  # o recorte tirou a tarja preta do topo
    pd = VideoClipDataset(man, frames=9, size=(96, 40), fps=12, patch=(48, 40), flip=True)
    b = collate([pd[0], pd[1]])
    assert b["video"].shape == (2, 3, 9, 40, 48) and b["genre"].tolist() == [4, 4]
    fx = VideoClipDataset(man, frames=9, size=(96, 40), fps=12, seed=3, repeats=2, fixed=True)
    assert len(fx) >= 4 and torch.equal(fx[1]["video"], fx[1]["video"])
    with pytest.raises(ValueError):
        VideoClipDataset(man, frames=9, size=(96, 40), patch=(128, 40))


def test_latent_dataset_and_collate(tmp_path):
    torch = pytest.importorskip("torch")
    from visionengine import safetensors_io
    from visionengine.data.dataset import LatentDataset, collate
    z = torch.randn(3, 4, 2, 5, 12).half()
    safetensors_io.save_file({"latents": z}, str(tmp_path / "latentes.safetensors"))
    (tmp_path / "latentes.json").write_text(json.dumps({"captions": ["a", "b", "c"], "genres": [1, 2, 3],
                                                        "channels": [0, 0, 1]}), encoding="utf-8")
    ds = LatentDataset(str(tmp_path / "latentes.safetensors"))
    b = collate([ds[0], ds[2]])
    assert set(b) == {"latent", "caption", "genre", "channel"} and b["latent"].dtype == torch.float32
    assert b["latent"].shape == (2, 4, 2, 5, 12) and b["caption"] == ["a", "c"] and b["channel"].tolist() == [0, 1]
    (tmp_path / "latentes.json").write_text(json.dumps({"captions": ["a"], "genres": [1], "channels": [0]}))
    with pytest.raises(ValueError):
        LatentDataset(str(tmp_path / "latentes.safetensors"))


def test_cinema_configs_load_and_match_the_cpu_models():
    from visionengine.config import load_config
    cpu_v, gpu_v = load_config("train/cinema_vae_cpu.yaml"), load_config("train/cinema_vae_gpu8gb.yaml")
    cpu_d, gpu_d = load_config("train/cinema_dit_cpu.yaml"), load_config("train/cinema_dit_gpu8gb.yaml")
    assert cpu_v["model"]["vae"] == gpu_v["model"]["vae"]  # --init da CPU para a GPU de 8 GB
    assert cpu_d["model"]["dit"]["dim"] == gpu_d["model"]["dit"]["dim"] and cpu_d["model"]["text"] == gpu_d["model"]["text"]
    for c in (cpu_v, gpu_v, cpu_d, gpu_d, load_config("train/cinema_dit_gpu12gb.yaml"),
              load_config("train/cinema_dit_gpu24gb.yaml"), load_config("train/cinema_vae_gpu24gb.yaml")):
        w, h = c["data"]["size"]
        assert w % 16 == 0 and h % 16 == 0 and abs(w / h - 2.4) < 0.01 and c["data"]["source"] == "manifest"
    assert cpu_d["data"]["fps_out"] == 24 and cpu_d["data"]["cache_latents"] >= 1


# ---------- saída de cinema ----------
def test_resize_filters_never_stretch():
    from visionengine.media import fit_size, resize_filters
    assert fit_size((192, 80), (854, 480)) == (854, 356)
    assert resize_filters((256, 144), (854, 480)) == ["scale=854:480:flags=lanczos"]
    vf = resize_filters((192, 80), (854, 480), 12, 24)
    assert vf[0].startswith("minterpolate=fps=24") and vf[-1] == "pad=854:480:0:62:black"
    assert resize_filters((192, 80), (192, 80), 12, 12) == []


@needs_ffmpeg
def test_writer_letterbox_and_24fps(tmp_path):
    from visionengine.media import VideoWriter, probe, read_frames
    frames = np.full((13, 80, 192, 3), 200, np.uint8)
    path = str(tmp_path / "cinema.mp4")
    w = VideoWriter(path, (192, 80), 12, out_size=(854, 480), fps_out=24, quiet=True)
    for f in frames:
        w.write(f)
    w.close()
    info = probe(path)
    assert (info["width"], info["height"], info["fps"]) == (854, 480, 24.0) and w.fps == 24
    got = read_frames(path, (854, 480), max_frames=1)[0]
    assert got[:50].mean() < 10 and got[-50:].mean() < 10 and got[200:280].mean() > 150  # tarjas pretas


def test_amp_dtype_on_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    from visionengine.train import common as C
    cpu = torch.device("cpu")
    monkeypatch.setattr(C, "cpu_has_bf16", lambda: True)
    assert C.amp_dtype("auto", cpu) == torch.bfloat16 and C.amp_dtype("fp32", cpu) is None
    monkeypatch.setattr(C, "cpu_has_bf16", lambda: False)
    assert C.amp_dtype("auto", cpu) is None and C.amp_dtype("bf16", cpu) == torch.bfloat16


# ---------- treino em etapas, --init e cache de latentes ----------
@pytest.mark.slow
def test_stop_at_resume_init_and_latent_cache(tmp_path, cinema_video):
    torch = pytest.importorskip("torch")
    from visionengine.config import load_config
    from visionengine.safetensors_io import load_file
    from visionengine.train.train_dit import train_dit
    from visionengine.train.train_vae import train_vae

    items = [{"path": "filme.mp4", "start": s, "end": e, "crop": [320, 136, 0, 52], "genre": "entretenimento",
              "license": "cc-by", "caption": c} for s, e, c in ((0.0, 2.9, "cinematográfico, testes"),
                                                                (3.1, 6.0, "cinematográfico, barras"))]
    man = _manifest(tmp_path, cinema_video, items)
    over = [f"data.manifest={man}", "data.source=manifest", "data.size=[64,32]", "data.frames=9", "data.fps=8",
            "data.workers=0", "train.calib_batches=1", "train.log_every=1", "train.sample_every=0",
            "train.batch_size=2", "data.cache_latents=2"]
    cfg = load_config("train/smoke_cpu.yaml", over)
    vae_dir = str(tmp_path / "vae")
    train_vae(cfg, vae_dir, max_steps=4, stop_at=2, quiet=True)
    state = torch.load(os.path.join(vae_dir, "trainer_state.pt"), weights_only=False)
    assert state["step"] == 2
    train_vae(cfg, vae_dir, resume=True, max_steps=4, quiet=True)
    assert [json.loads(line)["step"] for line in open(os.path.join(vae_dir, "log.jsonl"))] == [1, 2, 3, 4]

    # --init: com taxa de aprendizado zero, os pesos ficam iguais aos da partida
    init_dir = train_vae(load_config("train/smoke_cpu.yaml", over + ["train.lr=0", "train.gan_weight=0"]),
                         str(tmp_path / "vae2"), max_steps=1, init_from=vae_dir, quiet=True)
    a, b = load_file(os.path.join(vae_dir, "vae.safetensors")), load_file(os.path.join(init_dir, "vae.safetensors"))
    conv = [k for k in a if k.endswith("weight") and a[k].dim() == 5][0]
    assert torch.equal(a[conv], b[conv])

    dit_dir = str(tmp_path / "dit")
    train_dit(cfg, dit_dir, vae_dir=vae_dir, max_steps=3, stop_at=1, quiet=True)
    meta = json.load(open(os.path.join(dit_dir, "latentes.json"), encoding="utf-8"))
    assert meta["shape"][0] == len(meta["captions"]) == 4 and meta["shape"][1:] == [4, 3, 4, 8]
    stamp = os.path.getmtime(os.path.join(dit_dir, "latentes.safetensors"))
    train_dit(cfg, dit_dir, vae_dir=vae_dir, max_steps=3, resume=True, quiet=True)
    assert os.path.getmtime(os.path.join(dit_dir, "latentes.safetensors")) == stamp  # cache reaproveitado
    assert [json.loads(line)["step"] for line in open(os.path.join(dit_dir, "log.jsonl"))] == [1, 2, 3]
    conf = json.load(open(os.path.join(dit_dir, "config.json"), encoding="utf-8"))
    assert conf["train_step"] == 3

    # --init no DiT: mesmo tokenizer e pesos da partida (com lr zero)
    d2 = train_dit(load_config("train/smoke_cpu.yaml", over + ["train.lr=0"]), str(tmp_path / "dit2"),
                   vae_dir=vae_dir, max_steps=1, init_from=dit_dir, quiet=True)
    assert open(os.path.join(d2, "tokenizer.json")).read() == open(os.path.join(dit_dir, "tokenizer.json")).read()
    x, y = load_file(os.path.join(dit_dir, "dit.safetensors")), load_file(os.path.join(d2, "dit_train.safetensors"))
    k = [k for k in x if k.endswith("weight") and x[k].dim() == 2][0]
    assert torch.equal(x[k], y[k])
