"""Validação do experimento de bolso e do caminho CUDA obrigatório."""
import json

import pytest

torch = pytest.importorskip("torch")

from visionengine.train import common as C
from visionengine.config import load_config
from visionengine.cuda_check import verify_cuda
from visionengine.data.landscapes import CAPTIONS
from visionengine.safetensors_io import load_file
from visionengine.train.train_dit import train_dit
from visionengine.train.train_vae import train_vae


@pytest.fixture
def tiny():
    return load_config("train/colab_tiny.yaml", ["device=cpu", "train.precision=fp32", "data.synthetic_n=8",
                                                "data.size=[48,32]", "data.frames=5", "train.log_every=1",
                                                "train.dit_batch_size=2", "train.calib_batches=1", "train.warmup=1", "train.grad_accum=2",
                                                "train.vae_steps=4", "train.dit_steps=4", "train.save_every=2"])


def test_landscapes(tiny):
    data = C.build_dataset(tiny["data"])
    for i, caption in enumerate(CAPTIONS):
        sample = data[i]
        x = sample["video"]
        assert x.shape == (3, 5, 32, 48) and -1 <= x.min() < x.max() <= 1
        assert torch.equal(x, data[i]["video"]) and not torch.equal(x[:, 0], x[:, -1])
        assert sample["caption"] == caption


@pytest.mark.skipif(torch.cuda.is_available(), reason="Teste de recusa em máquina sem GPU")
def test_no_cuda_fails_closed():
    with pytest.raises(RuntimeError, match="CUDA indisponível"):
        verify_cuda()


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="Requer CUDA real")
def test_cuda_train_and_render(tiny, tmp_path):
    from visionengine.experiment import render, train_experiment
    tiny["device"] = "cuda"
    tiny["train"]["precision"] = "auto"
    result = train_experiment(tiny, tmp_path)
    report = result["hardware"]
    assert report["grad_norm"] > 0 and report["peak_allocated"] > 0
    assert set(report["kernel_max_abs_error"]) == {"swiglu", "rope", "ln_modulate", "rms_norm"}
    for stage in ["vae", "dit"]:
        assert result[stage]["device"].startswith("cuda:")
        assert result[stage]["amp"] in {"torch.float16", "torch.bfloat16"}
        assert result[stage]["updates"] == 4 and result[stage]["session_peak_allocated"] > 0
    assert render(tmp_path, CAPTIONS[1])["decoded_frames"] == 5


@pytest.mark.slow
def test_exact_resume_after_interruption(tiny, tmp_path):
    # Parada após 2 de 4 passos, com dois microlotes e troca de época.
    tiny["data"]["synthetic_n"] = 10
    for stage, train, names in [("vae", train_vae, ["vae"]), ("dit", train_dit, ["dit_train", "dit", "text_encoder"])]:
        baseline, paused = tmp_path / stage, tmp_path / (stage + "-paused")
        kwargs = dict(quiet=True, max_steps=4)
        if stage == "dit":
            kwargs["vae_dir"] = str(tmp_path / "vae")
        train(tiny, str(baseline), **kwargs)
        saves = []
        train(tiny, str(paused), stop_at=2, on_checkpoint=saves.append, **kwargs)
        before = load_file(paused / f"{names[0]}.safetensors")
        train(tiny, str(paused), resume=True, on_checkpoint=saves.append, **kwargs)
        assert saves == [2, 4]
        state = torch.load(paused / "trainer_state.pt", weights_only=True)
        assert state["step"] == 4 and state["extra"]["consumed"] == 8
        assert state["extra"]["device"] == "cpu"
        assert [json.loads(row)["step"] for row in (paused / "log.jsonl").read_text().splitlines()] == [1, 2, 3, 4]
        for name in names:
            a = load_file(baseline / f"{name}.safetensors")
            b = load_file(paused / f"{name}.safetensors")
            assert a.keys() == b.keys()
            assert all(torch.equal(a[k], b[k]) for k in a)
            if name == names[0]:
                assert any(not torch.equal(before[k], a[k]) for k in before)


def test_memory_plan_preserves_effective_batch(tiny):
    from visionengine.experiment import memory_plan
    small = memory_plan(tiny, "dit", 3 * 1024**3)
    normal = memory_plan(tiny, "dit", 12 * 1024**3)
    assert small["train"]["batch_size"] == small["data"]["cache_batch_size"] == 1
    assert small["model"]["dit"]["grad_checkpoint"] and not normal["model"]["dit"]["grad_checkpoint"]
    assert small["train"]["grad_accum"] == 4 and normal["train"]["batch_size"] == 2
    assert tiny["train"]["grad_accum"] == 2


@pytest.mark.slow
def test_restore_previous_after_truncation(tiny, tmp_path):
    from visionengine.experiment import train_experiment
    root = tmp_path / "persistent"
    train_experiment(tiny, root)
    before = (root / "model/dit.safetensors").read_bytes()
    latest = sorted(root.glob("dit-*.zip"))[-1]
    with latest.open("r+b") as f:
        f.truncate(128)
    with pytest.warns(UserWarning, match="incompleto"):
        report = train_experiment(tiny, root)
    assert report["vae"]["resumed_at"] == 4
    assert report["dit"]["resumed_at"] == 2
    assert report["dit"]["updates"] == 4
    assert before == (root / "model/dit.safetensors").read_bytes()
    assert len(list(root.glob("dit-*.zip"))) == 2
    tiny["seed"] += 1
    with pytest.raises(ValueError, match="Outra configuração"):
        train_experiment(tiny, root)


@pytest.mark.slow
def test_tiny_experiment_mp4(tiny, tmp_path):
    from conftest import HAS_FFMPEG
    from scripts.evaluate_landscapes import evaluate
    from visionengine.experiment import render, train_experiment
    if not HAS_FFMPEG:
        pytest.skip("FFmpeg ausente")
    result = train_experiment(tiny, tmp_path)
    assert result["hardware"]["device"] == "cpu"
    info = render(tmp_path, CAPTIONS[1])
    assert info["decoded_frames"] == 5 and info["codec"] == "h264"
    assert info["model_size"] == [48, 32]
    assert info["device"] == "cpu" and (tmp_path / "video.mp4").stat().st_size > 0
    metrics = evaluate(tmp_path, count=2)
    assert metrics["last_train_seed"] < metrics["held_out_seed"]
    assert 0 <= metrics["trained_l1"] < float("inf") and metrics["trained_l1"] != metrics["untrained_l1"]


def test_refuses_mixed_checkpoints(tiny, tmp_path):
    from visionengine.train.snapshots import Snapshots
    broken = tmp_path / "vae-000000002.zip"
    broken.write_bytes(b"arquivo incompleto")
    snapshots = Snapshots(tmp_path, "vae", tmp_path / "local")
    with pytest.warns(UserWarning, match="incompleto"), pytest.raises(RuntimeError, match="íntegro"):
        snapshots.restore()
    assert broken.read_bytes() == b"arquivo incompleto"


def test_overflow_does_not_update_weights():
    # O GradScaler do PyTorch também funciona em CPU a partir da versão 2.3.
    weight = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([weight])
    scaler = torch.amp.GradScaler("cpu", init_scale=128)
    scaler.scale(weight * float("inf")).backward()
    assert C.optimizer_step(optimizer, scaler, [weight], 1) is None
    assert scaler.get_scale() == 64 and weight.item() == 1 and not optimizer.state
    scaler.scale(weight.square()).backward()
    assert C.optimizer_step(optimizer, scaler, [weight], 1) == 2
    assert weight.item() < 1 and optimizer.state[weight]["step"] == 1


@pytest.mark.slow
def test_own_clips(tiny, tmp_path):
    from visionengine.data.manifest import build_manifest
    from visionengine.experiment import train_experiment
    from visionengine.media import tensor_to_frames, write_video
    videos = tmp_path / "clipes"
    videos.mkdir()
    source = C.build_dataset(tiny["data"])
    for i in range(2):
        write_video(tensor_to_frames(source[i]["video"]), str(videos / f"meu_clipe_{i}.mp4"), fps=8, quiet=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(build_manifest(str(videos), "own", "documentario")))
    tiny["data"].update(source="manifest", manifest=str(manifest))
    report = train_experiment(tiny, tmp_path / "treino")
    assert report["dit"]["updates"] == 4
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="Outra configuração"):
        train_experiment(tiny, tmp_path / "treino")
