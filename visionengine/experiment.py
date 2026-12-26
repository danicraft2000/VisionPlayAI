"""Treino experimental em duas etapas, usado pelo notebook do Google Colab."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

import torch

from .config import load_config
from .cuda_check import verify_cuda
from .media import probe, read_frames
from .media.ffmpeg_io import ffmpeg_bin, ffprobe_bin
from .pipeline import VisionPipeline
from .train.common import write_json
from .train.latent_cache import file_digest
from .train.snapshots import INFERENCE, Snapshots, check_state
from .train.train_dit import train_dit
from .train.train_vae import train_vae


def memory_plan(cfg: dict, stage: str, free_bytes: int | None, limit: int | None = None) -> dict:
    """Reduz o microlote sem mudar o número de exemplos por atualização."""
    cfg = copy.deepcopy(cfg)
    t = cfg["train"]
    t["steps"] = int(t[stage + "_steps"])
    batch = int(t.get(stage + "_batch_size", t["batch_size"]))
    if min(batch, t["steps"], t["save_every"], t["log_every"], t["grad_accum"]) < 1:
        raise ValueError("Passos, lote, acumulação e intervalos precisam ser positivos")
    effective = batch * t["grad_accum"]
    # Margem conservadora para a receita pequena. O pico real é registrado por etapa.
    if free_bytes is not None and free_bytes < 6 * 1024**3:
        limit = 1
    if limit is not None:
        batch = max(n for n in range(1, min(batch, limit) + 1) if effective % n == 0)
        cfg["model"]["dit"]["grad_checkpoint"] = True
    t.update(batch_size=batch, grad_accum=effective // batch)
    cfg["data"]["cache_batch_size"] = min(batch, cfg["data"].get("cache_batch_size", batch))
    return cfg


def _release(cuda: bool):
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()


def _stage(stage: str, cfg: dict, root: Path, work: Path) -> dict:
    cuda = cfg["device"] == "cuda"
    limit = None
    started = time.monotonic()
    folder = work / stage
    snapshots = Snapshots(root, stage, folder)
    retries = 0
    while True:
        _release(cuda)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        free = torch.cuda.mem_get_info()[0] if cuda else None
        plan = memory_plan(cfg, stage, free, limit)
        t = plan["train"]
        first = snapshots.restore()
        if first > t["steps"]:
            raise ValueError("O checkpoint ultrapassa o plano de treino")
        if first == t["steps"]:
            break
        print(f"{stage.upper()} · lote {t['batch_size']} × {t['grad_accum']} · passo {first}/{t['steps']}",
              flush=True)
        try:
            args = dict(resume=first > 0, on_checkpoint=snapshots.save)
            if stage == "vae":
                train_vae(plan, str(folder), **args)
            else:
                train_dit(plan, str(folder), vae_dir=str(work / "vae"), **args)
            break
        except torch.cuda.OutOfMemoryError:
            if not cuda or t["batch_size"] == 1:
                raise
            limit = t["batch_size"] // 2
            retries += 1
            print("VRAM insuficiente. Retomando o último checkpoint com microlote menor.", flush=True)
        # Sem checkpoint válido, não misture fragmentos de duas tentativas.
        if not first:
            (folder / "log.jsonl").unlink(missing_ok=True)

    if cuda:
        torch.cuda.synchronize()
    actual = check_state(folder, stage, t["steps"])
    if actual["device"].split(":")[0] != cfg["device"]:
        raise RuntimeError("A etapa foi treinada em um dispositivo diferente do solicitado")
    if stage == "dit" and file_digest(folder / "vae.safetensors") != file_digest(work / "vae/vae.safetensors"):
        raise ValueError("O DiT foi treinado com outro VAE. Use uma nova pasta para o experimento.")
    logs = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
    if logs[-1]["step"] != t["steps"] or not all(math.isfinite(x) for row in logs for x in row.values()):
        raise RuntimeError(f"Métricas incompletas ou não finitas na etapa {stage}")
    shutil.copyfile(folder / "log.jsonl", root / f"{stage}.jsonl")
    return {**actual, "resumed_at": first, "oom_retries": retries, "last_metrics": logs[-1],
            "session_seconds": round(time.monotonic() - started, 3),
            "session_peak_allocated": torch.cuda.max_memory_allocated() if cuda else None,
            "session_peak_reserved": torch.cuda.max_memory_reserved() if cuda else None}


def train_experiment(cfg: dict, directory: str | Path) -> dict:
    """device=cuda é estrito. CPU só por escolha explícita em testes separados."""
    if cfg["device"] not in ("cpu", "cuda"):
        raise ValueError("Escolha cuda ou cpu explicitamente")
    cuda = cfg["device"] == "cuda"
    hardware = verify_cuda() if cuda else {"device": "cpu", "torch": str(torch.__version__)}
    ffmpeg_bin()
    ffprobe_bin()
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    recipe = {"format": "visionengine.experiment/1", "config": cfg}
    if cfg["data"]["source"] == "manifest":
        recipe["manifest_digest"] = file_digest(cfg["data"]["manifest"])
    path = root / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != recipe:
            raise ValueError("Outra configuração nesta pasta. Escolha uma pasta nova ou restaure o plano original.")
    else:
        if any(root.iterdir()):
            raise ValueError("Pasta não vazia sem plan.json. Use uma pasta nova.")
        write_json(str(path), recipe)
    result = {"hardware": hardware}
    with tempfile.TemporaryDirectory(prefix="visionengine-") as temp:
        work = Path(temp)
        for stage in ("vae", "dit"):
            result[stage] = _stage(stage, cfg, root, work)
            write_json(str(root / "training.json"), result)
        model = root / "model"
        model.mkdir(exist_ok=True)
        for name in INFERENCE:
            dest = model / name
            tmp = dest.with_suffix(".partial")
            shutil.copyfile(work / "dit" / name, tmp)
            tmp.replace(dest)
    _release(cuda)
    return result


def render(directory: str | Path, prompt: str, seed: int = 17, genre: str = "documentario") -> dict:
    """Gera exclusivamente a partir dos pesos, tokenizer, texto e ruído inicial."""
    root = Path(directory)
    cfg = json.loads((root / "plan.json").read_text())["config"]
    device = cfg["device"]
    if device not in ("cuda", "cpu"):
        raise ValueError("Dispositivo inválido")
    pipe = VisionPipeline.from_checkpoint(str(root / "model"), device=device)
    if any(next(m.parameters()).device.type != device for m in (pipe.vae, pipe.text_encoder, pipe.dit)):
        raise RuntimeError("Os modelos não estão no dispositivo solicitado")
    temp = root / "video.partial.mp4"
    size = tuple(4 * x for x in pipe.size)
    info = pipe.generate(prompt, genre=genre, out=str(temp), seed=seed, steps=32, cfg=1.6,
                         method="heun", out_size=size, thumb=False)
    if device == "cuda":
        torch.cuda.synchronize()
    video = probe(str(temp))
    frames = read_frames(str(temp), pipe.size)
    if (video["codec"] != "h264" or len(frames) != info["frames"] or
            (video["width"], video["height"]) != size or video["frames"] != len(frames)):
        raise RuntimeError("FFmpeg não gerou o MP4 com os quadros esperados")
    motion = float(np.abs(np.diff(frames.astype(np.float32), axis=0)).mean()) if len(frames) > 1 else 0.
    temp.replace(root / "video.mp4")
    result = {**info, **video, "mp4": "video.mp4", "device": device, "prompt": prompt, "genre": genre,
              "decoded_frames": len(frames), "mean_frame_delta_255": motion}
    write_json(str(root / "video.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="pasta persistente do experimento")
    parser.add_argument("--config", default="train/colab_tiny.yaml")
    parser.add_argument("--prompt", default="sol nascendo sobre o mar")
    parser.add_argument("--seed", type=int, default=17)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true", help="Treinar, sem gerar o vídeo")
    mode.add_argument("--render-only", action="store_true", help="Gerar usando o modelo já treinado")
    parser.add_argument("--set", action="append", default=[], metavar="chave=valor")
    args = parser.parse_args()
    recipe = load_config(args.config, args.set)
    if args.render_only:
        saved = json.loads((Path(args.out) / "plan.json").read_text())["config"]
        if recipe["device"] != saved["device"]:
            parser.error("O dispositivo solicitado difere do treino salvo.")
        if recipe["device"] == "cuda":
            verify_cuda()
    else:
        print(json.dumps(train_experiment(recipe, args.out), indent=2))
    if not args.train_only:
        print(json.dumps(render(args.out, args.prompt, args.seed), indent=2))
