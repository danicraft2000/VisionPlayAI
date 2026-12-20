"""Peças comuns do treino: semente, GPU, precisão mista, EMA, checkpoints e taxa de aprendizado.

Pesos ficam em SafeTensors (escrito do zero em safetensors_io.py). O estado
do otimizador fica em trainer_state.pt, para continuar o treino de onde parou.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from contextlib import nullcontext
from typing import Dict, Iterable, Optional

import numpy as np
import torch

from .. import __version__, safetensors_io
from ..progress import fmt_eta


# ---------- ambiente ----------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def pick_device(name: str = "auto") -> torch.device:
    name = (name or "auto").lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def cpu_has_bf16() -> bool:
    """CPU com bf16 nativo (Intel AMX / AVX-512 BF16, AMD Zen 4): o autocast em bf16 fica ~2x mais rápido."""
    check = getattr(torch.cpu, "_is_amx_tile_supported", None)
    try:
        if check is not None and check():
            return True
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            flags = f.read()
        return " amx_bf16" in flags or " avx512_bf16" in flags
    except (OSError, RuntimeError):
        return False


def amp_dtype(name: str, device: torch.device) -> Optional[torch.dtype]:
    """bf16 nas RTX 30/40 (Ampere ou mais nova), fp16 nas RTX 20 e GTX 16; na CPU, bf16 só se ela tiver bf16 nativo."""
    name = (name or "auto").lower()
    if name in ("no", "none", "off", "fp32", "false"):
        return None
    if device.type == "cpu":
        if name == "auto":
            return torch.bfloat16 if cpu_has_bf16() else None
        return torch.bfloat16 if name == "bf16" else None
    if device.type != "cuda":
        return None
    if name == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[name]


def autocast(device: torch.device, dtype: Optional[torch.dtype]):
    return nullcontext() if dtype is None else torch.autocast(device_type=device.type, dtype=dtype)


class _NoScaler:
    """Mesmo jeito de usar do GradScaler, para bf16 e CPU (onde ele não é preciso)."""

    def scale(self, loss):
        return loss

    def unscale_(self, opt):
        pass

    def step(self, opt):
        opt.step()

    def update(self):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, _):
        pass


def make_scaler(device: torch.device, dtype: Optional[torch.dtype]):
    if device.type == "cuda" and dtype == torch.float16:
        return torch.amp.GradScaler("cuda")
    return _NoScaler()


def cosine_lr(step: int, base: float, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def set_lr(opt, lr: float) -> None:
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_mult", 1.0)


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


# ---------- média móvel dos pesos (EMA) ----------
class EMA:
    """Guarda uma média móvel dos parâmetros treináveis: gera vídeos mais estáveis."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.steps = 0
        self.shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1 - d)

    def merged_state(self, model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        """state_dict do modelo com os parâmetros trocados pela média."""
        sd = {k: v.detach() for k, v in model.state_dict().items()}
        for n, v in self.shadow.items():
            if n in sd:
                sd[n] = v.to(sd[n].dtype)
        return sd

    def state_dict(self) -> dict:
        return {"decay": self.decay, "steps": self.steps, "shadow": self.shadow}

    def load_state_dict(self, d: dict) -> None:
        self.decay, self.steps = d["decay"], d["steps"]
        for n, v in d["shadow"].items():
            if n in self.shadow:
                self.shadow[n].copy_(v)


# ---------- pesos em SafeTensors ----------
def save_weights(state: Dict[str, torch.Tensor], path: str, meta: Optional[Dict[str, str]] = None) -> None:
    tensors = {k: v.detach().to("cpu").contiguous() for k, v in state.items()}
    m = {"format": "pt", "visionengine": __version__}
    m.update({k: str(v) for k, v in (meta or {}).items()})
    safetensors_io.save_file(tensors, path, metadata=m)


def load_weights(module: torch.nn.Module, path: str, strict: bool = True, device="cpu") -> list:
    state = safetensors_io.load_file(path, device=str(device))
    res = module.load_state_dict(state, strict=strict)
    return list(getattr(res, "missing_keys", [])) + list(getattr(res, "unexpected_keys", []))


def save_trainer_state(path: str, step: int, opts: Iterable, scalers: Iterable, extra: Optional[dict] = None) -> None:
    data = {"step": step, "opts": [o.state_dict() for o in opts], "scalers": [s.state_dict() for s in scalers],
            "rng": {"torch": torch.get_rng_state(), "py": random.getstate(), "np": np.random.get_state()},
            "extra": extra or {}}
    if torch.cuda.is_available():
        data["rng"]["cuda"] = torch.cuda.get_rng_state_all()
    tmp = path + ".tmp"
    torch.save(data, tmp)
    os.replace(tmp, path)


def load_trainer_state(path: str, opts: Iterable, scalers: Iterable) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=False)
    for o, s in zip(opts, data["opts"]):
        o.load_state_dict(s)
    for sc, s in zip(scalers, data["scalers"]):
        sc.load_state_dict(s)
    rng = data.get("rng", {})
    if "torch" in rng:
        torch.set_rng_state(rng["torch"])
    if "py" in rng:
        random.setstate(rng["py"])
    if "np" in rng:
        np.random.set_state(rng["np"])
    if "cuda" in rng and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(rng["cuda"])
        except RuntimeError:
            pass
    return data


def write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def copy_file(src: str, dst: str) -> None:
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copyfile(src, dst)


# ---------- registro do treino ----------
class RunLog:
    """Linha a linha em log.jsonl e um resumo legível com "XX% pronto"."""

    def __init__(self, out_dir: str, total: int, label: str, start: int = 0, every: int = 10, quiet: bool = False):
        self.path = os.path.join(out_dir, "log.jsonl")
        self.total, self.label, self.every, self.quiet = max(1, total), label, max(1, every), quiet
        self.t0, self.s0 = time.monotonic(), start
        self.acc: Dict[str, float] = {}
        self.n = 0

    def add(self, step: int, **vals) -> None:
        for k, v in vals.items():
            self.acc[k] = self.acc.get(k, 0.0) + float(v)
        self.n += 1
        done = step + 1
        if done % self.every and done != self.total:
            return
        avg = {k: v / self.n for k, v in self.acc.items()}
        self.acc, self.n = {}, 0
        rate = (done - self.s0) / max(1e-9, time.monotonic() - self.t0)
        eta = (self.total - done) / rate if rate > 0 else float("inf")
        rec = {"step": done, "time": time.time(), **{k: round(v, 6) for k, v in avg.items()}}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if not self.quiet:
            vals_txt = " ".join(f"{k} {v:.4f}" for k, v in avg.items())
            print(f"{self.label}: {int(100 * done / self.total)}% pronto · passos feitos {done} de {self.total}, "
                  f"faltam {self.total - done} · ETA {fmt_eta(eta)} · {vals_txt}", flush=True)


# ---------- dados ----------
def build_dataset(dcfg: dict, channel_ids: Optional[dict] = None, num_channels: int = 0):
    """Dados do treino: 'synthetic' (clipes desenhados, para testar) ou 'manifest' (seus clipes com licença)."""
    from ..data.dataset import SyntheticBroadcastDataset, VideoClipDataset

    size = tuple(dcfg.get("size", (64, 64)))
    frames = int(dcfg.get("frames", 17))
    src = dcfg.get("source", "synthetic")
    if src == "synthetic":
        return SyntheticBroadcastDataset(n=int(dcfg.get("synthetic_n", 1024)), frames=frames, size=size,
                                         seed=int(dcfg.get("seed", 0)), genres=dcfg.get("genres"),
                                         num_channels=num_channels)
    if src == "manifest":
        man = dcfg.get("manifest")
        if not man or not os.path.exists(man):
            raise FileNotFoundError(f"manifesto de clipes não encontrado: {man!r} "
                                    "(crie com: python -m visionengine manifest PASTA --license own --genre telejornal)")
        return VideoClipDataset(man, frames=frames, size=size, fps=float(dcfg.get("fps", 12)),
                                seed=int(dcfg.get("seed", 0)), channel_ids=channel_ids,
                                patch=dcfg.get("patch"), flip=bool(dcfg.get("flip", False)))
    raise ValueError(f"data.source desconhecido: {src} (use synthetic ou manifest)")


def build_loader(dataset, batch_size: int, workers: int = 0, shuffle: bool = True, seed: int = 0):
    from torch.utils.data import DataLoader

    from ..data.dataset import collate

    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, collate_fn=collate,
                      drop_last=len(dataset) >= batch_size, persistent_workers=workers > 0, generator=g,
                      pin_memory=torch.cuda.is_available())
