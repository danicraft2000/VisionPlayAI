"""Rectified flow (flow matching), escrito do zero.

Treino: x_t = (1 - t) * x0 + t * ruído, com t ~ logit-normal. O modelo prevê
a velocidade v = ruído - x0. Geração: começa no ruído (t = 1) e anda até
t = 0 com Euler ou Heun, com guia livre de classificador (CFG).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch


def sample_t(n: int, device, mean: float = 0.0, std: float = 1.0, generator=None):
    """t logit-normal: concentra o treino nos tempos do meio, onde é mais difícil."""
    return torch.sigmoid(torch.randn(n, device=device, generator=generator) * std + mean)


def shift_t(t, shift: float):
    """Desloca a agenda para resoluções maiores (mais passos perto do ruído)."""
    if shift == 1.0:
        return t
    return shift * t / (1 + (shift - 1) * t)


def flow_loss(model_fn: Callable, x0, cond: dict, t=None, ctx_mask=None, mean: float = 0.0, std: float = 1.0):
    """Erro quadrático da velocidade. ctx_mask [B,T] marca quadros de contexto (limpos e fora da perda)."""
    b = x0.shape[0]
    if t is None:
        t = sample_t(b, x0.device, mean, std)
    noise = torch.randn_like(x0)
    tt = t.view(b, 1, 1, 1, 1).to(x0.dtype)
    xt = (1 - tt) * x0 + tt * noise
    target = noise - x0
    if ctx_mask is not None:
        keep = ctx_mask.to(x0.dtype)[:, None, :, None, None]
        xt = keep * x0 + (1 - keep) * xt  # quadros de contexto entram limpos
    pred = model_fn(xt, t, ctx_mask=ctx_mask, **cond)
    err = (pred.float() - target.float()).pow(2)
    if ctx_mask is not None:
        w = (1 - ctx_mask.float())[:, None, :, None, None].expand_as(err)
        return (err * w).sum() / w.sum().clamp(min=1)
    return err.mean()


@dataclass
class SamplerConfig:
    steps: int = 30
    cfg: float = 4.5
    method: str = "euler"   # euler | heun
    shift: float = 1.0


@torch.no_grad()
def sample(model_fn: Callable, shape, cond: dict, uncond: Optional[dict], cfg: SamplerConfig, device,
           generator=None, context=None, ctx_mask=None, callback=None, dtype=torch.float32):
    """Gera latentes. context [B,C,T,H,W] + ctx_mask [B,T] fixam quadros já prontos.

    callback(passo, total) é chamado a cada passo (para mostrar a porcentagem).
    """
    x = torch.randn(shape, device=device, generator=generator, dtype=dtype)
    ts = shift_t(torch.linspace(1.0, 0.0, cfg.steps + 1, device=device), cfg.shift)
    keep = None
    if context is not None and ctx_mask is not None:
        keep = ctx_mask.to(dtype)[:, None, :, None, None]

    def velocity(xc, tc):
        if keep is not None:
            xc = keep * context + (1 - keep) * xc
        tb = torch.full((shape[0],), float(tc), device=device)
        v = model_fn(xc, tb, ctx_mask=ctx_mask, **cond)
        if uncond is not None and cfg.cfg != 1.0:
            vu = model_fn(xc, tb, ctx_mask=ctx_mask, **uncond)
            v = vu + cfg.cfg * (v - vu)
        return v

    for i in range(cfg.steps):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0  # negativo: andamos do ruído para os dados
        v0 = velocity(x, t0)
        if cfg.method == "heun" and i < cfg.steps - 1:
            x1 = x + dt * v0
            v1 = velocity(x1, t1)
            x = x + dt * 0.5 * (v0 + v1)
        else:
            x = x + dt * v0
        if callback:
            callback(i + 1, cfg.steps)
    if keep is not None:
        x = keep * context + (1 - keep) * x
    return x
