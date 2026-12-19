"""Blocos básicos: RMSNorm, SwiGLU, RoPE 3D, atenção com QK-norm, embeddings."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import kernels


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return kernels.rms_norm(x, self.weight, self.eps)


class SwiGLU(nn.Module):
    """FFN com porta: (silu(x W1) * x W2) W3."""

    def __init__(self, dim: int, mult: float = 8 / 3, multiple_of: int = 32):
        super().__init__()
        hidden = int(dim * mult)
        hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(kernels.swiglu(a.contiguous(), b.contiguous()))


def rope_freqs(n_pos: int, dim: int, theta: float = 10000.0, device=None):
    """Ângulos [n_pos, dim/2] para posições 0..n_pos-1."""
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    return torch.outer(torch.arange(n_pos, device=device, dtype=torch.float32), inv)


def rope_3d(t: int, h: int, w: int, head_dim: int, device=None, theta: float = 10000.0):
    """cos/sin [t*h*w, head_dim/2] com o eixo da cabeça dividido entre tempo, altura e largura."""
    half = head_dim // 2
    dt = 2 * (half // 4)          # ~1/4 dos pares para o tempo
    dh = 2 * ((half - dt // 2) // 2)
    dw = head_dim - dt - dh       # o resto para a largura
    ft = rope_freqs(t, dt, theta, device)
    fh = rope_freqs(h, dh, theta, device)
    fw = rope_freqs(w, dw, theta, device)
    grid = torch.cat([
        ft[:, None, None, :].expand(t, h, w, -1),
        fh[None, :, None, :].expand(t, h, w, -1),
        fw[None, None, :, :].expand(t, h, w, -1),
    ], dim=-1).reshape(t * h * w, half)
    return grid.cos(), grid.sin()


class Attention(nn.Module):
    """Atenção multi-cabeça com QK-norm; self (com RoPE opcional) ou cruzada."""

    def __init__(self, dim: int, heads: int, ctx_dim: int | None = None, qk_norm: bool = True):
        super().__init__()
        assert dim % heads == 0, "dim precisa ser múltiplo de heads"
        self.heads, self.head_dim = heads, dim // heads
        self.cross = ctx_dim is not None
        if self.cross:
            self.q = nn.Linear(dim, dim, bias=False)
            self.kv = nn.Linear(ctx_dim, 2 * dim, bias=False)
        else:
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()

    def _split(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x, ctx=None, ctx_mask=None, rope=None):
        if self.cross:
            q = self._split(self.q(x))
            k, v = (self._split(t) for t in self.kv(ctx).chunk(2, dim=-1))
        else:
            q, k, v = (self._split(t) for t in self.qkv(x).chunk(3, dim=-1))
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            cos, sin = rope
            q, k = kernels.rope(q.contiguous(), cos, sin), kernels.rope(k.contiguous(), cos, sin)
        mask = None
        if ctx_mask is not None:
            mask = ctx_mask[:, None, None, :].bool()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.proj(y)


def timestep_embedding(t, dim: int, max_period: float = 10000.0):
    """Embedding senoidal de t (0..1 vira 0..1000 para ter mais resolução)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        return self.mlp(timestep_embedding(t, self.freq_dim))
