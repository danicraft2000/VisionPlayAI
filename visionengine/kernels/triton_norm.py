"""Kernels Triton escritos do zero: RMSNorm e LayerNorm+modulação (adaLN do DiT).

Cada linha do tensor é processada por um programa. O passo para trás calcula
dx no kernel; os gradientes pequenos (peso, shift, scale) saem de somas em
PyTorch. Para testar sem GPU: TRITON_INTERPRET=1.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    AVAILABLE = True
except Exception:  # pragma: no cover
    AVAILABLE = False

if AVAILABLE:

    @triton.jit
    def _rms_fwd(X, W, Y, RSTD, stride, N, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
        tl.store(RSTD + row, rstd)
        tl.store(Y + row * stride + cols, x * rstd * w, mask=mask)

    @triton.jit
    def _rms_bwd(DY, X, W, RSTD, DX, stride, N, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        dy = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row)
        g = dy * w
        c = tl.sum(g * x, axis=0) / N
        tl.store(DX + row * stride + cols, rstd * (g - x * rstd * rstd * c), mask=mask)

    @triton.jit
    def _lnmod_fwd(X, SHIFT, SCALE, Y, MEAN, RSTD, stride, N, T, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        b = row // T
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xc = tl.where(mask, x - mean, 0.0)
        rstd = 1.0 / tl.sqrt(tl.sum(xc * xc, axis=0) / N + eps)
        sh = tl.load(SHIFT + b * N + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(SCALE + b * N + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(MEAN + row, mean)
        tl.store(RSTD + row, rstd)
        tl.store(Y + row * stride + cols, xc * rstd * (1.0 + sc) + sh, mask=mask)

    @triton.jit
    def _lnmod_bwd(DY, X, SCALE, MEAN, RSTD, DX, stride, N, T, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        b = row // T
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        dy = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(SCALE + b * N + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(MEAN + row)
        rstd = tl.load(RSTD + row)
        xhat = tl.where(mask, (x - mean) * rstd, 0.0)
        g = tl.where(mask, dy * (1.0 + sc), 0.0)
        c1 = tl.sum(g, axis=0) / N
        c2 = tl.sum(g * xhat, axis=0) / N
        tl.store(DX + row * stride + cols, rstd * (g - c1 - xhat * c2), mask=mask)


def _block(n: int) -> int:
    b = 1
    while b < n:
        b *= 2
    if b > 65536:
        raise ValueError("dimensão grande demais para um bloco Triton")
    return b


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        rows, n = x2.shape
        y = torch.empty_like(x2)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        _rms_fwd[(rows,)](x2, weight.contiguous(), y, rstd, x2.stride(0), n, eps, BLOCK=_block(n))
        ctx.save_for_backward(x2, weight, rstd)
        ctx.shape = shape
        return y.reshape(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, rstd = ctx.saved_tensors
        dy2 = dy.reshape(x2.shape).contiguous()
        rows, n = x2.shape
        dx = torch.empty_like(x2)
        _rms_bwd[(rows,)](dy2, x2, weight.contiguous(), rstd, dx, x2.stride(0), n, BLOCK=_block(n))
        dw = (dy2.float() * x2.float() * rstd[:, None]).sum(0).to(weight.dtype)
        return dx.reshape(ctx.shape), dw, None


class _LNModulate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, shift, scale, eps):
        B, T, D = x.shape
        x2 = x.contiguous().reshape(B * T, D)
        y = torch.empty_like(x2)
        mean = torch.empty(B * T, device=x.device, dtype=torch.float32)
        rstd = torch.empty_like(mean)
        sh, sc = shift.contiguous(), scale.contiguous()
        _lnmod_fwd[(B * T,)](x2, sh, sc, y, mean, rstd, x2.stride(0), D, T, eps, BLOCK=_block(D))
        ctx.save_for_backward(x2, sc, mean, rstd)
        ctx.dims = (B, T, D)
        ctx.shift_dtype = shift.dtype
        return y.reshape(B, T, D)

    @staticmethod
    def backward(ctx, dy):
        x2, sc, mean, rstd = ctx.saved_tensors
        B, T, D = ctx.dims
        dy2 = dy.contiguous().reshape(B * T, D)
        dx = torch.empty_like(x2)
        _lnmod_bwd[(B * T,)](dy2, x2, sc, mean, rstd, dx, x2.stride(0), D, T, BLOCK=_block(D))
        xhat = (x2.float() - mean[:, None]) * rstd[:, None]
        dyf = dy2.float().reshape(B, T, D)
        dshift = dyf.sum(1).to(ctx.shift_dtype)
        dscale = (dyf * xhat.reshape(B, T, D)).sum(1).to(sc.dtype)
        return dx.reshape(B, T, D), dshift, dscale, None


def rms_norm(x, weight, eps: float = 1e-6):
    return _RMSNorm.apply(x, weight, eps)


def ln_modulate(x, shift, scale, eps: float = 1e-6):
    return _LNModulate.apply(x, shift, scale, eps)
