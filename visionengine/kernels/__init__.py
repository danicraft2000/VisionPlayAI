"""Operações aceleradas com três caminhos: Triton, extensão C++/CUDA e PyTorch puro.

VISIONENGINE_KERNELS escolhe o caminho:
  auto   (padrão) Triton para as normalizações e extensão CUDA para RoPE e
         SwiGLU quando o tensor está na GPU; PyTorch puro no resto.
  torch  só PyTorch puro (referência, funciona em qualquer lugar).
  triton força Triton nas normalizações (na CPU só com TRITON_INTERPRET=1).
  cuda   força a extensão C++/CUDA (na CPU usa a versão C++ compilada).
Se um caminho acelerado falhar ao carregar, o PyTorch puro assume sozinho.
"""
from __future__ import annotations

import os
import warnings

import torch
import torch.nn.functional as F

MODE = os.environ.get("VISIONENGINE_KERNELS", "auto").lower()
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


# ---------- referências em PyTorch puro ----------
def rms_norm_ref(x, weight, eps: float = 1e-6):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def ln_modulate_ref(x, shift, scale, eps: float = 1e-6):
    """LayerNorm sem pesos seguido de x*(1+scale)+shift. x [B,T,D]; shift/scale [B,D]."""
    y = F.layer_norm(x.float(), (x.shape[-1],), eps=eps)
    return (y * (1 + scale.float()[:, None]) + shift.float()[:, None]).to(x.dtype)


def swiglu_ref(a, b):
    return F.silu(a) * b


def rope_ref(x, cos, sin):
    """Gira pares (2i, 2i+1) do último eixo. x [..., N, D]; cos/sin [N, D/2]."""
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    y = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
    return y.reshape(x.shape).to(x.dtype)


# ---------- disponibilidade ----------
_triton = None
_ext = False  # False = ainda não tentou; None = indisponível


def triton_mod():
    global _triton
    if _triton is None:
        try:
            from . import triton_norm
            _triton = triton_norm if triton_norm.AVAILABLE else False
        except Exception as e:  # pragma: no cover - depende da máquina
            warnings.warn(f"Triton indisponível, usando PyTorch puro: {e}")
            _triton = False
    return _triton or None


def ext_mod():
    global _ext
    if _ext is False:
        from .cuda_ext import load_extension
        _ext = load_extension()
    return _ext


def _use_triton(x) -> bool:
    if MODE == "torch" or MODE == "cuda":
        return False
    if not (x.is_cuda or (INTERPRET and MODE == "triton")):
        return False
    return triton_mod() is not None


def _use_ext(x) -> bool:
    if MODE == "torch" or MODE == "triton":
        return False
    if MODE == "auto" and not x.is_cuda:
        return False
    return ext_mod() is not None


# ---------- operações públicas ----------
def rms_norm(x, weight, eps: float = 1e-6):
    if _use_triton(x):
        return triton_mod().rms_norm(x, weight, eps)
    return rms_norm_ref(x, weight, eps)


def ln_modulate(x, shift, scale, eps: float = 1e-6):
    if _use_triton(x):
        return triton_mod().ln_modulate(x, shift, scale, eps)
    return ln_modulate_ref(x, shift, scale, eps)


def swiglu(a, b):
    if _use_ext(a):
        from .cuda_ext import swiglu as ext_swiglu
        return ext_swiglu(a, b)
    return swiglu_ref(a, b)


def rope(x, cos, sin):
    if _use_ext(x):
        from .cuda_ext import rope as ext_rope
        return ext_rope(x, cos, sin)
    return rope_ref(x, cos, sin)


def status() -> dict:
    """Resumo para o comando `gpu`."""
    tri = None
    try:
        import triton  # noqa: F401
        tri = triton.__version__
    except Exception:
        pass
    return {"mode": MODE, "triton": tri, "cuda": torch.cuda.is_available(), "interpret": INTERPRET}
