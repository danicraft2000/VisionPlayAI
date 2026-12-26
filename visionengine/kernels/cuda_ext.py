"""Carrega a extensão C++/CUDA (compilada na primeira vez com torch.utils.cpp_extension).

Na GPU NVIDIA compila os kernels .cu; sem CUDA compila só a versão C++ de
CPU. Se não houver compilador, devolve None e o PyTorch puro assume.
"""
from __future__ import annotations

import os
import warnings

import torch

CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "csrc")
_modules = {}


def load_extension(verbose: bool = False, force_cpu: bool = False):
    with_cuda = not force_cpu and torch.cuda.is_available()
    if with_cuda in _modules:
        return _modules[with_cuda]
    try:
        from torch.utils.cpp_extension import CUDA_HOME, load
        if with_cuda and CUDA_HOME is None:
            raise RuntimeError("CUDA Toolkit não encontrado (CUDA_HOME)")
        sources = [os.path.join(CSRC, "visionengine_ops.cpp")]
        if with_cuda:
            sources.append(os.path.join(CSRC, "visionengine_ops_kernels.cu"))
        mod = load(
            name="visionengine_ops_cuda" if with_cuda else "visionengine_ops_cpu",
            sources=sources,
            extra_cflags=["-O3"] + (["-DWITH_CUDA"] if with_cuda else []),
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            with_cuda=with_cuda,
            verbose=verbose,
        )
    except Exception as e:  # pragma: no cover - depende do compilador da máquina
        warnings.warn(f"extensão C++/CUDA indisponível, usando PyTorch puro: {e}")
        mod = None
    _modules[with_cuda] = mod
    return mod


class _Rope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return load_extension().rope(x, cos, sin, False)

    @staticmethod
    def backward(ctx, dy):
        cos, sin = ctx.saved_tensors
        return load_extension().rope(dy.contiguous(), cos, sin, True), None, None


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return load_extension().swiglu_fwd(a, b)

    @staticmethod
    def backward(ctx, dy):
        a, b = ctx.saved_tensors
        da, db = load_extension().swiglu_bwd(dy, a, b)
        return da, db


def rope(x, cos, sin):
    return _Rope.apply(x, cos, sin)


def swiglu(a, b):
    return _SwiGLU.apply(a, b)
