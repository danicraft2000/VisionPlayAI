"""Teste obrigatório do caminho CUDA do Colab. Nunca substitui GPU por CPU."""
from __future__ import annotations

import json
import os

import torch

from . import kernels
from .train import common as C


def _check_kernel(name, fn, reference, args):
    """Mesmo gradiente de saída para a implementação acelerada e a referência."""
    out = fn(*args)
    expected = reference(*args)
    dy = torch.randn_like(out)
    grads = torch.autograd.grad(out, args, dy)
    ref_grads = torch.autograd.grad(expected, args, dy)
    for a, b in zip((out, *grads), (expected, *ref_grads)):
        if not a.is_cuda or not torch.isfinite(a).all():
            raise RuntimeError(f"{name} não produziu valores finitos na GPU")
        torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
    return max(float((a - b).abs().max()) for a, b in zip((out, *grads), (expected, *ref_grads)))


def verify_cuda() -> dict:
    """Exige GPU NVIDIA, AMP, Triton e extensão CUDA. Devolve apenas medições desta sessão."""
    if not torch.version.cuda or not torch.cuda.is_available() or not torch.cuda.device_count():
        raise RuntimeError("CUDA indisponível. No Colab, selecione Ambiente de execução → Alterar tipo de "
                           "ambiente de execução → GPU. Sem uma GPU NVIDIA alocada o treino não inicia.")
    if kernels.MODE != "auto" or kernels.INTERPRET or os.getenv("TRITON_INTERPRET") == "1":
        raise RuntimeError("Use VISIONENGINE_KERNELS=auto e desative TRITON_INTERPRET antes de iniciar o Python.")
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = C.amp_dtype("auto", device)
    prop = torch.cuda.get_device_properties(device)
    torch.cuda.reset_peak_memory_stats(device)
    x = torch.randn(64, 64, device=device, requires_grad=True)
    with torch.autocast("cuda", dtype=dtype):
        y = x @ x.T
        loss = y.float().square().mean()
    loss.backward()
    if not (y.is_cuda and y.dtype == dtype and x.grad.is_cuda and torch.isfinite(x.grad).all()
            and x.grad.abs().sum() > 0):
        raise RuntimeError("Falha no produto matricial ou no gradiente em precisão mista CUDA")

    ext = kernels.ext_mod()
    if ext is None or not ext.has_cuda():
        raise RuntimeError("Extensão C++/CUDA inativa. Verifique nvcc, CUDA_HOME, g++ e ninja.")
    if kernels.triton_mod() is None:
        raise RuntimeError("Triton inativo. Use o Triton compatível com o PyTorch do ambiente.")

    def rand(*shape):
        return torch.randn(*shape, device=device, requires_grad=True)

    a = rand(2, 7, 96)
    angle = torch.randn(7, 48, device=device)
    cs, sn = angle.cos(), angle.sin()
    errors = {
        "rms_norm": _check_kernel("RMSNorm", kernels.rms_norm, kernels.rms_norm_ref, (a, rand(96))),
        "ln_modulate": _check_kernel("adaLN", kernels.ln_modulate, kernels.ln_modulate_ref,
                                     (a, rand(2, 96), rand(2, 96))),
        "rope": _check_kernel("RoPE", lambda v: kernels.rope(v, cs, sn),
                              lambda v: kernels.rope_ref(v, cs, sn), (a,)),
        "swiglu": _check_kernel("SwiGLU", kernels.swiglu, kernels.swiglu_ref, (a, rand(*a.shape))),
    }
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return {"device": str(device), "gpu": prop.name, "capability": f"{prop.major}.{prop.minor}",
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "triton": kernels.status()["triton"],
            "extension": ext.__name__, "amp": str(y.dtype), "grad_norm": float(x.grad.norm()),
            "kernel_max_abs_error": errors, "vram_free": free, "vram_total": total,
            "peak_allocated": torch.cuda.max_memory_allocated(device)}


if __name__ == "__main__":
    print(json.dumps(verify_cuda(), indent=2))
