import os
import shutil
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from visionengine import kernels  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_references_match_manual_math():
    torch.manual_seed(0)
    x, w = torch.randn(2, 5, 16), torch.rand(16) + 0.5
    manual = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
    assert torch.allclose(kernels.rms_norm_ref(x, w), manual, atol=1e-6)
    shift, scale = torch.randn(2, 16), torch.randn(2, 16)
    ln = torch.nn.functional.layer_norm(x, (16,), eps=1e-6)
    assert torch.allclose(kernels.ln_modulate_ref(x, shift, scale), ln * (1 + scale[:, None]) + shift[:, None], atol=1e-5)
    a, b = torch.randn(3, 8), torch.randn(3, 8)
    assert torch.allclose(kernels.swiglu_ref(a, b), torch.nn.functional.silu(a) * b)


def test_rope_ref_rotates_pairs_and_keeps_norm():
    x = torch.randn(1, 2, 6, 8)
    ang = torch.rand(6, 4) * 6.28
    y = kernels.rope_ref(x, ang.cos(), ang.sin())
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert torch.allclose(kernels.rope_ref(x, torch.ones(6, 4), torch.zeros(6, 4)), x)


def test_dispatcher_torch_mode(monkeypatch):
    monkeypatch.setenv("VISIONENGINE_KERNELS", "torch")
    x, w = torch.randn(4, 32), torch.rand(32)
    assert torch.equal(kernels.rms_norm(x, w), kernels.rms_norm_ref(x, w))
    st = kernels.status()
    assert isinstance(st, dict) and st


TRITON_CHECK = r"""
import torch
from visionengine import kernels
from visionengine.kernels import triton_norm as T
assert T.AVAILABLE, "triton indisponível"
torch.manual_seed(0)
x = torch.randn(3, 7, 64, requires_grad=True); w = (torch.rand(64) + .5).requires_grad_()
y = T.rms_norm(x, w); r = kernels.rms_norm_ref(x, w)
g = torch.randn_like(y)
dx, dw = torch.autograd.grad(y, (x, w), g); rx, rw = torch.autograd.grad(r, (x, w), g)
assert (y - r).abs().max() < 1e-4 and (dx - rx).abs().max() < 1e-4 and (dw - rw).abs().max() < 1e-3
sh = torch.randn(3, 64, requires_grad=True); sc = torch.randn(3, 64, requires_grad=True)
y = T.ln_modulate(x, sh, sc); r = kernels.ln_modulate_ref(x, sh, sc); g = torch.randn_like(y)
a = torch.autograd.grad(y, (x, sh, sc), g); b = torch.autograd.grad(r, (x, sh, sc), g)
assert (y - r).abs().max() < 1e-4 and all((u - v).abs().max() < 1e-3 for u, v in zip(a, b))
print("triton ok")
"""


@pytest.mark.slow
def test_triton_kernels_match_reference_in_interpreter():
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, "-c", TRITON_CHECK], capture_output=True, text=True, env=env, timeout=600)
    if "triton indisponível" in r.stderr:
        pytest.skip("triton não carregou")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "triton ok" in r.stdout


@pytest.mark.slow
def test_cpp_extension_matches_reference():
    if not (shutil.which("c++") or shutil.which("g++") or shutil.which("cl")):
        pytest.skip("sem compilador C++")
    pytest.importorskip("ninja")
    from visionengine.kernels import cuda_ext
    mod = cuda_ext.load_extension(force_cpu=True)
    if mod is None:
        pytest.skip("a extensão não compilou nesta máquina")
    torch.manual_seed(0)
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 3e-2)):
        x = torch.randn(2, 3, 10, 16, dtype=dtype, requires_grad=True)
        ang = torch.rand(10, 8) * 6.28
        cos, sin = ang.cos().to(dtype), ang.sin().to(dtype)
        y = cuda_ext.rope(x, cos, sin)
        r = kernels.rope_ref(x, cos, sin)
        assert (y.float() - r.float()).abs().max() < tol
        g = torch.randn_like(y)
        (gx,) = torch.autograd.grad(y, x, g)
        (rx,) = torch.autograd.grad(r, x, g)
        assert (gx.float() - rx.float()).abs().max() < tol
        a = torch.randn(4, 32, dtype=dtype, requires_grad=True)
        b = torch.randn(4, 32, dtype=dtype, requires_grad=True)
        y = cuda_ext.swiglu(a, b)
        r = kernels.swiglu_ref(a, b)
        assert (y.float() - r.float()).abs().max() < tol
        g = torch.randn_like(y)
        ga = torch.autograd.grad(y, (a, b), g)
        gr = torch.autograd.grad(r, (a, b), g)
        assert all((u.float() - v.float()).abs().max() < tol for u, v in zip(ga, gr))
