// VisionEngine: extensão C++ (CPU) com chamada para os kernels CUDA quando
// compilada com -DWITH_CUDA. Operações: RoPE (rotação de pares) e SwiGLU,
// ida e volta. A parte CUDA mora em visionengine_ops_kernels.cu e não usa
// cabeçalhos do PyTorch, para poder ser compilada e conferida sozinha.
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <cmath>

#ifdef WITH_CUDA
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
void ve_rope_launch(int dtype, const void* x, const float* cs, const float* sn, void* y,
                    long rows, long n, long half, bool inverse, cudaStream_t stream);
void ve_swiglu_fwd_launch(int dtype, const void* a, const void* b, void* y, long numel, cudaStream_t stream);
void ve_swiglu_bwd_launch(int dtype, const void* dy, const void* a, const void* b, void* da, void* db,
                          long numel, cudaStream_t stream);

static int dtype_code(const at::Tensor& t) {
  if (t.scalar_type() == at::kFloat) return 0;
  if (t.scalar_type() == at::kHalf) return 1;
  if (t.scalar_type() == at::kBFloat16) return 2;
  TORCH_CHECK(false, "visionengine_ops: dtype não suportado na GPU");
  return -1;
}
#endif

// x: [..., N, D] contíguo; cos/sin: [N, D/2] float32. inverse=true gira para trás (gradiente).
at::Tensor rope(at::Tensor x, at::Tensor cos, at::Tensor sin, bool inverse) {
  TORCH_CHECK(x.dim() >= 2, "rope: x precisa de pelo menos 2 dimensões");
  x = x.contiguous();
  const long d = x.size(-1), n = x.size(-2), half = d / 2;
  TORCH_CHECK(d > 0 && n > 0 && d % 2 == 0, "rope: dimensão vazia ou ímpar");
  TORCH_CHECK(cos.dim() == 2 && cos.size(0) == n && cos.size(1) == half && sin.sizes() == cos.sizes(),
              "rope: cos/sin com forma errada");
  auto cs = cos.to(x.device(), at::kFloat).contiguous();
  auto sn = sin.to(x.device(), at::kFloat).contiguous();
  const long rows = x.numel() / (n * d);
  auto y = at::empty_like(x);
#ifdef WITH_CUDA
  if (x.is_cuda()) {
    const c10::cuda::CUDAGuard guard(x.device());
    ve_rope_launch(dtype_code(x), x.data_ptr(), cs.data_ptr<float>(), sn.data_ptr<float>(), y.data_ptr(),
                   rows, n, half, inverse, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
  }
#endif
  TORCH_CHECK(!x.is_cuda(), "rope: extensão compilada sem CUDA");
  const float sign = inverse ? -1.f : 1.f;
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "ve_rope_cpu", [&] {
    const scalar_t* xp = x.data_ptr<scalar_t>();
    scalar_t* yp = y.data_ptr<scalar_t>();
    const float* cp = cs.data_ptr<float>();
    const float* sp = sn.data_ptr<float>();
    at::parallel_for(0, rows * n, 64, [&](int64_t begin, int64_t end) {
      for (int64_t rt = begin; rt < end; ++rt) {
        const int64_t t = rt % n;
        for (int64_t i = 0; i < half; ++i) {
          const float c = cp[t * half + i], s = sp[t * half + i] * sign;
          const int64_t o = (rt * half + i) * 2;
          const float x0 = static_cast<float>(xp[o]), x1 = static_cast<float>(xp[o + 1]);
          yp[o] = static_cast<scalar_t>(x0 * c - x1 * s);
          yp[o + 1] = static_cast<scalar_t>(x0 * s + x1 * c);
        }
      }
    });
  });
  return y;
}

static inline float sigmoidf(float v) { return 1.f / (1.f + std::exp(-v)); }

at::Tensor swiglu_fwd(at::Tensor a, at::Tensor b) {
  TORCH_CHECK(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() && a.device() == b.device(),
              "swiglu: a e b diferentes");
  a = a.contiguous(); b = b.contiguous();
  auto y = at::empty_like(a);
  const long numel = a.numel();
#ifdef WITH_CUDA
  if (a.is_cuda()) {
    const c10::cuda::CUDAGuard guard(a.device());
    ve_swiglu_fwd_launch(dtype_code(a), a.data_ptr(), b.data_ptr(), y.data_ptr(), numel, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
  }
#endif
  TORCH_CHECK(!a.is_cuda(), "swiglu: extensão compilada sem CUDA");
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, a.scalar_type(), "ve_swiglu_fwd_cpu", [&] {
    const scalar_t* ap = a.data_ptr<scalar_t>();
    const scalar_t* bp = b.data_ptr<scalar_t>();
    scalar_t* yp = y.data_ptr<scalar_t>();
    at::parallel_for(0, numel, 4096, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        const float av = static_cast<float>(ap[i]);
        yp[i] = static_cast<scalar_t>(av * sigmoidf(av) * static_cast<float>(bp[i]));
      }
    });
  });
  return y;
}

std::vector<at::Tensor> swiglu_bwd(at::Tensor dy, at::Tensor a, at::Tensor b) {
  TORCH_CHECK(a.sizes() == b.sizes() && a.sizes() == dy.sizes() &&
              a.scalar_type() == b.scalar_type() && a.scalar_type() == dy.scalar_type() &&
              a.device() == b.device() && a.device() == dy.device(), "swiglu: gradiente incompatível");
  dy = dy.contiguous(); a = a.contiguous(); b = b.contiguous();
  auto da = at::empty_like(a);
  auto db = at::empty_like(b);
  const long numel = a.numel();
#ifdef WITH_CUDA
  if (a.is_cuda()) {
    const c10::cuda::CUDAGuard guard(a.device());
    ve_swiglu_bwd_launch(dtype_code(a), dy.data_ptr(), a.data_ptr(), b.data_ptr(), da.data_ptr(), db.data_ptr(),
                         numel, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {da, db};
  }
#endif
  TORCH_CHECK(!a.is_cuda(), "swiglu: extensão compilada sem CUDA");
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, a.scalar_type(), "ve_swiglu_bwd_cpu", [&] {
    const scalar_t* gp = dy.data_ptr<scalar_t>();
    const scalar_t* ap = a.data_ptr<scalar_t>();
    const scalar_t* bp = b.data_ptr<scalar_t>();
    scalar_t* dap = da.data_ptr<scalar_t>();
    scalar_t* dbp = db.data_ptr<scalar_t>();
    at::parallel_for(0, numel, 4096, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        const float g = static_cast<float>(gp[i]), av = static_cast<float>(ap[i]), bv = static_cast<float>(bp[i]);
        const float s = sigmoidf(av);
        dap[i] = static_cast<scalar_t>(g * bv * s * (1.f + av * (1.f - s)));
        dbp[i] = static_cast<scalar_t>(g * av * s);
      }
    });
  });
  return {da, db};
}

bool has_cuda() {
#ifdef WITH_CUDA
  return true;
#else
  return false;
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rope", &rope, "RoPE: gira pares (2i, 2i+1) do último eixo");
  m.def("swiglu_fwd", &swiglu_fwd, "SwiGLU: silu(a) * b");
  m.def("swiglu_bwd", &swiglu_bwd, "Gradiente do SwiGLU");
  m.def("has_cuda", &has_cuda, "Compilada com CUDA?");
}
