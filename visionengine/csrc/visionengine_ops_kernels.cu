// VisionEngine: kernels CUDA escritos do zero para RoPE e SwiGLU.
// Sem cabeçalhos do PyTorch: recebem ponteiros crus e um código de dtype
// (0 = float32, 1 = float16, 2 = bfloat16). As contas são feitas em float32.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

template <typename T> __device__ __forceinline__ float to_f(T v);
template <> __device__ __forceinline__ float to_f<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T from_f(float v);
template <> __device__ __forceinline__ float from_f<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_f<__half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float sigmoid_f(float v) { return 1.f / (1.f + __expf(-v)); }

// x e y: [rows, n, 2*half] contíguos. Cada thread gira um par.
template <typename T>
__global__ void rope_kernel(const T* __restrict__ x, const float* __restrict__ cs, const float* __restrict__ sn,
                            T* __restrict__ y, long rows, long n, long half, float sign) {
  const long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (idx >= rows * n * half) return;
  const long i = idx % half;
  const long t = (idx / half) % n;
  const float c = cs[t * half + i];
  const float s = sn[t * half + i] * sign;
  const long o = idx * 2;
  const float x0 = to_f(x[o]), x1 = to_f(x[o + 1]);
  y[o] = from_f<T>(x0 * c - x1 * s);
  y[o + 1] = from_f<T>(x0 * s + x1 * c);
}

template <typename T>
__global__ void swiglu_fwd_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ y, long numel) {
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < numel; i += (long)blockDim.x * gridDim.x) {
    const float av = to_f(a[i]);
    y[i] = from_f<T>(av * sigmoid_f(av) * to_f(b[i]));
  }
}

template <typename T>
__global__ void swiglu_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ a, const T* __restrict__ b,
                                  T* __restrict__ da, T* __restrict__ db, long numel) {
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < numel; i += (long)blockDim.x * gridDim.x) {
    const float g = to_f(dy[i]), av = to_f(a[i]), bv = to_f(b[i]);
    const float s = sigmoid_f(av);
    da[i] = from_f<T>(g * bv * s * (1.f + av * (1.f - s)));
    db[i] = from_f<T>(g * av * s);
  }
}

static inline unsigned int grid_for(long total, int threads, long cap) {
  long blocks = (total + threads - 1) / threads;
  if (blocks < 1) blocks = 1;
  if (cap > 0 && blocks > cap) blocks = cap;
  return (unsigned int)blocks;
}

void ve_rope_launch(int dtype, const void* x, const float* cs, const float* sn, void* y,
                    long rows, long n, long half, bool inverse, cudaStream_t stream) {
  const long total = rows * n * half;
  if (total == 0) return;
  const int threads = 256;
  const unsigned int blocks = grid_for(total, threads, 0);
  const float sign = inverse ? -1.f : 1.f;
  switch (dtype) {
    case 0: rope_kernel<float><<<blocks, threads, 0, stream>>>((const float*)x, cs, sn, (float*)y, rows, n, half, sign); break;
    case 1: rope_kernel<__half><<<blocks, threads, 0, stream>>>((const __half*)x, cs, sn, (__half*)y, rows, n, half, sign); break;
    default: rope_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>((const __nv_bfloat16*)x, cs, sn, (__nv_bfloat16*)y, rows, n, half, sign); break;
  }
}

void ve_swiglu_fwd_launch(int dtype, const void* a, const void* b, void* y, long numel, cudaStream_t stream) {
  if (numel == 0) return;
  const int threads = 256;
  const unsigned int blocks = grid_for(numel, threads, 65535);
  switch (dtype) {
    case 0: swiglu_fwd_kernel<float><<<blocks, threads, 0, stream>>>((const float*)a, (const float*)b, (float*)y, numel); break;
    case 1: swiglu_fwd_kernel<__half><<<blocks, threads, 0, stream>>>((const __half*)a, (const __half*)b, (__half*)y, numel); break;
    default: swiglu_fwd_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>((const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (__nv_bfloat16*)y, numel); break;
  }
}

void ve_swiglu_bwd_launch(int dtype, const void* dy, const void* a, const void* b, void* da, void* db,
                          long numel, cudaStream_t stream) {
  if (numel == 0) return;
  const int threads = 256;
  const unsigned int blocks = grid_for(numel, threads, 65535);
  switch (dtype) {
    case 0: swiglu_bwd_kernel<float><<<blocks, threads, 0, stream>>>((const float*)dy, (const float*)a, (const float*)b, (float*)da, (float*)db, numel); break;
    case 1: swiglu_bwd_kernel<__half><<<blocks, threads, 0, stream>>>((const __half*)dy, (const __half*)a, (const __half*)b, (__half*)da, (__half*)db, numel); break;
    default: swiglu_bwd_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>((const __nv_bfloat16*)dy, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (__nv_bfloat16*)da, (__nv_bfloat16*)db, numel); break;
  }
}
