#include "fsae_cutcell_srd.inc"
#include "fsae_ext.h"
#include <cuda_runtime.h>

namespace {
struct ExtDevPool {
  void *ptr = nullptr;
  size_t cap = 0;
  int dev = -1;

  void *acquire(size_t need, cudaError_t *rc_out) {
    int cur = 0;
    *rc_out = cudaGetDevice(&cur);
    if (*rc_out)
      return nullptr;
    if (ptr && cur == dev && need <= cap)
      return ptr;
    if (ptr) {
      if (dev >= 0 && dev != cur)
        cudaSetDevice(dev);
      cudaFree(ptr);
      if (dev >= 0 && dev != cur)
        cudaSetDevice(cur);
      ptr = nullptr;
      cap = 0;
    }
    *rc_out = cudaMalloc(&ptr, need);
    if (*rc_out) {
      ptr = nullptr;
      cap = 0;
      return nullptr;
    }
    cap = need;
    dev = cur;
    return ptr;
  }
};
thread_local ExtDevPool g_ext_pool;
} // namespace

#define GPU(name, T, op, ni, no)                                               \
  __global__ void __launch_bounds__(128) op##_kernel(                          \
      int n, int mode, double rho, double mu, const T *in, T *out) {           \
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;                          \
    if (i < (size_t)n)                                                         \
      op(mode, rho, mu, in + ni * i, out + no * i);                            \
  }                                                                            \
  extern "C" int name(int n, int mode, double rho, double mu, const T *in,     \
                      T *out) {                                                \
    if (n < 0 || !in || !out || !(rho > 0 && mu > 0))                          \
      return -1;                                                               \
    if (!n)                                                                    \
      return 0;                                                                \
    size_t bytes = sizeof(T) * (size_t)n;                                      \
    cudaError_t rc = cudaSuccess;                                              \
    T *buf = (T *)g_ext_pool.acquire((size_t)(ni + no) * bytes, &rc);          \
    if (rc || !buf)                                                            \
      return rc ? (int)rc : -1;                                                \
    T *dst = buf + (size_t)n * ni;                                             \
    rc = cudaMemcpy(buf, in, (size_t)ni * bytes, cudaMemcpyHostToDevice);      \
    if (!rc) {                                                                 \
      op##_kernel<<<(n + 127u) / 128, 128>>>(n, mode, rho, mu, buf, dst);      \
      rc = cudaGetLastError();                                                 \
    }                                                                          \
    if (!rc)                                                                   \
      rc = cudaMemcpy(out, dst, (size_t)no * bytes, cudaMemcpyDeviceToHost);   \
    return (int)rc;                                                            \
  }
GPU(fsae_darcy_forchheimer_sink_cuda, double, sink64, 9, 3)
GPU(fsae_darcy_forchheimer_sink_cuda_f32, float, sink32, 9, 3)
GPU(fsae_wall_law_ac_fr_rhs_cuda, double, wall64, 4, 4)
GPU(fsae_wall_law_ac_fr_rhs_cuda_f32, float, wall32, 4, 4)

GPU(fsae_cutcell_geom_vjp_cuda, double, geom64, 18, 9)
GPU(fsae_offwall_wall_model_cuda, double, offwall64, 8, 4)
GPU(fsae_cutcell_geom_vjp_cuda_f32, float, geom32, 18, 9)
GPU(fsae_offwall_wall_model_cuda_f32, float, offwall32, 8, 4)

extern "C" int fsae_offwall_wall_model_cuda_dev(int n, int mode, double rho,
                                                double mu, const double *d_in,
                                                double *d_out, void *stream) {
  if (n < 0 || !(rho > 0 && mu > 0))
    return -1;
  if (!n)
    return 0;
  if (!d_in || !d_out)
    return -1;
  offwall64_kernel<<<(n + 127u) / 128, 128, 0, (cudaStream_t)stream>>>(
      n, mode, rho, mu, d_in, d_out);
  return (int)cudaGetLastError();
}

extern "C" int fsae_local_bytes(void) {
  cudaFuncAttributes attr;
  int total = fsae_srd_local_bytes();
  if (total < 0)
    return -1;
#define CHECK(k)                                                               \
  if (cudaFuncGetAttributes(&attr, k))                                         \
    return -1;                                                                 \
  total += attr.localSizeBytes;
  CHECK(geom64_kernel)
  CHECK(geom32_kernel)
  CHECK(sink64_kernel)
  CHECK(sink32_kernel)
  CHECK(wall64_kernel)
  CHECK(wall32_kernel)
  CHECK(offwall64_kernel)
  CHECK(offwall32_kernel)
  return total;
}
