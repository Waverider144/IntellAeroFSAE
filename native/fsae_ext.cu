#include "fsae_cutcell_srd.inc"
#include "fsae_ext.h"
#include <cuda_runtime.h>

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
    size_t bytes = sizeof(T) * n;                                              \
    T *buf = nullptr;                                                          \
    cudaError_t rc = cudaMalloc(&buf, (ni + no) * bytes);                      \
    if (rc)                                                                    \
      return rc;                                                               \
    T *dst = buf + (size_t)n * ni;                                             \
    rc = cudaMemcpy(buf, in, ni * bytes, cudaMemcpyHostToDevice);              \
    if (!rc) {                                                                 \
      op##_kernel<<<(n + 127u) / 128, 128>>>(n, mode, rho, mu, buf, dst);      \
      rc = cudaGetLastError();                                                 \
    }                                                                          \
    if (!rc)                                                                   \
      rc = cudaMemcpy(out, dst, no * bytes, cudaMemcpyDeviceToHost);           \
    cudaFree(buf);                                                             \
    return rc;                                                                 \
  }
GPU(fsae_darcy_forchheimer_sink_cuda, double, sink64, 9, 3)
GPU(fsae_darcy_forchheimer_sink_cuda_f32, float, sink32, 9, 3)
GPU(fsae_wall_law_ac_fr_rhs_cuda, double, wall64, 4, 4)
GPU(fsae_wall_law_ac_fr_rhs_cuda_f32, float, wall32, 4, 4)

GPU(fsae_cutcell_geom_vjp_cuda, double, geom64, 18, 9)
GPU(fsae_offwall_wall_model_cuda, double, offwall64, 8, 4)
GPU(fsae_cutcell_geom_vjp_cuda_f32, float, geom32, 18, 9)
GPU(fsae_offwall_wall_model_cuda_f32, float, offwall32, 8, 4)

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
