#include "fsae_cutcell_srd.h"
#include "fsae_cutcell_srd.inc"
#include <cuda_runtime.h>

#define GPU_SRD(T, S, op)                                                      \
  __global__ void __launch_bounds__(128)                                       \
      op##_kernel(int n, int width, const int *graph, const double *weights,   \
                  const T *x, T *out) {                                        \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                             \
    if (i < n)                                                                 \
      op(i, width, n, graph, weights, x, out);                                 \
  }                                                                            \
  extern "C" int fsae_weighted_srd_step##S(                                    \
      int n, int width, int nnz, const int *graph, const double *weights,      \
      const T *x, T *out) {                                                    \
    if (n < 0 || width < 1 || nnz < n || !graph || !weights || !x || !out)     \
      return -1;                                                               \
    if (!n)                                                                    \
      return 0;                                                                \
    size_t bytes = sizeof(T) * n * width, wb = sizeof(double) * n,             \
           gb = 2 * sizeof(int) * (n + 1LL + nnz);                             \
    double *w = nullptr;                                                       \
    cudaError_t rc = cudaMalloc(&w, wb + gb + 2 * bytes);                      \
    if (rc)                                                                    \
      return rc;                                                               \
    int *g = (int *)(w + n);                                                   \
    T *v = (T *)(g + 2 * (n + 1LL + nnz)), *q = v + (size_t)n * width;         \
    rc = cudaMemcpy(w, weights, wb, cudaMemcpyHostToDevice);                   \
    if (!rc)                                                                   \
      rc = cudaMemcpy(g, graph, gb, cudaMemcpyHostToDevice);                   \
    if (!rc)                                                                   \
      rc = cudaMemcpy(v, x, bytes, cudaMemcpyHostToDevice);                    \
    if (!rc) {                                                                 \
      op##_kernel<<<(n + 127u) / 128, 128>>>(n, width, g, w, v, q);            \
      rc = cudaGetLastError();                                                 \
    }                                                                          \
    if (!rc) {                                                                 \
      op##_kernel<<<(n + 127u) / 128, 128>>>(n, width, g + n + 1 + nnz,        \
                                             nullptr, q, v);                   \
      rc = cudaGetLastError();                                                 \
    }                                                                          \
    if (!rc)                                                                   \
      rc = cudaMemcpy(out, v, bytes, cudaMemcpyDeviceToHost);                  \
    cudaFree(w);                                                               \
    return rc;                                                                 \
  }                                                                            \
  extern "C" int fsae_delta_srd_step##S(                                       \
      int n, int width, int nnz, const int *graph, const double *weights,      \
      const T *delta, T *out) {                                                \
    return fsae_weighted_srd_step##S(n, width, nnz, graph, weights, delta,     \
                                     out);                                     \
  }
GPU_SRD(double, _cuda, gather64)
GPU_SRD(float, _cuda_f32, gather32)

extern "C" int fsae_srd_local_bytes(void) {
  cudaFuncAttributes a, b;
  if (cudaFuncGetAttributes(&a, gather64_kernel) ||
      cudaFuncGetAttributes(&b, gather32_kernel))
    return -1;
  return a.localSizeBytes + b.localSizeBytes;
}
