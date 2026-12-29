#include "fsae_cutcell_srd.h"
#include "fsae_cutcell_srd.inc"
#include <cuda_runtime.h>
#include <math.h>

namespace {
struct SrdDevPool {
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
thread_local SrdDevPool g_srd_pool;
} // namespace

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
    size_t bytes = sizeof(T) * (size_t)n * (size_t)width,                      \
           wb = sizeof(double) * (size_t)n,                                    \
           gb = 2 * sizeof(int) * ((size_t)n + 1ULL + (size_t)nnz);            \
    size_t wb_pad = (wb + 15ULL) & ~15ULL;                                     \
    size_t gb_pad = (gb + 15ULL) & ~15ULL;                                     \
    cudaError_t rc = cudaSuccess;                                              \
    char *raw = (char *)g_srd_pool.acquire(wb_pad + gb_pad + 2 * bytes, &rc);  \
    if (rc || !raw)                                                            \
      return rc ? (int)rc : -1;                                                \
    double *w = (double *)raw;                                                 \
    int *g = (int *)(raw + wb_pad);                                            \
    T *v = (T *)(raw + wb_pad + gb_pad);                                       \
    T *q = v + (size_t)n * (size_t)width;                                      \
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
    return (int)rc;                                                            \
  }                                                                            \
  extern "C" int fsae_delta_srd_step##S(                                       \
      int n, int width, int nnz, const int *graph, const double *weights,      \
      const T *delta, T *out) {                                                \
    return fsae_weighted_srd_step##S(n, width, nnz, graph, weights, delta,     \
                                     out);                                     \
  }
GPU_SRD(double, _cuda, gather64)
GPU_SRD(float, _cuda_f32, gather32)

__global__ void __launch_bounds__(128)
ac_filter_kernel(int nf, const int *faces, const double *state,
                 double *filter) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nf)
    return;
  int l = 4 * faces[3 * i];
  int r = 4 * faces[3 * i + 1];
  for (int j = 0; j < 4; j++) {
    double diff = (state[l + j] - state[r + j]) / 6.0;
    atomicAdd(&filter[l + j], diff);
    atomicAdd(&filter[r + j], -diff);
  }
}

__global__ void __launch_bounds__(128)
ac_faces_kernel(int nf, double c, double nu, double dissipation,
                const int *faces, const double *metrics, const double *state,
                double *rhs, const double *jump) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nf)
    return;
  const int *f = faces + 3 * i;
  const double *m = metrics + 3 * i;
  int l = f[0] * 4;
  int r = f[1] * 4;
  int fdir = f[2];
  int k = fdir < 0 ? -fdir : fdir;
  double s = fdir > 0 ? 1.0 : -1.0;
  double area = m[0];
  double d = m[1];
  double lm = m[2];
  if (k < 1 || k > 3 || !(d > 0.0))
    return;
  const double *a = state + l;
  const double *b = state + r;
  double un =
      0.5 * (s * (a[k] + b[k]) - dissipation * (jump[r] - jump[l]) / c);
  double p = 0.5 * (s * (a[0] + b[0]) -
                    dissipation * c * (jump[r + k] - jump[l + k]));
  double dx = b[1] - a[1], dy = b[2] - a[2], dz = b[3] - a[3];
  double visc = (nu + lm * lm * sqrt(dx * dx + dy * dy + dz * dz) / d) / d;
  double mass = area * un * c * c;
  atomicAdd(&rhs[l], -mass);
  atomicAdd(&rhs[r], mass);
  for (int j = 1; j <= 3; j++) {
    double flux = area * (0.5 * un * (a[j] + b[j]) -
                          0.5 * dissipation * fabs(un) *
                              (jump[r + j] - jump[l + j]) -
                          visc * (b[j] - a[j]) + (j == k ? p : 0.0));
    atomicAdd(&rhs[l + j], -flux);
    atomicAdd(&rhs[r + j], flux);
  }
}

extern "C" int fsae_ac_faces_cuda_dev(int nf, double c, double nu,
                                      double dissipation, const int *d_faces,
                                      const double *d_metrics,
                                      const double *d_state, double *d_rhs,
                                      double *d_filter, void *stream) {
  if (nf < 0 || !(c > 0.0) || !(nu >= 0.0) || !(dissipation >= 0.0))
    return -1;
  if (nf == 0)
    return 0;
  if (!d_faces || !d_metrics || !d_state || !d_rhs)
    return -1;
  cudaStream_t st = (cudaStream_t)stream;
  if (d_filter) {
    ac_filter_kernel<<<(nf + 127u) / 128, 128, 0, st>>>(nf, d_faces, d_state,
                                                        d_filter);
    cudaError_t rc = cudaGetLastError();
    if (rc)
      return (int)rc;
  }
  const double *jump = d_filter ? d_filter : d_state;
  ac_faces_kernel<<<(nf + 127u) / 128, 128, 0, st>>>(
      nf, c, nu, dissipation, d_faces, d_metrics, d_state, d_rhs, jump);
  return (int)cudaGetLastError();
}

extern "C" int fsae_srd_local_bytes(void) {
  cudaFuncAttributes a, b;
  if (cudaFuncGetAttributes(&a, gather64_kernel) ||
      cudaFuncGetAttributes(&b, gather32_kernel))
    return -1;
  return a.localSizeBytes + b.localSizeBytes;
}
