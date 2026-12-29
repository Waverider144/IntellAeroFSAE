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

__global__ void __launch_bounds__(128)
ac_boundary_kernel(int nb, int farfield, double speed, double c,
                   const int *bnd_ids, const double *bnd_area,
                   const int *bnd_fcode, const double *state, double *rhs) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nb)
    return;
  int cell = bnd_ids[i];
  double area = bnd_area[i];
  int f = bnd_fcode[i];
  int axis = f / 2;
  double sign = (f & 1) ? 1.0 : -1.0;
  const double *st = state + cell * 4;
  if (farfield && f != 4) {
    double normal = st[axis + 1] * sign;
    double target = (axis == 0) ? (speed * sign) : 0.0;
    double un = 0.5 * (normal + target + st[0] / c);
    double p = 0.5 * (st[0] + c * (normal - target));
    double v0 = (un > 0.0) ? st[1] : speed;
    double v1 = (un > 0.0) ? st[2] : 0.0;
    double v2 = (un > 0.0) ? st[3] : 0.0;
    if (axis == 0)
      v0 = un * sign;
    else if (axis == 1)
      v1 = un * sign;
    else
      v2 = un * sign;
    atomicAdd(&rhs[cell * 4 + 0], -area * (c * c) * un);
    atomicAdd(&rhs[cell * 4 + 1], -area * un * v0);
    atomicAdd(&rhs[cell * 4 + 2], -area * un * v1);
    atomicAdd(&rhs[cell * 4 + 3], -area * un * v2);
    atomicAdd(&rhs[cell * 4 + axis + 1], -sign * area * p);
  } else if (f == 0) {
    atomicAdd(&rhs[cell * 4 + 0], area * (c * c) * speed);
    atomicAdd(&rhs[cell * 4 + 1], area * (speed * speed + st[0]));
  } else if (f == 1) {
    double q = area * st[1];
    atomicAdd(&rhs[cell * 4 + 0], -q * (c * c));
    atomicAdd(&rhs[cell * 4 + 1], -q * st[1]);
    atomicAdd(&rhs[cell * 4 + 2], -q * st[2]);
    atomicAdd(&rhs[cell * 4 + 3], -q * st[3]);
  } else {
    atomicAdd(&rhs[cell * 4 + axis + 1], -sign * area * st[0]);
  }
}

extern "C" int fsae_ac_boundary_cuda_dev(int nb, int farfield, double speed,
                                         double c, const int *d_bnd_ids,
                                         const double *d_bnd_area,
                                         const int *d_bnd_fcode,
                                         const double *d_state, double *d_rhs,
                                         void *stream) {
  if (nb < 0)
    return -1;
  if (nb == 0)
    return 0;
  if (!d_bnd_ids || !d_bnd_area || !d_bnd_fcode || !d_state || !d_rhs)
    return -1;
  ac_boundary_kernel<<<(nb + 127u) / 128, 128, 0, (cudaStream_t)stream>>>(
      nb, farfield, speed, c, d_bnd_ids, d_bnd_area, d_bnd_fcode, d_state,
      d_rhs);
  return (int)cudaGetLastError();
}

__global__ void __launch_bounds__(128)
wm_gather_kernel(int n, int k_nn, const int *ref_cells,
                 const double *ref_weights, const double *state, double *wm_in,
                 double ground_speed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if (k_nn <= 0) {
    int c = ref_cells[i];
    wm_in[i * 8 + 0] = state[c * 4 + 1] - ground_speed;
    wm_in[i * 8 + 1] = state[c * 4 + 2];
    wm_in[i * 8 + 2] = state[c * 4 + 3];
  } else {
    double u0 = 0.0, u1 = 0.0, u2 = 0.0;
    int base = i * k_nn;
    for (int k = 0; k < k_nn; ++k) {
      int c = ref_cells[base + k];
      double w = ref_weights[base + k];
      u0 += w * state[c * 4 + 1];
      u1 += w * state[c * 4 + 2];
      u2 += w * state[c * 4 + 3];
    }
    wm_in[i * 8 + 0] = u0;
    wm_in[i * 8 + 1] = u1;
    wm_in[i * 8 + 2] = u2;
  }
}

extern "C" int fsae_wm_gather_cuda_dev(int n, int k_nn, const int *d_ref_cells,
                                       const double *d_ref_weights,
                                       const double *d_state, double *d_wm_in,
                                       double ground_speed, void *stream) {
  if (n < 0)
    return -1;
  if (n == 0)
    return 0;
  if (!d_ref_cells || !d_state || !d_wm_in || (k_nn > 0 && !d_ref_weights))
    return -1;
  wm_gather_kernel<<<(n + 127u) / 128, 128, 0, (cudaStream_t)stream>>>(
      n, k_nn, d_ref_cells, d_ref_weights, d_state, d_wm_in, ground_speed);
  return (int)cudaGetLastError();
}

__global__ void __launch_bounds__(128)
wm_scatter_kernel(int n, const int *cell_ids, const double *scale,
                  const double *out_arr, double *rhs) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int c = cell_ids[i];
  double s = scale[i];
  atomicAdd(&rhs[c * 4 + 1], out_arr[i * 4 + 0] * s);
  atomicAdd(&rhs[c * 4 + 2], out_arr[i * 4 + 1] * s);
  atomicAdd(&rhs[c * 4 + 3], out_arr[i * 4 + 2] * s);
}

extern "C" int fsae_wm_scatter_cuda_dev(int n, const int *d_cell_ids,
                                        const double *d_scale,
                                        const double *d_out, double *d_rhs,
                                        void *stream) {
  if (n < 0)
    return -1;
  if (n == 0)
    return 0;
  if (!d_cell_ids || !d_scale || !d_out || !d_rhs)
    return -1;
  wm_scatter_kernel<<<(n + 127u) / 128, 128, 0, (cudaStream_t)stream>>>(
      n, d_cell_ids, d_scale, d_out, d_rhs);
  return (int)cudaGetLastError();
}

__global__ void __launch_bounds__(128)
ibm_rk3_stage_kernel(int n_own, const double *base, const double *rhs,
                     const double *scale, const double *denom_inv,
                     const double *brink_target, const double *blend_state,
                     double blend_alpha, double *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_own)
    return;
  double sc = scale[i];
  double dinv = denom_inv[i];
  int o = i * 4;
  double nxt0 = base[o + 0] + rhs[o + 0] * sc;
  double nxt1 = (base[o + 1] + rhs[o + 1] * sc + brink_target[i * 3 + 0]) * dinv;
  double nxt2 = (base[o + 2] + rhs[o + 2] * sc + brink_target[i * 3 + 1]) * dinv;
  double nxt3 = (base[o + 3] + rhs[o + 3] * sc + brink_target[i * 3 + 2]) * dinv;
  if (blend_state) {
    double c1 = 1.0 - blend_alpha;
    out[o + 0] = c1 * blend_state[o + 0] + blend_alpha * nxt0;
    out[o + 1] = c1 * blend_state[o + 1] + blend_alpha * nxt1;
    out[o + 2] = c1 * blend_state[o + 2] + blend_alpha * nxt2;
    out[o + 3] = c1 * blend_state[o + 3] + blend_alpha * nxt3;
  } else {
    out[o + 0] = nxt0;
    out[o + 1] = nxt1;
    out[o + 2] = nxt2;
    out[o + 3] = nxt3;
  }
}

extern "C" int fsae_ibm_rk3_stage_cuda_dev(int n_own, const double *d_base,
                                           const double *d_rhs,
                                           const double *d_scale,
                                           const double *d_denom_inv,
                                           const double *d_brink_target,
                                           const double *d_blend_state,
                                           double blend_alpha, double *d_out,
                                           void *stream) {
  if (n_own < 0)
    return -1;
  if (n_own == 0)
    return 0;
  if (!d_base || !d_rhs || !d_scale || !d_denom_inv || !d_brink_target ||
      !d_out)
    return -1;
  ibm_rk3_stage_kernel<<<(n_own + 127u) / 128, 128, 0, (cudaStream_t)stream>>>(
      n_own, d_base, d_rhs, d_scale, d_denom_inv, d_brink_target, d_blend_state,
      blend_alpha, d_out);
  return (int)cudaGetLastError();
}

__global__ void __launch_bounds__(128)
cutcell_wall_scale_kernel(int n_tot, const double *state, const double *wall,
                          const double *wall_an, const double *scale,
                          const double *srd_w, double *rhs, double *weighted) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_tot)
    return;
  int o = i * 4;
  double p = state[o + 0];
  double factor = scale[i] * srd_w[i];
  double r0 = rhs[o + 0] + wall[o + 0];
  double r1 = rhs[o + 1] + wall[o + 1] - p * wall_an[i * 3 + 0];
  double r2 = rhs[o + 2] + wall[o + 2] - p * wall_an[i * 3 + 1];
  double r3 = rhs[o + 3] + wall[o + 3] - p * wall_an[i * 3 + 2];
  weighted[o + 0] = r0 * factor;
  weighted[o + 1] = r1 * factor;
  weighted[o + 2] = r2 * factor;
  weighted[o + 3] = r3 * factor;
}

extern "C" int fsae_cutcell_wall_scale_cuda_dev(
    int n_tot, const double *d_state, const double *d_wall,
    const double *d_wall_an, const double *d_scale, const double *d_srd_w,
    double *d_rhs, double *d_weighted, void *stream) {
  if (n_tot < 0)
    return -1;
  if (n_tot == 0)
    return 0;
  if (!d_state || !d_wall || !d_wall_an || !d_scale || !d_srd_w || !d_rhs ||
      !d_weighted)
    return -1;
  cutcell_wall_scale_kernel<<<(n_tot + 127u) / 128, 128, 0,
                              (cudaStream_t)stream>>>(
      n_tot, d_state, d_wall, d_wall_an, d_scale, d_srd_w, d_rhs, d_weighted);
  return (int)cudaGetLastError();
}

__global__ void __launch_bounds__(128)
cutcell_srd_post_kernel(int n_tot, int q_row_stride, int q_col_stride,
                        const double *vhat_inv, double *q_buf) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_tot)
    return;
  double v = vhat_inv[i];
  long long base = (long long)i * q_row_stride;
  for (int j = 0; j < 4; ++j)
    q_buf[base + (long long)j * q_col_stride] *= v;
}

extern "C" int fsae_cutcell_srd_post_cuda_dev(int n_tot, int q_row_stride,
                                              int q_col_stride,
                                              const double *d_vhat_inv,
                                              double *d_q_buf, void *stream) {
  if (n_tot < 0)
    return -1;
  if (n_tot == 0)
    return 0;
  if (!d_vhat_inv || !d_q_buf)
    return -1;
  cutcell_srd_post_kernel<<<(n_tot + 127u) / 128, 128, 0,
                            (cudaStream_t)stream>>>(
      n_tot, q_row_stride, q_col_stride, d_vhat_inv, d_q_buf);
  return (int)cudaGetLastError();
}

__global__ void __launch_bounds__(128)
cutcell_rk3_update_kernel(int n_own, int inc_row_stride, int inc_col_stride,
                          const double *state, const double *s_prev,
                          const double *inc, const double *n_inv,
                          int stage_mode, double *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_own)
    return;
  double ni = n_inv[i];
  int o = i * 4;
  long long ibase = (long long)i * inc_row_stride;
  for (int j = 0; j < 4; ++j) {
    double d = inc[ibase + (long long)j * inc_col_stride] * ni;
    if (stage_mode == 0)
      out[o + j] = d;
    else if (stage_mode == 1)
      out[o + j] = state[o + j] + d;
    else if (stage_mode == 2)
      out[o + j] = 0.75 * state[o + j] + 0.25 * (s_prev[o + j] + d);
    else
      out[o + j] = (state[o + j] + 2.0 * (s_prev[o + j] + d)) / 3.0;
  }
}

extern "C" int fsae_cutcell_rk3_update_cuda_dev(
    int n_own, int inc_row_stride, int inc_col_stride, const double *d_state,
    const double *d_s_prev, const double *d_inc, const double *d_n_inv,
    int stage_mode, double *d_out, void *stream) {
  if (n_own < 0)
    return -1;
  if (n_own == 0)
    return 0;
  if (!d_inc || !d_n_inv || !d_out)
    return -1;
  if (stage_mode >= 1 && !d_state)
    return -1;
  if (stage_mode >= 2 && !d_s_prev)
    return -1;
  cutcell_rk3_update_kernel<<<(n_own + 127u) / 128, 128, 0,
                              (cudaStream_t)stream>>>(
      n_own, inc_row_stride, inc_col_stride, d_state, d_s_prev, d_inc, d_n_inv,
      stage_mode, d_out);
  return (int)cudaGetLastError();
}

__global__ void __launch_bounds__(128)
mrf_coriolis_kernel(int n_mrf, const int *cell_ids, const double *vol,
                    const double *omega, const double *state, double *rhs) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_mrf)
    return;
  int c = cell_ids[i];
  double v = vol[i];
  double wx = omega[i * 3 + 0], wy = omega[i * 3 + 1], wz = omega[i * 3 + 2];
  int o = c * 4;
  double ux = state[o + 1], uy = state[o + 2], uz = state[o + 3];
  rhs[o + 1] -= v * (wy * uz - wz * uy);
  rhs[o + 2] -= v * (wz * ux - wx * uz);
  rhs[o + 3] -= v * (wx * uy - wy * ux);
}

extern "C" int fsae_mrf_coriolis_cuda_dev(int n_mrf, const int *d_cell_ids,
                                          const double *d_vol,
                                          const double *d_omega,
                                          const double *d_state, double *d_rhs,
                                          void *stream) {
  if (n_mrf < 0)
    return -1;
  if (n_mrf == 0)
    return 0;
  if (!d_cell_ids || !d_vol || !d_omega || !d_state || !d_rhs)
    return -1;
  mrf_coriolis_kernel<<<(n_mrf + 127u) / 128, 128, 0, (cudaStream_t)stream>>>(
      n_mrf, d_cell_ids, d_vol, d_omega, d_state, d_rhs);
  return (int)cudaGetLastError();
}

__global__ void __launch_bounds__(128)
porous_implicit_kernel(int n_por, const int *cell_ids, const double *chi,
                       const double *sigma, const double *D_arr,
                       const double *F_arr, const double *body_vel,
                       const double *state_prev, double dt, double nu,
                       double *state_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_por)
    return;
  int c = cell_ids[i];
  int o = c * 4;
  double ch = chi[i];
  double sg = sigma[i];
  double ux_p = state_prev[o + 1], uy_p = state_prev[o + 2], uz_p = state_prev[o + 3];
  double umag = sqrt(ux_p * ux_p + uy_p * uy_p + uz_p * uz_p);
  const double *D = D_arr + i * 9;
  const double *F = F_arr + i * 9;
  double w = dt * ch;
  double diag = 1.0 + dt * sg;
  double a00 = diag + w * (nu * D[0] + 0.5 * umag * F[0]);
  double a01 = w * (nu * D[1] + 0.5 * umag * F[1]);
  double a02 = w * (nu * D[2] + 0.5 * umag * F[2]);
  double a10 = w * (nu * D[3] + 0.5 * umag * F[3]);
  double a11 = diag + w * (nu * D[4] + 0.5 * umag * F[4]);
  double a12 = w * (nu * D[5] + 0.5 * umag * F[5]);
  double a20 = w * (nu * D[6] + 0.5 * umag * F[6]);
  double a21 = w * (nu * D[7] + 0.5 * umag * F[7]);
  double a22 = diag + w * (nu * D[8] + 0.5 * umag * F[8]);

  double b0 = state_out[o + 1] + dt * sg * body_vel[c * 3 + 0];
  double b1 = state_out[o + 2] + dt * sg * body_vel[c * 3 + 1];
  double b2 = state_out[o + 3] + dt * sg * body_vel[c * 3 + 2];

  double c00 = a11 * a22 - a12 * a21;
  double c01 = -(a10 * a22 - a12 * a20);
  double c02 = a10 * a21 - a11 * a20;
  double det = a00 * c00 + a01 * c01 + a02 * c02;
  if (fabs(det) < 1e-30)
    return;
  double inv = 1.0 / det;
  double c10 = -(a01 * a22 - a02 * a21);
  double c11 = a00 * a22 - a02 * a20;
  double c12 = -(a00 * a21 - a01 * a20);
  double c20 = a01 * a12 - a02 * a11;
  double c21 = -(a00 * a12 - a02 * a10);
  double c22 = a00 * a11 - a01 * a10;

  state_out[o + 1] = inv * (c00 * b0 + c10 * b1 + c20 * b2);
  state_out[o + 2] = inv * (c01 * b0 + c11 * b1 + c21 * b2);
  state_out[o + 3] = inv * (c02 * b0 + c12 * b1 + c22 * b2);
}

extern "C" int fsae_porous_implicit_cuda_dev(
    int n_por, const int *d_cell_ids, const double *d_chi,
    const double *d_sigma, const double *d_D, const double *d_F,
    const double *d_body_vel, const double *d_state_prev, double dt, double nu,
    double *d_state_out, void *stream) {
  if (n_por < 0)
    return -1;
  if (n_por == 0)
    return 0;
  if (!d_cell_ids || !d_chi || !d_sigma || !d_D || !d_F || !d_body_vel ||
      !d_state_prev || !d_state_out)
    return -1;
  porous_implicit_kernel<<<(n_por + 127u) / 128, 128, 0,
                           (cudaStream_t)stream>>>(
      n_por, d_cell_ids, d_chi, d_sigma, d_D, d_F, d_body_vel, d_state_prev,
      dt, nu, d_state_out);
  return (int)cudaGetLastError();
}

extern "C" int fsae_srd_local_bytes(void) {
  cudaFuncAttributes a, b;
  if (cudaFuncGetAttributes(&a, gather64_kernel) ||
      cudaFuncGetAttributes(&b, gather32_kernel))
    return -1;
  return a.localSizeBytes + b.localSizeBytes;
}
