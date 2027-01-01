#include "fsae_octree_fr.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" int fsae_octree_fr_cuda_available(void) { return 1; }

namespace {

constexpr int kMinGPUOrder = 3;
constexpr int kMaxGPUOrder = 4;

__constant__ float c_D[2][25];
__constant__ float c_rL[2][5];
__constant__ float c_rR[2][5];
__constant__ float c_lL[2][5];
__constant__ float c_lR[2][5];
__constant__ float c_w[2][5];

struct OctreeFRContext {
  int device_id = 0;
  int n_elem = 0;
  int owned_count = 0;
  int total_nodes = 0;
  int owned_dofs = 0;
  int node_type = 1;
  int flux_type = 0;
  int turb_model = 1;
  float zeta = 512.0f;
  float nu = 1.5e-5f;
  float rho = 1.204f;
  float inlet_vel[3] = {16.0f, 0.0f, 0.0f};
  float wall_vel[3] = {0.0f, 0.0f, 0.0f};
  float ground_speed = 0.0f;
  float p_out = 0.0f;

  int n_conf = 0;
  int n_bnd = 0;
  int n_mortar = 0;
  int n_mortar_mats = 0;
  int n_ibm = 0;
  int total_ibm_nodes = 0;
  size_t vram_bytes = 0;

  // Element metadata
  int *d_orders = nullptr;
  int *d_node_offsets = nullptr;
  float *d_dxyz = nullptr;
  float *d_inv_J = nullptr;
  float *d_dt_elem = nullptr;

  // Resident field state
  float *d_U = nullptr;
  float *d_U0 = nullptr;
  float *d_RHS = nullptr;
  float *d_flux = nullptr;  // 12 * total_nodes
  float *d_vgrad = nullptr; // 9 * total_nodes
  float *d_nu_eff = nullptr;

  // Topology tables
  int *d_conf_faces = nullptr;
  int *d_bnd_faces = nullptr;
  int *d_mortar_meta = nullptr;
  float *d_mortar_e2m = nullptr;
  float *d_mortar_m2e = nullptr;

  // Sparse Brinkman SDF penalization
  int *d_ibm_elems = nullptr;
  int *d_ibm_node_offsets = nullptr;
  int *d_elem_ibm_idx = nullptr; // length n_elem (-1 if non-IBM)
  float *d_ibm_sigma = nullptr;
  float *d_ibm_solid_vel = nullptr;

  // Explicit LTS / Dual-time BDF2 auxiliary state
  float bdf_inv_dt_b0 = 0.0f;
  int has_bdf_src = 0;
  float *d_bdf_src = nullptr;
  float *d_U_aux = nullptr;
  float *d_F0 = nullptr;
  int *d_sub_ids = nullptr;
  size_t sub_ids_cap = 0;

  // Reduction & halo staging
  int *h_orders = nullptr;
  double *d_res_accum = nullptr;
  double *d_force_accum = nullptr;
  int *d_halo_ids = nullptr;
  int *d_halo_offsets = nullptr;
  float *d_halo_buf = nullptr;
  size_t halo_ids_cap = 0;
  size_t halo_buf_cap = 0;
};

template <typename T>
static cudaError_t dev_alloc(T **ptr, size_t count, size_t *vram_acc) {
  if (count == 0) {
    *ptr = nullptr;
    return cudaSuccess;
  }
  size_t bytes = count * sizeof(T);
  cudaError_t rc = cudaMalloc((void **)ptr, bytes);
  if (rc == cudaSuccess && vram_acc)
    *vram_acc += bytes;
  return rc;
}

template <typename T>
static cudaError_t dev_upload(T **ptr, const T *src, size_t count,
                              size_t *vram_acc) {
  cudaError_t rc = dev_alloc(ptr, count, vram_acc);
  if (rc != cudaSuccess || count == 0 || !src)
    return rc;
  return cudaMemcpy(*ptr, src, count * sizeof(T), cudaMemcpyHostToDevice);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
static __device__ __forceinline__ double atomicAdd_f64(double *address, double val) {
  unsigned long long int *addr_as_ull = (unsigned long long int *)address;
  unsigned long long int old = *addr_as_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(addr_as_ull, assumed,
                    __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
  return __longlong_as_double(old);
}
#else
static __device__ __forceinline__ double atomicAdd_f64(double *address, double val) {
  return atomicAdd(address, val);
}
#endif

static __device__ __forceinline__ int face_vol_idx(int f, int m, int sa, int sb,
                                                   int a) {
  if (f < 2)
    return (a * m + sa) * m + sb;
  if (f < 4)
    return (sa * m + a) * m + sb;
  return (sa * m + sb) * m + a;
}

static __device__ __forceinline__ void
ac_flux_3d(const float u[4], float zeta, float fx[4], float fy[4],
           float fz[4]) {
  const float p = u[0], vx = u[1], vy = u[2], vz = u[3];
  fx[0] = zeta * vx;
  fx[1] = vx * vx + p;
  fx[2] = vx * vy;
  fx[3] = vx * vz;

  fy[0] = zeta * vy;
  fy[1] = vy * vx;
  fy[2] = vy * vy + p;
  fy[3] = vy * vz;

  fz[0] = zeta * vz;
  fz[1] = vz * vx;
  fz[2] = vz * vy;
  fz[3] = vz * vz + p;
}

static __device__ __forceinline__ float
safe_log_up_a(float u, float a, float c2) {
  if (u >= 0.0f)
    return logf(fmaxf(u + a, 1e-30f));
  float denom = fmaxf(a - u, 1e-30f);
  return logf(fmaxf(c2 / denom, 1e-30f));
}

static __device__ __forceinline__ void
ac_riemann_sJ(const float ql[4], const float qr[4], const float n_sJ[3],
              float zeta, int flux_type, float psi[4]) {
  const float sJ = fmaxf(
      sqrtf(n_sJ[0] * n_sJ[0] + n_sJ[1] * n_sJ[1] + n_sJ[2] * n_sJ[2]),
      1e-30f);
  const float inv_sJ = 1.0f / sJ;
  const float nx = n_sJ[0] * inv_sJ;
  const float ny = n_sJ[1] * inv_sJ;
  const float nz = n_sJ[2] * inv_sJ;

  if (flux_type == 1) {
    const float pL = ql[0], pR = qr[0];
    const float uL = ql[1] * nx + ql[2] * ny + ql[3] * nz;
    const float uR = qr[1] * nx + qr[2] * ny + qr[3] * nz;
    const float c2 = zeta;
    const float aL = sqrtf(uL * uL + c2);
    const float aR = sqrtf(uR * uR + c2);
    const float gL_base = uL * (uL + aL) + c2 * safe_log_up_a(uL, aL, c2);
    const float gR_base = uR * (uR - aR) - c2 * safe_log_up_a(uR, aR, c2);
    float u_s = 0.5f * (uL + uR) + (pL - pR) / fmaxf(aL + aR, 1e-30f);

    for (int it = 0; it < 7; ++it) {
      const float a_s = sqrtf(u_s * u_s + c2);
      const float log_s = safe_log_up_a(u_s, a_s, c2);
      float f_LW, df_LW, f_RW, df_RW;
      if (u_s >= uL) {
        f_LW = 0.5f * (u_s * (u_s + a_s) + c2 * log_s - gL_base);
        df_LW = u_s + a_s;
      } else {
        const float u_bar_L = 0.5f * (u_s + uL);
        const float a_til_L = sqrtf(u_bar_L * u_bar_L + c2);
        const float s_m = u_bar_L - a_til_L;
        f_LW = c2 * (uL - u_s) / s_m;
        df_LW = (u_bar_L + a_til_L) * (2.0f * a_til_L + (u_s - uL)) / (2.0f * a_til_L);
      }
      if (u_s <= uR) {
        f_RW = 0.5f * (u_s * (u_s - a_s) - c2 * log_s - gR_base);
        df_RW = u_s - a_s;
      } else {
        const float u_bar_R = 0.5f * (u_s + uR);
        const float a_til_R = sqrtf(u_bar_R * u_bar_R + c2);
        const float s_p = u_bar_R + a_til_R;
        f_RW = c2 * (uR - u_s) / s_p;
        df_RW = (u_bar_R - a_til_R) * (2.0f * a_til_R - (u_s - uR)) / (2.0f * a_til_R);
      }
      const float res = pL - pR - f_LW + f_RW;
      const float jac = -df_LW + df_RW;
      const float du = -res / jac;
      u_s += du;
      if (fabsf(du) <= 1e-7f * fmaxf(1.0f, fabsf(u_s)))
        break;
    }

    const float a_s = sqrtf(u_s * u_s + c2);
    const float log_s = safe_log_up_a(u_s, a_s, c2);
    const int is_l_rar = (u_s >= uL);
    const float u_bar_L = 0.5f * (u_s + uL);
    const float a_til_L = sqrtf(u_bar_L * u_bar_L + c2);
    const float s_m = u_bar_L - a_til_L;
    const float f_LW = is_l_rar ? (0.5f * (u_s * (u_s + a_s) + c2 * log_s - gL_base))
                                : (c2 * (uL - u_s) / s_m);
    const float p_s = pL - f_LW;

    const int is_r_rar = (u_s <= uR);
    const float u_bar_R = 0.5f * (u_s + uR);
    const float a_til_R = sqrtf(u_bar_R * u_bar_R + c2);
    const float s_p = u_bar_R + a_til_R;

    float vts0, vts1, vts2;
    if (u_s >= 0.0f) {
      float ratio_L = is_l_rar
          ? ((uL < 0.0f && u_s < 0.0f) ? ((a_s - u_s) / fmaxf(aL - uL, 1e-30f))
                                       : ((uL + aL) / fmaxf(u_s + a_s, 1e-30f)))
          : ((uL - s_m) / (u_s - s_m));
      vts0 = (ql[1] - uL * nx) * ratio_L;
      vts1 = (ql[2] - uL * ny) * ratio_L;
      vts2 = (ql[3] - uL * nz) * ratio_L;
    } else {
      float ratio_R = is_r_rar
          ? ((uR < 0.0f && u_s < 0.0f) ? ((aR - uR) / fmaxf(a_s - u_s, 1e-30f))
                                       : ((u_s + a_s) / fmaxf(uR + aR, 1e-30f)))
          : ((uR - s_p) / (u_s - s_p));
      vts0 = (qr[1] - uR * nx) * ratio_R;
      vts1 = (qr[2] - uR * ny) * ratio_R;
      vts2 = (qr[3] - uR * nz) * ratio_R;
    }
    const float vs0 = u_s * nx + vts0;
    const float vs1 = u_s * ny + vts1;
    const float vs2 = u_s * nz + vts2;
    psi[0] = (zeta * u_s) * sJ;
    psi[1] = (u_s * vs0 + p_s * nx) * sJ;
    psi[2] = (u_s * vs1 + p_s * ny) * sJ;
    psi[3] = (u_s * vs2 + p_s * nz) * sJ;
    return;
  }

  float fxl[4], fyl[4], fzl[4];
  float fxr[4], fyr[4], fzr[4];
  ac_flux_3d(ql, zeta, fxl, fyl, fzl);
  ac_flux_3d(qr, zeta, fxr, fyr, fzr);

  const float un_l = ql[1] * nx + ql[2] * ny + ql[3] * nz;
  const float un_r = qr[1] * nx + qr[2] * ny + qr[3] * nz;
  const float lam_l = fabsf(un_l) + sqrtf(un_l * un_l + zeta);
  const float lam_r = fabsf(un_r) + sqrtf(un_r * un_r + zeta);
  const float lam = fmaxf(lam_l, lam_r);

  for (int v = 0; v < 4; ++v) {
    const float fn_l = fxl[v] * nx + fyl[v] * ny + fzl[v] * nz;
    const float fn_r = fxr[v] * nx + fyr[v] * ny + fzr[v] * nz;
    psi[v] = (0.5f * (fn_l + fn_r) + 0.5f * lam * (ql[v] - qr[v])) * sJ;
  }
}

__global__ void __launch_bounds__(128)
octree_fr_volume_wale_kernel(
    int n_elem, const int *__restrict__ active_elems, int n_write_rhs,
    const int *__restrict__ orders,
    const int *__restrict__ node_offsets, const float *__restrict__ dxyz,
    int turb_model, float zeta, float nu, const float *__restrict__ d_U,
    float *__restrict__ d_RHS, float *__restrict__ d_flux,
    float *__restrict__ d_vgrad, float *__restrict__ d_nu_eff) {
  const int bid = (int)blockIdx.x;
  if (bid >= n_elem)
    return;
  const int e = active_elems ? active_elems[bid] : bid;
  const bool store_rhs = (!active_elems) || (bid < n_write_rhs);
  const int p = orders[e];
  const int oi = p - kMinGPUOrder;
  const int m = p + 1;
  const int m2 = m * m;
  const int m3 = m2 * m;
  const int n0 = node_offsets[e];
  const int tid = (int)threadIdx.x;

  __shared__ float s_D[25];
  __shared__ float s_U[4][125];
  __shared__ float s_F[4][125];

  if (tid < m2)
    s_D[tid] = c_D[oi][tid];
  if (tid < m3) {
    for (int v = 0; v < 4; ++v)
      s_U[v][tid] = d_U[4 * n0 + v * m3 + tid];
  }
  __syncthreads();

  int i = 0, j = 0, k = 0;
  float dx_inv = 0.0f, dy_inv = 0.0f, dz_inv = 0.0f;
  float rhs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (tid < m3) {
    k = tid % m;
    j = (tid / m) % m;
    i = tid / m2;
    dx_inv = 2.0f / fmaxf(dxyz[3 * e + 0], 1e-30f);
    dy_inv = 2.0f / fmaxf(dxyz[3 * e + 1], 1e-30f);
    dz_inv = 2.0f / fmaxf(dxyz[3 * e + 2], 1e-30f);
  }

  // Direction 0: Fx
  if (tid < m3) {
    const float u0 = s_U[0][tid], vx = s_U[1][tid], vy = s_U[2][tid],
                vz = s_U[3][tid];
    const float f0 = zeta * vx, f1 = vx * vx + u0, f2 = vx * vy, f3 = vx * vz;
    s_F[0][tid] = f0;
    s_F[1][tid] = f1;
    s_F[2][tid] = f2;
    s_F[3][tid] = f3;
    const int base = 12 * n0;
    d_flux[base + (0 * 4 + 0) * m3 + tid] = f0;
    d_flux[base + (0 * 4 + 1) * m3 + tid] = f1;
    d_flux[base + (0 * 4 + 2) * m3 + tid] = f2;
    d_flux[base + (0 * 4 + 3) * m3 + tid] = f3;
  }
  __syncthreads();
  if (tid < m3) {
    for (int v = 0; v < 4; ++v) {
      float acc = 0.0f;
      for (int a = 0; a < m; ++a)
        acc += s_D[i * m + a] * s_F[v][(a * m + j) * m + k];
      rhs[v] -= dx_inv * acc;
    }
  }
  __syncthreads();

  // Direction 1: Fy
  if (tid < m3) {
    const float u0 = s_U[0][tid], vx = s_U[1][tid], vy = s_U[2][tid],
                vz = s_U[3][tid];
    const float f0 = zeta * vy, f1 = vy * vx, f2 = vy * vy + u0, f3 = vy * vz;
    s_F[0][tid] = f0;
    s_F[1][tid] = f1;
    s_F[2][tid] = f2;
    s_F[3][tid] = f3;
    const int base = 12 * n0;
    d_flux[base + (1 * 4 + 0) * m3 + tid] = f0;
    d_flux[base + (1 * 4 + 1) * m3 + tid] = f1;
    d_flux[base + (1 * 4 + 2) * m3 + tid] = f2;
    d_flux[base + (1 * 4 + 3) * m3 + tid] = f3;
  }
  __syncthreads();
  if (tid < m3) {
    for (int v = 0; v < 4; ++v) {
      float acc = 0.0f;
      for (int a = 0; a < m; ++a)
        acc += s_D[j * m + a] * s_F[v][(i * m + a) * m + k];
      rhs[v] -= dy_inv * acc;
    }
  }
  __syncthreads();

  // Direction 2: Fz
  if (tid < m3) {
    const float u0 = s_U[0][tid], vx = s_U[1][tid], vy = s_U[2][tid],
                vz = s_U[3][tid];
    const float f0 = zeta * vz, f1 = vz * vx, f2 = vz * vy, f3 = vz * vz + u0;
    s_F[0][tid] = f0;
    s_F[1][tid] = f1;
    s_F[2][tid] = f2;
    s_F[3][tid] = f3;
    const int base = 12 * n0;
    d_flux[base + (2 * 4 + 0) * m3 + tid] = f0;
    d_flux[base + (2 * 4 + 1) * m3 + tid] = f1;
    d_flux[base + (2 * 4 + 2) * m3 + tid] = f2;
    d_flux[base + (2 * 4 + 3) * m3 + tid] = f3;
  }
  __syncthreads();
  if (tid < m3) {
    for (int v = 0; v < 4; ++v) {
      float acc = 0.0f;
      for (int a = 0; a < m; ++a)
        acc += s_D[k * m + a] * s_F[v][(i * m + j) * m + a];
      rhs[v] -= dz_inv * acc;
    }
  }
  __syncthreads();

  // Viscous & WALE LES
  const int use_les = (turb_model > 0);
  const int use_visc = (nu > 0.0f) || use_les;
  if (use_visc) {
    float g[3][3];
    float nu_eff = nu;
    if (tid < m3) {
      for (int vc = 0; vc < 3; ++vc) {
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        for (int a = 0; a < m; ++a) {
          ax += s_D[i * m + a] * s_U[1 + vc][(a * m + j) * m + k];
          ay += s_D[j * m + a] * s_U[1 + vc][(i * m + a) * m + k];
          az += s_D[k * m + a] * s_U[1 + vc][(i * m + j) * m + a];
        }
        g[vc][0] = dx_inv * ax;
        g[vc][1] = dy_inv * ay;
        g[vc][2] = dz_inv * az;
      }

      if (use_les) {
        float s_norm2 = 0.0f;
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) {
            const float s_rc = 0.5f * (g[r][c] + g[c][r]);
            s_norm2 += s_rc * s_rc;
          }
        float g2[3][3];
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c)
            g2[r][c] = g[r][0] * g[0][c] + g[r][1] * g[1][c] + g[r][2] * g[2][c];
        const float third_tr = (g2[0][0] + g2[1][1] + g2[2][2]) * (1.0f / 3.0f);
        float sd_norm2 = 0.0f;
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) {
            float sd_rc = 0.5f * (g2[r][c] + g2[c][r]);
            if (r == c)
              sd_rc -= third_tr;
            sd_norm2 += sd_rc * sd_rc;
          }
        const float sd_pos = fmaxf(sd_norm2, 0.0f);
        const float s_pos = fmaxf(s_norm2, 0.0f);
        const float sd_32 = sd_pos * sqrtf(sd_pos);
        const float s_52 = (s_pos * s_pos) * sqrtf(s_pos);
        const float sd_54 = sd_pos * sqrtf(sqrtf(sd_pos));
        const float vol = dxyz[3 * e + 0] * dxyz[3 * e + 1] * dxyz[3 * e + 2];
        const float delta = cbrtf(vol) / (float)m;
        const float cw = (turb_model == 1) ? 0.325f : 0.17f;
        const float cw2_d2 = (cw * delta) * (cw * delta);
        float nu_t = cw2_d2 * sd_32 / fmaxf(s_52 + sd_54, 1e-30f);
        const float cap = fmaxf(1e4f * fmaxf(nu, 1e-6f), 1.0f);
        nu_t = fminf(fmaxf(nu_t, 0.0f), cap);
        nu_eff = nu + nu_t;
      }
      d_nu_eff[n0 + tid] = nu_eff;

      const int vbase = 9 * n0;
      for (int dir = 0; dir < 3; ++dir)
        for (int vc = 0; vc < 3; ++vc)
          d_vgrad[vbase + (dir * 3 + vc) * m3 + tid] = nu_eff * g[vc][dir];
    }

    // Laplacian divergence for dir=0, 1, 2
    for (int dir = 0; dir < 3; ++dir) {
      if (tid < m3) {
        for (int vc = 0; vc < 3; ++vc)
          s_F[vc][tid] = nu_eff * g[vc][dir];
      }
      __syncthreads();
      if (tid < m3) {
        const float scale = (dir == 0) ? dx_inv : ((dir == 1) ? dy_inv : dz_inv);
        for (int vc = 0; vc < 3; ++vc) {
          float acc = 0.0f;
          for (int a = 0; a < m; ++a) {
            const int nidx =
                (dir == 0)
                    ? ((a * m + j) * m + k)
                    : ((dir == 1) ? ((i * m + a) * m + k) : ((i * m + j) * m + a));
            const int rcoord = (dir == 0) ? i : ((dir == 1) ? j : k);
            acc += s_D[rcoord * m + a] * s_F[vc][nidx];
          }
          rhs[1 + vc] += scale * acc;
        }
      }
      __syncthreads();
    }
  }

  if (tid < m3 && store_rhs) {
    for (int v = 0; v < 4; ++v)
      d_RHS[4 * n0 + v * m3 + tid] = rhs[v];
  }
}

__global__ void __launch_bounds__(32)
octree_fr_conf_face_kernel(
    int n_conf, const int *__restrict__ active_conf_ids,
    const int *__restrict__ conf_faces,
    const int *__restrict__ orders, const int *__restrict__ node_offsets,
    const float *__restrict__ dxyz, const float *__restrict__ inv_J,
    int node_type, int flux_type, int turb_model, float zeta, float nu,
    const float *__restrict__ d_U, const float *__restrict__ d_flux,
    const float *__restrict__ d_vgrad, const float *__restrict__ d_nu_eff,
    float *__restrict__ d_RHS) {
  const int bid = (int)blockIdx.x;
  if (bid >= n_conf)
    return;
  const int fid = active_conf_ids ? active_conf_ids[bid] : bid;
  const int el = conf_faces[4 * fid + 0];
  const int fl = conf_faces[4 * fid + 1];
  const int er = conf_faces[4 * fid + 2];
  const int fr = conf_faces[4 * fid + 3];

  const int p = orders[el];
  const int oi = p - kMinGPUOrder;
  const int m = p + 1;
  const int m2 = m * m;
  const int m3 = m2 * m;
  const int tid = (int)threadIdx.x;
  if (tid >= m2)
    return;

  const int sa = tid / m;
  const int sb = tid % m;
  const int n0_l = node_offsets[el];
  const int n0_r = node_offsets[er];
  const int ax_l = fl >> 1;
  const int ax_r = fr >> 1;
  const int t1l = (ax_l == 0) ? 1 : 0;
  const int t2l = (ax_l == 2) ? 1 : 2;
  const int t1r = (ax_r == 0) ? 1 : 0;
  const int t2r = (ax_r == 2) ? 1 : 2;
  const float sgn_l = (fl & 1) ? 1.0f : -1.0f;
  const float sgn_r = (fr & 1) ? 1.0f : -1.0f;
  const float ns_l_s = sgn_l * 0.25f * dxyz[3 * el + t1l] * dxyz[3 * el + t2l];
  const float ns_r_s = sgn_r * 0.25f * dxyz[3 * er + t1r] * dxyz[3 * er + t2r];
  float n_sJ[3] = {0.0f, 0.0f, 0.0f};
  n_sJ[ax_l] = ns_l_s;

  const int is_gll = (node_type == 0);
  const float *rl_w = (fl & 1) ? c_rR[oi] : c_rL[oi];
  const float *rr_w = (fr & 1) ? c_rR[oi] : c_rL[oi];
  const float *ll_w = (fl & 1) ? c_lR[oi] : c_lL[oi];
  const float *lr_w = (fr & 1) ? c_lR[oi] : c_lL[oi];

  float ql[4] = {0}, qr[4] = {0}, fvol_l[4] = {0}, fvol_r[4] = {0};
  float gl_f[3] = {0}, gr_f[3] = {0};
  float nu_l = 0.0f, nu_r = 0.0f;

  const int use_les = (turb_model > 0);
  const int use_visc = (nu > 0.0f) || use_les;

  if (is_gll) {
    const int al = (fl & 1) ? (m - 1) : 0;
    const int ar = (fr & 1) ? (m - 1) : 0;
    const int il = face_vol_idx(fl, m, sa, sb, al);
    const int ir = face_vol_idx(fr, m, sa, sb, ar);
    for (int v = 0; v < 4; ++v) {
      ql[v] = d_U[4 * n0_l + v * m3 + il];
      qr[v] = d_U[4 * n0_r + v * m3 + ir];
      fvol_l[v] = d_flux[12 * n0_l + (ax_l * 4 + v) * m3 + il];
      fvol_r[v] = d_flux[12 * n0_r + (ax_r * 4 + v) * m3 + ir];
    }
    if (use_visc) {
      for (int vc = 0; vc < 3; ++vc) {
        gl_f[vc] = d_vgrad[9 * n0_l + (ax_l * 3 + vc) * m3 + il];
        gr_f[vc] = d_vgrad[9 * n0_r + (ax_r * 3 + vc) * m3 + ir];
      }
      if (use_les) {
        nu_l = d_nu_eff[n0_l + il];
        nu_r = d_nu_eff[n0_r + ir];
      }
    }
  } else {
    for (int a = 0; a < m; ++a) {
      const float wl = rl_w[a], wr = rr_w[a];
      const int il = face_vol_idx(fl, m, sa, sb, a);
      const int ir = face_vol_idx(fr, m, sa, sb, a);
      for (int v = 0; v < 4; ++v) {
        ql[v] += wl * d_U[4 * n0_l + v * m3 + il];
        qr[v] += wr * d_U[4 * n0_r + v * m3 + ir];
        fvol_l[v] += wl * d_flux[12 * n0_l + (ax_l * 4 + v) * m3 + il];
        fvol_r[v] += wr * d_flux[12 * n0_r + (ax_r * 4 + v) * m3 + ir];
      }
      if (use_visc) {
        for (int vc = 0; vc < 3; ++vc) {
          gl_f[vc] += wl * d_vgrad[9 * n0_l + (ax_l * 3 + vc) * m3 + il];
          gr_f[vc] += wr * d_vgrad[9 * n0_r + (ax_r * 3 + vc) * m3 + ir];
        }
        if (use_les) {
          nu_l += wl * d_nu_eff[n0_l + il];
          nu_r += wr * d_nu_eff[n0_r + ir];
        }
      }
    }
  }

  float psi[4];
  ac_riemann_sJ(ql, qr, n_sJ, zeta, flux_type, psi);

  float fvol_l_sJ[4], fvol_r_sJ[4];
  for (int v = 0; v < 4; ++v) {
    fvol_l_sJ[v] = fvol_l[v] * ns_l_s;
    fvol_r_sJ[v] = fvol_r[v] * ns_r_s;
  }

  if (use_visc) {
    const float sJ = fmaxf(fabsf(ns_l_s), 1e-30f);
    const float nu_f = use_les ? 0.5f * (nu_l + nu_r) : nu;
    const float tau_v =
        nu_f * (float)(m * m) / fmaxf(dxyz[3 * el + ax_l], 1e-12f);
    for (int vc = 0; vc < 3; ++vc) {
      const float visc_star =
          -0.5f * (gl_f[vc] + gr_f[vc]) * ns_l_s +
          tau_v * (ql[1 + vc] - qr[1 + vc]) * sJ;
      psi[1 + vc] += visc_star;
      fvol_l_sJ[1 + vc] += -gl_f[vc] * ns_l_s;
      fvol_r_sJ[1 + vc] += -gr_f[vc] * ns_r_s;
    }
  }

  const float neg_invJl = -inv_J[el];
  const float neg_invJr = -inv_J[er];
  for (int a = 0; a < m; ++a) {
    const float wl = neg_invJl * ll_w[a];
    const float wr = neg_invJr * lr_w[a];
    const int il = face_vol_idx(fl, m, sa, sb, a);
    const int ir = face_vol_idx(fr, m, sa, sb, a);
    for (int v = 0; v < 4; ++v) {
      atomicAdd(&d_RHS[4 * n0_l + v * m3 + il], wl * (psi[v] - fvol_l_sJ[v]));
      atomicAdd(&d_RHS[4 * n0_r + v * m3 + ir], wr * (-psi[v] - fvol_r_sJ[v]));
    }
  }
}

__global__ void __launch_bounds__(32)
octree_fr_bnd_face_kernel(
    int n_bnd, const int *__restrict__ active_bnd_ids,
    const int *__restrict__ bnd_faces,
    const int *__restrict__ orders, const int *__restrict__ node_offsets,
    const float *__restrict__ dxyz, const float *__restrict__ inv_J,
    int node_type, int flux_type, int turb_model, float zeta, float nu, float in_vx,
    float in_vy, float in_vz, float w_vx, float w_vy, float w_vz,
    float ground_speed, float p_out, const float *__restrict__ d_U,
    const float *__restrict__ d_flux, const float *__restrict__ d_vgrad,
    const float *__restrict__ d_nu_eff, float *__restrict__ d_RHS) {
  const int bid = (int)blockIdx.x;
  if (bid >= n_bnd)
    return;
  const int fid = active_bnd_ids ? active_bnd_ids[bid] : bid;
  const int e = bnd_faces[3 * fid + 0];
  const int f = bnd_faces[3 * fid + 1];
  const int bc_id = bnd_faces[3 * fid + 2];

  const int p = orders[e];
  const int oi = p - kMinGPUOrder;
  const int m = p + 1;
  const int m2 = m * m;
  const int m3 = m2 * m;
  const int tid = (int)threadIdx.x;
  if (tid >= m2)
    return;

  const int sa = tid / m;
  const int sb = tid % m;
  const int n0 = node_offsets[e];
  const int ax = f >> 1;
  const int t1 = (ax == 0) ? 1 : 0;
  const int t2 = (ax == 2) ? 1 : 2;
  const float sgn = (f & 1) ? 1.0f : -1.0f;
  const float ns_s = sgn * 0.25f * dxyz[3 * e + t1] * dxyz[3 * e + t2];
  float n_sJ[3] = {0.0f, 0.0f, 0.0f};
  n_sJ[ax] = ns_s;
  const float sJ = fmaxf(fabsf(ns_s), 1e-30f);
  float n_hat[3] = {n_sJ[0] / sJ, n_sJ[1] / sJ, n_sJ[2] / sJ};

  const int is_gll = (node_type == 0);
  const float *r_w = (f & 1) ? c_rR[oi] : c_rL[oi];
  const float *l_w = (f & 1) ? c_lR[oi] : c_lL[oi];

  float ql[4] = {0}, fvol[4] = {0}, g_f[3] = {0};
  float nu_e = 0.0f;
  const int use_les = (turb_model > 0);
  const int use_visc = (nu > 0.0f) || use_les;

  if (is_gll) {
    const int a0 = (f & 1) ? (m - 1) : 0;
    const int idx = face_vol_idx(f, m, sa, sb, a0);
    for (int v = 0; v < 4; ++v) {
      ql[v] = d_U[4 * n0 + v * m3 + idx];
      fvol[v] = d_flux[12 * n0 + (ax * 4 + v) * m3 + idx];
    }
    if (use_visc) {
      for (int vc = 0; vc < 3; ++vc)
        g_f[vc] = d_vgrad[9 * n0 + (ax * 3 + vc) * m3 + idx];
      if (use_les)
        nu_e = d_nu_eff[n0 + idx];
    }
  } else {
    for (int a = 0; a < m; ++a) {
      const float w = r_w[a];
      const int idx = face_vol_idx(f, m, sa, sb, a);
      for (int v = 0; v < 4; ++v) {
        ql[v] += w * d_U[4 * n0 + v * m3 + idx];
        fvol[v] += w * d_flux[12 * n0 + (ax * 4 + v) * m3 + idx];
      }
      if (use_visc) {
        for (int vc = 0; vc < 3; ++vc)
          g_f[vc] += w * d_vgrad[9 * n0 + (ax * 3 + vc) * m3 + idx];
        if (use_les)
          nu_e += w * d_nu_eff[n0 + idx];
      }
    }
  }

  float qr[4] = {ql[0], ql[1], ql[2], ql[3]};
  if (bc_id == 1) { // slip
    const float un =
        ql[1] * n_hat[0] + ql[2] * n_hat[1] + ql[3] * n_hat[2];
    qr[1] = ql[1] - 2.0f * un * n_hat[0];
    qr[2] = ql[2] - 2.0f * un * n_hat[1];
    qr[3] = ql[3] - 2.0f * un * n_hat[2];
  } else if (bc_id == 2) { // wall
    const int is_floor = (f == 4 && ground_speed != 0.0f);
    const float wvx = is_floor ? ground_speed : w_vx;
    const float wvy = is_floor ? 0.0f : w_vy;
    const float wvz = is_floor ? 0.0f : w_vz;
    qr[1] = 2.0f * wvx - ql[1];
    qr[2] = 2.0f * wvy - ql[2];
    qr[3] = 2.0f * wvz - ql[3];
  } else if (bc_id == 3) { // inlet
    qr[1] = in_vx;
    qr[2] = in_vy;
    qr[3] = in_vz;
  } else if (bc_id == 4) { // outlet
    qr[0] = p_out;
  } else if (bc_id == 5) { // farfield
    qr[0] = p_out;
    qr[1] = in_vx;
    qr[2] = in_vy;
    qr[3] = in_vz;
  }

  float psi[4];
  ac_riemann_sJ(ql, qr, n_sJ, zeta, flux_type, psi);
  float fvol_sJ[4];
  for (int v = 0; v < 4; ++v)
    fvol_sJ[v] = fvol[v] * ns_s;

  if (use_visc) {
    const float nu_f = use_les ? nu_e : nu;
    const float tau_v = nu_f * (float)(m * m) / fmaxf(dxyz[3 * e + ax], 1e-12f);
    for (int vc = 0; vc < 3; ++vc) {
      psi[1 + vc] += -g_f[vc] * ns_s + tau_v * (ql[1 + vc] - qr[1 + vc]) * sJ;
      fvol_sJ[1 + vc] += -g_f[vc] * ns_s;
    }
  }

  const float neg_invJ = -inv_J[e];
  for (int a = 0; a < m; ++a) {
    const float w = neg_invJ * l_w[a];
    const int idx = face_vol_idx(f, m, sa, sb, a);
    for (int v = 0; v < 4; ++v)
      atomicAdd(&d_RHS[4 * n0 + v * m3 + idx], w * (psi[v] - fvol_sJ[v]));
  }
}

__global__ void __launch_bounds__(32)
octree_fr_mortar_face_kernel(
    int n_mortar, const int *__restrict__ active_mortar_ids,
    const int *__restrict__ mortar_meta,
    const float *__restrict__ mortar_e2m, const float *__restrict__ mortar_m2e,
    const int *__restrict__ orders, const int *__restrict__ node_offsets,
    const float *__restrict__ dxyz, const float *__restrict__ inv_J,
    int node_type, int flux_type, int turb_model, float zeta, float nu,
    const float *__restrict__ d_U, const float *__restrict__ d_flux,
    const float *__restrict__ d_vgrad, const float *__restrict__ d_nu_eff,
    float *__restrict__ d_RHS) {
  const int bid = (int)blockIdx.x;
  if (bid >= n_mortar)
    return;
  const int mid = active_mortar_ids ? active_mortar_ids[bid] : bid;

  const int ec = mortar_meta[8 * mid + 0];
  const int fc = mortar_meta[8 * mid + 1];
  const int ef = mortar_meta[8 * mid + 2];
  const int ff = mortar_meta[8 * mid + 3];
  const int mat_ac = mortar_meta[8 * mid + 4];
  const int mat_bc = mortar_meta[8 * mid + 5];
  const int mat_af = mortar_meta[8 * mid + 6];
  const int mat_bf = mortar_meta[8 * mid + 7];

  const int pc = orders[ec];
  const int pf = orders[ef];
  const int oic = pc - kMinGPUOrder;
  const int oif = pf - kMinGPUOrder;
  const int mc = pc + 1;
  const int mf = pf + 1;
  const int mm = (mc > mf) ? mc : mf;
  const int mm2 = mm * mm;
  const int mc2 = mc * mc;
  const int mf2 = mf * mf;
  const int mc3 = mc2 * mc;
  const int mf3 = mf2 * mf;
  const int tid = (int)threadIdx.x;

  __shared__ float s_ql[4][25], s_qr[4][25];
  __shared__ float s_fvc[4][25], s_fvf[4][25];
  __shared__ float s_gc[3][25], s_gf[3][25];
  __shared__ float s_nuc[25], s_nuf[25];
  __shared__ float s_psim[4][25];
  __shared__ float s_tmp[4][25];
  __shared__ float s_nu_red[32];

  const int n0_c = node_offsets[ec];
  const int n0_f = node_offsets[ef];
  const int ax_c = fc >> 1;
  const int ax_f = ff >> 1;
  const int t1c = (ax_c == 0) ? 1 : 0;
  const int t2c = (ax_c == 2) ? 1 : 2;
  const int t1f = (ax_f == 0) ? 1 : 0;
  const int t2f = (ax_f == 2) ? 1 : 2;
  const float sgnc = (fc & 1) ? 1.0f : -1.0f;
  const float sgnf = (ff & 1) ? 1.0f : -1.0f;
  const float ns_c_s = sgnc * 0.25f * dxyz[3 * ec + t1c] * dxyz[3 * ec + t2c];
  const float ns_f_s = sgnf * 0.25f * dxyz[3 * ef + t1f] * dxyz[3 * ef + t2f];
  const int is_gll = (node_type == 0);
  const int use_les = (turb_model > 0);
  const int use_visc = (nu > 0.0f) || use_les;

  if (tid < mc2) {
    const int sa = tid / mc, sb = tid % mc;
    const float *rc_w = (fc & 1) ? c_rR[oic] : c_rL[oic];
    float q[4] = {0}, fv[4] = {0}, gf[3] = {0}, nuf = 0.0f;
    if (is_gll) {
      const int idx = face_vol_idx(fc, mc, sa, sb, (fc & 1) ? (mc - 1) : 0);
      for (int v = 0; v < 4; ++v) {
        q[v] = d_U[4 * n0_c + v * mc3 + idx];
        fv[v] = d_flux[12 * n0_c + (ax_c * 4 + v) * mc3 + idx];
      }
      if (use_visc) {
        for (int vc = 0; vc < 3; ++vc)
          gf[vc] = d_vgrad[9 * n0_c + (ax_c * 3 + vc) * mc3 + idx];
        if (use_les)
          nuf = d_nu_eff[n0_c + idx];
      }
    } else {
      for (int a = 0; a < mc; ++a) {
        const float w = rc_w[a];
        const int idx = face_vol_idx(fc, mc, sa, sb, a);
        for (int v = 0; v < 4; ++v) {
          q[v] += w * d_U[4 * n0_c + v * mc3 + idx];
          fv[v] += w * d_flux[12 * n0_c + (ax_c * 4 + v) * mc3 + idx];
        }
        if (use_visc) {
          for (int vc = 0; vc < 3; ++vc)
            gf[vc] += w * d_vgrad[9 * n0_c + (ax_c * 3 + vc) * mc3 + idx];
          if (use_les)
            nuf += w * d_nu_eff[n0_c + idx];
        }
      }
    }
    for (int v = 0; v < 4; ++v) {
      s_ql[v][tid] = q[v];
      s_fvc[v][tid] = fv[v] * ns_c_s;
    }
    if (use_visc) {
      for (int vc = 0; vc < 3; ++vc) {
        s_gc[vc][tid] = gf[vc];
        s_fvc[1 + vc][tid] += -gf[vc] * ns_c_s;
      }
      s_nuc[tid] = nuf;
    }
  }

  if (tid < mf2) {
    const int sa = tid / mf, sb = tid % mf;
    const float *rf_w = (ff & 1) ? c_rR[oif] : c_rL[oif];
    float q[4] = {0}, fv[4] = {0}, gf[3] = {0}, nuf = 0.0f;
    if (is_gll) {
      const int idx = face_vol_idx(ff, mf, sa, sb, (ff & 1) ? (mf - 1) : 0);
      for (int v = 0; v < 4; ++v) {
        q[v] = d_U[4 * n0_f + v * mf3 + idx];
        fv[v] = d_flux[12 * n0_f + (ax_f * 4 + v) * mf3 + idx];
      }
      if (use_visc) {
        for (int vc = 0; vc < 3; ++vc)
          gf[vc] = d_vgrad[9 * n0_f + (ax_f * 3 + vc) * mf3 + idx];
        if (use_les)
          nuf = d_nu_eff[n0_f + idx];
      }
    } else {
      for (int a = 0; a < mf; ++a) {
        const float w = rf_w[a];
        const int idx = face_vol_idx(ff, mf, sa, sb, a);
        for (int v = 0; v < 4; ++v) {
          q[v] += w * d_U[4 * n0_f + v * mf3 + idx];
          fv[v] += w * d_flux[12 * n0_f + (ax_f * 4 + v) * mf3 + idx];
        }
        if (use_visc) {
          for (int vc = 0; vc < 3; ++vc)
            gf[vc] += w * d_vgrad[9 * n0_f + (ax_f * 3 + vc) * mf3 + idx];
          if (use_les)
            nuf += w * d_nu_eff[n0_f + idx];
        }
      }
    }
    for (int v = 0; v < 4; ++v) {
      s_qr[v][tid] = q[v];
      s_fvf[v][tid] = fv[v] * ns_f_s;
    }
    if (use_visc) {
      for (int vc = 0; vc < 3; ++vc) {
        s_gf[vc][tid] = gf[vc];
        s_fvf[1 + vc][tid] += -gf[vc] * ns_f_s;
      }
      s_nuf[tid] = nuf;
    }
  }
  __syncthreads();

  // Compute mean nu_c and nu_f cleanly
  float nu_m_eff = nu;
  if (use_visc && use_les) {
    if (tid == 0) {
      float sc = 0.0f, sf = 0.0f;
      for (int q = 0; q < mc2; ++q)
        sc += s_nuc[q];
      for (int q = 0; q < mf2; ++q)
        sf += s_nuf[q];
      s_nu_red[0] = 0.5f * ((sc / (float)mc2) + (sf / (float)mf2));
    }
    __syncthreads();
    nu_m_eff = s_nu_red[0];
  }

  // Project coarse -> mortar and fine -> mortar
  const float *Pac_e2m = mortar_e2m + mat_ac * 25;
  const float *Pbc_e2m = mortar_e2m + mat_bc * 25;
  const float *Paf_e2m = mortar_e2m + mat_af * 25;
  const float *Pbf_e2m = mortar_e2m + mat_bf * 25;
  const float *Pac_m2e = mortar_m2e + mat_ac * 25;
  const float *Pbc_m2e = mortar_m2e + mat_bc * 25;
  const float *Paf_m2e = mortar_m2e + mat_af * 25;
  const float *Pbf_m2e = mortar_m2e + mat_bf * 25;

  if (tid < mm2) {
    const int ma = tid / mm, mb = tid % mm;
    float qml[4] = {0}, qmr[4] = {0}, gml[3] = {0}, gmr[3] = {0};
    float fvm_c[4] = {0};
    float ns_m_s = 0.0f;
    for (int ia = 0; ia < mc; ++ia) {
      const float wa = Pac_e2m[ma * 5 + ia];
      for (int ib = 0; ib < mc; ++ib) {
        const float wab = wa * Pbc_e2m[mb * 5 + ib];
        const int src = ia * mc + ib;
        ns_m_s += wab * ns_c_s;
        for (int v = 0; v < 4; ++v) {
          qml[v] += wab * s_ql[v][src];
          fvm_c[v] += wab * s_fvc[v][src];
        }
        if (use_visc)
          for (int vc = 0; vc < 3; ++vc)
            gml[vc] += wab * s_gc[vc][src];
      }
    }
    for (int ia = 0; ia < mf; ++ia) {
      const float wa = Paf_e2m[ma * 5 + ia];
      for (int ib = 0; ib < mf; ++ib) {
        const float wab = wa * Pbf_e2m[mb * 5 + ib];
        const int src = ia * mf + ib;
        for (int v = 0; v < 4; ++v)
          qmr[v] += wab * s_qr[v][src];
        if (use_visc)
          for (int vc = 0; vc < 3; ++vc)
            gmr[vc] += wab * s_gf[vc][src];
      }
    }

    float n_sJ_m[3] = {0.0f, 0.0f, 0.0f};
    n_sJ_m[ax_c] = ns_m_s;
    float psi_m[4];
    ac_riemann_sJ(qml, qmr, n_sJ_m, zeta, flux_type, psi_m);
    if (use_visc) {
      const float sJ_m = fmaxf(fabsf(ns_m_s), 1e-30f);
      const float hn =
          fminf(dxyz[3 * ec + ax_c], dxyz[3 * ef + ax_c]);
      const float tau_v = nu_m_eff * (float)(mm * mm) / fmaxf(hn, 1e-12f);
      for (int vc = 0; vc < 3; ++vc)
        psi_m[1 + vc] += -0.5f * (gml[vc] + gmr[vc]) * ns_m_s +
                         tau_v * (qml[1 + vc] - qmr[1 + vc]) * sJ_m;
    }
    for (int v = 0; v < 4; ++v) {
      s_psim[v][tid] = psi_m[v];
      s_tmp[v][tid] = fvm_c[v];
    }
  }
  __syncthreads();

  // Project back to coarse element & lift
  const float neg_invJc = -inv_J[ec];
  const float *lc_w = (fc & 1) ? c_lR[oic] : c_lL[oic];
  if (tid < mc2) {
    const int sa = tid / mc, sb = tid % mc;
    float fl_p[4] = {0}, fvc_sub[4] = {0};
    for (int ia = 0; ia < mm; ++ia) {
      const float wa = Pac_m2e[sa * 5 + ia];
      for (int ib = 0; ib < mm; ++ib) {
        const float wab = wa * Pbc_m2e[sb * 5 + ib];
        const int src = ia * mm + ib;
        for (int v = 0; v < 4; ++v) {
          fl_p[v] += wab * s_psim[v][src];
          fvc_sub[v] += wab * s_tmp[v][src];
        }
      }
    }
    for (int a = 0; a < mc; ++a) {
      const float w = neg_invJc * lc_w[a];
      const int idx = face_vol_idx(fc, mc, sa, sb, a);
      for (int v = 0; v < 4; ++v)
        atomicAdd(&d_RHS[4 * n0_c + v * mc3 + idx], w * (fl_p[v] - fvc_sub[v]));
    }
  }

  // Project back to fine element & lift
  const float neg_invJf = -inv_J[ef];
  const float *lf_w = (ff & 1) ? c_lR[oif] : c_lL[oif];
  if (tid < mf2) {
    const int sa = tid / mf, sb = tid % mf;
    float fr_p[4] = {0};
    for (int ia = 0; ia < mm; ++ia) {
      const float wa = Paf_m2e[sa * 5 + ia];
      for (int ib = 0; ib < mm; ++ib) {
        const float wab = wa * Pbf_m2e[sb * 5 + ib];
        const int src = ia * mm + ib;
        for (int v = 0; v < 4; ++v)
          fr_p[v] += wab * s_psim[v][src];
      }
    }
    for (int a = 0; a < mf; ++a) {
      const float w = neg_invJf * lf_w[a];
      const int idx = face_vol_idx(ff, mf, sa, sb, a);
      for (int v = 0; v < 4; ++v)
        atomicAdd(&d_RHS[4 * n0_f + v * mf3 + idx],
                  w * (-fr_p[v] - s_fvf[v][tid]));
    }
  }
}

__global__ void __launch_bounds__(128)
octree_fr_rk3_stage_kernel(
    int owned_count, int stage, int has_brinkman,
    const int *__restrict__ orders, const int *__restrict__ node_offsets,
    const float *__restrict__ dt_elem, const int *__restrict__ elem_ibm_idx,
    const int *__restrict__ ibm_node_offsets, const float *__restrict__ ibm_sigma,
    const float *__restrict__ ibm_solid_vel, float *__restrict__ d_U,
    float *__restrict__ d_U0, const float *__restrict__ d_RHS,
    double *__restrict__ d_res_accum) {
  const int e = (int)blockIdx.x;
  if (e >= owned_count)
    return;
  const int m = orders[e] + 1;
  const int m3 = m * m * m;
  const int n0 = node_offsets[e];
  const float dt = dt_elem[e];
  const int ibm_id = has_brinkman ? elem_ibm_idx[e] : -1;
  const int ibm_n0 = (ibm_id >= 0) ? ibm_node_offsets[ibm_id] : 0;
  const int tid = (int)threadIdx.x;

  __shared__ double s_sum[128];
  double loc_sq = 0.0;

  if (tid < m3) {
    const float sig = (ibm_id >= 0) ? ibm_sigma[ibm_n0 + tid] : 0.0f;
    const float ds = dt * sig;
    const float inv_1pds = (sig > 0.0f) ? (1.0f / (1.0f + ds)) : 1.0f;

    for (int v = 0; v < 4; ++v) {
      const int fidx = 4 * n0 + v * m3 + tid;
      const float r = d_RHS[fidx];
      float u_cur = d_U[fidx];
      if (stage == 0)
        d_U0[fidx] = u_cur;
      const float u0 = d_U0[fidx];

      float u_next;
      if (stage == 0) {
        u_next = u0 + dt * r;
      } else if (stage == 1) {
        u_next = 0.75f * u0 + 0.25f * (u_cur + dt * r);
      } else {
        u_next = (1.0f / 3.0f) * u0 + (2.0f / 3.0f) * (u_cur + dt * r);
      }

      if (v > 0 && sig > 0.0f) {
        const float sv = ibm_solid_vel[3 * (ibm_n0 + tid) + (v - 1)];
        u_next = (u_next + ds * sv) * inv_1pds;
      }
      d_U[fidx] = u_next;

      if (stage == 2 && d_res_accum != nullptr) {
        double diff =
            has_brinkman ? ((double)(u_next - u0) / fmax((double)dt, 1e-30))
                         : (double)r;
        loc_sq += diff * diff;
      }
    }
  }

  if (stage == 2 && d_res_accum != nullptr) {
    s_sum[tid] = loc_sq;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
      if (tid < stride)
        s_sum[tid] += s_sum[tid + stride];
      __syncthreads();
    }
    if (tid == 0)
      atomicAdd_f64(d_res_accum, s_sum[0]);
  }
}

__global__ void __launch_bounds__(128)
octree_fr_bdf_adjust_rhs_kernel(
    int n_elem, float inv_dt_b0, int has_src,
    const int *__restrict__ orders, const int *__restrict__ node_offsets,
    const float *__restrict__ d_U, const float *__restrict__ d_src,
    float *__restrict__ d_RHS) {
  const int e = (int)blockIdx.x;
  if (e >= n_elem)
    return;
  const int m = orders[e] + 1;
  const int m3 = m * m * m;
  const int n0 = node_offsets[e];
  const int tid = (int)threadIdx.x;
  if (tid >= m3)
    return;
  for (int v = 0; v < 4; ++v) {
    const int fidx = 4 * n0 + v * m3 + tid;
    float adj = has_src ? d_src[fidx] : 0.0f;
    if (v > 0 && inv_dt_b0 > 0.0f)
      adj -= inv_dt_b0 * d_U[fidx];
    d_RHS[fidx] += adj;
  }
}

__global__ void __launch_bounds__(128)
octree_fr_rk324_stage_kernel(
    int owned_count, int stage, int has_brinkman, float a_cur, float a_acc,
    const int *__restrict__ orders, const int *__restrict__ node_offsets,
    const float *__restrict__ dt_elem, const int *__restrict__ elem_ibm_idx,
    const int *__restrict__ ibm_node_offsets, const float *__restrict__ ibm_sigma,
    const float *__restrict__ ibm_solid_vel, float *__restrict__ d_U,
    float *__restrict__ d_U0, float *__restrict__ d_U_aux,
    const float *__restrict__ d_RHS, double *__restrict__ d_res_accum) {
  const int e = (int)blockIdx.x;
  if (e >= owned_count)
    return;
  const int m = orders[e] + 1;
  const int m3 = m * m * m;
  const int n0 = node_offsets[e];
  const float dt = dt_elem[e];
  const int ibm_id = has_brinkman ? elem_ibm_idx[e] : -1;
  const int ibm_n0 = (ibm_id >= 0) ? ibm_node_offsets[ibm_id] : 0;
  const int tid = (int)threadIdx.x;

  __shared__ double s_sum[128];
  double loc_sq = 0.0;

  if (tid < m3) {
    const float sig = (ibm_id >= 0) ? ibm_sigma[ibm_n0 + tid] : 0.0f;
    const float ds = dt * sig;
    const float inv_1pds = (sig > 0.0f) ? (1.0f / (1.0f + ds)) : 1.0f;

    for (int v = 0; v < 4; ++v) {
      const int fidx = 4 * n0 + v * m3 + tid;
      const float r = d_RHS[fidx];
      float u0;
      if (stage == 0) {
        u0 = d_U[fidx];
        d_U0[fidx] = u0;
      } else {
        u0 = d_U0[fidx];
      }
      const float acc_prev = (stage == 0) ? 0.0f : d_U_aux[fidx];
      float u_next = u0 + dt * (acc_prev + a_cur * r);
      if (stage < 3)
        d_U_aux[fidx] = acc_prev + a_acc * r;

      if (v > 0 && sig > 0.0f) {
        const float sv = ibm_solid_vel[3 * (ibm_n0 + tid) + (v - 1)];
        u_next = (u_next + ds * sv) * inv_1pds;
      }
      d_U[fidx] = u_next;

      if (stage == 3 && d_res_accum != nullptr) {
        double diff =
            has_brinkman ? ((double)(u_next - u0) / fmax((double)dt, 1e-30))
                         : (double)r;
        loc_sq += diff * diff;
      }
    }
  }

  if (stage == 3 && d_res_accum != nullptr) {
    s_sum[tid] = loc_sq;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
      if (tid < stride)
        s_sum[tid] += s_sum[tid + stride];
      __syncthreads();
    }
    if (tid == 0)
      atomicAdd_f64(d_res_accum, s_sum[0]);
  }
}

__global__ void __launch_bounds__(128)
octree_fr_rkc2_stage_kernel(
    int owned_count, int stage, int is_last, int has_brinkman, float mu_j,
    float nu_j, float mu_tilde_j, float gamma_j,
    const int *__restrict__ orders, const int *__restrict__ node_offsets,
    const float *__restrict__ dt_elem, const int *__restrict__ elem_ibm_idx,
    const int *__restrict__ ibm_node_offsets, const float *__restrict__ ibm_sigma,
    const float *__restrict__ ibm_solid_vel, float *__restrict__ d_U,
    float *__restrict__ d_U0, float *__restrict__ d_Yprev,
    float *__restrict__ d_F0, const float *__restrict__ d_RHS,
    double *__restrict__ d_res_accum) {
  const int e = (int)blockIdx.x;
  if (e >= owned_count)
    return;
  const int m = orders[e] + 1;
  const int m3 = m * m * m;
  const int n0 = node_offsets[e];
  const float dt = dt_elem[e];
  const int ibm_id = has_brinkman ? elem_ibm_idx[e] : -1;
  const int ibm_n0 = (ibm_id >= 0) ? ibm_node_offsets[ibm_id] : 0;
  const int tid = (int)threadIdx.x;

  __shared__ double s_sum[128];
  double loc_sq = 0.0;

  if (tid < m3) {
    const float sig = (ibm_id >= 0) ? ibm_sigma[ibm_n0 + tid] : 0.0f;
    const float ds = dt * sig;
    const float inv_1pds = (sig > 0.0f) ? (1.0f / (1.0f + ds)) : 1.0f;

    for (int v = 0; v < 4; ++v) {
      const int fidx = 4 * n0 + v * m3 + tid;
      const float r = d_RHS[fidx];
      float y0, u_next, f0_val;
      if (stage == 1) {
        y0 = d_U[fidx];
        d_U0[fidx] = y0;
        d_Yprev[fidx] = y0;
        d_F0[fidx] = r;
        f0_val = r;
        u_next = y0 + dt * mu_tilde_j * r;
      } else {
        y0 = d_U0[fidx];
        const float y_jm1 = d_U[fidx];
        const float y_jm2 = d_Yprev[fidx];
        f0_val = d_F0[fidx];
        u_next = (1.0f - mu_j - nu_j) * y0 + mu_j * y_jm1 + nu_j * y_jm2 +
                 dt * (mu_tilde_j * r + gamma_j * f0_val);
        d_Yprev[fidx] = y_jm1;
      }

      if (v > 0 && sig > 0.0f) {
        const float sv = ibm_solid_vel[3 * (ibm_n0 + tid) + (v - 1)];
        u_next = (u_next + ds * sv) * inv_1pds;
      }
      d_U[fidx] = u_next;

      if (is_last && d_res_accum != nullptr) {
        double diff =
            has_brinkman ? ((double)(u_next - y0) / fmax((double)dt, 1e-30))
                         : (double)f0_val;
        loc_sq += diff * diff;
      }
    }
  }

  if (is_last && d_res_accum != nullptr) {
    s_sum[tid] = loc_sq;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
      if (tid < stride)
        s_sum[tid] += s_sum[tid + stride];
      __syncthreads();
    }
    if (tid == 0)
      atomicAdd_f64(d_res_accum, s_sum[0]);
  }
}

__global__ void __launch_bounds__(128)
octree_fr_brinkman_force_kernel(
    int n_ibm, int owned_count, const int *__restrict__ ibm_elems,
    const int *__restrict__ ibm_node_offsets, const int *__restrict__ orders,
    const int *__restrict__ node_offsets, const float *__restrict__ inv_J,
    float rho, const float *__restrict__ ibm_sigma,
    const float *__restrict__ ibm_solid_vel, const float *__restrict__ d_U,
    double *__restrict__ d_force_accum) {
  const int b = (int)blockIdx.x;
  if (b >= n_ibm)
    return;
  const int e = ibm_elems[b];
  if (e >= owned_count)
    return;
  const int p = orders[e];
  const int oi = p - kMinGPUOrder;
  const int m = p + 1;
  const int m2 = m * m;
  const int m3 = m2 * m;
  const int n0 = node_offsets[e];
  const int ibm_n0 = ibm_node_offsets[b];
  const int tid = (int)threadIdx.x;

  __shared__ double s_fx[128], s_fy[128], s_fz[128];
  double fx = 0.0, fy = 0.0, fz = 0.0;
  if (tid < m3) {
    const int k = tid % m;
    const int j = (tid / m) % m;
    const int i = tid / m2;
    const double w3 = (double)c_w[oi][i] * (double)c_w[oi][j] * (double)c_w[oi][k];
    const double J_e = 1.0 / fmax((double)inv_J[e], 1e-30);
    const double coeff = (double)rho * J_e * w3 * (double)ibm_sigma[ibm_n0 + tid];
    if (coeff != 0.0) {
      const float ux = d_U[4 * n0 + 1 * m3 + tid];
      const float uy = d_U[4 * n0 + 2 * m3 + tid];
      const float uz = d_U[4 * n0 + 3 * m3 + tid];
      fx = coeff * (double)(ux - ibm_solid_vel[3 * (ibm_n0 + tid) + 0]);
      fy = coeff * (double)(uy - ibm_solid_vel[3 * (ibm_n0 + tid) + 1]);
      fz = coeff * (double)(uz - ibm_solid_vel[3 * (ibm_n0 + tid) + 2]);
    }
  }
  s_fx[tid] = fx;
  s_fy[tid] = fy;
  s_fz[tid] = fz;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_fx[tid] += s_fx[tid + stride];
      s_fy[tid] += s_fy[tid + stride];
      s_fz[tid] += s_fz[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomicAdd_f64(&d_force_accum[0], s_fx[0]);
    atomicAdd_f64(&d_force_accum[1], s_fy[0]);
    atomicAdd_f64(&d_force_accum[2], s_fz[0]);
  }
}

__global__ void __launch_bounds__(128)
octree_fr_pack_halo_kernel(
    int n_ids, const int *__restrict__ halo_ids,
    const int *__restrict__ halo_offsets, const int *__restrict__ orders,
    const int *__restrict__ node_offsets, const float *__restrict__ d_U,
    float *__restrict__ d_buf) {
  const int idx_b = (int)blockIdx.x;
  if (idx_b >= n_ids)
    return;
  const int e = halo_ids[idx_b];
  const int m = orders[e] + 1;
  const int n_floats = 4 * m * m * m;
  const int n0 = node_offsets[e];
  const int dst0 = halo_offsets[idx_b];
  for (int t = (int)threadIdx.x; t < n_floats; t += 128)
    d_buf[dst0 + t] = d_U[4 * n0 + t];
}

__global__ void __launch_bounds__(128)
octree_fr_unpack_halo_kernel(
    int n_ids, const int *__restrict__ halo_ids,
    const int *__restrict__ halo_offsets, const int *__restrict__ orders,
    const int *__restrict__ node_offsets, const float *__restrict__ d_buf,
    float *__restrict__ d_U) {
  const int idx_b = (int)blockIdx.x;
  if (idx_b >= n_ids)
    return;
  const int e = halo_ids[idx_b];
  const int m = orders[e] + 1;
  const int n_floats = 4 * m * m * m;
  const int n0 = node_offsets[e];
  const int src0 = halo_offsets[idx_b];
  for (int t = (int)threadIdx.x; t < n_floats; t += 128)
    d_U[4 * n0 + t] = d_buf[src0 + t];
}

static int run_eval_rhs_internal(OctreeFRContext *ctx) {
  cudaError_t rc = cudaSetDevice(ctx->device_id);
  if (rc != cudaSuccess)
    return (int)rc;

  octree_fr_volume_wale_kernel<<<ctx->n_elem, 128>>>(
      ctx->n_elem, nullptr, ctx->n_elem, ctx->d_orders, ctx->d_node_offsets,
      ctx->d_dxyz, ctx->turb_model, ctx->zeta, ctx->nu, ctx->d_U, ctx->d_RHS,
      ctx->d_flux, ctx->d_vgrad, ctx->d_nu_eff);

  if (ctx->n_conf > 0) {
    octree_fr_conf_face_kernel<<<ctx->n_conf, 32>>>(
        ctx->n_conf, nullptr, ctx->d_conf_faces, ctx->d_orders,
        ctx->d_node_offsets, ctx->d_dxyz, ctx->d_inv_J, ctx->node_type,
        ctx->flux_type, ctx->turb_model, ctx->zeta, ctx->nu, ctx->d_U,
        ctx->d_flux, ctx->d_vgrad, ctx->d_nu_eff, ctx->d_RHS);
  }
  if (ctx->n_bnd > 0) {
    octree_fr_bnd_face_kernel<<<ctx->n_bnd, 32>>>(
        ctx->n_bnd, nullptr, ctx->d_bnd_faces, ctx->d_orders,
        ctx->d_node_offsets, ctx->d_dxyz, ctx->d_inv_J, ctx->node_type,
        ctx->flux_type, ctx->turb_model, ctx->zeta, ctx->nu,
        ctx->inlet_vel[0], ctx->inlet_vel[1], ctx->inlet_vel[2],
        ctx->wall_vel[0], ctx->wall_vel[1], ctx->wall_vel[2], ctx->ground_speed,
        ctx->p_out, ctx->d_U, ctx->d_flux, ctx->d_vgrad, ctx->d_nu_eff,
        ctx->d_RHS);
  }
  if (ctx->n_mortar > 0) {
    octree_fr_mortar_face_kernel<<<ctx->n_mortar, 32>>>(
        ctx->n_mortar, nullptr, ctx->d_mortar_meta, ctx->d_mortar_e2m,
        ctx->d_mortar_m2e, ctx->d_orders, ctx->d_node_offsets, ctx->d_dxyz,
        ctx->d_inv_J, ctx->node_type, ctx->flux_type, ctx->turb_model,
        ctx->zeta, ctx->nu, ctx->d_U, ctx->d_flux, ctx->d_vgrad, ctx->d_nu_eff,
        ctx->d_RHS);
  }
  if (ctx->bdf_inv_dt_b0 > 0.0f || ctx->has_bdf_src) {
    octree_fr_bdf_adjust_rhs_kernel<<<ctx->n_elem, 128>>>(
        ctx->n_elem, ctx->bdf_inv_dt_b0, ctx->has_bdf_src, ctx->d_orders,
        ctx->d_node_offsets, ctx->d_U, ctx->d_bdf_src, ctx->d_RHS);
  }
  rc = cudaGetLastError();
  return (int)rc;
}

static int ensure_lsrk_buffers(OctreeFRContext *ctx, int need_f0) {
  cudaError_t rc = cudaSetDevice(ctx->device_id);
  if (rc != cudaSuccess)
    return (int)rc;
  const size_t n4 = 4ULL * (size_t)ctx->total_nodes;
  if (!ctx->d_U_aux) {
    rc = dev_alloc(&ctx->d_U_aux, n4, &ctx->vram_bytes);
    if (rc != cudaSuccess)
      return (int)rc;
  }
  if (need_f0 && !ctx->d_F0) {
    rc = dev_alloc(&ctx->d_F0, n4, &ctx->vram_bytes);
    if (rc != cudaSuccess)
      return (int)rc;
  }
  return 0;
}

static int run_rk324_step_internal(OctreeFRContext *ctx, int want_res,
                                   double *out_res_sq) {
  // Exact Loppi (2019) Table 1 RK3(2)4[2R+] rationals
  static constexpr double kA21 = 11847461282814.0 / 36547543011857.0;
  static constexpr double kA31 = 1017324711453.0 / 9774461848756.0;
  static constexpr double kA32 = 3943225443063.0 / 7078155732230.0;
  static constexpr double kA42 = 8237718856693.0 / 13685301971492.0;
  static constexpr double kA43 = -346793006927.0 / 4029903576067.0;
  static constexpr double kB32 = 57731312506979.0 / 19404895981398.0;
  static constexpr double kB33 = -101169746363290.0 / 37734290219643.0;

  static const float kCur[4] = {(float)kA21, (float)kA32, (float)kA43, (float)kB33};
  static const float kAcc[4] = {(float)kA31, (float)kA42, (float)kB32, 0.0f};

  int rc = ensure_lsrk_buffers(ctx, 0);
  if (rc)
    return rc;
  if (want_res && out_res_sq) {
    cudaError_t crc = cudaMemset(ctx->d_res_accum, 0, sizeof(double));
    if (crc != cudaSuccess)
      return (int)crc;
  }
  for (int st = 0; st < 4; ++st) {
    rc = run_eval_rhs_internal(ctx);
    if (rc)
      return rc;
    if (ctx->owned_count > 0) {
      octree_fr_rk324_stage_kernel<<<ctx->owned_count, 128>>>(
          ctx->owned_count, st, (ctx->n_ibm > 0) ? 1 : 0, kCur[st], kAcc[st],
          ctx->d_orders, ctx->d_node_offsets, ctx->d_dt_elem,
          ctx->d_elem_ibm_idx, ctx->d_ibm_node_offsets, ctx->d_ibm_sigma,
          ctx->d_ibm_solid_vel, ctx->d_U, ctx->d_U0, ctx->d_U_aux, ctx->d_RHS,
          (st == 3 && want_res && out_res_sq) ? ctx->d_res_accum : nullptr);
      cudaError_t crc = cudaGetLastError();
      if (crc != cudaSuccess)
        return (int)crc;
    }
  }
  if (want_res && out_res_sq) {
    double res_sq = 0.0;
    cudaError_t crc = cudaMemcpy(&res_sq, ctx->d_res_accum, sizeof(double),
                                 cudaMemcpyDeviceToHost);
    if (crc != cudaSuccess)
      return (int)crc;
    *out_res_sq = res_sq;
  }
  return 0;
}

static int run_rkc2_step_internal(OctreeFRContext *ctx, int s_stages,
                                  int want_res, double *out_res_sq) {
  const int s = (s_stages < 2) ? 2 : s_stages;
  int rc = ensure_lsrk_buffers(ctx, 1);
  if (rc)
    return rc;
  if (want_res && out_res_sq) {
    cudaError_t crc = cudaMemset(ctx->d_res_accum, 0, sizeof(double));
    if (crc != cudaSuccess)
      return (int)crc;
  }

  // Sommeijer-Shampine-Verwer (1998) RKC2(s) with damping eps = 2/13
  const double eps = 2.0 / 13.0;
  const double w0 = 1.0 + eps / ((double)s * (double)s);
  double *T = (double *)malloc((size_t)(s + 1) * sizeof(double));
  double *Tp = (double *)malloc((size_t)(s + 1) * sizeof(double));
  double *Tpp = (double *)malloc((size_t)(s + 1) * sizeof(double));
  double *b = (double *)malloc((size_t)(s + 1) * sizeof(double));
  if (!T || !Tp || !Tpp || !b) {
    free(T); free(Tp); free(Tpp); free(b);
    return -3;
  }
  T[0] = 1.0;  Tp[0] = 0.0; Tpp[0] = 0.0;
  T[1] = w0;   Tp[1] = 1.0; Tpp[1] = 0.0;
  for (int j = 2; j <= s; ++j) {
    T[j] = 2.0 * w0 * T[j - 1] - T[j - 2];
    Tp[j] = 2.0 * T[j - 1] + 2.0 * w0 * Tp[j - 1] - Tp[j - 2];
    Tpp[j] = 4.0 * Tp[j - 1] + 2.0 * w0 * Tpp[j - 1] - Tpp[j - 2];
    b[j] = Tpp[j] / (Tp[j] * Tp[j]);
  }
  b[0] = b[2];
  b[1] = b[2];
  const double w1 = Tp[s] / Tpp[s];

  for (int j = 1; j <= s; ++j) {
    rc = run_eval_rhs_internal(ctx);
    if (rc) {
      free(T); free(Tp); free(Tpp); free(b);
      return rc;
    }
    float mu_j = 0.0f, nu_j = 0.0f, mu_tilde_j = 0.0f, gamma_j = 0.0f;
    if (j == 1) {
      mu_tilde_j = (float)(b[1] * w1);
    } else {
      mu_j = (float)(2.0 * w0 * b[j] / b[j - 1]);
      nu_j = (float)(-b[j] / b[j - 2]);
      mu_tilde_j = (float)(2.0 * w1 * b[j] / b[j - 1]);
      gamma_j = (float)(-(1.0 - b[j - 1] * T[j - 1]) * (2.0 * w1 * b[j] / b[j - 1]));
    }
    const int is_last = (j == s) ? 1 : 0;
    if (ctx->owned_count > 0) {
      octree_fr_rkc2_stage_kernel<<<ctx->owned_count, 128>>>(
          ctx->owned_count, j, is_last, (ctx->n_ibm > 0) ? 1 : 0, mu_j, nu_j,
          mu_tilde_j, gamma_j, ctx->d_orders, ctx->d_node_offsets,
          ctx->d_dt_elem, ctx->d_elem_ibm_idx, ctx->d_ibm_node_offsets,
          ctx->d_ibm_sigma, ctx->d_ibm_solid_vel, ctx->d_U, ctx->d_U0,
          ctx->d_U_aux, ctx->d_F0, ctx->d_RHS,
          (is_last && want_res && out_res_sq) ? ctx->d_res_accum : nullptr);
      cudaError_t crc = cudaGetLastError();
      if (crc != cudaSuccess) {
        free(T); free(Tp); free(Tpp); free(b);
        return (int)crc;
      }
    }
  }
  free(T); free(Tp); free(Tpp); free(b);

  if (want_res && out_res_sq) {
    double res_sq = 0.0;
    cudaError_t crc = cudaMemcpy(&res_sq, ctx->d_res_accum, sizeof(double),
                                 cudaMemcpyDeviceToHost);
    if (crc != cudaSuccess)
      return (int)crc;
    *out_res_sq = res_sq;
  }
  return 0;
}

static int run_rk3_stage_internal(OctreeFRContext *ctx, int stage,
                                  double *out_res_sq) {
  cudaError_t rc = cudaSetDevice(ctx->device_id);
  if (rc != cudaSuccess)
    return (int)rc;
  if (stage == 2 && out_res_sq) {
    rc = cudaMemset(ctx->d_res_accum, 0, sizeof(double));
    if (rc != cudaSuccess)
      return (int)rc;
  }
  if (ctx->owned_count > 0) {
    octree_fr_rk3_stage_kernel<<<ctx->owned_count, 128>>>(
        ctx->owned_count, stage, (ctx->n_ibm > 0) ? 1 : 0, ctx->d_orders,
        ctx->d_node_offsets, ctx->d_dt_elem, ctx->d_elem_ibm_idx,
        ctx->d_ibm_node_offsets, ctx->d_ibm_sigma, ctx->d_ibm_solid_vel,
        ctx->d_U, ctx->d_U0, ctx->d_RHS,
        (stage == 2 && out_res_sq) ? ctx->d_res_accum : nullptr);
  }
  rc = cudaGetLastError();
  if (rc != cudaSuccess)
    return (int)rc;
  if (stage == 2 && out_res_sq) {
    double res_sq = 0.0;
    rc = cudaMemcpy(&res_sq, ctx->d_res_accum, sizeof(double),
                    cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess)
      return (int)rc;
    *out_res_sq = res_sq;
  }
  return 0;
}

static int ensure_halo_staging(OctreeFRContext *ctx, int n_ids, int buf_floats) {
  cudaError_t rc = cudaSetDevice(ctx->device_id);
  if (rc != cudaSuccess)
    return (int)rc;
  if ((size_t)n_ids > ctx->halo_ids_cap) {
    if (ctx->d_halo_ids)
      cudaFree(ctx->d_halo_ids);
    if (ctx->d_halo_offsets)
      cudaFree(ctx->d_halo_offsets);
    ctx->halo_ids_cap = (size_t)n_ids * 2 + 64;
    rc = cudaMalloc((void **)&ctx->d_halo_ids,
                    ctx->halo_ids_cap * sizeof(int));
    if (rc != cudaSuccess)
      return (int)rc;
    rc = cudaMalloc((void **)&ctx->d_halo_offsets,
                    ctx->halo_ids_cap * sizeof(int));
    if (rc != cudaSuccess)
      return (int)rc;
  }
  if ((size_t)buf_floats > ctx->halo_buf_cap) {
    if (ctx->d_halo_buf)
      cudaFree(ctx->d_halo_buf);
    ctx->halo_buf_cap = (size_t)buf_floats * 2 + 4096;
    rc = cudaMalloc((void **)&ctx->d_halo_buf,
                    ctx->halo_buf_cap * sizeof(float));
    if (rc != cudaSuccess)
      return (int)rc;
  }
  return 0;
}

} // namespace

extern "C" int fsae_octree_fr_create(
    int n_elem, int owned_count, const int *orders, const int *node_offsets,
    const float *dxyz, const float *inv_J, const float *dt_elem, int node_type,
    int flux_type, int turb_model, float zeta, float nu, float rho,
    const float *inlet_vel, const float *wall_vel, float ground_speed,
    float p_out, const float *op_D_p3, const float *op_rL_p3,
    const float *op_rR_p3, const float *op_lL_p3, const float *op_lR_p3,
    const float *op_w_p3, const float *op_D_p4, const float *op_rL_p4,
    const float *op_rR_p4, const float *op_lL_p4, const float *op_lR_p4,
    const float *op_w_p4, int n_conf, const int *conf_faces, int n_bnd,
    const int *bnd_faces, int n_mortar, const int *mortar_meta,
    int n_mortar_mats, const float *mortar_e2m, const float *mortar_m2e,
    int n_ibm, const int *ibm_elems, const int *ibm_node_offsets,
    const float *ibm_sigma, const float *ibm_solid_vel, void **ctx_out) {
  if (!ctx_out || n_elem <= 0 || owned_count < 0 || owned_count > n_elem ||
      !orders || !node_offsets || !dxyz || !inv_J || !dt_elem || !inlet_vel ||
      !wall_vel)
    return -1;

  for (int e = 0; e < n_elem; ++e) {
    if (orders[e] < kMinGPUOrder || orders[e] > kMaxGPUOrder)
      return -2;
  }

  OctreeFRContext *ctx = new OctreeFRContext();
  cudaError_t rc = cudaGetDevice(&ctx->device_id);
  if (rc != cudaSuccess) {
    delete ctx;
    return (int)rc;
  }

  ctx->n_elem = n_elem;
  ctx->owned_count = owned_count;
  ctx->total_nodes = node_offsets[n_elem];
  ctx->owned_dofs = 4 * node_offsets[owned_count];
  ctx->node_type = node_type;
  ctx->flux_type = flux_type;
  ctx->turb_model = turb_model;
  ctx->zeta = zeta;
  ctx->nu = nu;
  ctx->rho = rho;
  memcpy(ctx->inlet_vel, inlet_vel, 3 * sizeof(float));
  memcpy(ctx->wall_vel, wall_vel, 3 * sizeof(float));
  ctx->ground_speed = ground_speed;
  ctx->p_out = p_out;
  ctx->n_conf = n_conf;
  ctx->n_bnd = n_bnd;
  ctx->n_mortar = n_mortar;
  ctx->n_mortar_mats = n_mortar_mats;
  ctx->n_ibm = n_ibm;
  ctx->total_ibm_nodes = (n_ibm > 0 && ibm_node_offsets) ? ibm_node_offsets[n_ibm] : 0;

  // Upload constant operators
  cudaMemcpyToSymbol(c_D, op_D_p3, 16 * sizeof(float), 0);
  cudaMemcpyToSymbol(c_D, op_D_p4, 25 * sizeof(float), 25 * sizeof(float));
  cudaMemcpyToSymbol(c_rL, op_rL_p3, 4 * sizeof(float), 0);
  cudaMemcpyToSymbol(c_rL, op_rL_p4, 5 * sizeof(float), 5 * sizeof(float));
  cudaMemcpyToSymbol(c_rR, op_rR_p3, 4 * sizeof(float), 0);
  cudaMemcpyToSymbol(c_rR, op_rR_p4, 5 * sizeof(float), 5 * sizeof(float));
  cudaMemcpyToSymbol(c_lL, op_lL_p3, 4 * sizeof(float), 0);
  cudaMemcpyToSymbol(c_lL, op_lL_p4, 5 * sizeof(float), 5 * sizeof(float));
  cudaMemcpyToSymbol(c_lR, op_lR_p3, 4 * sizeof(float), 0);
  cudaMemcpyToSymbol(c_lR, op_lR_p4, 5 * sizeof(float), 5 * sizeof(float));
  cudaMemcpyToSymbol(c_w, op_w_p3, 4 * sizeof(float), 0);
  cudaMemcpyToSymbol(c_w, op_w_p4, 5 * sizeof(float), 5 * sizeof(float));

  size_t *vb = &ctx->vram_bytes;
  ctx->h_orders = (int *)malloc((size_t)n_elem * sizeof(int));
  memcpy(ctx->h_orders, orders, (size_t)n_elem * sizeof(int));
  rc = dev_upload(&ctx->d_orders, orders, (size_t)n_elem, vb);
  if (!rc) rc = dev_upload(&ctx->d_node_offsets, node_offsets, (size_t)n_elem + 1, vb);
  if (!rc) rc = dev_upload(&ctx->d_dxyz, dxyz, 3ULL * (size_t)n_elem, vb);
  if (!rc) rc = dev_upload(&ctx->d_inv_J, inv_J, (size_t)n_elem, vb);
  if (!rc) rc = dev_upload(&ctx->d_dt_elem, dt_elem, (size_t)n_elem, vb);

  const size_t tn = (size_t)ctx->total_nodes;
  if (!rc) rc = dev_alloc(&ctx->d_U, 4ULL * tn, vb);
  if (!rc) rc = dev_alloc(&ctx->d_U0, 4ULL * tn, vb);
  if (!rc) rc = dev_alloc(&ctx->d_RHS, 4ULL * tn, vb);
  if (!rc) rc = dev_alloc(&ctx->d_flux, 12ULL * tn, vb);
  if (!rc) rc = dev_alloc(&ctx->d_vgrad, 9ULL * tn, vb);
  if (!rc) rc = dev_alloc(&ctx->d_nu_eff, tn, vb);

  if (!rc) rc = dev_upload(&ctx->d_conf_faces, conf_faces, 4ULL * (size_t)n_conf, vb);
  if (!rc) rc = dev_upload(&ctx->d_bnd_faces, bnd_faces, 3ULL * (size_t)n_bnd, vb);
  if (!rc) rc = dev_upload(&ctx->d_mortar_meta, mortar_meta, 8ULL * (size_t)n_mortar, vb);
  if (!rc) rc = dev_upload(&ctx->d_mortar_e2m, mortar_e2m, 25ULL * (size_t)n_mortar_mats, vb);
  if (!rc) rc = dev_upload(&ctx->d_mortar_m2e, mortar_m2e, 25ULL * (size_t)n_mortar_mats, vb);

  if (!rc && n_ibm > 0) {
    int *h_map = (int *)malloc((size_t)n_elem * sizeof(int));
    for (int e = 0; e < n_elem; ++e)
      h_map[e] = -1;
    for (int b = 0; b < n_ibm; ++b)
      h_map[ibm_elems[b]] = b;
    rc = dev_upload(&ctx->d_elem_ibm_idx, h_map, (size_t)n_elem, vb);
    free(h_map);
    if (!rc) rc = dev_upload(&ctx->d_ibm_elems, ibm_elems, (size_t)n_ibm, vb);
    if (!rc) rc = dev_upload(&ctx->d_ibm_node_offsets, ibm_node_offsets, (size_t)n_ibm + 1, vb);
    if (!rc) rc = dev_upload(&ctx->d_ibm_sigma, ibm_sigma, (size_t)ctx->total_ibm_nodes, vb);
    if (!rc) rc = dev_upload(&ctx->d_ibm_solid_vel, ibm_solid_vel, 3ULL * (size_t)ctx->total_ibm_nodes, vb);
  }
  if (!rc) rc = dev_alloc(&ctx->d_res_accum, 1, vb);
  if (!rc) rc = dev_alloc(&ctx->d_force_accum, 3, vb);

  if (rc != cudaSuccess) {
    fsae_octree_fr_destroy(ctx);
    return (int)rc;
  }
  *ctx_out = ctx;
  return 0;
}

extern "C" void fsae_octree_fr_destroy(void *raw) {
  if (!raw)
    return;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  cudaSetDevice(ctx->device_id);
  cudaFree(ctx->d_orders);
  cudaFree(ctx->d_node_offsets);
  cudaFree(ctx->d_dxyz);
  cudaFree(ctx->d_inv_J);
  cudaFree(ctx->d_dt_elem);
  cudaFree(ctx->d_U);
  cudaFree(ctx->d_U0);
  cudaFree(ctx->d_RHS);
  cudaFree(ctx->d_flux);
  cudaFree(ctx->d_vgrad);
  cudaFree(ctx->d_nu_eff);
  cudaFree(ctx->d_conf_faces);
  cudaFree(ctx->d_bnd_faces);
  cudaFree(ctx->d_mortar_meta);
  cudaFree(ctx->d_mortar_e2m);
  cudaFree(ctx->d_mortar_m2e);
  cudaFree(ctx->d_ibm_elems);
  cudaFree(ctx->d_ibm_node_offsets);
  cudaFree(ctx->d_elem_ibm_idx);
  cudaFree(ctx->d_ibm_sigma);
  cudaFree(ctx->d_ibm_solid_vel);
  cudaFree(ctx->d_res_accum);
  cudaFree(ctx->d_force_accum);
  cudaFree(ctx->d_bdf_src);
  cudaFree(ctx->d_U_aux);
  cudaFree(ctx->d_F0);
  cudaFree(ctx->d_sub_ids);
  cudaFree(ctx->d_halo_ids);
  cudaFree(ctx->d_halo_offsets);
  cudaFree(ctx->d_halo_buf);
  free(ctx->h_orders);
  delete ctx;
}

extern "C" int fsae_octree_fr_vram_bytes(void *raw, size_t *out_bytes) {
  if (!raw || !out_bytes)
    return -1;
  *out_bytes = static_cast<OctreeFRContext *>(raw)->vram_bytes;
  return 0;
}

extern "C" int fsae_octree_fr_upload_state(void *raw, const float *h_U) {
  if (!raw || !h_U)
    return -1;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  cudaSetDevice(ctx->device_id);
  return (int)cudaMemcpy(ctx->d_U, h_U, 4ULL * (size_t)ctx->total_nodes * sizeof(float),
                         cudaMemcpyHostToDevice);
}

extern "C" int fsae_octree_fr_download_state(void *raw, float *h_U) {
  if (!raw || !h_U)
    return -1;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  cudaSetDevice(ctx->device_id);
  return (int)cudaMemcpy(h_U, ctx->d_U, 4ULL * (size_t)ctx->total_nodes * sizeof(float),
                         cudaMemcpyDeviceToHost);
}

extern "C" int fsae_octree_fr_eval_rhs(void *raw, float *h_rhs_opt) {
  if (!raw)
    return -1;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  int rc = run_eval_rhs_internal(ctx);
  if (rc)
    return rc;
  if (h_rhs_opt) {
    return (int)cudaMemcpy(h_rhs_opt, ctx->d_RHS,
                           4ULL * (size_t)ctx->total_nodes * sizeof(float),
                           cudaMemcpyDeviceToHost);
  }
  return 0;
}

extern "C" int fsae_octree_fr_rk3_stage(void *raw, int stage, double *out_res) {
  if (!raw || stage < 0 || stage > 2)
    return -1;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  double res_sq = 0.0;
  int rc = run_rk3_stage_internal(ctx, stage, (stage == 2 && out_res) ? &res_sq : nullptr);
  if (rc)
    return rc;
  if (stage == 2 && out_res)
    *out_res = res_sq; // returns sum of squared residuals; caller normalizes by total_dofs
  return 0;
}

extern "C" int fsae_octree_fr_step_n(void *raw, int n_steps, double *out_res) {
  if (!raw || n_steps < 0)
    return -1;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  double res_sq = 0.0;
  for (int s = 0; s < n_steps; ++s) {
    const int want_res = (s == n_steps - 1) && (out_res != nullptr);
    for (int st = 0; st < 3; ++st) {
      int rc = run_eval_rhs_internal(ctx);
      if (rc)
        return rc;
      rc = run_rk3_stage_internal(ctx, st, (st == 2 && want_res) ? &res_sq : nullptr);
      if (rc)
        return rc;
    }
  }
  if (out_res) {
    double denom = (ctx->owned_dofs > 0) ? (double)ctx->owned_dofs : 1.0;
    *out_res = sqrt(res_sq / denom);
  }
  return 0;
}

extern "C" int fsae_octree_fr_set_bdf_source(void *raw, float inv_dt_b0,
                                             const float *h_src_rhs) {
  if (!raw)
    return -1;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  cudaError_t rc = cudaSetDevice(ctx->device_id);
  if (rc != cudaSuccess)
    return (int)rc;
  ctx->bdf_inv_dt_b0 = inv_dt_b0;
  if (h_src_rhs != nullptr) {
    const size_t n4 = 4ULL * (size_t)ctx->total_nodes;
    if (!ctx->d_bdf_src) {
      rc = dev_alloc(&ctx->d_bdf_src, n4, &ctx->vram_bytes);
      if (rc != cudaSuccess)
        return (int)rc;
    }
    rc = cudaMemcpy(ctx->d_bdf_src, h_src_rhs, n4 * sizeof(float),
                    cudaMemcpyHostToDevice);
    if (rc != cudaSuccess)
      return (int)rc;
    ctx->has_bdf_src = 1;
  } else {
    ctx->has_bdf_src = 0;
  }
  return 0;
}

extern "C" int fsae_octree_fr_step_lsrk_n(void *raw, int n_steps, int scheme_id,
                                          int rkc_stages, double *out_res) {
  if (!raw || n_steps < 0)
    return -1;
  if (scheme_id == 0)
    return fsae_octree_fr_step_n(raw, n_steps, out_res);
  if (scheme_id != 1 && scheme_id != 2)
    return -1;

  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  double res_sq = 0.0;
  for (int s = 0; s < n_steps; ++s) {
    const int want_res = (s == n_steps - 1) && (out_res != nullptr);
    int rc = (scheme_id == 1)
                 ? run_rk324_step_internal(ctx, want_res, want_res ? &res_sq : nullptr)
                 : run_rkc2_step_internal(ctx, rkc_stages, want_res, want_res ? &res_sq : nullptr);
    if (rc)
      return rc;
  }
  if (out_res) {
    double denom = (ctx->owned_dofs > 0) ? (double)ctx->owned_dofs : 1.0;
    *out_res = sqrt(res_sq / denom);
  }
  return 0;
}

extern "C" int fsae_octree_fr_brinkman_forces(void *raw, double *out_f3) {
  if (!raw || !out_f3)
    return -1;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  out_f3[0] = out_f3[1] = out_f3[2] = 0.0;
  if (ctx->n_ibm <= 0)
    return 0;
  cudaError_t rc = cudaSetDevice(ctx->device_id);
  if (rc != cudaSuccess)
    return (int)rc;
  rc = cudaMemset(ctx->d_force_accum, 0, 3 * sizeof(double));
  if (rc != cudaSuccess)
    return (int)rc;
  octree_fr_brinkman_force_kernel<<<ctx->n_ibm, 128>>>(
      ctx->n_ibm, ctx->owned_count, ctx->d_ibm_elems, ctx->d_ibm_node_offsets,
      ctx->d_orders, ctx->d_node_offsets, ctx->d_inv_J, ctx->rho,
      ctx->d_ibm_sigma, ctx->d_ibm_solid_vel, ctx->d_U, ctx->d_force_accum);
  rc = cudaGetLastError();
  if (rc != cudaSuccess)
    return (int)rc;
  return (int)cudaMemcpy(out_f3, ctx->d_force_accum, 3 * sizeof(double),
                         cudaMemcpyDeviceToHost);
}

extern "C" int fsae_octree_fr_pack_halo(void *raw, int n_ids,
                                        const int *h_elem_ids, float *h_buf,
                                        int buf_floats) {
  if (!raw || n_ids < 0)
    return -1;
  if (n_ids == 0)
    return 0;
  if (!h_elem_ids || !h_buf)
    return -1;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  int rc = ensure_halo_staging(ctx, n_ids, buf_floats);
  if (rc)
    return rc;
  int *h_offs = (int *)malloc((size_t)n_ids * sizeof(int));
  if (!h_offs)
    return -3;
  int off = 0;
  for (int k = 0; k < n_ids; ++k) {
    const int eid = h_elem_ids[k];
    if (eid < 0 || eid >= ctx->n_elem) {
      free(h_offs);
      return -1;
    }
    h_offs[k] = off;
    int m = ctx->h_orders[eid] + 1;
    off += 4 * m * m * m;
  }
  if (off > buf_floats) {
    free(h_offs);
    return -1;
  }
  cudaError_t crc = cudaMemcpy(ctx->d_halo_ids, h_elem_ids, (size_t)n_ids * sizeof(int), cudaMemcpyHostToDevice);
  if (crc == cudaSuccess)
    crc = cudaMemcpy(ctx->d_halo_offsets, h_offs, (size_t)n_ids * sizeof(int), cudaMemcpyHostToDevice);
  free(h_offs);
  if (crc != cudaSuccess)
    return (int)crc;
  octree_fr_pack_halo_kernel<<<n_ids, 128>>>(
      n_ids, ctx->d_halo_ids, ctx->d_halo_offsets, ctx->d_orders,
      ctx->d_node_offsets, ctx->d_U, ctx->d_halo_buf);
  crc = cudaGetLastError();
  if (crc != cudaSuccess)
    return (int)crc;
  return (int)cudaMemcpy(h_buf, ctx->d_halo_buf, (size_t)off * sizeof(float),
                         cudaMemcpyDeviceToHost);
}

extern "C" int fsae_octree_fr_unpack_halo(void *raw, int n_ids,
                                          const int *h_elem_ids,
                                          const float *h_buf, int buf_floats) {
  if (!raw || n_ids < 0)
    return -1;
  if (n_ids == 0)
    return 0;
  if (!h_elem_ids || !h_buf)
    return -1;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  int rc = ensure_halo_staging(ctx, n_ids, buf_floats);
  if (rc)
    return rc;
  int *h_offs = (int *)malloc((size_t)n_ids * sizeof(int));
  if (!h_offs)
    return -3;
  int off = 0;
  for (int k = 0; k < n_ids; ++k) {
    const int eid = h_elem_ids[k];
    if (eid < 0 || eid >= ctx->n_elem) {
      free(h_offs);
      return -1;
    }
    h_offs[k] = off;
    int m = ctx->h_orders[eid] + 1;
    off += 4 * m * m * m;
  }
  if (off > buf_floats) {
    free(h_offs);
    return -1;
  }
  cudaError_t crc = cudaMemcpy(ctx->d_halo_ids, h_elem_ids, (size_t)n_ids * sizeof(int), cudaMemcpyHostToDevice);
  if (crc == cudaSuccess)
    crc = cudaMemcpy(ctx->d_halo_offsets, h_offs, (size_t)n_ids * sizeof(int), cudaMemcpyHostToDevice);
  free(h_offs);
  if (crc != cudaSuccess)
    return (int)crc;
  crc = cudaMemcpy(ctx->d_halo_buf, h_buf, (size_t)off * sizeof(float), cudaMemcpyHostToDevice);
  if (crc != cudaSuccess)
    return (int)crc;
  octree_fr_unpack_halo_kernel<<<n_ids, 128>>>(
      n_ids, ctx->d_halo_ids, ctx->d_halo_offsets, ctx->d_orders,
      ctx->d_node_offsets, ctx->d_halo_buf, ctx->d_U);
  return (int)cudaGetLastError();
}

namespace {

static __device__ __forceinline__ void contract_3d_f32(
    int tid, int m, int m2, int m3, const float s_M[25], int transpose,
    const float *s_in, float *s_buf, float *s_out) {
  const int k = tid % m;
  const int j = (tid / m) % m;
  const int i = tid / m2;

  if (tid < m3) {
    float acc = 0.0f;
    for (int a = 0; a < m; ++a) {
      float w = transpose ? s_M[a * m + i] : s_M[i * m + a];
      acc += w * s_in[(a * m + j) * m + k];
    }
    s_out[tid] = acc;
  }
  __syncthreads();
  if (tid < m3) {
    float acc = 0.0f;
    for (int a = 0; a < m; ++a) {
      float w = transpose ? s_M[a * m + j] : s_M[j * m + a];
      acc += w * s_out[(i * m + a) * m + k];
    }
    s_buf[tid] = acc;
  }
  __syncthreads();
  if (tid < m3) {
    float acc = 0.0f;
    for (int a = 0; a < m; ++a) {
      float w = transpose ? s_M[a * m + k] : s_M[k * m + a];
      acc += w * s_buf[(i * m + j) * m + a];
    }
    s_out[tid] = acc;
  }
  __syncthreads();
}

__global__ void __launch_bounds__(128)
octree_wafr_apply_kernel(
    int n_elem, int m, const float *__restrict__ d_P1d,
    const float *__restrict__ d_V1d, const float *__restrict__ d_Minv1d,
    const float *__restrict__ d_inv_w, const float *__restrict__ d_r,
    float *__restrict__ d_y) {
  const int e = (int)blockIdx.x;
  if (e >= n_elem)
    return;
  const int m2 = m * m;
  const int m3 = m2 * m;
  const int tid = (int)threadIdx.x;

  __shared__ float s_P[25], s_V[25], s_Minv[25];
  __shared__ float s_0[125], s_1[125], s_2[125];

  if (tid < m2) {
    s_P[tid] = d_P1d[tid];
    s_V[tid] = d_V1d[tid];
    s_Minv[tid] = d_Minv1d[tid];
  }
  if (tid < m3)
    s_0[tid] = d_r[e * m3 + tid];
  __syncthreads();

  contract_3d_f32(tid, m, m2, m3, s_Minv, 0, s_0, s_2, s_1);
  contract_3d_f32(tid, m, m2, m3, s_V, 0, s_1, s_2, s_0);
  if (tid < m3)
    s_0[tid] *= d_inv_w[e * m3 + tid];
  __syncthreads();
  contract_3d_f32(tid, m, m2, m3, s_P, 0, s_0, s_2, s_1);

  if (tid < m3)
    d_y[e * m3 + tid] = s_1[tid];
}

__global__ void __launch_bounds__(128)
octree_wafr_vjp_kernel(
    int n_elem, int m, const float *__restrict__ d_P1d,
    const float *__restrict__ d_V1d, const float *__restrict__ d_Minv1d,
    const float *__restrict__ d_inv_w, const float *__restrict__ d_r,
    const float *__restrict__ d_ybar, float *__restrict__ d_rbar,
    float *__restrict__ d_wbar) {
  const int e = (int)blockIdx.x;
  if (e >= n_elem)
    return;
  const int m2 = m * m;
  const int m3 = m2 * m;
  const int tid = (int)threadIdx.x;

  __shared__ float s_P[25], s_V[25], s_Minv[25];
  __shared__ float s_0[125], s_1[125], s_2[125], s_b[125];

  if (tid < m2) {
    s_P[tid] = d_P1d[tid];
    s_V[tid] = d_V1d[tid];
    s_Minv[tid] = d_Minv1d[tid];
  }
  if (tid < m3)
    s_0[tid] = d_r[e * m3 + tid];
  __syncthreads();

  // a = V_3d(Minv_3d(r)) saved in s_0
  contract_3d_f32(tid, m, m2, m3, s_Minv, 0, s_0, s_2, s_1);
  contract_3d_f32(tid, m, m2, m3, s_V, 0, s_1, s_2, s_0);

  // b = P^T_3d(y_bar)
  if (tid < m3)
    s_1[tid] = d_ybar[e * m3 + tid];
  __syncthreads();
  contract_3d_f32(tid, m, m2, m3, s_P, 1, s_1, s_2, s_b);

  if (tid < m3) {
    const float iw = d_inv_w[e * m3 + tid];
    d_wbar[e * m3 + tid] = -(iw * iw) * s_0[tid] * s_b[tid];
    s_0[tid] = iw * s_b[tid];
  }
  __syncthreads();

  // r_bar = Minv^T_3d(V^T_3d(inv_w * b))
  contract_3d_f32(tid, m, m2, m3, s_V, 1, s_0, s_2, s_1);
  contract_3d_f32(tid, m, m2, m3, s_Minv, 1, s_1, s_2, s_0);
  if (tid < m3)
    d_rbar[e * m3 + tid] = s_0[tid];
}

} // namespace

extern "C" int fsae_octree_fr_eval_rhs_subset(
    void *raw, int n_elem_eval, int n_write_rhs, const int *h_elem_ids,
    int n_active_conf, const int *h_conf_ids, int n_active_bnd,
    const int *h_bnd_ids, int n_active_mortar, const int *h_mortar_ids,
    float *h_rhs_opt) {
  if (!raw || n_elem_eval < 0 || n_write_rhs < 0 || n_write_rhs > n_elem_eval ||
      n_active_conf < 0 || n_active_bnd < 0 || n_active_mortar < 0)
    return -1;
  if ((n_elem_eval > 0 && !h_elem_ids) || (n_active_conf > 0 && !h_conf_ids) ||
      (n_active_bnd > 0 && !h_bnd_ids) || (n_active_mortar > 0 && !h_mortar_ids))
    return -1;
  OctreeFRContext *ctx = static_cast<OctreeFRContext *>(raw);
  cudaError_t rc = cudaSetDevice(ctx->device_id);
  if (rc != cudaSuccess)
    return (int)rc;

  rc = cudaMemset(ctx->d_RHS, 0, 4ULL * (size_t)ctx->total_nodes * sizeof(float));
  if (rc != cudaSuccess)
    return (int)rc;

  const size_t need = (size_t)n_elem_eval + (size_t)n_active_conf +
                      (size_t)n_active_bnd + (size_t)n_active_mortar;
  if (need > 0 && need > ctx->sub_ids_cap) {
    if (ctx->d_sub_ids) {
      cudaFree(ctx->d_sub_ids);
      ctx->d_sub_ids = nullptr;
      ctx->sub_ids_cap = 0;
    }
    const size_t new_cap = need * 2 + 64;
    rc = cudaMalloc((void **)&ctx->d_sub_ids, new_cap * sizeof(int));
    if (rc != cudaSuccess)
      return (int)rc;
    ctx->sub_ids_cap = new_cap;
  }

  int *d_elem_sub = ctx->d_sub_ids;
  int *d_conf_sub = d_elem_sub + n_elem_eval;
  int *d_bnd_sub = d_conf_sub + n_active_conf;
  int *d_mortar_sub = d_bnd_sub + n_active_bnd;

  if (n_elem_eval > 0) {
    rc = cudaMemcpy(d_elem_sub, h_elem_ids, (size_t)n_elem_eval * sizeof(int), cudaMemcpyHostToDevice);
    if (rc != cudaSuccess)
      return (int)rc;
  }
  if (n_active_conf > 0) {
    rc = cudaMemcpy(d_conf_sub, h_conf_ids, (size_t)n_active_conf * sizeof(int), cudaMemcpyHostToDevice);
    if (rc != cudaSuccess)
      return (int)rc;
  }
  if (n_active_bnd > 0) {
    rc = cudaMemcpy(d_bnd_sub, h_bnd_ids, (size_t)n_active_bnd * sizeof(int), cudaMemcpyHostToDevice);
    if (rc != cudaSuccess)
      return (int)rc;
  }
  if (n_active_mortar > 0) {
    rc = cudaMemcpy(d_mortar_sub, h_mortar_ids, (size_t)n_active_mortar * sizeof(int), cudaMemcpyHostToDevice);
    if (rc != cudaSuccess)
      return (int)rc;
  }

  if (n_elem_eval > 0) {
    octree_fr_volume_wale_kernel<<<n_elem_eval, 128>>>(
        n_elem_eval, d_elem_sub, n_write_rhs, ctx->d_orders,
        ctx->d_node_offsets, ctx->d_dxyz, ctx->turb_model, ctx->zeta, ctx->nu,
        ctx->d_U, ctx->d_RHS, ctx->d_flux, ctx->d_vgrad, ctx->d_nu_eff);
  }
  if (n_active_conf > 0) {
    octree_fr_conf_face_kernel<<<n_active_conf, 32>>>(
        n_active_conf, d_conf_sub, ctx->d_conf_faces, ctx->d_orders,
        ctx->d_node_offsets, ctx->d_dxyz, ctx->d_inv_J, ctx->node_type,
        ctx->flux_type, ctx->turb_model, ctx->zeta, ctx->nu, ctx->d_U,
        ctx->d_flux, ctx->d_vgrad, ctx->d_nu_eff, ctx->d_RHS);
  }
  if (n_active_bnd > 0) {
    octree_fr_bnd_face_kernel<<<n_active_bnd, 32>>>(
        n_active_bnd, d_bnd_sub, ctx->d_bnd_faces, ctx->d_orders,
        ctx->d_node_offsets, ctx->d_dxyz, ctx->d_inv_J, ctx->node_type,
        ctx->flux_type, ctx->turb_model, ctx->zeta, ctx->nu,
        ctx->inlet_vel[0], ctx->inlet_vel[1], ctx->inlet_vel[2],
        ctx->wall_vel[0], ctx->wall_vel[1], ctx->wall_vel[2], ctx->ground_speed,
        ctx->p_out, ctx->d_U, ctx->d_flux, ctx->d_vgrad, ctx->d_nu_eff,
        ctx->d_RHS);
  }
  if (n_active_mortar > 0) {
    octree_fr_mortar_face_kernel<<<n_active_mortar, 32>>>(
        n_active_mortar, d_mortar_sub, ctx->d_mortar_meta, ctx->d_mortar_e2m,
        ctx->d_mortar_m2e, ctx->d_orders, ctx->d_node_offsets, ctx->d_dxyz,
        ctx->d_inv_J, ctx->node_type, ctx->flux_type, ctx->turb_model,
        ctx->zeta, ctx->nu, ctx->d_U, ctx->d_flux, ctx->d_vgrad, ctx->d_nu_eff,
        ctx->d_RHS);
  }
  rc = cudaGetLastError();
  if (rc != cudaSuccess)
    return (int)rc;
  if (h_rhs_opt) {
    return (int)cudaMemcpy(h_rhs_opt, ctx->d_RHS,
                           4ULL * (size_t)ctx->total_nodes * sizeof(float),
                           cudaMemcpyDeviceToHost);
  }
  return 0;
}

extern "C" int fsae_wafr_apply_f32(
    int n_elem, int p, const float *h_P1d, const float *h_V1d,
    const float *h_Minv1d, const float *h_inv_w, const float *h_r, float *h_y) {
  if (n_elem <= 0 || !h_P1d || !h_V1d || !h_Minv1d || !h_inv_w || !h_r || !h_y)
    return -1;
  if (p < kMinGPUOrder || p > kMaxGPUOrder)
    return -2;
  const int m = p + 1;
  const size_t m2 = (size_t)m * (size_t)m;
  const size_t tot = (size_t)n_elem * m2 * (size_t)m;

  float *d_P = nullptr, *d_V = nullptr, *d_Minv = nullptr;
  float *d_iw = nullptr, *d_r = nullptr, *d_y = nullptr;
  size_t dummy = 0;
  cudaError_t rc = dev_upload(&d_P, h_P1d, m2, &dummy);
  if (!rc) rc = dev_upload(&d_V, h_V1d, m2, &dummy);
  if (!rc) rc = dev_upload(&d_Minv, h_Minv1d, m2, &dummy);
  if (!rc) rc = dev_upload(&d_iw, h_inv_w, tot, &dummy);
  if (!rc) rc = dev_upload(&d_r, h_r, tot, &dummy);
  if (!rc) rc = dev_alloc(&d_y, tot, &dummy);
  if (!rc) {
    octree_wafr_apply_kernel<<<n_elem, 128>>>(n_elem, m, d_P, d_V, d_Minv, d_iw, d_r, d_y);
    rc = cudaGetLastError();
  }
  if (!rc) rc = cudaMemcpy(h_y, d_y, tot * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_P); cudaFree(d_V); cudaFree(d_Minv);
  cudaFree(d_iw); cudaFree(d_r); cudaFree(d_y);
  return (int)rc;
}

extern "C" int fsae_wafr_vjp_f32(
    int n_elem, int p, const float *h_P1d, const float *h_V1d,
    const float *h_Minv1d, const float *h_inv_w, const float *h_r,
    const float *h_ybar, float *h_rbar, float *h_wbar) {
  if (n_elem <= 0 || !h_P1d || !h_V1d || !h_Minv1d || !h_inv_w || !h_r ||
      !h_ybar || !h_rbar || !h_wbar)
    return -1;
  if (p < kMinGPUOrder || p > kMaxGPUOrder)
    return -2;
  const int m = p + 1;
  const size_t m2 = (size_t)m * (size_t)m;
  const size_t tot = (size_t)n_elem * m2 * (size_t)m;

  float *d_P = nullptr, *d_V = nullptr, *d_Minv = nullptr;
  float *d_iw = nullptr, *d_r = nullptr, *d_yb = nullptr, *d_rb = nullptr, *d_wb = nullptr;
  size_t dummy = 0;
  cudaError_t rc = dev_upload(&d_P, h_P1d, m2, &dummy);
  if (!rc) rc = dev_upload(&d_V, h_V1d, m2, &dummy);
  if (!rc) rc = dev_upload(&d_Minv, h_Minv1d, m2, &dummy);
  if (!rc) rc = dev_upload(&d_iw, h_inv_w, tot, &dummy);
  if (!rc) rc = dev_upload(&d_r, h_r, tot, &dummy);
  if (!rc) rc = dev_upload(&d_yb, h_ybar, tot, &dummy);
  if (!rc) rc = dev_alloc(&d_rb, tot, &dummy);
  if (!rc) rc = dev_alloc(&d_wb, tot, &dummy);
  if (!rc) {
    octree_wafr_vjp_kernel<<<n_elem, 128>>>(
        n_elem, m, d_P, d_V, d_Minv, d_iw, d_r, d_yb, d_rb, d_wb);
    rc = cudaGetLastError();
  }
  if (!rc) rc = cudaMemcpy(h_rbar, d_rb, tot * sizeof(float), cudaMemcpyDeviceToHost);
  if (!rc) rc = cudaMemcpy(h_wbar, d_wb, tot * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_P); cudaFree(d_V); cudaFree(d_Minv);
  cudaFree(d_iw); cudaFree(d_r); cudaFree(d_yb); cudaFree(d_rb); cudaFree(d_wb);
  return (int)rc;
}
