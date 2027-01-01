#pragma once

#include "fsae_cutcell_srd.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

FSAE_API int fsae_octree_fr_cuda_available(void);

#ifdef FSAE_CUDA
/*
 * Resident-VRAM FP32 high-order octree FR context (strictly p >= 3, p in {3, 4}).
 * All pointers on create are host pointers copied once to device VRAM.
 * Returns 0 on success, -2 if any element has p < 3 or p > 4, or CUDA error code.
 */
FSAE_API int fsae_octree_fr_create(
    int n_elem,
    int owned_count,
    const int *orders,
    const int *node_offsets, /* length n_elem + 1 */
    const float *dxyz,       /* 3 * n_elem */
    const float *inv_J,      /* n_elem */
    const float *dt_elem,    /* n_elem */
    int node_type,           /* 0=lobatto, 1=gauss */
    int flux_type,           /* 0=rusanov, 1=hll/llf */
    int turb_model,          /* 0=none, 1=wale, 2=smagorinsky */
    float zeta,
    float nu,
    float rho,
    const float *inlet_vel,  /* 3 */
    const float *wall_vel,   /* 3 */
    float ground_speed,
    float p_out,
    const float *op_D_p3,    /* 16 */
    const float *op_rL_p3,   /* 4 */
    const float *op_rR_p3,   /* 4 */
    const float *op_lL_p3,   /* 4 */
    const float *op_lR_p3,   /* 4 */
    const float *op_w_p3,    /* 4 */
    const float *op_D_p4,    /* 25 */
    const float *op_rL_p4,   /* 5 */
    const float *op_rR_p4,   /* 5 */
    const float *op_lL_p4,   /* 5 */
    const float *op_lR_p4,   /* 5 */
    const float *op_w_p4,    /* 5 */
    int n_conf,
    const int *conf_faces,   /* 4 * n_conf: el, fl, er, fr */
    int n_bnd,
    const int *bnd_faces,    /* 3 * n_bnd: e, f, bc_id */
    int n_mortar,
    const int *mortar_meta,  /* 8 * n_mortar: ec, fc, ef, ff, mat_ac, mat_bc, mat_af, mat_bf */
    int n_mortar_mats,
    const float *mortar_e2m, /* n_mortar_mats * 25 (zero-padded 5x5 row-major) */
    const float *mortar_m2e, /* n_mortar_mats * 25 (zero-padded 5x5 row-major) */
    int n_ibm,
    const int *ibm_elems,        /* n_ibm */
    const int *ibm_node_offsets, /* n_ibm + 1 */
    const float *ibm_sigma,      /* total_ibm_nodes */
    const float *ibm_solid_vel,  /* 3 * total_ibm_nodes */
    void **ctx_out);

FSAE_API void fsae_octree_fr_destroy(void *ctx);
FSAE_API int fsae_octree_fr_vram_bytes(void *ctx, size_t *out_bytes);
FSAE_API int fsae_octree_fr_upload_state(void *ctx, const float *h_U);
FSAE_API int fsae_octree_fr_download_state(void *ctx, float *h_U);
FSAE_API int fsae_octree_fr_eval_rhs(void *ctx, float *h_rhs_opt);
FSAE_API int fsae_octree_fr_rk3_stage(void *ctx, int stage, double *out_res);
FSAE_API int fsae_octree_fr_step_n(void *ctx, int n_steps, double *out_res);
FSAE_API int fsae_octree_fr_brinkman_forces(void *ctx, double *out_f3);
FSAE_API int fsae_octree_fr_pack_halo(void *ctx, int n_ids, const int *h_elem_ids,
                                      float *h_buf, int buf_floats);
FSAE_API int fsae_octree_fr_unpack_halo(void *ctx, int n_ids, const int *h_elem_ids,
                                        const float *h_buf, int buf_floats);

/* Phase T1: Dual-time BDF source & low-storage RK3(2)4 / Chebyshev RKC2(s) */
FSAE_API int fsae_octree_fr_set_bdf_source(void *ctx, float inv_dt_b0,
                                           const float *h_src_rhs);
FSAE_API int fsae_octree_fr_step_lsrk_n(void *ctx, int n_steps, int scheme_id,
                                        int rkc_stages, double *out_res);

/* Phase T2: Active-subset RHS evaluation for power-of-2 bucketed LTS */
FSAE_API int fsae_octree_fr_eval_rhs_subset(
    void *ctx, int n_elem_eval, int n_write_rhs, const int *h_elem_ids,
    int n_active_conf, const int *h_conf_ids,
    int n_active_bnd, const int *h_bnd_ids,
    int n_active_mortar, const int *h_mortar_ids,
    float *h_rhs_opt);

/* Phase T3: Matrix-free Weight-Adjusted FR (WAFR) apply & analytical VJP (3 <= p <= 4) */
FSAE_API int fsae_wafr_apply_f32(
    int n_elem, int p,
    const float *h_P1d, const float *h_V1d, const float *h_Minv1d,
    const float *h_inv_w, const float *h_r, float *h_y);
FSAE_API int fsae_wafr_vjp_f32(
    int n_elem, int p,
    const float *h_P1d, const float *h_V1d, const float *h_Minv1d,
    const float *h_inv_w, const float *h_r, const float *h_ybar,
    float *h_rbar, float *h_wbar);
#endif

#ifdef __cplusplus
}
#endif
