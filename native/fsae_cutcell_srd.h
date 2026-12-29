#pragma once
#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef FSAE_EXT_EXPORTS
#    define FSAE_API __declspec(dllexport)
#  else
#    define FSAE_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#  define FSAE_API __attribute__((visibility("default")))
#else
#  define FSAE_API
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* Interior AC face integral, row-major [p/rho,u,v,w]. Faces [i,j,axis+1] with
 * signed one-based axis, metrics [area,distance,mixing length]. Zero rhs and
 * optional filter [n,4] before calling. NULL selects second differences. */
FSAE_API void fsae_ac_faces(int nf, double c, double nu, double dissipation,
                            const int *faces, const double *metrics,
                            const double *state, double *rhs, double *filter);
/* Host arrays. Packed graph = forward then transpose CSR, each consisting
 * of n+1 offsets followed by nnz indices. Weights = n doubles V/N.
 * Values and output are row-major [n,width]. Delta maps increments to
 * increments; the caller adds the result to the stage state.
 * Wall rows = [relative velocity(3), unit normal(3), distance, dp/ds].
 * Output = [traction on fluid(3), y+]. Mode bit 0 selects Reichardt,
 * bit 1 enables the pressure gradient term. */
#define DECLARE_SRD(S, T)                                                      \
  FSAE_API int fsae_cutcell_geom_vjp##S(int n, int edge, double reserved1,     \
                                        double reserved2, const T *rows,       \
                                        T *out);                               \
  FSAE_API int fsae_weighted_srd_step##S(int n, int width, int nnz,            \
                                         const int *graph,                     \
                                         const double *weights,                \
                                         const T *values, T *out);             \
  FSAE_API int fsae_delta_srd_step##S(int n, int width, int nnz,               \
                                      const int *graph, const double *weights, \
                                      const T *values, T *out);                \
  FSAE_API int fsae_offwall_wall_model##S(int n, int mode, double rho,         \
                                          double mu, const T *rows, T *out);
DECLARE_SRD(, double)
DECLARE_SRD(_f32, float)
#ifdef FSAE_CUDA
DECLARE_SRD(_cuda, double)
DECLARE_SRD(_cuda_f32, float)
FSAE_API int fsae_ac_faces_cuda_dev(int nf, double c, double nu,
                                    double dissipation, const int *d_faces,
                                    const double *d_metrics,
                                    const double *d_state, double *d_rhs,
                                    double *d_filter, void *stream);
FSAE_API int fsae_ac_boundary_cuda_dev(int nb, int farfield, double speed,
                                       double c, const int *d_bnd_ids,
                                       const double *d_bnd_area,
                                       const int *d_bnd_fcode,
                                       const double *d_state, double *d_rhs,
                                       void *stream);
FSAE_API int fsae_wm_gather_cuda_dev(int n, int k_nn, const int *d_ref_cells,
                                     const double *d_ref_weights,
                                     const double *d_state, double *d_wm_in,
                                     double ground_speed, void *stream);
FSAE_API int fsae_wm_scatter_cuda_dev(int n, const int *d_cell_ids,
                                      const double *d_scale,
                                      const double *d_out, double *d_rhs,
                                      void *stream);
FSAE_API int fsae_ibm_rk3_stage_cuda_dev(
    int n_own, const double *d_base, const double *d_rhs, const double *d_scale,
    const double *d_denom_inv, const double *d_brink_target,
    const double *d_blend_state, double blend_alpha, double *d_out,
    void *stream);
FSAE_API int fsae_cutcell_wall_scale_cuda_dev(
    int n_tot, const double *d_state, const double *d_wall,
    const double *d_wall_an, const double *d_scale, const double *d_srd_w,
    double *d_rhs, double *d_weighted, void *stream);
FSAE_API int fsae_cutcell_srd_post_cuda_dev(int n_tot, int q_row_stride,
                                            int q_col_stride,
                                            const double *d_vhat_inv,
                                            double *d_q_buf, void *stream);
FSAE_API int fsae_cutcell_rk3_update_cuda_dev(
    int n_own, int inc_row_stride, int inc_col_stride, const double *d_state,
    const double *d_s_prev, const double *d_inc, const double *d_n_inv,
    int stage_mode, double *d_out, void *stream);
FSAE_API int fsae_mrf_coriolis_cuda_dev(int n_mrf, const int *d_cell_ids,
                                        const double *d_vol,
                                        const double *d_omega,
                                        const double *d_state, double *d_rhs,
                                        void *stream);
FSAE_API int fsae_porous_implicit_cuda_dev(
    int n_por, const int *d_cell_ids, const double *d_chi,
    const double *d_sigma, const double *d_D, const double *d_F,
    const double *d_body_vel, const double *d_state_prev, double dt, double nu,
    double *d_state_out, void *stream);
FSAE_API int fsae_srd_local_bytes(void);
#endif
#undef DECLARE_SRD
#ifdef __cplusplus
}
#endif
