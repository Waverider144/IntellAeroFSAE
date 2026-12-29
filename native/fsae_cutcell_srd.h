#pragma once
#ifdef __cplusplus
extern "C" {
#endif
/* Interior AC face integral, row-major [p/rho,u,v,w]. Faces [i,j,axis+1] with
 * signed one-based axis, metrics [area,distance,mixing length]. Zero rhs and
 * optional filter [n,4] before calling. NULL selects second differences. */
void fsae_ac_faces(int nf, double c, double nu, double dissipation,
                   const int *faces, const double *metrics, const double *state,
                   double *rhs, double *filter);
/* Host arrays. Packed graph = forward then transpose CSR, each consisting
 * of n+1 offsets followed by nnz indices. Weights = n doubles V/N.
 * Values and output are row-major [n,width]. Delta maps increments to
 * increments; the caller adds the result to the stage state.
 * Wall rows = [relative velocity(3), unit normal(3), distance, dp/ds].
 * Output = [traction on fluid(3), y+]. Mode bit 0 selects Reichardt,
 * bit 1 enables the pressure gradient term. */
#define DECLARE_SRD(S, T)                                                      \
  int fsae_cutcell_geom_vjp##S(int n, int edge, double reserved1,              \
                               double reserved2, const T *rows, T *out);       \
  int fsae_weighted_srd_step##S(int n, int width, int nnz, const int *graph,   \
                                const double *weights, const T *values,        \
                                T *out);                                       \
  int fsae_delta_srd_step##S(int n, int width, int nnz, const int *graph,      \
                             const double *weights, const T *values, T *out);  \
  int fsae_offwall_wall_model##S(int n, int mode, double rho, double mu,       \
                                 const T *rows, T *out);
DECLARE_SRD(, double)
DECLARE_SRD(_f32, float)
#ifdef FSAE_CUDA
DECLARE_SRD(_cuda, double)
DECLARE_SRD(_cuda_f32, float)
int fsae_ac_faces_cuda_dev(int nf, double c, double nu, double dissipation,
                           const int *d_faces, const double *d_metrics,
                           const double *d_state, double *d_rhs,
                           double *d_filter, void *stream);
int fsae_srd_local_bytes(void);
#endif
#undef DECLARE_SRD
#ifdef __cplusplus
}
#endif
