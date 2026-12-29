#pragma once
#include "fsae_cutcell_srd.h"
#ifdef __cplusplus
extern "C" {
#endif
FSAE_API int fsae_cuda_enabled(void);
FSAE_API int fsae_synth_linked(void);
/* Host arrays, n rows. The caller selects porous box points and tangential
   off-wall samples. Scalars are SI. mode 0 Spalding, 1 Reichardt.
   sink input [u,v,w,Dx,Dy,Dz,Fx,Fy,Fz], output force per volume [x,y,z].
   wall input [ut,vt,wt,distance], output traction on fluid [x,y,z,y+].
   Return zero on success. */
#define FSAE_DECLARE(suffix, T)                                                \
  FSAE_API int fsae_darcy_forchheimer_sink##suffix(int n, int mode,            \
                                                   double rho, double mu,      \
                                                   const T *in, T *out);       \
  FSAE_API int fsae_wall_law_ac_fr_rhs##suffix(int n, int mode, double rho,    \
                                               double mu, const T *in,         \
                                               T *out);
FSAE_DECLARE(, double)
FSAE_DECLARE(_f32, float)
#ifdef FSAE_CUDA
FSAE_DECLARE(_cuda, double)
FSAE_DECLARE(_cuda_f32, float)
FSAE_API int fsae_offwall_wall_model_cuda_dev(int n, int mode, double rho,
                                              double mu, const double *d_in,
                                              double *d_out, void *stream);
FSAE_API int fsae_local_bytes(void);
#endif
#ifdef __cplusplus
}
#endif
