#include "fsae_ext.h"
#include "fsae_cutcell_srd.inc"
#ifndef FSAE_CUDA
#include "fsae_octree_fr.h"
int fsae_octree_fr_cuda_available(void) { return 0; }
#endif

int fsae_cuda_enabled(void) {
#ifdef FSAE_CUDA
  return 1;
#else
  return 0;
#endif
}
int fsae_synth_linked(void) {
#ifdef FSAE_SYNTH
  return 1;
#else
  return 0;
#endif
}
#define CPU(name, T, op, ni, no)                                               \
  int name(int n, int mode, double rho, double mu, const T *in, T *out) {      \
    if (n < 0 || !in || !out || !(rho > 0 && mu > 0))                          \
      return -1;                                                               \
    _Pragma("omp parallel for schedule(static) if(n>=16384)") for (int i = 0;  \
                                                                   i < n; ++i) \
        op(mode, rho, mu, in + ni##LL * i, out + no##LL * i);                  \
    return 0;                                                                  \
  }
CPU(fsae_darcy_forchheimer_sink, double, sink64, 9, 3)
CPU(fsae_darcy_forchheimer_sink_f32, float, sink32, 9, 3)
CPU(fsae_wall_law_ac_fr_rhs, double, wall64, 4, 4)
CPU(fsae_wall_law_ac_fr_rhs_f32, float, wall32, 4, 4)
CPU(fsae_cutcell_geom_vjp, double, geom64, 18, 9)
CPU(fsae_offwall_wall_model, double, offwall64, 8, 4)
CPU(fsae_cutcell_geom_vjp_f32, float, geom32, 18, 9)
CPU(fsae_offwall_wall_model_f32, float, offwall32, 8, 4)
