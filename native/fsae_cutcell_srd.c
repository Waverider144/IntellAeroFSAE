#include "fsae_cutcell_srd.h"
#include "fsae_cutcell_srd.inc"
#include <stdlib.h>

#define CPU_SRD(T, S, op)                                                      \
  int fsae_weighted_srd_step##S(int n, int width, int nnz, const int *graph,   \
                                const double *weights, const T *x, T *out) {   \
    if (n < 0 || width < 1 || nnz < n || !graph || !weights || !x || !out)     \
      return -1;                                                               \
    if (!n)                                                                    \
      return 0;                                                                \
    T *q = malloc(sizeof(T) * n * width);                                      \
    if (!q)                                                                    \
      return -2;                                                               \
    const int *inverse = graph + n + 1 + nnz;                                  \
    _Pragma("omp parallel if(n>=8192)") {                                      \
      _Pragma("omp for schedule(static)") for (int i = 0; i < n; i++)          \
          op(i, width, n, graph, weights, x, q);                               \
      _Pragma("omp for schedule(static)") for (int i = 0; i < n; i++)          \
          op(i, width, n, inverse, NULL, q, out);                              \
    }                                                                          \
    free(q);                                                                   \
    return 0;                                                                  \
  }                                                                            \
  int fsae_delta_srd_step##S(int n, int width, int nnz, const int *graph,      \
                             const double *weights, const T *delta, T *out) {  \
    return fsae_weighted_srd_step##S(n, width, nnz, graph, weights, delta,     \
                                     out);                                     \
  }
CPU_SRD(double, , gather64)
CPU_SRD(float, _f32, gather32)

/* One shared numerical flux per subface, including coarse/fine mortars.
   Use a linearized acoustic Riemann solve for p and normal velocity,
   then advect momentum with that same normal velocity. */
void fsae_ac_faces(int nf, double c, double nu, double dissipation,
                   const int *faces, const double *metrics, const double *state,
                   double *rhs, double *filter) {
  if (nf <= 0 || !(c > 0.0) || !(nu >= 0.0) || !(dissipation >= 0.0) ||
      !faces || !metrics || !state || !rhs)
    return;
  // Fourth-difference dissipation via a graph Laplacian. The diagonal
  // uses six full faces; missing neighbors have zero normal derivative.
  if (filter) {
    for (int i = 0; i < nf; i++) {
      int l = 4 * faces[3 * i], r = 4 * faces[3 * i + 1];
      for (int j = 0; j < 4; j++) {
        double diff = (state[l + j] - state[r + j]) / 6;
        filter[l + j] += diff;
        filter[r + j] -= diff;
      }
    }
  }
  const double *jump = filter ? filter : state;
  for (int i = 0; i < nf; i++, faces += 3, metrics += 3) {
    int l = faces[0] * 4, r = faces[1] * 4, k = abs(faces[2]);
    double s = faces[2] > 0 ? 1 : -1, area = metrics[0], d = metrics[1],
           lm = metrics[2];
    if (k < 1 || k > 3 || !(d > 0.0))
      continue;
    const double *a = state + l, *b = state + r;
    double un =
        .5 * (s * (a[k] + b[k]) - dissipation * (jump[r] - jump[l]) / c);
    double p = .5 * (s * (a[0] + b[0]) -
                     dissipation * c * (jump[r + k] - jump[l + k]));
    double dx = b[1] - a[1], dy = b[2] - a[2], dz = b[3] - a[3];
    double visc = (nu + lm * lm * sqrt(dx * dx + dy * dy + dz * dz) / d) / d;
    double mass = area * un * c * c;
    rhs[l] -= mass;
    rhs[r] += mass;
    for (int j = 1; j <= 3; j++) {
      double flux =
          area * (.5 * un * (a[j] + b[j]) -
                  .5 * dissipation * fabs(un) * (jump[r + j] - jump[l + j]) -
                  visc * (b[j] - a[j]) + (j == k ? p : 0));
      rhs[l + j] -= flux;
      rhs[r + j] += flux;
    }
  }
}
