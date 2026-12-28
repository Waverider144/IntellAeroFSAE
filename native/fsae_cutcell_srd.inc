#pragma once
#include "fsae_kernels.inc"
#ifdef FSAE_WALL_INCLUDE
#include "ir_wall_law.inc"
#endif

POINT double wall_stress(int mode, double rho, double mu, double speed,
                         double d, double dp, double *yp) {
  double nu = mu / rho;
#ifdef FSAE_WALL_INCLUDE
  double result[4];
  wall_law_one(0, mode & 1, .72, &speed, &d, &nu, result);
  double u = result[0];
#else
  double u = friction_velocity(speed, d, nu, mode & 1);
#endif
  *yp = u * d / nu;
  double stress = rho * u * u;
  if ((mode & 2) && dp != 0) {
    // Integrate (mu+mu_t) du/dy = tau + y dp/ds with the eddy
    // viscosity frozen at equilibrium. Quadratic spacing resolves the wall.
    double a = 0, b = 0;
    for (int j = 0; j < 32; j++) {
      double s = (j + .5) / 32, y = d * s * s;
      double damping = -expm1(-u * y / (26 * nu));
      double weight = s / (nu + .41 * u * y * damping * damping);
      a += weight;
      b += weight * y;
    }
    stress -= dp * b / a;
  }
  return stress;
}

#define DEFINE_CUT(T, S)                                                       \
  POINT void offwall##S(int mode, double rho, double mu, const T *x, T *out) { \
    double un =                                                                \
        (double)x[0] * x[3] + (double)x[1] * x[4] + (double)x[2] * x[5];       \
    double a = x[0] - un * x[3], b = x[1] - un * x[4], c = x[2] - un * x[5];   \
    double speed = sqrt(a * a + b * b + c * c), yp;                            \
    double tau = wall_stress(mode, rho, mu, speed, x[6], x[7], &yp);           \
    double scale = speed > 0 ? -tau / speed : 0;                               \
    out[0] = (T)(scale * a);                                                   \
    out[1] = (T)(scale * b);                                                   \
    out[2] = (T)(scale * c);                                                   \
    out[3] = (T)yp;                                                            \
  }                                                                            \
  POINT void gather##S(int i, int width, int n, const int *row,                \
                       const double *weight, const T *x, T *out) {             \
    const int *col = row + n + 1;                                              \
    int begin = row[i], end = row[i + 1];                                      \
    for (int k = 0; k < width; k++) {                                          \
      long long dst = (long long)i * width + k;                                \
      if (end - begin == 1) {                                                  \
        out[dst] = x[dst];                                                     \
        continue;                                                              \
      }                                                                        \
      double sum = 0, vol = 0;                                                 \
      for (int p = begin; p < end; p++) {                                      \
        int j = col[p];                                                        \
        double w = weight ? weight[j] : 1.;                                    \
        sum += w * x[(long long)j * width + k];                                \
        vol += w;                                                              \
      }                                                                        \
      out[dst] = vol > 0 ? (T)(sum / vol) : x[dst];                            \
    }                                                                          \
  }
DEFINE_CUT(double, 64)
DEFINE_CUT(float, 32)
#undef DEFINE_CUT
