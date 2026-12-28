/* Shared point operations. Solve Re_d = U+ y+ with a bracketed Newton
   iteration, in double even when the exchange fields are floats. */
#include <math.h>
#ifdef __CUDACC__
#define POINT static __device__ __forceinline__
#else
#define POINT static inline
#endif
POINT double friction_velocity(double speed, double d, double nu,
                               int reichardt) {
  double re = speed * d / nu;
  if (re == 0)
    return 0;
  const double k = .41, c = exp(-5.2 * .41);
  double lo = 0, hi = re + 2 * sqrt(re);
  double t =
      reichardt ? re / (1 + log1p(re) / k) : fmin(sqrt(re), log1p(re) / k);
  for (int i = 0; i < 50; ++i) {
    double value, slope;
    if (reichardt) {
      double a = exp(-t / 11), b = exp(-t / 3);
      value = log1p(k * t) / k + 7.8 * (1 - a - t * b / 11);
      slope = 1 / (1 + k * t) + 7.8 * (a - b + t * b / 3) / 11;
    } else {
      double z = k * t, r = expm1(z) - z - z * z * .5;
      value = t + c * (r - z * z * z / 6);
      slope = 1 + c * k * r;
    }
    double residual = t * value - re;
    if (fabs(residual) <= 2e-15 * re)
      break;
    if (residual > 0)
      hi = t;
    else
      lo = t;
    double next = t - residual / (value + t * slope);
    t = next > lo && next < hi ? next : (lo + hi) * .5;
  }
  return reichardt ? t * nu / d : speed / t;
}
#define DEFINE_POINTS(T, S)                                                    \
  POINT void sink##S(int mode, double rho, double mu, const T *x, T *y) {      \
    (void)mode;                                                                \
    T speed = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);                   \
    for (int j = 0; j < 3; j++)                                                \
      y[j] = -((T)mu * x[j + 3] + (T)(.5 * rho) * speed * x[j + 6]) * x[j];    \
  }                                                                            \
  POINT void wall##S(int mode, double rho, double mu, const T *x, T *y) {      \
    double a = x[0], b = x[1], c = x[2], speed = sqrt(a * a + b * b + c * c);  \
    double ut = friction_velocity(speed, x[3], mu / rho, mode);                \
    double scale = speed > 0 ? -rho * ut * ut / speed : 0;                     \
    for (int j = 0; j < 3; j++)                                                \
      y[j] = (T)(scale * x[j]);                                                \
    y[3] = (T)(ut * x[3] * rho / mu);                                          \
  }
DEFINE_POINTS(double, 64)
DEFINE_POINTS(float, 32)
