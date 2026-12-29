"""SAE J2263 / WLTP Annex 4 integral coastdown regression & suspension linear-pot CoP inversion."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls
from scipy.signal import savgol_filter

T_REF_K = 293.15
P_REF_KPA = 100.0
K0_WLTP = 8.6e-3


@dataclass
class CoastdownParams:
    """Vehicle and ambient measurement parameters for SAE J2263 / WLTP coastdown inversion."""

    mass_kg: float
    a_ref: float
    rotational_inertia_frac: float = 0.03
    rho_meas: float | None = None
    T_meas_K: float = T_REF_K
    P_meas_kPa: float = P_REF_KPA
    c_rr: float = 0.012
    cla_est: float = 0.0

    @property
    def m_eff(self) -> float:
        return float(self.mass_kg) * (1.0 + float(self.rotational_inertia_frac))

    @property
    def rho_effective(self) -> float:
        if self.rho_meas is not None:
            return float(self.rho_meas)
        # Ideal gas density for dry air: rho = P / (R * T), R = 287.058 J/(kg K)
        return (float(self.P_meas_kPa) * 1000.0) / (287.058 * float(self.T_meas_K))


def _window_integrals(
    t: np.ndarray,
    v: np.ndarray,
    z: np.ndarray | None,
    m_eff: float,
    m_test: float,
    v_window_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    # Build overlapping work-energy windows with speed drop >= v_window_ms
    n = len(t)
    rows_A = []
    rows_y = []
    g = 9.80665
    # Cumulative trapezoidal integrals of v, v^2, v^3
    dt = np.diff(t)
    iv1 = np.concatenate([[0.0], np.cumsum(0.5 * (v[:-1] + v[1:]) * dt)])
    iv2 = np.concatenate([[0.0], np.cumsum(0.5 * (v[:-1] ** 2 + v[1:] ** 2) * dt)])
    iv3 = np.concatenate([[0.0], np.cumsum(0.5 * (v[:-1] ** 3 + v[1:] ** 3) * dt)])

    j_ptr = 1
    for i in range(0, n - 1):
        while j_ptr < n - 1 and (v[i] - v[j_ptr]) < v_window_ms:
            j_ptr += 1
        if j_ptr <= i:
            j_ptr = i + 1
        if j_ptr >= n:
            break
        # Require positive deceleration progress and exclude clamped stationary tail
        if v[i] <= v[j_ptr] + 0.25 or v[j_ptr] <= 1.0:
            continue
        dz = 0.0 if z is None else float(z[j_ptr] - z[i])
        de = 0.5 * m_eff * (v[i] ** 2 - v[j_ptr] ** 2) - m_test * g * dz
        rows_A.append([iv1[j_ptr] - iv1[i], iv2[j_ptr] - iv2[i], iv3[j_ptr] - iv3[i]])
        rows_y.append(de)

    if not rows_A:
        # Fallback to single full-run integral if trace is very short
        dz = 0.0 if z is None else float(z[-1] - z[0])
        rows_A.append([iv1[-1], iv2[-1], iv3[-1]])
        rows_y.append(0.5 * m_eff * (v[0] ** 2 - v[-1] ** 2) - m_test * g * dz)

    return np.asarray(rows_A, dtype=float), np.asarray(rows_y, dtype=float)


def fit_coastdown_integral(
    t: np.ndarray,
    v: np.ndarray,
    *,
    params: CoastdownParams,
    z: np.ndarray | None = None,
    v_window_kmh: float = 10.0,
    non_negative_f1: bool = True,
    fix_f1_zero: bool = False,
) -> dict[str, Any]:
    """Noise-immune work-energy integral regression of coastdown road load F = f0 + f1*v + f2*v^2."""
    t_a = np.asarray(t, dtype=float).ravel()
    v_a = np.asarray(v, dtype=float).ravel()
    z_a = None if z is None else np.asarray(z, dtype=float).ravel()
    if len(t_a) != len(v_a) or len(t_a) < 5:
        raise ValueError("Need at least 5 matching time and speed samples")

    # Zero-phase Savitzky-Golay smoothing removes high-frequency GNSS jitter at window endpoints
    v_smooth = (
        savgol_filter(v_a, window_length=min(15, len(v_a) if len(v_a) % 2 == 1 else len(v_a) - 1), polyorder=2)
        if len(v_a) >= 7
        else v_a
    )
    A, y = _window_integrals(
        t_a, v_smooth, z_a, params.m_eff, float(params.mass_kg), float(v_window_kmh) / 3.6
    )
    if fix_f1_zero:
        A_sub = A[:, [0, 2]]
        coeffs_sub = nnls(A_sub, y)[0] if non_negative_f1 else np.linalg.lstsq(A_sub, y, rcond=None)[0]
        f0, f1, f2 = float(coeffs_sub[0]), 0.0, float(coeffs_sub[1])
    elif non_negative_f1:
        f0, f1, f2 = (float(x) for x in nnls(A, y)[0])
    else:
        f0, f1, f2 = (float(x) for x in np.linalg.lstsq(A, y, rcond=None)[0])

    # UN GTR No. 15 Annex 4 ambient corrections to (293.15 K, 100 kPa)
    rho_ref = (P_REF_KPA * 1000.0) / (287.058 * T_REF_K)
    rho_meas = params.rho_effective
    f0_corr = f0 * (1.0 + K0_WLTP * (float(params.T_meas_K) - T_REF_K))
    f2_corr = f2 * (rho_ref / rho_meas)

    # Subtract aero-induced rolling resistance Crr * CLA * (0.5 * rho_ref * v^2)
    cda_apparent = 2.0 * f2_corr / rho_ref
    cda_m2 = max(0.0, cda_apparent - float(params.c_rr) * float(params.cla_est))
    cd = cda_m2 / max(float(params.a_ref), 1e-9)

    pred_y = A @ np.array([f0, f1, f2])
    s_win = np.maximum(A[:, 0], 1e-9)
    rms_force_N = float(np.sqrt(np.mean(((y - pred_y) / s_win) ** 2)))
    return {
        "f0_N": f0_corr,
        "f1_N_s_per_m": f1,
        "f2_N_s2_per_m2": f2_corr,
        "CDA_apparent_m2": float(cda_apparent),
        "CDA_m2": float(cda_m2),
        "Cd": float(cd),
        "aero_rr_correction_m2": float(params.c_rr * params.cla_est),
        "rms_force_N": rms_force_N,
        "n_windows": int(len(y)),
    }


def fit_coastdown_paired(
    forward_run: tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray],
    reverse_run: tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    params: CoastdownParams,
    v_window_kmh: float = 10.0,
    non_negative_f1: bool = True,
    fix_f1_zero: bool = False,
) -> dict[str, Any]:
    """Fit opposing-direction coastdown runs jointly so unmeasured constant road grade cancels."""
    t_f, v_f = np.asarray(forward_run[0], dtype=float), np.asarray(forward_run[1], dtype=float)
    z_f = None if len(forward_run) < 3 else np.asarray(forward_run[2], dtype=float)
    t_r, v_r = np.asarray(reverse_run[0], dtype=float), np.asarray(reverse_run[1], dtype=float)
    z_r = None if len(reverse_run) < 3 else np.asarray(reverse_run[2], dtype=float)

    if len(v_f) >= 7:
        v_f = savgol_filter(v_f, window_length=min(15, len(v_f) if len(v_f) % 2 == 1 else len(v_f) - 1), polyorder=2)
    if len(v_r) >= 7:
        v_r = savgol_filter(v_r, window_length=min(15, len(v_r) if len(v_r) % 2 == 1 else len(v_r) - 1), polyorder=2)

    vw = float(v_window_kmh) / 3.6
    Af, yf = _window_integrals(t_f, v_f, z_f, params.m_eff, float(params.mass_kg), vw)
    Ar, yr = _window_integrals(t_r, v_r, z_r, params.m_eff, float(params.mass_kg), vw)
    # Include an unknown opposite-signed constant slope sin(theta) between runs:
    # forward has +mg*sin(theta)*Delta_s, reverse has -mg*sin(theta)*Delta_s
    slope_col = np.concatenate([Af[:, 0], -Ar[:, 0]])[:, None]
    A_joint = np.hstack([np.vstack([Af, Ar]), slope_col])
    y_joint = np.concatenate([yf, yr])

    if fix_f1_zero:
        A_sub = A_joint[:, [0, 2, 3]]
        c = np.linalg.lstsq(A_sub, y_joint, rcond=None)[0]
        f0, f1, f2, mg_sin = float(c[0]), 0.0, float(c[1]), float(c[2])
    else:
        c = np.linalg.lstsq(A_joint, y_joint, rcond=None)[0]
        f0, f1, f2, mg_sin = float(c[0]), float(c[1]), float(c[2]), float(c[3])

    if non_negative_f1 and f1 < 0.0:
        # Refit cleanly with f1 = 0 via NNLS on (f0, f2) after removing cancelled slope
        y_clean = y_joint - mg_sin * slope_col[:, 0]
        A_no_f1 = np.vstack([Af, Ar])[:, [0, 2]]
        c2 = nnls(A_no_f1, y_clean)[0]
        f0, f1, f2 = float(c2[0]), 0.0, float(c2[1])

    rho_ref = (P_REF_KPA * 1000.0) / (287.058 * T_REF_K)
    f0_corr = f0 * (1.0 + K0_WLTP * (float(params.T_meas_K) - T_REF_K))
    f2_corr = f2 * (rho_ref / params.rho_effective)
    cda_apparent = 2.0 * f2_corr / rho_ref
    cda_m2 = max(0.0, cda_apparent - float(params.c_rr) * float(params.cla_est))
    return {
        "f0_N": f0_corr,
        "f1_N_s_per_m": f1,
        "f2_N_s2_per_m2": f2_corr,
        "CDA_m2": float(cda_m2),
        "Cd": float(cda_m2 / max(float(params.a_ref), 1e-9)),
        "estimated_grade_pct": float(100.0 * mg_sin / max(params.mass_kg * 9.80665, 1e-9)),
        "n_windows": int(len(y_joint)),
    }


def fit_coastdown_ab_delta(
    run_a: tuple[np.ndarray, np.ndarray],
    run_b: tuple[np.ndarray, np.ndarray],
    *,
    params: CoastdownParams,
    cla_a: float = 0.0,
    cla_b: float = 0.0,
) -> dict[str, Any]:
    """Isolate aerodynamic delta between back-to-back Configuration A (baseline) and B (variant)."""
    pa = CoastdownParams(**{**params.__dict__, "cla_est": float(cla_a)})
    pb = CoastdownParams(**{**params.__dict__, "cla_est": float(cla_b)})
    ra = fit_coastdown_integral(run_a[0], run_a[1], params=pa, fix_f1_zero=True)
    rb = fit_coastdown_integral(run_b[0], run_b[1], params=pb, fix_f1_zero=True)
    dcda = rb["CDA_m2"] - ra["CDA_m2"]
    dcd = rb["Cd"] - ra["Cd"]
    return {
        "CDA_A_m2": ra["CDA_m2"],
        "CDA_B_m2": rb["CDA_m2"],
        "delta_CDA_m2": float(dcda),
        "delta_Cd": float(dcd),
        "delta_counts": float(1000.0 * dcd),
    }


def invert_linear_pots_downforce(
    v: np.ndarray,
    dx_fl: np.ndarray,
    dx_fr: np.ndarray,
    dx_rl: np.ndarray,
    dx_rr: np.ndarray,
    *,
    k_s_f: float,
    k_s_r: float,
    mr_f: float,
    mr_r: float,
    mass_sprung: float,
    h_cg: float,
    wheelbase: float,
    ax: np.ndarray | None = None,
    drag_n: np.ndarray | None = None,
    h_cop: float = 0.35,
    rho: float = 1.225,
) -> dict[str, Any]:
    """Invert suspension damper potentiometer compression into downforce CLA and front balance."""
    va = np.asarray(v, dtype=float).ravel()
    q = 0.5 * float(rho) * (va**2)
    # Wheel load change = k_s * MR * delta_x_damper (since k_wheel = k_s * MR^2 and dz_w = dx / MR)
    dfz_f = float(k_s_f) * float(mr_f) * (np.asarray(dx_fl, float) + np.asarray(dx_fr, float))
    dfz_r = float(k_s_r) * float(mr_r) * (np.asarray(dx_rl, float) + np.asarray(dx_rr, float))

    ax_a = np.zeros_like(va) if ax is None else np.asarray(ax, dtype=float).ravel()
    fd_a = np.zeros_like(va) if drag_n is None else np.asarray(drag_n, dtype=float).ravel()
    # Positive ax (accel) shifts sprung load rearward: F_z,F = F_DF,F - dfz_lt
    dfz_lt = (float(mass_sprung) * ax_a * float(h_cg) + fd_a * float(h_cop)) / max(float(wheelbase), 1e-6)

    f_df_f = dfz_f + dfz_lt
    f_df_r = dfz_r - dfz_lt
    f_df_tot = dfz_f + dfz_r  # load transfer cancels identically

    X = np.column_stack([q, np.ones_like(q)])
    cla_tot, intercept_tot = (float(x) for x in np.linalg.lstsq(X, f_df_tot, rcond=None)[0])
    cla_f, _ = (float(x) for x in np.linalg.lstsq(X, f_df_f, rcond=None)[0])
    cla_r, _ = (float(x) for x in np.linalg.lstsq(X, f_df_r, rcond=None)[0])
    bal_front_pct = 100.0 * cla_f / max(cla_tot, 1e-9)
    x_cop_m = float(wheelbase) * (1.0 - bal_front_pct / 100.0)
    return {
        "CLA_m2": cla_tot,
        "CLA_front_m2": cla_f,
        "CLA_rear_m2": cla_r,
        "front_balance_pct": float(bal_front_pct),
        "x_cop_m": float(x_cop_m),
        "zero_speed_offset_N": intercept_tot,
    }


def load_coastdown_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Load t,v[,z] columns from a CSV telemetry log."""
    p = Path(path)
    t_vals, v_vals, z_vals = [], [], []
    with p.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            t_vals.append(float(row.get("t", row.get("time", 0.0))))
            v_vals.append(float(row.get("v", row.get("speed_ms", 0.0))))
            if "z" in row or "alt_m" in row:
                z_vals.append(float(row.get("z", row.get("alt_m", 0.0))))
    z_arr = np.asarray(z_vals, dtype=float) if len(z_vals) == len(t_vals) else None
    return np.asarray(t_vals, dtype=float), np.asarray(v_vals, dtype=float), z_arr
