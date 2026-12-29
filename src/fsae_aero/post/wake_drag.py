"""Phase 2B: Onorato/Maskell wake drag decomposition & volumetric exergy destruction."""

from __future__ import annotations

from typing import Any
import numpy as np


def onorato_wake_decomposition(
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    *,
    rho: float,
    u_inf: float,
    p_inf: float = 0.0,
) -> dict[str, Any]:
    """Decompose wake-plane drag into profile (Dp) and induced/vortex (Dv) drag + micro-drag density."""
    y = np.asarray(y_grid, dtype=float)
    z = np.asarray(z_grid, dtype=float)
    u_a = np.asarray(u, dtype=float)
    v_a = np.asarray(v, dtype=float)
    w_a = np.asarray(w, dtype=float)
    p_a = np.asarray(p, dtype=float)

    dy = float(abs(y[1] - y[0])) if len(y) > 1 else 1.0
    dz = float(abs(z[1] - z[0])) if len(z) > 1 else 1.0
    dS = dy * dz

    pt_inf = p_inf + 0.5 * rho * (u_inf**2)
    pt = p_a + 0.5 * rho * (u_a**2 + v_a**2 + w_a**2)

    # Fictitious inviscid axial speed u* = sqrt(max(0, u_inf^2 + 2*(p_inf - p)/rho - (v^2 + w^2)))
    u_star_sq = np.maximum(0.0, u_a**2 + (2.0 / rho) * (pt_inf - pt))
    u_star = np.sqrt(u_star_sq)

    dDp_dS = (pt_inf - pt) + 0.5 * rho * (u_star - u_a) * (u_star + u_a - 2.0 * u_inf)
    dDv_dS = 0.5 * rho * (v_a**2 + w_a**2) - 0.5 * rho * (u_star - u_inf) ** 2

    Dp = float(np.sum(dDp_dS) * dS)
    Dv = float(np.sum(dDv_dS) * dS)
    D_tot = Dp + Dv
    q_inf = max(0.5 * rho * (u_inf**2), 1e-12)
    return {
        "D_profile_N": round(Dp, 4),
        "D_induced_N": round(Dv, 4),
        "D_total_wake_N": round(D_tot, 4),
        "CDA_profile_m2": round(Dp / q_inf, 6),
        "CDA_induced_m2": round(Dv / q_inf, 6),
        "profile_share_pct": round(100.0 * Dp / max(abs(D_tot), 1e-9), 2),
        "induced_share_pct": round(100.0 * Dv / max(abs(D_tot), 1e-9), 2),
        "micro_drag_profile": dDp_dS,
        "micro_drag_induced": dDv_dS,
    }


def volumetric_exergy_destruction(
    grad_u: np.ndarray,
    volume: np.ndarray,
    *,
    mu: float,
    mu_t: np.ndarray | float = 0.0,
    u_inf: float = 30.0,
    alpha: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute 3D viscous & turbulent exergy dissipation rate (2*(mu+mu_t)*S:S)."""
    g = np.asarray(grad_u, dtype=float)
    vol = np.asarray(volume, dtype=float)
    S = 0.5 * (g + g.transpose(0, 2, 1))
    s_ddot_s = np.sum(S * S, axis=(1, 2))
    mask = np.ones(len(vol), dtype=bool) if alpha is None else (np.asarray(alpha, dtype=float) > 0.0)

    phi_visc = np.where(mask, 2.0 * float(mu) * s_ddot_s, 0.0)
    mu_t_arr = np.broadcast_to(np.asarray(mu_t, dtype=float), vol.shape)
    phi_turb = np.where(mask, 2.0 * np.maximum(mu_t_arr, 0.0) * s_ddot_s, 0.0)
    phi_tot = phi_visc + phi_turb

    visc_W = float(np.sum(phi_visc * vol))
    turb_W = float(np.sum(phi_turb * vol))
    tot_W = visc_W + turb_W
    return {
        "phi_visc": phi_visc,
        "phi_turb": phi_turb,
        "phi_total": phi_tot,
        "viscous_exergy_W": round(visc_W, 4),
        "turbulent_exergy_W": round(turb_W, 4),
        "total_exergy_W": round(tot_W, 4),
        "equivalent_drag_N": round(tot_W / max(float(u_inf), 1e-6), 4),
        "peak_cell_dissipation_W_m3": round(float(np.max(phi_tot)), 3),
    }
