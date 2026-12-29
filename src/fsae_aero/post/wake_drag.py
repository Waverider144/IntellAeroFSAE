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


def nearfield_drag_buildup(
    face_centers: np.ndarray,
    face_normals: np.ndarray,
    face_areas: np.ndarray,
    p_face: np.ndarray,
    tau_face: np.ndarray,
    part_ids: np.ndarray | list[Any],
    *,
    rho: float,
    u_inf: float,
    a_ref: float,
    p_ref: float = 0.0,
    n_bins: int = 120,
    x_range: tuple[float, float] | None = None,
    outward_from_body: bool = False,
) -> dict[str, Any]:
    """Component-wise pressure/friction breakdown and cumulative longitudinal buildup Cd(x)."""
    fc = np.asarray(face_centers, dtype=float)
    fn = np.asarray(face_normals, dtype=float)
    fa = np.asarray(face_areas, dtype=float)
    pf = np.asarray(p_face, dtype=float)
    tf = np.asarray(tau_face, dtype=float)
    tau_x = tf[:, 0] if tf.ndim == 2 else tf

    q_a = max(0.5 * float(rho) * (float(u_inf) ** 2) * float(a_ref), 1e-12)
    p_sign = -1.0 if outward_from_body else 1.0
    fx_p = p_sign * (pf - float(p_ref)) * fn[:, 0] * fa
    fx_f = tau_x * fa
    cd_p_face = fx_p / q_a
    cd_f_face = fx_f / q_a
    cd_tot_face = cd_p_face + cd_f_face

    parts_arr = np.asarray(part_ids)
    unique_parts = list(dict.fromkeys(parts_arr.tolist()))
    parts_breakdown: dict[str, dict[str, float]] = {}
    for pid in unique_parts:
        m = parts_arr == pid
        cdp = float(np.sum(cd_p_face[m]))
        cdf = float(np.sum(cd_f_face[m]))
        parts_breakdown[str(pid)] = {
            "Cd_p": cdp,
            "Cd_f": cdf,
            "Cd": cdp + cdf,
            "counts": 1000.0 * (cdp + cdf),
        }

    x = fc[:, 0]
    x_min, x_max = (float(np.min(x)), float(np.max(x))) if x_range is None else x_range
    if x_max <= x_min:
        x_max = x_min + 1e-6
    edges = np.linspace(x_min, x_max, int(n_bins) + 1)
    bin_idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, int(n_bins) - 1)
    slice_cd = np.bincount(bin_idx, weights=cd_tot_face, minlength=int(n_bins))
    dx = (x_max - x_min) / float(n_bins)
    cd_cum = np.cumsum(slice_cd)
    return {
        "p_ref": float(p_ref),
        "Cd_total": float(np.sum(cd_tot_face)),
        "Cd_pressure": float(np.sum(cd_p_face)),
        "Cd_friction": float(np.sum(cd_f_face)),
        "counts_total": 1000.0 * float(np.sum(cd_tot_face)),
        "parts": parts_breakdown,
        "x_stations": (0.5 * (edges[:-1] + edges[1:])).tolist(),
        "dCd_dx": (slice_cd / max(dx, 1e-12)).tolist(),
        "Cd_cumulative": cd_cum.tolist(),
    }


def cogotti_micro_drag_plane(
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    *,
    rho: float,
    u_inf: float,
    a_ref: float,
    p_inf: float = 0.0,
) -> dict[str, Any]:
    """Cogotti micro-drag C_dl, Onorato wake plane integrals, and Maskell 2D FFT vortex drag."""
    from scipy.fft import dstn, idstn

    y = np.asarray(y_grid, dtype=float)
    z = np.asarray(z_grid, dtype=float)
    ua = np.asarray(u, dtype=float)
    va = np.asarray(v, dtype=float)
    wa = np.asarray(w, dtype=float)
    pa = np.asarray(p, dtype=float)

    dy = float(abs(y[1] - y[0])) if len(y) > 1 else 1.0
    dz = float(abs(z[1] - z[0])) if len(z) > 1 else 1.0
    dS = dy * dz
    uinf = max(abs(float(u_inf)), 1e-9)
    q_inf = 0.5 * float(rho) * (uinf**2)

    cp_field = (pa - float(p_inf)) / q_inf
    cpt_field = cp_field + (ua**2 + va**2 + wa**2) / (uinf**2)
    pt_loss = 1.0 - cpt_field
    axial_def = (1.0 - ua / uinf) ** 2
    cross_ke = (va**2 + wa**2) / (uinf**2)
    cdl = pt_loss - axial_def + cross_ke

    cd_wake = float(np.sum(cdl) * dS / max(float(a_ref), 1e-12))
    cd_pt_loss = float(np.sum(pt_loss) * dS / max(float(a_ref), 1e-12))
    cd_vortex_ke = float(np.sum(cross_ke) * dS / max(float(a_ref), 1e-12))

    # Maskell streamfunction Poisson solve: -nabla^2(psi) = omega_x with psi=0 on frame edges
    dwd_y = np.gradient(wa, dy, axis=0)
    dvd_z = np.gradient(va, dz, axis=1)
    omega_x = dwd_y - dvd_z
    ny, nz = omega_x.shape
    ky = np.arange(1, ny + 1, dtype=float)[:, None]
    kz = np.arange(1, nz + 1, dtype=float)[None, :]
    lam = (
        (4.0 / max(dy * dy, 1e-18)) * np.sin(0.5 * np.pi * ky / (ny + 1)) ** 2
        + (4.0 / max(dz * dz, 1e-18)) * np.sin(0.5 * np.pi * kz / (nz + 1)) ** 2
    )
    omega_hat = dstn(omega_x, type=1, norm="ortho")
    psi = idstn(omega_hat / np.maximum(lam, 1e-18), type=1, norm="ortho")
    dv_maskell = 0.5 * float(rho) * float(np.sum(psi * omega_x) * dS)
    cd_maskell_vortex = dv_maskell / max(q_inf * float(a_ref), 1e-12)

    return {
        "Cd_wake": cd_wake,
        "Cd_pt_loss": cd_pt_loss,
        "Cd_vortex_ke": cd_vortex_ke,
        "Cd_maskell_vortex": float(cd_maskell_vortex),
        "Cdl": cdl,
        "Cpt": cpt_field,
        "high_loss_core_mask": cdl > 0.5,
        "high_loss_core_fraction": float(np.mean(cdl > 0.5)),
    }


def ab_drag_delta(
    baseline_nf: dict[str, Any],
    variant_nf: dict[str, Any],
    baseline_wake: dict[str, Any] | None = None,
    variant_wake: dict[str, Any] | None = None,
    *,
    sigma_a: float = 0.0,
    sigma_b: float = 0.0,
    a_ref: float | None = None,
    wltp_exp_delta_cda: float | None = None,
) -> dict[str, Any]:
    """Compare Variant (B) vs Baseline (A) component waterfall, Cd(x) delta, CI, and WLTP R154."""
    cd_a = float(baseline_nf["Cd_total"])
    cd_b = float(variant_nf["Cd_total"])
    delta_cd = cd_b - cd_a
    delta_counts = 1000.0 * delta_cd

    parts_a = baseline_nf.get("parts", {})
    parts_b = variant_nf.get("parts", {})
    all_parts = list(dict.fromkeys([*parts_a.keys(), *parts_b.keys()]))
    waterfall = []
    for p in all_parts:
        pa = parts_a.get(p, {"Cd_p": 0.0, "Cd_f": 0.0, "Cd": 0.0})
        pb = parts_b.get(p, {"Cd_p": 0.0, "Cd_f": 0.0, "Cd": 0.0})
        dc_p = float(pb["Cd_p"] - pa["Cd_p"])
        dc_f = float(pb["Cd_f"] - pa["Cd_f"])
        dc = float(pb["Cd"] - pa["Cd"])
        waterfall.append(
            {
                "part": p,
                "delta_Cd_p": dc_p,
                "delta_Cd_f": dc_f,
                "delta_Cd": dc,
                "delta_counts": 1000.0 * dc,
            }
        )
    waterfall.sort(key=lambda r: abs(r["delta_counts"]), reverse=True)

    delta_cum_x = (
        np.asarray(variant_nf["Cd_cumulative"], dtype=float)
        - np.asarray(baseline_nf["Cd_cumulative"], dtype=float)
    ).tolist()

    combined_2sigma = 2.0 * float(np.hypot(float(sigma_a), float(sigma_b)))
    out: dict[str, Any] = {
        "Cd_A": cd_a,
        "Cd_B": cd_b,
        "delta_Cd": delta_cd,
        "delta_counts": delta_counts,
        "combined_2sigma_Cd": combined_2sigma,
        "statistically_significant": (abs(delta_cd) > combined_2sigma) if combined_2sigma > 0 else True,
        "waterfall": waterfall,
        "x_stations": baseline_nf.get("x_stations", []),
        "delta_Cd_cumulative": delta_cum_x,
        "delta_counts_cumulative": [1000.0 * v for v in delta_cum_x],
    }
    if baseline_wake is not None and variant_wake is not None:
        out["wake_delta"] = {
            "delta_Cd_wake": float(variant_wake["Cd_wake"] - baseline_wake["Cd_wake"]),
            "delta_Cd_pt_loss": float(variant_wake["Cd_pt_loss"] - baseline_wake["Cd_pt_loss"]),
            "delta_Cd_maskell_vortex": float(
                variant_wake["Cd_maskell_vortex"] - baseline_wake["Cd_maskell_vortex"]
            ),
        }
    if a_ref is not None and wltp_exp_delta_cda is not None:
        cfd_dcda = delta_cd * float(a_ref)
        err = abs(cfd_dcda - float(wltp_exp_delta_cda))
        out["wltp_r154_delta_cda_err_m2"] = float(err)
        out["wltp_r154_pass"] = bool(err <= 0.015)
    return out
