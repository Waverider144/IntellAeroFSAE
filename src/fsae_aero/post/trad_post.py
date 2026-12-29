"""Phase 1B: Traditional automotive CFD post-processing diagnostics."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.spatial import cKDTree


def cumulative_force_development(
    facet_center: np.ndarray,
    facet_force: np.ndarray,
    *,
    q_inf: float,
    n_bins: int = 80,
) -> dict[str, Any]:
    """Compute longitudinal cumulative CDA(x), CLA(x), and local derivatives dCDA/dx."""
    x = np.asarray(facet_center, dtype=float)[:, 0]
    f = np.asarray(facet_force, dtype=float)
    q = max(float(q_inf), 1e-12)
    x_min, x_max = float(x.min()), float(x.max())
    edges = np.linspace(x_min, max(x_max, x_min + 1e-6), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.clip(np.searchsorted(edges[1:-1], x, side="right"), 0, n_bins - 1)
    dx_bin = np.bincount(bin_idx, weights=f[:, 0] / q, minlength=n_bins)
    dz_bin = np.bincount(bin_idx, weights=-f[:, 2] / q, minlength=n_bins)
    cda_x = np.cumsum(dx_bin)
    cla_x = np.cumsum(dz_bin)
    d_cda_dx = np.gradient(cda_x, centers) if n_bins > 1 else np.zeros_like(cda_x)
    d_cla_dx = np.gradient(cla_x, centers) if n_bins > 1 else np.zeros_like(cla_x)
    return {
        "x_m": centers.round(5).tolist(),
        "CDA_x": cda_x.round(6).tolist(),
        "CLA_x": cla_x.round(6).tolist(),
        "dCDA_dx": d_cda_dx.round(5).tolist(),
        "dCLA_dx": d_cla_dx.round(5).tolist(),
        "total_CDA": float(cda_x[-1]),
        "total_CLA": float(cla_x[-1]),
    }


def total_pressure_coefficient(state: np.ndarray, *, rho: float, speed: float) -> np.ndarray:
    """Compute normalized total pressure coefficient Cpt = (pt - pt_inf) / q_inf."""
    st = np.asarray(state, dtype=float)
    q_inf = max(0.5 * rho * (speed**2), 1e-12)
    pt_inf = q_inf  # gauge static p_inf = 0
    p = rho * st[:, 0]
    pt = p + 0.5 * rho * np.sum(st[:, 1:] ** 2, axis=1)
    return (pt - pt_inf) / q_inf


def wake_slice_cpt(
    mesh: Any,
    state: np.ndarray,
    *,
    x_plane: float,
    rho: float,
    speed: float,
    ny: int = 24,
    nz: int = 18,
) -> dict[str, Any]:
    """Sample a Y-Z downstream wake slice (Cpt, u, v, w, p) from fluid cells."""
    fluid_mask = np.asarray(mesh.alpha, dtype=float) > 0.0
    centers = np.asarray(mesh.centers, dtype=float)[fluid_mask]
    st = np.asarray(state, dtype=float)[fluid_mask]
    lo, hi = centers.min(0), centers.max(0)
    ys = np.linspace(lo[1], hi[1], ny)
    zs = np.linspace(lo[2], hi[2], nz)
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    pts = np.column_stack((np.full(yy.size, x_plane), yy.ravel(), zz.ravel()))
    _, idx = cKDTree(centers).query(pts)
    st_s = st[idx]
    cpt = total_pressure_coefficient(st_s, rho=rho, speed=speed).reshape(ny, nz)
    return {
        "x_plane_m": float(x_plane),
        "y_grid_m": ys,
        "z_grid_m": zs,
        "u": st_s[:, 1].reshape(ny, nz),
        "v": st_s[:, 2].reshape(ny, nz),
        "w": st_s[:, 3].reshape(ny, nz),
        "p": (rho * st_s[:, 0]).reshape(ny, nz),
        "Cpt": cpt,
        "cpt_min": float(cpt.min()),
        "wake_loss_area_fraction": float(np.mean(cpt < -0.05)),
    }


def yplus_quality_report(yplus: np.ndarray, facet_area: np.ndarray) -> dict[str, Any]:
    """Area-weighted y+ quality gate statistics and regime fractions."""
    yp = np.asarray(yplus, dtype=float)
    area = np.maximum(np.asarray(facet_area, dtype=float), 0.0)
    tot_a = max(float(area.sum()), 1e-12)
    order = np.argsort(yp)
    cum_a = np.cumsum(area[order]) / tot_a
    p95 = float(yp[order][min(len(yp) - 1, int(np.searchsorted(cum_a, 0.95)))])
    return {
        "min": float(yp.min()),
        "max": float(yp.max()),
        "area_mean": float(np.sum(yp * area) / tot_a),
        "p95": p95,
        "pct_viscous_sublayer_lt_1": round(100.0 * float(area[yp < 1.0].sum() / tot_a), 2),
        "pct_buffer_1_to_30": round(100.0 * float(area[(yp >= 1.0) & (yp < 30.0)].sum() / tot_a), 2),
        "pct_log_law_30_to_300": round(100.0 * float(area[(yp >= 30.0) & (yp <= 300.0)].sum() / tot_a), 2),
        "pct_gt_300": round(100.0 * float(area[yp > 300.0].sum() / tot_a), 2),
    }


def component_force_breakdown(
    facet_tag: np.ndarray,
    facet_pressure_force: np.ndarray,
    facet_viscous_force: np.ndarray,
    *,
    q_inf: float,
) -> dict[str, dict[str, float]]:
    """Aggregate pressure & viscous drag/downforce area per tagged vehicle component."""
    q = max(float(q_inf), 1e-12)
    tags = np.asarray(facet_tag)
    fp = np.asarray(facet_pressure_force, dtype=float)
    fv = np.asarray(facet_viscous_force, dtype=float)
    out: dict[str, dict[str, float]] = {}
    for tag in sorted(set(tags.tolist())):
        m = tags == tag
        out[str(tag)] = {
            "CD_pressure_A": round(float(fp[m, 0].sum() / q), 5),
            "CD_viscous_A": round(float(fv[m, 0].sum() / q), 5),
            "CDA_total": round(float((fp[m, 0] + fv[m, 0]).sum() / q), 5),
            "CLA_downforce": round(float(-(fp[m, 2] + fv[m, 2]).sum() / q), 5),
        }
    return out


def surface_oilflow_separation(
    facet_center: np.ndarray,
    facet_normal: np.ndarray,
    wall_shear: np.ndarray,
    *,
    q_inf: float = 1.0,
    k_neighbors: int = 8,
) -> dict[str, np.ndarray]:
    """Compute unit oil-flow vectors tau_hat, skin-friction Cf, and surface divergence."""
    xc = np.asarray(facet_center, dtype=float)
    n = np.asarray(facet_normal, dtype=float)
    tau = np.asarray(wall_shear, dtype=float)
    # Remove any small normal component to isolate surface tangent shear
    tau_t = tau - np.sum(tau * n, axis=1, keepdims=True) * n
    mag = np.linalg.norm(tau_t, axis=1)
    tau_hat = np.divide(tau_t, mag[:, None], out=np.zeros_like(tau_t), where=mag[:, None] > 1e-30)
    cf = mag / max(float(q_inf), 1e-12)

    n_pts = len(xc)
    div_tau = np.zeros(n_pts, dtype=float)
    k = min(k_neighbors + 1, n_pts)
    if k >= 4:
        _, nn = cKDTree(xc).query(xc, k=k)
        for i in range(n_pts):
            nb = nn[i, 1:]
            dx = xc[nb] - xc[i]
            dt = tau_hat[nb] - tau_hat[i]
            grad_t, *_ = np.linalg.lstsq(dx, dt, rcond=None)
            # Surface divergence is trace(I - n n^T) grad_tau
            proj = np.eye(3) - np.outer(n[i], n[i])
            div_tau[i] = float(np.trace(proj @ grad_t))
    return {"tau_hat": tau_hat, "Cf": cf, "div_tau": div_tau}
