"""Anisotropic Darcy-Forchheimer porous cooling, actuator-disk fan, epsilon-NTU, and exact adjoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import nnls


@dataclass
class PorousCoreSpec:
    """Anisotropic radiator / heat-exchanger / AGS porous core specification."""

    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]  # (thickness_n, width_t1, height_t2)
    normal: tuple[float, float, float] = (1.0, 0.0, 0.0)
    tangent1: tuple[float, float, float] | None = None
    d_n: float = 1.0e5  # viscous inverse permeability [1/m^2]
    f_n: float = 10.0   # inertial resistance [1/m]
    anisotropy_ratio: float = 200.0
    ags_open_fraction: float = 1.0
    blend_width: float | None = None
    m_dot_c: float = 0.8
    cp_c: float = 4180.0
    T_c_in: float = 90.0
    T_a_in: float = 30.0
    UA_ref: float = 450.0
    v_ref: float = 8.0


@dataclass
class FanDiskSpec:
    """3D actuator-disk / body-force cooling fan specification."""

    name: str
    center: tuple[float, float, float]
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    r_hub: float = 0.03
    r_tip: float = 0.14
    thickness: float = 0.03
    dp_coeffs: tuple[float, ...] = (220.0, -35.0, -12.0)  # Delta p(Q) [Pa] = sum c_k Q^k
    swirl_ratio: float = 0.12
    rpm: float = 3200.0
    windmilling_k: float = 2.5


def coerce_porous_cores(
    raw: Sequence[PorousCoreSpec | dict[str, Any]] | None,
) -> list[PorousCoreSpec]:
    if not raw:
        return []
    return [c if isinstance(c, PorousCoreSpec) else PorousCoreSpec(**c) for c in raw]


def coerce_fan_disks(
    raw: Sequence[FanDiskSpec | dict[str, Any]] | None,
) -> list[FanDiskSpec]:
    if not raw:
        return []
    return [f if isinstance(f, FanDiskSpec) else FanDiskSpec(**f) for f in raw]


def fit_darcy_forchheimer(
    velocities: np.ndarray | Sequence[float],
    delta_p: np.ndarray | Sequence[float],
    L_phys: float,
    *,
    L_cfd: float | None = None,
    rho: float = 1.225,
    mu: float = 1.81e-5,
) -> tuple[float, float, float]:
    """Fit non-negative zero-intercept (d_n, f_n) from bench Delta_p(v) curve via NNLS."""
    v = np.asarray(velocities, dtype=float).ravel()
    dp = np.asarray(delta_p, dtype=float).ravel()
    if len(v) != len(dp) or len(v) < 2:
        raise ValueError("Need at least 2 matching velocity and pressure drop samples")
    L_eff = float(L_phys) if L_cfd is None else float(L_cfd)
    if L_eff <= 0.0 or L_phys <= 0.0:
        raise ValueError("Core thickness must be positive")

    # Delta_p / L_eff = a * v + b * v^2 => d_n = a / mu, f_n = 2*b / rho
    A = np.column_stack([v, v * np.abs(v)])
    y = dp / L_eff
    coeffs, _ = nnls(A, y)
    a, b = float(coeffs[0]), float(coeffs[1])
    pred = (a * v + b * v * np.abs(v)) * L_eff
    rms_pa = float(np.sqrt(np.mean((pred - dp) ** 2)))
    return a / float(mu), 2.0 * b / float(rho), rms_pa


def _core_frame(core: PorousCoreSpec) -> np.ndarray:
    en = np.asarray(core.normal, dtype=float)
    en = en / max(float(np.linalg.norm(en)), 1e-12)
    if core.tangent1 is not None:
        t1 = np.asarray(core.tangent1, dtype=float)
        t1 = t1 - np.dot(t1, en) * en
    else:
        seed = np.array([0.0, 1.0, 0.0]) if abs(en[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        t1 = seed - np.dot(seed, en) * en
    t1 = t1 / max(float(np.linalg.norm(t1)), 1e-12)
    t2 = np.cross(en, t1)
    t2 = t2 / max(float(np.linalg.norm(t2)), 1e-12)
    return np.column_stack([en, t1, t2])


def build_porous_tensors(core: PorousCoreSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return global 3x3 viscous D, inertial F, and orthonormal frame R."""
    R = _core_frame(core)
    ags = float(np.clip(core.ags_open_fraction, 0.05, 1.0))
    ags_mult = 1.0 / (ags * ags)
    dn = float(core.d_n) * ags_mult
    fn = float(core.f_n) * ags_mult
    ratio = max(1.0, float(core.anisotropy_ratio))
    dt = float(core.d_n) * ratio
    ft = float(core.f_n) * ratio
    D = R @ np.diag([dn, dt, dt]) @ R.T
    F = R @ np.diag([fn, ft, ft]) @ R.T
    return D, F, R


def porous_mask(
    centers: np.ndarray, core: PorousCoreSpec, *, dx: np.ndarray | None = None
) -> np.ndarray:
    """Smooth indicator chi in [0, 1] over the oriented core volume."""
    pts = np.asarray(centers, dtype=float)
    if not len(pts):
        return np.empty(0, dtype=float)
    R = _core_frame(core)
    c = np.asarray(core.center, dtype=float)[None, :]
    local = (pts - c) @ R
    half = 0.5 * np.asarray(core.size, dtype=float)[None, :]
    signed_gap = np.max(np.abs(local) - half, axis=1)
    if core.blend_width is not None:
        bw = float(core.blend_width)
    elif dx is not None and len(dx):
        bw = 1.5 * float(np.min(dx))
    else:
        bw = 0.05 * float(min(core.size))
    bw = max(bw, 1e-6)
    s = np.clip(0.5 - signed_gap / (2.0 * bw), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * s))


def point_implicit_porous_step(
    u_star: np.ndarray,
    u_prev: np.ndarray,
    D_arr: np.ndarray,
    F_arr: np.ndarray,
    chi: np.ndarray,
    dt: float,
    nu: float,
    *,
    sigma: np.ndarray | None = None,
    body_vel: np.ndarray | None = None,
) -> np.ndarray:
    """Exact cell-wise 3x3 analytical block-implicit Darcy-Forchheimer (+ optional Brinkman) solve."""
    ust = np.asarray(u_star, dtype=float)
    upv = np.asarray(u_prev, dtype=float)
    chi_a = np.asarray(chi, dtype=float)
    out = ust.copy()
    rhs_all = ust.copy()
    sig_a = np.zeros(len(ust), dtype=float) if sigma is None else np.asarray(sigma, dtype=float)
    if sigma is not None and body_vel is not None:
        rhs_all = rhs_all + (dt * sig_a)[:, None] * np.asarray(body_vel, dtype=float)

    act = (chi_a > 0.0) | (sig_a > 0.0)
    if not np.any(act):
        return out

    idx = np.flatnonzero(act)
    umag = np.linalg.norm(upv[idx], axis=1)[:, None, None]
    D_sub = np.broadcast_to(np.asarray(D_arr, dtype=float), (len(ust), 3, 3))[idx]
    F_sub = np.broadcast_to(np.asarray(F_arr, dtype=float), (len(ust), 3, 3))[idx]
    w_c = (float(dt) * chi_a[idx])[:, None, None]
    diag = (1.0 + float(dt) * sig_a[idx])[:, None, None] * np.eye(3)[None, :, :]
    M = diag + w_c * (float(nu) * D_sub + 0.5 * umag * F_sub)
    out[idx] = np.linalg.solve(M, rhs_all[idx][..., None])[..., 0]
    return out


def porous_adjoint_vjp(
    u: np.ndarray,
    u_adj: np.ndarray,
    D_arr: np.ndarray,
    F_arr: np.ndarray,
    chi: np.ndarray,
    rho: float,
    mu: float,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact regularized transpose Jacobian (dS_m/du)^T u_a including the Rank-1 |u| term."""
    u_a = np.asarray(u, dtype=float)
    ua = np.asarray(u_adj, dtype=float)
    chi_a = np.asarray(chi, dtype=float)
    D_b = np.broadcast_to(np.asarray(D_arr, dtype=float), (len(u_a), 3, 3))
    F_b = np.broadcast_to(np.asarray(F_arr, dtype=float), (len(u_a), 3, 3))

    umag = np.sqrt(np.sum(u_a * u_a, axis=1) + float(eps) ** 2)
    visc_t = float(mu) * np.einsum("nji,nj->ni", D_b, ua)
    inert_t = 0.5 * float(rho) * umag[:, None] * np.einsum("nji,nj->ni", F_b, ua)
    Fu = np.einsum("nij,nj->ni", F_b, u_a)
    Fu_dot_ua = np.sum(Fu * ua, axis=1)
    rank1 = 0.5 * float(rho) * (Fu_dot_ua / umag)[:, None] * u_a
    return -chi_a[:, None] * (visc_t + inert_t + rank1)


def actuator_disk_fan_source(
    centers: np.ndarray,
    state: np.ndarray,
    fan: FanDiskSpec,
    rho: float,
) -> np.ndarray:
    """Volumetric body force density [N/m^3] for 3D annular actuator-disk fan (or windmilling)."""
    pts = np.asarray(centers, dtype=float)
    st = np.asarray(state, dtype=float)
    u = st[:, 1:4]
    f_vol = np.zeros((len(pts), 3), dtype=float)
    if not len(pts):
        return f_vol

    ax = np.asarray(fan.axis, dtype=float)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    c = np.asarray(fan.center, dtype=float)[None, :]
    rel = pts - c
    s = rel @ ax
    r_vec = rel - s[:, None] * ax[None, :]
    r = np.linalg.norm(r_vec, axis=1)
    mask = (np.abs(s) <= 0.5 * float(fan.thickness)) & (r >= float(fan.r_hub)) & (r <= float(fan.r_tip))
    if not np.any(mask):
        return f_vol

    idx = np.flatnonzero(mask)
    area_disk = np.pi * (float(fan.r_tip) ** 2 - float(fan.r_hub) ** 2)
    u_ax = float(np.mean(u[idx] @ ax))
    Q = area_disk * u_ax
    if float(fan.rpm) > 0.0:
        dp = sum(float(ck) * (Q**k) for k, ck in enumerate(fan.dp_coeffs))
    else:
        dp = -0.5 * float(rho) * float(fan.windmilling_k) * abs(u_ax) * u_ax
    f_ax = dp / max(float(fan.thickness), 1e-6)
    f_vol[idx] += f_ax * ax[None, :]

    if float(fan.rpm) > 0.0 and float(fan.swirl_ratio) != 0.0:
        e_theta = np.cross(ax[None, :], r_vec[idx] / np.maximum(r[idx, None], 1e-12))
        f_vol[idx] += (float(fan.swirl_ratio) * f_ax) * e_theta
    return f_vol


def evaluate_cooling_ntu(
    centers: np.ndarray,
    state: np.ndarray,
    core: PorousCoreSpec,
    *,
    volumes: np.ndarray | None = None,
    nx: int = 4,
    ny: int = 4,
    rho: float = 1.225,
    cp_a: float = 1006.0,
) -> dict[str, Any]:
    """Compute macro-cell unmixed-unmixed epsilon-NTU heat rejection & Weltens uniformity index."""
    pts = np.asarray(centers, dtype=float)
    st = np.asarray(state, dtype=float)
    R = _core_frame(core)
    c = np.asarray(core.center, dtype=float)[None, :]
    local = (pts - c) @ R
    half = 0.5 * np.asarray(core.size, dtype=float)[None, :]
    inside = np.all(np.abs(local) <= half, axis=1)
    if not np.any(inside):
        return {
            "name": core.name,
            "m_dot_air_kg_s": 0.0,
            "v_mean_m_s": 0.0,
            "uniformity_gamma": 0.0,
            "Q_kW": 0.0,
            "SD_W_per_K": 0.0,
            "T_c_out_C": float(core.T_c_in),
            "n_core_cells": 0,
        }

    L_n, W_1, H_2 = core.size
    A_core = float(W_1 * H_2)
    loc_in = local[inside]
    vn_in = st[inside, 1:4] @ R[:, 0]
    vol_in = np.ones(len(vn_in), dtype=float) if volumes is None else np.asarray(volumes[inside], dtype=float)

    ix = np.clip(np.floor((loc_in[:, 1] + 0.5 * W_1) / max(W_1, 1e-9) * nx).astype(int), 0, nx - 1)
    iy = np.clip(np.floor((loc_in[:, 2] + 0.5 * H_2) / max(H_2, 1e-9) * ny).astype(int), 0, ny - 1)
    macro_vn = np.zeros((nx, ny), dtype=float)
    occupied = np.zeros((nx, ny), dtype=bool)
    v_global_mean = float(np.sum(vn_in * vol_in) / max(np.sum(vol_in), 1e-30))
    for a in range(nx):
        for b in range(ny):
            m = (ix == a) & (iy == b)
            if np.any(m):
                macro_vn[a, b] = float(np.sum(vn_in[m] * vol_in[m]) / max(np.sum(vol_in[m]), 1e-30))
                occupied[a, b] = True
            else:
                macro_vn[a, b] = v_global_mean

    v_pos = np.maximum(macro_vn, 0.0)
    v_mean = float(np.mean(v_pos))
    gamma = float(1.0 - 0.5 * np.mean(np.abs(v_pos - v_mean)) / max(v_mean, 1e-9)) if v_mean > 0 else 0.0
    dA = A_core / float(nx * ny)
    C_c_pass = float(core.m_dot_c) * float(core.cp_c) / float(ny)
    UA_cell = float(core.UA_ref) / float(nx * ny)

    Q_total_W = 0.0
    for b in range(ny):
        T_c = float(core.T_c_in)
        for a in range(nx):
            vn_ab = float(v_pos[a, b])
            if vn_ab <= 1e-9:
                continue
            m_dot_a_ab = float(rho) * vn_ab * dA
            C_a = m_dot_a_ab * float(cp_a)
            C_min = min(C_a, C_c_pass)
            C_max = max(C_a, C_c_pass)
            C_r = C_min / max(C_max, 1e-12)
            UA_eff = UA_cell * (vn_ab / max(float(core.v_ref), 1e-6)) ** 0.6
            ntu = UA_eff / max(C_min, 1e-12)
            if C_r <= 1e-6:
                eps_ntu = 1.0 - float(np.exp(-ntu))
            else:
                eps_ntu = 1.0 - float(
                    np.exp((ntu**0.22 / C_r) * (np.exp(-C_r * (ntu**0.78)) - 1.0))
                )
            q_ab = eps_ntu * C_min * (T_c - float(core.T_a_in))
            Q_total_W += q_ab
            T_c -= q_ab / max(C_c_pass, 1e-12)

    m_dot_air = float(rho) * v_mean * A_core
    dT_in = max(float(core.T_c_in) - float(core.T_a_in), 1e-9)
    C_c_tot = max(float(core.m_dot_c) * float(core.cp_c), 1e-12)
    return {
        "name": core.name,
        "m_dot_air_kg_s": float(m_dot_air),
        "v_mean_m_s": float(v_mean),
        "uniformity_gamma": float(np.clip(gamma, 0.0, 1.0)),
        "Q_kW": float(Q_total_W / 1000.0),
        "SD_W_per_K": float(Q_total_W / dT_in),
        "T_c_out_C": float(core.T_c_in) - Q_total_W / C_c_tot,
        "n_core_cells": int(np.sum(inside)),
    }


def obfo_gradient_projection(g_drag: np.ndarray, g_flow: np.ndarray) -> np.ndarray:
    """Pierrot et al. (2018) OBFO projection: drag-minimizing gradient non-harmful to cooling flow."""
    gd = np.asarray(g_drag, dtype=float)
    gf = np.asarray(g_flow, dtype=float)
    denom = float(np.sum(gf * gf))
    if denom <= 1e-30:
        return gd.copy()
    proj = float(np.sum(gd * gf)) / denom
    return gd - max(0.0, proj) * gf
