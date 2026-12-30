"""Embedded 1D pressure-gradient Thin-Boundary-Layer Equations (TBLE) wall model."""

from __future__ import annotations

import numpy as np


def _normalized_tble_grid(n_nodes: int, growth_ratio: float) -> np.ndarray:
    """Return sorted normalized node locations xi in [0, 1] clustered near the wall."""
    n = max(4, int(n_nodes))
    r = max(1.0, float(growth_ratio))
    dh = r ** np.arange(n, dtype=float)
    xi = np.concatenate([[0.0], np.cumsum(dh)])
    xi /= float(xi[-1])
    return xi


def _solve_tridiag_batch(
    sub: np.ndarray, diag: np.ndarray, sup: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    """Vectorized batched Thomas algorithm (TDMA) over axis 1 of shape (N_f, M)."""
    n_f, m = diag.shape
    c_p = np.empty((n_f, m), dtype=float)
    d_p = np.empty((n_f, m), dtype=float)

    inv = 1.0 / np.maximum(diag[:, 0], 1e-30)
    c_p[:, 0] = sup[:, 0] * inv
    d_p[:, 0] = rhs[:, 0] * inv

    for k in range(1, m):
        denom = np.maximum(diag[:, k] - sub[:, k] * c_p[:, k - 1], 1e-30)
        inv = 1.0 / denom
        c_p[:, k] = sup[:, k] * inv if k < m - 1 else 0.0
        d_p[:, k] = (rhs[:, k] - sub[:, k] * d_p[:, k - 1]) * inv

    x = np.empty((n_f, m), dtype=float)
    x[:, -1] = d_p[:, -1]
    for k in range(m - 2, -1, -1):
        x[:, k] = d_p[:, k] - c_p[:, k] * x[:, k + 1]
    return x


def compute_facet_dp_ds(
    p_over_rho: np.ndarray,
    faces_packed: np.ndarray,
    face_area: np.ndarray,
    face_dist: np.ndarray,
    grad_denom: np.ndarray,
    sampler: np.ndarray,
    normal: np.ndarray,
    velocity: np.ndarray,
    rho: float,
    *,
    wall_velocity: np.ndarray | float = 0.0,
    max_dp_ds: float | None = None,
) -> np.ndarray:
    """Reconstruct tangential pressure gradient dp/ds (Pa/m) at each wetted surface facet."""
    n_cells = len(p_over_rho)
    n_facets = len(sampler)
    if not n_facets or not len(faces_packed):
        return np.zeros(n_facets, dtype=float)

    fi = faces_packed[:, 0]
    fj = faces_packed[:, 1]
    d_ax = faces_packed[:, 2]
    ax = np.abs(d_ax) - 1
    sgn = np.where(d_ax > 0, 1.0, -1.0)

    w_flux = sgn * face_area * (p_over_rho[fj] - p_over_rho[fi])
    num = np.zeros((n_cells, 3), dtype=float)
    for k in range(3):
        mk = ax == k
        if np.any(mk):
            wk = w_flux[mk]
            num[:, k] = np.bincount(fi[mk], weights=wk, minlength=n_cells) + np.bincount(
                fj[mk], weights=wk, minlength=n_cells
            )
    grad_p = (num / np.maximum(grad_denom, 1e-30)) * float(rho)

    slip = np.asarray(velocity, dtype=float) - wall_velocity
    nf = np.asarray(normal, dtype=float)
    u_par = slip - (slip * nf).sum(axis=1, keepdims=True) * nf
    u_mag = np.linalg.norm(u_par, axis=1)
    t_hat = np.divide(u_par, u_mag[:, None], out=np.zeros_like(u_par), where=u_mag[:, None] > 1e-12)
    dp_ds = (grad_p[sampler] * t_hat).sum(axis=1)
    if max_dp_ds is not None and max_dp_ds > 0.0:
        dp_ds = np.clip(dp_ds, -float(max_dp_ds), float(max_dp_ds))
    return dp_ds


def solve_tble_1d(
    velocity: np.ndarray,
    normal: np.ndarray,
    distance: np.ndarray,
    rho: float,
    mu: float,
    *,
    wall_velocity: np.ndarray | float = 0.0,
    dp_ds: np.ndarray | float | None = None,
    n_nodes: int = 22,
    growth_ratio: float = 1.35,
    n_picard: int = 5,
    kappa: float = 0.41,
    a_plus: float = 17.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 1D Thin-Boundary-Layer Equations per facet via vectorized batched TDMA.

    Returns
    -------
    shear_xyz : (N_f, 3) shear force per unit area acting ON the fluid (Pa).
    yplus     : (N_f,) non-dimensional outer sample height h * u_tau / nu.
    separated : (N_f,) boolean mask where adverse pressure gradient reversed wall shear.
    """
    slip = np.asarray(velocity, dtype=float) - wall_velocity
    nf = np.asarray(normal, dtype=float)
    h = np.maximum(np.asarray(distance, dtype=float), 1e-12)
    n_f = len(h)
    if not n_f:
        return np.zeros((0, 3), dtype=float), np.zeros(0, dtype=float), np.zeros(0, dtype=bool)

    rho_f = max(float(rho), 1e-12)
    nu = max(float(mu), 1e-12) / rho_f
    dp_arr = np.broadcast_to(
        0.0 if dp_ds is None else np.asarray(dp_ds, dtype=float), (n_f,)
    ).astype(float, copy=False)

    u_par = slip - (slip * nf).sum(axis=1, keepdims=True) * nf
    u_t = np.linalg.norm(u_par, axis=1)
    t_hat = np.divide(u_par, u_t[:, None], out=np.zeros_like(u_par), where=u_t[:, None] > 1e-12)

    xi = _normalized_tble_grid(n_nodes, growth_ratio)
    eta = h[:, None] * xi[None, :]  # (N_f, N+1)
    eta_half = 0.5 * (eta[:, :-1] + eta[:, 1:])  # (N_f, N) at faces k-1/2
    d_face = np.maximum(eta[:, 1:] - eta[:, :-1], 1e-15)  # (N_f, N)
    d_cell = np.maximum(eta_half[:, 1:] - eta_half[:, :-1], 1e-15)  # (N_f, N-1) interior widths
    m = len(xi) - 2  # number of interior nodes (k = 1..N-1)

    dp_rho = dp_arr / rho_f
    u_tau_p = np.cbrt(nu * np.abs(dp_rho))
    u_tau = np.maximum(np.maximum(np.sqrt(nu * u_t / h), 0.04 * u_t), 1e-6)
    u_tau_eff = np.maximum(u_tau, u_tau_p)

    rhs_const = -d_cell * dp_rho[:, None]
    tau_w = np.zeros(n_f, dtype=float)

    for _ in range(max(1, int(n_picard))):
        y_plus_half = eta_half * (u_tau_eff[:, None] / nu)
        damp = 1.0 - np.exp(-y_plus_half / float(a_plus))
        nu_eff = nu + float(kappa) * eta_half * u_tau_eff[:, None] * (damp * damp)  # (N_f, N)
        cond = nu_eff / d_face  # (N_f, N)

        sub = -cond[:, :-1].copy()
        sup = -cond[:, 1:].copy()
        diag = cond[:, :-1] + cond[:, 1:]
        sub[:, 0] = 0.0
        sup[:, -1] = 0.0

        rhs = rhs_const.copy()
        rhs[:, -1] += cond[:, -1] * u_t

        u_int = _solve_tridiag_batch(sub, diag, sup, rhs)
        # Second-order wall stress from first cell face flux minus half-cell pressure gradient
        tau_w = rho_f * (nu_eff[:, 0] * u_int[:, 0] / d_face[:, 0]) - 0.5 * d_face[:, 0] * dp_arr
        u_tau = np.sqrt(np.abs(tau_w) / rho_f)
        u_tau_eff = np.maximum(np.maximum(u_tau, u_tau_p), 1e-6)

    # Zero shear strictly where tangential slip vanishes (and dp/ds == 0)
    inactive = (u_t <= 1e-12) & (np.abs(dp_arr) <= 1e-12)
    tau_w[inactive] = 0.0
    shear_xyz = -(tau_w[:, None]) * t_hat
    yplus = h * u_tau / nu
    separated = (tau_w <= 0.0) & (u_t > 1e-6)
    return shear_xyz, yplus, separated
