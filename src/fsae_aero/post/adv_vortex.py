"""Phase 2A: Advanced vortex identification (Q, lambda2, Omega, and exact Liutex/Rortex)."""

from __future__ import annotations

from typing import Any
import numpy as np


def compute_velocity_gradient(mesh: Any, state: np.ndarray) -> np.ndarray:
    """Compute Green-Gauss cell velocity gradient grad_u[c, vel_comp, dir_comp]."""
    st = np.asarray(state, dtype=float)
    n_cells = len(st)
    grad = np.zeros((n_cells, 3, 3), dtype=float)
    i, j, f, area = mesh.faces
    axis = f // 2
    sign = 2 * (f % 2) - 1
    u_face = 0.5 * (st[i, 1:] + st[j, 1:])
    flux = u_face * (area * sign)[:, None]
    for d in range(3):
        m = axis == d
        if np.any(m):
            for c_idx, s_val in ((i[m], 1.0), (j[m], -1.0)):
                for v_k in range(3):
                    np.add.at(grad[:, v_k, d], c_idx, s_val * flux[m, v_k])
    vol = np.asarray(mesh.volume, dtype=float)
    valid = (np.asarray(mesh.alpha, dtype=float) > 0.0) & (vol > 1e-30)
    grad[valid] /= vol[valid, None, None]
    grad[~valid] = 0.0
    return grad


def identify_vortices(grad_u: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate Q, lambda2, Omega, exact Liutex vector/magnitude, and modified Omega_R."""
    g = np.asarray(grad_u, dtype=float)
    if g.ndim != 3 or g.shape[1:] != (3, 3):
        raise ValueError("Expected grad_u of shape (N, 3, 3)")
    n = len(g)
    S = 0.5 * (g + g.transpose(0, 2, 1))
    W = 0.5 * (g - g.transpose(0, 2, 1))
    s_norm2 = np.sum(S * S, axis=(1, 2))
    w_norm2 = np.sum(W * W, axis=(1, 2))

    # 1. Q-criterion & Omega
    Q = 0.5 * (w_norm2 - s_norm2)
    q_max = max(float(np.max(w_norm2 - s_norm2)), 1e-12)
    eps = 0.001 * q_max
    omega_method = w_norm2 / (w_norm2 + s_norm2 + eps)

    # 2. lambda2 (middle eigenvalue of symmetric tensor S^2 + W^2)
    tensor_l2 = (S @ S) + (W @ W)
    lambda2 = np.linalg.eigvalsh(tensor_l2)[:, 1]

    # 3. Exact Liutex / Rortex vector R and modified Omega_R
    vorticity = np.column_stack(
        (
            g[:, 2, 1] - g[:, 1, 2],
            g[:, 0, 2] - g[:, 2, 0],
            g[:, 1, 0] - g[:, 0, 1],
        )
    )
    liutex_vec = np.zeros((n, 3), dtype=float)
    liutex_mag = np.zeros(n, dtype=float)
    beta_sq = np.zeros(n, dtype=float)
    alpha_sq = np.zeros(n, dtype=float)

    # Filter non-zero cells before calling eig
    nz_idx = np.flatnonzero(np.sum(np.abs(g), axis=(1, 2)) > 1e-15)
    if len(nz_idx):
        eigvals, eigvecs = np.linalg.eig(g[nz_idx])
        imag_abs = np.abs(eigvals.imag)
        # Complex conjugate pair exists when max(|imag|) > threshold
        has_complex = np.max(imag_abs, axis=1) > 1e-10
        c_rows = np.flatnonzero(has_complex)
        if len(c_rows):
            real_col = np.argmin(imag_abs[c_rows], axis=1)
            r_vecs = np.take_along_axis(
                eigvecs[c_rows].real, real_col[:, None, None], axis=2
            )[:, :, 0]
            r_norm = np.linalg.norm(r_vecs, axis=1, keepdims=True)
            r_vecs = np.divide(r_vecs, r_norm, out=np.zeros_like(r_vecs), where=r_norm > 1e-30)

            orig_ids = nz_idx[c_rows]
            w_dot_r = np.sum(vorticity[orig_ids] * r_vecs, axis=1)
            flip = w_dot_r < 0.0
            r_vecs[flip] = -r_vecs[flip]
            w_dot_r = np.abs(w_dot_r)

            lambda_ci = np.max(imag_abs[c_rows], axis=1)
            disc = np.maximum(0.0, w_dot_r**2 - 4.0 * (lambda_ci**2))
            R = np.maximum(0.0, w_dot_r - np.sqrt(disc))

            liutex_mag[orig_ids] = R
            liutex_vec[orig_ids] = r_vecs * R[:, None]
            beta_sq[orig_ids] = 0.25 * (w_dot_r**2)
            alpha_sq[orig_ids] = 0.25 * disc

    eps_r = 0.001 * max(float(np.max(beta_sq - alpha_sq)), 1e-12)
    omega_r = beta_sq / (alpha_sq + beta_sq + eps_r)
    return {
        "Q": Q,
        "lambda2": lambda2,
        "omega": omega_method,
        "liutex_vec": liutex_vec,
        "liutex_mag": liutex_mag,
        "omega_r": omega_r,
    }


def extract_liutex_core_points(
    centers: np.ndarray,
    liutex_mag: np.ndarray,
    liutex_vec: np.ndarray,
    omega_r: np.ndarray,
    *,
    omega_r_threshold: float = 0.52,
    top_k: int = 8,
) -> dict[str, Any]:
    """Summarize Liutex core-line cells above threshold without shear contamination."""
    pts = np.asarray(centers, dtype=float)
    r_mag = np.asarray(liutex_mag, dtype=float)
    r_vec = np.asarray(liutex_vec, dtype=float)
    om_r = np.asarray(omega_r, dtype=float)
    active = (om_r >= omega_r_threshold) & (r_mag > 1e-9)
    n_core = int(np.sum(active))
    if n_core == 0:
        return {
            "core_cells": 0,
            "omega_r_threshold": float(omega_r_threshold),
            "peak_liutex_1_s": 0.0,
            "mean_liutex_1_s": 0.0,
            "top_cores": [],
        }
    idx = np.flatnonzero(active)
    order = idx[np.argsort(r_mag[idx])[::-1][:top_k]]
    return {
        "core_cells": n_core,
        "omega_r_threshold": float(omega_r_threshold),
        "peak_liutex_1_s": float(r_mag[active].max()),
        "mean_liutex_1_s": float(r_mag[active].mean()),
        "top_cores": [
            {
                "xyz_m": pts[i].round(4).tolist(),
                "liutex_1_s": round(float(r_mag[i]), 3),
                "omega_r": round(float(om_r[i]), 4),
                "axis": r_vec[i].round(4).tolist(),
            }
            for i in order
        ],
    }
