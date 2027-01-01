"""Surface Sobolev (H^1) adjoint gradient smoothing and CAD/tolerance mode projection."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree


def build_surface_laplacian(
    vertices: np.ndarray, triangles: np.ndarray
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Assemble SPD lumped-area mass M and positive-clamped cotangent stiffness K."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(triangles, dtype=int)
    n_v = len(v)
    if n_v == 0 or len(f) == 0:
        empty = sparse.csr_matrix((n_v, n_v), dtype=float)
        return empty, empty

    p0 = v[f[:, 0]]
    p1 = v[f[:, 1]]
    p2 = v[f[:, 2]]
    e0 = p2 - p1  # opposite v0
    e1 = p0 - p2  # opposite v1
    e2 = p1 - p0  # opposite v2

    cross = np.cross(p1 - p0, p2 - p0)
    dbl_area = np.linalg.norm(cross, axis=1)
    tri_area = 0.5 * dbl_area

    mass_diag = np.zeros(n_v, dtype=float)
    for k in range(3):
        np.add.at(mass_diag, f[:, k], tri_area / 3.0)
    mass_diag = np.maximum(mass_diag, 1e-18)
    M = sparse.diags(mass_diag, format="csr")

    def _safe_cot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        den = np.linalg.norm(np.cross(a, b), axis=1)
        dot = np.sum(a * b, axis=1)
        return np.maximum(dot / np.maximum(den, 1e-18), 1e-6)

    # Opposite edge cotangents for (1,2), (2,0), (0,1)
    c0 = 0.5 * _safe_cot(-e1, e2)
    c1 = 0.5 * _safe_cot(-e2, e0)
    c2 = 0.5 * _safe_cot(-e0, e1)

    rows, cols, vals = [], [], []
    diag_k = np.zeros(n_v, dtype=float)
    for i_idx, j_idx, w in ((f[:, 1], f[:, 2], c0), (f[:, 2], f[:, 0], c1), (f[:, 0], f[:, 1], c2)):
        rows.extend([i_idx, j_idx])
        cols.extend([j_idx, i_idx])
        vals.extend([-w, -w])
        np.add.at(diag_k, i_idx, w)
        np.add.at(diag_k, j_idx, w)

    diag_idx = np.arange(n_v, dtype=int)
    rows.append(diag_idx)
    cols.append(diag_idx)
    vals.append(diag_k)
    K = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_v, n_v),
        dtype=float,
    ).tocsr()
    return M, K


def sobolev_smooth_gradient(
    grad_n: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    length_scale: float = 0.04,
    fixed_mask: np.ndarray | None = None,
    rtol: float = 1e-8,
) -> np.ndarray:
    """Solve (M + L_s^2 K) g_tilde = M g_raw on surface mesh while preserving descent."""
    g = np.asarray(grad_n, dtype=float).copy()
    if fixed_mask is not None:
        fm = np.asarray(fixed_mask, dtype=bool)
        g[fm] = 0.0
    else:
        fm = np.zeros(len(g), dtype=bool)

    M, K = build_surface_laplacian(vertices, triangles)
    eps = float(length_scale) ** 2
    A = (M + eps * K).tocsr()
    rhs = M @ g

    def _solve_cg(mat, rhs_arr: np.ndarray, precond) -> np.ndarray:
        if rhs_arr.ndim == 1:
            sol, _ = cg(mat, rhs_arr, rtol=rtol, M=precond)
            return sol
        cols = [cg(mat, rhs_arr[:, c], rtol=rtol, M=precond)[0] for c in range(rhs_arr.shape[1])]
        return np.column_stack(cols)

    if np.any(fm):
        free = ~fm
        if not np.any(free):
            return np.zeros_like(g)
        A_free = A[free][:, free]
        rhs_free = rhs[free]
        m_diag = np.maximum(A_free.diagonal(), 1e-18)
        precond = sparse.linalg.LinearOperator(A_free.shape, matvec=lambda x: x / m_diag)
        sol_free = _solve_cg(A_free, rhs_free, precond)
        out = np.zeros_like(g)
        out[free] = sol_free
        return out

    m_diag = np.maximum(A.diagonal(), 1e-18)
    precond = sparse.linalg.LinearOperator(A.shape, matvec=lambda x: x / m_diag)
    return _solve_cg(A, rhs, precond)


def project_sensitivity_to_modes(
    sens_n: np.ndarray,
    areas: np.ndarray,
    mode_displacements: Mapping[str, np.ndarray],
    *,
    std_devs: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Project surface sensitivity onto CAD/tolerance modes + compute Parametric Effectiveness."""
    s = np.asarray(sens_n, dtype=float)
    w = np.asarray(areas, dtype=float)
    if not mode_displacements:
        return {
            "mode_deltas": {},
            "parametric_effectiveness": 0.0,
            "tolerance_sigma": 0.0,
            "tolerance_ranking": [],
        }

    names = list(mode_displacements.keys())
    Phi = np.column_stack([np.asarray(mode_displacements[n], dtype=float) for n in names])
    # Force sensitivity delta per unit mode amplitude: int s * phi_m * dA
    mode_deltas = {n: float(np.sum(s * Phi[:, k] * w)) for k, n in enumerate(names)}

    # Parametric Effectiveness (Agarwal et al., 2019): cosine similarity in area-weighted L2
    Phi_w = Phi * w[:, None]
    G = Phi.T @ Phi_w
    rhs = Phi.T @ (s * w)
    alpha_opt = np.linalg.lstsq(G + 1e-15 * np.eye(len(names)), rhs, rcond=None)[0]
    s_proj = Phi @ alpha_opt
    norm_raw = float(np.sqrt(np.sum((s * s) * w)))
    norm_proj = float(np.sqrt(np.sum((s_proj * s_proj) * w)))
    effectiveness = float(np.clip(norm_proj / max(norm_raw, 1e-18), 0.0, 1.0))

    ranking = []
    var = 0.0
    for n in names:
        sd = float(std_devs.get(n, 0.0)) if std_devs is not None else 0.0
        contrib = abs(mode_deltas[n]) * sd
        var += contrib * contrib
        ranking.append(
            {
                "mode": n,
                "sensitivity_per_unit": mode_deltas[n],
                "std_dev": sd,
                "one_sigma_impact": contrib,
            }
        )
    ranking.sort(key=lambda r: r["one_sigma_impact"] if std_devs is not None else abs(r["sensitivity_per_unit"]), reverse=True)
    return {
        "mode_deltas": mode_deltas,
        "parametric_effectiveness": effectiveness,
        "tolerance_sigma": float(np.sqrt(var)),
        "tolerance_ranking": ranking,
    }


def class_a_g1_blend_mask(
    vertices: np.ndarray,
    fixed_mask: np.ndarray,
    *,
    blend_radius: float = 0.05,
    order: str = "quintic",
) -> np.ndarray:
    """Compute C1/C2 zero-slope blend weight D(x) in [0, 1] for G1 Class-A transition."""
    v = np.asarray(vertices, dtype=np.float64)
    fm = np.asarray(fixed_mask, dtype=bool).ravel()
    if len(fm) != len(v):
        raise ValueError("fixed_mask length must match vertices")
    if not np.any(fm):
        return np.ones(len(v), dtype=np.float64)
    if np.all(fm):
        return np.zeros(len(v), dtype=np.float64)
    rad = max(float(blend_radius), 1e-9)
    tree = cKDTree(v[fm])
    dist, _ = tree.query(v)
    xi = np.clip(dist / rad, 0.0, 1.0)
    if order == "quintic":
        d = (6.0 * xi**5 - 15.0 * xi**4 + 10.0 * xi**3)
    elif order == "cubic":
        d = (3.0 * xi**2 - 2.0 * xi**3)
    elif order == "cosine":
        d = 0.5 * (1.0 - np.cos(np.pi * xi))
    else:
        raise ValueError(f"Unsupported blend order {order!r}; expected quintic, cubic, or cosine")
    d[fm] = 0.0
    return d


def sobolev_smooth_class_a(
    grad_n: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    fixed_mask: np.ndarray,
    length_scale: float = 0.04,
    blend_radius: float | None = None,
    rtol: float = 1e-8,
) -> np.ndarray:
    """Smooth surface sensitivities via Sobolev PDE + quintic Class-A G1 boundary blend."""
    r_blend = 2.0 * float(length_scale) if blend_radius is None else float(blend_radius)
    mask_g1 = class_a_g1_blend_mask(vertices, fixed_mask, blend_radius=r_blend, order="quintic")
    g_raw = np.asarray(grad_n, dtype=np.float64).copy()
    g_raw = g_raw * mask_g1[:, None] if g_raw.ndim == 2 else g_raw * mask_g1
    g_sm = sobolev_smooth_gradient(
        g_raw,
        vertices,
        triangles,
        length_scale=length_scale,
        fixed_mask=fixed_mask,
        rtol=rtol,
    )
    return g_sm * mask_g1[:, None] if g_sm.ndim == 2 else g_sm * mask_g1
