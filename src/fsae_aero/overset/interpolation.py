"""Smooth linear-exact MLS overset weights, dW/dxr sensitivity, and mass-flux correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .assembly import ACTIVE, RECEPTOR, OversetAssembly, OversetZone


@dataclass
class OversetWeights:
    """Global donor-to-receptor coupling operator W and analytical sensitivities dW/dx_r."""

    offsets: list[int]
    total_cells: int
    receptor_global: np.ndarray
    receptor_zone: np.ndarray
    receptor_cell: np.ndarray
    donor_zone: np.ndarray
    donor_global: np.ndarray
    weights: np.ndarray
    dweights_dxr: np.ndarray
    W: sparse.csr_matrix
    WT: sparse.csr_matrix


def _mls_weights_and_grad(
    x_r: np.ndarray, pts_d: np.ndarray, h_d: float, *, max_lebesgue: float = 2.6
) -> tuple[np.ndarray, np.ndarray]:
    """Scale-invariant linear-exact MLS weights w_d and exact dw_d/dx_r."""
    k = len(pts_d)
    s = max(float(h_d), 1e-6)
    inv_s = 1.0 / s
    u = (pts_d - x_r[None, :]) * inv_s  # (K, 3); du/dx_r = -inv_s * I_3
    r2 = (u * u).sum(1)
    phi = 1.0 / (r2 + 0.35**2)  # (K,)
    dphi_dxr = (2.0 * (phi * phi) * inv_s)[:, None] * u  # (K, 3)

    P = np.column_stack([np.ones(k, dtype=float), u])  # (K, 4)
    reg = np.diag([0.0, 1e-12, 1e-12, 1e-12])
    M = (P * phi[:, None]).T @ P + reg
    cond = float(np.linalg.cond(M))
    if not np.isfinite(cond) or cond > 1e8:
        s_phi = float(phi.sum())
        w = phi / s_phi
        ds_dxr = dphi_dxr.sum(0)
        dw = (dphi_dxr * s_phi - phi[:, None] * ds_dxr[None, :]) / (s_phi * s_phi)
        return w, dw

    Minv = np.linalg.inv(M)
    c = Minv[0]
    g = P @ c
    w = phi * g
    if not np.isfinite(w).all() or float(np.sum(np.abs(w))) > max_lebesgue:
        s_phi = float(phi.sum())
        w = phi / s_phi
        ds_dxr = dphi_dxr.sum(0)
        dw = (dphi_dxr * s_phi - phi[:, None] * ds_dxr[None, :]) / (s_phi * s_phi)
        return w, dw

    dw = np.empty((k, 3), dtype=float)
    for ax in range(3):
        dP = np.zeros_like(P)
        dP[:, ax + 1] = -inv_s
        dphi_a = dphi_dxr[:, ax]
        dM = (
            (P * dphi_a[:, None]).T @ P
            + (P * phi[:, None]).T @ dP
            + (dP * phi[:, None]).T @ P
        )
        dc = -(Minv @ (dM @ c))
        dg = dP @ c + P @ dc
        dw[:, ax] = dphi_a * g + phi * dg
    return w, dw


def build_interpolation_operator(
    zones: list[OversetZone],
    assembly: OversetAssembly,
    *,
    k_stencil: int = 16,
) -> OversetWeights:
    """Assemble global sparse donor-to-receptor interpolation operator W and dW/dx_r."""
    offsets: list[int] = []
    acc = 0
    for z in zones:
        offsets.append(acc)
        acc += z.n_cells
    total_cells = acc

    active_pools: list[tuple[np.ndarray, cKDTree] | None] = []
    for zi, z in enumerate(zones):
        act = np.flatnonzero(assembly.iblank[zi] == ACTIVE)
        active_pools.append((act, cKDTree(z.centers[act])) if len(act) else None)

    rec_glob: list[int] = []
    rec_z: list[int] = []
    rec_c: list[int] = []
    don_z: list[int] = []
    don_glob_rows: list[np.ndarray] = []
    w_rows: list[np.ndarray] = []
    dw_rows: list[np.ndarray] = []

    k_max = max(4, int(k_stencil))
    for zi, z in enumerate(zones):
        rec_cells = np.flatnonzero(assembly.iblank[zi] == RECEPTOR)
        for c in rec_cells.tolist():
            dz = int(assembly.donor_zone[zi][c])
            if dz < 0 or active_pools[dz] is None:
                continue
            pool_ids, tree = active_pools[dz]
            k_use = min(k_max, len(pool_ids))
            _, nn = tree.query(z.centers[c], k=k_use)
            nn = np.atleast_1d(nn)
            donor_local = pool_ids[nn]
            pts_d = zones[dz].centers[donor_local]
            h_d = float(np.mean(zones[dz].dx[donor_local]))
            max_leb = 1.15 if zones[dz].strand_meta is not None else 2.6
            w, dw = _mls_weights_and_grad(z.centers[c], pts_d, h_d, max_lebesgue=max_leb)

            pad = k_max - k_use
            d_glob = offsets[dz] + donor_local
            if pad > 0:
                d_glob = np.pad(d_glob, (0, pad), constant_values=d_glob[0])
                w = np.pad(w, (0, pad))
                dw = np.pad(dw, ((0, pad), (0, 0)))

            rec_glob.append(offsets[zi] + c)
            rec_z.append(zi)
            rec_c.append(c)
            don_z.append(dz)
            don_glob_rows.append(d_glob)
            w_rows.append(w)
            dw_rows.append(dw)

    n_rec = len(rec_glob)
    if n_rec:
        d_mat = np.vstack(don_glob_rows)
        w_mat = np.vstack(w_rows)
        dw_mat = np.stack(dw_rows, axis=0)
        rows_coo = np.repeat(np.asarray(rec_glob, dtype=np.int32), k_max)
        cols_coo = d_mat.ravel().astype(np.int32)
        vals_coo = w_mat.ravel()
        W = sparse.coo_matrix(
            (vals_coo, (rows_coo, cols_coo)), shape=(total_cells, total_cells)
        ).tocsr()
    else:
        d_mat = np.empty((0, k_max), dtype=np.int32)
        w_mat = np.empty((0, k_max), dtype=float)
        dw_mat = np.empty((0, k_max, 3), dtype=float)
        W = sparse.csr_matrix((total_cells, total_cells), dtype=float)

    return OversetWeights(
        offsets=offsets,
        total_cells=total_cells,
        receptor_global=np.asarray(rec_glob, dtype=np.int32),
        receptor_zone=np.asarray(rec_z, dtype=np.int32),
        receptor_cell=np.asarray(rec_c, dtype=np.int32),
        donor_zone=np.asarray(don_z, dtype=np.int32),
        donor_global=d_mat,
        weights=w_mat,
        dweights_dxr=dw_mat,
        W=W,
        WT=W.T.tocsr(),
    )


def recompute_weights(
    zones: list[OversetZone], prev: OversetWeights
) -> OversetWeights:
    """Recompute continuous MLS weights & dW/dx_r on a frozen donor stencil."""
    n_rec, k_max = prev.donor_global.shape if len(prev.receptor_global) else (0, 8)
    if not n_rec:
        return prev
    all_centers = np.vstack([z.centers for z in zones])
    all_dx = np.concatenate([z.dx for z in zones])
    w_mat = np.zeros_like(prev.weights)
    dw_mat = np.zeros_like(prev.dweights_dxr)
    for idx in range(n_rec):
        rg = int(prev.receptor_global[idx])
        dg = prev.donor_global[idx]
        # Exclude padded duplicate indices
        _, first_occ = np.unique(dg, return_index=True)
        uniq_idx = np.sort(first_occ)
        dg_u = dg[uniq_idx]
        dz = int(prev.donor_zone[idx])
        max_leb = 1.15 if zones[dz].strand_meta is not None else 2.6
        w_u, dw_u = _mls_weights_and_grad(
            all_centers[rg], all_centers[dg_u], float(np.mean(all_dx[dg_u])), max_lebesgue=max_leb
        )
        w_mat[idx, uniq_idx] = w_u
        dw_mat[idx, uniq_idx, :] = dw_u
    rows_coo = np.repeat(prev.receptor_global, k_max)
    cols_coo = prev.donor_global.ravel().astype(np.int32)
    W = sparse.coo_matrix(
        (w_mat.ravel(), (rows_coo, cols_coo)), shape=(prev.total_cells, prev.total_cells)
    ).tocsr()
    return OversetWeights(
        offsets=prev.offsets,
        total_cells=prev.total_cells,
        receptor_global=prev.receptor_global,
        receptor_zone=prev.receptor_zone,
        receptor_cell=prev.receptor_cell,
        donor_zone=prev.donor_zone,
        donor_global=prev.donor_global,
        weights=w_mat,
        dweights_dxr=dw_mat,
        W=W,
        WT=W.T.tocsr(),
    )


def apply_fringe_flux_correction(
    u_fringe: np.ndarray, normals: np.ndarray, areas: np.ndarray
) -> np.ndarray:
    """Enforce Tang (2003) / Chandar & Sitaraman (2022) zero net mass flux across fringe.

    u_tilde_n = u_n - sum(u_k . n_k * A_k) / sum(A_k)
    """
    u = np.asarray(u_fringe, dtype=float).copy()
    n = np.asarray(normals, dtype=float)
    a = np.asarray(areas, dtype=float)
    if len(u) == 0:
        return u
    total_a = float(np.sum(a))
    if total_a <= 1e-30:
        return u
    un = (u * n).sum(1)
    q_err = float(np.sum(un * a) / total_a)
    u -= q_err * n
    return u
