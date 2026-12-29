"""Domain decomposition into localized subdomains with 1-layer (IBM) or 2-layer (Cut-Cell/SRD) halos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from .comm import StarForestComm


@dataclass
class DistributedSubdomain:
    """Localized partition slice with owned cells, ghost halo, and interior/boundary split."""

    rank: int
    size: int
    n_owned: int
    n_ghost: int
    n_total: int
    local_global_ids: np.ndarray
    ghost_global_ids: np.ndarray
    global_to_local: dict[int, int]
    interior_local_idx: np.ndarray
    boundary_local_idx: np.ndarray
    sf_comm: StarForestComm
    faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    face_dir_signed: np.ndarray
    metrics: np.ndarray
    boundary: list[tuple[np.ndarray, np.ndarray]]
    active_raw_mask: np.ndarray
    srd_M_local: csr_matrix | None = None
    srd_MT_local: csr_matrix | None = None
    srd_weights: np.ndarray | None = None
    srd_N: np.ndarray | None = None
    srd_V_hat: np.ndarray | None = None


def _build_sf_comm(
    comm: Any,
    part_ids: np.ndarray,
    rank: int,
    owned_g: np.ndarray,
    needed_ghost_g: set[int],
    tag_base: int = 800,
) -> tuple[np.ndarray, dict[int, int], StarForestComm]:
    g2l: dict[int, int] = {int(ge): li for li, ge in enumerate(owned_g.tolist())}
    ghost_by_peer: dict[int, list[int]] = {}
    for ge in sorted(needed_ghost_g):
        pr = int(part_ids[ge])
        if pr != rank:
            ghost_by_peer.setdefault(pr, []).append(ge)

    ghost_list: list[int] = []
    recv_map: dict[int, np.ndarray] = {}
    for pr in sorted(ghost_by_peer):
        slots = []
        for ge in sorted(ghost_by_peer[pr]):
            slot = len(owned_g) + len(ghost_list)
            ghost_list.append(ge)
            g2l[ge] = slot
            slots.append(slot)
        recv_map[pr] = np.asarray(slots, dtype=np.int32)

    # Allgather which global IDs each rank wants from peer ranks so send_map is deterministic
    all_wants = comm.allgather({pr: ghost_by_peer.get(pr, []) for pr in sorted(ghost_by_peer)})
    send_map: dict[int, np.ndarray] = {}
    for peer_rank, want_dict in enumerate(all_wants):
        if peer_rank == rank:
            continue
        my_needed = want_dict.get(rank, [])
        if my_needed:
            send_map[peer_rank] = np.asarray([g2l[int(ge)] for ge in my_needed], dtype=np.int32)

    ghost_arr = np.asarray(ghost_list, dtype=np.int64)
    sf = StarForestComm(comm, send_map, recv_map, len(owned_g), len(ghost_arr), tag_base=tag_base)
    return ghost_arr, g2l, sf


def _compute_interior_boundary_split(
    n_owned: int, fi: np.ndarray, fj: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    has_off = np.zeros(n_owned, dtype=bool)
    m_i = (fi < n_owned) & (fj >= n_owned)
    m_j = (fj < n_owned) & (fi >= n_owned)
    has_off[fi[m_i]] = True
    has_off[fj[m_j]] = True
    return np.flatnonzero(~has_off).astype(np.int32), np.flatnonzero(has_off).astype(np.int32)


def decompose_ibm_mesh(
    mesh: Any,
    metrics_global: np.ndarray,
    part_ids: np.ndarray,
    rank: int,
    comm: Any,
    extra_needed_cells: np.ndarray | None = None,
) -> DistributedSubdomain:
    """Decompose an IBMMesh into an owned subdomain + 1-layer face/WM-reference ghost halo."""
    n_global = len(mesh.dx)
    owned_g = np.flatnonzero(part_ids == rank).astype(np.int64)
    owned_mask = part_ids == rank
    fi, fj, f_code, f_area = mesh.faces

    touch = owned_mask[fi] | owned_mask[fj]
    needed_g: set[int] = set()
    for a, b in zip(fi[touch].tolist(), fj[touch].tolist()):
        if not owned_mask[a]:
            needed_g.add(a)
        if not owned_mask[b]:
            needed_g.add(b)
    if extra_needed_cells is not None and len(extra_needed_cells):
        for g in np.asarray(extra_needed_cells, dtype=int).tolist():
            if not owned_mask[g]:
                needed_g.add(g)

    ghost_arr, g2l, sf = _build_sf_comm(comm, part_ids, rank, owned_g, needed_g, tag_base=810)
    local_g = np.concatenate([owned_g, ghost_arr])
    n_owned = len(owned_g)
    n_total = len(local_g)

    l_fi = np.asarray([g2l[int(x)] for x in fi[touch]], dtype=np.int32)
    l_fj = np.asarray([g2l[int(x)] for x in fj[touch]], dtype=np.int32)
    l_fc = f_code[touch]
    l_fa = f_area[touch]
    l_fdir = ((l_fc // 2) + 1) * (2 * (l_fc % 2) - 1)
    l_metrics = metrics_global[touch]

    boundary_local: list[tuple[np.ndarray, np.ndarray]] = []
    for ids_g, areas_g in mesh.boundary:
        keep = owned_mask[ids_g]
        l_ids = np.asarray([g2l[int(x)] for x in ids_g[keep]], dtype=np.int32)
        boundary_local.append((l_ids, areas_g[keep]))

    int_idx, bnd_idx = _compute_interior_boundary_split(n_owned, l_fi, l_fj)
    active_raw = np.zeros(n_total, dtype=bool)
    active_raw[:n_owned] = True

    return DistributedSubdomain(
        rank=rank,
        size=int(comm.Get_size()),
        n_owned=n_owned,
        n_ghost=len(ghost_arr),
        n_total=n_total,
        local_global_ids=local_g,
        ghost_global_ids=ghost_arr,
        global_to_local=g2l,
        interior_local_idx=int_idx,
        boundary_local_idx=bnd_idx,
        sf_comm=sf,
        faces=(l_fi, l_fj, l_fc, l_fa),
        face_dir_signed=l_fdir.astype(np.int32),
        metrics=l_metrics,
        boundary=boundary_local,
        active_raw_mask=active_raw,
    )


def decompose_cutcell_mesh(
    mesh: Any,
    metrics_global: np.ndarray,
    boundary_global: list[tuple[np.ndarray, np.ndarray]],
    part_ids: np.ndarray,
    rank: int,
    comm: Any,
) -> DistributedSubdomain:
    """Decompose a CutCellMesh with a 2-layer Delta-SRD / face / facet-sampler ghost halo."""
    n_global = len(mesh.dx)
    owned_g = np.flatnonzero(part_ids == rank).astype(np.int64)
    owned_set = set(owned_g.tolist())

    M = mesh.graph.M.tocsr()
    MT = M.T.tocsr()

    # Exact Delta-SRD dependency closure:
    # q_eval_set = owned | M^T neighbors of owned
    # raw_eval_set = q_eval_set | M neighbors of q_eval_set
    # state_need_set = raw_eval_set | face neighbors + facet samplers of raw_eval_set
    q_eval_set = set(owned_set)
    for c in owned_set:
        q_eval_set.update(MT.indices[MT.indptr[c] : MT.indptr[c + 1]].tolist())

    raw_eval_set = set(q_eval_set)
    for c in q_eval_set:
        raw_eval_set.update(M.indices[M.indptr[c] : M.indptr[c + 1]].tolist())

    fi, fj, f_code, f_area = mesh.faces
    raw_mask_g = np.zeros(n_global, dtype=bool)
    raw_mask_g[list(raw_eval_set)] = True

    state_need_set = set(raw_eval_set)
    face_touch = raw_mask_g[fi] | raw_mask_g[fj]
    for a, b in zip(fi[face_touch].tolist(), fj[face_touch].tolist()):
        state_need_set.add(a)
        state_need_set.add(b)
    if len(mesh.facet_cell):
        f_wet = raw_mask_g[mesh.facet_cell]
        for sc in mesh.facet_exchange[f_wet].tolist():
            state_need_set.add(sc)

    needed_ghost_g = state_need_set - owned_set
    ghost_arr, g2l, sf = _build_sf_comm(comm, part_ids, rank, owned_g, needed_ghost_g, tag_base=830)
    local_g = np.concatenate([owned_g, ghost_arr])
    n_owned = len(owned_g)
    n_total = len(local_g)

    # Localize faces where at least one endpoint is in raw_eval_set (both endpoints guaranteed in local_g!)
    l_fi = np.asarray([g2l[int(x)] for x in fi[face_touch]], dtype=np.int32)
    l_fj = np.asarray([g2l[int(x)] for x in fj[face_touch]], dtype=np.int32)
    l_fc = f_code[face_touch]
    l_fa = f_area[face_touch]
    l_fdir = ((l_fc // 2) + 1) * (2 * (l_fc % 2) - 1)
    l_metrics = metrics_global[face_touch]

    boundary_local: list[tuple[np.ndarray, np.ndarray]] = []
    for ids_g, areas_g in boundary_global:
        keep = raw_mask_g[ids_g]
        l_ids = np.asarray([g2l[int(x)] for x in ids_g[keep]], dtype=np.int32)
        boundary_local.append((l_ids, areas_g[keep]))

    active_raw = raw_mask_g[local_g]
    int_idx, bnd_idx = _compute_interior_boundary_split(n_owned, l_fi, l_fj)

    # Localize SRD graph M and M^T onto [0..n_total) preserving exact global V_hat and N
    rows_m, cols_m = [], []
    for c_l, c_g in enumerate(local_g.tolist()):
        if c_g in q_eval_set:
            for nb_g in M.indices[M.indptr[c_g] : M.indptr[c_g + 1]].tolist():
                if nb_g in g2l:
                    rows_m.append(c_l)
                    cols_m.append(g2l[nb_g])
    M_loc = csr_matrix((np.ones(len(rows_m)), (rows_m, cols_m)), shape=(n_total, n_total))

    rows_mt, cols_mt = [], []
    for c_l in range(n_owned):
        c_g = int(local_g[c_l])
        for nb_g in MT.indices[MT.indptr[c_g] : MT.indptr[c_g + 1]].tolist():
            if nb_g in g2l:
                rows_mt.append(c_l)
                cols_mt.append(g2l[nb_g])
    MT_loc = csr_matrix((np.ones(len(rows_mt)), (rows_mt, cols_mt)), shape=(n_owned, n_total))

    return DistributedSubdomain(
        rank=rank,
        size=int(comm.Get_size()),
        n_owned=n_owned,
        n_ghost=len(ghost_arr),
        n_total=n_total,
        local_global_ids=local_g,
        ghost_global_ids=ghost_arr,
        global_to_local=g2l,
        interior_local_idx=int_idx,
        boundary_local_idx=bnd_idx,
        sf_comm=sf,
        faces=(l_fi, l_fj, l_fc, l_fa),
        face_dir_signed=l_fdir.astype(np.int32),
        metrics=l_metrics,
        boundary=boundary_local,
        active_raw_mask=active_raw,
        srd_M_local=M_loc,
        srd_MT_local=MT_loc,
        srd_weights=mesh.graph.weights[local_g],
        srd_N=mesh.graph.N[owned_g],
        srd_V_hat=mesh.graph.V_hat[local_g],
    )
