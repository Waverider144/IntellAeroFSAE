"""Distributed MPI Overset assembly, MLS interpolation, W/W^T exchange, and flux correction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..overset.assembly import ACTIVE, HOLE, RECEPTOR, OversetAssembly, OversetZone
from ..overset.interpolation import _mls_weights_and_grad
from .comm import get_mpi_comm


@dataclass
class LocalOversetSlice:
    """Rank-local slice of a single overset zone."""

    zone_id: int
    centers: np.ndarray  # (n_local, 3)
    dx: np.ndarray  # (n_local,)
    iblank: np.ndarray  # (n_local,) int32 in {HOLE, ACTIVE, RECEPTOR}
    donor_zone: np.ndarray  # (n_local,) int32; >=0 for RECEPTOR cells


@dataclass
class _DonorPackEntry:
    """Donor-side persistent interpolation descriptor for receptors owned by a peer rank."""

    target_rank: int
    donor_zone: int
    donor_local_cells: np.ndarray  # (M, K) int32
    weights: np.ndarray  # (M, K) float64
    dweights_dxr: np.ndarray  # (M, K, 3) float64


@dataclass
class _ReceptorRecvEntry:
    """Receptor-side persistent receive descriptor from a donor rank."""

    source_rank: int
    receptor_zone: int
    receptor_local_cells: np.ndarray  # (M,) int32


def _aabb_contains_padded(
    lo: np.ndarray, hi: np.ndarray, pts: np.ndarray, pad: float
) -> np.ndarray:
    return ((pts >= (lo - pad)[None, :]) & (pts <= (hi + pad)[None, :])).all(axis=1)


class DistributedOversetExchange:
    """MPI-distributed overset assembly, MLS W/W^T operators, and global flux conservation."""

    def __init__(
        self,
        local_slices: list[LocalOversetSlice],
        comm: Any = None,
        *,
        k_stencil: int = 16,
        tag_base: int = 1200,
    ) -> None:
        self.comm = get_mpi_comm() if comm is None else comm
        self.rank = int(self.comm.Get_rank())
        self.size = int(self.comm.Get_size())
        self.k_stencil = max(4, int(k_stencil))
        self.tag_base = int(tag_base)
        self.slices: dict[int, LocalOversetSlice] = {s.zone_id: s for s in local_slices}

        # Discover all zone IDs across ranks
        local_zids = sorted(self.slices.keys())
        if self.size > 1:
            all_zids = self.comm.allgather(local_zids)
            self.zone_ids = sorted({zid for zlist in all_zids for zid in zlist})
        else:
            self.zone_ids = local_zids

        self._donor_packs_by_peer: dict[int, list[_DonorPackEntry]] = {}
        self._recv_entries_by_peer: dict[int, list[_ReceptorRecvEntry]] = {}
        self.orphan_count: int = 0
        self.local_orphan_count: int = 0
        self._assemble_exchange()

    def _assemble_exchange(self) -> None:
        # 1. Build local active cKDTrees & tight AABBs per zone, then allgather AABBs
        local_trees: dict[int, tuple[np.ndarray, cKDTree, float] | None] = {}
        local_aabbs: dict[int, tuple[np.ndarray, np.ndarray, float] | None] = {}
        for zid in self.zone_ids:
            sl = self.slices.get(zid)
            if sl is None or len(sl.centers) == 0:
                local_trees[zid] = None
                local_aabbs[zid] = None
                continue
            act = np.flatnonzero(sl.iblank == ACTIVE).astype(np.int32)
            if len(act) == 0:
                local_trees[zid] = None
                local_aabbs[zid] = None
                continue
            pts = np.asarray(sl.centers[act], dtype=float)
            h_max = float(np.max(sl.dx[act]))
            local_trees[zid] = (act, cKDTree(pts), h_max)
            local_aabbs[zid] = (pts.min(0), pts.max(0), h_max)

        if self.size > 1:
            all_aabbs = self.comm.allgather(local_aabbs)
        else:
            all_aabbs = [local_aabbs]

        # 2. Collect local receptors and determine candidate donor ranks via OBB overlap
        local_recs: list[tuple[int, int, int, np.ndarray]] = []  # (zid, cell_idx, dz, coord)
        probe_out: list[list[tuple[int, int, int]]] = [[] for _ in range(self.size)]
        probe_coords: list[list[np.ndarray]] = [[] for _ in range(self.size)]

        for zid in self.zone_ids:
            sl = self.slices.get(zid)
            if sl is None or len(sl.centers) == 0:
                continue
            recs = np.flatnonzero(sl.iblank == RECEPTOR)
            for c in recs.tolist():
                dz = int(sl.donor_zone[c])
                if dz < 0:
                    continue
                req_idx = len(local_recs)
                pt = np.asarray(sl.centers[c], dtype=float)
                local_recs.append((zid, c, dz, pt))
                cands: list[int] = []
                ranks_with_active: list[int] = []
                for dr in range(self.size):
                    box = all_aabbs[dr].get(dz)
                    if box is None:
                        continue
                    ranks_with_active.append(dr)
                    lo, hi, hmax = box
                    pad = max(6.0 * hmax, 4.0 * float(sl.dx[c]))
                    if bool(_aabb_contains_padded(lo, hi, pt[None, :], pad)[0]):
                        cands.append(dr)
                if not cands:
                    cands = ranks_with_active
                for dr in cands:
                    probe_out[dr].append((req_idx, dz, len(probe_coords[dr])))
                    probe_coords[dr].append(pt)

        # 3. Distance probe across candidate donor ranks -> pick unique closest donor rank per receptor
        if self.size > 1:
            req_meta_all = self.comm.alltoall(
                [(probe_out[r], np.asarray(probe_coords[r], dtype=float) if probe_coords[r] else np.empty((0, 3), dtype=float)) for r in range(self.size)]
            )
        else:
            req_meta_all = [(probe_out[0], np.asarray(probe_coords[0], dtype=float) if probe_coords[0] else np.empty((0, 3), dtype=float))]

        probe_replies: list[list[tuple[int, float]]] = [[] for _ in range(self.size)]
        for src_r, (meta_list, pts_arr) in enumerate(req_meta_all):
            if not meta_list:
                continue
            by_dz: dict[int, list[tuple[int, int]]] = {}
            for req_idx, dz, row in meta_list:
                by_dz.setdefault(dz, []).append((req_idx, row))
            for dz, items in by_dz.items():
                tree_info = local_trees.get(dz)
                if tree_info is None:
                    continue
                act_ids, tree, _ = tree_info
                rows = np.asarray([row for _, row in items], dtype=int)
                dists, _ = tree.query(pts_arr[rows], k=1)
                dists = np.atleast_1d(dists)
                for (req_idx, _), dist in zip(items, dists.tolist()):
                    probe_replies[src_r].append((req_idx, float(dist)))

        if self.size > 1:
            got_replies = self.comm.alltoall(probe_replies)
        else:
            got_replies = probe_replies

        best_donor_rank = [-1] * len(local_recs)
        best_dist = [np.inf] * len(local_recs)
        for dr, rep_list in enumerate(got_replies):
            for req_idx, dist in rep_list:
                if dist < best_dist[req_idx]:
                    best_dist[req_idx] = dist
                    best_donor_rank[req_idx] = dr

        self.local_orphan_count = sum(1 for dr in best_donor_rank if dr < 0)
        if self.size > 1:
            from mpi4py import MPI  # type: ignore

            self.orphan_count = int(self.comm.allreduce(self.local_orphan_count, op=MPI.SUM))
        else:
            self.orphan_count = self.local_orphan_count

        # 4. Route confirmed receptors to their single winning donor rank (preserving exact ordering)
        assign_by_peer: dict[int, list[tuple[int, int, int, np.ndarray]]] = {}
        for req_idx, (zid, cell_idx, dz, pt) in enumerate(local_recs):
            dr = best_donor_rank[req_idx]
            if dr < 0:
                continue
            assign_by_peer.setdefault(dr, []).append((zid, cell_idx, dz, pt))

        recv_entries: dict[int, list[_ReceptorRecvEntry]] = {}
        to_donor_payload: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in range(self.size)]
        for dr, items in sorted(assign_by_peer.items()):
            by_zid: dict[int, list[int]] = {}
            for zid, cell_idx, dz, pt in items:
                by_zid.setdefault(zid, []).append(cell_idx)
                to_donor_payload[dr].append((zid, dz, pt))
            # Flatten order: same order as items appended to to_donor_payload[dr], grouped or sequential
            # Keep sequential slice mapping per zid so unpack is exact O(N)
            # Re-pack in exact sorted (zid) grouped order so donor replies align cleanly
            to_donor_payload[dr] = []
            recv_entries[dr] = []
            for zid in sorted(by_zid):
                cells_z = np.asarray(by_zid[zid], dtype=np.int32)
                recv_entries[dr].append(
                    _ReceptorRecvEntry(source_rank=dr, receptor_zone=zid, receptor_local_cells=cells_z)
                )
            # Emit requests sorted by (zid, cell_idx) matching recv_entries
            grouped_by_z: dict[int, list[tuple[int, np.ndarray]]] = {}
            for zid, cell_idx, dz, pt in items:
                grouped_by_z.setdefault(zid, []).append((dz, pt))
            for zid in sorted(grouped_by_z):
                for dz, pt in grouped_by_z[zid]:
                    to_donor_payload[dr].append((zid, dz, pt))

        if self.size > 1:
            donor_requests = self.comm.alltoall(to_donor_payload)
        else:
            donor_requests = to_donor_payload

        # 5. Each donor rank builds MLS stencils & weights on its local active cells
        donor_packs: dict[int, list[_DonorPackEntry]] = {}
        for rec_rank, req_list in enumerate(donor_requests):
            if not req_list:
                continue
            # Build one contiguous pack per donor rank preserving exact request sequence
            # (or split by dz while storing global order; simplest: keep exact sequence via combined array)
            k_max = self.k_stencil
            m_req = len(req_list)
            d_cells = np.zeros((m_req, k_max), dtype=np.int32)
            w_arr = np.zeros((m_req, k_max), dtype=float)
            dw_arr = np.zeros((m_req, k_max, 3), dtype=float)
            by_dz_rows: dict[int, list[tuple[int, np.ndarray]]] = {}
            for row_idx, (_zid, dz, pt) in enumerate(req_list):
                by_dz_rows.setdefault(dz, []).append((row_idx, pt))

            # Track dz per pack entry by keeping a single _DonorPackEntry per donor zone if contiguous,
            # or since order matches req_list (contiguous per receptor zid, arbitrary dz), store local_cells per dz separately?
            # Note: all active cells live in slices[dz]. To index slices[dz] cleanly in forward_exchange,
            # store (dz_of_row, local_cell) or group by dz on donor side and re-order by row_idx!
            row_dz = np.empty(m_req, dtype=np.int32)
            for dz, dz_items in by_dz_rows.items():
                act_ids, tree, _ = local_trees[dz]  # type: ignore[misc]
                sl_d = self.slices[dz]
                pts_q = np.asarray([p for _, p in dz_items], dtype=float)
                k_use = min(k_max, len(act_ids))
                _, nn = tree.query(pts_q, k=k_use)
                if k_use == 1:
                    nn = nn[:, None]
                for local_i, (row_idx, pt) in enumerate(dz_items):
                    d_loc = act_ids[nn[local_i]]
                    pts_d = sl_d.centers[d_loc]
                    h_d = float(np.mean(sl_d.dx[d_loc]))
                    w, dw = _mls_weights_and_grad(pt, pts_d, h_d)
                    row_dz[row_idx] = dz
                    d_cells[row_idx, :k_use] = d_loc
                    w_arr[row_idx, :k_use] = w
                    dw_arr[row_idx, :k_use, :] = dw
                    if k_use < k_max:
                        d_cells[row_idx, k_use:] = d_loc[0]

            # Store one pack per unique (rec_rank, dz) with row indices so send buffer stays aligned with req_list
            packs_for_peer: list[_DonorPackEntry] = []
            # To keep forward/adjoint exact and fast without storing row_idx separately:
            # encode a single combined pack with zone offsets if multiple dz, OR one pack containing row indices.
            # Adding row indices on _DonorPackEntry is cleanest:
            packs_for_peer.append(
                _DonorPackEntry(
                    target_rank=rec_rank,
                    donor_zone=-1,  # multi-zone via _donor_zone_per_row
                    donor_local_cells=d_cells,
                    weights=w_arr,
                    dweights_dxr=dw_arr,
                )
            )
            donor_packs[rec_rank] = packs_for_peer
            self._row_dz_by_peer[rec_rank] = row_dz

        self._donor_packs_by_peer = donor_packs
        self._recv_entries_by_peer = recv_entries

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

    # Initialized in __new__ so _assemble_exchange can populate it cleanly
    def __new__(cls, *args: Any, **kwargs: Any) -> "DistributedOversetExchange":
        obj = super().__new__(cls)
        obj._row_dz_by_peer = {}
        return obj

    def forward_exchange(
        self, q_by_zone: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]:
        """Compute W q across MPI ranks (non-blocking Isend/Irecv) and write into receptors."""
        if not q_by_zone:
            return {}
        sample = next(iter(q_by_zone.values()))
        is_1d = sample.ndim == 1
        n_comp = 1 if is_1d else int(sample.shape[1])

        out_by_zone = {
            zid: np.array(arr, dtype=float, copy=True).reshape(len(arr), n_comp)
            for zid, arr in q_by_zone.items()
        }

        # Prepare send buffers on donor side
        send_bufs: dict[int, np.ndarray] = {}
        for target_r, packs in self._donor_packs_by_peer.items():
            pack = packs[0]
            row_dz = self._row_dz_by_peer[target_r]
            m_req = len(row_dz)
            buf = np.zeros((m_req, n_comp), dtype=float)
            for dz in np.unique(row_dz).tolist():
                mask = row_dz == dz
                qd = np.asarray(q_by_zone[dz], dtype=float).reshape(-1, n_comp)
                d_loc = pack.donor_local_cells[mask]
                w = pack.weights[mask]
                buf[mask] = np.einsum("mk,mkc->mc", w, qd[d_loc])
            send_bufs[target_r] = np.ascontiguousarray(buf, dtype=np.float64)

        recv_bufs: dict[int, np.ndarray] = {}
        if self.size == 1:
            if 0 in send_bufs:
                recv_bufs[0] = send_bufs[0]
        else:
            reqs = []
            for src_r, entries in self._recv_entries_by_peer.items():
                total_r = sum(len(e.receptor_local_cells) for e in entries)
                if src_r == self.rank:
                    continue
                rbuf = np.empty((total_r, n_comp), dtype=np.float64)
                recv_bufs[src_r] = rbuf
                reqs.append(self.comm.Irecv(rbuf, source=src_r, tag=self.tag_base + src_r))
            for dst_r, sbuf in send_bufs.items():
                if dst_r == self.rank:
                    recv_bufs[dst_r] = sbuf
                    continue
                reqs.append(self.comm.Isend(sbuf, dest=dst_r, tag=self.tag_base + self.rank))
            if reqs:
                from mpi4py import MPI  # type: ignore

                MPI.Request.Waitall(reqs)

        for src_r, entries in self._recv_entries_by_peer.items():
            rbuf = recv_bufs[src_r]
            offset = 0
            for e in entries:
                cnt = len(e.receptor_local_cells)
                out_by_zone[e.receptor_zone][e.receptor_local_cells] = rbuf[offset : offset + cnt]
                offset += cnt

        # Zero out HOLE cells only on receptors? Preserve ACTIVE cells as-is, reshape back
        return {
            zid: (arr[:, 0] if is_1d else arr) for zid, arr in out_by_zone.items()
        }

    def receptor_only_w(
        self, q_by_zone: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]:
        """Compute pure linear operator W q (zero on non-receptor cells) matching OversetWeights.W."""
        exchanged = self.forward_exchange(q_by_zone)
        out: dict[int, np.ndarray] = {}
        for zid, arr in exchanged.items():
            sl = self.slices[zid]
            res = np.zeros_like(arr, dtype=float)
            rec = sl.iblank == RECEPTOR
            res[rec] = arr[rec]
            out[zid] = res
        return out

    def adjoint_exchange_wt(
        self, psi_by_zone: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]:
        """Exact discrete transpose W^T psi across MPI ranks via reverse scatter-add."""
        if not psi_by_zone:
            return {}
        sample = next(iter(psi_by_zone.values()))
        is_1d = sample.ndim == 1
        n_comp = 1 if is_1d else int(sample.shape[1])

        out_by_zone = {
            zid: np.zeros((len(arr), n_comp), dtype=np.float64)
            for zid, arr in psi_by_zone.items()
        }

        # Receptor side packs psi[receptor_cells] to send back to donor rank
        send_bufs: dict[int, np.ndarray] = {}
        for dst_donor_r, entries in self._recv_entries_by_peer.items():
            parts = [
                np.asarray(psi_by_zone[e.receptor_zone], dtype=np.float64).reshape(-1, n_comp)[
                    e.receptor_local_cells
                ]
                for e in entries
            ]
            send_bufs[dst_donor_r] = np.ascontiguousarray(
                np.vstack(parts) if parts else np.empty((0, n_comp), dtype=np.float64)
            )

        recv_bufs: dict[int, np.ndarray] = {}
        if self.size == 1:
            if 0 in send_bufs:
                recv_bufs[0] = send_bufs[0]
        else:
            reqs = []
            for peer_rec_r, row_dz in self._row_dz_by_peer.items():
                if peer_rec_r == self.rank:
                    continue
                rbuf = np.empty((len(row_dz), n_comp), dtype=np.float64)
                recv_bufs[peer_rec_r] = rbuf
                reqs.append(self.comm.Irecv(rbuf, source=peer_rec_r, tag=self.tag_base + 500 + peer_rec_r))
            for dst_donor_r, sbuf in send_bufs.items():
                if dst_donor_r == self.rank:
                    recv_bufs[dst_donor_r] = sbuf
                    continue
                reqs.append(self.comm.Isend(sbuf, dest=dst_donor_r, tag=self.tag_base + 500 + self.rank))
            if reqs:
                from mpi4py import MPI  # type: ignore

                MPI.Request.Waitall(reqs)

        # Donor side scatter-adds w_{m,k} * psi_m into owned active cells
        for peer_rec_r, packs in self._donor_packs_by_peer.items():
            pack = packs[0]
            row_dz = self._row_dz_by_peer[peer_rec_r]
            psi_r = recv_bufs[peer_rec_r]
            for dz in np.unique(row_dz).tolist():
                mask = row_dz == dz
                d_loc = pack.donor_local_cells[mask]  # (M_dz, K)
                w = pack.weights[mask]  # (M_dz, K)
                contrib = w[:, :, None] * psi_r[mask][:, None, :]  # (M_dz, K, C)
                np.add.at(out_by_zone[dz], d_loc.ravel(), contrib.reshape(-1, n_comp))

        return {
            zid: (arr[:, 0] if is_1d else arr) for zid, arr in out_by_zone.items()
        }

    def apply_global_fringe_flux_correction(
        self,
        u_fringe_local: np.ndarray,
        normals_local: np.ndarray,
        areas_local: np.ndarray,
    ) -> np.ndarray:
        """Global Tang (2003) / Chandar & Sitaraman (2022) mass-flux conservation correction."""
        u = np.asarray(u_fringe_local, dtype=np.float64).copy()
        n = np.asarray(normals_local, dtype=np.float64)
        a = np.asarray(areas_local, dtype=np.float64)
        loc_qa = float(np.sum((u * n).sum(1) * a)) if len(u) else 0.0
        loc_a = float(np.sum(a)) if len(a) else 0.0
        if self.size > 1:
            from mpi4py import MPI  # type: ignore

            tot = self.comm.allreduce(np.array([loc_qa, loc_a], dtype=np.float64), op=MPI.SUM)
            tot_qa, tot_a = float(tot[0]), float(tot[1])
        else:
            tot_qa, tot_a = loc_qa, loc_a
        if tot_a > 1e-30:
            q_err = tot_qa / tot_a
            if len(u):
                u -= q_err * n
        return u


def distribute_overset_zones(
    zones: list[OversetZone],
    assembly: OversetAssembly,
    comm: Any = None,
    *,
    k_stencil: int = 16,
) -> tuple[DistributedOversetExchange, list[np.ndarray]]:
    """Convenience helper splitting OversetZone list across MPI ranks by zone-local SFC."""
    from .partition import weighted_sfc_partition

    comm_obj = get_mpi_comm() if comm is None else comm
    rank = int(comm_obj.Get_rank())
    size = int(comm_obj.Get_size())

    local_slices: list[LocalOversetSlice] = []
    global_ids_by_zone: list[np.ndarray] = []
    for zi, z in enumerate(zones):
        part = weighted_sfc_partition(z.centers, size)
        owned_g = np.flatnonzero(part.part_ids == rank).astype(np.int64)
        global_ids_by_zone.append(owned_g)
        local_slices.append(
            LocalOversetSlice(
                zone_id=zi,
                centers=z.centers[owned_g],
                dx=z.dx[owned_g],
                iblank=assembly.iblank[zi][owned_g],
                donor_zone=assembly.donor_zone[zi][owned_g],
            )
        )
    ex = DistributedOversetExchange(local_slices, comm_obj, k_stencil=k_stencil)
    return ex, global_ids_by_zone
