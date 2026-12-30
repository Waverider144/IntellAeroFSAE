"""Implicit Hole Cutting (IHC) with wall-distance priority and fringe safety."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.sdf_field import SignedDistanceField

HOLE = 0
ACTIVE = 1
RECEPTOR = 2


@dataclass
class OversetZone:
    """Single overset mesh zone (background octree or body-fitted near-body grid)."""

    name: str
    centers: np.ndarray
    volumes: np.ndarray
    dx: np.ndarray
    faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    metrics: np.ndarray
    boundary: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    wall_faces: dict[str, np.ndarray] | None = None
    outer_boundary_cells: np.ndarray | None = None
    wall_distance: np.ndarray | None = None
    solid_mask: np.ndarray | None = None
    covered_mask: np.ndarray | None = None
    priority: int = 0
    origin: np.ndarray | None = None
    bbox: tuple[np.ndarray, np.ndarray] | None = None
    strand_meta: dict[str, Any] | None = None
    srd_graph: Any | None = None
    cutcell_wall: dict[str, np.ndarray] | None = None

    @property
    def n_cells(self) -> int:
        return int(len(self.centers))

    def domain_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.bbox is not None:
            return self.bbox
        pad = 0.55 * self.dx[:, None]
        return (self.centers - pad).min(0), (self.centers + pad).max(0)


@dataclass
class OversetAssembly:
    """Result of Implicit Hole Cutting (IHC) across all overset zones."""

    iblank: list[np.ndarray]
    donor_zone: list[np.ndarray]
    orphan_count: int
    zone_stats: list[dict[str, int]]


def _zone_adjacency(zone: OversetZone) -> list[list[int]]:
    n = zone.n_cells
    adj: list[list[int]] = [[] for _ in range(n)]
    fi, fj, _, _ = zone.faces
    for u, v in zip(fi.tolist(), fj.tolist()):
        adj[u].append(v)
        adj[v].append(u)
    return adj


def assemble_overset(
    zones: list[OversetZone],
    *,
    solid_sdfs: list[SignedDistanceField] | None = None,
    double_fringe: bool = True,
) -> OversetAssembly:
    """Run Implicit Hole Cutting (IHC) with wall-distance priority and double fringe."""
    if not zones:
        raise ValueError("assemble_overset requires at least one OversetZone")

    n_zones = len(zones)
    trees = [cKDTree(z.centers) for z in zones]
    bounds = [z.domain_bounds() for z in zones]
    h_char = [
        np.asarray(z.dx, dtype=float)
        if z.srd_graph is not None
        else np.cbrt(np.maximum(z.volumes, 1e-30))
        for z in zones
    ]
    wdist = [
        np.asarray(z.wall_distance, dtype=float)
        if z.wall_distance is not None
        else np.full(z.n_cells, 1e9, dtype=float)
        for z in zones
    ]

    # 1. Identify cells strictly inside solid geometry as HOLE
    solid_hole = [
        np.asarray(z.solid_mask, dtype=bool).copy()
        if z.solid_mask is not None
        else np.zeros(z.n_cells, dtype=bool)
        for z in zones
    ]
    if solid_sdfs:
        for zi, z in enumerate(zones):
            for sdf in solid_sdfs:
                q = sdf.query(z.centers)
                solid_hole[zi] |= q["phi"] < -0.15 * z.dx

    # 2. Compute cell quality scores (lower is preferred: wall proximity + finer spacing)
    scores: list[np.ndarray] = []
    for zi, z in enumerate(zones):
        scores.append(h_char[zi] + 0.05 * np.minimum(wdist[zi], 10.0) - 1e-9 * z.priority)

    iblank = [np.full(z.n_cells, ACTIVE, dtype=np.int32) for z in zones]
    donor_zone = [np.full(z.n_cells, -1, dtype=np.int32) for z in zones]

    for zi in range(n_zones):
        iblank[zi][solid_hole[zi]] = HOLE

    # Mark mandatory outer-boundary receptors on foreground zones
    mandatory_receptor = [np.zeros(z.n_cells, dtype=bool) for z in zones]
    for zi, z in enumerate(zones):
        if z.outer_boundary_cells is not None and len(z.outer_boundary_cells):
            idx = np.asarray(z.outer_boundary_cells, dtype=int)
            idx = idx[~solid_hole[zi][idx]]
            mandatory_receptor[zi][idx] = True
            iblank[zi][idx] = RECEPTOR

    # 3. Implicit Hole Cutting: yield covered cells to higher-resolution overlapping zones
    for zi, z in enumerate(zones):
        pts = z.centers
        best_z = np.full(z.n_cells, zi, dtype=np.int32)
        best_score = scores[zi].copy()
        for zj in range(n_zones):
            if zj == zi:
                continue
            lo_j, hi_j = bounds[zj]
            in_bb = np.all((pts >= lo_j) & (pts <= hi_j), axis=1) & (~solid_hole[zi])
            if not np.any(in_bb):
                continue
            cand_cells = np.flatnonzero(in_bb)
            dist_j, nn_j = trees[zj].query(pts[cand_cells])
            valid_j = (~solid_hole[zj][nn_j]) & (~mandatory_receptor[zj][nn_j])
            within_radius: Any = 1.65 * h_char[zj][nn_j]
            if zones[zj].priority > z.priority and z.srd_graph is not None:
                within_radius = np.maximum(within_radius, 0.65 * h_char[zi][cand_cells])
            within_j = valid_j & (dist_j <= within_radius)
            take = within_j & (scores[zj][nn_j] < best_score[cand_cells])
            if np.any(take):
                c_take = cand_cells[take]
                best_z[c_take] = zj
                best_score[c_take] = scores[zj][nn_j[take]]

        if z.covered_mask is not None:
            cov = np.asarray(z.covered_mask, dtype=bool) & (~solid_hole[zi]) & (best_z == zi)
            if np.any(cov):
                c_cov = np.flatnonzero(cov)
                best_cov_d = np.full(len(c_cov), np.inf, dtype=float)
                for zj in range(n_zones):
                    if zj == zi or zones[zj].priority <= z.priority:
                        continue
                    elig = np.flatnonzero((~solid_hole[zj]) & (~mandatory_receptor[zj]))
                    if not len(elig):
                        continue
                    el_tree = (
                        trees[zj]
                        if len(elig) == zones[zj].n_cells
                        else cKDTree(zones[zj].centers[elig])
                    )
                    dist_j, _ = el_tree.query(pts[c_cov])
                    better = dist_j < best_cov_d
                    if np.any(better):
                        best_cov_d[better] = dist_j[better]
                        best_z[c_cov[better]] = zj

        yield_mask = (best_z != zi) & (~solid_hole[zi])
        iblank[zi][yield_mask] = HOLE
        donor_zone[zi][yield_mask] = best_z[yield_mask]

    # Resolve donor_zone for mandatory outer boundary receptors of each zone
    for zi, z in enumerate(zones):
        if not np.any(mandatory_receptor[zi]):
            continue
        r_idx = np.flatnonzero(mandatory_receptor[zi])
        pts = z.centers[r_idx]
        best_dj = np.full(len(r_idx), -1, dtype=np.int32)
        best_dval = np.full(len(r_idx), np.inf, dtype=float)
        for zj in range(n_zones):
            if zj == zi:
                continue
            lo_j, hi_j = bounds[zj]
            in_bb = np.all((pts >= lo_j) & (pts <= hi_j), axis=1)
            if not np.any(in_bb):
                continue
            sub = np.flatnonzero(in_bb)
            dist_j, nn_j = trees[zj].query(pts[sub])
            ok = iblank[zj][nn_j] == ACTIVE
            better = ok & (dist_j < best_dval[sub])
            if np.any(better):
                best_dj[sub[better]] = zj
                best_dval[sub[better]] = dist_j[better]
        iblank[zi][r_idx] = RECEPTOR
        donor_zone[zi][r_idx] = best_dj

    # 4. Fringe flooding around ACTIVE cells (Chan 2017 double-fringe for 2nd-order stencils)
    for zi, z in enumerate(zones):
        adj = _zone_adjacency(z)
        cur = iblank[zi]
        active_set = set(np.flatnonzero(cur == ACTIVE).tolist())
        # Layer 1 fringe: non-solid HOLE cells face-adjacent to an ACTIVE cell
        fringe1: set[int] = set()
        for c in active_set:
            for nb in adj[c]:
                if cur[nb] == HOLE and not solid_hole[zi][nb] and donor_zone[zi][nb] >= 0:
                    fringe1.add(nb)
        for nb in fringe1:
            cur[nb] = RECEPTOR

        if double_fringe:
            fringe2: set[int] = set()
            for c in fringe1:
                for nb in adj[c]:
                    if cur[nb] == HOLE and not solid_hole[zi][nb] and donor_zone[zi][nb] >= 0:
                        fringe2.add(nb)
            for nb in fringe2:
                cur[nb] = RECEPTOR

    # 5. Orphan check & fallback donor rescue
    orphan_count = 0
    active_trees: list[tuple[np.ndarray, cKDTree] | None] = []
    for zj in range(n_zones):
        act_ids = np.flatnonzero(iblank[zj] == ACTIVE)
        active_trees.append((act_ids, cKDTree(zones[zj].centers[act_ids])) if len(act_ids) else None)

    for zi, z in enumerate(zones):
        rec_ids = np.flatnonzero(iblank[zi] == RECEPTOR)
        for c in rec_ids:
            dz = int(donor_zone[zi][c])
            if dz >= 0 and active_trees[dz] is not None:
                continue
            # Try rescuing orphan from any overlapping zone with active cells
            best_z = -1
            best_d = np.inf
            for zj in range(n_zones):
                if zj == zi or active_trees[zj] is None:
                    continue
                lo_j, hi_j = bounds[zj]
                pt = z.centers[c]
                if np.all((pt >= lo_j) & (pt <= hi_j)):
                    d, _ = active_trees[zj][1].query(pt)
                    if d < best_d:
                        best_d = d
                        best_z = zj
            if best_z >= 0:
                donor_zone[zi][c] = best_z
            else:
                orphan_count += 1

    zone_stats: list[dict[str, int]] = []
    for zi in range(n_zones):
        zone_stats.append(
            {
                "active": int((iblank[zi] == ACTIVE).sum()),
                "receptor": int((iblank[zi] == RECEPTOR).sum()),
                "hole": int((iblank[zi] == HOLE).sum()),
            }
        )

    return OversetAssembly(
        iblank=iblank,
        donor_zone=donor_zone,
        orphan_count=orphan_count,
        zone_stats=zone_stats,
    )


def _build_cutcell_wall_dict(
    mesh: Any, exclude_wall_tags: Any = None
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Build cut-cell wall metadata and an optional solid-hole mask for excluded wall cells."""
    excl = {str(t) for t in exclude_wall_tags} if exclude_wall_tags else set()
    if not excl:
        return (
            {
                "wall_ids": np.flatnonzero(mesh.A_wall > 0),
                "A_wall": mesh.A_wall,
                "n_wall": mesh.n_wall,
                "facet_cell": mesh.facet_cell,
                "facet_area": mesh.facet_area,
                "facet_normal": mesh.facet_normal,
                "facet_distance": mesh.facet_distance,
                "facet_exchange": mesh.facet_exchange,
                "facet_center": mesh.facet_center,
                "facet_tag": mesh.facet_tag,
            },
            None,
        )
    keep_f = np.asarray([str(t) not in excl for t in mesh.facet_tag], dtype=bool)
    facet_cell = mesh.facet_cell[keep_f]
    excl_mask = np.zeros(len(mesh.dx), dtype=bool)
    if np.any(~keep_f):
        excl_mask[mesh.facet_cell[~keep_f]] = True
    if np.any(keep_f):
        excl_mask[facet_cell] = False
        uncovered = set(int(c) for c in facet_cell.tolist())
        wall_ids = np.asarray(
            [w for w in np.flatnonzero(mesh.A_wall > 0).tolist() if int(w) in uncovered],
            dtype=np.int32,
        )
    else:
        wall_ids = np.empty(0, dtype=np.int32)
    facet_tag = (
        mesh.facet_tag[keep_f]
        if isinstance(mesh.facet_tag, np.ndarray)
        else type(mesh.facet_tag)(t for t, k in zip(mesh.facet_tag, keep_f) if k)
    )
    wall_dict = {
        "wall_ids": wall_ids,
        "A_wall": mesh.A_wall,
        "n_wall": mesh.n_wall,
        "facet_cell": facet_cell,
        "facet_area": mesh.facet_area[keep_f],
        "facet_normal": mesh.facet_normal[keep_f],
        "facet_distance": mesh.facet_distance[keep_f],
        "facet_exchange": mesh.facet_exchange[keep_f],
        "facet_center": mesh.facet_center[keep_f],
        "facet_tag": facet_tag,
    }
    return wall_dict, (excl_mask if np.any(excl_mask) else None)


def cutcell_mesh_to_overset_zone(
    mesh: Any,
    *,
    name: str = "cutcell_bg",
    priority: int = 0,
    mixing_length_cap: float = 0.018,
    exclude_wall_tags: Any = None,
) -> OversetZone:
    """Wrap a multi-level CutCellMesh as a background OversetZone for hybrid Overset coupling."""
    fi, fj, f_idx, f_area = mesh.faces
    ax_k = f_idx // 2
    dir_axis = (ax_k + 1) * (2 * (f_idx % 2) - 1)
    d = 0.5 * (mesh.dx[fi] + mesh.dx[fj])
    if len(mesh.facet_center):
        distance = cKDTree(mesh.facet_center).query(mesh.centers)[0]
    else:
        distance = np.full(len(mesh.dx), 1.0, dtype=float)
    if abs(float(mesh.origin[2])) < 1e-12:
        distance = np.minimum(distance, np.maximum(mesh.centers[:, 2], 1e-6))
    lm = np.minimum(0.41 * distance, float(mixing_length_cap))
    metrics = np.column_stack([f_area, d, 0.5 * (lm[fi] + lm[fj])])

    boundary: list[tuple[np.ndarray, np.ndarray]] = []
    end = (mesh.centers + 0.5 * mesh.dx[:, None]).max(0)
    for face in range(6):
        axis = face // 2
        sign = 2 * (face % 2) - 1
        coord = mesh.centers[:, axis] + sign * 0.5 * mesh.dx
        bnd = mesh.origin if sign < 0 else end
        ids = np.flatnonzero(
            np.isclose(coord, bnd[axis], rtol=0, atol=1e-12) & (mesh.beta[:, face] > 0.0)
        )
        boundary.append((ids, mesh.beta[ids, face] * (mesh.dx[ids] ** 2)))

    lo = (mesh.centers - 0.5 * mesh.dx[:, None]).min(0)
    hi = end
    cutcell_wall, excl_mask = _build_cutcell_wall_dict(mesh, exclude_wall_tags)
    return OversetZone(
        name=name,
        centers=mesh.centers,
        volumes=np.where(mesh.alpha > 0.0, mesh.volume, mesh.dx**3),
        dx=mesh.dx,
        faces=(
            fi.astype(np.int32),
            fj.astype(np.int32),
            dir_axis.astype(np.int32),
            f_area.astype(float),
        ),
        metrics=metrics,
        boundary=boundary,
        wall_faces=None,
        outer_boundary_cells=None,
        wall_distance=distance,
        solid_mask=(mesh.alpha <= 0.0),
        covered_mask=excl_mask,
        priority=int(priority),
        origin=np.asarray(mesh.origin, dtype=float),
        bbox=(lo, hi),
        srd_graph=mesh.graph,
        cutcell_wall=cutcell_wall,
    )
