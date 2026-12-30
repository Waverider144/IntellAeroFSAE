"""Morton leaves, exact surface moments and conservative cut-face metrics.

All surfaces must fit in the root cube. Face order is -x,+x,-y,+y,-z,+z.
A_wall is the magnitude of the *integral* normal. Individual clipped
facets retain their true areas even if opposite sides share a cell.
"""

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from .. import compat
from .ingest import Surface, from_triangles


def _parity(point, t):
    direction = np.array([1.0, 0.371390676354, 0.52902847])
    a, b, c = t.transpose(1, 0, 2)
    e = b - a
    h = np.cross(direction, c - a)
    det = (e * h).sum(1)
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=det != 0)
    q = np.cross(point - a, e)
    u = ((point - a) * h).sum(1) * inv
    v = (direction * q).sum(1) * inv
    d = ((c - a) * q).sum(1) * inv
    hits = d[(u >= 0) & (v >= 0) & (u + v <= 1) & (d > 0)]
    return len(np.unique(hits.round(13))) % 2


def inside(points, t):
    """Absolute generalized winding number, with a fixed oblique ray at ties."""
    points = np.asarray(points, float)
    t = np.asarray(t, float)
    result = np.zeros(len(points), bool)
    ids = np.flatnonzero(((points >= t.min((0, 1))) & (points <= t.max((0, 1)))).all(1))
    batch = max(1, 100000 // len(t))
    for start in range(0, len(ids), batch):
        j = ids[start : start + batch]
        r = t[None] - points[j, None, None]
        lengths = np.linalg.norm(r, axis=-1, keepdims=True)
        r /= np.maximum(lengths, 1e-100)
        a, b, c = r.transpose(2, 0, 1, 3)
        num = (a * np.cross(b, c)).sum(2)
        den = 1 + (a * b + b * c + c * a).sum(2)
        w = abs(np.arctan2(num, den).sum(1)) / (2 * np.pi)
        result[j] = w > 0.5
        for i in j[abs(w - 0.5) < 1e-10]:
            result[i] = _parity(points[i], t)
    return result


def _inside_ray_grid(points, t, grid_n: int = 64):
    """2D (x, y) grid-binned +z ray parity test for watertight triangle meshes."""
    points = np.asarray(points, float)
    t = np.asarray(t, float)
    result = np.zeros(len(points), bool)
    if len(points) == 0 or len(t) == 0:
        return result

    t_min = t.min((0, 1))
    t_max = t.max((0, 1))
    ids = np.flatnonzero(((points >= t_min) & (points <= t_max)).all(1))
    if len(ids) == 0:
        return result

    span_x = max(float(t_max[0] - t_min[0]), 1e-12)
    span_y = max(float(t_max[1] - t_min[1]), 1e-12)
    scale = max(span_x, span_y, float(t_max[2] - t_min[2]), 1.0)
    jx = 1.13e-11 * scale
    jy = 1.79e-11 * scale

    a = t[:, 0]
    e1 = t[:, 1] - a
    e2 = t[:, 2] - a
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    valid = np.flatnonzero(np.abs(det) > 1e-24 * scale * scale)
    if len(valid) == 0:
        return result

    gn = max(int(grid_n), 4)
    dx = span_x / float(gn)
    dy = span_y / float(gn)
    x0, y0 = float(t_min[0]), float(t_min[1])
    pad_xy = 2e-11 * scale

    t_sub = t[valid]
    tri_lo_x = t_sub[:, :, 0].min(axis=1) - pad_xy
    tri_hi_x = t_sub[:, :, 0].max(axis=1) + pad_xy
    tri_lo_y = t_sub[:, :, 1].min(axis=1) - pad_xy
    tri_hi_y = t_sub[:, :, 1].max(axis=1) + pad_xy

    ix0 = np.clip(np.floor((tri_lo_x - x0) / dx).astype(np.int32), 0, gn - 1)
    ix1 = np.clip(np.floor((tri_hi_x - x0) / dx).astype(np.int32), 0, gn - 1)
    iy0 = np.clip(np.floor((tri_lo_y - y0) / dy).astype(np.int32), 0, gn - 1)
    iy1 = np.clip(np.floor((tri_hi_y - y0) / dy).astype(np.int32), 0, gn - 1)

    pts_sub = points[ids]
    p_ix = np.clip(np.floor((pts_sub[:, 0] + jx - x0) / dx).astype(np.int32), 0, gn - 1)
    p_iy = np.clip(np.floor((pts_sub[:, 1] + jy - y0) / dy).astype(np.int32), 0, gn - 1)
    p_cell = p_ix * gn + p_iy

    order = np.argsort(p_cell, kind="mergesort")
    sorted_cells = p_cell[order]
    uniq_cells, starts, counts = np.unique(sorted_cells, return_index=True, return_counts=True)
    need_cells = set(uniq_cells.tolist())

    cell_tris: dict[int, list[int]] = {int(c): [] for c in uniq_cells}
    for k_idx, tri_idx in enumerate(valid.tolist()):
        x_lo, x_hi = int(ix0[k_idx]), int(ix1[k_idx])
        y_lo, y_hi = int(iy0[k_idx]), int(iy1[k_idx])
        for gx in range(x_lo, x_hi + 1):
            base = gx * gn
            for gy in range(y_lo, y_hi + 1):
                c = base + gy
                if c in need_cells:
                    cell_tris[c].append(tri_idx)

    ax_v, ay_v, az_v = a[:, 0], a[:, 1], a[:, 2]
    e1x_v, e1y_v, e1z_v = e1[:, 0], e1[:, 1], e1[:, 2]
    e2x_v, e2y_v, e2z_v = e2[:, 0], e2[:, 1], e2[:, 2]
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]

    for c_id, st_idx, cnt in zip(uniq_cells.tolist(), starts.tolist(), counts.tolist()):
        t_list = cell_tris[c_id]
        if not t_list:
            continue
        tid = np.asarray(t_list, dtype=np.int32)
        p_pos = order[st_idx : st_idx + cnt]
        g_idx = ids[p_pos]

        atx = ax_v[tid][None, :]
        aty = ay_v[tid][None, :]
        atz = az_v[tid][None, :]
        e1x = e1x_v[tid][None, :]
        e1y = e1y_v[tid][None, :]
        e1z = e1z_v[tid][None, :]
        e2x = e2x_v[tid][None, :]
        e2y = e2y_v[tid][None, :]
        e2z = e2z_v[tid][None, :]
        idv = inv_det[tid][None, :]

        chunk = max(1, 200000 // max(len(tid), 1))
        for s in range(0, len(g_idx), chunk):
            sub_g = g_idx[s : s + chunk]
            px = points[sub_g, 0:1] + jx
            py = points[sub_g, 1:2] + jy
            pz = points[sub_g, 2:3]
            rx = px - atx
            ry = py - aty
            u = (rx * e2y - ry * e2x) * idv
            v = (e1x * ry - e1y * rx) * idv
            w = 1.0 - u - v
            z_hit = atz + u * e1z + v * e2z
            hits = (u >= 0.0) & (v >= 0.0) & (w >= 0.0) & (z_hit > pz)
            result[sub_g] = (hits.sum(axis=1) & 1) == 1

            near_b = (
                (u >= -1e-11)
                & (v >= -1e-11)
                & (w >= -1e-11)
                & (np.minimum(np.minimum(np.abs(u), np.abs(v)), np.abs(w)) < 1e-11)
                & (z_hit >= pz - 1e-11)
            )
            for row_i in np.flatnonzero(np.any(near_b, axis=1)):
                gi = int(sub_g[row_i])
                result[gi] = bool(_parity(points[gi], t))

    return result


def _clip(vertices, ids, anchor, source, axis, half, normal, tape=None):
    """Batched Sutherland-Hodgman split of convex, variable-length polygons."""
    start = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    prev = np.arange(len(ids)) - 1
    prev[start] = np.r_[start[1:], len(ids)] - 1
    d = vertices[:, axis] - (anchor[ids, axis] + half)
    # A coplanar polygon belongs to the cell on the fluid side.
    flat = np.maximum.reduceat(abs(d), start) == 0
    cross = ((d > 0) & (d[prev] < 0)) | ((d < 0) & (d[prev] > 0))
    k = np.flatnonzero(cross)
    p = vertices[prev[k]]
    x = p + (vertices[k] - p) * (d[prev[k]] / (d[prev[k]] - d[k]))[:, None]
    x[:, axis] = anchor[ids[k], axis] + half
    parts = []
    if tape is not None:
        parents = []
    for side in (-1, 1):
        take = d * side >= 0
        take[flat[ids]] = (normal[source, axis] * side > 0)[ids[flat[ids]]]
        end = np.cumsum(take.astype(int) + cross)
        v = np.empty((end[-1], 3))
        v[end[take] - 1] = vertices[take]
        v[end[k] - 1 - take[k]] = x
        count = np.diff(np.r_[0, end[prev[start]]])
        keep = count >= 3
        if tape is not None:
            parent = np.empty(end[-1], int)
            parent[end[take] - 1] = np.flatnonzero(take)
            parent[end[k] - 1 - take[k]] = len(vertices) + np.arange(len(k))
            parents.append(parent[np.repeat(keep, count)])
        a = anchor[keep].copy()
        if side == 1:
            a[:, axis] += half
        parts.append((v[np.repeat(keep, count)], count[keep], a, source[keep]))
    if tape is not None:
        tape.append(
            (
                np.concatenate(parents),
                len(vertices),
                axis,
                prev[k],
                k,
                vertices[k] - p,
                d[prev[k]] / (d[prev[k]] - d[k]),
            )
        )
    v, count, a, s = (np.concatenate(q) for q in zip(*parts))
    return v, np.repeat(np.arange(len(count)), count), a, s


def _facets(t, level, tape=None):
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    source = np.arange(len(t))
    ids = np.repeat(source, 3)
    v = t.reshape(-1, 3)
    anchor = np.zeros((len(t), 3), int)
    for l in range(level):
        for axis in range(3):
            v, ids, anchor, source = _clip(
                v, ids, anchor, source, axis, 1 << (level - l - 1), normal, tape
            )
    # Fan triangles. Moments in local cell coordinates avoid large cancellations.
    start = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    j = np.flatnonzero(np.arange(len(ids)) >= start[ids] + 2)
    f = ids[j]
    a, b, c = np.stack([v[start[f]], v[j - 1], v[j]]) - (anchor[f] + 0.5)
    vector = np.cross(c - a, b - a) * 0.5  # fluid to solid
    area = np.linalg.norm(vector, axis=1)
    keep = area > 1.0e-16
    center = (a + b + c) / 3
    square = (a * a + b * b + c * c + a * b + b * c + c * a) / 6
    if tape is not None:
        tape.append(
            (
                np.column_stack((start[f], j - 1, j))[keep],
                len(v),
                np.column_stack((a, b, c))[keep],
            )
        )
    return (
        anchor[f[keep]],
        source[f[keep]],
        vector[keep],
        area[keep],
        center[keep],
        square[keep],
    )


def _sum(ids, x, n):
    return np.column_stack([np.bincount(ids, w, minlength=n) for w in x.T])


def _moments(coords, idx, vec, x, x2):
    # Integrate the indicator derivative along each column. The fluid fraction
    # on its first face is 1. Every clipped facet contributes -n_k dA.
    n = len(coords)
    wall = _sum(idx, vec, n)
    beta = np.ones((n, 3, 2))
    for k in range(3):
        order = np.lexsort(np.roll(coords, -k, axis=1).T)
        col = np.delete(coords[order], k, axis=1)
        start = np.r_[0, np.flatnonzero(np.diff(col, axis=0).any(1)) + 1]
        prefix = np.r_[0, np.cumsum(wall[order, k])]
        base = np.repeat(prefix[start], np.diff(np.r_[start, n]))
        beta[order, k, 0] += base - prefix[:-1]
        beta[order, k, 1] += base - prefix[1:]
    beta = np.clip(beta, 0, 1)
    beta[beta < 2e-14] = 0
    beta[beta > 1 - 2e-14] = 1
    # Divergence of x_k e_k and x_k^2 e_k/2 gives volume and first moments.
    vol = 0.5 * beta.sum(2) + _sum(idx, vec * x, n)
    moment = 0.125 * (beta[:, :, 1] - beta[:, :, 0]) + 0.5 * _sum(idx, vec * x2, n)
    return beta.reshape(-1, 6), np.clip(np.median(vol, axis=1), 0, 1), moment


def _leaves(coords, level, base, halo, *, enforce_2to1=False, extra_leaves=None, req_level=None, base_surf_level=None, buffer_offsets=None):
    octree = compat.octree
    if extra_leaves is None:
        leaves = octree.make_uniform_octree(base)
        start_level = base
    else:
        leaves = octree.sort_octants_morton(list(extra_leaves))
        start_level = min((int(o.level) for o in leaves), default=base)
    surf_lvl = level if base_surf_level is None else base_surf_level
    for l in range(start_level, level):
        if req_level is None:
            pts = np.unique(coords >> (level - l), axis=0)
            off = halo
        else:
            sel = coords[req_level > l]
            if not len(sel):
                continue
            pts = np.unique(sel >> (level - l), axis=0)
            off = halo if l < surf_lvl else (buffer_offsets if buffer_offsets is not None else halo)
        active = set()
        for a in pts:
            if extra_leaves is None:
                active.update(map(tuple, a + off))
            else:
                active.add(tuple(a))
        h = octree.octant_len(l)
        leaves = [
            child
            for o in leaves
            for child in (
                octree.refine_octant_iso(o)
                if o.level == l and (o.x // h, o.y // h, o.z // h) in active
                else [o]
            )
        ]
    if enforce_2to1:
        leaves = compat.amr_balance.balance_2to1_face(leaves)
    unit = octree.octant_len(level)
    return (
        np.array([(o.x, o.y, o.z) for o in leaves]) // unit,
        np.array([o.length for o in leaves]) // unit,
        tuple(leaves),
    )


def _locate(points, anchor, size):
    """Point queries in finest-grid coordinates, including coarse/fine interfaces."""
    result = np.full(len(points), -1, int)
    # Encode each finest-grid anchor into a unique integer. Search by
    # leaf size so moving surfaces need no dense finest-level background.
    extent = int((anchor[:, 0] + size).max())
    strides = np.array([extent**2, extent, 1], dtype=np.int64)
    keys = anchor @ strides
    inside_root = ((points >= 0) & (points < extent)).all(1)
    for h in np.unique(size):
        ids = np.flatnonzero(size == h)
        ids = ids[np.argsort(keys[ids])]
        j = np.flatnonzero(inside_root & (result < 0))
        cells = np.floor(points[j] / h).astype(int) * h
        targets = cells @ strides
        index = np.searchsorted(keys[ids], targets)
        found = ids[np.minimum(index, len(ids) - 1)]
        result[j] = np.where(keys[found] == targets, found, -1)
    return result


def _faces(anchor, size, beta, alpha, extent):
    # The finer side owns each subface. At equal level the lower index in
    # physical space owns it. Store a single area for both residual updates.
    center = anchor + 0.5 * size[:, None]
    rows = []
    for f in range(6):
        k = f // 2
        direction = 2 * (f % 2) - 1
        p = center.copy()
        p[:, k] += direction * (size * 0.5 + 0.25)
        other = _locate(p, anchor, size)
        edge = (p[:, k] < 0) | (p[:, k] >= extent)
        use = (~edge) & (
            (size < size[other]) | ((size == size[other]) & (direction == 1))
        )
        i = np.flatnonzero(use)
        j = other[i]
        area = np.minimum(beta[i, f], beta[j, f ^ 1]) * size[i] ** 2
        area[(alpha[i] == 0) | (alpha[j] == 0)] = 0
        rows.append((i, j, np.full_like(i, f), area))
    i, j, f, area = map(np.concatenate, zip(*rows))
    # Shared apertures also seal inconsistent traces at dirty seams.
    accum = np.zeros_like(beta)
    np.add.at(accum, (i, f), area)
    np.add.at(accum, (j, f ^ 1), area)
    for k in range(3):
        for s in range(2):
            mask = anchor[:, k] + s * size != s * extent
            beta[mask, 2 * k + s] = accum[mask, 2 * k + s] / size[mask] ** 2
    keep = area > 0
    return i[keep], j[keep], f[keep], area[keep]


@dataclass(frozen=True)
class SRDGraph:
    M: csr_matrix
    N: np.ndarray
    V_hat: np.ndarray
    weights: np.ndarray
    packed: np.ndarray


def neighborhoods(volume, partners):
    """Build CSR adjacency and inverse overlap weights. Every row owns itself."""
    volume = np.asarray(volume, dtype=np.float64)
    if (
        volume.ndim != 1
        or not len(volume)
        or not np.isfinite(volume).all()
        or np.any(volume < 0)
    ):
        raise ValueError("expected nonnegative cell volumes")
    n = len(volume)
    i, j = zip(*partners) if len(partners) else ([], [])
    cells = np.arange(n)
    m = csr_matrix(
        (np.ones(n + len(i)), (np.r_[cells, i], np.r_[cells, j])), shape=(n, n)
    )
    m.data.fill(1)
    count = np.bincount(m.indices, minlength=n)
    weights = volume / count
    mt = m.T.tocsr()
    packed = np.concatenate([m.indptr, m.indices, mt.indptr, mt.indices]).astype(
        np.int32
    )
    return SRDGraph(m, count, m @ weights, weights, packed)


@dataclass
class CutCellMesh:
    origin: np.ndarray
    centers: np.ndarray
    dx: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    volume: np.ndarray
    x_c: np.ndarray
    A_wall: np.ndarray
    n_wall: np.ndarray
    x_wall: np.ndarray
    x_ex: np.ndarray
    exchange: np.ndarray
    faces: tuple
    graph: SRDGraph
    alpha_min: float
    facet_cell: np.ndarray
    facet_area: np.ndarray
    facet_normal: np.ndarray
    facet_center: np.ndarray
    facet_tag: np.ndarray
    facet_exchange: np.ndarray
    facet_distance: np.ndarray
    facet_source: np.ndarray
    octants: tuple | None = None

    def closure(self):
        return (
            self.beta[:, 1::2]
            - self.beta[:, ::2]
            + self.n_wall * (self.A_wall / self.dx**2)[:, None]
        )


def _aggregate_multilevel_moments(
    anchor, size, origin, h_fine, t, coords_f, vol_f, beta_f, moment_f, extent
):
    """Aggregate fine-level cut-cell apertures, volumes, and centroids bottom-up to coarser leaves."""
    n = len(size)
    centers = origin + h_fine * (anchor + 0.5 * size[:, None])
    fine_owner = _locate(coords_f + 0.5, anchor, size)

    alpha = np.ones(n, dtype=float)
    beta = np.ones((n, 6), dtype=float)
    xc = centers.copy()

    # Track leaves that contain one or more fine cut cells
    has_cut = np.zeros(n, dtype=bool)
    valid_fo = fine_owner >= 0
    has_cut[fine_owner[valid_fo]] = True

    regular = ~has_cut
    if np.any(regular):
        reg_fluid = (~inside(centers[regular], t)).astype(float)
        alpha[regular] = reg_fluid
        beta[regular] = reg_fluid[:, None]

    # Fast lookup key for fine cut cells
    strides = np.array([extent**2, extent, 1], dtype=np.int64)
    cut_keys = coords_f @ strides
    key_order = np.argsort(cut_keys)
    sorted_keys = cut_keys[key_order]

    # 1. Exact size == 1 leaves (at fine_level)
    f_idx_s1 = np.flatnonzero(valid_fo & (size[np.maximum(fine_owner, 0)] == 1))
    if len(f_idx_s1):
        leaf_s1 = fine_owner[f_idx_s1]
        alpha[leaf_s1] = vol_f[f_idx_s1]
        beta[leaf_s1] = beta_f[f_idx_s1]
        xc[leaf_s1] += h_fine * np.clip(
            moment_f[f_idx_s1] / np.maximum(vol_f[f_idx_s1, None], 1e-16), -0.5, 0.5
        )

    # 2. Coarser leaves (size > 1) containing fine cut cells: bottom-up aggregation
    coarse_cut_leaves = np.flatnonzero(has_cut & (size > 1))
    if len(coarse_cut_leaves):
        sub_offsets_cache: dict[int, np.ndarray] = {}
        noncut_pts: list[np.ndarray] = []
        leaf_sub_records: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for c in coarse_cut_leaves:
            s = int(size[c])
            if s not in sub_offsets_cache:
                grid_s = np.indices((s, s, s)).reshape(3, -1).T
                sub_offsets_cache[s] = grid_s
            rel = sub_offsets_cache[s]
            sub_coords = anchor[c][None, :] + rel
            targets = sub_coords @ strides
            pos = np.searchsorted(sorted_keys, targets)
            matched = (pos < len(sorted_keys)) & (sorted_keys[np.minimum(pos, len(sorted_keys) - 1)] == targets)
            f_ids = key_order[np.minimum(pos, len(sorted_keys) - 1)]
            if np.any(~matched):
                noncut_pts.append(origin + h_fine * (sub_coords[~matched] + 0.5))
            leaf_sub_records.append((c, s, rel, matched, f_ids))

        if noncut_pts:
            all_noncut = np.vstack(noncut_pts)
            all_fluid = (~inside(all_noncut, t)).astype(float)
        else:
            all_fluid = np.empty(0, dtype=float)

        cursor = 0
        for c, s, rel, matched, f_ids in leaf_sub_records:
            m_tot = len(rel)
            sub_vol = np.empty(m_tot, dtype=float)
            sub_beta = np.empty((m_tot, 6), dtype=float)
            sub_pos = rel.astype(float) + 0.5

            if np.any(matched):
                fi = f_ids[matched]
                sub_vol[matched] = vol_f[fi]
                sub_beta[matched] = beta_f[fi]
                sub_pos[matched] += np.clip(
                    moment_f[fi] / np.maximum(vol_f[fi, None], 1e-16), -0.5, 0.5
                )
            n_noncut = int(np.sum(~matched))
            if n_noncut:
                nc_val = all_fluid[cursor : cursor + n_noncut]
                cursor += n_noncut
                sub_vol[~matched] = nc_val
                sub_beta[~matched] = nc_val[:, None]

            v_sum = float(np.sum(sub_vol))
            alpha[c] = v_sum / float(s**3)
            if v_sum > 1e-16:
                xc[c] = origin + h_fine * (
                    anchor[c].astype(float) + (sub_vol[:, None] * sub_pos).sum(0) / v_sum
                )
            for k in range(3):
                for side_s in (0, 1):
                    target_val = 0 if side_s == 0 else (s - 1)
                    f_mask = rel[:, k] == target_val
                    beta[c, 2 * k + side_s] = float(sub_beta[f_mask, 2 * k + side_s].sum()) / float(s**2)

    alpha[alpha < 1e-16] = 0.0
    alpha[alpha > 1.0 - 1e-13] = 1.0
    beta = np.clip(beta, 0.0, 1.0)
    beta[beta < 2e-14] = 0.0
    beta[beta > 1.0 - 2e-14] = 1.0
    beta[alpha == 0.0] = 0.0
    return centers, alpha, beta, xc


def build(
    surface,
    *,
    level=5,
    base_level=2,
    origin=None,
    length=None,
    alpha_min=0.5,
    halo=1,
    enforce_2to1=False,
    extra_leaves=None,
    tag_levels=None,
    curvature_angle_deg=None,
    max_level=None,
    buffer_layers=2,
    wall_exchange_factor=1.25,
):
    """Refine a cubic domain to length/2**level near the embedded surface (with optional local feature refinement)."""
    tag_max = max((int(v) for v in tag_levels.values()), default=level) if tag_levels else level
    req_max = max(int(level), tag_max, int(max_level) if max_level is not None else int(level))
    eff_level = req_max
    if extra_leaves is not None:
        eff_level = max(eff_level, max((int(o.level) for o in extra_leaves), default=eff_level))
    if (
        not 0 <= base_level <= level <= eff_level <= compat.octree.MAX_LEVEL
        or not 0 < alpha_min <= 1
        or buffer_layers < 0
    ):
        raise ValueError("invalid refinement or SRD threshold")
    if not isinstance(surface, Surface):
        surface = from_triangles(surface)
    t = surface.triangles
    lo, hi = t.min((0, 1)), t.max((0, 1))
    if length is None:
        length = 1.6 * max(hi - lo)
    origin = np.asarray(
        origin if origin is not None else 0.5 * (lo + hi - length), float
    )
    if (
        origin.shape != (3,)
        or not np.isfinite(origin).all()
        or not np.isfinite(length)
        or length <= 0
        or halo < 0
    ):
        raise ValueError("invalid cube or halo")
    extent = 1 << eff_level
    h = length / extent
    grid = (t - origin) / h
    if grid.min() < -1e-10 or grid.max() > extent + 1e-10:
        raise ValueError("surface must lie inside root cube")
    grid = np.where(abs(grid - grid.round()) < 1e-12, grid.round(), grid)
    anchors, source, vec, area, x, x2 = _facets(grid, eff_level)
    if not len(area):
        raise ValueError("no resolvable facets")
    coords, idx = np.unique(anchors, axis=0, return_inverse=True)
    idx = idx.ravel()
    aperture, vol, moment = _moments(coords, idx, vec, x, x2)
    offsets = np.indices((2 * halo + 1,) * 3).reshape(3, -1).T - halo

    multi_level = (
        eff_level > level
        or tag_levels is not None
        or curvature_angle_deg is not None
    )
    if multi_level:
        req_lvl = np.full(len(coords), int(level), dtype=int)
        if tag_levels:
            norm_tags = {str(k): min(int(v), eff_level) for k, v in tag_levels.items()}
            tri_lvl = np.array(
                [norm_tags.get(str(tag), int(level)) for tag in surface.tags],
                dtype=int,
            )
            np.maximum.at(req_lvl, idx, tri_lvl[source])
        if curvature_angle_deg is not None:
            # Measure max normal deviation per fine cut cell
            cell_n = _sum(idx, vec, len(coords))
            cell_mag = np.linalg.norm(cell_n, axis=1, keepdims=True)
            cell_u = np.divide(cell_n, cell_mag, out=np.zeros_like(cell_n), where=cell_mag > 0)
            fac_u = vec / np.maximum(area[:, None], 1e-30)
            cos_dev = np.clip((fac_u * cell_u[idx]).sum(1), -1.0, 1.0)
            min_cos = np.ones(len(coords), dtype=float)
            np.minimum.at(min_cos, idx, cos_dev)
            max_ang_deg = np.rad2deg(np.arccos(min_cos))
            # Two facets symmetric around cell_u deviate by 0.5 * pairwise angle
            curved = (max_ang_deg > 0.5 * float(curvature_angle_deg)) & (cell_mag[:, 0] > 0)
            req_lvl[curved] = eff_level
        buf_off = np.indices((2 * buffer_layers + 1,) * 3).reshape(3, -1).T - buffer_layers
        anchor, size, leaves = _leaves(
            coords,
            eff_level,
            base_level,
            offsets,
            enforce_2to1=enforce_2to1,
            extra_leaves=extra_leaves,
            req_level=req_lvl,
            base_surf_level=int(level),
            buffer_offsets=buf_off,
        )
        n = len(size)
        dx = size * h
        centers, alpha, beta, xc = _aggregate_multilevel_moments(
            anchor, size, origin, h, t, coords, vol, aperture, moment, extent
        )
        cut_cells = _locate(coords + 0.5, anchor, size)
        cell = cut_cells[idx]
    else:
        anchor, size, leaves = _leaves(
            coords,
            eff_level,
            base_level,
            offsets,
            enforce_2to1=enforce_2to1,
            extra_leaves=extra_leaves,
        )
        cut = _locate(coords + 0.5, anchor, size)
        n = len(size)
        dx = size * h
        centers = origin + h * (anchor + 0.5 * size[:, None])
        alpha = np.ones(n)
        regular = np.ones(n, bool)
        regular[cut] = False
        alpha[regular] = ~inside(centers[regular], t)
        alpha[cut] = vol
        alpha[alpha < 1e-16] = 0
        alpha[alpha > 1 - 1e-13] = 1
        beta = np.repeat(alpha[:, None], 6, axis=1)
        beta[cut] = aperture
        beta[alpha == 0] = 0
        xc = centers.copy()
        xc[cut] += h * np.clip(moment / np.maximum(vol[:, None], 1e-16), -0.5, 0.5)
        cell = cut[idx]

    i, j, f, face = _faces(anchor, size, beta, alpha, extent)
    # Opposite Cartesian normals cancel in pairs up to beta_plus - beta_minus.
    # Thus the remaining wall vector per dx^2 is beta_minus - beta_plus.
    # Its norm and direction enforce closure even at an open seam.
    vector = beta[:, ::2] - beta[:, 1::2]
    mag = np.linalg.norm(vector, axis=1)
    normal = np.divide(
        vector, mag[:, None], out=np.zeros_like(vector), where=mag[:, None] > 0
    )
    xf = origin + h * (anchors + 0.5 + x)
    wall = centers.copy()
    has_fac_area = np.bincount(cell, area, minlength=n)
    has_fac = has_fac_area > 0
    if np.any(has_fac):
        wall[has_fac] = _sum(cell, area[:, None] * xf, n)[has_fac] / has_fac_area[has_fac, None]
    volume = alpha * dx**3
    good = np.flatnonzero(alpha >= alpha_min)
    if not len(good):
        raise ValueError("domain contains no well-conditioned fluid cells")
    tree = cKDTree(centers[good])
    exchange = np.arange(n)
    ex = wall - 1.25 * dx[:, None] * normal
    w = np.flatnonzero((mag > 0) | ((alpha > 0) & (alpha < alpha_min)))
    donor = _locate((ex[w] - origin) / h, anchor, size)
    bad = (donor < 0) | (alpha[donor] < alpha_min)
    donor[bad] = good[tree.query(ex[w[bad]])[1]]
    exchange[w] = donor
    small = np.flatnonzero((alpha > 0) & (alpha < alpha_min))
    # Prefer same-level/coarser face-connected partners in the fluid normal direction;
    # if only finer 2:1 neighbors exist on that face, aggregate all fluid sub-faces.
    links = {}
    for a, b in ((i, j), (j, i)):
        take = (alpha[a] < alpha_min) & (alpha[b] >= alpha_min)
        for u, v in zip(a[take], b[take]):
            links.setdefault(u, []).append(v)
    partners = []
    for u in small:
        candidates = links.get(u, [exchange[u]])
        same_or_coarser = [v for v in candidates if dx[v] >= dx[u] * (1.0 - 1e-9)]
        if same_or_coarser:
            partner = min(
                same_or_coarser,
                key=lambda v: np.dot(normal[u], centers[v] - centers[u]),
            )
            partners.append((u, partner))
        else:
            best_v = min(
                candidates, key=lambda v: np.dot(normal[u], centers[v] - centers[u])
            )
            delta = centers[best_v] - centers[u]
            ax = int(np.argmax(np.abs(delta)))
            sgn = 1.0 if delta[ax] >= 0.0 else -1.0
            face_sibs = [
                v for v in candidates if (centers[v, ax] - centers[u, ax]) * sgn > 0.25 * dx[u]
            ]
            for v in (face_sibs if face_sibs else [best_v]):
                partners.append((u, v))
    graph = neighborhoods(volume, partners)
    # On multi-level 2:1 adaptive interfaces or concave pockets, multiple small cells can share
    # a donor or border finer sub-cells, diluting V_hat below alpha_min * dx^3. Expand
    # neighborhoods iteratively along fluid faces (with tree fallback) until all small cells meet target.
    if multi_level and len(small):
        fluid_adj: list[list[int]] = [[] for _ in range(n)]
        for a, b in zip(i, j):
            if alpha[a] > 0 and alpha[b] > 0:
                ai, bi = int(a), int(b)
                fluid_adj[ai].append(bi)
                fluid_adj[bi].append(ai)
        nbrs: dict[int, set[int]] = {int(u): {int(u)} for u in small}
        partner_set: set[tuple[int, int]] = set()
        for u, v in partners:
            ui, vi = int(u), int(v)
            nbrs.setdefault(ui, {ui}).add(vi)
            partner_set.add((ui, vi))
        k_tree = min(32, len(good))
        for _ in range(6):
            target = alpha_min * (dx[small] ** 3)
            deficient = small[graph.V_hat[small] < target]
            if not len(deficient):
                break
            live_count = graph.N.copy()
            added = False
            for u in deficient:
                ui = int(u)
                cur = nbrs[ui]
                t_vol = float(alpha_min * (dx[ui] ** 3))
                est = float(sum(volume[v] / max(int(live_count[v]), 1) for v in cur))
                while est < t_vol:
                    cands: set[int] = set()
                    for v in cur:
                        for w in fluid_adj[v]:
                            if w not in cur and alpha[w] > 0:
                                cands.add(w)
                    if not cands:
                        _, idx_t = tree.query(centers[ui], k=k_tree)
                        for g_idx in np.atleast_1d(idx_t):
                            gw = int(good[int(g_idx)])
                            if gw not in cur:
                                cands.add(gw)
                        if not cands:
                            break
                    best_w = max(
                        cands,
                        key=lambda w: (
                            float(volume[w]) / (float(live_count[w]) + 1.0),
                            1.0 if dx[w] >= dx[ui] * (1.0 - 1e-9) else 0.0,
                            -float(np.linalg.norm(centers[w] - centers[ui])),
                        ),
                    )
                    pair = (ui, best_w)
                    if pair in partner_set:
                        break
                    partner_set.add(pair)
                    partners.append(pair)
                    cur.add(best_w)
                    live_count[best_w] += 1
                    est += float(volume[best_w]) / float(live_count[best_w])
                    added = True
            if not added:
                break
            graph = neighborhoods(volume, partners)
    # Different sides of a sharp edge (or a thin wing) require distinct
    # fluid samples, even when their area-weighted normal vanishes.
    # A solid cell can own a polygon coincident with the domain boundary.
    # It has no wetted area inside this domain.
    wet = alpha[cell] > 0
    cell, vec, area, xf, source = (a[wet] for a in (cell, vec, area, xf, source))
    nf = vec / area[:, None]
    dx_fac = dx[cell]
    w_factor = float(wall_exchange_factor)
    facet_distance = w_factor * dx_fac
    samples = xf - facet_distance[:, None] * nf
    donors = _locate((samples - origin) / h, anchor, size)
    factors = (
        (1.0, 1.5, 0.75, 0.5)
        if abs(w_factor - 1.25) < 1e-9
        else (0.8 * w_factor, 0.6 * w_factor, 1.5, 1.0, 0.75, 0.5)
    )
    for factor in factors:
        bad = np.flatnonzero((donors < 0) | (alpha[donors] < alpha_min))
        if not len(bad):
            break
        trial = _locate((xf[bad] - factor * dx_fac[bad, None] * nf[bad] - origin) / h, anchor, size)
        valid = (trial >= 0) & (alpha[trial] >= alpha_min)
        donors[bad[valid]] = trial[valid]
        facet_distance[bad[valid]] = factor * dx_fac[bad[valid]]
    bad = (donors < 0) | (alpha[donors] < alpha_min)
    donors[bad] = good[tree.query(samples[bad])[1]]
    return CutCellMesh(
        origin,
        centers,
        dx,
        alpha,
        beta,
        volume,
        xc,
        mag * dx**2,
        normal,
        wall,
        ex,
        exchange,
        (i, j, f, face * h * h),
        graph,
        alpha_min,
        cell,
        area * h * h,
        nf,
        xf,
        surface.tags[source],
        donors,
        facet_distance,
        source,
        leaves,
    )
