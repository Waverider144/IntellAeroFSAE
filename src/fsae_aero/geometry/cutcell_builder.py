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


def _leaves(coords, level, base, halo, *, enforce_2to1=False, extra_leaves=None):
    octree = compat.octree
    if extra_leaves is None:
        leaves = octree.make_uniform_octree(base)
        start_level = base
    else:
        leaves = octree.sort_octants_morton(list(extra_leaves))
        start_level = min((int(o.level) for o in leaves), default=base)
    for l in range(start_level, level):
        active = set()
        for a in np.unique(coords >> (level - l), axis=0):
            if extra_leaves is None:
                active.update(map(tuple, a + halo))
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
):
    """Refine a cubic domain to length/2**level near the embedded surface."""
    eff_level = level
    if extra_leaves is not None:
        eff_level = max(level, max((int(o.level) for o in extra_leaves), default=level))
    if (
        not 0 <= base_level <= eff_level <= compat.octree.MAX_LEVEL
        or not 0 < alpha_min <= 1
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
    i, j, f, face = _faces(anchor, size, beta, alpha, extent)
    # Opposite Cartesian normals cancel in pairs up to beta_plus - beta_minus.
    # Thus the remaining wall vector per dx^2 is beta_minus - beta_plus.
    # Its norm and direction enforce closure even at an open seam.
    vector = beta[:, ::2] - beta[:, 1::2]
    mag = np.linalg.norm(vector, axis=1)
    normal = np.divide(
        vector, mag[:, None], out=np.zeros_like(vector), where=mag[:, None] > 0
    )
    cell = cut[idx]
    xf = centers[cell] + h * x
    wall = centers.copy()
    wall[cut] = (
        _sum(idx, area[:, None] * xf, len(cut)) / np.bincount(idx, area)[:, None]
    )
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
    # Prefer a face-connected partner in the most normal direction.
    links = {}
    for a, b in ((i, j), (j, i)):
        take = (alpha[a] < alpha_min) & (alpha[b] >= alpha_min)
        for u, v in zip(a[take], b[take]):
            links.setdefault(u, []).append(v)
    partners = []
    for u in small:
        candidates = links.get(u, [exchange[u]])
        partner = min(
            candidates, key=lambda v: np.dot(normal[u], centers[v] - centers[u])
        )
        partners.append((u, partner))
    graph = neighborhoods(volume, partners)
    # Different sides of a sharp edge (or a thin wing) require distinct
    # fluid samples, even when their area-weighted normal vanishes.
    # A solid cell can own a polygon coincident with the domain boundary.
    # It has no wetted area inside this domain.
    wet = alpha[cell] > 0
    cell, vec, area, xf, source = (a[wet] for a in (cell, vec, area, xf, source))
    nf = vec / area[:, None]
    facet_distance = np.full(len(cell), 1.25 * h)
    samples = xf - 1.25 * h * nf
    donors = _locate((samples - origin) / h, anchor, size)
    for factor in (1.0, 1.5, 0.75, 0.5):
        bad = np.flatnonzero((donors < 0) | (alpha[donors] < alpha_min))
        if not len(bad):
            break
        trial = _locate((xf[bad] - factor * h * nf[bad] - origin) / h, anchor, size)
        valid = (trial >= 0) & (alpha[trial] >= alpha_min)
        donors[bad[valid]] = trial[valid]
        facet_distance[bad[valid]] = factor * h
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
