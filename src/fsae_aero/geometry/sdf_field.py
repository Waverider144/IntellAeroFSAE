"""Signed-distance field (SDF), C1 Brinkman indicator, and surface VJP pullback."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import cutcell_builder
from .ingest import Surface


def _point_triangle_closest(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized closest point on triangle (a, b, c) for N pairs.

    Returns (closest_xyz, dist, w0, w1, w2) implementing Ericson's Voronoi region test.
    """
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = (ab * ap).sum(1)
    d2 = (ac * ap).sum(1)
    d3 = (ab * (p - b)).sum(1)
    d4 = (ac * (p - b)).sum(1)
    d5 = (ab * (p - c)).sum(1)
    d6 = (ac * (p - c)).sum(1)

    n = len(p)
    w0 = np.zeros(n, dtype=float)
    w1 = np.zeros(n, dtype=float)
    w2 = np.zeros(n, dtype=float)

    # Vertex A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    w0[m_a] = 1.0

    # Vertex B
    m_b = (~m_a) & (d3 >= 0.0) & (d4 <= d3)
    w1[m_b] = 1.0

    # Vertex C
    m_c = (~m_a) & (~m_b) & (d6 >= 0.0) & (d5 <= d6)
    w2[m_c] = 1.0

    # Edge AB
    vc = d1 * d4 - d3 * d2
    m_ab = (~m_a) & (~m_b) & (~m_c) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = np.divide(d1, d1 - d3, out=np.zeros_like(d1), where=np.abs(d1 - d3) > 1e-30)
    w1[m_ab] = v_ab[m_ab]
    w0[m_ab] = 1.0 - v_ab[m_ab]

    # Edge AC
    vb = d5 * d2 - d1 * d6
    m_ac = (~m_a) & (~m_b) & (~m_c) & (~m_ab) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    v_ac = np.divide(d2, d2 - d6, out=np.zeros_like(d2), where=np.abs(d2 - d6) > 1e-30)
    w2[m_ac] = v_ac[m_ac]
    w0[m_ac] = 1.0 - v_ac[m_ac]

    # Edge BC
    va = d3 * d6 - d5 * d4
    m_bc = (
        (~m_a)
        & (~m_b)
        & (~m_c)
        & (~m_ab)
        & (~m_ac)
        & (va <= 0.0)
        & ((d4 - d3) >= 0.0)
        & ((d5 - d6) >= 0.0)
    )
    den_bc = (d4 - d3) + (d5 - d6)
    v_bc = np.divide(
        d4 - d3, den_bc, out=np.zeros_like(den_bc), where=np.abs(den_bc) > 1e-30
    )
    w2[m_bc] = v_bc[m_bc]
    w1[m_bc] = 1.0 - v_bc[m_bc]

    # Face interior
    m_in = ~(m_a | m_b | m_c | m_ab | m_ac | m_bc)
    denom = np.where(np.abs(va + vb + vc) > 1e-30, va + vb + vc, 1.0)
    v_in = vb / denom
    w_in = vc / denom
    w1[m_in] = v_in[m_in]
    w2[m_in] = w_in[m_in]
    w0[m_in] = 1.0 - v_in[m_in] - w_in[m_in]

    closest = w0[:, None] * a + w1[:, None] * b + w2[:, None] * c
    dist = np.linalg.norm(p - closest, axis=1)
    return closest, dist, w0, w1, w2


def _winding_values(points: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Generalized solid-angle winding number in [0, inf); ~1 inside, ~0 outside."""
    points = np.asarray(points, dtype=float)
    w = np.zeros(len(points), dtype=float)
    pad = max(0.05 * float(np.max(t.max((0, 1)) - t.min((0, 1)))), 1e-3)
    in_bb = np.flatnonzero(
        ((points >= t.min((0, 1)) - pad) & (points <= t.max((0, 1)) + pad)).all(1)
    )
    batch = max(1, 80000 // max(len(t), 1))
    for start in range(0, len(in_bb), batch):
        j = in_bb[start : start + batch]
        r = t[None] - points[j, None, None]
        lengths = np.linalg.norm(r, axis=-1, keepdims=True)
        r /= np.maximum(lengths, 1e-100)
        a, b, c = r.transpose(2, 0, 1, 3)
        num = (a * np.cross(b, c)).sum(2)
        den = 1.0 + (a * b + b * c + c * a).sum(2)
        w[j] = np.abs(np.arctan2(num, den).sum(1)) / (2.0 * np.pi)
    return w


class SignedDistanceField:
    """Differentiable SDF and C1 Brinkman indicator for clean or non-watertight CAD."""

    def __init__(self, surface: Surface, *, eps: float | None = None) -> None:
        self.surface = surface
        t = np.asarray(surface.triangles, dtype=float)
        if t.ndim != 3 or t.shape[1:] != (3, 3) or len(t) == 0:
            raise ValueError("SignedDistanceField requires a non-empty (N, 3, 3) Surface")
        self.nodes, ids = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
        self.tri_ids = ids.reshape(-1, 3)

        # Check mesh watertightness via undirected edge manifold count
        edges = np.sort(
            np.concatenate(
                [self.tri_ids[:, [0, 1]], self.tri_ids[:, [1, 2]], self.tri_ids[:, [2, 0]]]
            ),
            axis=1,
        )
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.is_watertight = bool(len(counts) > 0 and np.all(counts == 2))

        e1 = t[:, 1] - t[:, 0]
        e2 = t[:, 2] - t[:, 0]
        cross = np.cross(e1, e2)
        norm_cross = np.linalg.norm(cross, axis=1)
        self.tri_normals = np.divide(
            cross,
            np.maximum(norm_cross, 1e-30)[:, None],
            out=np.zeros_like(cross),
        )
        self.tri_centers = t.mean(1)
        self.eps = eps

        # Angle-weighted vertex pseudo-normals for robust sign fallback on open/dirty CAD
        v_norm = np.zeros_like(self.nodes)
        for k in range(3):
            p0 = t[:, k]
            u1 = t[:, (k + 1) % 3] - p0
            u2 = t[:, (k + 2) % 3] - p0
            u1 /= np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-30)
            u2 /= np.maximum(np.linalg.norm(u2, axis=1, keepdims=True), 1e-30)
            ang = np.arccos(np.clip((u1 * u2).sum(1), -1.0, 1.0))
            np.add.at(v_norm, self.tri_ids[:, k], self.tri_normals * ang[:, None])
        self.vertex_normals = np.divide(
            v_norm,
            np.maximum(np.linalg.norm(v_norm, axis=1, keepdims=True), 1e-30),
        )
        self._tri_tree = cKDTree(self.tri_centers)
        self._vert_tree = cKDTree(self.nodes)

    def query(self, points: np.ndarray) -> dict[str, np.ndarray]:
        """Compute exact signed distance, outward normals, closest points & barycentric weights."""
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")
        n_pts = len(pts)
        t = self.surface.triangles
        k_cand = min(len(t), 24)
        _, cand_tri = self._tri_tree.query(pts, k=k_cand)
        _, cand_vert_idx = self._vert_tree.query(pts)
        if k_cand == 1:
            cand_tri = cand_tri[:, None]

        # Build flattened candidate pairs (triangle neighbors + vertex star safety)
        tri_rep = cand_tri.ravel()
        pt_rep = np.repeat(np.arange(n_pts), k_cand)
        a = t[tri_rep, 0]
        b = t[tri_rep, 1]
        c = t[tri_rep, 2]
        p = pts[pt_rep]
        closest_all, dist_all, w0_all, w1_all, w2_all = _point_triangle_closest(p, a, b, c)

        dist_mat = dist_all.reshape(n_pts, k_cand)
        best_col = np.argmin(dist_mat, axis=1)
        best_flat = np.arange(n_pts) * k_cand + best_col

        closest = closest_all[best_flat]
        dist = dist_all[best_flat]
        best_tri = tri_rep[best_flat]
        bary = np.column_stack([w0_all[best_flat], w1_all[best_flat], w2_all[best_flat]])

        # Compare against nearest vertex as extra guarantee when triangles are highly anisotropic
        v_pts = self.nodes[cand_vert_idx]
        v_dist = np.linalg.norm(pts - v_pts, axis=1)
        use_v = v_dist < dist - 1e-12
        if np.any(use_v):
            closest[use_v] = v_pts[use_v]
            dist[use_v] = v_dist[use_v]

        # Sign: generalized winding number handles watertight AND moderately perforated CAD cleanly
        if self.is_watertight:
            if n_pts * len(t) > 500_000:
                is_inside = cutcell_builder._inside_ray_grid(pts, t)
            else:
                is_inside = cutcell_builder.inside(pts, t)
        else:
            w = _winding_values(pts, t)
            # Combine solid-angle threshold (0.42 tolerates ~15% missing faces) with pseudo-normal sign
            pseudo_n = (
                bary[:, 0:1] * self.vertex_normals[self.tri_ids[best_tri, 0]]
                + bary[:, 1:2] * self.vertex_normals[self.tri_ids[best_tri, 1]]
                + bary[:, 2:3] * self.vertex_normals[self.tri_ids[best_tri, 2]]
            )
            pseudo_n /= np.maximum(np.linalg.norm(pseudo_n, axis=1, keepdims=True), 1e-30)
            is_inside = np.where(w > 0.42, True, np.where(w < 0.15, False, ((pts - closest) * pseudo_n).sum(1) < 0.0))

        sign = np.where(is_inside, -1.0, 1.0)
        phi = sign * dist
        vec = (pts - closest) * sign[:, None]
        vec_norm = np.linalg.norm(vec, axis=1)
        normals = np.where(
            (vec_norm > 1e-14)[:, None],
            vec / np.maximum(vec_norm, 1e-30)[:, None],
            self.tri_normals[best_tri],
        )
        return {
            "phi": phi,
            "dist": dist,
            "inside": is_inside,
            "closest": closest,
            "normals": normals,
            "tri_ids": best_tri,
            "bary": bary,
        }

    def indicator(self, phi: np.ndarray, eps: float | None = None) -> np.ndarray:
        """C1-smooth Brinkman mask chi in [0, 1] (1 inside solid, 0 in fluid)."""
        width = float(eps if eps is not None else (self.eps or 0.05))
        if width <= 0.0:
            raise ValueError("Indicator smoothing width eps must be positive")
        z = np.clip(np.asarray(phi, dtype=float) / width, -30.0, 30.0)
        return 0.5 * (1.0 - np.tanh(z))

    def dindicator_dphi(self, phi: np.ndarray, eps: float | None = None) -> np.ndarray:
        """Exact derivative d(chi)/d(phi) = -sech^2(phi/eps) / (2*eps)."""
        width = float(eps if eps is not None else (self.eps or 0.05))
        if width <= 0.0:
            raise ValueError("Indicator smoothing width eps must be positive")
        z = np.clip(np.asarray(phi, dtype=float) / width, -30.0, 30.0)
        t = np.tanh(z)
        return -(1.0 - t * t) / (2.0 * width)

    def vjp_surface(
        self, dL_dphi: np.ndarray, query_data: dict[str, np.ndarray]
    ) -> np.ndarray:
        """Pull SDF sensitivities dL/d(phi) back to unique surface vertices (N_nodes, 3)."""
        dphi = np.asarray(dL_dphi, dtype=float)
        normals = query_data["normals"]
        tri_ids = query_data["tri_ids"]
        bary = query_data["bary"]
        # Moving closest point along outward normal reduces phi symmetrically: d(phi)/d(q) = -n
        dL_dq = -dphi[:, None] * normals
        grad_nodes = np.zeros_like(self.nodes)
        for k in range(3):
            np.add.at(grad_nodes, self.tri_ids[tri_ids, k], dL_dq * bary[:, k : k + 1])
        return grad_nodes
