"""Sparse displacement transfer and its work-conjugate load transfer."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


def _wendland(r):
    return np.maximum(1 - r, 0) ** 4 * (4 * r + 1)


class WendlandC2Mapper:
    """Local RBF interpolation from structural nodes to aerodynamic points.

    Solve the symmetric interpolation system on at most max_neighbors nodes
    within support_radius of each target. A constant polynomial tail enforces
    partition of unity. No extrapolation across gaps in the support is allowed.
    Fields may be scalar, (N, 3), or interleaved flat xyz vectors.
    """

    def __init__(
        self,
        structural_nodes,
        aero_nodes,
        support_radius,
        *,
        partition_of_unity=True,
        max_neighbors=16,
    ):
        xs, xa = (np.asarray(x, dtype=float) for x in (structural_nodes, aero_nodes))
        for x in (xs, xa):
            if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
                raise ValueError("Expected nonempty finite (N, 3) coordinates")
        if not np.isfinite(support_radius) or support_radius <= 0 or max_neighbors < 1:
            raise ValueError("Support radius and neighbor count must be positive")
        k = min(len(xs), max_neighbors)
        dist, indices = cKDTree(xs).query(
            xa, k=list(range(1, k + 1)), distance_upper_bound=support_radius
        )
        counts = (dist < support_radius).sum(axis=1)
        if np.any(counts == 0):
            raise ValueError("Uncovered aerodynamic nodes, increase support_radius")
        # A coincident target needs only the corresponding unit row.
        counts[dist[:, 0] == 0] = 1
        weights = np.zeros_like(dist)
        for n in np.unique(counts):
            group = np.flatnonzero(counts == n)
            size = n + int(partition_of_unity)
            # Bound scratch storage for the dense local systems.
            batch = max(1, 262144 // size**2)
            for start in range(0, len(group), batch):
                rows = group[start : start + batch]
                points = xs[indices[rows, :n]]
                delta = points[:, :, None] - points[:, None, :]
                system = np.ones((len(rows), size, size))
                system[:, :n, :n] = _wendland(
                    np.linalg.norm(delta, axis=-1) / support_radius
                )
                rhs = np.ones((len(rows), size, 1))
                rhs[:, :n, 0] = _wendland(dist[rows, :n] / support_radius)
                if partition_of_unity:
                    system[:, n, n] = 0
                weights[rows, :n] = np.linalg.solve(system, rhs)[:, :n, 0]
        valid = np.arange(k) < counts[:, None]
        offsets = np.r_[0, counts.cumsum()]
        self.H = csr_matrix(
            (weights[valid], indices[valid], offsets), shape=(len(xa), len(xs))
        )

    @staticmethod
    def _apply(matrix, field):
        v = np.asarray(field)
        n = matrix.shape[1]
        if v.shape == (3 * n,):
            return (matrix @ v.reshape(n, 3)).ravel()
        if v.shape not in ((n,), (n, 1), (n, 3)):
            raise ValueError(f"Expected scalar or xyz values for {n} nodes")
        return matrix @ v

    def apply_H(self, v):
        return self._apply(self.H, v)

    def apply_H_T(self, v):
        return self._apply(self.H.T, v)

    def map_displacement(self, u_s):
        return self.apply_H(u_s)

    def map_force(self, f_a):
        return self.apply_H_T(f_a)

    def virtual_work_error(self, u_s, f_a):
        aero = np.vdot(self.apply_H(u_s), f_a)
        solid = np.vdot(u_s, self.apply_H_T(f_a))
        return float(abs(aero - solid) / max(abs(aero), 1e-30))
