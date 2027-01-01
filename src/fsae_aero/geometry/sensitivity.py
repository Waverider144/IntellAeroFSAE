"""Reverse the builder at fixed root, cut topology, donors and wet set."""

from __future__ import annotations

from typing import Any
import numpy as np
from .cutcell_builder import _facets, _locate, _moments, _sum
from ..physics.kernel_eval import evaluate


def _project(n: np.ndarray, b: np.ndarray) -> np.ndarray:
    return b - n * np.sum(n * b, axis=1, keepdims=True)


class CutCellVJP:
    """Replay clipping once per linearization. Inputs follow the Surface order."""

    def __init__(
        self,
        surface: Any,
        mesh: Any,
        *,
        cuda: bool = False,
        precision: str = "f64",
    ) -> None:
        self.opts = dict(cuda=cuda, precision=precision)
        self.m = m = mesh
        self.h = h = min(m.dx)
        self.tape = []
        grid = (surface.triangles - m.origin) / h
        grid = np.where(abs(grid - grid.round()) < 1e-12, grid.round(), grid)
        size = np.rint(m.dx / h).astype(int)
        anchor = np.rint((m.centers - m.origin) / h - size[:, None] / 2).astype(int)
        extent = int((anchor[:, 0] + size).max())
        anchors, source, vec, area, x, x2 = _facets(
            grid, extent.bit_length() - 1, self.tape
        )
        self.fan = self.tape.pop()
        coords, idx = np.unique(anchors, axis=0, return_inverse=True)
        idx = idx.ravel()
        cut = _locate(coords + 0.5, anchor, size)
        self.wet = m.alpha[cut[idx]] > 0
        if not np.array_equal(source[self.wet], m.facet_source):
            raise ValueError("surface does not match mesh")
        self.idx, self.cut, self.vec, self.area, self.x, self.x2 = (
            idx,
            cut,
            vec,
            area,
            x,
            x2,
        )
        aperture, vol, moment = _moments(coords, idx, vec, x, x2)
        self.vol, self.moment, self.aperture = vol, moment, aperture
        # Select the same median axis as the builder.
        volumes = 0.5 * aperture.reshape(-1, 3, 2).sum(2) + _sum(idx, vec * x, len(cut))
        self.axis = volumes.argsort(axis=1)[:, 1]
        beta = np.repeat(m.alpha[:, None], 6, axis=1)
        beta[cut] = aperture
        i, j, f, _ = m.faces
        self.left = beta[i, f] <= beta[j, f ^ 1]
        self.boundary = np.column_stack(
            [anchor[:, k] + s * size == s * extent for k in range(3) for s in range(2)]
        )
        self.columns = []
        for k in range(3):
            order = np.lexsort(np.roll(coords, -k, axis=1).T)[::-1]
            col = np.delete(coords[order], k, axis=1)
            start = np.r_[0, np.flatnonzero(np.diff(col, axis=0).any(1)) + 1]
            self.columns.append(
                (order, np.repeat(start, np.diff(np.r_[start, len(order)])))
            )

    def __call__(
        self,
        *,
        alpha: float | np.ndarray = 0.0,
        beta: float | np.ndarray = 0.0,
        A_wall: float | np.ndarray = 0.0,
        n_wall: float | np.ndarray = 0.0,
        facet_area: float | np.ndarray = 0.0,
        facet_normal: float | np.ndarray = 0.0,
        facet_center: float | np.ndarray = 0.0,
        x_c: float | np.ndarray = 0.0,
    ) -> np.ndarray:
        m, h, cut, idx = self.m, self.h, self.cut, self.idx
        # Closure vector and common coarse/fine area.
        mag = m.A_wall / m.dx**2
        bv = (
            m.n_wall * (m.dx**2 * A_wall)[:, None]
            + _project(m.n_wall, n_wall) / np.where(mag > 0, mag, np.inf)[:, None]
        )
        b = np.broadcast_to(np.asarray(beta, float), m.beta.shape).copy()
        b[:, ::2] += bv
        b[:, 1::2] -= bv
        i, j, f, _ = m.faces
        ratio = (m.dx[i] / m.dx[j]) ** 2
        seed = b[i, f] + ratio * b[j, f ^ 1]
        b *= self.boundary
        np.add.at(b, (np.where(self.left, i, j), np.where(self.left, f, f ^ 1)), seed)
        b = b[cut].reshape(-1, 3, 2)
        # Centroid, volume and second moments in cell coordinates.
        vol = np.maximum(self.vol, 1e-16)[:, None]
        local = self.moment / vol
        bm = h * np.broadcast_to(x_c, m.centers.shape)[cut] * (abs(local) < 0.5) / vol
        ba = np.broadcast_to(alpha, m.alpha.shape)[cut] - np.sum(bm * local, axis=1)
        ba *= (m.alpha[cut] > 0) & (m.alpha[cut] < 1)
        dv = ba[:, None] * np.eye(3)[self.axis]
        b += 0.5 * dv[:, :, None] + bm[:, :, None] * [-0.125, 0.125]
        b *= ((self.aperture > 0) & (self.aperture < 1)).reshape(b.shape)
        wall = np.empty_like(dv)
        for k, (order, start) in enumerate(self.columns):
            pair = b[order, k]
            prefix = np.r_[0, np.cumsum(pair.sum(1))]
            wall[order, k] = prefix[start] - prefix[:-1] - pair[:, 1]
        vec = self.vec
        bg = wall[idx] + dv[idx] * self.x + 0.5 * bm[idx] * self.x2
        bx = dv[idx] * vec
        wet = self.wet
        n = m.facet_normal
        bg[wet] += (
            h * h * n * np.broadcast_to(facet_area, m.facet_area.shape)[:, None]
            + _project(n, facet_normal) / self.area[wet, None]
        )
        bx[wet] += h * np.asarray(facet_center)
        ids, count, abc = self.fan
        seeds = evaluate(
            "geom",
            np.column_stack((abc, bg, bx, 0.5 * bm[idx] * vec)),
            1.0,
            1.0,
            **self.opts,
        )
        grad = _sum(ids.ravel(), seeds.reshape(-1, 3), count)
        for parent, count, axis, a, c, delta, t in reversed(self.tape):
            g = _sum(parent, grad, count + len(a))
            grad = g[:count]
            if len(a):
                perm = np.roll(np.arange(3), -axis)
                rows = np.zeros((len(a), 18))
                rows[:, :3], rows[:, 3], rows[:, 4:7] = (
                    delta[:, perm],
                    t,
                    g[count:, perm],
                )
                back = evaluate("geom", rows, 1.0, 1.0, mode=1, **self.opts)
                for j, indices in enumerate((a, c)):
                    np.add.at(
                        grad, indices, np.roll(back[:, 3 * j : 3 * j + 3], axis, axis=1)
                    )
        return grad.reshape(-1, 3, 3) / h
