"""Weighted 3D Morton Space-Filling Curve (SFC) partitioning for Cut-Cell / IBM / Overset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import compat


@dataclass(frozen=True)
class PartitionResult:
    part_ids: np.ndarray
    n_parts: int
    edge_cut: int
    load_imbalance: float
    backend_used: str
    part_weights: np.ndarray


def compute_cell_weights(
    n_cells: int,
    *,
    cut_mask: np.ndarray | None = None,
    band_mask: np.ndarray | None = None,
    fringe_mask: np.ndarray | None = None,
    w_cut: float = 4.0,
    w_band: float = 2.0,
    w_fringe: float = 2.0,
) -> np.ndarray:
    """Assign heterogeneous computational cost weights for Cut-Cell, WM-IBM, and Overset."""
    w = np.ones(int(n_cells), dtype=np.float64)
    if cut_mask is not None:
        w = np.where(np.asarray(cut_mask, dtype=bool), np.maximum(w, float(w_cut)), w)
    if band_mask is not None:
        w = np.where(np.asarray(band_mask, dtype=bool), np.maximum(w, float(w_band)), w)
    if fringe_mask is not None:
        w = np.where(np.asarray(fringe_mask, dtype=bool), np.maximum(w, float(w_fringe)), w)
    return w


def _morton_codes_3d(centers: np.ndarray) -> np.ndarray:
    """Quantize 3D cell centers to 10-bit-per-axis 30-bit Morton Z-order keys."""
    pts = np.asarray(centers, dtype=float)
    lo = pts.min(0)
    span = np.maximum(pts.max(0) - lo, 1e-12)
    q = np.clip(np.floor(((pts - lo) / span) * 1023.0), 0, 1023).astype(np.uint64)

    def _expand_10bits(v: np.ndarray) -> np.ndarray:
        x = v & np.uint64(0x3FF)
        x = (x | (x << np.uint64(16))) & np.uint64(0xFF0000FF)
        x = (x | (x << np.uint64(8))) & np.uint64(0xF00F00F00F00F)
        x = (x | (x << np.uint64(4))) & np.uint64(0x30C30C30C30C30C3)
        x = (x | (x << np.uint64(2))) & np.uint64(0x9249249249249249)
        return x

    return _expand_10bits(q[:, 0]) | (_expand_10bits(q[:, 1]) << np.uint64(1)) | (_expand_10bits(q[:, 2]) << np.uint64(2))


def weighted_sfc_partition(
    centers: np.ndarray,
    n_parts: int,
    *,
    weights: np.ndarray | None = None,
    octants: Any = None,
    adjacency: tuple[np.ndarray, np.ndarray] | None = None,
) -> PartitionResult:
    """Partition cells along a 3D Morton SFC with greedy cumulative-weight splitting."""
    n = int(len(centers))
    p = max(1, int(n_parts))
    w = (
        np.ones(n, dtype=np.float64)
        if weights is None
        else np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    )
    if p == 1 or n <= 1:
        part_ids = np.zeros(n, dtype=np.int32)
        return PartitionResult(
            part_ids=part_ids,
            n_parts=p,
            edge_cut=0,
            load_imbalance=1.0,
            backend_used="morton_sfc",
            part_weights=np.array([float(w.sum())] + [0.0] * (p - 1)),
        )

    if octants is not None and len(octants) == n:
        keys = np.asarray(
            [compat.octree.morton_key_3d(o.x, o.y, o.z) for o in octants], dtype=np.uint64
        )
        order = np.argsort(keys, kind="stable")
    else:
        keys = _morton_codes_3d(centers)
        order = np.argsort(keys, kind="stable")

    # Optimal prefix-sum split along SFC
    w_ord = w[order]
    prefix = np.cumsum(w_ord)
    total_w = float(prefix[-1])
    part_ids = np.zeros(n, dtype=np.int32)
    # Place cutpoints at prefix indices closest to k * total_w / p while leaving >=1 cell per part
    cuts = [0]
    for k in range(1, p):
        target = total_w * (k / p)
        idx = int(np.searchsorted(prefix, target, side="left"))
        # Pick whichever of idx-1 or idx minimizes weight mismatch within valid range
        lo_idx = cuts[-1] + 1
        hi_idx = n - (p - k)
        idx = max(lo_idx, min(hi_idx, idx))
        if idx > lo_idx and abs(prefix[idx - 1] - target) < abs(prefix[idx] - target):
            idx -= 1
        cuts.append(idx)
    cuts.append(n)
    for rank in range(p):
        part_ids[order[cuts[rank] : cuts[rank + 1]]] = rank

    part_weights = np.bincount(part_ids, weights=w, minlength=p).astype(np.float64)
    mean_w = max(float(np.mean(part_weights)), 1e-12)
    imbalance = float(np.max(part_weights) / mean_w)

    edge_cut = 0
    if adjacency is not None:
        fi, fj = adjacency
        edge_cut = int(np.sum(part_ids[fi] != part_ids[fj]))

    return PartitionResult(
        part_ids=part_ids,
        n_parts=p,
        edge_cut=edge_cut,
        load_imbalance=imbalance,
        backend_used="morton_sfc",
        part_weights=part_weights,
    )
