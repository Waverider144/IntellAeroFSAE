"""CAD connected-component splitting, box selection, rigid-body rig param, and binary STL export."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Any

import numpy as np
from scipy import sparse


REGIONS = ("front_wing", "rear_wing", "diffuser", "sidepod", "all")


def _array(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite array of shape {shape}, got {a.shape}")
    return a


def _classify_component(centroid: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> str:
    span = np.maximum(hi - lo, 1e-9)
    u = (centroid - lo) / span
    if u[0] <= 0.28 and u[2] <= 0.45:
        return "front_wing"
    if u[0] >= 0.70 and u[2] >= 0.45:
        return "rear_wing"
    if u[0] >= 0.65 and u[2] <= 0.35:
        return "diffuser"
    if 0.32 <= u[0] <= 0.75 and abs(u[1] - 0.5) >= 0.20:
        return "sidepod"
    return "body"


def split_connected_components(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    min_triangles: int = 4,
) -> list[dict[str, Any]]:
    """Segment a triangle mesh into connected topological shells via sparse graph."""
    verts = np.asarray(vertices, dtype=float)
    tris = np.asarray(triangles, dtype=int)
    n_verts = len(verts)
    if not len(tris) or n_verts == 0:
        return []
    r = np.concatenate((tris[:, 0], tris[:, 1], tris[:, 2], tris[:, 1], tris[:, 2], tris[:, 0]))
    c = np.concatenate((tris[:, 1], tris[:, 2], tris[:, 0], tris[:, 0], tris[:, 1], tris[:, 2]))
    adj = sparse.csr_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(n_verts, n_verts))
    n_comp, labels = sparse.csgraph.connected_components(adj, directed=False)
    tri_labels = labels[tris[:, 0]]
    lo, hi = verts.min(0), verts.max(0)

    components: list[dict[str, Any]] = []
    for cid in range(n_comp):
        t_idx = np.flatnonzero(tri_labels == cid)
        if len(t_idx) < min_triangles:
            continue
        v_idx = np.unique(tris[t_idx].ravel())
        c_verts = verts[v_idx]
        centroid = c_verts.mean(0)
        components.append(
            {
                "id": int(cid),
                "n_triangles": int(len(t_idx)),
                "n_vertices": int(len(v_idx)),
                "triangle_indices": t_idx,
                "vertex_indices": v_idx,
                "bbox_min": c_verts.min(0),
                "bbox_max": c_verts.max(0),
                "centroid": centroid,
                "tag": _classify_component(centroid, lo, hi),
            }
        )
    components.sort(key=lambda item: item["n_triangles"], reverse=True)
    return components


def select_component_box(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    region: str = "front_wing",
    bounds: Any = None,
) -> dict[str, Any]:
    """Build a 3D bounding box + vertex mask + matched topological components."""
    verts = np.asarray(vertices, dtype=float)
    tris = np.asarray(triangles, dtype=int)
    lo = verts.min(0)
    hi = verts.max(0)
    span = np.maximum(hi - lo, 1e-6)
    if bounds is not None:
        arr = np.asarray(bounds, dtype=float)
        if arr.shape == (2, 3):
            arr = arr.T
        box = _array(arr, (3, 2))
    else:
        if region not in REGIONS:
            raise ValueError(f"Unknown region '{region}'; expected one of {REGIONS}")
        if region == "front_wing":
            xf, yf, zf = (0.0, 0.28), (0.0, 1.0), (0.0, 0.45)
        elif region == "rear_wing":
            xf, yf, zf = (0.70, 1.0), (0.0, 1.0), (0.45, 1.0)
        elif region == "diffuser":
            xf, yf, zf = (0.65, 1.0), (0.0, 1.0), (0.0, 0.35)
        elif region == "sidepod":
            xf, yf, zf = (0.30, 0.75), (0.0, 1.0), (0.0, 0.65)
        else:
            xf, yf, zf = (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)
        box = np.array(
            [
                [lo[0] + xf[0] * span[0], lo[0] + xf[1] * span[0]],
                [lo[1] + yf[0] * span[1], lo[1] + yf[1] * span[1]],
                [lo[2] + zf[0] * span[2], lo[2] + zf[1] * span[2]],
            ],
            dtype=float,
        )
        # Ensure minimum positive box thickness on thin planar presets
        for ax in range(3):
            if box[ax, 1] - box[ax, 0] < 1e-3:
                mid = 0.5 * (box[ax, 0] + box[ax, 1])
                box[ax, 0], box[ax, 1] = mid - 0.05, mid + 0.05

    mask = (
        (verts[:, 0] >= box[0, 0])
        & (verts[:, 0] <= box[0, 1])
        & (verts[:, 1] >= box[1, 0])
        & (verts[:, 1] <= box[1, 1])
        & (verts[:, 2] >= box[2, 0])
        & (verts[:, 2] <= box[2, 1])
    )
    all_comps = split_connected_components(verts, tris)
    matched: list[dict[str, Any]] = []
    for comp in all_comps:
        c = comp["centroid"]
        if (
            box[0, 0] <= c[0] <= box[0, 1]
            and box[1, 0] <= c[1] <= box[1, 1]
            and box[2, 0] <= c[2] <= box[2, 1]
        ):
            matched.append(comp)
    return {
        "region": region,
        "bounds": box,
        "vertex_mask": mask,
        "components": matched,
        "n_total_components": len(all_comps),
    }


class MaskedComponentParam:
    """Rigid-body [alpha_rad, gap_m, overlap_m] parameterization of masked CAD components."""

    def __init__(
        self,
        vertices: np.ndarray,
        vertex_groups: list[np.ndarray],
        pivots: np.ndarray | None = None,
    ) -> None:
        self.reference = _array(vertices, (len(vertices), 3)).copy()
        if not len(vertex_groups):
            raise ValueError("expected at least one vertex group")
        self.groups = [np.asarray(g, dtype=int).ravel() for g in vertex_groups]
        for g in self.groups:
            if not len(g) or g.min() < 0 or g.max() >= len(self.reference):
                raise ValueError("invalid vertex index in component group")
        if pivots is None:
            self.pivots = np.vstack([self.reference[g].mean(0) for g in self.groups])
        else:
            self.pivots = _array(pivots, (len(self.groups), 3)).copy()
        self.n_design = 3 * len(self.groups)

    def eval_surface(self, x_d: np.ndarray) -> np.ndarray:
        x = _array(x_d, (self.n_design,))
        out = self.reference.copy()
        for k, (idx, pivot) in enumerate(zip(self.groups, self.pivots)):
            alpha, gap, overlap = x[3 * k : 3 * k + 3]
            c, s = np.cos(alpha), np.sin(alpha)
            rot = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
            arm = (self.reference[idx] - pivot) @ rot
            out[idx] = arm + pivot + np.array([-overlap, 0.0, gap])
        return out

    def vjp(self, x_d: np.ndarray, dL_dXs: np.ndarray) -> np.ndarray:
        x = _array(x_d, (self.n_design,))
        seed = _array(dL_dXs, self.reference.shape)
        grad = np.zeros(self.n_design, dtype=float)
        for k, (idx, pivot) in enumerate(zip(self.groups, self.pivots)):
            alpha = x[3 * k]
            c, s = np.cos(alpha), np.sin(alpha)
            rot = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
            arm = (self.reference[idx] - pivot) @ rot
            v = seed[idx]
            grad[3 * k] = float(v[:, 0] @ arm[:, 2] - v[:, 2] @ arm[:, 0])
            grad[3 * k + 1] = float(v[:, 2].sum())
            grad[3 * k + 2] = float(-v[:, 0].sum())
        return grad


def write_stl(path: Path | str, vertices: np.ndarray, triangles: np.ndarray) -> Path:
    """Write a binary STL file from finite vertices (m) and triangle indices."""
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(triangles, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("Expected (V, 3) vertices and (T, 3) triangles")
    tri_xyz = verts[tris]
    e1 = tri_xyz[:, 1] - tri_xyz[:, 0]
    e2 = tri_xyz[:, 2] - tri_xyz[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 0)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = b"IntellAero-FSAE optimized CAD surface".ljust(80, b" ")[:80]
    dtype = np.dtype([("normal", "<3f4"), ("xyz", "<f4", (3, 3)), ("attr", "<u2")])
    records = np.zeros(len(tris), dtype=dtype)
    records["normal"] = normals.astype(np.float32)
    records["xyz"] = tri_xyz.astype(np.float32)
    out.write_bytes(header + struct.pack("<I", len(tris)) + records.tobytes())
    return out
