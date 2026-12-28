"""Read triangle soups in SI units, preserving component names and open edges."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable
import numpy as np

COMPONENTS = ("front_wing", "rear_wing", "undertray", "body", "wheels", "radiator")


@dataclass(frozen=True)
class Surface:
    triangles: np.ndarray
    tags: np.ndarray


def _tag(name: str, default: str = "body") -> str:
    key = re.sub("[^a-z]", "", name.lower())
    for tag in COMPONENTS:
        if tag.replace("_", "").rstrip("s") in key:
            return tag
    return default


def _read(path: Path) -> tuple[np.ndarray | list, str | list[str]]:
    data = path.read_bytes()
    default = _tag(path.stem)
    obj = path.suffix.lower() == ".obj"
    if not obj:
        if path.suffix.lower() != ".stl":
            raise ValueError("expected STL or OBJ")
        if len(data) >= 84:
            count = int.from_bytes(data[80:84], "little")
            if 0 < count <= 50_000_000 and len(data) >= 84 + 50 * count:
                dtype = np.dtype(
                    [("normal", "<3f4"), ("xyz", "<f4", (3, 3)), ("attr", "<u2")]
                )
                return np.frombuffer(data, dtype, count, 84)["xyz"], default
    vertices, faces, tags = [], [], []
    tag = default
    for line in data.decode(errors="replace").splitlines():
        words = line.partition("#")[0].split()
        if not words:
            continue
        key = words[0].lower()
        if key in ("solid", "o", "g"):
            tag = _tag("".join(words[1:]), default)
        elif key == ("v" if obj else "vertex"):
            vertices.append([float(v) for v in words[1:4]])
            if not obj and len(vertices) == 3:
                faces.append(vertices)
                tags.append(tag)
                vertices = []
        elif obj and key == "f":
            ids = [int(x.split("/")[0]) for x in words[1:]]
            n_verts = len(vertices)
            polygon = []
            for idx in ids:
                if idx == 0 or idx > n_verts or idx < -n_verts:
                    raise ValueError("invalid OBJ vertex index")
                polygon.append(vertices[idx - 1 if idx > 0 else idx])
            for j in range(2, len(polygon)):
                faces.append([polygon[0], polygon[j - 1], polygon[j]])
                tags.append(tag)
    return faces, tags


def _orient(ids, triangles):
    """Propagate consistent winding across two-sided edges, per connected shell."""
    edges = {}
    for i, (a, b, c) in enumerate(ids):
        for x, y in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(x, y), max(x, y)), []).append((i, x < y))
    graph = [[] for _ in ids]
    for pair in edges.values():
        if len(pair) == 2:
            (i, a), (j, b) = pair
            graph[i].append((j, a == b))
            graph[j].append((i, a == b))
    flip = {}
    for root in range(len(ids)):
        if root in flip:
            continue
        flip[root] = False
        shell = [root]
        for i in shell:
            for j, reverse in graph[i]:
                if j not in flip:
                    flip[j] = flip[i] ^ reverse
                    shell.append(j)
        t = triangles[shell]
        mask = [flip[i] for i in shell]
        t[mask] = t[mask, ::-1]
        a, b, c = (t - t.mean((0, 1))).transpose(1, 0, 2)
        triangles[shell] = t[:, ::-1] if (a * np.cross(b, c)).sum() < 0 else t


def from_triangles(
    triangles: np.ndarray,
    tags: str | np.ndarray = "body",
    *,
    units: str = "m",
    ride_height: float | None = None,
) -> Surface:
    t = np.asarray(triangles, float).reshape(-1, 3, 3)
    labels = np.broadcast_to(tags, (len(t),))
    valid = np.isfinite(t).all((1, 2))
    t, labels = t[valid], labels[valid]
    a, b, c = t.transpose(1, 0, 2)
    valid = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0
    t, labels = t[valid], labels[valid]
    if not len(t):
        raise ValueError("no nondegenerate triangles")
    _, ids = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    keep = np.sort(np.unique(np.sort(ids, axis=1), axis=0, return_index=True)[1])
    t = t[keep]
    _orient(ids[keep], t)
    if units == "auto":
        # Split metre and millimetre scale ranges in log space.
        units = "mm" if np.ptp(t, axis=(0, 1)).max() > np.sqrt(5 * 1000) else "m"
    t *= {"m": 1.0, "mm": 0.001}[units]
    if ride_height is not None:
        t[:, :, 2] += ride_height - t[:, :, 2].min()
    return Surface(t, labels[keep])


def load(
    path: str | Path | Iterable[str | Path],
    *,
    units: str = "auto",
    ride_height: float | None = 0.0,
    component: str | None = None,
) -> Surface:
    """Load one or more files in a common frame. None preserves the CAD datum."""
    parts = [
        _read(Path(p)) for p in ([path] if isinstance(path, (str, Path)) else path)
    ]
    tags = np.concatenate([np.broadcast_to(tag, (len(t),)) for t, tag in parts])
    return from_triangles(
        np.concatenate([t for t, _ in parts]),
        tags if component is None else component,
        units=units,
        ride_height=ride_height,
    )
