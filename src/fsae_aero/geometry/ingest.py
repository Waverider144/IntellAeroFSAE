"""Read triangle soups in SI units, preserving component names and open edges."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import struct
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


def _read_cgr_varint(buf: bytes, pos: int) -> tuple[int, int]:
    b = buf[pos]
    if b == 0xFF:
        return struct.unpack_from("<I", buf, pos + 1)[0], pos + 5
    return b, pos + 1


def _locate_cgr_main_stream(data: bytes) -> bytes:
    """Extract the embedded CGR MainDataStream from a V5_CFV2 container."""
    search_from = 0
    while True:
        pos = data.find(b"V5_CFV2\x00", search_from)
        if pos < 0:
            break
        search_from = pos + 8
        if pos + 16 > len(data):
            continue
        rel_dir_off, dir_len = struct.unpack_from(">II", data, pos + 8)
        abs_dir = pos + rel_dir_off
        if rel_dir_off == 0 or abs_dir + dir_len > len(data):
            continue
        dir_bytes = data[abs_dir : abs_dir + dir_len]
        if "MainDataStream".encode("utf-16le") not in dir_bytes:
            continue
        marker = "MainDataStream\x00\x00".encode("utf-16le")
        best_range: tuple[int, int] | None = None
        m_pos = 0
        while True:
            idx = dir_bytes.find(marker, m_pos)
            if idx < 0:
                break
            m_pos = idx + len(marker)
            rec = dir_bytes[m_pos : m_pos + 112]
            # Locate the trailing (0x00000002, offset, size, size) tuple.
            tail_pos = rec.rfind(b"\x00\x00\x00\x02")
            if tail_pos >= 0 and tail_pos + 16 <= len(rec):
                s_off, s_len, _ = struct.unpack_from(">III", rec, tail_pos + 4)
                if 64 <= s_len <= rel_dir_off and s_off + s_len <= rel_dir_off:
                    if best_range is None or s_len > best_range[1]:
                        best_range = (s_off, s_len)
        if best_range is not None:
            s_off, s_len = best_range
            return data[pos + s_off : pos + s_off + s_len]
    raise ValueError("No readable CGR MainDataStream found in V5_CFV2 file")


def _parse_cgr_faces(buf: bytes, pos: int, n_faces: int, verts: np.ndarray) -> np.ndarray:
    """Decode CATIA CGR triangle, strip, and fan index records into (N, 3, 3)."""
    p = pos
    ind_chunks: list[np.ndarray] = []
    strip_chunks: list[tuple[np.ndarray, bool]] = []
    fan_chunks: list[np.ndarray] = []
    for _ in range(n_faces):
        b0 = buf[p]
        flags = buf[p + 1]
        p += 2
        if b0 != 0x01:
            raise ValueError(f"Unsupported CGR face record opcode 0x{b0:02x}")
        n_ind = 0
        n_strips = 0
        n_fans = 0
        if flags & 0x01:
            n_ind, p = _read_cgr_varint(buf, p)
        if flags & 0x02:
            n_strips, p = _read_cgr_varint(buf, p)
        if flags & 0x04:
            n_fans, p = _read_cgr_varint(buf, p)
        total_idx, p = _read_cgr_varint(buf, p)
        if flags & 0x08:
            p += 12  # planar normal (3 x float32)
        strip_lens = []
        for _ in range(n_strips):
            sl, p = _read_cgr_varint(buf, p)
            strip_lens.append(sl)
        fan_lens = []
        for _ in range(n_fans):
            fl, p = _read_cgr_varint(buf, p)
            fan_lens.append(fl)
        width = 3 if (flags & 0x40) else 2
        end = p + total_idx * width
        raw = np.frombuffer(buf, dtype=np.uint8, count=total_idx * width, offset=p).reshape(
            total_idx, width
        )
        if width == 3:
            idx = (
                (raw[:, 0].astype(np.int64) << 16)
                | (raw[:, 1].astype(np.int64) << 8)
                | raw[:, 2].astype(np.int64)
            )
        else:
            idx = (raw[:, 0].astype(np.int64) << 8) | raw[:, 1].astype(np.int64)
        p = end
        cur = 0
        if n_ind:
            ind_chunks.append(idx[cur : cur + 3 * n_ind].reshape(n_ind, 3))
            cur += 3 * n_ind
        for sl in strip_lens:
            s = idx[cur : cur + sl]
            cur += sl
            if sl >= 3:
                strip_chunks.append((s, False))
        for fl in fan_lens:
            f = idx[cur : cur + fl]
            cur += fl
            if fl >= 3:
                fan_chunks.append(f)

    tri_idx_parts: list[np.ndarray] = list(ind_chunks)
    for s, _ in strip_chunks:
        k = len(s) - 2
        a = s[:-2].copy()
        b = s[1:-1].copy()
        c = s[2:].copy()
        odd = np.arange(k) % 2 == 1
        a[odd], b[odd] = b[odd], a[odd]
        tri_idx_parts.append(np.column_stack((a, b, c)))
    for f in fan_chunks:
        v0 = np.full(len(f) - 2, f[0], dtype=np.int64)
        tri_idx_parts.append(np.column_stack((v0, f[1:-1], f[2:])))

    if not tri_idx_parts:
        raise ValueError("CGR face section contained no triangles")
    tri_indices = np.concatenate(tri_idx_parts, axis=0)
    if tri_indices.max() >= len(verts):
        raise ValueError("CGR triangle index exceeds vertex array")
    return verts[tri_indices].astype(np.float64)


def _parse_v5_cfv2_cgr(data: bytes) -> np.ndarray:
    """Decode tessellated triangles from a CATIA V5 (.CATPart / .cgr) file."""
    mds = _locate_cgr_main_stream(data)
    # Locate the 3DRep vertex header starting with ff ff 02 00 01.
    marker = mds.find(b"\xff\xff\x02\x00\x01")
    if marker < 0:
        raise ValueError("CGR tessellation vertex block not found")
    p = marker + 5
    n_verts, p = _read_cgr_varint(mds, p)
    _n_normals, p = _read_cgr_varint(mds, p)
    if n_verts <= 0:
        raise ValueError("CGR mesh contains zero vertices")
    # Skip 4 bytes of attribute/texture count (00 00 00 00) before the 2-bit code table.
    p += 4
    n_mask_bytes = (n_verts + 3) // 4
    mask_raw = np.frombuffer(mds, dtype=np.uint8, count=n_mask_bytes, offset=p)
    p += n_mask_bytes
    codes = np.stack(
        (mask_raw & 3, (mask_raw >> 2) & 3, (mask_raw >> 4) & 3, (mask_raw >> 6) & 3),
        axis=1,
    ).ravel()[:n_verts]

    n_floats, p = _read_cgr_varint(mds, p)
    counts = np.array([3, 0, 1, 2], dtype=np.int64)[codes]
    offsets = np.empty(n_verts + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    if int(offsets[-1]) != n_floats:
        raise ValueError(
            f"CGR vertex code table mismatch: expected {offsets[-1]} floats, got {n_floats}"
        )

    floats = np.frombuffer(mds, dtype="<f4", count=n_floats, offset=p)
    p += 4 * n_floats

    idx = np.arange(n_verts)
    has_x = codes == 0
    has_y = (codes == 0) | (codes == 3)
    has_z = codes != 1
    x_vals = np.empty(n_verts, dtype=np.float32)
    y_vals = np.empty(n_verts, dtype=np.float32)
    z_vals = np.empty(n_verts, dtype=np.float32)
    x_vals[has_x] = floats[offsets[:-1][has_x]]
    x_vals = x_vals[np.maximum.accumulate(np.where(has_x, idx, 0))]
    y_off = offsets[:-1] + (codes == 0).astype(np.int64)
    y_vals[has_y] = floats[y_off[has_y]]
    y_vals = y_vals[np.maximum.accumulate(np.where(has_y, idx, 0))]
    z_off = offsets[:-1] + np.where(codes == 0, 2, np.where(codes == 3, 1, 0))
    z_vals[has_z] = floats[z_off[has_z]]
    z_vals = z_vals[np.maximum.accumulate(np.where(has_z, idx, 0))]
    verts = np.column_stack((x_vals, y_vals, z_vals))

    # Skip quantized normal table and locate face section header (00 04 02 0a).
    n_norm_i16, p = _read_cgr_varint(mds, p)
    p += 2 * n_norm_i16
    face_sig = mds.find(b"\x00\x04\x02\x0a", p)
    if face_sig < 0:
        raise ValueError("CGR face section header not found")
    n_faces, face_start = _read_cgr_varint(mds, face_sig + 4)
    return _parse_cgr_faces(mds, face_start, n_faces, verts)


def decimate_triangles(triangles: np.ndarray, max_triangles: int) -> np.ndarray:
    """Cluster vertices on a uniform 3D grid to cap triangle count while preserving shape."""
    t = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    if max_triangles <= 0:
        raise ValueError("max_triangles must be positive")
    if len(t) <= max_triangles:
        return t
    lo = t.min((0, 1))
    span = np.maximum(np.ptp(t, axis=(0, 1)), 1e-9)
    # Iteratively refine grid resolution from target triangle budget.
    res = max(8, int(round(np.sqrt(max_triangles) * 1.1)))
    best = t
    for _ in range(6):
        pts = t.reshape(-1, 3)
        q = np.floor((pts - lo) / span * res).astype(np.int64)
        uniq, inv = np.unique(q, axis=0, return_inverse=True)
        sums = np.zeros((len(uniq), 3), dtype=np.float64)
        np.add.at(sums, inv, pts)
        counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        centers = sums / counts[:, None]
        tri_ids = inv.reshape(-1, 3)
        valid = (
            (tri_ids[:, 0] != tri_ids[:, 1])
            & (tri_ids[:, 1] != tri_ids[:, 2])
            & (tri_ids[:, 0] != tri_ids[:, 2])
        )
        tri_ids = tri_ids[valid]
        if not len(tri_ids):
            res *= 2
            continue
        _, keep = np.unique(np.sort(tri_ids, axis=1), axis=0, return_index=True)
        cand = centers[tri_ids[np.sort(keep)]]
        best = cand
        if len(best) <= max_triangles:
            break
        ratio = np.sqrt(max_triangles / max(len(best), 1))
        res = max(4, int(res * max(0.45, ratio * 0.85)))
    if len(best) > max_triangles:
        step = max(1, int(np.ceil(len(best) / max_triangles)))
        best = best[::step][:max_triangles]
    return best


_MAX_CAD_FILE_BYTES = 512 * 1024 * 1024


def _read(path: Path, *, max_file_bytes: int = _MAX_CAD_FILE_BYTES) -> tuple[np.ndarray | list, str | list[str]]:
    file_size = int(path.stat().st_size)
    if file_size > int(max_file_bytes):
        raise ValueError(
            f"CAD file {path.name!r} exceeds size budget ({file_size} > {int(max_file_bytes)} bytes)"
        )
    data = path.read_bytes()
    default = _tag(path.stem)
    suffix = path.suffix.lower()
    if suffix in (".catpart", ".cgr"):
        return _parse_v5_cfv2_cgr(data), default
    obj = suffix == ".obj"
    if not obj:
        if suffix != ".stl":
            raise ValueError("expected STL, OBJ, CATPart, or CGR")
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
    orient: bool = True,
    max_triangles: int | None = None,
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
    if max_triangles is not None and len(t) > max_triangles:
        uniq_tags = np.unique(labels)
        if len(uniq_tags) <= 1:
            default_label = str(labels[0]) if len(labels) else "body"
            t = decimate_triangles(t, max_triangles)
            labels = np.full(len(t), default_label, dtype=object)
        else:
            t_parts: list[np.ndarray] = []
            lbl_parts: list[np.ndarray] = []
            rem_quota = int(max_triangles)
            n_total = len(t)
            for idx_u, tag_val in enumerate(uniq_tags):
                mask_k = labels == tag_val
                t_k = t[mask_k]
                if idx_u == len(uniq_tags) - 1:
                    q_k = max(1, rem_quota)
                else:
                    q_k = max(1, min(rem_quota - (len(uniq_tags) - 1 - idx_u), int(round(max_triangles * len(t_k) / n_total))))
                dec_k = decimate_triangles(t_k, q_k) if len(t_k) > q_k else t_k
                t_parts.append(dec_k)
                lbl_parts.append(np.full(len(dec_k), str(tag_val), dtype=object))
                rem_quota = max(1, rem_quota - len(dec_k))
            t = np.concatenate(t_parts, axis=0)
            labels = np.concatenate(lbl_parts, axis=0)
        keep = np.arange(len(t))
        if orient and len(t) <= 50_000:
            _, ids = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
            _orient(ids.reshape(-1, 3), t)
    else:
        if orient and len(t) <= 50_000:
            _, ids = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
            ids = ids.reshape(-1, 3)
            keep = np.sort(
                np.unique(np.sort(ids, axis=1), axis=0, return_index=True)[1]
            )
            t = t[keep]
            _orient(ids[keep], t)
        else:
            keep = np.arange(len(t))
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
    orient: bool = True,
    max_triangles: int | None = None,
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
        orient=orient,
        max_triangles=max_triangles,
    )
