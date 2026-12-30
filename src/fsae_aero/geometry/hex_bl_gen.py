"""Automated body-fitted Multi-Strand / structured Hex-BL generator for Overset CFD."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..overset.assembly import OversetZone
from ..workflows.report import write_vtu
from .ingest import Surface


@dataclass(frozen=True)
class StrandHexBLConfig:
    """Configuration for automated Multi-Strand / isoparametric Hex-BL extrusion."""

    n_layers: int = 8
    first_layer_height: float | None = None
    target_yplus: float = 15.0
    reynolds: float = 5e5
    chord: float = 0.5
    growth_ratio: float = 1.22
    max_thickness: float = 0.04
    sharp_angle_deg: float = 45.0
    slot_safety_margin: float = 0.0015
    include_tags: tuple[str, ...] | None = None
    ground_z: float | None = None
    implicit_coords: bool = False
    ensure_outward: bool = True
    conformal_sharp_fan: bool = True
    max_fan_subdivisions: int = 2


def estimate_first_layer_height(cfg: StrandHexBLConfig) -> float:
    """Estimate first-cell height from flat-plate turbulent skin friction."""
    if cfg.first_layer_height is not None:
        return float(cfg.first_layer_height)
    cf = 0.058 * (max(cfg.reynolds, 1e3) ** -0.2)
    u_tau_ratio = np.sqrt(0.5 * cf)
    dy1 = (cfg.target_yplus * cfg.chord) / max(cfg.reynolds * u_tau_ratio, 1e-6)
    return float(np.clip(dy1, 1e-5, 0.01))


def compute_stretching(cfg: StrandHexBLConfig) -> np.ndarray:
    """Return 1D wall-normal station distances s[0..n_layers] with s[0] = 0."""
    n = max(1, int(cfg.n_layers))
    dy1 = estimate_first_layer_height(cfg)
    r = max(1.0, float(cfg.growth_ratio))
    dh = dy1 * (r ** np.arange(n, dtype=float))
    s = np.concatenate([[0.0], np.cumsum(dh)])
    if s[-1] > cfg.max_thickness and s[-1] > 0.0:
        s *= float(cfg.max_thickness) / float(s[-1])
    return s


def _wedge_jacobian(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, q0: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> float:
    """Minimum corner determinant across 6 corners of a linear triangular prism."""
    dets = (
        np.dot(np.cross(p1 - p0, p2 - p0), q0 - p0),
        np.dot(np.cross(p2 - p1, p0 - p1), q1 - p1),
        np.dot(np.cross(p0 - p2, p1 - p2), q2 - p2),
        np.dot(np.cross(q1 - q0, q2 - q0), q0 - p0),
        np.dot(np.cross(q2 - q1, q0 - q1), q1 - p1),
        np.dot(np.cross(q0 - q2, q1 - q2), q2 - p2),
    )
    return float(min(dets))


def _wedge_volume(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, q0: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> float:
    """Signed volume of triangular prism using average base/top signed tetrahedra."""
    n_bot = np.cross(p1 - p0, p2 - p0)
    n_top = np.cross(q1 - q0, q2 - q0)
    h_vec = (q0 + q1 + q2 - p0 - p1 - p2) / 3.0
    return float(0.5 * np.dot(0.5 * (n_bot + n_top), h_vec))


@dataclass
class StrandHexBLMesh:
    """Body-fitted Multi-Strand / structured Hex-BL mesh ready for Overset & VTU export."""

    root_xyz: np.ndarray
    normal_xyz: np.ndarray
    s_dist: np.ndarray
    k_clip: np.ndarray
    points: np.ndarray
    hexes_vtk: np.ndarray
    cell_centers: np.ndarray
    cell_volumes: np.ndarray
    cell_dx: np.ndarray
    wall_distance: np.ndarray
    face_of_cell: np.ndarray
    layer_of_cell: np.ndarray
    faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    metrics: np.ndarray
    wall_faces: dict[str, np.ndarray]
    outer_boundary_cells: np.ndarray
    qa: dict[str, Any]
    _tri_bot: np.ndarray | None = None
    _corner_normals: np.ndarray | None = None
    _macro_h: np.ndarray | None = None

    def memory_bytes(self) -> int:
        """Total bytes occupied by stored coordinate, connectivity, and solver arrays."""
        arrs = [
            self.root_xyz,
            self.normal_xyz,
            self.s_dist,
            self.k_clip,
            self.points,
            self.hexes_vtk,
            self.cell_centers,
            self.cell_volumes,
            self.cell_dx,
            self.wall_distance,
            self.face_of_cell,
            self.layer_of_cell,
        ]
        return int(sum(int(a.nbytes) for a in arrs))

    def materialize_vtk(self) -> tuple[np.ndarray, np.ndarray]:
        """Expand implicit 1D strand descriptors into explicit VTK points and hex connectivity."""
        if len(self.points) and len(self.hexes_vtk):
            return self.points, self.hexes_vtk
        if self._tri_bot is None or self._corner_normals is None or self._macro_h is None:
            raise ValueError("Implicit strand metadata missing; cannot materialize VTK mesh")
        pts_list: list[np.ndarray] = []
        hex_list: list[list[int]] = []
        pt_offset = 0
        for fi in range(len(self.k_clip)):
            kc = int(self.k_clip[fi])
            h_f = float(self._macro_h[fi])
            p_bot = self._tri_bot[fi]
            p_top = p_bot + h_f * self._corner_normals[fi]
            t_nodes = (
                np.linspace(0.0, 1.0, kc + 1)
                if h_f <= 0.0
                else self.s_dist[: kc + 1] / max(float(self.s_dist[kc]), 1e-30)
            )
            ring_base = pt_offset
            for k in range(kc + 1):
                tk = float(t_nodes[k])
                pts_list.append((1.0 - tk) * p_bot + tk * p_top)
            pt_offset += 3 * (kc + 1)
            for k in range(kc):
                b = ring_base + 3 * k
                t_i = ring_base + 3 * (k + 1)
                hex_list.append([b, b + 1, b + 2, b + 2, t_i, t_i + 1, t_i + 2, t_i + 2])
        self.points = np.vstack(pts_list)
        self.hexes_vtk = np.asarray(hex_list, dtype=np.int64)
        return self.points, self.hexes_vtk

    def to_overset_zone(
        self, name: str = "front_wing_bl", *, priority: int = 10
    ) -> OversetZone:
        """Package StrandHexBLMesh as a body-fitted foreground OversetZone."""
        if len(self.points):
            bbox = (self.points.min(0), self.points.max(0))
        else:
            pad = 0.65 * self.cell_dx[:, None]
            bbox = ((self.cell_centers - pad).min(0), (self.cell_centers + pad).max(0))
        return OversetZone(
            name=name,
            centers=self.cell_centers,
            volumes=self.cell_volumes,
            dx=self.cell_dx,
            faces=self.faces,
            metrics=self.metrics,
            boundary=[],
            wall_faces=self.wall_faces,
            outer_boundary_cells=self.outer_boundary_cells,
            wall_distance=self.wall_distance,
            priority=priority,
            origin=None,
            bbox=bbox,
            strand_meta={
                "face_of_cell": self.face_of_cell,
                "layer_of_cell": self.layer_of_cell,
                "k_clip": self.k_clip,
                "s_dist": self.s_dist,
            },
        )

    def transform_rigid(
        self,
        *,
        pitch_deg: float = 0.0,
        dz: float = 0.0,
        dx: float = 0.0,
        pivot: tuple[float, float, float] | np.ndarray | None = None,
        name: str = "front_wing_bl",
        priority: int = 10,
    ) -> "StrandHexBLMesh":
        """Return rigidly rotated/translated copy without any remeshing."""
        piv = (
            np.asarray(pivot, dtype=float)
            if pivot is not None
            else self.root_xyz.mean(0)
        )
        theta = np.deg2rad(float(pitch_deg))
        c_t, s_t = np.cos(theta), np.sin(theta)
        # Pitch nose-down (-Z forward, +Z aft) about Y-axis
        R = np.array([[c_t, 0.0, s_t], [0.0, 1.0, 0.0], [-s_t, 0.0, c_t]], dtype=float)
        shift = np.array([float(dx), 0.0, float(dz)], dtype=float)

        def _xform(arr: np.ndarray) -> np.ndarray:
            return ((arr - piv) @ R.T) + piv + shift

        fi, fj, fdir, farea = self.faces
        axis_map = []
        vecs = np.zeros((len(fdir), 3), dtype=float)
        ax_i = np.abs(fdir) - 1
        sgn_i = np.where(fdir > 0, 1.0, -1.0)
        vecs[np.arange(len(fdir)), ax_i] = sgn_i * farea
        vecs_rot = vecs @ R.T

        new_fi, new_fj, new_dir, new_area, new_d, new_lm = [], [], [], [], [], []
        for idx in range(len(fi)):
            vr = vecs_rot[idx]
            d_old = float(self.metrics[idx, 1])
            lm_old = float(self.metrics[idx, 2])
            for k in range(3):
                if abs(vr[k]) > 1e-14:
                    new_fi.append(int(fi[idx]))
                    new_fj.append(int(fj[idx]))
                    new_dir.append((k + 1) * (1 if vr[k] > 0 else -1))
                    new_area.append(abs(float(vr[k])))
                    new_d.append(d_old)
                    new_lm.append(lm_old)

        if new_fi:
            fa_arr = np.asarray(new_area, dtype=float)
            faces_new = (
                np.asarray(new_fi, dtype=np.int32),
                np.asarray(new_fj, dtype=np.int32),
                np.asarray(new_dir, dtype=np.int32),
                fa_arr,
            )
            metrics_new = np.column_stack(
                [fa_arr, np.asarray(new_d, dtype=float), np.asarray(new_lm, dtype=float)]
            )
        else:
            faces_new = self.faces
            metrics_new = self.metrics.copy()

        wf_new = {
            "cell": self.wall_faces["cell"].copy(),
            "normal": self.wall_faces["normal"] @ R.T,
            "distance": self.wall_faces["distance"].copy(),
            "area": self.wall_faces["area"].copy(),
        }
        return StrandHexBLMesh(
            root_xyz=_xform(self.root_xyz),
            normal_xyz=self.normal_xyz @ R.T,
            s_dist=self.s_dist.copy(),
            k_clip=self.k_clip.copy(),
            points=_xform(self.points),
            hexes_vtk=self.hexes_vtk.copy(),
            cell_centers=_xform(self.cell_centers),
            cell_volumes=self.cell_volumes.copy(),
            cell_dx=self.cell_dx.copy(),
            wall_distance=self.wall_distance.copy(),
            face_of_cell=self.face_of_cell.copy(),
            layer_of_cell=self.layer_of_cell.copy(),
            faces=faces_new,
            metrics=metrics_new,
            wall_faces=wf_new,
            outer_boundary_cells=self.outer_boundary_cells.copy(),
            qa=dict(self.qa),
            _tri_bot=None if self._tri_bot is None else _xform(self._tri_bot),
            _corner_normals=None if self._corner_normals is None else (self._corner_normals @ R.T),
            _macro_h=None if self._macro_h is None else self._macro_h.copy(),
        )

    def write_bl_vtu(
        self, path: Path | str, *, extra_cell_data: dict[str, np.ndarray] | None = None
    ) -> Path:
        """Write extruded boundary-layer prism/hex volume mesh to VTU."""
        pts, hexs = self.materialize_vtk()
        cdata: dict[str, np.ndarray] = {
            "wall_distance_m": self.wall_distance,
            "layer_index": self.layer_of_cell.astype(float),
        }
        if extra_cell_data:
            cdata.update(extra_cell_data)
        return write_vtu(
            path, pts, hexs, cell_data=cdata, hex_order="vtk"
        )


def generate_strand_hex_bl(
    surface: Surface,
    config: StrandHexBLConfig | None = None,
    *,
    obstacle_sdfs: list[Any] | None = None,
) -> StrandHexBLMesh:
    """Generate automated Multi-Strand / isoparametric Hex-BL volume mesh around a Surface."""
    cfg = config if config is not None else StrandHexBLConfig()
    t = np.asarray(surface.triangles, dtype=float)
    if t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t):
        raise ValueError("generate_strand_hex_bl requires a non-empty (N, 3, 3) Surface")
    if cfg.include_tags is not None:
        keep_tags = {str(tag) for tag in cfg.include_tags}
        mask = np.asarray([str(tag) in keep_tags for tag in surface.tags], dtype=bool)
        if not np.any(mask):
            raise ValueError(f"No surface triangles matched include_tags={cfg.include_tags!r}")
        t = t[mask]
    if cfg.ensure_outward:
        signed_vol = float(np.sum(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))) / 6.0)
        if signed_vol < -1e-12:
            t = np.ascontiguousarray(t[:, ::-1, :], dtype=float)

    nodes, inv = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
    tris = inv.reshape(-1, 3)
    n_verts = len(nodes)
    n_faces = len(tris)

    e1 = t[:, 1] - t[:, 0]
    e2 = t[:, 2] - t[:, 0]
    cross = np.cross(e1, e2)
    area_2 = np.linalg.norm(cross, axis=1)
    face_area = 0.5 * area_2
    face_normal = np.divide(
        cross, np.maximum(area_2, 1e-30)[:, None], out=np.zeros_like(cross)
    )
    face_center = t.mean(1)

    # Vertex incident face lists & angle-weighted normals
    v_faces: list[list[int]] = [[] for _ in range(n_verts)]
    v_norm = np.zeros_like(nodes)
    for fi in range(n_faces):
        for k in range(3):
            vid = int(tris[fi, k])
            v_faces[vid].append(fi)
            p0 = t[fi, k]
            u1 = t[fi, (k + 1) % 3] - p0
            u2 = t[fi, (k + 2) % 3] - p0
            u1 /= max(float(np.linalg.norm(u1)), 1e-30)
            u2 /= max(float(np.linalg.norm(u2)), 1e-30)
            ang = float(np.arccos(np.clip(np.dot(u1, u2), -1.0, 1.0)))
            v_norm[vid] += face_normal[fi] * ang
    v_norm /= np.maximum(np.linalg.norm(v_norm, axis=1, keepdims=True), 1e-30)

    # Undirected edge map (ordered vertex keys) & dihedral ridge classification
    edge_map: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
    for fi in range(n_faces):
        for le in range(3):
            a = int(tris[fi, le])
            b = int(tris[fi, (le + 1) % 3])
            c_opp = int(tris[fi, (le + 2) % 3])
            key = (min(a, b), max(a, b))
            edge_map.setdefault(key, []).append((fi, le, a, c_opp))

    cos_sharp = float(np.cos(np.deg2rad(cfg.sharp_angle_deg)))
    sharp_vert = np.zeros(n_verts, dtype=bool)
    sharp_edges = 0
    convex_ridges: list[tuple[int, int, int, int, int, int, float]] = []
    smooth_vert_adj: list[list[tuple[int, int]]] = [list() for _ in range(n_faces)]

    for (va, vb), owners in edge_map.items():
        if len(owners) == 2:
            (f0, e0, a0, opp0), (f1, e1, a1, opp1) = owners
            # Require consistent manifold opposing traversal (f0: a->b, f1: b->a)
            if a0 == a1:
                continue
            dot_n = float(np.clip(np.dot(face_normal[f0], face_normal[f1]), -1.0, 1.0))
            phi = float(np.arccos(dot_n))
            is_sharp = dot_n < cos_sharp
            # Convex ridge iff f1's opposite vertex lies strictly behind f0's outward plane
            is_convex = float(np.dot(nodes[opp1] - nodes[va], face_normal[f0])) < -1e-9
            if is_sharp:
                sharp_vert[va] = True
                sharp_vert[vb] = True
                sharp_edges += 1
            if cfg.conformal_sharp_fan and is_sharp and is_convex:
                # Normalize order so the first triangle traverses va -> vb
                if a0 == va:
                    convex_ridges.append((va, vb, f0, f1, e0, e1, phi))
                else:
                    convex_ridges.append((va, vb, f1, f0, e1, e0, phi))
            else:
                smooth_vert_adj[f0].append((f1, -1))
                smooth_vert_adj[f1].append((f0, -1))

    # Build vertex-local triangle sectors connected across non-convex-ridge edges
    convex_edge_set = {
        (min(va, vb), max(va, vb)) for va, vb, *_ in convex_ridges
    }
    strand_root_l: list[np.ndarray] = []
    strand_dir_l: list[np.ndarray] = []
    strand_vid_l: list[int] = []
    base_tri_strands = np.empty((n_faces, 3), dtype=np.int32)

    for vid in range(n_verts):
        inc = v_faces[vid]
        if not inc:
            continue
        inc_set = set(inc)
        local_adj: dict[int, list[int]] = {f: [] for f in inc}
        for fi in inc:
            for le in range(3):
                u = int(tris[fi, le])
                v = int(tris[fi, (le + 1) % 3])
                if u != vid and v != vid:
                    continue
                ek = (min(u, v), max(u, v))
                if ek in convex_edge_set:
                    continue
                owners = edge_map.get(ek, [])
                if len(owners) == 2 and owners[0][2] != owners[1][2]:
                    other = owners[1][0] if owners[0][0] == fi else owners[0][0]
                    if other in inc_set and float(np.dot(face_normal[fi], face_normal[other])) >= 0.25:
                        local_adj[fi].append(other)

        visited: set[int] = set()
        for f_start in inc:
            if f_start in visited:
                continue
            comp: list[int] = [f_start]
            stack = [f_start]
            visited.add(f_start)
            while stack:
                cur = stack.pop()
                for nb in local_adj[cur]:
                    if nb not in visited:
                        cand_comp = comp + [nb]
                        d_cand = np.mean(face_normal[cand_comp], axis=0)
                        d_n = float(np.linalg.norm(d_cand))
                        if d_n > 1e-12 and float(np.min(face_normal[cand_comp] @ (d_cand / d_n))) >= 0.15:
                            visited.add(nb)
                            comp.append(nb)
                            stack.append(nb)

            d_sec = np.zeros(3, dtype=float)
            for fi in comp:
                k_loc = 0 if tris[fi, 0] == vid else (1 if tris[fi, 1] == vid else 2)
                p0 = t[fi, k_loc]
                u1 = t[fi, (k_loc + 1) % 3] - p0
                u2 = t[fi, (k_loc + 2) % 3] - p0
                u1 /= max(float(np.linalg.norm(u1)), 1e-30)
                u2 /= max(float(np.linalg.norm(u2)), 1e-30)
                ang = float(np.arccos(np.clip(np.dot(u1, u2), -1.0, 1.0)))
                d_sec += face_normal[fi] * max(ang, 1e-6)
            norm_d = float(np.linalg.norm(d_sec))
            d_sec = d_sec / max(norm_d, 1e-30)
            # Enforce visibility cone against all triangles in this sector
            if norm_d < 1e-12 or float(np.min(face_normal[comp] @ d_sec)) < 0.15:
                avg_c = np.mean(face_normal[comp], axis=0)
                avg_n = float(np.linalg.norm(avg_c))
                d_sec = avg_c / avg_n if avg_n > 1e-12 else face_normal[comp[0]].copy()

            sid = len(strand_root_l)
            strand_root_l.append(nodes[vid].copy())
            strand_dir_l.append(d_sec)
            strand_vid_l.append(vid)
            for fi in comp:
                k_loc = 0 if tris[fi, 0] == vid else (1 if tris[fi, 1] == vid else 2)
                base_tri_strands[fi, k_loc] = sid

    # Build SLERP fan chains along convex ridges & conformal ridge-fan stacks
    def _slerp_dir(d0: np.ndarray, d1: np.ndarray, t_val: float) -> np.ndarray:
        c = float(np.clip(np.dot(d0, d1), -1.0, 1.0))
        ang = float(np.arccos(c))
        if ang < 1e-6:
            v = (1.0 - t_val) * d0 + t_val * d1
        elif np.pi - ang < 1e-4:
            # Opposite normal safeguard: bend through midpoint tangent
            mid = np.cross(d0, np.array([1.0, 0.0, 0.0]) if abs(d0[0]) < 0.8 else np.array([0.0, 1.0, 0.0]))
            mid /= max(float(np.linalg.norm(mid)), 1e-30)
            v = _slerp_dir(d0, mid, 2.0 * t_val) if t_val <= 0.5 else _slerp_dir(mid, d1, 2.0 * (t_val - 0.5))
        else:
            s = np.sin(ang)
            v = (np.sin((1.0 - t_val) * ang) * d0 + np.sin(t_val * ang) * d1) / s
        return v / max(float(np.linalg.norm(v)), 1e-30)

    fan_pair_cache: dict[tuple[int, int, int], tuple[int, ...]] = {}
    def _get_fan_chain(vid: int, s0: int, s1: int, n_fan_req: int) -> tuple[int, ...]:
        if s0 == s1:
            return (s0,)
        key = (vid, min(s0, s1), max(s0, s1))
        cached = fan_pair_cache.get(key)
        if cached is None:
            d0 = strand_dir_l[key[1]]
            d1 = strand_dir_l[key[2]]
            mid_ids = []
            for m in range(1, n_fan_req):
                dm = _slerp_dir(d0, d1, float(m) / float(n_fan_req))
                sid = len(strand_root_l)
                strand_root_l.append(nodes[vid].copy())
                strand_dir_l.append(dm)
                strand_vid_l.append(vid)
                mid_ids.append(sid)
            cached = (key[1], *mid_ids, key[2])
            fan_pair_cache[key] = cached
        return cached if s0 == cached[0] else tuple(reversed(cached))

    # Pre-assign consistent fan subdivision count per sector pair around each ridge vertex
    pair_nfan: dict[tuple[int, int, int], int] = {}
    max_sub = max(1, int(cfg.max_fan_subdivisions))
    for va, vb, f0, f1, e0, e1, phi in convex_ridges:
        nf = max(1, min(max_sub, int(np.ceil(phi / (np.pi / 4.0)))))
        sa0 = int(base_tri_strands[f0, e0])
        sa1 = int(base_tri_strands[f1, (e1 + 1) % 3])
        sb0 = int(base_tri_strands[f0, (e0 + 1) % 3])
        sb1 = int(base_tri_strands[f1, e1])
        ka = (va, min(sa0, sa1), max(sa0, sa1))
        kb = (vb, min(sb0, sb1), max(sb0, sb1))
        pair_nfan[ka] = max(pair_nfan.get(ka, 1), nf)
        pair_nfan[kb] = max(pair_nfan.get(kb, 1), nf)

    fan_tris: list[tuple[int, int, int]] = []
    # Track directed lifted edges emitted on each vertex corner boundary by ridge strips
    corner_edges: dict[int, set[tuple[int, int]]] = {}
    for va, vb, f0, f1, e0, e1, _ in convex_ridges:
        sa0 = int(base_tri_strands[f0, e0])
        sa1 = int(base_tri_strands[f1, (e1 + 1) % 3])
        sb0 = int(base_tri_strands[f0, (e0 + 1) % 3])
        sb1 = int(base_tri_strands[f1, e1])
        na_req = pair_nfan.get((va, min(sa0, sa1), max(sa0, sa1)), 1)
        nb_req = pair_nfan.get((vb, min(sb0, sb1), max(sb0, sb1)), 1)
        ca = _get_fan_chain(va, sa0, sa1, na_req)
        cb = _get_fan_chain(vb, sb0, sb1, nb_req)
        na, nb = len(ca) - 1, len(cb) - 1
        ia, ib = 0, 0
        while ia < na or ib < nb:
            advance_a = (ib == nb) or (ia < na and (ia + 0.5) / max(na, 1) <= (ib + 0.5) / max(nb, 1))
            if advance_a:
                fan_tris.append((cb[ib], ca[ia], ca[ia + 1]))
                corner_edges.setdefault(va, set()).add((ca[ia], ca[ia + 1]))
                ia += 1
            else:
                fan_tris.append((cb[ib], ca[ia], cb[ib + 1]))
                corner_edges.setdefault(vb, set()).add((cb[ib + 1], cb[ib]))
                ib += 1

    # Close convex corner polygon holes (>= 3 convex ridges meeting at a vertex)
    for vid, dedges in corner_edges.items():
        # Interior ridge-line vertices have opposing directed fan segments (u->v and v->u); remove pairs
        open_seg = [(u, v) for (u, v) in dedges if (v, u) not in dedges]
        if len(open_seg) >= 3:
            ring_sids = sorted({u for u, _ in open_seg} | {v for _, v in open_seg})
            d_c = np.mean([strand_dir_l[s] for s in ring_sids], axis=0)
            d_cn = float(np.linalg.norm(d_c))
            d_c = d_c / d_cn if d_cn > 1e-12 else strand_dir_l[ring_sids[0]].copy()
            s_c = len(strand_root_l)
            strand_root_l.append(nodes[vid].copy())
            strand_dir_l.append(d_c)
            strand_vid_l.append(vid)
            for u, v in open_seg:
                # Reverse unmatched ridge segment u->v to v->u so corner fan is outward & conformal
                fan_tris.append((s_c, v, u))

    if fan_tris:
        lifted_tris = np.vstack([base_tri_strands, np.asarray(fan_tris, dtype=np.int32)])
    else:
        lifted_tris = base_tri_strands
    n_stacks = len(lifted_tris)
    n_strands = len(strand_root_l)
    strand_root = np.asarray(strand_root_l, dtype=float)
    strand_dir = np.asarray(strand_dir_l, dtype=float)

    # Stretching distribution & smooth conformal per-strand height clipping
    s_dist = compute_stretching(cfg)
    n_layers = len(s_dist) - 1
    total_h = max(float(s_dist[-1]), 1e-12)
    h_min = max(0.05, float(s_dist[1]) / total_h)
    strand_h = np.ones(n_strands, dtype=float)
    ground_clipped_strands = np.zeros(n_strands, dtype=bool)
    sdf_clipped_strands = np.zeros(n_strands, dtype=bool)
    slot_clipped_strands = np.zeros(n_strands, dtype=bool)

    # Narrow-slot KD-Tree clipping across opposing surface triangles
    if n_faces > 4:
        face_tree = cKDTree(face_center)
        k_q = min(n_faces, 16)
        _, cand_ids = face_tree.query(face_center, k=k_q)
        if k_q == 1:
            cand_ids = cand_ids[:, None]
        incident_sets = [
            set(v_faces[int(tris[fi, 0])] + v_faces[int(tris[fi, 1])] + v_faces[int(tris[fi, 2])])
            for fi in range(n_faces)
        ]
        for fi in range(n_faces):
            fn = face_normal[fi]
            fc = face_center[fi]
            inc = incident_sets[fi]
            min_opp = total_h * 2.5
            for cj in cand_ids[fi].tolist():
                if cj in inc:
                    continue
                diff = face_center[cj] - fc
                proj = float(np.dot(diff, fn))
                if proj > 1e-5:
                    lat = float(np.linalg.norm(diff - proj * fn))
                    if lat <= 1.2 * max(proj, float(np.sqrt(face_area[fi]))) and float(np.dot(face_normal[cj], fn)) < -0.25:
                        if proj < min_opp:
                            min_opp = proj
            if min_opp < total_h * 2.1:
                allowed = max(h_min * total_h, 0.5 * min_opp - float(cfg.slot_safety_margin))
                ratio = min(1.0, allowed / total_h)
                for sid in base_tri_strands[fi]:
                    if ratio < strand_h[sid]:
                        strand_h[sid] = ratio
                        slot_clipped_strands[sid] = True

    if cfg.ground_z is not None:
        z_floor = float(cfg.ground_z) + float(cfg.slot_safety_margin)
        dz_down = strand_dir[:, 2] < -1e-6
        if np.any(dz_down):
            sids_dn = np.flatnonzero(dz_down)
            max_l = (z_floor - strand_root[sids_dn, 2]) / strand_dir[sids_dn, 2]
            need = max_l < total_h * strand_h[sids_dn]
            if np.any(need):
                sub = sids_dn[need]
                new_h = np.clip(max_l[need] / total_h, h_min, 1.0)
                strand_h[sub] = np.minimum(strand_h[sub], new_h)
                ground_clipped_strands[sub] = True

    if obstacle_sdfs:
        for sdf in obstacle_sdfs:
            for k in range(n_layers, 0, -1):
                pts_k = strand_root + (float(s_dist[k]) * strand_h)[:, None] * strand_dir
                phi_k = np.asarray(sdf.query(pts_k)["phi"], dtype=float)
                hit = phi_k < float(cfg.slot_safety_margin)
                if np.any(hit):
                    new_h = np.clip(float(s_dist[max(1, k - 1)]) / total_h, h_min, 1.0)
                    improved = hit & (new_h < strand_h)
                    strand_h[improved] = new_h
                    sdf_clipped_strands[improved] = True

    # Smooth clipped strand heights conservatively across lifted mesh graph (never expands)
    lifted_edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    strand_nbrs: list[set[int]] = [set() for _ in range(n_strands)]
    for ti in range(n_stacks):
        s0, s1, s2 = int(lifted_tris[ti, 0]), int(lifted_tris[ti, 1]), int(lifted_tris[ti, 2])
        for le, (a, b) in enumerate(((s0, s1), (s1, s2), (s2, s0))):
            ek = (min(a, b), max(a, b))
            lifted_edge_map.setdefault(ek, []).append((ti, le))
            strand_nbrs[a].add(b)
            strand_nbrs[b].add(a)
    for _ in range(6):
        h_next = strand_h.copy()
        for sid in range(n_strands):
            nbs = strand_nbrs[sid]
            if nbs:
                min_nb = float(min(strand_h[nb] for nb in nbs))
                avg_nb = float(np.mean([strand_h[nb] for nb in nbs]))
                h_next[sid] = min(strand_h[sid], 1.55 * min_nb, 0.5 * (strand_h[sid] + avg_nb))
        strand_h = np.maximum(h_next, h_min)

    # Guarantee strictly positive prism/wedge/tet Jacobian across every stack and layer
    h_floor_safe = min(h_min, 0.01)
    for _ in range(24):
        P_top = strand_root + (total_h * strand_h)[:, None] * strand_dir
        bad_any = False
        for ti in range(n_stacks):
            s0, s1, s2 = lifted_tris[ti]
            p0, p1, p2 = strand_root[s0], strand_root[s1], strand_root[s2]
            q0, q1, q2 = P_top[s0], P_top[s1], P_top[s2]
            vol_ti = _wedge_volume(p0, p1, p2, q0, q1, q2)
            top_cross = np.cross(q1 - q0, q2 - q0)
            top_jac = min(
                float(np.dot(top_cross, q0 - p0)),
                float(np.dot(top_cross, q1 - p1)),
                float(np.dot(top_cross, q2 - p2)),
            )
            ok = vol_ti > 0.0 and top_jac > 0.0 and (ti >= n_faces or _wedge_jacobian(p0, p1, p2, q0, q1, q2) > 0.0)
            if not ok:
                bad_any = True
                for s in (int(s0), int(s1), int(s2)):
                    strand_h[s] = max(h_floor_safe, 0.65 * strand_h[s])
                    if ti < n_faces:
                        cand_d = 0.75 * strand_dir[s] + 0.25 * face_normal[ti]
                        cand_n = float(np.linalg.norm(cand_d))
                        if cand_n > 1e-12:
                            strand_dir[s] = cand_d / cand_n
        if not bad_any:
            break

    ground_clipped = int(np.sum(np.any(ground_clipped_strands[base_tri_strands], axis=1)))
    sdf_clipped = int(np.sum(np.any(sdf_clipped_strands[base_tri_strands], axis=1)))
    any_clipped_face = (
        ground_clipped_strands[base_tri_strands]
        | sdf_clipped_strands[base_tri_strands]
        | slot_clipped_strands[base_tri_strands]
    )
    clipped_fraction = float(np.mean(np.any(any_clipped_face, axis=1)))

    P_all = (
        strand_root[:, None, :]
        + (s_dist[None, :] * strand_h[:, None])[:, :, None] * strand_dir[:, None, :]
    )  # (n_strands, n_layers + 1, 3)

    # Prune any degenerate or inverted fan stacks across all extrusion layers
    if n_stacks > n_faces:
        keep_ti = list(range(n_faces))
        for ti in range(n_faces, n_stacks):
            s0, s1, s2 = int(lifted_tris[ti, 0]), int(lifted_tris[ti, 1]), int(lifted_tris[ti, 2])
            coords_ti = P_all[[s0, s1, s2]]
            valid_fan = True
            for k in range(n_layers):
                v_b = coords_ti[:, k, :]
                v_t = coords_ti[:, k + 1, :]
                vol = _wedge_volume(v_b[0], v_b[1], v_b[2], v_t[0], v_t[1], v_t[2])
                if k == 0:
                    tc = np.cross(v_t[1] - v_t[0], v_t[2] - v_t[0])
                    jac = float(min(
                        np.dot(tc, v_t[0] - v_b[0]),
                        np.dot(tc, v_t[1] - v_b[1]),
                        np.dot(tc, v_t[2] - v_b[2]),
                    ))
                else:
                    jac = _wedge_jacobian(v_b[0], v_b[1], v_b[2], v_t[0], v_t[1], v_t[2])
                if vol <= 0.0 or jac <= 0.0:
                    valid_fan = False
                    break
            if valid_fan:
                keep_ti.append(ti)
        if len(keep_ti) < n_stacks:
            lifted_tris = lifted_tris[keep_ti]
            n_stacks = len(lifted_tris)
            lifted_edge_map = {}
            for ti in range(n_stacks):
                s0, s1, s2 = int(lifted_tris[ti, 0]), int(lifted_tris[ti, 1]), int(lifted_tris[ti, 2])
                for le, (a, b) in enumerate(((s0, s1), (s1, s2), (s2, s0))):
                    lifted_edge_map.setdefault((min(a, b), max(a, b)), []).append((ti, le))

    # Uniform layer count across all remaining stacks -> 0 step-down hanging faces!
    k_clip = np.full(n_stacks, n_layers, dtype=np.int32)

    # Emit conformal cell arrays (P_all shared vertices -> machine-precision flux closure)
    pts_list: list[np.ndarray] = []
    hex_list: list[np.ndarray] = []
    ctr_list: list[np.ndarray] = []
    vol_list: list[float] = []
    dx_list: list[float] = []
    wdist_list: list[float] = []
    foc_list: list[int] = []
    loc_list: list[int] = []
    min_jac = np.inf
    orth_vals: list[float] = []

    wall_c: list[int] = []
    wall_n: list[np.ndarray] = []
    wall_d: list[float] = []
    wall_a: list[float] = []
    outer_cells: list[int] = []

    pt_offset = 0
    for ti in range(n_stacks):
        s0, s1, s2 = int(lifted_tris[ti, 0]), int(lifted_tris[ti, 1]), int(lifted_tris[ti, 2])
        coords_ti = P_all[[s0, s1, s2]]  # (3, n_layers + 1, 3)
        ring_base = pt_offset
        if not cfg.implicit_coords:
            for k in range(n_layers + 1):
                pts_list.append(coords_ti[:, k, :])
            pt_offset += 3 * (n_layers + 1)

        if ti < n_faces:
            fn = face_normal[ti]
            orth_vals.append(float(np.mean(strand_dir[[s0, s1, s2]] @ fn)))
        else:
            d_mean = strand_dir[[s0, s1, s2]].mean(0)
            d_mean /= max(float(np.linalg.norm(d_mean)), 1e-30)
            orth_vals.append(float(np.mean(strand_dir[[s0, s1, s2]] @ d_mean)))

        for k in range(n_layers):
            b_idx = ring_base + 3 * k
            t_idx = ring_base + 3 * (k + 1)
            v_b = coords_ti[:, k, :]
            v_t = coords_ti[:, k + 1, :]
            vol = _wedge_volume(v_b[0], v_b[1], v_b[2], v_t[0], v_t[1], v_t[2])
            if ti < n_faces or k > 0:
                jac = _wedge_jacobian(v_b[0], v_b[1], v_b[2], v_t[0], v_t[1], v_t[2])
            else:
                # Base Layer-0 of convex fan is a 5-node wedge or 4-node corner tet; check non-collapsed top determinants
                top_cross = np.cross(v_t[1] - v_t[0], v_t[2] - v_t[0])
                jac = float(min(
                    np.dot(top_cross, v_t[0] - v_b[0]),
                    np.dot(top_cross, v_t[1] - v_b[1]),
                    np.dot(top_cross, v_t[2] - v_b[2]),
                ))
            if jac < min_jac:
                min_jac = jac

            cid = ti * n_layers + k
            if not cfg.implicit_coords:
                hex_list.append(
                    [b_idx, b_idx + 1, b_idx + 2, b_idx + 2, t_idx, t_idx + 1, t_idx + 2, t_idx + 2]
                )
            ctr_list.append((v_b.mean(0) + v_t.mean(0)) * 0.5)
            vol_list.append(max(vol, 1e-18))
            thick_k = max(float(np.linalg.norm(v_t.mean(0) - v_b.mean(0))), 1e-9)
            dx_list.append(float(np.cbrt(max(vol, 1e-18))))
            wd_k = float(
                0.5 * (s_dist[k] + s_dist[k + 1]) * float(np.mean(strand_h[[s0, s1, s2]]))
            )
            wdist_list.append(wd_k)
            foc_list.append(ti)
            loc_list.append(k)

            if k == 0 and ti < n_faces:
                wall_c.append(cid)
                wall_n.append(-face_normal[ti])
                wall_d.append(0.5 * thick_k)
                wall_a.append(float(face_area[ti]))
            if k == n_layers - 1:
                outer_cells.append(cid)

    points_arr = np.vstack(pts_list) if pts_list else np.empty((0, 3), dtype=float)
    centers_arr = np.vstack(ctr_list)
    vols_arr = np.asarray(vol_list, dtype=float)
    dx_arr = np.asarray(dx_list, dtype=float)
    wdist_arr = np.asarray(wdist_list, dtype=float)
    hexes_arr = np.asarray(hex_list, dtype=np.int64) if hex_list else np.empty((0, 8), dtype=np.int64)

    # Emit exact Stokes/Newell flux-consistent interior AC faces
    f_i: list[int] = []
    f_j: list[int] = []
    f_dir: list[int] = []
    f_area: list[float] = []
    f_d: list[float] = []
    f_lm: list[float] = []

    def _emit_vec_face(ci: int, cj: int, vec: np.ndarray, d_dist: float, lm_val: float) -> None:
        for k_ax in range(3):
            if abs(float(vec[k_ax])) > 1e-14:
                f_i.append(ci)
                f_j.append(cj)
                f_dir.append((k_ax + 1) * (1 if vec[k_ax] > 0 else -1))
                f_area.append(abs(float(vec[k_ax])))
                f_d.append(max(d_dist, 1e-9))
                f_lm.append(lm_val)

    # Radial faces (k <-> k+1 along each stack; consistent CCW orientation -> zero flip!)
    for ti in range(n_stacks):
        s0, s1, s2 = lifted_tris[ti]
        for k in range(n_layers - 1):
            c0 = ti * n_layers + k
            c1 = c0 + 1
            q0, q1, q2 = P_all[s0, k + 1], P_all[s1, k + 1], P_all[s2, k + 1]
            vec = 0.5 * np.cross(q1 - q0, q2 - q0)
            dist_ij = float(np.linalg.norm(centers_arr[c1] - centers_arr[c0]))
            lm_ij = min(0.41 * 0.5 * (wdist_arr[c0] + wdist_arr[c1]), 0.01)
            _emit_vec_face(c0, c1, vec, dist_ij, lm_ij)

    # Conformal lateral faces across shared lifted edges; mark open seams as outer_boundary_cells
    open_outer_set = set(outer_cells)
    for ek, owners in lifted_edge_map.items():
        if len(owners) == 2:
            (ti, le_i), (tj, le_j) = owners
            sa = int(lifted_tris[ti, le_i])
            sb = int(lifted_tris[ti, (le_i + 1) % 3])
            sa_j = int(lifted_tris[tj, le_j])
            if sa != sa_j:
                for k in range(n_layers):
                    c0 = ti * n_layers + k
                    c1 = tj * n_layers + k
                    p0, p1 = P_all[sa, k], P_all[sb, k]
                    p2, p3 = P_all[sb, k + 1], P_all[sa, k + 1]
                    # Exact Stokes cross-diagonal quad vector (invariant on warped quads)
                    vec = 0.5 * np.cross(p2 - p0, p3 - p1)
                    dist_ij = float(np.linalg.norm(centers_arr[c1] - centers_arr[c0]))
                    lm_ij = min(0.41 * 0.5 * (wdist_arr[c0] + wdist_arr[c1]), 0.01)
                    _emit_vec_face(c0, c1, vec, dist_ij, lm_ij)
                continue
        for ti, _ in owners:
            for k in range(n_layers):
                open_outer_set.add(ti * n_layers + k)
    outer_cells_arr = np.asarray(sorted(open_outer_set), dtype=np.int32)

    fa_arr = np.asarray(f_area, dtype=float)
    fi_arr = np.asarray(f_i, dtype=np.int32)
    fj_arr = np.asarray(f_j, dtype=np.int32)
    fdir_arr = np.asarray(f_dir, dtype=np.int32)
    faces_tup = (fi_arr, fj_arr, fdir_arr, fa_arr)
    metrics_arr = np.column_stack(
        [fa_arr, np.asarray(f_d, dtype=float), np.asarray(f_lm, dtype=float)]
    )

    # Exact discrete geometric closure QA on all non-outer active cells
    net_gcl = np.zeros((len(vols_arr), 3), dtype=float)
    if len(fi_arr):
        ax_k = np.abs(fdir_arr) - 1
        sgn_k = np.where(fdir_arr > 0, 1.0, -1.0)
        for idx_f in range(len(fi_arr)):
            k_a = int(ax_k[idx_f])
            fv = float(sgn_k[idx_f] * fa_arr[idx_f])
            net_gcl[fi_arr[idx_f], k_a] += fv
            net_gcl[fj_arr[idx_f], k_a] -= fv
    wc_arr = np.asarray(wall_c, dtype=np.int32)
    wn_arr = np.vstack(wall_n) if wall_n else np.empty((0, 3), dtype=float)
    wa_arr = np.asarray(wall_a, dtype=float)
    for k_a in range(3):
        np.add.at(net_gcl[:, k_a], wc_arr, wa_arr * wn_arr[:, k_a])
    asum = (
        np.bincount(fi_arr, weights=fa_arr, minlength=len(vols_arr))
        + np.bincount(fj_arr, weights=fa_arr, minlength=len(vols_arr))
    )
    np.add.at(asum, wc_arr, wa_arr)
    inner_mask = np.ones(len(vols_arr), dtype=bool)
    inner_mask[outer_cells_arr] = False
    max_rel_closure = (
        float(np.max(np.linalg.norm(net_gcl[inner_mask], axis=1) / np.maximum(asum[inner_mask], 1e-30)))
        if np.any(inner_mask)
        else 0.0
    )

    root_xyz = strand_root[lifted_tris].mean(axis=1)
    normal_xyz = strand_dir[lifted_tris].mean(axis=1)
    normal_xyz /= np.maximum(np.linalg.norm(normal_xyz, axis=1, keepdims=True), 1e-30)

    qa = {
        "n_strands": n_stacks,
        "n_body_strands": n_faces,
        "n_fan_stacks": int(n_stacks - n_faces),
        "n_cells": int(len(vols_arr)),
        "first_layer_m": round(float(s_dist[1]), 6),
        "total_thickness_m": round(float(s_dist[-1]), 6),
        "min_jacobian": float(min_jac),
        "mean_orthogonality": round(float(np.mean(orth_vals)), 4),
        "clipped_fraction": round(clipped_fraction, 4),
        "sharp_edges": int(sharp_edges),
        "ground_clipped_faces": int(ground_clipped),
        "sdf_clipped_faces": int(sdf_clipped),
        "max_rel_closure": max_rel_closure,
        "implicit_coords": bool(cfg.implicit_coords),
    }

    stored_points = np.empty((0, 3), dtype=float) if cfg.implicit_coords else points_arr
    stored_hexes = np.empty((0, 8), dtype=np.int64) if cfg.implicit_coords else hexes_arr

    out_mesh = StrandHexBLMesh(
        root_xyz=root_xyz,
        normal_xyz=normal_xyz,
        s_dist=s_dist,
        k_clip=k_clip,
        points=stored_points,
        hexes_vtk=stored_hexes,
        cell_centers=centers_arr,
        cell_volumes=vols_arr,
        cell_dx=dx_arr,
        wall_distance=wdist_arr,
        face_of_cell=np.asarray(foc_list, dtype=np.int32),
        layer_of_cell=np.asarray(loc_list, dtype=np.int32),
        faces=faces_tup,
        metrics=metrics_arr,
        wall_faces={
            "cell": wc_arr,
            "normal": wn_arr,
            "distance": np.asarray(wall_d, dtype=float),
            "area": wa_arr,
        },
        outer_boundary_cells=outer_cells_arr,
        qa=qa,
        _tri_bot=strand_root[lifted_tris] if cfg.implicit_coords else None,
        _corner_normals=(strand_h[lifted_tris][:, :, None] * strand_dir[lifted_tris])
        if cfg.implicit_coords
        else None,
        _macro_h=np.full(n_stacks, float(s_dist[-1]), dtype=float) if cfg.implicit_coords else None,
    )
    out_mesh.qa["memory_bytes"] = out_mesh.memory_bytes()
    return out_mesh
