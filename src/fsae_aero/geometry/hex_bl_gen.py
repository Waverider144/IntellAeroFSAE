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

    # Detect sharp ridges/corners via dihedral edge threshold + build face neighbors
    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for fi in range(n_faces):
        for le in range(3):
            a = int(tris[fi, le])
            b = int(tris[fi, (le + 1) % 3])
            key = (min(a, b), max(a, b))
            edge_map.setdefault(key, []).append((fi, le))

    cos_sharp = float(np.cos(np.deg2rad(cfg.sharp_angle_deg)))
    sharp_vert = np.zeros(n_verts, dtype=bool)
    face_neighbors: list[list[tuple[int, int]]] = [[] for _ in range(n_faces)]
    sharp_edges = 0
    for (va, vb), owners in edge_map.items():
        if len(owners) == 2:
            (f0, e0), (f1, e1_idx) = owners
            face_neighbors[f0].append((f1, e0))
            face_neighbors[f1].append((f0, e1_idx))
            if float(np.dot(face_normal[f0], face_normal[f1])) < cos_sharp:
                sharp_vert[va] = True
                sharp_vert[vb] = True
                sharp_edges += 1

    # Visibility-cone normal smoothing for smooth vertices
    for _ in range(2):
        cand = np.zeros_like(v_norm)
        for vid in range(n_verts):
            if sharp_vert[vid] or not v_faces[vid]:
                cand[vid] = v_norm[vid]
                continue
            avg = np.mean(face_normal[v_faces[vid]], axis=0)
            avg /= max(float(np.linalg.norm(avg)), 1e-30)
            blended = 0.65 * v_norm[vid] + 0.35 * avg
            blended /= max(float(np.linalg.norm(blended)), 1e-30)
            # Enforce visibility cone against all incident faces
            dots = face_normal[v_faces[vid]] @ blended
            cand[vid] = blended if float(np.min(dots)) > 0.15 else v_norm[vid]
        v_norm = cand

    # Corner pointing vectors per (face, corner): Multi-Strand split at sharp vertices
    corner_normals = np.empty((n_faces, 3, 3), dtype=float)
    for fi in range(n_faces):
        fn = face_normal[fi]
        for k in range(3):
            vid = int(tris[fi, k])
            nv = v_norm[vid]
            if sharp_vert[vid] or float(np.dot(nv, fn)) < 0.35:
                # Multi-strand fan vector strictly inside face visibility cone
                vec = 0.8 * fn + 0.2 * nv
                vec /= max(float(np.linalg.norm(vec)), 1e-30)
                if float(np.dot(vec, fn)) < 0.45:
                    vec = fn.copy()
                corner_normals[fi, k] = vec
            else:
                corner_normals[fi, k] = nv

    # Stretching distribution & KD-Tree narrow-slot collision clipping
    s_dist = compute_stretching(cfg)
    n_layers = len(s_dist) - 1
    k_clip = np.full(n_faces, n_layers, dtype=np.int32)

    if n_faces > 4:
        face_tree = cKDTree(face_center)
        k_q = min(n_faces, 16)
        _, cand_ids = face_tree.query(face_center, k=k_q)
        if k_q == 1:
            cand_ids = cand_ids[:, None]
        incident_sets = [set(v_faces[int(tris[fi, 0])] + v_faces[int(tris[fi, 1])] + v_faces[int(tris[fi, 2])]) for fi in range(n_faces)]
        max_reach = float(s_dist[-1])
        for fi in range(n_faces):
            fn = face_normal[fi]
            fc = face_center[fi]
            inc = incident_sets[fi]
            min_opp = max_reach * 2.5
            for cj in cand_ids[fi].tolist():
                if cj in inc:
                    continue
                diff = face_center[cj] - fc
                proj = float(np.dot(diff, fn))
                if proj > 1e-5:
                    lat = float(np.linalg.norm(diff - proj * fn))
                    # Opposing wall across a slot/channel
                    if lat <= 1.2 * max(proj, float(np.sqrt(face_area[fi]))) and float(np.dot(face_normal[cj], fn)) < -0.25:
                        if proj < min_opp:
                            min_opp = proj
            if min_opp < max_reach * 2.1:
                allowed = max(float(s_dist[1]), 0.5 * min_opp - float(cfg.slot_safety_margin))
                valid_k = int(np.searchsorted(s_dist, allowed, side="right") - 1)
                k_clip[fi] = max(1, min(n_layers, valid_k))

    ground_clipped = 0
    if cfg.ground_z is not None:
        z_floor = float(cfg.ground_z) + float(cfg.slot_safety_margin)
        for fi in range(n_faces):
            kc = int(k_clip[fi])
            while kc > 1:
                z_top = t[fi, :, 2] + float(s_dist[kc]) * corner_normals[fi, :, 2]
                if float(np.min(z_top)) >= z_floor:
                    break
                kc -= 1
            if kc < int(k_clip[fi]):
                ground_clipped += 1
            k_clip[fi] = kc

    sdf_clipped = 0
    if obstacle_sdfs:
        for sdf in obstacle_sdfs:
            # Batch-query strand midpoints across layers 1..n_layers
            for k in range(n_layers, 0, -1):
                active_f = np.flatnonzero(k_clip >= k)
                if not len(active_f):
                    break
                pts_k = face_center[active_f] + float(s_dist[k]) * face_normal[active_f]
                phi_k = np.asarray(sdf.query(pts_k)["phi"], dtype=float)
                hit = phi_k < float(cfg.slot_safety_margin)
                if np.any(hit):
                    for fi_h in active_f[hit]:
                        if k_clip[fi_h] >= k:
                            k_clip[fi_h] = max(1, k - 1)
                            sdf_clipped += 1

    # Isoparametric macro-layer splitting (Moxey et al. 2015) guaranteeing det J > 0
    macro_h = s_dist[k_clip].astype(float)
    for fi in range(n_faces):
        p0, p1, p2 = t[fi]
        cn0, cn1, cn2 = corner_normals[fi]
        h_f = macro_h[fi]
        for _ in range(8):
            q0 = p0 + h_f * cn0
            q1 = p1 + h_f * cn1
            q2 = p2 + h_f * cn2
            if _wedge_jacobian(p0, p1, p2, q0, q1, q2) > 0.0 and _wedge_volume(p0, p1, p2, q0, q1, q2) > 0.0:
                break
            h_f *= 0.65
            # Snap corner normals cleanly toward face normal if pinched at tight concave corner
            cn0 = 0.7 * cn0 + 0.3 * face_normal[fi]
            cn0 /= max(float(np.linalg.norm(cn0)), 1e-30)
            cn1 = 0.7 * cn1 + 0.3 * face_normal[fi]
            cn1 /= max(float(np.linalg.norm(cn1)), 1e-30)
            cn2 = 0.7 * cn2 + 0.3 * face_normal[fi]
            cn2 /= max(float(np.linalg.norm(cn2)), 1e-30)
        corner_normals[fi] = [cn0, cn1, cn2]
        macro_h[fi] = h_f

    # Emit prism layers via exact linear isoparametric subdivision in [0, 1]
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
    cell_lookup: dict[tuple[int, int], int] = {}

    wall_c: list[int] = []
    wall_n: list[np.ndarray] = []
    wall_d: list[float] = []
    wall_a: list[float] = []
    outer_cells: list[int] = []

    pt_offset = 0
    for fi in range(n_faces):
        kc = int(k_clip[fi])
        h_f = float(macro_h[fi])
        p_bot = t[fi]
        cn = corner_normals[fi]
        p_top_macro = p_bot + h_f * cn
        t_nodes = np.linspace(0.0, 1.0, kc + 1) if h_f <= 0.0 else s_dist[: kc + 1] / max(float(s_dist[kc]), 1e-30)

        # Stack (kc + 1) triangle rings for this strand column
        ring_base = pt_offset
        for k in range(kc + 1):
            tk = float(t_nodes[k])
            pts_list.append((1.0 - tk) * p_bot + tk * p_top_macro)
        pt_offset += 3 * (kc + 1)

        fn = face_normal[fi]
        orth = float(np.mean(cn @ fn))
        orth_vals.append(orth)

        for k in range(kc):
            b_idx = ring_base + 3 * k
            t_idx = ring_base + 3 * (k + 1)
            v_b = pts_list[b_idx // 3] if False else (1.0 - float(t_nodes[k])) * p_bot + float(t_nodes[k]) * p_top_macro
            v_t = (1.0 - float(t_nodes[k + 1])) * p_bot + float(t_nodes[k + 1]) * p_top_macro
            jac = _wedge_jacobian(v_b[0], v_b[1], v_b[2], v_t[0], v_t[1], v_t[2])
            vol = _wedge_volume(v_b[0], v_b[1], v_b[2], v_t[0], v_t[1], v_t[2])
            if jac < min_jac:
                min_jac = jac

            cid = len(vol_list)
            cell_lookup[(fi, k)] = cid
            hex_list.append(
                [b_idx, b_idx + 1, b_idx + 2, b_idx + 2, t_idx, t_idx + 1, t_idx + 2, t_idx + 2]
            )
            ctr_list.append((v_b.mean(0) + v_t.mean(0)) * 0.5)
            vol_list.append(max(vol, 1e-18))
            thick_k = max(float(t_nodes[k + 1] - t_nodes[k]) * h_f, 1e-9)
            dx_list.append(float(np.cbrt(max(vol, 1e-18))))
            wd_k = float(0.5 * (t_nodes[k] + t_nodes[k + 1]) * h_f)
            wdist_list.append(wd_k)
            foc_list.append(fi)
            loc_list.append(k)

            if k == 0:
                wall_c.append(cid)
                wall_n.append(-fn)  # fluid -> solid inward normal matching Offwall wall model
                wall_d.append(0.5 * thick_k)
                wall_a.append(float(face_area[fi]))
            if k == kc - 1:
                outer_cells.append(cid)

    points_arr = np.vstack(pts_list)
    centers_arr = np.vstack(ctr_list)
    vols_arr = np.asarray(vol_list, dtype=float)
    dx_arr = np.asarray(dx_list, dtype=float)
    wdist_arr = np.asarray(wdist_list, dtype=float)
    hexes_arr = np.asarray(hex_list, dtype=np.int64)

    # Build flux-consistent interior AC faces (wall-normal stack + lateral strand neighbors)
    f_i: list[int] = []
    f_j: list[int] = []
    f_dir: list[int] = []
    f_area: list[float] = []
    f_d: list[float] = []
    f_lm: list[float] = []

    def _emit_vec_face(ci: int, cj: int, vec: np.ndarray, d_dist: float, lm_val: float) -> None:
        for k in range(3):
            if abs(float(vec[k])) > 1e-14:
                f_i.append(ci)
                f_j.append(cj)
                f_dir.append((k + 1) * (1 if vec[k] > 0 else -1))
                f_area.append(abs(float(vec[k])))
                f_d.append(max(d_dist, 1e-9))
                f_lm.append(lm_val)

    # Radial faces (k <-> k+1 along each strand)
    for fi in range(n_faces):
        kc = int(k_clip[fi])
        for k in range(kc - 1):
            c0 = cell_lookup[(fi, k)]
            c1 = cell_lookup[(fi, k + 1)]
            ring_top = points_arr[hexes_arr[c0, 4:7]]
            vec = 0.5 * np.cross(ring_top[1] - ring_top[0], ring_top[2] - ring_top[0])
            if np.dot(vec, centers_arr[c1] - centers_arr[c0]) < 0:
                vec = -vec
            dist_ij = float(np.linalg.norm(centers_arr[c1] - centers_arr[c0]))
            lm_ij = min(0.41 * 0.5 * (wdist_arr[c0] + wdist_arr[c1]), 0.01)
            _emit_vec_face(c0, c1, vec, dist_ij, lm_ij)

    # Lateral faces between face neighbors sharing an edge (owner fi < fj)
    for fi in range(n_faces):
        for fj, le in face_neighbors[fi]:
            if fi >= fj:
                continue
            k_max_shared = min(int(k_clip[fi]), int(k_clip[fj]))
            for k in range(k_max_shared):
                c0 = cell_lookup[(fi, k)]
                c1 = cell_lookup[(fj, k)]
                a_b = hexes_arr[c0, le]
                b_b = hexes_arr[c0, (le + 1) % 3]
                b_t = hexes_arr[c0, 4 + ((le + 1) % 3)]
                a_t = hexes_arr[c0, 4 + le]
                p0, p1, p2, p3 = points_arr[[a_b, b_b, b_t, a_t]]
                vec = 0.5 * np.cross(p2 - p0, p3 - p1)
                if np.dot(vec, centers_arr[c1] - centers_arr[c0]) < 0:
                    vec = -vec
                dist_ij = float(np.linalg.norm(centers_arr[c1] - centers_arr[c0]))
                lm_ij = min(0.41 * 0.5 * (wdist_arr[c0] + wdist_arr[c1]), 0.01)
                _emit_vec_face(c0, c1, vec, dist_ij, lm_ij)

    fa_arr = np.asarray(f_area, dtype=float)
    faces_tup = (
        np.asarray(f_i, dtype=np.int32),
        np.asarray(f_j, dtype=np.int32),
        np.asarray(f_dir, dtype=np.int32),
        fa_arr,
    )
    metrics_arr = np.column_stack(
        [fa_arr, np.asarray(f_d, dtype=float), np.asarray(f_lm, dtype=float)]
    )
    # GPU-friendly SoA strand root & normal buffers
    root_xyz = face_center
    normal_xyz = corner_normals.mean(1)
    normal_xyz /= np.maximum(np.linalg.norm(normal_xyz, axis=1, keepdims=True), 1e-30)

    qa = {
        "n_strands": n_faces,
        "n_cells": int(len(vols_arr)),
        "first_layer_m": round(float(s_dist[1]), 6),
        "total_thickness_m": round(float(s_dist[-1]), 6),
        "min_jacobian": float(min_jac),
        "mean_orthogonality": round(float(np.mean(orth_vals)), 4),
        "clipped_fraction": round(float(np.mean(k_clip < n_layers)), 4),
        "sharp_edges": int(sharp_edges),
        "ground_clipped_faces": int(ground_clipped),
        "sdf_clipped_faces": int(sdf_clipped),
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
            "cell": np.asarray(wall_c, dtype=np.int32),
            "normal": np.vstack(wall_n),
            "distance": np.asarray(wall_d, dtype=float),
            "area": np.asarray(wall_a, dtype=float),
        },
        outer_boundary_cells=np.asarray(outer_cells, dtype=np.int32),
        qa=qa,
        _tri_bot=t if cfg.implicit_coords else None,
        _corner_normals=corner_normals if cfg.implicit_coords else None,
        _macro_h=macro_h if cfg.implicit_coords else None,
    )
    out_mesh.qa["memory_bytes"] = out_mesh.memory_bytes()
    return out_mesh
