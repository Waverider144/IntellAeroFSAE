"""High-order Nodal Overset FR (Octree <-> CurvedHexDGMesh) & SlidingMortar wheel coupling."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree

from .. import compat
from ..physics.hp_ac_fr_solver import HPAdaptiveACFRSolver


def _lagrange_1d_eval_and_deriv(nodes: np.ndarray, xi: float) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D Lagrange basis functions ``L_i(xi)`` and derivatives ``L'_i(xi)``."""
    n = len(nodes)
    L = np.empty(n, dtype=np.float64)
    dL = np.empty(n, dtype=np.float64)
    for i in range(n):
        xi_i = float(nodes[i])
        den = 1.0
        for j in range(n):
            if i != j:
                den *= xi_i - float(nodes[j])
        inv_den = 1.0 / den
        num = 1.0
        dsum = 0.0
        for j in range(n):
            if i != j:
                diff = xi - float(nodes[j])
                num *= diff
                prod_other = 1.0
                for k in range(n):
                    if k != i and k != j:
                        prod_other *= xi - float(nodes[k])
                dsum += prod_other
        L[i] = num * inv_den
        dL[i] = dsum * inv_den
    return L, dL


def _invert_curved_hex_point(
    xyz_elem: np.ndarray,
    xi_1d: np.ndarray,
    target_pt: np.ndarray,
    *,
    max_iter: int = 12,
    tol: float = 1e-12,
) -> tuple[np.ndarray, bool]:
    """Newton inverse isoparametric map ``x(xi) = target_pt`` on a degree-p hex element."""
    xi = np.zeros(3, dtype=np.float64)
    for _ in range(max_iter):
        L0, dL0 = _lagrange_1d_eval_and_deriv(xi_1d, float(xi[0]))
        L1, dL1 = _lagrange_1d_eval_and_deriv(xi_1d, float(xi[1]))
        L2, dL2 = _lagrange_1d_eval_and_deriv(xi_1d, float(xi[2]))
        pos = np.einsum("i,j,k,ijkd->d", L0, L1, L2, xyz_elem)
        res = pos - target_pt
        if float(np.linalg.norm(res)) <= tol:
            break
        Jmat = np.column_stack(
            [
                np.einsum("i,j,k,ijkd->d", dL0, L1, L2, xyz_elem),
                np.einsum("i,j,k,ijkd->d", L0, dL1, L2, xyz_elem),
                np.einsum("i,j,k,ijkd->d", L0, L1, dL2, xyz_elem),
            ]
        )
        try:
            step = np.linalg.solve(Jmat, res)
        except np.linalg.LinAlgError:
            return xi, False
        xi -= step
        if float(np.max(np.abs(xi))) > 5.0:
            return xi, False
        if float(np.linalg.norm(step)) <= tol:
            break
    L0, _ = _lagrange_1d_eval_and_deriv(xi_1d, float(xi[0]))
    L1, _ = _lagrange_1d_eval_and_deriv(xi_1d, float(xi[1]))
    L2, _ = _lagrange_1d_eval_and_deriv(xi_1d, float(xi[2]))
    pos = np.einsum("i,j,k,ijkd->d", L0, L1, L2, xyz_elem)
    scale = max(float(np.ptp(xyz_elem)), 1.0)
    ok = float(np.linalg.norm(pos - target_pt)) <= 1e-6 * scale and bool(np.all(np.abs(xi) <= 1.0 + 1e-6))
    return np.clip(xi, -1.0, 1.0), ok


def make_curved_hex_collar_mesh(
    origin: tuple[float, float, float],
    size: tuple[float, float, float],
    n_xyz: tuple[int, int, int],
    *,
    order: int = 2,
    bc_types: tuple[str, str, str, str, str, str] = ("farfield",) * 6,
    node_type: str = "gauss",
    warp_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Any:
    """Build a conforming high-order (p >= 2) ``CurvedHexDGMesh`` Overset collar block."""
    p = int(order)
    if p < 2:
        raise ValueError(f"High-order Overset FR requires p >= 2, got order={p}")
    ox, oy, oz = (float(v) for v in origin)
    sx, sy, sz = (float(v) for v in size)
    nx, ny, nz = (int(v) for v in n_xyz)
    xs = np.linspace(ox, ox + sx, nx + 1)
    ys = np.linspace(oy, oy + sy, ny + 1)
    zs = np.linspace(oz, oz + sz, nz + 1)

    bc_ids = tuple(compat.AC_BC_NAME_TO_ID[str(b).strip().lower()] for b in bc_types)
    dgm = compat.CurvedHexDGMesh.from_cartesian(
        xs,
        ys,
        zs,
        p,
        bc_types=tuple("periodic" if bid == 0 else "slip" for bid in bc_ids),
        node_map=warp_fn,
        node_type=node_type,
    )
    for f, bid in enumerate(bc_ids):
        dgm.face_bc_ids[:, f] = bid if bid != 0 else 0
    min_j = float(np.min(dgm.J))
    if not np.isfinite(min_j) or min_j <= 0.0:
        raise ValueError(f"Invalid CurvedHexDGMesh Jacobian: min_J={min_j}")
    return dgm


class HighOrderOversetFRCoupler:
    """High-order Chimera Overset coupler between background ``octree`` FR and foreground ``curved_hex`` FR."""

    def __init__(
        self,
        bg_solver: HPAdaptiveACFRSolver,
        fg_solvers: list[HPAdaptiveACFRSolver],
        *,
        fringe_bc: str = "farfield",
        hole_margin: float = 0.0,
    ) -> None:
        if bg_solver.mode != "octree":
            raise ValueError("bg_solver must have mode='octree'")
        if int(bg_solver.cfg.p_min) < 2 or int(bg_solver.cfg.p_init) < 2:
            raise ValueError("HighOrderOversetFRCoupler requires bg_solver polynomial order p >= 2")
        if not fg_solvers:
            raise ValueError("fg_solvers must contain at least one curved_hex solver")
        for idx, fg in enumerate(fg_solvers):
            if fg.mode != "curved_hex":
                raise ValueError(f"fg_solvers[{idx}] must have mode='curved_hex'")
            if int(fg.ac_solver.p) < 2:
                raise ValueError(f"fg_solvers[{idx}] requires order >= 2")

        self.bg = bg_solver
        self.fgs = list(fg_solvers)
        self.fringe_bc_id = int(compat.AC_BC_NAME_TO_ID[str(fringe_bc).strip().lower()])
        self.hole_margin = float(hole_margin)

        self.orphan_count: int = 0
        self.fg_receptors: list[dict[str, Any]] = []
        self.bg_hole_elems: np.ndarray = np.empty(0, dtype=np.int64)
        self.bg_fringe_donors: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._build_overset_maps()

    def _build_overset_maps(self) -> None:
        """Discover hole blanking, foreground fringe face receptors, and Lagrange donor weights."""
        bg = self.bg
        orig = np.asarray(bg.cfg.domain_origin, dtype=np.float64)
        size = np.asarray(bg.cfg.domain_size, dtype=np.float64)
        l_max = max(bg.max_level, 1)
        extent = 1 << l_max
        step_grid = compat.octree.octant_len(l_max)

        fg_trees: list[cKDTree] = []
        fg_centroids: list[np.ndarray] = []
        fg_boxes: list[tuple[np.ndarray, np.ndarray]] = []
        for fg in self.fgs:
            g = fg.dg_mesh
            pts = g.xyz
            c_e = pts.mean(axis=(1, 2, 3))
            fg_centroids.append(c_e)
            fg_trees.append(cKDTree(c_e))
            fg_boxes.append((pts.min(axis=(0, 1, 2, 3)), pts.max(axis=(0, 1, 2, 3))))

        orphans = 0
        self.fg_receptors = []
        for fg_id, fg in enumerate(self.fgs):
            g = fg.dg_mesh
            m_fg = fg.ac_solver.m
            is_gll_fg = fg.cfg.node_type == "lobatto"
            rL_fg, rR_fg = g.rL, g.rR
            face_points: dict[tuple[int, int], list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]]] = {}
            for e in range(g.n_elem):
                for f in range(6):
                    if int(g.neighbors[e, f]) >= 0 or int(g.face_bc_ids[e, f]) != self.fringe_bc_id:
                        continue
                    xyz_e = g.xyz[e]
                    if is_gll_fg:
                        if f == 0:
                            fpts = xyz_e[0, :, :]
                        elif f == 1:
                            fpts = xyz_e[-1, :, :]
                        elif f == 2:
                            fpts = xyz_e[:, 0, :]
                        elif f == 3:
                            fpts = xyz_e[:, -1, :]
                        elif f == 4:
                            fpts = xyz_e[:, :, 0]
                        else:
                            fpts = xyz_e[:, :, -1]
                    else:
                        r = rL_fg if (f % 2 == 0) else rR_fg
                        if f in (0, 1):
                            fpts = np.einsum("i,ijkd->jkd", r, xyz_e)
                        elif f in (2, 3):
                            fpts = np.einsum("j,ijkd->ikd", r, xyz_e)
                        else:
                            fpts = np.einsum("k,ijkd->ijd", r, xyz_e)

                    pts_rec: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
                    for ii in range(m_fg):
                        for jj in range(m_fg):
                            pt = fpts[ii, jj]
                            norm_pt = np.clip((pt - orig) / np.maximum(size, 1e-30), 0.0, 1.0 - 1e-12)
                            ijk = np.clip((norm_pt * extent).astype(np.int64), 0, extent - 1) * step_grid
                            probe = compat.octree.Octant(int(ijk[0]), int(ijk[1]), int(ijk[2]), l_max)
                            bg_e = compat.amr_balance.find_covering_octant_index(bg.octants, bg._oct_keys, probe)
                            if bg_e < 0:
                                orphans += 1
                                continue
                            lo, hi = bg.octants[bg_e].bounds(origin=bg.cfg.domain_origin, size=bg.cfg.domain_size)
                            ref = np.clip(2.0 * (pt - lo) / np.maximum(hi - lo, 1e-30) - 1.0, -1.0, 1.0)
                            line, _, _, _ = bg._ops(int(bg.orders[bg_e]))
                            lx, _ = _lagrange_1d_eval_and_deriv(line.nodes, float(ref[0]))
                            ly, _ = _lagrange_1d_eval_and_deriv(line.nodes, float(ref[1]))
                            lz, _ = _lagrange_1d_eval_and_deriv(line.nodes, float(ref[2]))
                            pts_rec.append((ii, jj, bg_e, lx, ly, lz))
                    face_points[(e, f)] = pts_rec

            self.fg_receptors.append({"fg_id": fg_id, "face_points": face_points})

            # Enable spatially varying velocity BC on foreground solver for fringe updates
            if face_points and fg.ac_solver.face_inlet_vel is None:
                ac = fg.ac_solver
                ac.face_inlet_vel = np.broadcast_to(
                    np.asarray(ac.inlet_vel, dtype=np.float64)[None, None, :, None, None],
                    (ac.n_elem, 6, 3, ac.m, ac.m),
                ).copy()
                ac._native_eligible = False
                ac._backend = "numpy"
                # Switch overset fringe faces to velocity-specified characteristic/inlet transfer
                for e_f, f_f in face_points:
                    ac.dg_mesh.face_bc_ids[e_f, f_f] = 3

        # Discover background hole/overlap elements covered by foreground CurvedHexDGMesh
        holes: list[int] = []
        donors: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        # Note: donors stores per-volume-node interpolation weights for every bg hole element
        self._bg_node_donors: dict[int, list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for bg_e, o in enumerate(bg.octants):
            lo, hi = o.bounds(origin=bg.cfg.domain_origin, size=bg.cfg.domain_size)
            ctr = 0.5 * (lo + hi)
            matched_fg: tuple[int, int] | None = None
            for fg_id, (b_lo, b_hi) in enumerate(fg_boxes):
                if np.all(ctr >= b_lo + self.hole_margin) and np.all(ctr <= b_hi - self.hole_margin):
                    g = self.fgs[fg_id].dg_mesh
                    _, cand_elems = fg_trees[fg_id].query(ctr, k=min(8, g.n_elem))
                    cand_arr = np.atleast_1d(cand_elems)
                    for ce in cand_arr.tolist():
                        _, ok = _invert_curved_hex_point(g.xyz[ce], g.xi_1d, ctr)
                        if ok:
                            matched_fg = (fg_id, int(ce))
                            break
                if matched_fg is not None:
                    break
            if matched_fg is None:
                continue

            # Verify every Gauss node of bg_e is covered by a foreground donor
            xyz_bg = bg.elem_xyz(bg_e).reshape(-1, 3)
            fg_id = matched_fg[0]
            g = self.fgs[fg_id].dg_mesh
            node_list: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
            all_found = True
            for pt in xyz_bg:
                _, cands = fg_trees[fg_id].query(pt, k=min(8, g.n_elem))
                found_pt = False
                for ce in np.atleast_1d(cands).tolist():
                    xi_pt, ok = _invert_curved_hex_point(g.xyz[ce], g.xi_1d, pt)
                    if ok:
                        lx, _ = _lagrange_1d_eval_and_deriv(g.xi_1d, float(xi_pt[0]))
                        ly, _ = _lagrange_1d_eval_and_deriv(g.xi_1d, float(xi_pt[1]))
                        lz, _ = _lagrange_1d_eval_and_deriv(g.xi_1d, float(xi_pt[2]))
                        node_list.append((fg_id, int(ce), lx, ly, lz))
                        found_pt = True
                        break
                if not found_pt:
                    all_found = False
                    break
            if all_found:
                holes.append(bg_e)
                self._bg_node_donors[bg_e] = node_list

        self.bg_hole_elems = np.asarray(holes, dtype=np.int64)
        self.orphan_count = orphans

    def interpolate_bg_to_fg(
        self,
        *,
        apply_to_fg_bcs: bool = True,
    ) -> list[dict[tuple[int, int], np.ndarray]]:
        """Evaluate high-order background FR field at all foreground fringe face receptors."""
        outputs: list[dict[tuple[int, int], np.ndarray]] = []
        for rec in self.fg_receptors:
            fg_id = int(rec["fg_id"])
            fg = self.fgs[fg_id]
            m_fg = fg.ac_solver.m
            nv = fg.cfg.n_var
            vals_map: dict[tuple[int, int], np.ndarray] = {}
            for (e_f, f_f), pts_rec in rec["face_points"].items():
                arr = np.empty((nv, m_fg, m_fg), dtype=np.float64)
                for ii, jj, bg_e, lx, ly, lz in pts_rec:
                    u_bg = self.bg.states[bg_e]
                    arr[:, ii, jj] = np.einsum("i,j,k,vijk->v", lx, ly, lz, u_bg[:nv])
                vals_map[(e_f, f_f)] = arr
                if apply_to_fg_bcs and fg.ac_solver.face_inlet_vel is not None:
                    fg.ac_solver.face_inlet_vel[e_f, f_f] = arr[1:4]
            outputs.append(vals_map)
        return outputs

    def interpolate_fg_to_bg(
        self,
        *,
        apply_to_bg_state: bool = True,
    ) -> dict[int, np.ndarray]:
        """Evaluate high-order foreground FR field at covered background octree nodes."""
        out: dict[int, np.ndarray] = {}
        nv = self.bg.cfg.n_var
        for bg_e in self.bg_hole_elems.tolist():
            node_list = self._bg_node_donors[bg_e]
            shp = self.bg.states[bg_e].shape[1:]
            vals = np.empty((nv, len(node_list)), dtype=np.float64)
            for idx_n, (fg_id, fg_e, lx, ly, lz) in enumerate(node_list):
                u_fg = self.fgs[fg_id].state[fg_e, :nv]
                vals[:, idx_n] = np.einsum("i,j,k,vijk->v", lx, ly, lz, u_fg)
            arr = vals.reshape(nv, *shp)
            out[bg_e] = arr
            if apply_to_bg_state:
                self.bg.states[bg_e][:nv] = arr
        return out

    def step(self, dt: float | None = None) -> dict[str, float]:
        """Advance background octree FR and foreground curved-hex FR one coupled step."""
        dt_eff = (
            min([self.bg.estimate_dt()] + [fg.estimate_dt() for fg in self.fgs])
            if dt is None
            else float(dt)
        )
        self.interpolate_bg_to_fg(apply_to_fg_bcs=True)
        res_bg = self.bg.step(dt=dt_eff)
        res_fgs = [fg.step(dt=dt_eff) for fg in self.fgs]
        self.interpolate_fg_to_bg(apply_to_bg_state=True)
        res_max = max([res_bg] + res_fgs)
        return {
            "dt": dt_eff,
            "bg_residual": float(res_bg),
            "fg_max_residual": float(max(res_fgs)),
            "residual": float(res_max),
            "orphan_count": int(self.orphan_count),
        }

    def forward(self, n_steps: int = 5, *, dt: float | None = None) -> dict[str, Any]:
        """Run ``n_steps`` coupled high-order Overset FR iterations."""
        history: list[float] = []
        last: dict[str, Any] = {}
        for _ in range(int(n_steps)):
            last = self.step(dt=dt)
            history.append(last["residual"])
        return {
            **last,
            "steps": len(history),
            "residuals": history,
            "n_hole_elems": int(len(self.bg_hole_elems)),
            "total_dofs": int(self.bg.total_dofs + sum(fg.total_dofs for fg in self.fgs)),
            "bg_forces": self.bg.compute_forces(),
            "fg_forces": [fg.compute_forces() for fg in self.fgs],
        }


class SlidingWheelFRCoupler:
    """Exact conservative sliding-mesh rotor/stator interface for rotating wheel FR zones."""

    def __init__(
        self,
        rotor_theta_edges: np.ndarray,
        stator_theta_edges: np.ndarray,
        omega: float,
        theta0: float = 0.0,
        *,
        radius: float = 0.32,
        rotor_span: tuple[float, float] = (-0.11, 0.11),
        stator_span: tuple[float, float] = (-0.11, 0.11),
        annulus: bool = False,
    ) -> None:
        self.mortar = compat.amr_mortar.SlidingMortar(
            rotor_theta_edges,
            stator_theta_edges,
            omega,
            theta0,
            radius=radius,
            rotor_span=rotor_span,
            stator_span=stator_span,
            annulus=annulus,
        )

    def overlap(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.mortar.overlap(t)

    def project_flux(
        self,
        flux: np.ndarray,
        t: float,
        *,
        backend: str = "native_cpu",
        paired: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project flux across rotated sliding interface onto rotor and stator cells."""
        return self.mortar.project(flux, t, backend=backend, paired=paired)

    @staticmethod
    def conservation_error(rotor_int: np.ndarray, stator_int: np.ndarray) -> float:
        """Compute relative global integral imbalance ``|sum(rotor) + sum(stator)|``."""
        r_sum = np.asarray(rotor_int, dtype=np.float64).sum(axis=0)
        s_sum = np.asarray(stator_int, dtype=np.float64).sum(axis=0)
        denom = max(float(np.linalg.norm(r_sum)), float(np.linalg.norm(s_sum)), 1.0)
        return float(np.linalg.norm(r_sum + s_sum)) / denom
