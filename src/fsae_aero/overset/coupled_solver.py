"""Multi-zone coupled AC solver & differentiable adjoint with exact dW/dx_r."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from ..budget import BudgetExceededError
from ..geometry.sdf_field import SignedDistanceField
from ..physics import kernels
from ..physics.steady_ac import mv, outer, wall_partials
from ..physics.tble_wall_model import _solve_tridiag_batch
from ..physics.turbulence import FVTurbulenceZone, normalize_turb_model
from .assembly import ACTIVE, HOLE, RECEPTOR, OversetAssembly, OversetZone, assemble_overset
from .interpolation import OversetWeights, apply_fringe_flux_correction, build_interpolation_operator


class OversetCoupledACSolver:
    """Coupled multi-zone artificial-compressibility solver & discrete adjoint."""

    def __init__(
        self,
        zones: list[OversetZone],
        cfg: dict[str, Any],
        plan: dict[str, Any],
        *,
        solid_sdfs: list[SignedDistanceField] | None = None,
        double_fringe: bool = True,
        flux_correction: bool = True,
        local_timestep: bool = False,
        line_implicit_strands: bool = True,
        backend: str = "native_cpu",
    ) -> None:
        if backend not in ("native_cpu", "cpu", "cuda"):
            raise ValueError("expected CPU or CUDA backend")
        total_cells = sum(z.n_cells for z in zones)
        if total_cells > plan["cells"]:
            raise BudgetExceededError("Overset total cells exceed planned budget")

        self.zones = zones
        self.cfg = cfg
        self.plan = plan
        self.solid_sdfs = solid_sdfs
        self.double_fringe = double_fringe
        self.flux_correction = flux_correction
        self.local_timestep = bool(local_timestep)
        self.line_implicit_strands = bool(line_implicit_strands)
        self.backend = backend

        self.speed = float(cfg["speed"])
        self.rho = float(cfg.get("rho", 1.225))
        self.mu = float(cfg.get("mu", 1.81e-5))
        self.c = float(np.sqrt(cfg.get("zeta", 4.0 * self.speed**2)))
        self.law = cfg.get("wall_law", "spalding")
        self.dissipation = float(cfg.get("dissipation", 1.0))
        self.opts = dict(cuda=(backend == "cuda"), precision=plan["extension_precision"])

        dx_min = min(
            min(float(np.min(z.dx)) for z in zones),
            min(float(np.min(z.metrics[:, 1])) for z in zones if len(z.metrics)),
        )
        self.dt = float(cfg.get("cfl", 0.55) * dx_min / (3.0 * (self.c + self.speed)))

        self.assembly: OversetAssembly = assemble_overset(
            zones, solid_sdfs=solid_sdfs, double_fringe=double_fringe
        )
        self.interp: OversetWeights = build_interpolation_operator(zones, self.assembly)

        self.faces_packed: list[np.ndarray] = []
        self.scales: list[np.ndarray] = []
        self.fringe_normals: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._strand_smoothers: list[dict[str, Any] | None] = []
        cfl_num = float(cfg.get("cfl", 0.55))
        for zi, z in enumerate(zones):
            fi, fj, dir_axis, f_area = z.faces
            self.faces_packed.append(np.column_stack([fi, fj, dir_axis]).astype(np.int32))
            if self.local_timestep:
                # Per-cell pseudo-time stepping stabilizes anisotropic thin boundary layers & skewed TE prisms
                area_sum = (
                    np.bincount(fi, weights=f_area, minlength=z.n_cells).astype(float)
                    + np.bincount(fj, weights=f_area, minlength=z.n_cells).astype(float)
                )
                if z.wall_faces is not None and len(z.wall_faces["cell"]):
                    np.add.at(area_sum, z.wall_faces["cell"], z.wall_faces["area"])
                for b_ids, b_area in z.boundary:
                    if len(b_ids):
                        np.add.at(area_sum, b_ids, b_area)
                dt_area = cfl_num * np.maximum(z.volumes, 1e-30) / np.maximum(
                    1.5 * (self.c + self.speed) * area_sum, 1e-30
                )
                dt_cap = cfl_num * np.asarray(z.dx, dtype=float) / max(
                    3.0 * (self.c + self.speed), 1e-12
                )
                if self.line_implicit_strands and z.strand_meta is not None:
                    # With 1D wall-normal TDMA IRS active, allow higher lateral-scale CFL safely
                    foc = np.asarray(z.strand_meta["face_of_cell"], dtype=int)
                    is_lat = foc[fi] != foc[fj]
                    lat_area = (
                        np.bincount(fi[is_lat], weights=f_area[is_lat], minlength=z.n_cells).astype(float)
                        + np.bincount(fj[is_lat], weights=f_area[is_lat], minlength=z.n_cells).astype(float)
                    )
                    dt_lat = cfl_num * np.maximum(z.volumes, 1e-30) / np.maximum(
                        1.5 * (self.c + self.speed) * lat_area, 1e-30
                    )
                    dt_cell = np.minimum(dt_lat, np.minimum(dt_cap, 1.5 * dt_area))
                elif z.srd_graph is not None:
                    # Cut-Cell SRD background merges tiny cut cells to V_hat -> scale dt by cell dx
                    dt_cell = cfl_num * np.asarray(z.dx, dtype=float) / max(
                        3.0 * (self.c + self.speed), 1e-12
                    )
                else:
                    dt_cell = np.minimum(dt_area, dt_cap)
                self.scales.append(dt_cell / np.maximum(z.volumes, 1e-30))
            else:
                self.scales.append(self.dt / np.maximum(z.volumes, 1e-30))
            self._strand_smoothers.append(
                self._build_strand_smoother(zi, z)
                if (self.line_implicit_strands and z.strand_meta is not None)
                else None
            )
            # Collect active<->receptor interface normals & areas for mass-flux correction
            act = self.assembly.iblank[zi] == ACTIVE
            rec = self.assembly.iblank[zi] == RECEPTOR
            r_list: list[int] = []
            n_list: list[np.ndarray] = []
            a_list: list[float] = []
            for a_idx, b_idx, d_ax, ar in zip(
                fi.tolist(), fj.tolist(), dir_axis.tolist(), z.faces[3].tolist()
            ):
                ax = abs(d_ax) - 1
                sgn = 1.0 if d_ax > 0 else -1.0
                if act[a_idx] and rec[b_idx]:
                    nv = np.zeros(3)
                    nv[ax] = sgn
                    r_list.append(b_idx)
                    n_list.append(nv)
                    a_list.append(ar)
                elif act[b_idx] and rec[a_idx]:
                    nv = np.zeros(3)
                    nv[ax] = -sgn
                    r_list.append(a_idx)
                    n_list.append(nv)
                    a_list.append(ar)
            if r_list:
                self.fringe_normals.append(
                    (
                        np.asarray(r_list, dtype=int),
                        np.asarray(n_list, dtype=float),
                        np.asarray(a_list, dtype=float),
                    )
                )
            else:
                self.fringe_normals.append(
                    (np.empty(0, dtype=int), np.empty((0, 3)), np.empty(0))
                )

        # Optional Brinkman solid forcing on background zone(s) for covered/solid cells
        self.eta = float(cfg.get("ibm_eta", 1e-8))
        self.eps = float(cfg.get("ibm_eps", 0.75 * dx_min))
        self.sigmas: list[np.ndarray] = []
        for zi, z in enumerate(zones):
            sig = np.zeros(z.n_cells, dtype=float)
            if solid_sdfs and zi == 0:
                for sdf in solid_sdfs:
                    phi = sdf.query(z.centers)["phi"]
                    sig = np.maximum(sig, sdf.indicator(phi, self.eps) / self.eta)
            self.sigmas.append(sig)

        self.cutcell_wheel_vel: list[np.ndarray | float] = []
        wheels_cfg = cfg.get("wheels", [])
        for z in zones:
            cw = z.cutcell_wall
            if cw is not None and wheels_cfg and "facet_tag" in cw and "facet_center" in cw:
                wv = np.zeros_like(cw["facet_center"], dtype=float)
                tire = np.flatnonzero(cw["facet_tag"] == "wheels")
                if len(tire):
                    axles = np.array([w["origin"] for w in wheels_cfg], dtype=float)
                    wid = cKDTree(axles).query(cw["facet_center"][tire])[1]
                    for k, wspec in enumerate(wheels_cfg):
                        ids = tire[wid == k]
                        omega = wspec.get("omega", cfg.get("wheel_omega", 0.0))
                        if np.isscalar(omega):
                            omega = (0.0, float(omega), 0.0)
                        wv[ids] = np.cross(omega, cw["facet_center"][ids] - axles[k])
                self.cutcell_wheel_vel.append(wv)
            else:
                self.cutcell_wheel_vel.append(0.0)

        self.states: list[np.ndarray] = []
        self.turb_model = normalize_turb_model(cfg.get("turb_model", "mixing_length"))
        self.zone_metrics: list[np.ndarray] = []
        self.turb_zones: list[FVTurbulenceZone] = []
        for zi, z in enumerate(zones):
            st = np.zeros((z.n_cells, 4), dtype=float)
            st[:, 1] = self.speed
            self.states.append(st)
            zm = np.array(z.metrics, dtype=float, copy=True)
            if self.turb_model == "mixing_length":
                self.zone_metrics.append(zm)
            else:
                zm[:, 2] = 0.0
                self.zone_metrics.append(zm)
                wd = (
                    np.asarray(z.wall_distance, dtype=float)
                    if z.wall_distance is not None
                    else np.full(z.n_cells, 1.0, dtype=float)
                )
                self.turb_zones.append(
                    FVTurbulenceZone(
                        self.turb_model,
                        n_cells=z.n_cells,
                        faces_packed=self.faces_packed[zi],
                        face_area=z.faces[3],
                        face_dist=zm[:, 1],
                        volumes=z.volumes,
                        dx=z.dx,
                        wall_distance=wd,
                        rho=self.rho,
                        mu=self.mu,
                        speed=self.speed,
                    )
                )

    def reassemble(self) -> None:
        """Re-run IHC and interpolation operator after rigid/deforming zone motion."""
        self.assembly = assemble_overset(
            self.zones, solid_sdfs=self.solid_sdfs, double_fringe=self.double_fringe
        )
        self.interp = build_interpolation_operator(self.zones, self.assembly)

    def pack_state(self, states: list[np.ndarray]) -> np.ndarray:
        return np.vstack(states)

    def unpack_state(self, flat: np.ndarray) -> list[np.ndarray]:
        arr = flat.reshape(-1, 4)
        out: list[np.ndarray] = []
        for zi, z in enumerate(self.zones):
            o = self.interp.offsets[zi]
            out.append(arr[o : o + z.n_cells].copy())
        return out

    def exchange_receptors(self, states: list[np.ndarray]) -> list[np.ndarray]:
        """Overwrite RECEPTOR cells via W * q and enforce fringe mass-flux balance."""
        out = [s.copy() for s in states]
        flat = self.pack_state(out)
        if len(self.interp.receptor_global):
            interp_vals = self.interp.W[self.interp.receptor_global] @ flat
            for idx, (zi, c) in enumerate(
                zip(self.interp.receptor_zone, self.interp.receptor_cell)
            ):
                out[int(zi)][int(c)] = interp_vals[idx]

        if self.flux_correction:
            for zi in range(len(self.zones)):
                r_ids, normals, areas = self.fringe_normals[zi]
                if len(r_ids):
                    out[zi][r_ids, 1:] = apply_fringe_flux_correction(
                        out[zi][r_ids, 1:], normals, areas
                    )
        return out

    def zone_explicit_rhs(self, zi: int, state: np.ndarray) -> np.ndarray:
        """Volume-integrated interior + BC + wall-law RHS for zone zi."""
        z = self.zones[zi]
        vel = state[:, 1:]
        rhs = kernels._ac_faces(
            self.faces_packed[zi],
            self.zone_metrics[zi],
            state,
            self.c,
            self.mu / self.rho,
            self.dissipation,
            self.cfg.get("fourth", False),
        )
        if self.turb_zones:
            rhs[:, 1:] += self.turb_zones[zi].momentum_diffusion_rhs(vel)
        farfield = bool(self.cfg.get("farfield", True))
        for f, (ids, area) in enumerate(z.boundary):
            if not len(ids):
                continue
            axis = f // 2
            sign = 2 * (f % 2) - 1
            if farfield and f != 4:
                normal = vel[ids, axis] * sign
                target = self.speed * sign if axis == 0 else 0.0
                un = 0.5 * (normal + target + state[ids, 0] / self.c)
                p = 0.5 * (state[ids, 0] + self.c * (normal - target))
                v = np.where((un > 0)[:, None], vel[ids], [self.speed, 0.0, 0.0])
                v[:, axis] = un * sign
                rhs[ids, 0] -= area * self.c**2 * un
                rhs[ids, 1:] -= (area * un)[:, None] * v
                rhs[ids, axis + 1] -= sign * area * p
            elif f == 4 and z.origin is not None and abs(float(z.origin[2])) < 1e-12:
                rhs[ids, axis + 1] -= sign * area * state[ids, 0]
                ground = kernels.offwall_wall_model(
                    vel[ids],
                    (0, 0, -1),
                    0.5 * z.dx[ids],
                    self.rho,
                    self.mu,
                    wall_velocity=(self.cfg.get("ground_speed", 0.0), 0.0, 0.0),
                    law="spalding" if self.law == "tble_1d" else self.law,
                    **self.opts,
                )
                rhs[ids, 1:] += ground[:, :3] * (area / self.rho)[:, None]

        # Solid wall boundary faces on near-body overset zones
        if z.wall_faces is not None and len(z.wall_faces["cell"]):
            wf = z.wall_faces
            w_cell = wf["cell"]
            w_norm = wf["normal"]
            w_dist = wf["distance"]
            w_area = wf["area"]
            act_wall = self.assembly.iblank[zi][w_cell] == ACTIVE
            if np.any(act_wall):
                wc = w_cell[act_wall]
                wn = w_norm[act_wall]
                wd = w_dist[act_wall]
                wa = w_area[act_wall]
                # Wall pressure force on fluid (-p*n*A -> rhs = -p*n*A) & viscous wall shear
                rhs[wc, 1:] -= (state[wc, 0] * wa)[:, None] * wn
                shear = kernels.offwall_wall_model(
                    vel[wc], wn, wd, self.rho, self.mu, law=self.law, **self.opts
                )[:, :3]
                rhs[wc, 1:] += shear * (wa / self.rho)[:, None]

        # Uncovered Cut-Cell wall pressure & shear on hybrid background zones
        if z.cutcell_wall is not None and len(z.cutcell_wall["facet_cell"]):
            cw = z.cutcell_wall
            w = cw["wall_ids"]
            act_w = w[self.assembly.iblank[zi][w] == ACTIVE]
            if len(act_w):
                rhs[act_w, 1:] -= (state[act_w, 0] * cw["A_wall"][act_w])[:, None] * cw["n_wall"][act_w]
            fc = cw["facet_cell"]
            act_f = self.assembly.iblank[zi][fc] == ACTIVE
            if np.any(act_f):
                fc_a = fc[act_f]
                samp_a = cw["facet_exchange"][act_f]
                wv_all = self.cutcell_wheel_vel[zi]
                wv_a = wv_all[act_f] if isinstance(wv_all, np.ndarray) else 0.0
                sh = (
                    kernels.offwall_wall_model(
                        vel[samp_a],
                        cw["facet_normal"][act_f],
                        cw["facet_distance"][act_f],
                        self.rho,
                        self.mu,
                        wall_velocity=wv_a,
                        law="spalding" if self.law == "tble_1d" else self.law,
                        **self.opts,
                    )[:, :3]
                    * cw["facet_area"][act_f, None]
                    / self.rho
                )
                for k in range(3):
                    rhs[:, k + 1] += np.bincount(fc_a, sh[:, k], minlength=z.n_cells)
        return rhs

    def increment(self, states: list[np.ndarray]) -> list[np.ndarray]:
        """Single coupled step delta across active cells + overset exchange."""
        ex = self.exchange_receptors(states)
        nxt = []
        for zi, z in enumerate(self.zones):
            cur = ex[zi]
            rhs = self.zone_explicit_rhs(zi, cur) * self.scales[zi][:, None]
            if z.srd_graph is not None:
                rhs[self.assembly.iblank[zi] != ACTIVE] = 0.0
                rhs = kernels.delta_srd_step(rhs, z.srd_graph, **self.opts)
            cand = cur.copy()
            act = self.assembly.iblank[zi] == ACTIVE
            sig = self.sigmas[zi]
            dt_act = (
                self.scales[zi][act] * np.maximum(z.volumes[act], 1e-30)
                if self.local_timestep
                else self.dt
            )
            denom = 1.0 + dt_act * sig[act]
            cand[act, 0] = (
                (cur[act, 0] + rhs[act, 0]) / denom
                if self.local_timestep
                else (cur[act, 0] + rhs[act, 0])
            )
            cand[act, 1:] = (cur[act, 1:] + rhs[act, 1:]) / denom[:, None]
            delta = cand - states[zi]
            if self._strand_smoothers[zi] is not None:
                delta = self._apply_strand_line_implicit(zi, delta)
            nxt.append(delta)
        return nxt

    def _build_strand_smoother(self, zi: int, z: OversetZone) -> dict[str, Any] | None:
        """Build batched 1D wall-normal TDMA coefficients for a Strand foreground zone."""
        meta = z.strand_meta
        if meta is None:
            return None
        foc = np.asarray(meta["face_of_cell"], dtype=int)
        loc = np.asarray(meta["layer_of_cell"], dtype=int)
        k_clip = np.asarray(meta["k_clip"], dtype=int)
        n_strands = len(k_clip)
        max_k = int(np.max(k_clip)) if n_strands else 0
        if max_k < 2 or not n_strands:
            return None

        col_cells = np.full((n_strands, max_k), -1, dtype=int)
        col_cells[foc, loc] = np.arange(z.n_cells, dtype=int)
        act_mask = (col_cells >= 0) & (self.assembly.iblank[zi][np.maximum(col_cells, 0)] == ACTIVE)

        valid_pairs = act_mask[:, :-1] & act_mask[:, 1:]
        c0 = np.maximum(col_cells[:, :-1], 0)
        c1 = np.maximum(col_cells[:, 1:], 0)
        d_pair = np.where(
            valid_pairs,
            np.linalg.norm(z.centers[c1] - z.centers[c0], axis=2),
            1.0,
        )
        d_pair = np.maximum(d_pair, 1e-9)

        dt_col = np.where(
            col_cells >= 0,
            self.scales[zi][np.maximum(col_cells, 0)] * z.volumes[np.maximum(col_cells, 0)],
            0.0,
        )
        dt_pair = 0.5 * (dt_col[:, :-1] + dt_col[:, 1:])
        nu_eff = (self.mu / self.rho) + 0.02 * self.speed * np.maximum(
            z.wall_distance[c0] if z.wall_distance is not None else 0.01, 1e-6
        )
        # Combined viscous + acoustic implicit residual smoothing along wall normal
        eps_face = np.where(
            valid_pairs,
            np.maximum(
                0.5 * ((self.c * dt_pair / d_pair) ** 2) + (dt_pair * nu_eff) / (d_pair**2) - 0.125,
                0.0,
            ),
            0.0,
        )

        sub = np.zeros((n_strands, max_k), dtype=float)
        sup = np.zeros((n_strands, max_k), dtype=float)
        diag = np.ones((n_strands, max_k), dtype=float)
        sub[:, 1:] = -eps_face
        sup[:, :-1] = -eps_face
        diag[:, :-1] += eps_face
        diag[:, 1:] += eps_face
        # Wall-layer implicit stabilization against thin first-cell wall pressure/shear stiffness
        wd0 = np.maximum(
            z.wall_distance[np.maximum(col_cells[:, 0], 0)] if z.wall_distance is not None else 1e-3,
            1e-9,
        )
        diag[:, 0] += np.where(
            act_mask[:, 0],
            0.25 * ((self.c * dt_col[:, 0] / (2.0 * wd0)) ** 2)
            + (dt_col[:, 0] * (self.mu / self.rho)) / ((2.0 * wd0) ** 2),
            0.0,
        )

        return {
            "col_cells": col_cells,
            "act_mask": act_mask,
            "sub": sub,
            "diag": diag,
            "sup": sup,
            "max_k": max_k,
        }

    def _apply_strand_line_implicit(self, zi: int, delta: np.ndarray) -> np.ndarray:
        """Apply batched 1D wall-normal TDMA preconditioning to active strand increments."""
        sm = self._strand_smoothers[zi]
        if sm is None:
            return delta
        col = sm["col_cells"]
        act = sm["act_mask"]
        out = delta.copy()
        for v in range(4):
            rhs_v = np.where(act, delta[np.maximum(col, 0), v], 0.0)
            sol_v = _solve_tridiag_batch(sm["sub"], sm["diag"], sm["sup"], rhs_v)
            vals = out[:, v]
            vals[col[act]] = sol_v[act]
        return out

    def forces(self, states: list[np.ndarray] | None = None) -> np.ndarray:
        """Total aerodynamic force vector integrated over ACTIVE near-body & uncovered Cut-Cell wall faces."""
        st_list = self.states if states is None else states
        total = np.zeros(3, dtype=float)
        for zi, z in enumerate(self.zones):
            if z.wall_faces is not None and len(z.wall_faces["cell"]):
                wf = z.wall_faces
                wc = wf["cell"]
                act = self.assembly.iblank[zi][wc] == ACTIVE
                if np.any(act):
                    wc = wc[act]
                    wn = wf["normal"][act]
                    wd = wf["distance"][act]
                    wa = wf["area"][act]
                    vel = st_list[zi][wc, 1:]
                    shear = kernels.offwall_wall_model(
                        vel, wn, wd, self.rho, self.mu, law=self.law, **self.opts
                    )[:, :3]
                    p_force = self.rho * st_list[zi][wc, 0][:, None] * wn
                    total += ((p_force - shear) * wa[:, None]).sum(0)
            if z.cutcell_wall is not None and len(z.cutcell_wall["facet_cell"]):
                cw = z.cutcell_wall
                fc = cw["facet_cell"]
                act_f = self.assembly.iblank[zi][fc] == ACTIVE
                if np.any(act_f):
                    fc_a = fc[act_f]
                    samp_a = cw["facet_exchange"][act_f]
                    wv_all = self.cutcell_wheel_vel[zi]
                    wv_a = wv_all[act_f] if isinstance(wv_all, np.ndarray) else 0.0
                    sh = kernels.offwall_wall_model(
                        st_list[zi][samp_a, 1:],
                        cw["facet_normal"][act_f],
                        cw["facet_distance"][act_f],
                        self.rho,
                        self.mu,
                        wall_velocity=wv_a,
                        law="spalding" if self.law == "tble_1d" else self.law,
                        **self.opts,
                    )[:, :3]
                    p_f = self.rho * st_list[zi][fc_a, 0][:, None] * cw["facet_normal"][act_f]
                    total += ((p_f - sh) * cw["facet_area"][act_f, None]).sum(0)
        return total

    def forward(
        self, max_wall_sec: float | None = None, *, history: list[dict[str, float]] | None = None
    ) -> dict[str, Any]:
        start = perf_counter()
        states = self.exchange_receptors(self.states)
        tol = float(self.cfg.get("tolerance", 1e-6))
        steps = int(self.cfg.get("steps", 400))
        residual = np.inf
        step = 0
        for step in range(1, steps + 1):
            deltas = self.increment(states)
            residual = max(
                float(
                    max(np.max(np.abs(d[:, 0])) / self.c, np.max(np.abs(d[:, 1:])))
                    / self.speed
                )
                for d in deltas
            )
            if history is not None:
                history.append({"iter": step, "residual": residual})
            if not np.isfinite(residual):
                raise FloatingPointError("Overset AC solver diverged")
            if residual < tol:
                states = [s + d for s, d in zip(states, deltas)]
                break
            s1 = self.exchange_receptors([s + d for s, d in zip(states, deltas)])
            d1 = self.increment(s1)
            s2 = self.exchange_receptors(
                [0.75 * s + 0.25 * (a + d) for s, a, d in zip(states, s1, d1)]
            )
            d2 = self.increment(s2)
            states = self.exchange_receptors(
                [(s + 2.0 * (b + d)) / 3.0 for s, b, d in zip(states, s2, d2)]
            )
            if self.turb_zones:
                for zi, z in enumerate(self.zones):
                    self.turb_zones[zi].step(
                        states[zi],
                        self.scales[zi],
                        active_mask=(self.assembly.iblank[zi] == ACTIVE),
                        wall_faces=z.wall_faces,
                    )
                if self.turb_zones[0].n_vars > 0 and len(self.interp.receptor_global):
                    q_flat = np.vstack([tz.q for tz in self.turb_zones])
                    ex_q = self.interp.W[self.interp.receptor_global] @ q_flat
                    for idx, (rzi, rc) in enumerate(
                        zip(self.interp.receptor_zone, self.interp.receptor_cell)
                    ):
                        self.turb_zones[int(rzi)].q[int(rc)] = ex_q[idx]
            if max_wall_sec is not None and perf_counter() - start > max_wall_sec:
                raise BudgetExceededError("Overset solve exceeded time budget")

        self.states = states
        force = self.forces(states)
        q = 0.5 * self.rho * (self.speed**2)
        out = dict(
            steps=step,
            residual=float(residual),
            converged=bool(residual < tol),
            forces=force,
            CD=float(force[0] / (q * float(self.cfg.get("reference_area", 1.0)))),
            CL=float(force[2] / (q * float(self.cfg.get("reference_area", 1.0)))),
            orphan_count=self.assembly.orphan_count,
            zone_stats=self.assembly.zone_stats,
        )
        if self.turb_zones:
            out["turbulence"] = [tz.summary() for tz in self.turb_zones]
        return out

    def steady_residual(self, states: list[np.ndarray]) -> np.ndarray:
        """Coupled global steady residual vector (ACTIVE balance, RECEPTOR q_r - W q_d, HOLE q_h)."""
        flat = self.pack_state(states)
        res_blocks: list[np.ndarray] = []
        w_res = flat - self.interp.W @ flat
        for zi, z in enumerate(self.zones):
            st = states[zi]
            rhs = self.zone_explicit_rhs(zi, st)
            rhs[:, 1:] -= (z.volumes * self.sigmas[zi])[:, None] * st[:, 1:]
            ib = self.assembly.iblank[zi]
            o = self.interp.offsets[zi]
            r_z = np.zeros_like(st)
            act = ib == ACTIVE
            rec = ib == RECEPTOR
            hol = ib == HOLE
            r_z[act] = rhs[act]
            r_z[rec] = w_res[o : o + z.n_cells][rec]
            r_z[hol] = st[hol]
            res_blocks.append(r_z)
        return np.vstack(res_blocks).ravel()

    def build_coupled_jacobian(self, states: list[np.ndarray]) -> sparse.csc_matrix:
        """Assemble exact coupled global Jacobian J = d(steady_residual)/d(global_state)."""
        n_total = self.interp.total_cells
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []

        def _add_blocks(r_glob: np.ndarray, c_glob: np.ndarray, B: np.ndarray) -> None:
            rr = 4 * r_glob[:, None, None] + np.arange(4)[:, None]
            cc = 4 * c_glob[:, None, None] + np.arange(4)
            rr, cc = np.broadcast_arrays(rr, cc)
            rows_list.append(rr.ravel())
            cols_list.append(cc.ravel())
            vals_list.append(B.ravel())

        c, D = self.c, self.dissipation
        for zi, z in enumerate(self.zones):
            U = states[zi]
            ib = self.assembly.iblank[zi]
            act = ib == ACTIVE
            off = self.interp.offsets[zi]
            fi, fj, f, area = z.faces
            axis_f = np.abs(f) - 1
            sign_f = np.where(f > 0, 1.0, -1.0)
            n = np.eye(3)[axis_f] * sign_f[:, None]
            _, d, lm = z.metrics.T
            a, b = U[fi], U[fj]
            vel = 0.5 * (a[:, 1:] + b[:, 1:])
            jump = b[:, 1:] - a[:, 1:]
            speed = np.linalg.norm(jump, axis=1)
            un = (vel * n).sum(1) - 0.5 * D * (b[:, 0] - a[:, 0]) / c
            visc = (self.mu / self.rho + lm**2 * speed / d) / d
            coeff = 0.5 * D * np.abs(un) + visc
            adv = vel - 0.5 * D * np.sign(un)[:, None] * jump
            diffusion = coeff[:, None, None] * np.eye(3) + (
                lm**2 / d**2 / np.maximum(speed, 1e-30)
            )[:, None, None] * outer(jump, jump)

            for sign, col in ((1, fi), (-1, fj)):
                A = np.empty((len(fi), 4, 4), dtype=float)
                A[:, 0, 0] = 0.5 * sign * D * c
                A[:, 0, 1:] = 0.5 * c * c * n
                A[:, 1:, 0] = 0.5 * (sign * D / c * adv + n)
                A[:, 1:, 1:] = (
                    0.5
                    * (
                        outer(adv, n)
                        + un[:, None, None] * np.eye(3)
                        + sign * D * c * outer(n, n)
                    )
                    + sign * diffusion
                )
                A *= area[:, None, None]
                mi = act[fi]
                if np.any(mi):
                    _add_blocks(off + fi[mi], off + col[mi], -A[mi])
                mj = act[fj]
                if np.any(mj):
                    _add_blocks(off + fj[mj], off + col[mj], A[mj])

            farfield = bool(self.cfg.get("farfield", True))
            for face, (ids, areas) in enumerate(z.boundary):
                if not len(ids):
                    continue
                use = act[ids]
                if not np.any(use):
                    continue
                uids = ids[use]
                uareas = areas[use]
                k = face // 2
                s = 2 * (face % 2) - 1
                B = np.zeros((len(uids), 4, 4), dtype=float)
                if farfield and face != 4:
                    normal = np.eye(3)[k] * s
                    target = self.speed * normal[0]
                    un_b = 0.5 * (s * U[uids, k + 1] + target + U[uids, 0] / c)
                    out = un_b > 0
                    v = np.where(out[:, None], U[uids, 1:], [self.speed, 0.0, 0.0])
                    v[:, k] = 2.0 * un_b * s
                    B[:, 0, 0] = 0.5 * c
                    B[:, 0, k + 1] = 0.5 * s * c * c
                    B[:, 1:, 0] = 0.5 * (v / c + normal)
                    B[:, 1:, 1:] = (out * un_b)[:, None, None] * (
                        np.eye(3) - np.outer(normal, normal)
                    )
                    B[:, 1:, k + 1] += 0.5 * s * (v + c * normal)
                elif face == 4 and z.origin is not None and abs(float(z.origin[2])) < 1e-12:
                    B[:, k + 1, 0] = s
                    v_g = U[uids, 1:] - [self.cfg.get("ground_speed", 0.0), 0.0, 0.0]
                    _, dv_g, _ = wall_partials(
                        self, v_g, np.broadcast_to([0.0, 0.0, -1.0], v_g.shape), 0.5 * z.dx[uids]
                    )
                    B[:, 1:, 1:] -= dv_g / self.rho
                _add_blocks(off + uids, off + uids, -uareas[:, None, None] * B)

            if z.wall_faces is not None and len(z.wall_faces["cell"]):
                wf = z.wall_faces
                w_cell = wf["cell"]
                use_w = act[w_cell]
                if np.any(use_w):
                    wc = w_cell[use_w]
                    wn = wf["normal"][use_w]
                    wd = wf["distance"][use_w]
                    wa = wf["area"][use_w]
                    _, dv_w, _ = wall_partials(self, U[wc, 1:], wn, wd)
                    Bw = np.zeros((len(wc), 4, 4), dtype=float)
                    Bw[:, 1:, 0] = -wa[:, None] * wn
                    Bw[:, 1:, 1:] = dv_w * (wa / self.rho)[:, None, None]
                    _add_blocks(off + wc, off + wc, Bw)

            # Diagonal Brinkman on active cells + Identity on HOLE/RECEPTOR
            sig_act = self.sigmas[zi]
            act_ids = np.flatnonzero(act & (sig_act > 0))
            if len(act_ids):
                Bb = np.zeros((len(act_ids), 4, 4), dtype=float)
                Bb[:, 1:, 1:] = -(z.volumes[act_ids] * sig_act[act_ids])[:, None, None] * np.eye(3)
                _add_blocks(off + act_ids, off + act_ids, Bb)

            non_act = np.flatnonzero(~act)
            if len(non_act):
                eye_blk = np.broadcast_to(np.eye(4), (len(non_act), 4, 4)).copy()
                _add_blocks(off + non_act, off + non_act, eye_blk)

        # Receptor coupling off-diagonal: -w_rd * I_4
        rec_g = self.interp.receptor_global
        if len(rec_g):
            r_rep = np.repeat(rec_g, self.interp.donor_global.shape[1])
            d_rep = self.interp.donor_global.ravel()
            w_rep = self.interp.weights.ravel()
            nz = w_rep != 0.0
            if np.any(nz):
                B_rec = -w_rep[nz, None, None] * np.eye(4)[None, :, :]
                _add_blocks(r_rep[nz], d_rep[nz], B_rec)

        r_all = np.concatenate(rows_list)
        c_all = np.concatenate(cols_list)
        v_all = np.concatenate(vals_list)
        J = sparse.coo_matrix((v_all, (r_all, c_all)), shape=(4 * n_total, 4 * n_total)).tocsc()
        J.eliminate_zeros()
        return J

    def solve_linear(
        self, J: sparse.csc_matrix, rhs: np.ndarray, *, transpose: bool = False, linear_solver: str = "auto"
    ) -> np.ndarray:
        mode = linear_solver
        if mode == "auto":
            mode = "direct" if self.interp.total_cells <= 4096 else "gmres"
        b = np.asarray(rhs, dtype=float).ravel()
        norm_b = float(np.linalg.norm(b))
        if norm_b == 0.0:
            return np.zeros_like(b)
        if mode == "direct":
            return sparse.linalg.splu(J).solve(b, trans="T" if transpose else "N")
        A = (J.T if transpose else J).tocsr()
        coo = A.tocoo()
        same = (coo.row // 4) == (coo.col // 4)
        diag_blocks = np.zeros((self.interp.total_cells, 4, 4), dtype=float)
        np.add.at(
            diag_blocks,
            (coo.row[same] // 4, coo.row[same] % 4, coo.col[same] % 4),
            coo.data[same],
        )
        inv_blocks = np.linalg.inv(diag_blocks)
        M = sparse.linalg.LinearOperator(
            A.shape,
            matvec=lambda x: np.einsum("nij,nj->ni", inv_blocks, x.reshape(-1, 4)).ravel(),
            dtype=float,
        )
        method = sparse.linalg.gmres if mode == "gmres" else sparse.linalg.bicgstab
        kw = {"restart": 50} if mode == "gmres" else {}
        x, _ = method(A, b, M=M, rtol=1e-10, atol=0.0, maxiter=400, **kw)
        rel = float(np.linalg.norm(A @ x - b) / norm_b)
        if not np.isfinite(rel) or rel > 1e-4:
            ilu = sparse.linalg.spilu(A.tocsc(), drop_tol=1e-3, fill_factor=10)
            M_ilu = sparse.linalg.LinearOperator(A.shape, matvec=ilu.solve, dtype=float)
            x, _ = method(A, b, M=M_ilu, rtol=1e-10, atol=0.0, maxiter=400, **kw)
        return x

    def rigid_translation_gradient(
        self,
        force_weights: np.ndarray | list[float],
        moving_zone_idx: int = 1,
        *,
        linear_solver: str = "auto",
    ) -> dict[str, Any]:
        """Exact discrete adjoint dJ/d(translation) of moving_zone_idx including dW/dx_r."""
        w_obj = np.asarray(force_weights, dtype=float).reshape(3)
        flat = self.pack_state(self.states)
        dJ_dU = np.zeros_like(flat)

        # Partial dJ / dU over near-body wall faces
        for zi, z in enumerate(self.zones):
            if z.wall_faces is None or not len(z.wall_faces["cell"]):
                continue
            wf = z.wall_faces
            wc = wf["cell"]
            act = self.assembly.iblank[zi][wc] == ACTIVE
            if not np.any(act):
                continue
            wc = wc[act]
            wn = wf["normal"][act]
            wd = wf["distance"][act]
            wa = wf["area"][act]
            off = self.interp.offsets[zi]
            _, dv_w, _ = wall_partials(self, self.states[zi][wc, 1:], wn, wd)
            t_vec = w_obj[None, :] * wa[:, None]
            np.add.at(dJ_dU[:, 0], off + wc, self.rho * (t_vec * wn).sum(1))
            np.add.at(dJ_dU[:, 1:], off + wc, -mv(dv_w.transpose(0, 2, 1), t_vec))

        J = self.build_coupled_jacobian(self.states)
        psi = self.solve_linear(J, -dJ_dU, transpose=True, linear_solver=linear_solver).reshape(-1, 4)

        # Receptor residual R_r = q_r - sum_d w_rd q_d -> dJ/dt += psi_r^T * (-sum_d (dw_rd/dt) q_d)
        grad_t = np.zeros(3, dtype=float)
        if len(self.interp.receptor_global):
            rz = self.interp.receptor_zone
            dz = self.interp.donor_zone
            rec_moving = rz == moving_zone_idx
            don_moving = dz == moving_zone_idx
            # Moving receptor: d(x_r)/dt = +I; Moving donor: d(x_d - x_r)/dt = +I => effective dx_r = -I
            sgn = np.where(rec_moving, 1.0, np.where(don_moving, -1.0, 0.0))
            active_w = sgn != 0.0
            if np.any(active_w):
                idx = np.flatnonzero(active_w)
                r_g = self.interp.receptor_global[idx]
                d_g = self.interp.donor_global[idx]
                dw = self.interp.dweights_dxr[idx]  # (M, K, 3)
                q_d = flat[d_g]  # (M, K, 4)
                psi_r = psi[r_g]  # (M, 4)
                # Contribution per receptor & axis: -sgn * sum_{k, v} psi_r[v] * dw[k, ax] * q_d[k, v]
                pq = np.einsum("mv,mkv->mk", psi_r, q_d)  # (M, K)
                sens = -sgn[idx, None] * np.einsum("mk,mka->ma", pq, dw)
                grad_t += sens.sum(0)

        return {"grad_translation": grad_t, "psi": psi}


def overset_steady_solve(
    solver: OversetCoupledACSolver,
    max_wall_sec: float | None = 120.0,
    *,
    linear_solver: str = "auto",
) -> dict[str, Any]:
    """Damped Newton solver for coupled multi-zone OversetCoupledACSolver."""
    start = perf_counter()
    tol = float(solver.cfg.get("tolerance", 1e-6))
    solver.states = solver.exchange_receptors(solver.states)
    for step in range(1, int(solver.cfg.get("steps", 40)) + 1):
        if max_wall_sec is not None and perf_counter() - start > max_wall_sec:
            raise BudgetExceededError("Overset steady solve exceeded time budget")
        res_vec = solver.steady_residual(solver.states)
        norm_inf = float(
            np.max(
                np.abs(res_vec.reshape(-1, 4))
                / [solver.c, 1.0, 1.0, 1.0]
            )
            / max(solver.speed, 1e-9)
        )
        res_scale = float(np.linalg.norm(res_vec))
        if norm_inf < tol:
            return dict(converged=True, steps=step, residual=norm_inf, force=solver.forces())
        J = solver.build_coupled_jacobian(solver.states)
        step_vec = solver.solve_linear(J, res_vec, linear_solver=linear_solver).reshape(-1, 4)
        base_flat = solver.pack_state(solver.states)
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            trial_states = solver.unpack_state(base_flat - alpha * step_vec)
            trial_res = float(np.linalg.norm(solver.steady_residual(trial_states)))
            if np.isfinite(trial_res) and trial_res < res_scale:
                solver.states = trial_states
                accepted = True
                break
        if not accepted:
            solver.states = solver.unpack_state(base_flat - 0.25 * step_vec)
    raise RuntimeError(f"Overset steady solve failed at norm_inf={norm_inf:.3e}")
