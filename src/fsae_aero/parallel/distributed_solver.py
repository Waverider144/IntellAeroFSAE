"""Distributed MPI + OpenMP/CUDA solvers for WM-IBM and Cut-Cell Delta-SRD."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..budget import BudgetExceededError
from ..geometry.sdf_field import SignedDistanceField
from ..physics import kernels
from ..physics.ibm_ac_solver import IBMMesh
from .comm import get_mpi_comm, select_local_gpu
from .domain_mesh import DistributedSubdomain, decompose_cutcell_mesh, decompose_ibm_mesh
from .partition import compute_cell_weights, weighted_sfc_partition


class DistributedIBMACSolver:
    """MPI domain-decomposed WM-IBM solver matching serial IBMACSolver to machine precision."""

    def __init__(
        self,
        mesh: IBMMesh,
        sdf: SignedDistanceField,
        cfg: dict[str, Any],
        plan: dict[str, Any],
        comm: Any = None,
        *,
        backend: str = "native_cpu",
    ) -> None:
        if backend not in ("native_cpu", "cpu", "cuda"):
            raise ValueError("expected CPU or CUDA backend")
        self.mesh = mesh
        self.sdf = sdf
        self.cfg = cfg
        self.plan = plan
        self.comm = get_mpi_comm() if comm is None else comm
        self.rank = int(self.comm.Get_rank())
        self.size = int(self.comm.Get_size())
        self.backend = backend
        if backend == "cuda":
            self.gpu_device = select_local_gpu(self.comm)

        self.speed = float(cfg["speed"])
        self.rho = float(cfg.get("rho", 1.225))
        self.mu = float(cfg.get("mu", 1.81e-5))
        self.c = float(np.sqrt(cfg.get("zeta", 4.0 * self.speed**2)))
        self.law = cfg.get("wall_law", "spalding")
        self.dissipation = float(cfg.get("dissipation", 1.0))
        self.opts = dict(cuda=(backend == "cuda"), precision=plan["extension_precision"])

        self.dt = float(cfg.get("cfl", 0.6) * np.min(mesh.dx) / (3.0 * (self.c + self.speed)))
        i, j, _, area = mesh.faces
        d = 0.5 * (mesh.dx[i] + mesh.dx[j])
        phi = mesh.sdf_data["phi"]
        abs_d = np.abs(phi)
        if abs(float(mesh.origin[2])) < 1e-12:
            abs_d = np.minimum(abs_d, mesh.centers[:, 2])
        lm = np.minimum(0.41 * abs_d, float(cfg.get("mixing_length", 0.01)))
        metrics_global = np.column_stack([area, d, 0.5 * (lm[i] + lm[j])])

        self.eps = float(cfg.get("ibm_eps", 0.75 * float(np.min(mesh.dx))))
        self.eta = float(cfg.get("ibm_eta", 1e-10))
        self.enable_wm = bool(cfg.get("ibm_wall_model", True))

        band_mask = (phi > 0.0) & (phi <= 2.2 * mesh.dx)
        weights = compute_cell_weights(len(mesh.dx), band_mask=band_mask, w_band=2.0)
        self.partition = weighted_sfc_partition(
            mesh.centers, self.size, weights=weights, octants=mesh.octants
        )
        part_ids = self.partition.part_ids

        # Precompute WM-IBM off-wall reference cells globally for owned band cells
        from scipy.spatial import cKDTree

        owned_band_g = np.flatnonzero(band_mask & (part_ids == self.rank))
        fluid_ids = np.flatnonzero(phi > 0.0)
        if self.enable_wm and len(owned_band_g) and len(fluid_ids):
            h_wm = 2.0 * mesh.dx[owned_band_g]
            n_b = mesh.sdf_data["normals"][owned_band_g]
            x_ref = mesh.sdf_data["closest"][owned_band_g] + h_wm[:, None] * n_b
            tree = cKDTree(mesh.centers[fluid_ids])
            k_nn = min(6, len(fluid_ids))
            dists, nbrs = tree.query(x_ref, k=k_nn)
            if k_nn == 1:
                dists = dists[:, None]
                nbrs = nbrs[:, None]
            w_ref = 1.0 / np.maximum(dists, 1e-12) ** 2
            w_ref /= w_ref.sum(1, keepdims=True)
            ref_cells_g = fluid_ids[nbrs]
            extra_cells = ref_cells_g.ravel()
        else:
            ref_cells_g = np.empty((0, 1), dtype=int)
            w_ref = np.empty((0, 1), dtype=float)
            h_wm = np.empty(0, dtype=float)
            n_b = np.empty((0, 3), dtype=float)
            extra_cells = np.empty(0, dtype=int)

        self.sub: DistributedSubdomain = decompose_ibm_mesh(
            mesh, metrics_global, part_ids, self.rank, self.comm, extra_needed_cells=extra_cells
        )
        g2l = self.sub.global_to_local
        self.owned_band_l = np.asarray([g2l[int(g)] for g in owned_band_g], dtype=np.int32)
        self.band_ref_l = (
            np.asarray([[g2l[int(c)] for c in row] for row in ref_cells_g], dtype=np.int32)
            if len(ref_cells_g)
            else np.empty((0, 1), dtype=np.int32)
        )
        self.band_ref_weights = w_ref
        self.band_h_wm = h_wm
        self.band_normals = n_b
        self.band_area = mesh.dx[owned_band_g] ** 2 if len(owned_band_g) else np.empty(0)

        lg = self.sub.local_global_ids
        self.local_volume = mesh.volume[lg]
        self.local_dx = mesh.dx[lg]
        self.local_scale = self.dt / self.local_volume
        self.local_chi = sdf.indicator(phi[lg], self.eps)
        self.local_sigma = self.local_chi / self.eta
        self.local_body_vel = np.broadcast_to(
            np.asarray(cfg.get("body_velocity", (0.0, 0.0, 0.0)), dtype=float),
            (self.sub.n_total, 3),
        ).copy()
        self.faces_packed = np.column_stack(
            [self.sub.faces[0], self.sub.faces[1], self.sub.face_dir_signed]
        ).astype(np.int32)

        self.state = np.zeros((self.sub.n_total, 4), dtype=float)
        self.state[:, 1] = self.speed

    def _explicit_rhs_local(self, state: np.ndarray) -> np.ndarray:
        n_own = self.sub.n_owned
        vel = state[:, 1:]
        rhs = kernels._ac_faces(
            self.faces_packed,
            self.sub.metrics,
            state,
            self.c,
            self.mu / self.rho,
            self.dissipation,
            self.cfg.get("fourth", False),
        )
        farfield = bool(self.cfg.get("farfield", True))
        for f, (ids, area) in enumerate(self.sub.boundary):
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
            elif f == 0:
                rhs[ids, 0] += area * self.c**2 * self.speed
                rhs[ids, 1] += area * (self.speed**2 + state[ids, 0])
            elif f == 1:
                q = area * vel[ids, 0]
                rhs[ids, 0] -= q * self.c**2
                rhs[ids, 1:] -= q[:, None] * vel[ids]
            else:
                rhs[ids, axis + 1] -= sign * area * state[ids, 0]

            if f == 4 and abs(float(self.mesh.origin[2])) < 1e-12:
                ground = kernels.offwall_wall_model(
                    vel[ids],
                    (0, 0, -1),
                    0.5 * self.local_dx[ids],
                    self.rho,
                    self.mu,
                    wall_velocity=(self.cfg.get("ground_speed", 0.0), 0.0, 0.0),
                    law=self.law,
                    **self.opts,
                )
                rhs[ids, 1:] += ground[:, :3] * (area / self.rho)[:, None]

        if self.enable_wm and len(self.owned_band_l):
            u_ref = np.einsum("bk,bkj->bj", self.band_ref_weights, state[self.band_ref_l, 1:])
            shear = kernels.offwall_wall_model(
                u_ref, self.band_normals, self.band_h_wm, self.rho, self.mu, law=self.law, **self.opts
            )[:, :3]
            rhs[self.owned_band_l, 1:] += shear * (self.band_area / self.rho)[:, None]
        return rhs[:n_own]

    def _implicit_stage_owned(self, base: np.ndarray, state_eval: np.ndarray) -> np.ndarray:
        n_own = self.sub.n_owned
        rhs_own = self._explicit_rhs_local(state_eval) * self.local_scale[:n_own, None]
        nxt = base.copy()
        nxt[:n_own, 0] = base[:n_own, 0] + rhs_own[:, 0]
        sig = self.local_sigma[:n_own]
        denom = 1.0 + self.dt * sig
        nxt[:n_own, 1:] = (
            base[:n_own, 1:] + rhs_own[:, 1:] + (self.dt * sig)[:, None] * self.local_body_vel[:n_own]
        ) / denom[:, None]
        return self.sub.sf_comm.bcast(nxt)

    def forces(self, state: np.ndarray | None = None) -> np.ndarray:
        """Global aerodynamic force integrated over owned cells & reduced across all ranks."""
        st = self.state if state is None else state
        n_own = self.sub.n_owned
        f_loc = (
            self.rho
            * (self.local_volume[:n_own] * self.local_sigma[:n_own])[:, None]
            * (st[:n_own, 1:] - self.local_body_vel[:n_own])
        ).sum(0)
        if self.enable_wm and len(self.owned_band_l):
            u_ref = np.einsum("bk,bkj->bj", self.band_ref_weights, st[self.band_ref_l, 1:])
            shear = kernels.offwall_wall_model(
                u_ref, self.band_normals, self.band_h_wm, self.rho, self.mu, law=self.law, **self.opts
            )[:, :3]
            f_loc -= (shear * self.band_area[:, None]).sum(0)
        return np.asarray(self.sub.sf_comm.allreduce_sum(f_loc), dtype=float)

    def forward(self, max_wall_sec: float | None = None) -> dict[str, Any]:
        from mpi4py import MPI  # type: ignore

        start = time.monotonic()
        state = self.sub.sf_comm.bcast(self.state.copy())
        tol = float(self.cfg.get("tolerance", 1e-6))
        steps = int(self.cfg.get("steps", 500))
        n_own = self.sub.n_owned
        residual = np.inf
        step = 0
        for step in range(1, steps + 1):
            s1 = self._implicit_stage_owned(state, state)
            delta_own = s1[:n_own] - state[:n_own]
            loc_res = float(
                max(np.max(np.abs(delta_own[:, 0])) / self.c, np.max(np.abs(delta_own[:, 1:])))
                / self.speed
            ) if n_own else 0.0
            residual = float(self.comm.allreduce(loc_res, op=MPI.MAX)) if self.size > 1 else loc_res
            if residual < tol:
                break
            s2_star = self._implicit_stage_owned(s1, s1)
            s2 = self.sub.sf_comm.bcast(0.75 * state + 0.25 * s2_star)
            s3_star = self._implicit_stage_owned(s2, s2)
            state = self.sub.sf_comm.bcast((state + 2.0 * s3_star) / 3.0)
            if max_wall_sec is not None and time.monotonic() - start > max_wall_sec:
                raise BudgetExceededError("Distributed IBM-AC exceeded time budget")
        self.state = state
        force = self.forces(state)
        return dict(
            steps=step,
            residual=residual,
            converged=bool(residual < tol),
            forces=force,
            n_owned=n_own,
            n_ghost=self.sub.n_ghost,
            load_imbalance=self.partition.load_imbalance,
        )


class DistributedCutCellACSolver:
    """MPI domain-decomposed Cut-Cell + 2-layer Delta-SRD solver matching serial CutCellACSolver."""

    def __init__(
        self,
        mesh: Any,
        cfg: dict[str, Any],
        plan: dict[str, Any],
        comm: Any = None,
        *,
        backend: str = "native_cpu",
    ) -> None:
        if backend not in ("native_cpu", "cpu", "cuda"):
            raise ValueError("expected CPU or CUDA backend")
        self.mesh = mesh
        self.cfg = cfg
        self.plan = plan
        self.comm = get_mpi_comm() if comm is None else comm
        self.rank = int(self.comm.Get_rank())
        self.size = int(self.comm.Get_size())
        self.backend = backend
        if backend == "cuda":
            self.gpu_device = select_local_gpu(self.comm)

        self.speed = float(cfg["speed"])
        self.rho = float(cfg.get("rho", 1.2))
        self.mu = float(cfg.get("mu", 1.8e-5))
        self.c = float(np.sqrt(cfg.get("zeta", 4.0 * self.speed**2)))
        self.law = cfg.get("wall_law", "spalding")
        self.dissipation = float(cfg.get("dissipation", 1.0))
        self.opts = dict(cuda=(backend == "cuda"), precision=plan["extension_precision"])

        self.dt = float(cfg.get("cfl", 0.6) * np.min(mesh.dx) / (3.0 * (self.c + self.speed)))
        i, j, _, area = mesh.faces
        d = 0.5 * (mesh.dx[i] + mesh.dx[j])
        from scipy.spatial import cKDTree

        distance = cKDTree(mesh.facet_center).query(mesh.x_c)[0]
        if abs(float(mesh.origin[2])) < 1e-12:
            distance = np.minimum(distance, mesh.x_c[:, 2])
        lm = np.minimum(0.41 * distance, float(cfg.get("mixing_length", 0.01)))
        metrics_global = np.column_stack([area, d, 0.5 * (lm[i] + lm[j])])

        # Exact domain face check matching CutCellACSolver.__init__
        end = (mesh.centers + 0.5 * mesh.dx[:, None]).max(0)
        boundary_global: list[tuple[np.ndarray, np.ndarray]] = []
        for f in range(6):
            k = f // 2
            s = f % 2
            coord = mesh.centers[:, k] + (2 * s - 1) * 0.5 * mesh.dx
            target = end[k] if s == 1 else mesh.origin[k]
            on_b = np.isclose(coord, target, rtol=0.0, atol=1e-12) & (mesh.beta[:, f] > 0)
            ids_b = np.flatnonzero(on_b)
            boundary_global.append((ids_b, mesh.beta[ids_b, f] * mesh.dx[ids_b] ** 2))

        cut_mask = (mesh.alpha > 0.0) & (mesh.alpha < 1.0)
        weights = compute_cell_weights(len(mesh.dx), cut_mask=cut_mask, w_cut=4.0)
        self.partition = weighted_sfc_partition(
            mesh.centers, self.size, weights=weights, octants=mesh.octants
        )
        part_ids = self.partition.part_ids

        self.sub = decompose_cutcell_mesh(
            mesh, metrics_global, boundary_global, part_ids, self.rank, self.comm
        )
        g2l = self.sub.global_to_local
        lg = self.sub.local_global_ids
        self.local_volume = mesh.volume[lg]
        self.local_dx = mesh.dx[lg]
        self.local_alpha = mesh.alpha[lg]
        self.local_scale = np.divide(
            self.dt, self.local_volume, out=np.zeros_like(self.local_volume), where=self.local_volume > 0
        )
        self.local_A_wall = mesh.A_wall[lg]
        self.local_n_wall = mesh.n_wall[lg]
        self.wall_ids = np.flatnonzero(self.sub.active_raw_mask & (self.local_A_wall > 0))
        self.faces_packed = np.column_stack(
            [self.sub.faces[0], self.sub.faces[1], self.sub.face_dir_signed]
        ).astype(np.int32)

        # Facets belonging to active_raw cells (for raw_increment) & strictly owned cells (for forces)
        raw_g_mask = np.zeros(len(mesh.dx), dtype=bool)
        raw_g_mask[lg[self.sub.active_raw_mask]] = True
        wet_raw = np.flatnonzero(raw_g_mask[mesh.facet_cell])
        self.raw_facet_cell_l = np.asarray([g2l[int(c)] for c in mesh.facet_cell[wet_raw]], dtype=np.int32)
        self.raw_facet_sampler_l = np.asarray([g2l[int(c)] for c in mesh.facet_exchange[wet_raw]], dtype=np.int32)
        self.raw_facet_normal = mesh.facet_normal[wet_raw]
        self.raw_facet_distance = mesh.facet_distance[wet_raw]
        self.raw_facet_area = mesh.facet_area[wet_raw]

        own_mask = part_ids == self.rank
        wet_own = np.flatnonzero(own_mask[mesh.facet_cell])
        self.own_facet_cell_l = np.asarray([g2l[int(c)] for c in mesh.facet_cell[wet_own]], dtype=np.int32)
        self.own_facet_sampler_l = np.asarray([g2l[int(c)] for c in mesh.facet_exchange[wet_own]], dtype=np.int32)
        self.own_facet_normal = mesh.facet_normal[wet_own]
        self.own_facet_distance = mesh.facet_distance[wet_own]
        self.own_facet_area = mesh.facet_area[wet_own]

        self.state = np.zeros((self.sub.n_total, 4), dtype=float)
        self.state[:, 1] = self.speed

    def _wall_source_local(self, state: np.ndarray) -> np.ndarray:
        vel = state[:, 1:]
        wall = np.zeros_like(state)
        if abs(float(self.mesh.origin[2])) < 1e-12:
            g_ids, g_area = self.sub.boundary[4]
            if len(g_ids):
                ground = kernels.offwall_wall_model(
                    vel[g_ids],
                    (0, 0, -1),
                    0.5 * self.local_dx[g_ids],
                    self.rho,
                    self.mu,
                    wall_velocity=(self.cfg.get("ground_speed", 0.0), 0.0, 0.0),
                    law=self.law,
                    **self.opts,
                )
                wall[g_ids, 1:] += ground[:, :3] * (g_area / self.rho)[:, None]

        if len(self.raw_facet_cell_l):
            shear = kernels.offwall_wall_model(
                state[self.raw_facet_sampler_l, 1:],
                self.raw_facet_normal,
                self.raw_facet_distance,
                self.rho,
                self.mu,
                law=self.law,
                **self.opts,
            )[:, :3] * self.raw_facet_area[:, None] / self.rho
            for k in range(3):
                wall[:, k + 1] += np.bincount(self.raw_facet_cell_l, shear[:, k], minlength=len(state))
        return wall

    def _raw_increment(self, state: np.ndarray, wall: np.ndarray | None = None) -> np.ndarray:
        vel = state[:, 1:]
        rhs = kernels._ac_faces(
            self.faces_packed,
            self.sub.metrics,
            state,
            self.c,
            self.mu / self.rho,
            self.dissipation,
            self.cfg.get("fourth", False),
        )
        farfield = bool(self.cfg.get("farfield", False))
        for f, (ids, area) in enumerate(self.sub.boundary):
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
            elif f == 0:
                rhs[ids, 0] += area * self.c**2 * self.speed
                rhs[ids, 1] += area * (self.speed**2 + state[ids, 0])
            elif f == 1:
                q = area * vel[ids, 0]
                rhs[ids, 0] -= q * self.c**2
                rhs[ids, 1:] -= q[:, None] * vel[ids]
            else:
                rhs[ids, axis + 1] -= sign * area * state[ids, 0]

        rhs += self._wall_source_local(state) if wall is None else wall

        w = self.wall_ids
        if len(w):
            rhs[w, 1:] -= (state[w, 0] * self.local_A_wall[w])[:, None] * self.local_n_wall[w]
        return rhs * self.local_scale[:, None]

    def _increment_owned(self, state: np.ndarray, wall: np.ndarray | None = None) -> np.ndarray:
        """Compute exact Delta-SRD increment on owned cells from 2-layer halo."""
        raw = self._raw_increment(state, wall)
        assert self.sub.srd_M_local is not None and self.sub.srd_MT_local is not None
        assert self.sub.srd_weights is not None and self.sub.srd_V_hat is not None and self.sub.srd_N is not None
        weighted = raw * self.sub.srd_weights[:, None]
        q_buf = self.sub.srd_M_local @ weighted
        vhat = self.sub.srd_V_hat
        q_buf = np.divide(q_buf, vhat[:, None], out=np.zeros_like(q_buf), where=vhat[:, None] > 0)
        out_own = self.sub.srd_MT_local @ q_buf
        out_own /= self.sub.srd_N[:, None]
        return out_own

    def forces(self, state: np.ndarray | None = None) -> np.ndarray:
        st = self.state if state is None else state
        if len(self.own_facet_cell_l):
            pressure = self.rho * st[self.own_facet_cell_l, 0]
            shear = kernels.offwall_wall_model(
                st[self.own_facet_sampler_l, 1:],
                self.own_facet_normal,
                self.own_facet_distance,
                self.rho,
                self.mu,
                law=self.law,
                **self.opts,
            )[:, :3]
            f_loc = (
                (pressure[:, None] * self.own_facet_normal - shear)
                * self.own_facet_area[:, None]
            ).sum(0)
        else:
            f_loc = np.zeros(3, dtype=float)
        return np.asarray(self.sub.sf_comm.allreduce_sum(f_loc), dtype=float)

    def forward(self, max_wall_sec: float | None = None) -> dict[str, Any]:
        from mpi4py import MPI  # type: ignore

        start = time.monotonic()
        state = self.sub.sf_comm.bcast(self.state.copy())
        tol = float(self.cfg.get("tolerance", 1e-6))
        steps = int(self.cfg.get("steps", 500))
        n_own = self.sub.n_owned
        residual = np.inf
        step = 0
        wall: np.ndarray | None = None
        wall_interval = int(self.cfg.get("wall_interval", 1))
        for step in range(1, steps + 1):
            if wall is None or (step - 1) % wall_interval == 0:
                wall = self._wall_source_local(state)
            d0 = self._increment_owned(state, wall)
            loc_res = float(
                max(np.max(np.abs(d0[:, 0])) / self.c, np.max(np.abs(d0[:, 1:])))
                / self.speed
            ) if n_own else 0.0
            residual = float(self.comm.allreduce(loc_res, op=MPI.MAX)) if self.size > 1 else loc_res
            if residual < tol:
                break
            s1 = state.copy()
            s1[:n_own] += d0
            s1 = self.sub.sf_comm.bcast(s1)
            d1 = self._increment_owned(s1, wall)
            s2 = state.copy()
            s2[:n_own] = 0.75 * state[:n_own] + 0.25 * (s1[:n_own] + d1)
            s2 = self.sub.sf_comm.bcast(s2)
            d2 = self._increment_owned(s2, wall)
            nxt = state.copy()
            nxt[:n_own] = (state[:n_own] + 2.0 * (s2[:n_own] + d2)) / 3.0
            state = self.sub.sf_comm.bcast(nxt)
            if max_wall_sec is not None and time.monotonic() - start > max_wall_sec:
                raise BudgetExceededError("Distributed CutCell-AC exceeded time budget")
        self.state = state
        force = self.forces(state)
        return dict(
            steps=step,
            residual=residual,
            converged=bool(residual < tol),
            forces=force,
            n_owned=n_own,
            n_ghost=self.sub.n_ghost,
            load_imbalance=self.partition.load_imbalance,
        )
