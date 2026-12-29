"""Distributed MPI + OpenMP/CUDA solvers for WM-IBM and Cut-Cell Delta-SRD."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .. import compat
from ..budget import BudgetExceededError
from ..geometry.sdf_field import SignedDistanceField
from ..physics import kernels
from ..physics.ibm_ac_solver import IBMMesh
from ..physics.rotating_wheel import (
    coerce_wheels,
    mrf_coriolis_source,
    wheel_cylinder_mask,
    wheel_omega_vector,
    wheel_wall_velocity,
)
from .comm import get_mpi_comm, select_local_gpu
from .domain_mesh import DistributedSubdomain, decompose_cutcell_mesh, decompose_ibm_mesh
from .partition import compute_cell_weights, weighted_sfc_partition


def _resolve_residual_interval(cfg: dict[str, Any], n_cells_global: int, comm: Any) -> int:
    val = cfg.get("residual_interval", 1)
    if val != "auto":
        return max(1, int(val))
    bp = compat.blind_probe.calibrate_blind(comm=comm, use_cache=True)
    sp = compat.blind_probe.BlindRuntimeScheduler(bp).strong_scaling_plan(
        n_cells_global, int(comm.Get_size())
    )
    return int(sp["residual_interval"])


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
        self.local_centers = mesh.centers[lg]
        self.local_scale = self.dt / self.local_volume
        self.local_chi = sdf.indicator(phi[lg], self.eps)
        self.local_sigma = self.local_chi / self.eta
        self.local_body_vel = np.broadcast_to(
            np.asarray(cfg.get("body_velocity", (0.0, 0.0, 0.0)), dtype=float),
            (self.sub.n_total, 3),
        ).copy()
        self.wheels = coerce_wheels(cfg.get("wheels"))
        self._has_mrf_wheels = any(w.mode in ("mrf", "rotor_disk") for w in self.wheels)
        self._wheel_band_vel = np.zeros((0, 3), dtype=float)
        self._mrf_ids_l = np.empty(0, dtype=np.int32)
        self._mrf_vol = np.empty(0, dtype=float)
        self._mrf_omega = np.empty((0, 3), dtype=float)
        if self.wheels:
            w_vel, w_hit = wheel_wall_velocity(self.local_centers, self.wheels, self.speed)
            self.local_body_vel[w_hit] = w_vel[w_hit]
            if len(owned_band_g):
                self._wheel_band_vel = wheel_wall_velocity(
                    mesh.centers[owned_band_g],
                    self.wheels,
                    self.speed,
                    normals=self.band_normals,
                    tangential_only=True,
                )[0]
            own_pts = self.local_centers[: self.sub.n_owned]
            mrf_idx_parts, mrf_w_parts = [], []
            for w in self.wheels:
                if w.mode == "mrf":
                    r_rim = float(w.rim_radius or 0.72 * w.radius)
                    mask = wheel_cylinder_mask(own_pts, w, radial_max=r_rim, pad=1.0)
                    if np.any(mask):
                        ids_m = np.flatnonzero(mask).astype(np.int32)
                        om = wheel_omega_vector(w, self.speed)
                        mrf_idx_parts.append(ids_m)
                        mrf_w_parts.append(np.broadcast_to(om[None, :], (len(ids_m), 3)).copy())
            if mrf_idx_parts:
                self._mrf_ids_l = np.concatenate(mrf_idx_parts)
                self._mrf_vol = self.local_volume[self._mrf_ids_l]
                self._mrf_omega = np.vstack(mrf_w_parts)
        self.faces_packed = np.column_stack(
            [self.sub.faces[0], self.sub.faces[1], self.sub.face_dir_signed]
        ).astype(np.int32)

        self.state = np.zeros((self.sub.n_total, 4), dtype=float)
        self.state[:, 1] = self.speed
        self._cuda_ready = False
        if self.backend == "cuda":
            self._init_cuda()

    def _init_cuda(self) -> None:
        import cupy as cp  # type: ignore

        n_own = self.sub.n_owned
        n_tot = self.sub.n_total
        self._c_stream = cp.cuda.Stream(non_blocking=True)
        self._x_stream = cp.cuda.Stream(non_blocking=True)
        self._has_fourth = bool(self.cfg.get("fourth", False))
        self._d_filter = cp.zeros((n_tot, 4), dtype=cp.float64) if self._has_fourth else None

        if not self._has_fourth:
            int_mask = (self.faces_packed[:, 0] < n_own) & (self.faces_packed[:, 1] < n_own)
            hal_mask = ~int_mask
            self._d_faces_int = cp.asarray(np.ascontiguousarray(self.faces_packed[int_mask]), dtype=cp.int32)
            self._d_metrics_int = cp.asarray(np.ascontiguousarray(self.sub.metrics[int_mask]), dtype=cp.float64)
            self._d_faces_hal = cp.asarray(np.ascontiguousarray(self.faces_packed[hal_mask]), dtype=cp.int32)
            self._d_metrics_hal = cp.asarray(np.ascontiguousarray(self.sub.metrics[hal_mask]), dtype=cp.float64)
        else:
            self._d_faces_int = cp.asarray(self.faces_packed, dtype=cp.int32)
            self._d_metrics_int = cp.asarray(self.sub.metrics, dtype=cp.float64)
            self._d_faces_hal = cp.empty((0, 3), dtype=cp.int32)
            self._d_metrics_hal = cp.empty((0, 3), dtype=cp.float64)

        self._d_state = cp.asarray(self.state, dtype=cp.float64)
        self._d_s1 = cp.zeros((n_tot, 4), dtype=cp.float64)
        self._d_s2 = cp.zeros((n_tot, 4), dtype=cp.float64)
        self._d_rhs = cp.zeros((n_tot, 4), dtype=cp.float64)
        self._d_scale_own = cp.asarray(self.local_scale[:n_own], dtype=cp.float64)
        sig = self.local_sigma[:n_own]
        self._d_denom_inv = cp.asarray(1.0 / (1.0 + self.dt * sig), dtype=cp.float64)
        self._d_brink_target = cp.asarray((self.dt * sig)[:, None] * self.local_body_vel[:n_own], dtype=cp.float64)

        ground_active = abs(float(self.mesh.origin[2])) < 1e-12
        self._ground_speed = float(self.cfg.get("ground_speed", 0.0))
        bnd_ids_list: list[np.ndarray] = []
        bnd_area_list: list[np.ndarray] = []
        bnd_fcode_list: list[np.ndarray] = []
        self._d_ground_wm = None
        for f, (ids, area) in enumerate(self.sub.boundary):
            if not len(ids):
                continue
            bnd_ids_list.append(np.asarray(ids, dtype=np.int32))
            bnd_area_list.append(np.asarray(area, dtype=np.float64))
            bnd_fcode_list.append(np.full(len(ids), f, dtype=np.int32))
            if f == 4 and ground_active:
                d_ids = cp.asarray(ids, dtype=cp.int32)
                gin_host = np.zeros((len(ids), 8), dtype=np.float64)
                gin_host[:, 3:6] = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                gin_host[:, 6] = 0.5 * self.local_dx[ids]
                d_gin = cp.asarray(gin_host, dtype=np.float64)
                d_gout = cp.empty((len(ids), 4), dtype=cp.float64)
                d_a_rho = cp.asarray(area / self.rho, dtype=cp.float64)
                self._d_ground_wm = (d_ids, d_gin, d_gout, d_a_rho)

        self._has_bnd_gpu = bool(bnd_ids_list)
        if self._has_bnd_gpu:
            self._d_bnd_ids = cp.asarray(np.concatenate(bnd_ids_list), dtype=cp.int32)
            self._d_bnd_area = cp.asarray(np.concatenate(bnd_area_list), dtype=cp.float64)
            self._d_bnd_fcode = cp.asarray(np.concatenate(bnd_fcode_list), dtype=cp.int32)

        self._has_wm_gpu = bool(self.enable_wm and len(self.owned_band_l))
        if self._has_wm_gpu:
            self._d_band_l = cp.asarray(self.owned_band_l, dtype=cp.int32)
            self._d_band_ref_l = cp.asarray(np.ascontiguousarray(self.band_ref_l), dtype=cp.int32)
            self._d_band_ref_w = cp.asarray(np.ascontiguousarray(self.band_ref_weights), dtype=cp.float64)
            self._k_nn = int(self.band_ref_l.shape[1]) if self.band_ref_l.ndim == 2 else 1
            wmin_host = np.zeros((len(self.owned_band_l), 8), dtype=np.float64)
            wmin_host[:, 3:6] = self.band_normals
            wmin_host[:, 6] = self.band_h_wm
            self._d_wm_in = cp.asarray(wmin_host, dtype=cp.float64)
            self._d_wm_out = cp.empty((len(self.owned_band_l), 4), dtype=cp.float64)
            self._d_wm_a_rho = cp.asarray(self.band_area / self.rho, dtype=cp.float64)
        self._has_wheel_band_vel = bool(
            self._has_wm_gpu and len(self._wheel_band_vel) and np.any(self._wheel_band_vel != 0.0)
        )
        if self._has_wheel_band_vel:
            self._d_wheel_band_vel = cp.asarray(self._wheel_band_vel, dtype=cp.float64)
        self._has_mrf_gpu = bool(len(self._mrf_ids_l))
        if self._has_mrf_gpu:
            self._d_mrf_ids = cp.asarray(self._mrf_ids_l, dtype=cp.int32)
            self._d_mrf_vol = cp.asarray(self._mrf_vol, dtype=cp.float64)
            self._d_mrf_omega = cp.asarray(self._mrf_omega, dtype=cp.float64)
        self._cuda_ready = True

    def _gpu_stage(
        self,
        d_base: Any,
        d_eval: Any,
        d_out: Any,
        *,
        blend_state: Any = None,
        blend_alpha: float = 1.0,
        overlap_bcast: tuple[Any, Any] | None = None,
    ) -> None:
        n_own = self.sub.n_owned
        nu = self.mu / self.rho
        farfield = bool(self.cfg.get("farfield", True))

        if overlap_bcast is not None and not self._has_fourth:
            bcast_handle, bcast_arr = overlap_bcast
            with self._c_stream:
                self._d_rhs.fill(0.0)
                if len(self._d_faces_int):
                    kernels.ac_faces_cuda_dev(
                        self._d_faces_int, self._d_metrics_int, d_eval, self._d_rhs,
                        self.c, nu, self.dissipation, None, stream=self._c_stream.ptr,
                    )
            halo_ev = self.sub.sf_comm.bcast_device_end(bcast_handle, bcast_arr, self._x_stream)
            with self._c_stream:
                if halo_ev is not None:
                    self._c_stream.wait_event(halo_ev)
                if len(self._d_faces_hal):
                    kernels.ac_faces_cuda_dev(
                        self._d_faces_hal, self._d_metrics_hal, d_eval, self._d_rhs,
                        self.c, nu, self.dissipation, None, stream=self._c_stream.ptr,
                    )
        else:
            if overlap_bcast is not None:
                bcast_handle, bcast_arr = overlap_bcast
                halo_ev = self.sub.sf_comm.bcast_device_end(bcast_handle, bcast_arr, self._x_stream)
                if halo_ev is not None:
                    self._c_stream.wait_event(halo_ev)
            with self._c_stream:
                self._d_rhs.fill(0.0)
                if self._d_filter is not None:
                    self._d_filter.fill(0.0)
                if len(self._d_faces_int):
                    kernels.ac_faces_cuda_dev(
                        self._d_faces_int, self._d_metrics_int, d_eval, self._d_rhs,
                        self.c, nu, self.dissipation, self._d_filter, stream=self._c_stream.ptr,
                    )
                if len(self._d_faces_hal):
                    kernels.ac_faces_cuda_dev(
                        self._d_faces_hal, self._d_metrics_hal, d_eval, self._d_rhs,
                        self.c, nu, self.dissipation, self._d_filter, stream=self._c_stream.ptr,
                    )

        with self._c_stream:
            if self._has_bnd_gpu:
                kernels.ac_boundary_cuda_dev(
                    self._d_bnd_ids, self._d_bnd_area, self._d_bnd_fcode,
                    d_eval, self._d_rhs, farfield, self.speed, self.c,
                    stream=self._c_stream.ptr,
                )
            if self._d_ground_wm is not None:
                d_ids, d_gin, d_gout, d_a_rho = self._d_ground_wm
                kernels.wm_gather_cuda_dev(
                    d_ids, None, d_eval, d_gin,
                    k_nn=0, ground_speed=self._ground_speed, stream=self._c_stream.ptr,
                )
                kernels.offwall_wall_model_cuda_dev(
                    d_gin, d_gout, self.rho, self.mu, law=self.law, stream=self._c_stream.ptr,
                )
                kernels.wm_scatter_cuda_dev(
                    d_ids, d_a_rho, d_gout, self._d_rhs, stream=self._c_stream.ptr,
                )
            if self._has_wm_gpu:
                kernels.wm_gather_cuda_dev(
                    self._d_band_ref_l, self._d_band_ref_w, d_eval, self._d_wm_in,
                    k_nn=self._k_nn, stream=self._c_stream.ptr,
                )
                if self._has_wheel_band_vel:
                    self._d_wm_in[:, :3] -= self._d_wheel_band_vel
                kernels.offwall_wall_model_cuda_dev(
                    self._d_wm_in, self._d_wm_out, self.rho, self.mu, law=self.law, stream=self._c_stream.ptr,
                )
                kernels.wm_scatter_cuda_dev(
                    self._d_band_l, self._d_wm_a_rho, self._d_wm_out, self._d_rhs, stream=self._c_stream.ptr,
                )
            if self._has_mrf_gpu:
                kernels.mrf_coriolis_cuda_dev(
                    self._d_mrf_ids, self._d_mrf_vol, self._d_mrf_omega,
                    d_eval, self._d_rhs, stream=self._c_stream.ptr,
                )
            if n_own:
                kernels.ibm_rk3_stage_cuda_dev(
                    n_own, d_base, self._d_rhs, self._d_scale_own, self._d_denom_inv,
                    self._d_brink_target, d_out,
                    d_blend_state=blend_state, blend_alpha=blend_alpha, stream=self._c_stream.ptr,
                )

    def _forward_cuda(self, max_wall_sec: float | None = None) -> dict[str, Any]:
        import cupy as cp  # type: ignore
        from mpi4py import MPI  # type: ignore

        start = time.monotonic()
        self._d_state.set(np.ascontiguousarray(self.state, dtype=np.float64), stream=self._c_stream)
        h0 = self.sub.sf_comm.bcast_device_begin(self._d_state, self._x_stream, self._c_stream.record())
        ev0 = self.sub.sf_comm.bcast_device_end(h0, self._d_state, self._x_stream)
        if ev0 is not None:
            self._c_stream.wait_event(ev0)

        tol = float(self.cfg.get("tolerance", 1e-6))
        steps = int(self.cfg.get("steps", 500))
        res_interval = _resolve_residual_interval(self.cfg, len(self.mesh.dx), self.comm)
        n_own = self.sub.n_owned
        residual = np.inf
        step = 0
        for step in range(1, steps + 1):
            self._gpu_stage(self._d_state, self._d_state, self._d_s1)
            if (step - 1) % res_interval == 0 or step == steps:
                with self._c_stream:
                    if n_own:
                        d_delta = self._d_s1[:n_own] - self._d_state[:n_own]
                        max_p = float(cp.max(cp.abs(d_delta[:, 0])).item()) / self.c
                        max_u = float(cp.max(cp.abs(d_delta[:, 1:])).item())
                        loc_res = max(max_p, max_u) / self.speed
                    else:
                        loc_res = 0.0
                residual = float(self.comm.allreduce(loc_res, op=MPI.MAX)) if self.size > 1 else loc_res
                if residual < tol:
                    break

            with self._c_stream:
                ev1 = self._c_stream.record()
            h1 = self.sub.sf_comm.bcast_device_begin(self._d_s1, self._x_stream, ev1)
            self._gpu_stage(
                self._d_s1, self._d_s1, self._d_s2,
                blend_state=self._d_state, blend_alpha=0.25, overlap_bcast=(h1, self._d_s1),
            )
            with self._c_stream:
                ev2 = self._c_stream.record()
            h2 = self.sub.sf_comm.bcast_device_begin(self._d_s2, self._x_stream, ev2)
            self._gpu_stage(
                self._d_s2, self._d_s2, self._d_state,
                blend_state=self._d_state, blend_alpha=2.0 / 3.0, overlap_bcast=(h2, self._d_s2),
            )
            with self._c_stream:
                ev3 = self._c_stream.record()
            h3 = self.sub.sf_comm.bcast_device_begin(self._d_state, self._x_stream, ev3)
            ev3_end = self.sub.sf_comm.bcast_device_end(h3, self._d_state, self._x_stream)
            if ev3_end is not None:
                self._c_stream.wait_event(ev3_end)
            if max_wall_sec is not None and time.monotonic() - start > max_wall_sec:
                raise BudgetExceededError("Distributed IBM-AC exceeded time budget")

        self._c_stream.synchronize()
        self.state = self._d_state.get()
        force = self.forces(self.state)
        return dict(
            steps=step,
            residual=residual,
            converged=bool(residual < tol),
            forces=force,
            n_owned=n_own,
            n_ghost=self.sub.n_ghost,
            load_imbalance=self.partition.load_imbalance,
        )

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
            if len(self._wheel_band_vel):
                u_ref = u_ref - self._wheel_band_vel
            shear = kernels.offwall_wall_model(
                u_ref, self.band_normals, self.band_h_wm, self.rho, self.mu, law=self.law, **self.opts
            )[:, :3]
            rhs[self.owned_band_l, 1:] += shear * (self.band_area / self.rho)[:, None]
        if self._has_mrf_wheels:
            f_mrf = mrf_coriolis_source(self.local_centers, state, self.wheels, self.rho, self.speed)
            rhs[:, 1:] += (self.local_volume / self.rho)[:, None] * f_mrf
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
            if len(self._wheel_band_vel):
                u_ref = u_ref - self._wheel_band_vel
            shear = kernels.offwall_wall_model(
                u_ref, self.band_normals, self.band_h_wm, self.rho, self.mu, law=self.law, **self.opts
            )[:, :3]
            f_loc -= (shear * self.band_area[:, None]).sum(0)
        return np.asarray(self.sub.sf_comm.allreduce_sum(f_loc), dtype=float)

    def forward(self, max_wall_sec: float | None = None) -> dict[str, Any]:
        if self._cuda_ready:
            return self._forward_cuda(max_wall_sec)
        from mpi4py import MPI  # type: ignore

        start = time.monotonic()
        state = self.sub.sf_comm.bcast(self.state.copy())
        tol = float(self.cfg.get("tolerance", 1e-6))
        steps = int(self.cfg.get("steps", 500))
        res_interval = _resolve_residual_interval(self.cfg, len(self.mesh.dx), self.comm)
        n_own = self.sub.n_owned
        residual = np.inf
        step = 0
        for step in range(1, steps + 1):
            s1 = self._implicit_stage_owned(state, state)
            if (step - 1) % res_interval == 0 or step == steps:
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
        self._cuda_ready = False
        if self.backend == "cuda":
            self._init_cuda()

    def _init_cuda(self) -> None:
        import cupy as cp  # type: ignore
        import cupyx.scipy.sparse as cpx_sp  # type: ignore
        from scipy.sparse import csr_matrix

        n_own = self.sub.n_owned
        n_tot = self.sub.n_total
        self._c_stream = cp.cuda.Stream(non_blocking=True)
        self._x_stream = cp.cuda.Stream(non_blocking=True)
        self._has_fourth = bool(self.cfg.get("fourth", False))
        self._d_filter = cp.zeros((n_tot, 4), dtype=cp.float64) if self._has_fourth else None

        if not self._has_fourth:
            int_mask = (self.faces_packed[:, 0] < n_own) & (self.faces_packed[:, 1] < n_own)
            hal_mask = ~int_mask
            self._d_faces_int = cp.asarray(np.ascontiguousarray(self.faces_packed[int_mask]), dtype=cp.int32)
            self._d_metrics_int = cp.asarray(np.ascontiguousarray(self.sub.metrics[int_mask]), dtype=cp.float64)
            self._d_faces_hal = cp.asarray(np.ascontiguousarray(self.faces_packed[hal_mask]), dtype=cp.int32)
            self._d_metrics_hal = cp.asarray(np.ascontiguousarray(self.sub.metrics[hal_mask]), dtype=cp.float64)
        else:
            self._d_faces_int = cp.asarray(self.faces_packed, dtype=cp.int32)
            self._d_metrics_int = cp.asarray(self.sub.metrics, dtype=cp.float64)
            self._d_faces_hal = cp.empty((0, 3), dtype=cp.int32)
            self._d_metrics_hal = cp.empty((0, 3), dtype=cp.float64)

        self._d_state = cp.asarray(self.state, dtype=cp.float64)
        self._d_s1 = cp.zeros((n_tot, 4), dtype=cp.float64)
        self._d_s2 = cp.zeros((n_tot, 4), dtype=cp.float64)
        self._d_rhs = cp.zeros((n_tot, 4), dtype=cp.float64)
        self._d_wall = cp.zeros((n_tot, 4), dtype=cp.float64)
        self._d_weighted = cp.zeros((n_tot, 4), dtype=cp.float64)
        self._d_d0 = cp.zeros((max(n_own, 1), 4), dtype=cp.float64)
        self._d_scale_full = cp.asarray(self.local_scale, dtype=cp.float64)

        ground_active = abs(float(self.mesh.origin[2])) < 1e-12
        self._ground_speed = float(self.cfg.get("ground_speed", 0.0))
        bnd_ids_list: list[np.ndarray] = []
        bnd_area_list: list[np.ndarray] = []
        bnd_fcode_list: list[np.ndarray] = []
        self._d_ground_wm = None
        for f, (ids, area) in enumerate(self.sub.boundary):
            if not len(ids):
                continue
            bnd_ids_list.append(np.asarray(ids, dtype=np.int32))
            bnd_area_list.append(np.asarray(area, dtype=np.float64))
            bnd_fcode_list.append(np.full(len(ids), f, dtype=np.int32))
            if f == 4 and ground_active:
                d_ids = cp.asarray(ids, dtype=cp.int32)
                gin_host = np.zeros((len(ids), 8), dtype=np.float64)
                gin_host[:, 3:6] = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                gin_host[:, 6] = 0.5 * self.local_dx[ids]
                d_gin = cp.asarray(gin_host, dtype=np.float64)
                d_gout = cp.empty((len(ids), 4), dtype=cp.float64)
                d_a_rho = cp.asarray(area / self.rho, dtype=cp.float64)
                self._d_ground_wm = (d_ids, d_gin, d_gout, d_a_rho)

        self._has_bnd_gpu = bool(bnd_ids_list)
        if self._has_bnd_gpu:
            self._d_bnd_ids = cp.asarray(np.concatenate(bnd_ids_list), dtype=cp.int32)
            self._d_bnd_area = cp.asarray(np.concatenate(bnd_area_list), dtype=cp.float64)
            self._d_bnd_fcode = cp.asarray(np.concatenate(bnd_fcode_list), dtype=cp.int32)

        self._has_raw_facets = bool(len(self.raw_facet_cell_l))
        if self._has_raw_facets:
            self._d_raw_cell_l = cp.asarray(self.raw_facet_cell_l, dtype=cp.int32)
            self._d_raw_sampler = cp.asarray(self.raw_facet_sampler_l, dtype=cp.int32)
            self._d_raw_a_rho = cp.asarray(self.raw_facet_area / self.rho, dtype=cp.float64)
            rin = np.zeros((len(self.raw_facet_cell_l), 8), dtype=np.float64)
            rin[:, 3:6] = self.raw_facet_normal
            rin[:, 6] = self.raw_facet_distance
            self._d_raw_in = cp.asarray(rin, dtype=cp.float64)
            self._d_raw_out = cp.empty((len(self.raw_facet_cell_l), 4), dtype=cp.float64)

        wall_an_host = np.zeros((n_tot, 3), dtype=np.float64)
        if len(self.wall_ids):
            wall_an_host[self.wall_ids] = (
                self.local_A_wall[self.wall_ids, None] * self.local_n_wall[self.wall_ids]
            )
        self._d_wall_an_full = cp.asarray(wall_an_host, dtype=cp.float64)

        assert self.sub.srd_M_local is not None and self.sub.srd_MT_local is not None
        assert self.sub.srd_weights is not None and self.sub.srd_V_hat is not None and self.sub.srd_N is not None
        self._d_srd_M = cpx_sp.csr_matrix(self.sub.srd_M_local)
        self._d_srd_MT = cpx_sp.csr_matrix(self.sub.srd_MT_local)
        self._d_srd_w = cp.asarray(self.sub.srd_weights, dtype=cp.float64)
        vhat = self.sub.srd_V_hat
        vhat_inv = np.divide(1.0, vhat, out=np.zeros_like(vhat), where=vhat > 0)
        self._d_srd_vhat_inv = cp.asarray(vhat_inv, dtype=cp.float64)
        self._d_srd_n_inv = cp.asarray(1.0 / self.sub.srd_N, dtype=cp.float64)
        self._cuda_ready = True

    def _wall_source_gpu(self, d_eval: Any) -> None:
        with self._c_stream:
            self._d_wall.fill(0.0)
            if self._d_ground_wm is not None:
                d_ids, d_gin, d_gout, d_a_rho = self._d_ground_wm
                kernels.wm_gather_cuda_dev(
                    d_ids, None, d_eval, d_gin,
                    k_nn=0, ground_speed=self._ground_speed, stream=self._c_stream.ptr,
                )
                kernels.offwall_wall_model_cuda_dev(
                    d_gin, d_gout, self.rho, self.mu, law=self.law, stream=self._c_stream.ptr,
                )
                kernels.wm_scatter_cuda_dev(
                    d_ids, d_a_rho, d_gout, self._d_wall, stream=self._c_stream.ptr,
                )
            if self._has_raw_facets:
                kernels.wm_gather_cuda_dev(
                    self._d_raw_sampler, None, d_eval, self._d_raw_in,
                    k_nn=0, stream=self._c_stream.ptr,
                )
                kernels.offwall_wall_model_cuda_dev(
                    self._d_raw_in, self._d_raw_out, self.rho, self.mu, law=self.law, stream=self._c_stream.ptr,
                )
                kernels.wm_scatter_cuda_dev(
                    self._d_raw_cell_l, self._d_raw_a_rho, self._d_raw_out, self._d_wall, stream=self._c_stream.ptr,
                )

    def _increment_raw_gpu(
        self, d_eval: Any, *, overlap_bcast: tuple[Any, Any] | None = None
    ) -> Any:
        nu = self.mu / self.rho
        farfield = bool(self.cfg.get("farfield", False))

        if overlap_bcast is not None and not self._has_fourth:
            bcast_handle, bcast_arr = overlap_bcast
            with self._c_stream:
                self._d_rhs.fill(0.0)
                if len(self._d_faces_int):
                    kernels.ac_faces_cuda_dev(
                        self._d_faces_int, self._d_metrics_int, d_eval, self._d_rhs,
                        self.c, nu, self.dissipation, None, stream=self._c_stream.ptr,
                    )
            halo_ev = self.sub.sf_comm.bcast_device_end(bcast_handle, bcast_arr, self._x_stream)
            with self._c_stream:
                if halo_ev is not None:
                    self._c_stream.wait_event(halo_ev)
                if len(self._d_faces_hal):
                    kernels.ac_faces_cuda_dev(
                        self._d_faces_hal, self._d_metrics_hal, d_eval, self._d_rhs,
                        self.c, nu, self.dissipation, None, stream=self._c_stream.ptr,
                    )
        else:
            if overlap_bcast is not None:
                bcast_handle, bcast_arr = overlap_bcast
                halo_ev = self.sub.sf_comm.bcast_device_end(bcast_handle, bcast_arr, self._x_stream)
                if halo_ev is not None:
                    self._c_stream.wait_event(halo_ev)
            with self._c_stream:
                self._d_rhs.fill(0.0)
                if self._d_filter is not None:
                    self._d_filter.fill(0.0)
                if len(self._d_faces_int):
                    kernels.ac_faces_cuda_dev(
                        self._d_faces_int, self._d_metrics_int, d_eval, self._d_rhs,
                        self.c, nu, self.dissipation, self._d_filter, stream=self._c_stream.ptr,
                    )
                if len(self._d_faces_hal):
                    kernels.ac_faces_cuda_dev(
                        self._d_faces_hal, self._d_metrics_hal, d_eval, self._d_rhs,
                        self.c, nu, self.dissipation, self._d_filter, stream=self._c_stream.ptr,
                    )

        with self._c_stream:
            if self._has_bnd_gpu:
                kernels.ac_boundary_cuda_dev(
                    self._d_bnd_ids, self._d_bnd_area, self._d_bnd_fcode,
                    d_eval, self._d_rhs, farfield, self.speed, self.c,
                    stream=self._c_stream.ptr,
                )
            kernels.cutcell_wall_scale_cuda_dev(
                d_eval, self._d_wall, self._d_wall_an_full,
                self._d_scale_full, self._d_srd_w, self._d_rhs, self._d_weighted,
                stream=self._c_stream.ptr,
            )
            q_buf = self._d_srd_M @ self._d_weighted
            kernels.cutcell_srd_post_cuda_dev(
                self._d_srd_vhat_inv, q_buf, stream=self._c_stream.ptr,
            )
            return self._d_srd_MT @ q_buf

    def _forward_cuda(self, max_wall_sec: float | None = None) -> dict[str, Any]:
        import cupy as cp  # type: ignore
        from mpi4py import MPI  # type: ignore

        start = time.monotonic()
        self._d_state.set(np.ascontiguousarray(self.state, dtype=np.float64), stream=self._c_stream)
        h0 = self.sub.sf_comm.bcast_device_begin(self._d_state, self._x_stream, self._c_stream.record())
        ev0 = self.sub.sf_comm.bcast_device_end(h0, self._d_state, self._x_stream)
        if ev0 is not None:
            self._c_stream.wait_event(ev0)

        tol = float(self.cfg.get("tolerance", 1e-6))
        steps = int(self.cfg.get("steps", 500))
        res_interval = _resolve_residual_interval(self.cfg, len(self.mesh.dx), self.comm)
        wall_interval = int(self.cfg.get("wall_interval", 1))
        n_own = self.sub.n_owned
        residual = np.inf
        step = 0
        wall_computed = False
        for step in range(1, steps + 1):
            if not wall_computed or (step - 1) % wall_interval == 0:
                self._wall_source_gpu(self._d_state)
                wall_computed = True
            inc0 = self._increment_raw_gpu(self._d_state)
            if (step - 1) % res_interval == 0 or step == steps:
                with self._c_stream:
                    if n_own:
                        kernels.cutcell_rk3_update_cuda_dev(
                            n_own, None, None, inc0, self._d_srd_n_inv, 0, self._d_d0,
                            stream=self._c_stream.ptr,
                        )
                        max_p = float(cp.max(cp.abs(self._d_d0[:n_own, 0])).item()) / self.c
                        max_u = float(cp.max(cp.abs(self._d_d0[:n_own, 1:])).item())
                        loc_res = max(max_p, max_u) / self.speed
                    else:
                        loc_res = 0.0
                residual = float(self.comm.allreduce(loc_res, op=MPI.MAX)) if self.size > 1 else loc_res
                if residual < tol:
                    break

            with self._c_stream:
                if n_own:
                    kernels.cutcell_rk3_update_cuda_dev(
                        n_own, self._d_state, None, inc0, self._d_srd_n_inv, 1, self._d_s1,
                        stream=self._c_stream.ptr,
                    )
                ev1 = self._c_stream.record()
            h1 = self.sub.sf_comm.bcast_device_begin(self._d_s1, self._x_stream, ev1)
            inc1 = self._increment_raw_gpu(self._d_s1, overlap_bcast=(h1, self._d_s1))

            with self._c_stream:
                if n_own:
                    kernels.cutcell_rk3_update_cuda_dev(
                        n_own, self._d_state, self._d_s1, inc1, self._d_srd_n_inv, 2, self._d_s2,
                        stream=self._c_stream.ptr,
                    )
                ev2 = self._c_stream.record()
            h2 = self.sub.sf_comm.bcast_device_begin(self._d_s2, self._x_stream, ev2)
            inc2 = self._increment_raw_gpu(self._d_s2, overlap_bcast=(h2, self._d_s2))

            with self._c_stream:
                if n_own:
                    kernels.cutcell_rk3_update_cuda_dev(
                        n_own, self._d_state, self._d_s2, inc2, self._d_srd_n_inv, 3, self._d_state,
                        stream=self._c_stream.ptr,
                    )
                ev3 = self._c_stream.record()
            h3 = self.sub.sf_comm.bcast_device_begin(self._d_state, self._x_stream, ev3)
            ev3_end = self.sub.sf_comm.bcast_device_end(h3, self._d_state, self._x_stream)
            if ev3_end is not None:
                self._c_stream.wait_event(ev3_end)
            if max_wall_sec is not None and time.monotonic() - start > max_wall_sec:
                raise BudgetExceededError("Distributed CutCell-AC exceeded time budget")

        self._c_stream.synchronize()
        self.state = self._d_state.get()
        force = self.forces(self.state)
        return dict(
            steps=step,
            residual=residual,
            converged=bool(residual < tol),
            forces=force,
            n_owned=n_own,
            n_ghost=self.sub.n_ghost,
            load_imbalance=self.partition.load_imbalance,
        )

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
        if self._cuda_ready:
            return self._forward_cuda(max_wall_sec)
        from mpi4py import MPI  # type: ignore

        start = time.monotonic()
        state = self.sub.sf_comm.bcast(self.state.copy())
        tol = float(self.cfg.get("tolerance", 1e-6))
        steps = int(self.cfg.get("steps", 500))
        res_interval = _resolve_residual_interval(self.cfg, len(self.mesh.dx), self.comm)
        n_own = self.sub.n_owned
        residual = np.inf
        step = 0
        wall: np.ndarray | None = None
        wall_interval = int(self.cfg.get("wall_interval", 1))
        for step in range(1, steps + 1):
            if wall is None or (step - 1) % wall_interval == 0:
                wall = self._wall_source_local(state)
            d0 = self._increment_owned(state, wall)
            if (step - 1) % res_interval == 0 or step == steps:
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
