"""Distributed MPI 2:1 balanced octree h/p-adaptive AC-FR solver with heterogeneous halo exchange."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

from .. import compat
from ..physics.hp_ac_fr_solver import (
    HPACFRConfig,
    HPAdaptationReport,
    HPAdaptiveACFRSolver,
    _combine_indicators,
)
from .comm import SingleRankComm, get_mpi_comm, select_local_gpu
from .partition import weighted_sfc_partition


def _wrap_periodic(octant: Any, face: int) -> Any:
    extent = compat.octree.GRID_EXTENT
    h = octant.length
    nx, ny, nz = octant.x, octant.y, octant.z
    if face == 0:
        nx = (nx - h) % extent
    elif face == 1:
        nx = (nx + h) % extent
    elif face == 2:
        ny = (ny - h) % extent
    elif face == 3:
        ny = (ny + h) % extent
    elif face == 4:
        nz = (nz - h) % extent
    else:
        nz = (nz + h) % extent
    return compat.octree.Octant(nx, ny, nz, octant.level)


def _rank_elem_neighbors(
    global_octs: list[Any],
    global_keys: list[int],
    bc_ids: tuple[int, ...],
    elem_idx: int,
) -> list[int]:
    """Return global element indices sharing a face (same, coarse, or 4 fine children) with ``elem_idx``."""
    o = global_octs[elem_idx]
    out: list[int] = []
    for f in range(6):
        opp = f ^ 1
        nb_phys = o.face_neighbor(f)
        if nb_phys is None:
            if bc_ids[f] != 0:
                continue
            nb_same = _wrap_periodic(o, f)
        else:
            nb_same = nb_phys

        idx = compat.amr_balance.find_covering_octant_index(global_octs, global_keys, nb_same)
        if idx >= 0:
            out.append(idx)
        else:
            axis = opp // 2
            side = opp % 2
            kids = compat.octree.refine_octant_iso(nb_same)
            for cid, ko in enumerate(kids):
                if ((cid >> axis) & 1) == side:
                    kidx = compat.amr_balance.find_covering_octant_index(global_octs, global_keys, ko)
                    if kidx >= 0:
                        out.append(kidx)
    return out


class DistributedHPACFRSolver:
    """MPI-parallel 2:1 balanced octree ``h/p``-adaptive AC-FR solver.

    Partitions global octants along the 3D Morton SFC weighted by ``(p_e + 1)^3``,
    discovers same-level and 2:1 coarse/fine face ghosts, synchronizes heterogeneous-order
    ghost states via non-blocking MPI ``Isend``/``Irecv``, and matches serial
    ``HPAdaptiveACFRSolver`` to machine precision across ``np = 1, 2, 4``.
    """

    def __init__(
        self,
        config: HPACFRConfig | None = None,
        *,
        comm: Any = None,
        octants: list[Any] | None = None,
        orders: np.ndarray | None = None,
        states: list[np.ndarray] | None = None,
        sdf: Any | None = None,
        backend: str = "native_cpu",
    ) -> None:
        self.cfg = config if config is not None else HPACFRConfig()
        self.comm = get_mpi_comm() if comm is None else comm
        self.rank = int(self.comm.Get_rank())
        self.size = int(self.comm.Get_size())
        b_eff = str(backend).lower()
        if b_eff == "native_cpu" and str(self.cfg.backend).lower() == "cuda":
            b_eff = "cuda"
        self.backend = b_eff
        if self.backend == "cuda" and (self.cfg.p_init < 3 or self.cfg.p_min < 3):
            raise ValueError(
                "GPU octree FR strictly requires p >= 3 (p < 3 is disabled on GPU)"
            )
        self.device_id = select_local_gpu(self.comm) if self.backend == "cuda" else 0
        self.sdf = sdf

        self._bc_ids = tuple(compat.AC_BC_NAME_TO_ID[str(b).strip().lower()] for b in self.cfg.bc_types)
        self.step_count: int = 0
        self.time_s: float = 0.0
        self.last_residual: float = 0.0

        if octants is None:
            glob_octs = compat.octree.make_uniform_octree(self.cfg.init_level)
        else:
            glob_octs = compat.amr_balance.sort_octants_morton(
                compat.amr_balance.balance_2to1_face(list(octants))
            )
        if orders is None:
            glob_ords = np.full(len(glob_octs), int(self.cfg.p_init), dtype=np.int32)
        else:
            glob_ords = np.asarray(orders, dtype=np.int32).copy()
            if glob_ords.size != len(glob_octs):
                raise ValueError("orders length must match balanced octants length")
        if states is not None and len(states) != len(glob_octs):
            raise ValueError("states length must match balanced octants length")

        self._rebuild_distribution(glob_octs, glob_ords, glob_states=states)

    @property
    def _is_multi_rank(self) -> bool:
        return self.size > 1 and not isinstance(self.comm, SingleRankComm)

    def _default_elem_state(self, p: int) -> np.ndarray:
        m = int(p) + 1
        u = np.zeros((self.cfg.n_var, m, m, m), dtype=np.float64)
        u[0] = self.cfg.p_out
        u[1] = self.cfg.inlet_vel[0]
        u[2] = self.cfg.inlet_vel[1]
        u[3] = self.cfg.inlet_vel[2]
        if self.cfg.n_var == 6:
            k0 = max(1e-6, 1.5 * (0.01 * max(self.cfg.u_ref, 1e-3)) ** 2)
            om_val = max(k0 / (10.0 * max(self.cfg.nu, 1e-8)), 1.0)
            u[4] = k0
            u[5] = math.log(om_val)
        return u

    def _rebuild_distribution(
        self,
        glob_octs: list[Any],
        glob_ords: np.ndarray,
        *,
        glob_states: list[np.ndarray] | None = None,
    ) -> None:
        self.global_octants = glob_octs
        self.global_orders = np.asarray(glob_ords, dtype=np.int32)
        self.n_global = len(glob_octs)
        glob_keys = [o.morton_key for o in glob_octs]
        centroids = np.array(
            [o.centroid(origin=self.cfg.domain_origin, size=self.cfg.domain_size) for o in glob_octs],
            dtype=np.float64,
        )
        weights = (self.global_orders.astype(np.float64) + 1.0) ** 3
        if self.sdf is not None:
            t_surf = np.asarray(self.sdf.surface.triangles, dtype=float)
            s_lo = t_surf.min(axis=(0, 1)) - 0.1
            s_hi = t_surf.max(axis=(0, 1)) + 0.1
            for e, o in enumerate(glob_octs):
                lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                if np.all(lo <= s_hi) and np.all(hi >= s_lo):
                    weights[e] *= 2.0

        self.partition = weighted_sfc_partition(
            centroids,
            self.size,
            weights=weights,
            octants=glob_octs,
        )
        self.part_ids = self.partition.part_ids
        self.owned_global = np.flatnonzero(self.part_ids == self.rank).astype(np.int64)
        self.n_owned = int(len(self.owned_global))

        ghost_by_peer: dict[int, set[int]] = {}
        for ge in self.owned_global.tolist():
            for nb in _rank_elem_neighbors(glob_octs, glob_keys, self._bc_ids, ge):
                pr = int(self.part_ids[nb])
                if pr != self.rank:
                    ghost_by_peer.setdefault(pr, set()).add(nb)

        global_to_local = {int(ge): idx for idx, ge in enumerate(self.owned_global.tolist())}
        ghost_globals_list: list[int] = []
        self.recv_ghost_slots: dict[int, np.ndarray] = {}
        recv_req_by_peer: list[list[int]] = [[] for _ in range(self.size)]

        for peer in sorted(ghost_by_peer):
            g_sorted = sorted(ghost_by_peer[peer])
            recv_req_by_peer[peer] = g_sorted
            slots: list[int] = []
            for ge in g_sorted:
                slot = self.n_owned + len(ghost_globals_list)
                ghost_globals_list.append(ge)
                global_to_local[ge] = slot
                slots.append(slot)
            self.recv_ghost_slots[peer] = np.asarray(slots, dtype=np.int32)

        self.ghost_global = np.asarray(ghost_globals_list, dtype=np.int64)
        self.n_ghost = int(len(self.ghost_global))

        self.send_local_slots: dict[int, np.ndarray] = {}
        if self._is_multi_rank:
            incoming_reqs = self.comm.alltoall(recv_req_by_peer)
            for peer in range(self.size):
                if peer == self.rank:
                    continue
                req_globals = incoming_reqs[peer]
                if req_globals:
                    self.send_local_slots[peer] = np.asarray(
                        [global_to_local[int(ge)] for ge in req_globals],
                        dtype=np.int32,
                    )

        local_global_ids = np.concatenate((self.owned_global, self.ghost_global)).astype(np.int64)
        local_octs = [glob_octs[int(ge)] for ge in local_global_ids.tolist()]
        local_ords = np.asarray([int(glob_ords[int(ge)]) for ge in local_global_ids.tolist()], dtype=np.int32)

        self.local_solver = HPAdaptiveACFRSolver(
            self.cfg,
            mode="octree",
            octants=local_octs,
            orders=local_ords,
            balance_octants=False,
            owned_count=self.n_owned,
        )
        if glob_states is not None:
            self.local_solver.states = [glob_states[int(ge)].copy() for ge in local_global_ids.tolist()]
        else:
            self.local_solver.states = [self._default_elem_state(int(p)) for p in local_ords.tolist()]
        if self.sdf is not None:
            self.local_solver.attach_sdf(self.sdf, eps=self._global_eps_eff())

        self.local_solver._invalidate_cuda()
        self.owned_dofs = int(
            self.cfg.n_var * np.sum((self.local_solver.orders[: self.n_owned].astype(np.int64) + 1) ** 3)
        )
        self.total_dofs = int(
            self.cfg.n_var * np.sum((self.global_orders.astype(np.int64) + 1) ** 3)
        )

    @property
    def n_elem(self) -> int:
        return self.n_global

    def set_initial_condition(
        self,
        fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    ) -> None:
        """Evaluate ``fn(X, Y, Z) -> (n_var, m, m, m)`` on all owned + ghost local elements."""
        self.local_solver.set_initial_condition(fn)

    def _global_eps_eff(self) -> float:
        if self.cfg.ibm_eps is not None:
            return float(self.cfg.ibm_eps)
        h_min = min(
            min(hi - lo)
            for lo, hi in (
                o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                for o in self.global_octants
            )
        )
        return 0.65 * float(h_min) / float(max(int(self.cfg.p_init), 1) + 1)

    def attach_sdf(self, sdf: Any, *, eps: float | None = None) -> None:
        """Attach ``SignedDistanceField`` to local solver for Brinkman/WM-IBM."""
        self.sdf = sdf
        if eps is not None:
            self.cfg.ibm_eps = float(eps)
        self.local_solver.attach_sdf(sdf, eps=self._global_eps_eff())

    def sync_cuda_to_host(self) -> None:
        """Download VRAM state into ``local_solver.states`` when running on CUDA."""
        self.local_solver.sync_cuda_to_host()

    def _ensure_cuda(self, dt: float | None = None) -> Any:
        from dataclasses import replace

        if str(self.local_solver.cfg.backend).lower() != "cuda":
            self.local_solver.cfg = replace(self.local_solver.cfg, backend="cuda")
        return self.local_solver._ensure_cuda_handle(dt)

    def exchange_halos(self, states: list[np.ndarray] | None = None) -> None:
        """Synchronize heterogeneous-order ghost element arrays across MPI ranks."""
        if not self._is_multi_rank:
            return
        from mpi4py import MPI  # type: ignore

        if self.backend == "cuda" and states is None and self.local_solver._cuda_handle is not None:
            handle = self.local_solver._cuda_handle
            st = self.local_solver.states
            reqs = []
            recv_bufs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            send_bufs: list[np.ndarray] = []

            for peer, gslots in sorted(self.recv_ghost_slots.items()):
                tot = sum(int(st[int(s)].size) for s in gslots.tolist())
                rbuf = np.empty(tot, dtype=np.float32)
                recv_bufs[peer] = (rbuf, gslots)
                reqs.append(self.comm.Irecv(rbuf, source=peer, tag=920 + peer))

            for peer, sslots in sorted(self.send_local_slots.items()):
                tot = sum(int(st[int(s)].size) for s in sslots.tolist())
                sbuf = handle.pack_halo(sslots, tot)
                send_bufs.append(sbuf)
                reqs.append(self.comm.Isend(sbuf, dest=peer, tag=920 + self.rank))

            if reqs:
                MPI.Request.Waitall(reqs)
            for _, (rbuf, gslots) in sorted(recv_bufs.items()):
                handle.unpack_halo(gslots, rbuf)
            return

        st = self.local_solver.states if states is None else states
        reqs = []
        send_bufs: list[np.ndarray] = []
        recv_bufs: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for peer, gslots in sorted(self.recv_ghost_slots.items()):
            tot = sum(int(st[int(s)].size) for s in gslots.tolist())
            rbuf = np.empty(tot, dtype=np.float64)
            recv_bufs[peer] = (rbuf, gslots)
            reqs.append(self.comm.Irecv(rbuf, source=peer, tag=910 + peer))

        for peer, sslots in sorted(self.send_local_slots.items()):
            sbuf = np.ascontiguousarray(
                np.concatenate([st[int(s)].ravel() for s in sslots.tolist()]),
                dtype=np.float64,
            )
            send_bufs.append(sbuf)
            reqs.append(self.comm.Isend(sbuf, dest=peer, tag=910 + self.rank))

        if reqs:
            MPI.Request.Waitall(reqs)
        for _, (rbuf, gslots) in sorted(recv_bufs.items()):
            off = 0
            for slot in gslots.tolist():
                arr = st[int(slot)]
                cnt = int(arr.size)
                st[int(slot)] = rbuf[off : off + cnt].reshape(arr.shape).copy()
                off += cnt

    def estimate_dt(self, cfl: float | None = None) -> float:
        """Compute globally synchronized CFL-safe pseudo-time step."""
        dt_loc = self.local_solver.estimate_dt(cfl=cfl)
        if not self._is_multi_rank:
            return dt_loc
        from mpi4py import MPI  # type: ignore

        return float(self.comm.allreduce(dt_loc, op=MPI.MIN))

    def eval_rhs(self) -> list[np.ndarray]:
        """Exchange ghost halos and evaluate spatial AC-FR RHS for owned elements."""
        self.exchange_halos(self.local_solver.states)
        rhs = self.local_solver.eval_rhs()
        return rhs[: self.n_owned]

    def _apply_owned_brinkman(
        self,
        states: list[np.ndarray],
        dt_vec: np.ndarray,
    ) -> list[np.ndarray]:
        if not self.local_solver._has_brinkman:
            return states
        out: list[np.ndarray] = []
        for e, u in enumerate(states):
            sig = self.local_solver._elem_sigma[e]
            if e >= self.n_owned or sig is None:
                out.append(u)
            else:
                u_c = u.copy()
                ds = float(dt_vec[e]) * sig
                sv = self.local_solver._elem_solid_vel[e]
                u_c[1:4] = (u_c[1:4] + ds[None, ...] * sv) / (1.0 + ds[None, ...])
                out.append(u_c)
        return out

    def step(self, dt: float | None = None) -> float:
        """Advance one globally synchronized 3-stage point-implicit SSP-RK3 step."""
        ls = self.local_solver
        dt_eff = self.estimate_dt() if dt is None else float(dt)
        if self.backend == "cuda":
            handle = self._ensure_cuda(dt)
            if not self._is_multi_rank:
                res = handle.step_n(1, sync_to_host=False)
            else:
                from mpi4py import MPI  # type: ignore

                for st_idx in range(3):
                    self.exchange_halos()
                    handle.eval_rhs(return_host=False)
                    res_sq_loc = handle.rk3_stage(st_idx, want_res=(st_idx == 2))
                res_sq_tot = float(self.comm.allreduce(res_sq_loc, op=MPI.SUM))
                res = math.sqrt(res_sq_tot / max(self.total_dofs, 1))
                if not math.isfinite(res):
                    raise ValueError("DistributedHPACFRSolver CUDA diverged")
            ls.step_count += 1
            ls.time_s += dt_eff
            ls.last_residual = res
            self.step_count += 1
            self.time_s += dt_eff
            self.last_residual = res
            return res
        dt_vec = (
            ls._elem_dt_array()
            if (dt is None and self.cfg.local_timestep)
            else np.full(ls.n_elem, dt_eff, dtype=np.float64)
        )

        u0 = ls.states
        self.exchange_halos(u0)
        k1 = ls._eval_rhs_octree(u0)
        u1 = self._apply_owned_brinkman(
            [
                u + float(dt_vec[e]) * r1 if e < self.n_owned else u.copy()
                for e, (u, r1) in enumerate(zip(u0, k1))
            ],
            dt_vec,
        )

        self.exchange_halos(u1)
        k2 = ls._eval_rhs_octree(u1)
        u2 = self._apply_owned_brinkman(
            [
                0.75 * u + 0.25 * (ua + float(dt_vec[e]) * r2) if e < self.n_owned else ua.copy()
                for e, (u, ua, r2) in enumerate(zip(u0, u1, k2))
            ],
            dt_vec,
        )

        self.exchange_halos(u2)
        k3 = ls._eval_rhs_octree(u2)
        u_new = self._apply_owned_brinkman(
            [
                (1.0 / 3.0) * u + (2.0 / 3.0) * (ub + float(dt_vec[e]) * r3) if e < self.n_owned else ub.copy()
                for e, (u, ub, r3) in enumerate(zip(u0, u2, k3))
            ],
            dt_vec,
        )
        self.exchange_halos(u_new)

        if ls._has_brinkman:
            res_sq_loc = sum(
                float(np.sum(((u_new[e] - u0[e]) / max(float(dt_vec[e]), 1e-30)) ** 2))
                for e in range(self.n_owned)
            )
        else:
            res_sq_loc = sum(float(np.sum(k3[e] ** 2)) for e in range(self.n_owned))

        if self._is_multi_rank:
            from mpi4py import MPI  # type: ignore

            res_sq_tot = float(self.comm.allreduce(res_sq_loc, op=MPI.SUM))
        else:
            res_sq_tot = res_sq_loc

        res = math.sqrt(res_sq_tot / max(self.total_dofs, 1))
        if not math.isfinite(res):
            raise ValueError("DistributedHPACFRSolver diverged")

        ls.states = u_new
        ls.step_count += 1
        ls.time_s += dt_eff
        ls.last_residual = res
        self.step_count += 1
        self.time_s += dt_eff
        self.last_residual = res
        return res

    def step_n(self, n_steps: int = 1, *, dt: float | None = None) -> float:
        """Advance ``n_steps`` synchronized resident steps (single C loop on 1 GPU)."""
        n_s = int(n_steps)
        if n_s <= 0:
            return self.last_residual
        ls = self.local_solver
        dt_eff = self.estimate_dt() if dt is None else float(dt)
        if self.backend == "cuda" and not self._is_multi_rank:
            res = self._ensure_cuda(dt).step_n(n_s, sync_to_host=False)
            ls.step_count += n_s
            ls.time_s += n_s * dt_eff
            ls.last_residual = res
            self.step_count += n_s
            self.time_s += n_s * dt_eff
            self.last_residual = res
            return res
        res = self.last_residual
        for _ in range(n_s):
            res = self.step(dt=dt)
        return res

    def forward(self, n_steps: int = 10, *, dt: float | None = None, rtol: float | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        residuals: list[float] = []
        converged = False
        r0: float | None = None
        for _ in range(int(n_steps)):
            r = self.step(dt=dt)
            residuals.append(r)
            if r0 is None:
                r0 = max(r, 1e-30)
            if rtol is not None and r / r0 <= float(rtol):
                converged = True
                break
        forces = self.compute_forces()
        return {
            "steps": len(residuals),
            "residual": residuals[-1] if residuals else self.last_residual,
            "residuals": residuals,
            "converged": converged,
            "forces": forces,
            "CD": forces["CD"],
            "CL": forces["CL"],
            "n_global": self.n_global,
            "n_owned": self.n_owned,
            "n_ghost": self.n_ghost,
            "total_dofs": self.total_dofs,
            "elapsed_s": time.perf_counter() - t0,
        }

    def total_integral(self) -> np.ndarray:
        """Compute exact global domain integral ``sum_{owned} integral(U dV)``."""
        self.sync_cuda_to_host()
        ls = self.local_solver
        tot = np.zeros(self.cfg.n_var, dtype=np.float64)
        for e in range(self.n_owned):
            o = ls.octants[e]
            lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
            J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
            line, _, _, _ = ls._ops(int(ls.orders[e]))
            w3 = line.weights[:, None, None] * line.weights[None, :, None] * line.weights[None, None, :]
            tot += J_e * np.einsum("ijk,vijk->v", w3, ls.states[e])
        if self._is_multi_rank:
            from mpi4py import MPI  # type: ignore

            tot = np.asarray(self.comm.allreduce(tot, op=MPI.SUM), dtype=np.float64)
        return tot

    def compute_forces(self) -> dict[str, float]:
        """Compute globally reduced Brinkman & wall boundary aerodynamic forces."""
        self.sync_cuda_to_host()
        ls = self.local_solver
        force_loc = np.zeros(3, dtype=np.float64)
        wall_id = compat.AC_BC_NAME_TO_ID["wall"]
        is_gll = self.cfg.node_type == "lobatto"

        for e, f, bc_id in ls._boundary_faces:
            if e >= self.n_owned or bc_id != wall_id:
                continue
            line, _, _, _ = ls._ops(int(ls.orders[e]))
            w2 = line.weights[:, None] * line.weights[None, :]
            p_face = (
                ls.states[e][0, 0, :, :] if (is_gll and f == 0) else
                (ls.states[e][0, -1, :, :] if (is_gll and f == 1) else
                 np.einsum("i,ijk->jk", line.rL if f % 2 == 0 else line.rR, ls.states[e][0])
                 if f in (0, 1) else
                 (np.einsum("j,ijk->ik", line.rL if f % 2 == 0 else line.rR, ls.states[e][0])
                  if f in (2, 3) else
                  np.einsum("k,ijk->ij", line.rL if f % 2 == 0 else line.rR, ls.states[e][0])))
            )
            n_sJ = ls._face_n_sJ(e, f)
            force_loc += self.cfg.rho * np.einsum("ij,ij,kij->k", w2, p_face, n_sJ)

        if ls._has_brinkman:
            for e in range(self.n_owned):
                sig = ls._elem_sigma[e]
                if sig is None:
                    continue
                o = ls.octants[e]
                lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
                line, _, _, _ = ls._ops(int(ls.orders[e]))
                w3 = line.weights[:, None, None] * line.weights[None, :, None] * line.weights[None, None, :]
                diff_u = ls.states[e][1:4] - ls._elem_solid_vel[e]
                force_loc += self.cfg.rho * J_e * np.einsum("ijk,ijk,vijk->v", w3, sig, diff_u)

        if self._is_multi_rank:
            from mpi4py import MPI  # type: ignore

            force = np.asarray(self.comm.allreduce(force_loc, op=MPI.SUM), dtype=np.float64)
        else:
            force = force_loc

        q_inf = max(0.5 * self.cfg.rho * (self.cfg.u_ref ** 2) * self.cfg.ref_area, 1e-30)
        return {
            "Fx": float(force[0]),
            "Fy": float(force[1]),
            "Fz": float(force[2]),
            "CD": float(force[0] / q_inf),
            "CL": float(force[self.cfg.lift_axis] / q_inf),
        }

    def compute_brinkman_forces(self) -> dict[str, float]:
        """Compute globally reduced Brinkman SDF reaction forces on the immersed body."""
        ls = self.local_solver
        force_loc = np.zeros(3, dtype=np.float64)
        if ls._has_brinkman:
            if self.backend == "cuda" and ls._cuda_handle is not None:
                fx, fy, fz = ls._cuda_handle.compute_brinkman_forces()
                force_loc[:] = (fx, fy, fz)
            else:
                for e in range(self.n_owned):
                    sig = ls._elem_sigma[e]
                    if sig is None:
                        continue
                    lo, hi = ls.octants[e].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                    J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
                    line, _, _, _ = ls._ops(int(ls.orders[e]))
                    w3 = line.weights[:, None, None] * line.weights[None, :, None] * line.weights[None, None, :]
                    diff_u = ls.states[e][1:4] - ls._elem_solid_vel[e]
                    force_loc += self.cfg.rho * J_e * np.einsum("ijk,ijk,vijk->v", w3, sig, diff_u)
        if self._is_multi_rank:
            from mpi4py import MPI  # type: ignore

            force = np.asarray(self.comm.allreduce(force_loc, op=MPI.SUM), dtype=np.float64)
        else:
            force = force_loc
        q_inf = max(0.5 * self.cfg.rho * (self.cfg.u_ref ** 2) * self.cfg.ref_area, 1e-30)
        return {
            "Fx": float(force[0]),
            "Fy": float(force[1]),
            "Fz": float(force[2]),
            "CD": float(force[0] / q_inf),
            "CL": float(force[self.cfg.lift_axis] / q_inf),
        }

    def adapt_hp(
        self,
        *,
        indicator_field: str = "auto",
        dorfler_theta: float | None = None,
        smoothness_threshold: float | None = None,
        p_min: int | None = None,
        p_max: int | None = None,
        max_level: int | None = None,
        use_sobolev: bool | None = None,
    ) -> HPAdaptationReport:
        """Globally coordinated Houston-Suli h/p-adaptation with 2:1 balance & SFC rebalance."""
        theta_d = self.cfg.dorfler_theta if dorfler_theta is None else float(dorfler_theta)
        theta_hp = self.cfg.smoothness_threshold if smoothness_threshold is None else float(smoothness_threshold)
        p_lo = self.cfg.p_min if p_min is None else int(p_min)
        p_hi = self.cfg.p_max if p_max is None else int(p_max)
        l_max = self.cfg.max_level if max_level is None else int(max_level)
        use_sob = self.cfg.use_sobolev if use_sobolev is None else bool(use_sobolev)

        self.sync_cuda_to_host()
        int_before = self.total_integral()
        n_before = self.n_global
        ls = self.local_solver

        # Gather owned states onto global array identically on all ranks for global Dörfler + 2:1 balance
        owned_states = [ls.states[e].copy() for e in range(self.n_owned)]
        if self._is_multi_rank:
            gathered = self.comm.allgather((self.owned_global, owned_states))
            glob_states: list[np.ndarray] = [None] * self.n_global  # type: ignore[list-item]
            for gids, sts in gathered:
                for gid, arr in zip(gids.tolist(), sts):
                    glob_states[int(gid)] = arr
        else:
            glob_states = owned_states

        # Temporarily evaluate global adaptation using exact HPAdaptiveACFRSolver machinery
        tmp = HPAdaptiveACFRSolver(
            self.cfg,
            mode="octree",
            octants=self.global_octants,
            orders=self.global_orders,
            balance_octants=False,
        )
        tmp.states = glob_states
        tmp.rebuild_topology()
        rep = tmp.adapt_hp(
            indicator_field=indicator_field,
            dorfler_theta=theta_d,
            smoothness_threshold=theta_hp,
            p_min=p_lo,
            p_max=p_hi,
            max_level=l_max,
            use_sobolev=use_sob,
        )

        # Repartition along Morton SFC
        self._rebuild_distribution(tmp.octants, tmp.orders, glob_states=tmp.states)
        int_after = self.total_integral()
        denom = max(float(np.linalg.norm(int_before)), 1.0)
        cons_err = float(np.linalg.norm(int_after - int_before)) / denom
        return HPAdaptationReport(
            n_h_refined=rep.n_h_refined,
            n_p_enriched=rep.n_p_enriched,
            n_p_coarsened=rep.n_p_coarsened,
            n_elem_before=n_before,
            n_elem_after=self.n_global,
            order_histogram=rep.order_histogram,
            max_level=rep.max_level,
            total_dofs=self.total_dofs,
            conservation_error=cons_err,
            balanced_2to1=rep.balanced_2to1,
            indicator_summary=rep.indicator_summary,
        )
