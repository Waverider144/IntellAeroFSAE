"""Phase T1: Low-storage smoothers (RK3(2)4, RKC2), Dual-Time BDF2, and Octree FAS p-Multigrid."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Callable

import numpy as np

from .. import compat
from .hp_ac_fr_solver import HPAdaptiveACFRSolver


def _dt_vector_for(solver: HPAdaptiveACFRSolver, dt_vec: np.ndarray | float | None) -> np.ndarray:
    if dt_vec is None:
        arr = (
            solver._elem_dt_array()
            if solver.cfg.local_timestep
            else np.full(solver.n_elem, solver.estimate_dt(), dtype=np.float64)
        )
    elif np.ndim(dt_vec) == 0:
        arr = np.full(solver.n_elem, float(dt_vec), dtype=np.float64)
    else:
        arr = np.asarray(dt_vec, dtype=np.float64)
        if arr.shape != (solver.n_elem,):
            raise ValueError(f"Expected dt_vec shape ({solver.n_elem},), got {arr.shape}")
    if not (np.all(np.isfinite(arr)) and np.all(arr > 0.0)):
        raise ValueError("Time step dt_vec must be finite and strictly positive")
    return arr


def _rkc2_coefficients(s: int, damping: float = 2.0 / 13.0) -> tuple[float, float, list[float], list[float], list[float]]:
    """Return Sommeijer-Shampine-Verwer (1998) RKC2(s) Chebyshev recurrence parameters."""
    s_eff = max(int(s), 2)
    w0 = 1.0 + float(damping) / float(s_eff * s_eff)
    T = [0.0] * (s_eff + 1)
    Tp = [0.0] * (s_eff + 1)
    Tpp = [0.0] * (s_eff + 1)
    b = [0.0] * (s_eff + 1)
    T[0], Tp[0], Tpp[0] = 1.0, 0.0, 0.0
    T[1], Tp[1], Tpp[1] = w0, 1.0, 0.0
    for j in range(2, s_eff + 1):
        T[j] = 2.0 * w0 * T[j - 1] - T[j - 2]
        Tp[j] = 2.0 * T[j - 1] + 2.0 * w0 * Tp[j - 1] - Tp[j - 2]
        Tpp[j] = 4.0 * Tp[j - 1] + 2.0 * w0 * Tpp[j - 1] - Tpp[j - 2]
        b[j] = Tpp[j] / (Tp[j] * Tp[j])
    b[0] = b[2]
    b[1] = b[2]
    w1 = Tp[s_eff] / Tpp[s_eff]
    return w0, w1, T, Tp, b


def rk324_step_octree(
    solver: HPAdaptiveACFRSolver,
    dt_vec: np.ndarray | float | None = None,
    *,
    rhs_fn: Callable[[list[np.ndarray]], list[np.ndarray]] | None = None,
) -> float:
    """Advance one Loppi (2019) / Kennedy-Carpenter RK3(2)4[2R+] step on octree solver."""
    if solver.mode != "octree":
        raise ValueError("rk324_step_octree requires mode='octree'")
    pmg = compat.dual_time_pmg
    dts = _dt_vector_for(solver, dt_vec)
    eval_fn = solver._eval_rhs_octree if rhs_fn is None else rhs_fn
    u0 = [u.copy() for u in solver.states]

    k1 = eval_fn(u0)
    u2 = solver._apply_point_implicit_brinkman(
        [u0[e] + float(dts[e]) * pmg.RK324_A21 * k1[e] for e in range(solver.n_elem)],
        dts,
    )
    k2 = eval_fn(u2)
    u3 = solver._apply_point_implicit_brinkman(
        [u0[e] + float(dts[e]) * (pmg.RK324_A31 * k1[e] + pmg.RK324_A32 * k2[e]) for e in range(solver.n_elem)],
        dts,
    )
    k3 = eval_fn(u3)
    u4 = solver._apply_point_implicit_brinkman(
        [
            u0[e]
            + float(dts[e]) * (pmg.RK324_A41 * k1[e] + pmg.RK324_A42 * k2[e] + pmg.RK324_A43 * k3[e])
            for e in range(solver.n_elem)
        ],
        dts,
    )
    k4 = eval_fn(u4)
    u_new = solver._apply_point_implicit_brinkman(
        [
            u0[e]
            + float(dts[e])
            * (
                pmg.RK324_B3[0] * k1[e]
                + pmg.RK324_B3[1] * k2[e]
                + pmg.RK324_B3[2] * k3[e]
                + pmg.RK324_B3[3] * k4[e]
            )
            for e in range(solver.n_elem)
        ],
        dts,
    )
    for u_cand_e in u_new:
        if not np.all(np.isfinite(u_cand_e)):
            raise ValueError("rk324_step_octree diverged: non-finite candidate state")
    if solver._has_brinkman:
        res_sq = sum(
            float(np.sum(((u_new[e] - u0[e]) / max(float(dts[e]), 1e-30)) ** 2))
            for e in range(solver.n_elem)
        )
    else:
        f_end = eval_fn(u_new)
        if not all(np.all(np.isfinite(r_e)) for r_e in f_end):
            raise ValueError("rk324_step_octree diverged: non-finite final residual")
        res_sq = sum(float(np.sum(r_e ** 2)) for r_e in f_end)
    res = math.sqrt(res_sq / max(solver.total_dofs, 1))
    if not math.isfinite(res):
        raise ValueError("rk324_step_octree diverged")
    solver.states = u_new
    solver.mark_host_dirty()
    solver.step_count += 1
    solver.time_s += float(np.mean(dts))
    solver.last_residual = res
    return res


def rkc2_step_octree(
    solver: HPAdaptiveACFRSolver,
    dt_vec: np.ndarray | float | None = None,
    *,
    s: int = 6,
    damping: float = 2.0 / 13.0,
    rhs_fn: Callable[[list[np.ndarray]], list[np.ndarray]] | None = None,
) -> float:
    """Advance one 3-register Chebyshev-stabilized RKC2(s) step (O(s^2) viscous stability)."""
    if solver.mode != "octree":
        raise ValueError("rkc2_step_octree requires mode='octree'")
    s_eff = max(int(s), 2)
    dts = _dt_vector_for(solver, dt_vec)
    eval_fn = solver._eval_rhs_octree if rhs_fn is None else rhs_fn
    w0, w1, T, _, b = _rkc2_coefficients(s_eff, damping=damping)

    y0 = [u.copy() for u in solver.states]
    f0 = eval_fn(y0)
    mu_t1 = b[1] * w1
    y_jm2 = [u.copy() for u in y0]
    y_jm1 = solver._apply_point_implicit_brinkman(
        [y0[e] + float(dts[e]) * mu_t1 * f0[e] for e in range(solver.n_elem)],
        dts,
    )

    for j in range(2, s_eff + 1):
        fj = eval_fn(y_jm1)
        mu_j = 2.0 * w0 * b[j] / b[j - 1]
        nu_j = -b[j] / b[j - 2]
        mu_tj = 2.0 * w1 * b[j] / b[j - 1]
        gamma_j = -(1.0 - b[j - 1] * T[j - 1]) * mu_tj
        y_j = solver._apply_point_implicit_brinkman(
            [
                (1.0 - mu_j - nu_j) * y0[e]
                + mu_j * y_jm1[e]
                + nu_j * y_jm2[e]
                + float(dts[e]) * (mu_tj * fj[e] + gamma_j * f0[e])
                for e in range(solver.n_elem)
            ],
            dts,
        )
        if not all(np.all(np.isfinite(u_e)) for u_e in y_j):
            raise ValueError(f"rkc2_step_octree diverged at stage {j}: non-finite state")
        y_jm2 = y_jm1
        y_jm1 = y_j

    if not all(np.all(np.isfinite(u_e)) for u_e in y_jm1):
        raise ValueError("rkc2_step_octree diverged: non-finite final state")
    if solver._has_brinkman:
        res_sq = sum(
            float(np.sum(((y_jm1[e] - y0[e]) / max(float(dts[e]), 1e-30)) ** 2))
            for e in range(solver.n_elem)
        )
    else:
        f_end = eval_fn(y_jm1)
        if not all(np.all(np.isfinite(r_e)) for r_e in f_end):
            raise ValueError("rkc2_step_octree diverged: non-finite final residual")
        res_sq = sum(float(np.sum(r_e ** 2)) for r_e in f_end)
    res = math.sqrt(res_sq / max(solver.total_dofs, 1))
    if not math.isfinite(res):
        raise ValueError("rkc2_step_octree diverged")
    solver.states = y_jm1
    solver.mark_host_dirty()
    solver.step_count += 1
    solver.time_s += float(np.mean(dts))
    solver.last_residual = res
    return res


def _interp_1d_cached(cache: dict[tuple[int, int, str], tuple[np.ndarray, np.ndarray, np.ndarray]], p_src: int, p_dst: int, node_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (P_prol[dst, src], R_state[dst, src], R_res[dst, src]) for 1D order pair."""
    key = (int(p_src), int(p_dst), str(node_type))
    if key not in cache:
        op_s = compat.build_line_operators(p_src, node_type=node_type)
        op_d = compat.build_line_operators(p_dst, node_type=node_type)
        P_d2s = op_d.interpolate(op_s.nodes)  # coarse(dst) -> fine(src)
        if p_src == p_dst:
            R_state = np.eye(p_src + 1, dtype=np.float64)
            R_res = np.eye(p_src + 1, dtype=np.float64)
        else:
            # Nodal L2-projected restriction for both state & pointwise residual dU/dt:
            # R_res = R_state = M_c^{-1} P_{c->f}^T M_f preserves constant residual (=1) in 3D!
            w_s = op_s.weights
            w_d = op_d.weights
            M_d_inv = np.linalg.inv(np.diag(w_d))
            R_state = M_d_inv @ P_d2s.T @ np.diag(w_s)
            R_res = R_state
        cache[key] = (P_d2s, R_state, R_res)
    return cache[key]


def _apply_1d_op_3d(T: np.ndarray, arr: np.ndarray) -> np.ndarray:
    return np.einsum("ai,bj,ck,vijk->vabc", T, T, T, arr)


@dataclass
class OctreePMGReport:
    converged: bool
    cycles: int
    initial_res: float
    final_res: float
    rel_drop: float
    res_history: list[float] = field(default_factory=list)


class OctreePMGSolver:
    """Matrix-free Full Approximation Scheme (FAS) p-Multigrid for octree AC-FR."""

    def __init__(
        self,
        fine_solver: HPAdaptiveACFRSolver,
        *,
        p_coarse_min: int = 1,
        smoother: str = "rk324",
        rkc_stages: int = 6,
        pre_smooth: int = 2,
        post_smooth: int = 2,
        coarse_smooth: int = 4,
    ) -> None:
        if fine_solver.mode != "octree":
            raise ValueError("OctreePMGSolver requires mode='octree'")
        if fine_solver.n_elem <= 0:
            raise ValueError("Empty octree mesh (n_elem == 0) cannot initialize OctreePMGSolver")
        self.fine = fine_solver
        self.p_coarse_min = max(1, int(p_coarse_min))
        self.smoother = str(smoother).strip().lower()
        self.rkc_stages = int(rkc_stages)
        self.pre_smooth = int(pre_smooth)
        self.post_smooth = int(post_smooth)
        self.coarse_smooth = int(coarse_smooth)
        self._op_cache: dict[tuple[int, int, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.levels: list[HPAdaptiveACFRSolver] = []
        self._built_topology_version: int = -1
        self._build_hierarchy()

    def _build_hierarchy(self) -> None:
        fine_solver = self.fine
        p_max_cur = int(np.max(fine_solver.orders))
        self.levels = [fine_solver]
        cur_ords = fine_solver.orders.copy()
        while int(np.max(cur_ords)) > self.p_coarse_min:
            next_ords = np.maximum(self.p_coarse_min, cur_ords - 1)
            if np.array_equal(next_ords, cur_ords):
                break
            cfg_c = replace(
                fine_solver.cfg,
                p_min=min(int(fine_solver.cfg.p_min), self.p_coarse_min),
                backend="native_cpu",
            )
            c_slv = HPAdaptiveACFRSolver(
                cfg_c,
                mode="octree",
                octants=list(fine_solver.octants),
                orders=next_ords,
                balance_octants=False,
            )
            if fine_solver.sdf is not None:
                c_slv.attach_sdf(fine_solver.sdf, eps=cfg_c.ibm_eps)
            self.levels.append(c_slv)
            cur_ords = next_ords
            if len(self.levels) > (p_max_cur - self.p_coarse_min + 2):
                break
        self._built_topology_version = int(fine_solver.topology_version)

    def _smooth_level(
        self,
        lvl_idx: int,
        n_steps: int,
        *,
        src_list: list[np.ndarray] | None = None,
        bdf_inv_dt_b0: float = 0.0,
    ) -> None:
        slv = self.levels[lvl_idx]
        dts = slv._elem_dt_array() if slv.cfg.local_timestep else np.full(slv.n_elem, slv.estimate_dt())

        def _rhs_wrapped(states_in: list[np.ndarray]) -> list[np.ndarray]:
            rs = slv._eval_rhs_octree(states_in)
            if src_list is not None or bdf_inv_dt_b0 > 0.0:
                out = []
                for e, r in enumerate(rs):
                    rc = r.copy()
                    if bdf_inv_dt_b0 > 0.0:
                        rc[1:] -= bdf_inv_dt_b0 * states_in[e][1:]
                    if src_list is not None:
                        rc += src_list[e]
                    out.append(rc)
                return out
            return rs

        for _ in range(max(n_steps, 0)):
            if self.smoother in ("rkc2", "rkc"):
                rkc2_step_octree(slv, dts, s=self.rkc_stages, rhs_fn=_rhs_wrapped)
            else:
                rk324_step_octree(slv, dts, rhs_fn=_rhs_wrapped)

    def _eval_with_src(
        self,
        lvl_idx: int,
        states_in: list[np.ndarray],
        *,
        src_list: list[np.ndarray] | None = None,
        bdf_inv_dt_b0: float = 0.0,
    ) -> list[np.ndarray]:
        slv = self.levels[lvl_idx]
        rs = slv._eval_rhs_octree(states_in)
        if src_list is None and bdf_inv_dt_b0 <= 0.0:
            return rs
        out: list[np.ndarray] = []
        for e, r in enumerate(rs):
            rc = r.copy()
            if bdf_inv_dt_b0 > 0.0:
                rc[1:] -= bdf_inv_dt_b0 * states_in[e][1:]
            if src_list is not None:
                rc += src_list[e]
            out.append(rc)
        return out

    def _vcycle_rec(
        self,
        lvl_idx: int,
        src_list: list[np.ndarray] | None,
        bdf_inv_dt_b0: float,
    ) -> None:
        slv = self.levels[lvl_idx]
        if lvl_idx == len(self.levels) - 1:
            self._smooth_level(lvl_idx, self.coarse_smooth, src_list=src_list, bdf_inv_dt_b0=bdf_inv_dt_b0)
            return

        self._smooth_level(lvl_idx, self.pre_smooth, src_list=src_list, bdf_inv_dt_b0=bdf_inv_dt_b0)
        c_slv = self.levels[lvl_idx + 1]
        nt = slv.cfg.node_type

        r_fine = self._eval_with_src(lvl_idx, slv.states, src_list=src_list, bdf_inv_dt_b0=bdf_inv_dt_b0)
        u_c0: list[np.ndarray] = []
        r_res_c: list[np.ndarray] = []
        for e in range(slv.n_elem):
            pf = int(slv.orders[e])
            pc = int(c_slv.orders[e])
            _, R_state, R_res = _interp_1d_cached(self._op_cache, pf, pc, nt)
            u_c0.append(_apply_1d_op_3d(R_state, slv.states[e]))
            r_res_c.append(_apply_1d_op_3d(R_res, r_fine[e]))

        c_slv.states = [u.copy() for u in u_c0]
        r_c_u0 = self._eval_with_src(lvl_idx + 1, u_c0, src_list=None, bdf_inv_dt_b0=bdf_inv_dt_b0)
        tau_c = [r_res_c[e] - r_c_u0[e] for e in range(slv.n_elem)]

        self._vcycle_rec(lvl_idx + 1, tau_c, bdf_inv_dt_b0)

        # FAS errata fix: Delta_c = u_c - u_c0
        for e in range(slv.n_elem):
            pf = int(slv.orders[e])
            pc = int(c_slv.orders[e])
            P_c2f, _, _ = _interp_1d_cached(self._op_cache, pf, pc, nt)
            delta_c = c_slv.states[e] - u_c0[e]
            slv.states[e] = slv.states[e] + _apply_1d_op_3d(P_c2f, delta_c)

        self._smooth_level(lvl_idx, self.post_smooth, src_list=src_list, bdf_inv_dt_b0=bdf_inv_dt_b0)

    def v_cycle(
        self,
        *,
        src_list: list[np.ndarray] | None = None,
        bdf_inv_dt_b0: float = 0.0,
    ) -> float:
        """Run one FAS p-MG V-cycle and return the L2 residual norm on the finest level."""
        self.fine.sync_cuda_to_host()
        if self._built_topology_version != int(self.fine.topology_version):
            self._build_hierarchy()
        self._vcycle_rec(0, src_list=src_list, bdf_inv_dt_b0=bdf_inv_dt_b0)
        res_f = self._eval_with_src(0, self.fine.states, src_list=src_list, bdf_inv_dt_b0=bdf_inv_dt_b0)
        val = math.sqrt(sum(float(np.sum(r * r)) for r in res_f) / max(self.fine.total_dofs, 1))
        if not math.isfinite(val):
            raise ValueError("OctreePMGSolver v_cycle diverged")
        self.fine.mark_host_dirty()
        if str(self.fine.cfg.backend).lower() == "cuda":
            self.fine.sync_host_to_cuda()
        self.fine.last_residual = val
        return val

    def solve_steady(self, *, max_cycles: int = 30, rtol: float = 1e-6) -> OctreePMGReport:
        """Converge steady AC-FR on the fine octree mesh using FAS p-MG V-cycles."""
        self.fine.sync_cuda_to_host()
        if self._built_topology_version != int(self.fine.topology_version):
            self._build_hierarchy()
        r0 = self.fine._eval_rhs_octree(self.fine.states)
        init_res = max(math.sqrt(sum(float(np.sum(r * r)) for r in r0) / max(self.fine.total_dofs, 1)), 1e-30)
        hist = [init_res]
        converged = False
        final_res = init_res
        for cyc in range(1, max_cycles + 1):
            final_res = self.v_cycle()
            hist.append(final_res)
            if final_res / init_res <= float(rtol):
                converged = True
                break
        return OctreePMGReport(
            converged=converged,
            cycles=len(hist) - 1,
            initial_res=init_res,
            final_res=final_res,
            rel_drop=final_res / init_res,
            res_history=hist,
        )


@dataclass
class DualTimeBDF2Report:
    steps: int
    time_s: float
    inner_iters_total: int
    final_pseudo_res: float
    converged_all: bool
    rejected_attempts: int = 0
    dt_last: float = 0.0
    restarted_after_amr: bool = False


class DualTimeBDF2Solver:
    """Physical BDF1/BDF2 dual-time stepper backed by resident GPU LSRK/RKC2 or CPU p-MG."""

    def __init__(
        self,
        solver: HPAdaptiveACFRSolver,
        *,
        inner_scheme: str = "rk324",
        rkc_stages: int = 6,
        pmg: OctreePMGSolver | None = None,
        on_nonconvergence: str = "reject",
        max_step_rejections: int = 3,
        dt_cut_factor: float = 0.5,
    ) -> None:
        if solver.mode != "octree":
            raise ValueError("DualTimeBDF2Solver requires mode='octree'")
        if solver.n_elem <= 0:
            raise ValueError("Empty octree mesh (n_elem == 0) cannot initialize DualTimeBDF2Solver")
        if str(on_nonconvergence) not in ("reject", "warn"):
            raise ValueError(f"on_nonconvergence must be 'reject' or 'warn', got {on_nonconvergence!r}")
        self.solver = solver
        self.inner_scheme = str(inner_scheme).strip().lower()
        self.rkc_stages = int(rkc_stages)
        self.pmg = pmg
        self.on_nonconvergence = str(on_nonconvergence)
        self.max_step_rejections = max(0, int(max_step_rejections))
        self.dt_cut_factor = float(dt_cut_factor)
        solver.sync_cuda_to_host()
        self.history: list[list[np.ndarray]] = []
        self.phys_time_s = 0.0
        self._built_topology_version: int = int(solver.topology_version)
        self.restarted_after_amr: bool = False
        self.rejected_attempts: int = 0

    def _run_inner_attempt(
        self,
        dt_p: float,
        cur_snapshot: list[np.ndarray],
        cand_history: list[list[np.ndarray]],
        *,
        max_inner: int,
        rtol: float,
        bdf_order: int,
    ) -> tuple[bool, int, float]:
        ord_eff = min(int(bdf_order), len(cand_history))
        coeffs = compat.dual_time_pmg.BDF_COEFFS[ord_eff]
        inv_dt = 1.0 / dt_p
        inv_dt_b0 = coeffs[0] * inv_dt

        src_states: list[np.ndarray] = []
        for e in range(self.solver.n_elem):
            s_e = np.zeros_like(cur_snapshot[e])
            for k in range(1, ord_eff + 1):
                s_e[1:] -= (coeffs[k] * inv_dt) * cand_history[k - 1][e][1:]
            src_states.append(s_e)

        use_cuda = str(self.solver.cfg.backend).lower() == "cuda"
        if use_cuda and self.pmg is None:
            handle = self.solver._ensure_cuda_handle()
            handle.set_bdf_source(inv_dt_b0, src_states)
            try:
                r_init_list = handle.eval_rhs(return_host=True)
                init_res = max(
                    math.sqrt(sum(float(np.sum(r * r)) for r in r_init_list) / max(self.solver.total_dofs, 1)),
                    1e-30,
                )
                converged = False
                final_res = init_res
                iters_done = 0
                chunk = 5
                while iters_done < max_inner:
                    n_run = min(chunk, max_inner - iters_done)
                    final_res = handle.step_lsrk_n(
                        n_run, scheme=self.inner_scheme, rkc_stages=self.rkc_stages, sync_to_host=False
                    )
                    self.solver.mark_device_dirty()
                    iters_done += n_run
                    if not math.isfinite(final_res):
                        return False, iters_done, final_res
                    if final_res / init_res <= float(rtol):
                        converged = True
                        break
            finally:
                handle.set_bdf_source(0.0, None)
            self.solver.sync_cuda_to_host()
            return converged, iters_done, final_res

        if self.pmg is not None:
            r0 = self.pmg._eval_with_src(0, self.solver.states, src_list=src_states, bdf_inv_dt_b0=inv_dt_b0)
            init_res = max(math.sqrt(sum(float(np.sum(r * r)) for r in r0) / max(self.solver.total_dofs, 1)), 1e-30)
            converged = False
            final_res = init_res
            iters_done = 0
            while iters_done < max_inner:
                final_res = self.pmg.v_cycle(src_list=src_states, bdf_inv_dt_b0=inv_dt_b0)
                iters_done += 1
                if final_res / init_res <= float(rtol):
                    converged = True
                    break
            return converged, iters_done, final_res

        def _dual_rhs(states_in: list[np.ndarray]) -> list[np.ndarray]:
            rs = self.solver._eval_rhs_octree(states_in)
            out = []
            for e, r in enumerate(rs):
                rc = r.copy()
                rc[1:] -= inv_dt_b0 * states_in[e][1:]
                rc += src_states[e]
                out.append(rc)
            return out

        r0 = _dual_rhs(self.solver.states)
        init_res = max(math.sqrt(sum(float(np.sum(r * r)) for r in r0) / max(self.solver.total_dofs, 1)), 1e-30)
        converged = False
        final_res = init_res
        dts = self.solver._elem_dt_array() if self.solver.cfg.local_timestep else np.full(self.solver.n_elem, self.solver.estimate_dt())
        iters_done = 0
        while iters_done < max_inner:
            if self.inner_scheme in ("rkc2", "rkc"):
                final_res = rkc2_step_octree(self.solver, dts, s=self.rkc_stages, rhs_fn=_dual_rhs)
            else:
                final_res = rk324_step_octree(self.solver, dts, rhs_fn=_dual_rhs)
            iters_done += 1
            if final_res / init_res <= float(rtol):
                converged = True
                break
        return converged, iters_done, final_res

    def step_physical(
        self,
        dt_phys: float,
        *,
        max_inner: int = 80,
        rtol: float = 1e-5,
        bdf_order: int = 2,
        on_nonconvergence: str | None = None,
    ) -> tuple[bool, int, float]:
        dt_p = float(dt_phys)
        if not (math.isfinite(dt_p) and dt_p > 0.0):
            raise ValueError(f"dt_phys must be finite and positive, got {dt_p}")
        policy = self.on_nonconvergence if on_nonconvergence is None else str(on_nonconvergence)
        if policy not in ("reject", "warn"):
            raise ValueError(f"on_nonconvergence must be 'reject' or 'warn', got {policy!r}")

        self.solver.sync_cuda_to_host()
        if self._built_topology_version != int(self.solver.topology_version):
            # Mesh changed (h/p-AMR): invalidate old history and restart cleanly with BDF1
            self.history = []
            self._built_topology_version = int(self.solver.topology_version)
            self.restarted_after_amr = True

        u_backup = [u.copy() for u in self.solver.states]
        hist_backup = [[u.copy() for u in snap] for snap in self.history]
        cand_history = [u_backup] + self.history[:2]

        dt_try = dt_p
        total_iters = 0
        final_res = float("nan")
        n_attempts = 1 + (self.max_step_rejections if policy == "reject" else 0)
        use_cuda = str(self.solver.cfg.backend).lower() == "cuda"

        for attempt in range(n_attempts):
            try:
                conv, iters_done, final_res = self._run_inner_attempt(
                    dt_try, u_backup, cand_history, max_inner=max_inner, rtol=rtol, bdf_order=bdf_order
                )
            except ValueError:
                conv = False
                iters_done = 0
                final_res = float("inf")
            total_iters += iters_done
            finite_ok = all(np.all(np.isfinite(u)) for u in self.solver.states) and math.isfinite(final_res)
            if conv and finite_ok:
                self.history = cand_history
                self.phys_time_s += dt_try
                return True, total_iters, final_res

            # Reject candidate state & restore backup before retry or abort
            self.solver.states = [u.copy() for u in u_backup]
            self.solver.mark_host_dirty()
            if use_cuda and self.pmg is None:
                self.solver.sync_host_to_cuda(force=True)
            if policy == "reject":
                self.rejected_attempts += 1
                if attempt + 1 < n_attempts:
                    dt_try *= self.dt_cut_factor
                    continue
                self.history = hist_backup
                return False, total_iters, final_res

        if policy == "warn":
            import warnings

            warnings.warn(
                f"DualTimeBDF2Solver inner solve did not converge within {max_inner} iters (res={final_res:.3e})",
                RuntimeWarning,
                stacklevel=2,
            )
            self.history = cand_history
            self.phys_time_s += dt_try
        return False, total_iters, final_res

    def advance(
        self,
        n_steps: int,
        dt_phys: float,
        *,
        max_inner: int = 80,
        rtol: float = 1e-5,
        bdf_order: int = 2,
        on_nonconvergence: str | None = None,
    ) -> DualTimeBDF2Report:
        total_inner = 0
        conv_all = True
        last_res = 0.0
        for _ in range(int(n_steps)):
            conv, iters, last_res = self.step_physical(
                dt_phys,
                max_inner=max_inner,
                rtol=rtol,
                bdf_order=bdf_order,
                on_nonconvergence=on_nonconvergence,
            )
            total_inner += iters
            conv_all = conv_all and conv
        return DualTimeBDF2Report(
            steps=int(n_steps),
            time_s=self.phys_time_s,
            inner_iters_total=total_inner,
            final_pseudo_res=last_res,
            converged_all=conv_all,
            rejected_attempts=self.rejected_attempts,
            dt_last=float(dt_phys),
            restarted_after_amr=self.restarted_after_amr,
        )
