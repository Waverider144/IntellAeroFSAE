"""Phase T4: Zero-trajectory-VRAM IFT steady/dual-time adjoint and Revolve binomial checkpointing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np


def _gmres_f64(
    matvec: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    *,
    x0: np.ndarray | None = None,
    rtol: float = 1e-7,
    atol: float = 1e-12,
    restart: int = 30,
    max_iter: int = 200,
) -> tuple[np.ndarray, bool, int, float]:
    """Matrix-free restarted GMRES with float64 Arnoldi orthogonalization."""
    b_vec = np.asarray(b, dtype=np.float64).ravel()
    n = b_vec.size
    x = np.zeros(n, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).ravel().copy()
    b_norm = float(np.linalg.norm(b_vec))
    tol = max(float(atol), float(rtol) * b_norm)

    r0 = b_vec - np.asarray(matvec(x), dtype=np.float64).ravel()
    beta = float(np.linalg.norm(r0))
    if beta <= tol:
        return x, True, 0, beta

    m = min(max(int(restart), 1), n)
    iters = 0
    converged = False
    while iters < max_iter and not converged:
        V = np.zeros((m + 1, n), dtype=np.float64)
        H = np.zeros((m + 1, m), dtype=np.float64)
        cs = np.zeros(m, dtype=np.float64)
        sn = np.zeros(m, dtype=np.float64)
        g = np.zeros(m + 1, dtype=np.float64)
        V[0] = r0 / max(beta, 1e-30)
        g[0] = beta

        k_last = 0
        for k in range(m):
            if iters >= max_iter:
                break
            w = np.asarray(matvec(V[k]), dtype=np.float64).ravel()
            iters += 1
            for pass_i in range(2):  # iterated modified Gram-Schmidt in FP64
                for j in range(k + 1):
                    hij = float(np.dot(V[j], w))
                    H[j, k] += hij
                    w = w - hij * V[j]
            h_next = float(np.linalg.norm(w))
            H[k + 1, k] = h_next
            if h_next > 1e-30:
                V[k + 1] = w / h_next

            # Apply previous Givens rotations
            for j in range(k):
                temp = cs[j] * H[j, k] + sn[j] * H[j + 1, k]
                H[j + 1, k] = -sn[j] * H[j, k] + cs[j] * H[j + 1, k]
                H[j, k] = temp

            # New Givens rotation
            denom = math.hypot(H[k, k], H[k + 1, k])
            if denom > 1e-30:
                cs[k] = H[k, k] / denom
                sn[k] = H[k + 1, k] / denom
            else:
                cs[k], sn[k] = 1.0, 0.0
            H[k, k] = cs[k] * H[k, k] + sn[k] * H[k + 1, k]
            H[k + 1, k] = 0.0
            g[k + 1] = -sn[k] * g[k]
            g[k] = cs[k] * g[k]
            k_last = k + 1
            beta = abs(g[k + 1])
            if beta <= tol:
                converged = True
                break

        if k_last > 0:
            y = np.linalg.solve(H[:k_last, :k_last], g[:k_last])
            x = x + y @ V[:k_last]
            r0 = b_vec - np.asarray(matvec(x), dtype=np.float64).ravel()
            beta = float(np.linalg.norm(r0))
            if beta <= tol:
                converged = True

    return x, converged, iters, beta


@dataclass
class IFTAdjointResult:
    grad_theta: np.ndarray
    psi: np.ndarray
    converged: bool
    gmres_iters: int
    residual_norm: float
    stored_trajectory_states: int = 0


class IFTAdjointSolver:
    """Implicit Function Theorem / fixed-point discrete adjoint with ZERO trajectory VRAM.

    Solves ``(dR/du)^T psi = -(dJ/du)^T`` directly at the converged state ``u*`` using
    matrix-free FP64 GMRES and returns ``dJ/dtheta = dJ_theta + psi^T dR_theta``.
    """

    def __init__(
        self,
        *,
        rtol: float = 1e-7,
        atol: float = 1e-11,
        restart: int = 30,
        max_iter: int = 200,
        fd_eps: float = 1e-6,
    ) -> None:
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.restart = int(restart)
        self.max_iter = int(max_iter)
        self.fd_eps = float(fd_eps)

    def solve(
        self,
        u_star: np.ndarray,
        theta: np.ndarray,
        *,
        residual_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        objective_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
        vjp_u_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
        vjp_theta_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
        grad_obj_u: np.ndarray | None = None,
        grad_obj_theta: np.ndarray | None = None,
    ) -> IFTAdjointResult:
        u_shape = np.asarray(u_star, dtype=np.float64).shape
        u0 = np.asarray(u_star, dtype=np.float64).ravel()
        th = np.asarray(theta, dtype=np.float64).ravel()
        n_u = u0.size
        n_th = th.size

        if grad_obj_u is None:
            if objective_fn is None:
                raise ValueError("Provide either grad_obj_u or objective_fn")
            g_u = np.zeros(n_u, dtype=np.float64)
            eps = self.fd_eps
            for i in range(n_u):
                up = u0.copy(); um = u0.copy()
                up[i] += eps; um[i] -= eps
                g_u[i] = (float(objective_fn(up.reshape(u_shape), th)) - float(objective_fn(um.reshape(u_shape), th))) / (2.0 * eps)
        else:
            g_u = np.asarray(grad_obj_u, dtype=np.float64).ravel()

        if grad_obj_theta is None:
            if objective_fn is None:
                raise ValueError("Provide either grad_obj_theta or objective_fn")
            g_th = np.zeros(n_th, dtype=np.float64)
            eps = self.fd_eps
            for j in range(n_th):
                tp = th.copy(); tm = th.copy()
                tp[j] += eps; tm[j] -= eps
                g_th[j] = (float(objective_fn(u0.reshape(u_shape), tp)) - float(objective_fn(u0.reshape(u_shape), tm))) / (2.0 * eps)
        else:
            g_th = np.asarray(grad_obj_theta, dtype=np.float64).ravel()

        if vjp_u_fn is not None:
            def _matvec_uT(v: np.ndarray) -> np.ndarray:
                return np.asarray(vjp_u_fn(u0.reshape(u_shape), th, v.reshape(u_shape)), dtype=np.float64).ravel()
        else:
            if residual_fn is None:
                raise ValueError("Provide either vjp_u_fn or residual_fn")
            max_fd_dofs = 2048
            if n_u > max_fd_dofs:
                raise MemoryError(
                    f"Dense FD Jacobian fallback aborted: n_u={n_u} exceeds max_fd_dofs={max_fd_dofs} "
                    f"(would allocate {(n_u * n_u * 8) / (1024**3):.2f} GiB); supply matrix-free vjp_u_fn"
                )
            # Build finite-difference transpose action only for small verification systems
            eps = self.fd_eps
            J_cols = np.empty((n_u, n_u), dtype=np.float64)
            for i in range(n_u):
                up = u0.copy(); um = u0.copy()
                up[i] += eps; um[i] -= eps
                rp = np.asarray(residual_fn(up.reshape(u_shape), th), dtype=np.float64).ravel()
                rm = np.asarray(residual_fn(um.reshape(u_shape), th), dtype=np.float64).ravel()
                J_cols[:, i] = (rp - rm) / (2.0 * eps)
            J_T = J_cols.T
            def _matvec_uT(v: np.ndarray) -> np.ndarray:
                return J_T @ v

        psi_vec, conv, iters, res_norm = _gmres_f64(
            _matvec_uT,
            -g_u,
            rtol=self.rtol,
            atol=self.atol,
            restart=self.restart,
            max_iter=self.max_iter,
        )

        if vjp_theta_fn is not None:
            r_bar_th = np.asarray(vjp_theta_fn(u0.reshape(u_shape), th, psi_vec.reshape(u_shape)), dtype=np.float64).ravel()
        else:
            if residual_fn is None:
                raise ValueError("Provide either vjp_theta_fn or residual_fn")
            r_bar_th = np.zeros(n_th, dtype=np.float64)
            eps = self.fd_eps
            for j in range(n_th):
                tp = th.copy(); tm = th.copy()
                tp[j] += eps; tm[j] -= eps
                rp = np.asarray(residual_fn(u0.reshape(u_shape), tp), dtype=np.float64).ravel()
                rm = np.asarray(residual_fn(u0.reshape(u_shape), tm), dtype=np.float64).ravel()
                r_bar_th[j] = float(np.dot(psi_vec, (rp - rm) / (2.0 * eps)))

        return IFTAdjointResult(
            grad_theta=g_th + r_bar_th,
            psi=psi_vec.reshape(u_shape),
            converged=conv,
            gmres_iters=iters,
            residual_norm=res_norm,
            stored_trajectory_states=0,
        )


def _binomial_cap(c: int, r: int) -> int:
    if c <= 0:
        return 1 if r >= 0 else 0
    return math.comb(int(c) + int(r), int(c))


@dataclass
class RevolveStats:
    n_steps: int
    n_checkpoints: int
    peak_checkpoints: int
    forward_evals: int
    n_recomputes: int
    vjp_evals: int


class RevolveCheckpointer:
    """Griewank & Walther (2000) optimal binomial checkpointing with hard VRAM slot cap ``c``."""

    def __init__(self, n_checkpoints: int) -> None:
        self.n_checkpoints = max(1, int(n_checkpoints))

    @staticmethod
    def min_recomputations(n_steps: int, n_checkpoints: int) -> int:
        if n_steps <= 1:
            return 0
        r = 0
        while _binomial_cap(n_checkpoints, r) < n_steps:
            r += 1
        return r

    def run_adjoint(
        self,
        u0: np.ndarray,
        theta: np.ndarray,
        n_steps: int,
        *,
        step_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
        vjp_step_fn: Callable[[np.ndarray, np.ndarray, int, np.ndarray], tuple[np.ndarray, np.ndarray]],
        loss_grad_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, RevolveStats]:
        """Execute forward + optimal binomial checkpointed reverse pass under hard slot cap ``c``."""
        N = int(n_steps)
        if N < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")

        th = np.asarray(theta, dtype=np.float64)
        u_init = np.asarray(u0, dtype=np.float64).copy()

        # Checkpoints stored as dict[step_index, state_copy], bounded at all times by len <= n_checkpoints
        slots: dict[int, np.ndarray] = {}
        stats = {
            "peak": 0,
            "fwd": 0,
            "vjp": 0,
            "u_final": None,
        }

        def _store(idx: int, state: np.ndarray) -> None:
            if len(slots) >= self.n_checkpoints and idx not in slots:
                raise RuntimeError("Checkpoint cap exceeded")
            slots[idx] = state.copy()
            if len(slots) > stats["peak"]:
                stats["peak"] = len(slots)

        def _step(u_in: np.ndarray, step_idx: int) -> np.ndarray:
            stats["fwd"] += 1
            return np.asarray(step_fn(u_in, th, step_idx), dtype=np.float64)

        def _advance_from(start_idx: int, u_start: np.ndarray, target_idx: int) -> np.ndarray:
            u_cur = u_start
            for k in range(start_idx, target_idx):
                u_cur = _step(u_cur, k)
            return u_cur

        # Track upstream adjoint u_bar & accumulated grad_theta as reverse sweep proceeds backward from N -> 0
        u_bar_holder: list[np.ndarray | None] = [None]
        g_th_acc = np.zeros_like(th, dtype=np.float64)

        def _apply_final_loss_once(u_end: np.ndarray) -> None:
            if u_bar_holder[0] is None:
                stats["u_final"] = u_end.copy()
                u_b, g_th_0 = loss_grad_fn(u_end, th)
                u_bar_holder[0] = np.asarray(u_b, dtype=np.float64).copy()
                g_th_acc[:] += np.asarray(g_th_0, dtype=np.float64)

        def _reverse_segment(start_idx: int, u_start: np.ndarray, length: int, c_avail: int, start_pinned: bool) -> None:
            """Reverse segment [start_idx, start_idx + length] starting with u_start (slot count c_avail free)."""
            nonlocal g_th_acc
            if length == 1:
                u_end = _step(u_start, start_idx)
                if start_idx + 1 == N:
                    _apply_final_loss_once(u_end)
                u_b_new, g_th_step = vjp_step_fn(u_start, th, start_idx, u_bar_holder[0])
                stats["vjp"] += 1
                u_bar_holder[0] = np.asarray(u_b_new, dtype=np.float64).copy()
                g_th_acc[:] += np.asarray(g_th_step, dtype=np.float64)
                return

            if c_avail <= 1:
                # Only start slot (or 0 free extra slots): replay iteratively from start_idx
                if not start_pinned and self.n_checkpoints >= 1:
                    _store(start_idx, u_start)
                u_base = slots[start_idx] if start_idx in slots else u_start
                for k in range(length - 1, -1, -1):
                    u_k = u_base if k == 0 else _advance_from(start_idx, u_base, start_idx + k)
                    if k == length - 1:
                        u_end = _step(u_k, start_idx + k)
                        if start_idx + length == N:
                            _apply_final_loss_once(u_end)
                    u_b_new, g_th_step = vjp_step_fn(u_k, th, start_idx + k, u_bar_holder[0])
                    stats["vjp"] += 1
                    u_bar_holder[0] = np.asarray(u_b_new, dtype=np.float64).copy()
                    g_th_acc[:] += np.asarray(g_th_step, dtype=np.float64)
                if not start_pinned and start_idx in slots:
                    del slots[start_idx]
                return

            # Ensure start state is pinned in a slot if not already pinned
            c_rem = c_avail
            pinned_here = False
            if not start_pinned:
                _store(start_idx, u_start)
                pinned_here = True
                c_rem = c_avail - 1

            # Choose optimal binomial split m for segment of length `length`
            r_opt = self.min_recomputations(length, c_rem + (1 if pinned_here else 0))
            if r_opt <= 1:
                m = max(1, length // 2)
            else:
                m = _binomial_cap(c_rem + (1 if pinned_here else 0), r_opt - 1)
                m = max(1, min(m, length - 1))

            u_mid = _advance_from(start_idx, slots[start_idx], start_idx + m)
            if c_rem >= 1:
                _store(start_idx + m, u_mid)
                _reverse_segment(start_idx + m, slots[start_idx + m], length - m, c_rem - 1, start_pinned=True)
                del slots[start_idx + m]
            else:
                _reverse_segment(start_idx + m, u_mid, length - m, 0, start_pinned=False)

            # Now left segment [start_idx, start_idx + m] has all slots back (start_idx still pinned)
            u_left = slots[start_idx]
            if pinned_here:
                # Re-use/keep slot for left segment until length==1, then release
                _reverse_segment(start_idx, u_left, m, c_avail - 1, start_pinned=True)
                del slots[start_idx]
            else:
                _reverse_segment(start_idx, u_left, m, c_avail, start_pinned=True)

        if self.n_checkpoints >= N:
            # Capacity covers all N step start states directly: zero recomputations needed
            u_cur = u_init
            for k in range(N):
                _store(k, u_cur)
                u_cur = _step(u_cur, k)
            _apply_final_loss_once(u_cur)
            for k in range(N - 1, -1, -1):
                u_b_new, g_th_step = vjp_step_fn(slots[k], th, k, u_bar_holder[0])
                stats["vjp"] += 1
                u_bar_holder[0] = np.asarray(u_b_new, dtype=np.float64).copy()
                g_th_acc[:] += np.asarray(g_th_step, dtype=np.float64)
            u_fin = stats["u_final"] if stats["u_final"] is not None else u_init
            return (
                u_fin,
                u_bar_holder[0],
                g_th_acc,
                RevolveStats(
                    n_steps=N,
                    n_checkpoints=self.n_checkpoints,
                    peak_checkpoints=int(stats["peak"]),
                    forward_evals=int(stats["fwd"]),
                    n_recomputes=0,
                    vjp_evals=int(stats["vjp"]),
                ),
            )

        _reverse_segment(0, u_init, N, self.n_checkpoints, start_pinned=False)
        u_fin = stats["u_final"] if stats["u_final"] is not None else u_init
        rev_stats = RevolveStats(
            n_steps=N,
            n_checkpoints=self.n_checkpoints,
            peak_checkpoints=int(stats["peak"]),
            forward_evals=int(stats["fwd"]),
            n_recomputes=max(0, int(stats["fwd"]) - N),
            vjp_evals=int(stats["vjp"]),
        )
        return u_fin, u_bar_holder[0], g_th_acc, rev_stats


@dataclass
class TimeAveragedLESAdjointResult:
    """Result from VW/Audi-style Time-Averaged LES steady adjoint (Othmer 2014)."""

    converged: bool
    n_avg_steps: int
    mean_nu_t: float
    atc_damping: float
    stored_trajectory_states: int
    grad_theta: np.ndarray | None = None
    grad_phi: np.ndarray | None = None
    grad_vertices: np.ndarray | None = None
    adjoint_states: Any = None


class TimeAveragedLESAdjoint:
    """Approximate Time-Averaged DES/LES Adjoint (Othmer 2014) on top of IFT/FRLinearization.

    Executes ``n_avg_steps`` of unsteady WALE-LES to obtain time-averaged flow ``U_bar`` and
    effective eddy viscosity ``nu_t_bar``, then freezes ``(U_bar, nu_t_bar)`` to solve the
    stabilized steady adjoint system with zero trajectory checkpoint VRAM.
    """

    def __init__(
        self,
        *,
        atc_damping: float = 0.05,
        nu_t_floor: float = 1e-5,
        rtol: float = 1e-6,
        max_iter: int = 150,
    ) -> None:
        if float(atc_damping) < 0.0 or not math.isfinite(atc_damping):
            raise ValueError("atc_damping must be finite and non-negative")
        if float(nu_t_floor) < 0.0 or not math.isfinite(nu_t_floor):
            raise ValueError("nu_t_floor must be finite and non-negative")
        self.atc_damping = float(atc_damping)
        self.nu_t_floor = float(nu_t_floor)
        self.rtol = float(rtol)
        self.max_iter = int(max_iter)

    def solve_octree(
        self,
        solver: Any,
        *,
        n_avg_steps: int = 6,
        force_weights: tuple[float, float, float] | np.ndarray = (1.0, 0.0, 0.0),
        linear_solver: str = "auto",
        vertices: np.ndarray | None = None,
        triangles: np.ndarray | None = None,
    ) -> TimeAveragedLESAdjointResult:
        """Accumulate unsteady WALE-LES mean flow on CPU/CUDA, freeze mean nu_t, and solve steady adjoint."""
        from ..physics.fr_adjoint import FRDiscreteAdjoint, FRLinearization
        from ..physics.hp_ac_fr_solver import _wale_eddy_viscosity_batch

        n_avg = max(1, int(n_avg_steps))
        u_acc = [np.zeros_like(u, dtype=np.float64) for u in solver.states]
        nu_t_samples: list[float] = []

        for _ in range(n_avg):
            solver.step_n(1)
            solver.sync_cuda_to_host()
            for e in range(solver.n_elem):
                u_acc[e] += solver.states[e]
            nu_elem_vals: list[float] = []
            for e in range(solver.n_elem):
                p = int(solver.orders[e])
                line, _, _, _ = solver._ops(p)
                D = line.D
                dx, dy, dz = (float(x) for x in solver._elem_dxyz[e])
                u_vel = solver.states[e][1:4]
                ux = (2.0 / dx) * np.einsum("ia,vajk->vijk", D, u_vel)
                uy = (2.0 / dy) * np.einsum("ja,viak->vijk", D, u_vel)
                uz = (2.0 / dz) * np.einsum("ka,vija->vijk", D, u_vel)
                delta_e = np.array([((dx * dy * dz) ** (1.0 / 3.0)) / float(p + 1)], dtype=np.float64)
                nu_t_e = _wale_eddy_viscosity_batch(
                    ux[None], uy[None], uz[None], delta_e, c_w=0.325, nu_mol=max(float(solver.cfg.nu), 1e-6)
                )[0]
                nu_elem_vals.append(float(np.mean(nu_t_e)))
            nu_t_samples.append(float(np.mean(nu_elem_vals)) if nu_elem_vals else 0.0)

        u_bar = [acc / float(n_avg) for acc in u_acc]
        mean_nu_t = max(float(np.mean(nu_t_samples)) if nu_t_samples else 0.0, self.nu_t_floor)

        saved_states = [u.copy() for u in solver.states]
        saved_nu = float(solver.cfg.nu)
        saved_turb = str(solver.cfg.turb_model)
        try:
            solver.states = [u.copy() for u in u_bar]
            solver.mark_host_dirty()
            solver.cfg.nu = saved_nu + mean_nu_t
            solver.cfg.turb_model = "none"
            lin = FRLinearization(
                solver,
                linear_solver=linear_solver,
                ptc_inv_dtau=self.atc_damping,
            )
            adj = FRDiscreteAdjoint(solver, linear_solver=linear_solver, linearization=lin)
            sg = adj.surface_gradient(list(force_weights), vertices=vertices, triangles=triangles)
        finally:
            solver.cfg.nu = saved_nu
            solver.cfg.turb_model = saved_turb
            solver.states = saved_states
            solver.mark_host_dirty()

        return TimeAveragedLESAdjointResult(
            converged=True,
            n_avg_steps=n_avg,
            mean_nu_t=mean_nu_t,
            atc_damping=self.atc_damping,
            stored_trajectory_states=0,
            grad_phi=sg.get("grad_phi"),
            grad_vertices=sg.get("grad_vertices"),
            adjoint_states=sg.get("adjoint_states"),
        )

    def solve_generic(
        self,
        u_samples: np.ndarray,
        theta: np.ndarray,
        *,
        residual_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        objective_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
        vjp_u_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
        vjp_theta_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
        grad_obj_u: np.ndarray | None = None,
        grad_obj_theta: np.ndarray | None = None,
    ) -> TimeAveragedLESAdjointResult:
        """Average unsteady state samples into ``u_bar`` and solve ATC-damped IFT steady adjoint."""
        samples = np.asarray(u_samples, dtype=np.float64)
        if samples.ndim < 2 or len(samples) == 0:
            raise ValueError("u_samples must have shape (N_t, ...)")
        u_bar = np.mean(samples, axis=0)
        damp = self.atc_damping

        res_damped = (
            (lambda u, th: np.asarray(residual_fn(u, th), dtype=np.float64) - damp * (u - u_bar))
            if (residual_fn is not None and damp > 0.0)
            else residual_fn
        )
        vjp_damped = (
            (lambda u, th, v: np.asarray(vjp_u_fn(u, th, v), dtype=np.float64) - damp * v)
            if (vjp_u_fn is not None and damp > 0.0)
            else vjp_u_fn
        )

        ift = IFTAdjointSolver(rtol=self.rtol, max_iter=self.max_iter)
        r_ift = ift.solve(
            u_bar,
            theta,
            residual_fn=res_damped,
            objective_fn=objective_fn,
            vjp_u_fn=vjp_damped,
            vjp_theta_fn=vjp_theta_fn,
            grad_obj_u=grad_obj_u,
            grad_obj_theta=grad_obj_theta,
        )
        return TimeAveragedLESAdjointResult(
            converged=r_ift.converged,
            n_avg_steps=len(samples),
            mean_nu_t=self.nu_t_floor,
            atc_damping=damp,
            stored_trajectory_states=0,
            grad_theta=r_ift.grad_theta,
            adjoint_states=r_ift.psi,
        )
