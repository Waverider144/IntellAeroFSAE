"""Low-storage octree time steppers (RK3(2)4 and RKC2(s)) decoupled from PMG/solver cycles."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .. import compat


def _dt_vector_for(solver: Any, dt_vec: np.ndarray | float | None) -> np.ndarray:
    """Validate and broadcast element-wise local or uniform time-step sizes."""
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
    solver: Any,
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
    solver: Any,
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
