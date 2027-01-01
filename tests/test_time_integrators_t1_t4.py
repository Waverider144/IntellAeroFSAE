"""Unit & CUDA parity tests for Phase T1-T4 (LSRK/RKC2/BDF2/p-MG, Bucketed LTS, WAFR, IFT & Revolve)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from fsae_aero import compat
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField


def _cube_surface(cx: float, cy: float, cz: float, hx: float, hy: float, hz: float):
    v = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=float,
    )
    idx = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ]
    )
    return ingest.from_triangles(v[idx], tags="bluff_body", units="m", orient=True)
from fsae_aero.optim import IFTAdjointSolver, RevolveCheckpointer
from fsae_aero.physics import (
    BucketedOctreeLTS,
    DualTimeBDF2Solver,
    HPACFRConfig,
    HPAdaptiveACFRSolver,
    OctreePMGSolver,
    WAFRMassOperator,
    curved_brinkman_weights,
    rk324_step_octree,
    rkc2_step_octree,
)


def _make_octree_case(*, p: int = 3, max_level: int = 2, nu: float = 1e-3, refine: bool = True, backend: str = "native_cpu"):
    surf = _cube_surface(0.5, 0.5, 0.25, 0.14, 0.14, 0.14)
    sdf = SignedDistanceField(surf, eps=0.05)
    cfg = HPACFRConfig(
        p_init=p,
        p_min=3 if str(backend).lower() == "cuda" else min(p, 2),
        p_max=4,
        init_level=1,
        max_level=max_level,
        turb_model="none",
        nu=nu,
        rho=1.2,
        zeta=16.0,
        u_ref=2.0,
        ref_area=0.1,
        inlet_vel=(2.0, 0.0, 0.0),
        bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
        domain_origin=(0.0, 0.0, 0.0),
        domain_size=(1.0, 1.0, 1.0),
        local_timestep=True,
        cfl=0.18,
        backend=backend,
    )
    slv = HPAdaptiveACFRSolver(cfg, mode="octree")
    if refine:
        slv.refine_near_surface(sdf, target_level=max_level, band_factor=1.5, attach=True)
    slv.set_initial_condition(
        lambda x, y, z: np.stack(
            [
                0.02 * np.sin(2.0 * np.pi * x),
                2.0 + 0.08 * np.cos(2.0 * np.pi * y),
                0.03 * np.sin(2.0 * np.pi * z),
                -0.02 * np.cos(2.0 * np.pi * x),
            ],
            axis=0,
        )
    )
    return slv


def test_t1_rkc2_viscous_stability_and_bdf2_pmg():
    """Verify RKC2(s=6) stabilizes large viscous dt where SSP-RK3 blows up, plus FAS p-MG & BDF2."""
    # High-viscosity diffusion test: SSP-RK3 blows up at 12x conservative dt; RKC2(s=6) stays stable
    slv_rk3 = _make_octree_case(p=2, max_level=1, nu=0.35, refine=False)
    dt_visc_base = float(np.min(slv_rk3._elem_dt_array(cfl=0.22)))
    dt_big = 12.0 * dt_visc_base

    slv_rkc = _make_octree_case(p=2, max_level=1, nu=0.35, refine=False)
    with pytest.raises(ValueError):
        for _ in range(15):
            slv_rk3.step(dt=dt_big)

    r_prev = rkc2_step_octree(slv_rkc, dt_big, s=6)
    for _ in range(4):
        r_prev = rkc2_step_octree(slv_rkc, dt_big, s=6)
    assert math.isfinite(r_prev) and r_prev < 100.0

    # FAS p-MG (p=3 -> 2 -> 1) steadily reduces steady residual
    slv_pmg = _make_octree_case(p=3, max_level=1, nu=5e-2, refine=False)
    pmg = OctreePMGSolver(slv_pmg, p_coarse_min=1, smoother="rk324", pre_smooth=2, post_smooth=2, coarse_smooth=3)
    rep = pmg.solve_steady(max_cycles=6, rtol=1e-4)
    assert rep.final_res < 0.25 * rep.initial_res

    # DualTimeBDF2 solver smoke check (fixed pseudo-iter budget via on_nonconvergence="warn"; strict reject tested separately)
    slv_bdf = _make_octree_case(p=2, max_level=1, nu=1e-2, refine=False)
    dts = DualTimeBDF2Solver(slv_bdf, inner_scheme="rkc2", rkc_stages=4, on_nonconvergence="warn")
    bdf_rep = dts.advance(3, dt_phys=0.05, max_inner=20, rtol=1e-3, bdf_order=2)
    assert bdf_rep.steps == 3 and math.isfinite(bdf_rep.final_pseudo_res)
    assert bdf_rep.final_pseudo_res < 1.0


def test_t1_cuda_rk324_rkc2_bdf2_parity():
    """Verify CPU f64 vs GPU f32 parity for RK3(2)4, RKC2(s=4), and BDF2 source mode."""
    ext = compat.extension()
    if not ext.fsae_cuda_enabled() or not ext.fsae_octree_fr_cuda_available():
        pytest.skip("Octree FR CUDA extension not built")

    cpu_324 = _make_octree_case(p=3, max_level=2, nu=1e-3, refine=True, backend="native_cpu")
    gpu_324 = _make_octree_case(p=3, max_level=2, nu=1e-3, refine=True, backend="cuda")
    cpu_324.step_lsrk_n(5, scheme="rk324")
    gpu_324.step_lsrk_n(5, scheme="rk324")
    gpu_324.sync_cuda_to_host()
    scale = max(max(float(np.max(np.abs(s))) for s in cpu_324.states), 1.0)
    err_324 = max(float(np.max(np.abs(a - b))) for a, b in zip(cpu_324.states, gpu_324.states)) / scale
    assert err_324 < 1e-4

    cpu_rkc = _make_octree_case(p=3, max_level=2, nu=1e-3, refine=True, backend="native_cpu")
    gpu_rkc = _make_octree_case(p=3, max_level=2, nu=1e-3, refine=True, backend="cuda")
    cpu_rkc.step_lsrk_n(3, scheme="rkc2", rkc_stages=4)
    gpu_rkc.step_lsrk_n(3, scheme="rkc2", rkc_stages=4)
    gpu_rkc.sync_cuda_to_host()
    err_rkc = max(float(np.max(np.abs(a - b))) for a, b in zip(cpu_rkc.states, gpu_rkc.states)) / scale
    assert err_rkc < 1e-4

    # DualTimeBDF2 GPU parity
    cpu_bdf = _make_octree_case(p=3, max_level=2, nu=1e-3, refine=True, backend="native_cpu")
    gpu_bdf = _make_octree_case(p=3, max_level=2, nu=1e-3, refine=True, backend="cuda")
    DualTimeBDF2Solver(cpu_bdf, inner_scheme="rk324", on_nonconvergence="warn").advance(2, dt_phys=0.02, max_inner=10, rtol=1e-3)
    DualTimeBDF2Solver(gpu_bdf, inner_scheme="rk324", on_nonconvergence="warn").advance(2, dt_phys=0.02, max_inner=10, rtol=1e-3)
    err_bdf = max(float(np.max(np.abs(a - b))) for a, b in zip(cpu_bdf.states, gpu_bdf.states)) / scale
    assert err_bdf < 1e-4


def test_t2_bucketed_lts_freestream_conservation_and_speedup():
    """Verify multi-bucket LTS preserves freestream (<1e-13), exact conservation (<1e-12), and saves work."""
    surf = _cube_surface(0.5, 0.5, 0.5, 0.025, 0.025, 0.025)
    sdf = SignedDistanceField(surf, eps=0.02)

    # 1. Freestream preservation across L2..L5 octree buckets (all periodic faces balanced/matched)
    cfg = HPACFRConfig(
        p_init=2, p_min=2, p_max=4, init_level=2, max_level=5, turb_model="none",
        nu=1e-4, zeta=8.0, u_ref=1.5, bc_types=("periodic",) * 6,
        domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0),
        local_timestep=True, cfl=0.16, backend="native_cpu",
    )
    slv_fs = HPAdaptiveACFRSolver(cfg, mode="octree")
    slv_fs.refine_near_surface(sdf, target_level=5, band_factor=0.6, attach=False)
    slv_fs.set_initial_condition(
        lambda x, y, z: np.stack(
            [np.full_like(x, 0.3), np.full_like(x, 1.5), np.full_like(x, -0.4), np.full_like(x, 0.2)], axis=0
        )
    )
    lts_fs = BucketedOctreeLTS(slv_fs, order=2, max_buckets=6)
    assert lts_fs.n_buckets >= 3
    q0_fs = lts_fs.total_conserved()
    lts_fs.step_macro(2)
    for st in slv_fs.states:
        assert float(np.max(np.abs(st[0] - 0.3))) < 1e-13
        assert float(np.max(np.abs(st[1] - 1.5))) < 1e-13
    assert float(np.max(np.abs(lts_fs.total_conserved() - q0_fs))) < 1e-12

    # 2. Non-constant perturbation with mixed p=2/3 & 2:1 h-mortar: exact discrete conservation + >= 1.8x savings
    slv = HPAdaptiveACFRSolver(cfg, mode="octree")
    slv.refine_near_surface(sdf, target_level=5, band_factor=0.6, attach=False)
    # Bump p=3 on a few coarse elements for heterogeneous p+h mortar coverage
    new_ords = slv.orders.copy()
    new_ords[:3] = 3
    slv = HPAdaptiveACFRSolver(cfg, mode="octree", octants=slv.octants, orders=new_ords, balance_octants=False)
    slv.set_initial_condition(
        lambda x, y, z: np.stack(
            [
                0.2 + 0.05 * np.exp(-20.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2)),
                1.5 + 0.1 * np.sin(2.0 * np.pi * x),
                0.08 * np.cos(2.0 * np.pi * y),
                -0.05 * np.sin(2.0 * np.pi * z),
            ],
            axis=0,
        )
    )
    for ord_lts in (2, 3):
        slv_c = HPAdaptiveACFRSolver(cfg, mode="octree", octants=slv.octants, orders=slv.orders, balance_octants=False)
        slv_c.states = [s.copy() for s in slv.states]
        lts = BucketedOctreeLTS(slv_c, order=ord_lts, max_buckets=6)
        q0 = lts.total_conserved()
        st = lts.step_macro(2)
        q1 = lts.total_conserved()
        rel_cons = float(np.max(np.abs(q1 - q0))) / max(float(np.max(np.abs(q0))), 1.0)
        assert rel_cons < 1e-12
        assert st.algorithmic_speedup >= 1.8

    # 3. GPU subset RHS parity vs full eval_rhs (if CUDA built)
    ext = compat.extension()
    if ext.fsae_cuda_enabled() and ext.fsae_octree_fr_cuda_available():
        gpu_slv = _make_octree_case(p=3, max_level=3, nu=1e-4, refine=True, backend="cuda")
        lts_g = BucketedOctreeLTS(gpu_slv, order=2, max_buckets=6)
        h = gpu_slv._ensure_cuda_handle()
        full_rhs = h.eval_rhs(return_host=True)
        e_eval, n_wr, c_ids, b_ids, m_ids = lts_g.gpu_subset_meta[0]
        sub_rhs = h.eval_rhs_subset(e_eval, n_wr, c_ids, b_ids, m_ids, return_host=True)
        act0 = lts_g.bucket_elems[0]
        scale_r = max(max(float(np.max(np.abs(full_rhs[int(e)]))) for e in act0), 1.0)
        err_sub = max(float(np.max(np.abs(full_rhs[int(e)] - sub_rhs[int(e)]))) for e in act0) / scale_r
        assert err_sub < 1e-4


def test_t3_wafr_accuracy_spd_vjp_and_cuda():
    """Verify WAFR matrix-free apply, SPD at high Brinkman contrast, exact VJP vs FD, and CUDA parity."""
    rng = np.random.default_rng(42)
    op = WAFRMassOperator(order=3, node_type="gauss", vcjh_scheme="dg")
    assert op.vram_savings_ratio() == 64.0

    # 1. Accuracy vs exact dense weighted mass inverse M_w^{-1} on smooth weight w(xi)
    ne = 4
    m = op.m
    x1d = op.nodes_1d
    xg, yg, zg = np.meshgrid(x1d, x1d, x1d, indexing="ij")
    J_q = np.stack([1.2 + 0.15 * np.sin(np.pi * xg) * np.cos(np.pi * yg) for _ in range(ne)], axis=0)
    sigma_q = np.zeros_like(J_q)
    sigma_q[0] = 500.0 * (xg > 0.0)
    sigma_q[1] = 1e4 * (yg > 0.0)
    w_q = curved_brinkman_weights(J_q, sigma_q, dt=0.01)
    inv_w = 1.0 / w_q

    r = rng.standard_normal((ne, m, m, m))
    y_wafr = op.apply(r, inv_w)

    # Exact dense M_w^{-1} reference on element 0 (with smooth weight w_smooth)
    w3 = op.q_w_1d[:, None, None] * op.q_w_1d[None, :, None] * op.q_w_1d[None, None, :]
    M_ref_3d = np.kron(np.kron(op.M_1d, op.M_1d), op.M_1d)
    w_smooth = 1.2 + 0.15 * np.sin(np.pi * xg) * np.cos(np.pi * yg)
    M_w_exact = np.diag((w3 * w_smooth).ravel())
    y_exact = np.linalg.solve(M_w_exact, r[0].ravel()).reshape(m, m, m)
    y_wafr_s = op.apply(r[0], 1.0 / w_smooth)
    assert float(np.max(np.abs(y_wafr_s - y_exact))) / float(np.max(np.abs(y_exact))) < 2e-3

    # SPD check for WAFR inverse under 10^4x Brinkman weight jump
    n_dof = m ** 3
    A_dense = np.empty((n_dof, n_dof), dtype=np.float64)
    for j in range(n_dof):
        ej = np.zeros(n_dof)
        ej[j] = 1.0
        A_dense[:, j] = op.apply(ej.reshape(m, m, m), inv_w[1]).ravel()
    assert float(np.max(np.abs(A_dense - A_dense.T))) < 1e-12
    eigs = np.linalg.eigvalsh(A_dense)
    assert float(np.min(eigs)) > 0.0

    # 2. Analytical VJP vs central finite difference wrt (r, w_q)
    y_bar = rng.standard_normal((ne, m, m, m))
    r_bar, w_bar = op.vjp(r, inv_w, y_bar)

    v_r = rng.standard_normal(r.shape)
    v_w = rng.standard_normal(w_q.shape)
    eps = 1e-6
    y_rp = op.apply(r + eps * v_r, inv_w)
    y_rm = op.apply(r - eps * v_r, inv_w)
    fd_r = float(np.sum(y_bar * (y_rp - y_rm) / (2.0 * eps)))
    an_r = float(np.sum(r_bar * v_r))
    assert abs(an_r - fd_r) / max(abs(fd_r), 1.0) < 1e-8

    y_wp = op.apply(r, 1.0 / (w_q + eps * v_w))
    y_wm = op.apply(r, 1.0 / (w_q - eps * v_w))
    fd_w = float(np.sum(y_bar * (y_wp - y_wm) / (2.0 * eps)))
    an_w = float(np.sum(w_bar * v_w))
    assert abs(an_w - fd_w) / max(abs(fd_w), 1e-3) < 1e-8

    # 3. GPU p=3 & p=4 parity & p<3 rejection
    ext = compat.extension()
    if ext.fsae_cuda_enabled() and ext.fsae_octree_fr_cuda_available():
        with pytest.raises(ValueError):
            WAFRMassOperator(order=2).apply(np.ones((1, 3, 3, 3)), np.ones((1, 3, 3, 3)), backend="cuda")
        for p_ord in (3, 4):
            opp = WAFRMassOperator(order=p_ord, node_type="gauss")
            mp = opp.m
            rr = rng.standard_normal((6, mp, mp, mp))
            iw = rng.uniform(0.5, 2.0, size=(6, mp, mp, mp))
            yb = rng.standard_normal((6, mp, mp, mp))
            yc = opp.apply(rr, iw, backend="cpu")
            yg = opp.apply(rr, iw, backend="cuda")
            assert float(np.max(np.abs(yc - yg))) / float(np.max(np.abs(yc))) < 1e-5
            rc_b, wc_b = opp.vjp(rr, iw, yb, backend="cpu")
            rg_b, wg_b = opp.vjp(rr, iw, yb, backend="cuda")
            assert float(np.max(np.abs(rc_b - rg_b))) / float(np.max(np.abs(rc_b))) < 1e-5
            assert float(np.max(np.abs(wc_b - wg_b))) / max(float(np.max(np.abs(wc_b))), 1.0) < 1e-5


def test_t4_ift_adjoint_zero_vram_and_revolve_checkpointing():
    """Verify IFT adjoint matches FD with 0 stored states, and Revolve matches full tape under strict slot cap."""
    # 1. Nonlinear steady fixed-point system R(u, theta) = A(theta) u + 0.1 u^3 - b(theta) = 0
    n = 12
    A0 = np.diag(np.full(n, 4.0)) - 0.8 * np.eye(n, k=1) - 0.5 * np.eye(n, k=-1)
    theta = np.array([1.2, -0.7, 0.4], dtype=np.float64)

    def _residual(u: np.ndarray, th: np.ndarray) -> np.ndarray:
        M = A0 + th[0] * np.eye(n)
        b = np.sin(np.arange(1, n + 1) * 0.3) * th[1] + th[2]
        return M @ u + 0.12 * (u ** 3) - b

    # Newton solve u* to R(u*, theta) = 0
    def _solve_steady(th: np.ndarray) -> np.ndarray:
        u = np.zeros(n)
        for _ in range(25):
            r = _residual(u, th)
            J = A0 + th[0] * np.eye(n) + np.diag(0.36 * (u ** 2))
            u = u - np.linalg.solve(J, r)
            if np.linalg.norm(r) < 1e-13:
                break
        return u

    def _obj(u: np.ndarray, th: np.ndarray) -> float:
        return 0.5 * float(np.sum((u - 0.25) ** 2)) + 0.3 * float(np.sum(th ** 2))

    u_star = _solve_steady(theta)
    ift = IFTAdjointSolver(rtol=1e-10, atol=1e-13)
    res = ift.solve(u_star, theta, residual_fn=_residual, objective_fn=_obj)
    assert res.converged and res.stored_trajectory_states == 0

    fd_grad = np.zeros_like(theta)
    eps = 1e-6
    for j in range(len(theta)):
        tp, tm = theta.copy(), theta.copy()
        tp[j] += eps
        tm[j] -= eps
        fd_grad[j] = (_obj(_solve_steady(tp), tp) - _obj(_solve_steady(tm), tm)) / (2.0 * eps)
    assert float(np.max(np.abs(res.grad_theta - fd_grad))) / float(np.linalg.norm(fd_grad)) < 1e-6

    # 2. Revolve binomial checkpointing vs exact full-tape backpropagation for N_t=40, c=4
    n_steps = 40
    c_slots = 4
    n_state = 6
    rng = np.random.default_rng(9)
    W_step = 0.05 * rng.standard_normal((n_state, n_state)) + 0.9 * np.eye(n_state)
    th_t = np.array([0.8, -0.3, 0.25], dtype=np.float64)
    u_init = rng.standard_normal(n_state)
    targets = np.linspace(-0.5, 0.5, n_state)

    def _step_fn(u: np.ndarray, th: np.ndarray, k: int) -> np.ndarray:
        drive = np.cos(0.1 * (k + 1) + np.arange(n_state)) * th[0] + th[1] * np.sin(u)
        return np.tanh(W_step @ u + drive) + 0.1 * th[2] * u

    def _vjp_step_fn(u: np.ndarray, th: np.ndarray, k: int, u_bar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = W_step @ u + np.cos(0.1 * (k + 1) + np.arange(n_state)) * th[0] + th[1] * np.sin(u)
        sech2 = 1.0 - np.tanh(z) ** 2
        z_bar = u_bar * sech2
        g_u = W_step.T @ z_bar + z_bar * (th[1] * np.cos(u)) + 0.1 * th[2] * u_bar
        g_th = np.array(
            [
                float(np.dot(z_bar, np.cos(0.1 * (k + 1) + np.arange(n_state)))),
                float(np.dot(z_bar, np.sin(u))),
                float(0.1 * np.dot(u_bar, u)),
            ]
        )
        return g_u, g_th

    def _loss_grad(u_end: np.ndarray, th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g_u = u_end - targets
        g_th = np.array([0.0, 0.2 * th[1], 0.0])
        return g_u, g_th

    # Full tape reference
    traj = [u_init.copy()]
    cur = u_init.copy()
    for k in range(n_steps):
        cur = _step_fn(cur, th_t, k)
        traj.append(cur.copy())
    ub_ref, gth_ref = _loss_grad(traj[-1], th_t)
    gth_ref = gth_ref.copy()
    for k in range(n_steps - 1, -1, -1):
        ub_ref, dg = _vjp_step_fn(traj[k], th_t, k, ub_ref)
        gth_ref += dg

    rev = RevolveCheckpointer(n_checkpoints=c_slots)
    u_fin, ub_rev, gth_rev, rev_stats = rev.run_adjoint(
        u_init, th_t, n_steps, step_fn=_step_fn, vjp_step_fn=_vjp_step_fn, loss_grad_fn=_loss_grad
    )
    assert rev_stats.peak_checkpoints <= c_slots
    assert rev_stats.vjp_evals == n_steps
    assert float(np.max(np.abs(u_fin - traj[-1]))) < 1e-13
    assert float(np.max(np.abs(ub_rev - ub_ref))) < 1e-12
    assert float(np.max(np.abs(gth_rev - gth_ref))) < 1e-12


def test_t2_lts_dynamic_rebucketing_periodic_flow_and_hysteresis():
    """Verify synchronized LTS rebucketing: periodic, flow-change trigger, hysteresis, and topology reuse."""
    surf = _cube_surface(0.5, 0.5, 0.5, 0.025, 0.025, 0.025)
    sdf = SignedDistanceField(surf, eps=0.02)
    cfg = HPACFRConfig(
        p_init=2, p_min=2, p_max=4, init_level=2, max_level=5, turb_model="none",
        nu=1e-4, zeta=8.0, u_ref=1.5, bc_types=("periodic",) * 6,
        domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0),
        local_timestep=True, cfl=0.16, backend="native_cpu",
    )

    def _smooth_ic(x, y, z):
        return np.stack(
            [
                0.2 + 0.04 * np.exp(-18.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2)),
                1.5 + 0.1 * np.sin(2.0 * np.pi * x),
                0.08 * np.cos(2.0 * np.pi * y),
                -0.05 * np.sin(2.0 * np.pi * z),
            ],
            axis=0,
        )

    # 1. Periodic re-bucketing every 2 macro steps: reuses static adjacency (topology_rebuilds == 1)
    slv_p = HPAdaptiveACFRSolver(cfg, mode="octree")
    slv_p.refine_near_surface(sdf, target_level=5, band_factor=0.6, attach=False)
    slv_p.set_initial_condition(_smooth_ic)
    lts_p = BucketedOctreeLTS(slv_p, order=2, max_buckets=6, rebucket_interval=2)
    q0_p = lts_p.total_conserved()
    st_p = lts_p.step_macro(5)
    q1_p = lts_p.total_conserved()
    assert st_p.rebucket_count == 2
    assert st_p.last_rebucket_reason == "periodic"
    assert st_p.topology_rebuilds == 1
    assert float(np.max(np.abs(q1_p - q0_p))) / max(float(np.max(np.abs(q0_p))), 1.0) < 1e-12

    # 2. Flow-change threshold triggering (local velocity spike -> cfl_shrink, zero topology rebuild)
    slv_f = HPAdaptiveACFRSolver(cfg, mode="octree")
    slv_f.refine_near_surface(sdf, target_level=5, band_factor=0.6, attach=False)
    slv_f.set_initial_condition(_smooth_ic)
    lts_f = BucketedOctreeLTS(slv_f, order=2, max_buckets=6, flow_aware=True, auto_rebucket=True)
    dt_min_before = lts_f.dt_min
    # Step once cleanly under baseline smooth flow
    lts_f.step_macro(1)
    # Inject a strong local velocity spike into the finest element so assigned dt exceeds shrink_tol
    fine_e = int(lts_f.bucket_elems[0][0])
    slv_f.states[fine_e][1] += 18.0
    needed, reason = lts_f.should_rebucket()
    assert needed and reason == "cfl_shrink"
    q0_f = lts_f.total_conserved()
    st_f = lts_f.step_macro(1)
    q1_f = lts_f.total_conserved()
    assert st_f.rebucket_count >= 1
    assert lts_f.dt_min < dt_min_before * 0.5
    assert st_f.topology_rebuilds == 1
    assert float(np.max(np.abs(q1_f - q0_f))) / max(float(np.max(np.abs(q0_f))), 1.0) < 1e-12

    # 3. Asymmetric hysteresis deadband: small upward dt growth stays in current bucket; downward demotes immediately
    lts_h = BucketedOctreeLTS(slv_p, order=2, max_buckets=6, hysteresis_up=1.30)
    dts_base = slv_p._elem_dt_array(lts_h.cfl, flow_aware=False)
    dt0_h = lts_h.dt_min
    # Pin one anchor element at dt0_h so dt_min is unchanged, bump all others to 2.15*dt0_h (< 1.30 * 2.0 * dt0_h)
    dts_slight_up = dts_base.copy()
    dts_slight_up[lts_h.elem_bucket == 0] = 2.15 * dt0_h
    dts_slight_up[int(lts_h.bucket_elems[0][0])] = dt0_h
    _, b_hyst_up = lts_h._compute_buckets(dts_slight_up, use_hysteresis=True)
    _, b_raw_up = lts_h._compute_buckets(dts_slight_up, use_hysteresis=False)
    assert np.all(b_hyst_up[lts_h.elem_bucket == 0] == 0)
    assert np.any(b_raw_up[lts_h.elem_bucket == 0] >= 1)
    # Contraction below current bucket threshold demotes immediately even with hysteresis enabled
    coarsest_b = lts_h.max_b
    dts_drop = dts_base.copy()
    dts_drop[lts_h.elem_bucket == coarsest_b] = dt0_h * 0.9
    _, b_hyst_down = lts_h._compute_buckets(dts_drop, use_hysteresis=True)
    assert np.all(b_hyst_down[lts_h.elem_bucket == coarsest_b] == 0)

    # 4. Explicit topology-change rebucketing after p-adaptation & rebuild_topology() increments topology_rebuilds
    for e_idx in range(4):
        slv_p.states[e_idx] = compat.amr_transfer.transfer_p_order_conservative(
            slv_p.states[e_idx], p_dst=3, node_type=slv_p.cfg.node_type
        )
        slv_p.orders[e_idx] = 3
    slv_p.rebuild_topology()
    needed_t, reason_t = lts_p.should_rebucket()
    assert needed_t and reason_t == "topology_changed"
    assert lts_p.rebucket(force=False)
    assert lts_p.stats().topology_rebuilds == 2
    assert lts_p.stats().last_rebucket_reason == "topology_changed"
    q0_t = lts_p.total_conserved()
    lts_p.step_macro(1)
    q1_t = lts_p.total_conserved()
    assert float(np.max(np.abs(q1_t - q0_t))) / max(float(np.max(np.abs(q0_t))), 1.0) < 1e-12
