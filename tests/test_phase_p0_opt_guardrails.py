"""Phase P0 tests: anti-exploit guardrails, KS constraints, Kenway-Martins sensor & G1 Class-A blend."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from fsae_aero.geometry.ingest import from_triangles
from fsae_aero.optim import (
    FFDCage,
    FSAEAeroStructOptimizer,
    GeometricGuardrailSet,
    KeepOutEnvelopeConstraint,
    TrustRegionStepGuard,
    add_le_te_twist_lock,
    class_a_g1_blend_mask,
    evaluate_curvature_limit,
    evaluate_separation_sensor,
    evaluate_slot_proximity,
    evaluate_thickness_and_le_radius,
    ks_max,
    ks_min,
    preflight_optimization_audit,
    sobolev_smooth_class_a,
)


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
        dtype=np.float64,
    )
    idx = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3),
        (1, 2, 6), (1, 6, 5),
    ]
    tris = np.array([[v[a], v[b], v[c]] for a, b, c in idx], dtype=np.float64)
    return from_triangles(tris, ["keepout"] * len(tris), units="m", ride_height=None, orient=False)


def test_p0_ks_thickness_le_radius_and_slot_proximity_vs_fd() -> None:
    rng = np.random.default_rng(7)
    vals = np.array([-0.2, 0.4, 0.35, 0.1], dtype=np.float64)
    k_val, w_max = ks_max(vals, rho=40.0)
    k_min_v, w_min = ks_min(vals, rho=40.0)
    assert k_val >= np.max(vals)
    assert k_min_v <= np.min(vals)

    eps = 1e-6
    for i in range(len(vals)):
        vp, vm = vals.copy(), vals.copy()
        vp[i] += eps
        vm[i] -= eps
        fd_mx = (ks_max(vp, rho=40.0)[0] - ks_max(vm, rho=40.0)[0]) / (2.0 * eps)
        fd_mn = (ks_min(vp, rho=40.0)[0] - ks_min(vm, rho=40.0)[0]) / (2.0 * eps)
        assert abs(w_max[i] - fd_mx) < 1e-7
        assert abs(w_min[i] - fd_mn) < 1e-7

    # Thickness + 3-point LE radius + 2-element slot proximity exact gradients
    verts = np.array(
        [
            [0.02, 0.0, 0.05],   # 0: upper thickness point
            [0.02, 0.0, 0.03],   # 1: lower thickness point
            [0.01, 0.0, 0.048],  # 2: LE upper
            [0.00, 0.0, 0.040],  # 3: LE tip
            [0.01, 0.0, 0.032],  # 4: LE lower
            [0.10, 0.0, 0.06],   # 5: flap LE
            [0.12, 0.0, 0.075],  # 6: flap mid
        ],
        dtype=np.float64,
    )
    m, g = evaluate_thickness_and_le_radius(
        verts,
        thickness_pairs=[(0, 1)],
        t_min=0.015,
        le_triplets=[(2, 3, 4)],
        r_le_min=0.004,
        rho=50.0,
    )
    m_s, g_s = evaluate_slot_proximity(
        verts, idx_a=[0, 1], idx_b=[5, 6], gap_min=0.02, gap_max=0.12, rho=50.0
    )
    assert m["min_thickness"] > 0.0
    assert m["min_le_radius"] > 0.0
    assert m_s["slot_gap_min"] > 0.0

    direction = rng.standard_normal(verts.shape)
    m_tp, _ = evaluate_thickness_and_le_radius(
        verts + eps * direction, thickness_pairs=[(0, 1)], t_min=0.015, le_triplets=[(2, 3, 4)], r_le_min=0.004, rho=50.0
    )
    m_tm, _ = evaluate_thickness_and_le_radius(
        verts - eps * direction, thickness_pairs=[(0, 1)], t_min=0.015, le_triplets=[(2, 3, 4)], r_le_min=0.004, rho=50.0
    )
    for key in ("min_thickness", "min_le_radius"):
        fd = (m_tp[key] - m_tm[key]) / (2.0 * eps)
        ad = float(np.sum(g[key] * direction))
        assert abs(ad - fd) / max(abs(ad), abs(fd), 1.0) < 1e-6

    m_sp, _ = evaluate_slot_proximity(verts + eps * direction, [0, 1], [5, 6], gap_min=0.02, gap_max=0.12, rho=50.0)
    m_sm, _ = evaluate_slot_proximity(verts - eps * direction, [0, 1], [5, 6], gap_min=0.02, gap_max=0.12, rho=50.0)
    for key in ("slot_gap_min", "slot_gap_max"):
        fd = (m_sp[key] - m_sm[key]) / (2.0 * eps)
        ad = float(np.sum(g_s[key] * direction))
        assert abs(ad - fd) / max(abs(ad), abs(fd), 1.0) < 1e-6

    # Curvature limit check
    xg, yg = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 6), indexing="ij")
    v_flat = np.column_stack([xg.ravel(), yg.ravel(), np.zeros(36)])
    tris = []
    for i in range(5):
        for j in range(5):
            k0 = i * 6 + j
            tris.append((k0, k0 + 6, k0 + 7))
            tris.append((k0, k0 + 7, k0 + 1))
    tri_arr = np.asarray(tris, dtype=int)
    mc_flat, _ = evaluate_curvature_limit(v_flat, tri_arr, max_mean_curvature=2.5)
    assert mc_flat["curvature_max"] > 0.95  # H=0 up to ln(N)/(rho*max_curv) KS offset
    v_spike = v_flat.copy()
    v_spike[14, 2] = 0.25
    mc_spike, _ = evaluate_curvature_limit(v_spike, tri_arr, max_mean_curvature=2.5)
    assert mc_spike["curvature_max"] < 0.0


def test_p0_keepout_sdf_separation_sensor_and_g1_class_a_blend() -> None:
    box = _cube_surface(0.5, 0.0, 0.0, 0.1, 0.1, 0.1)
    ko = KeepOutEnvelopeConstraint(box, clearance_m=0.02, rho=60.0)

    pts_out = np.array([[0.70, 0.0, 0.0], [0.80, 0.0, 0.0]], dtype=np.float64)
    margin_out, grad_out = ko.evaluate(pts_out)
    assert margin_out > 0.0
    assert grad_out[0, 0] > 0.0  # pushing +x moves further outside keep-out box

    pts_in = np.array([[0.52, 0.0, 0.0], [0.70, 0.0, 0.0]], dtype=np.float64)
    margin_in, _ = ko.evaluate(pts_in)
    assert margin_in < 0.0  # intrusion caught

    # Kenway & Martins (2017) separation sensor + gradient vs FD
    u_inf = np.array([1.0, 0.0, 0.0])
    dS = np.full(4, 0.25)
    u_att = np.array([[1.0, 0.1, 0.0]] * 4, dtype=np.float64)
    chi_att, m_att, _ = evaluate_separation_sensor(u_att, u_inf, dS, 1.0, max_frac=0.04)
    assert chi_att < 1e-4 and m_att > 0.9

    u_mix = np.array([[1.0, 0.1, 0.0], [0.9, -0.2, 0.0], [-0.5, 0.05, 0.0], [-0.8, -0.1, 0.0]], dtype=np.float64)
    chi_mix, m_mix, grad_ut = evaluate_separation_sensor(u_mix, u_inf, dS, 1.0, k=10.0, max_frac=0.04)
    assert chi_mix > 0.4 and m_mix < 0.0
    rng = np.random.default_rng(11)
    du = rng.standard_normal(u_mix.shape)
    eps = 1e-6
    _, mp, _ = evaluate_separation_sensor(u_mix + eps * du, u_inf, dS, 1.0, k=10.0, max_frac=0.04)
    _, mm, _ = evaluate_separation_sensor(u_mix - eps * du, u_inf, dS, 1.0, k=10.0, max_frac=0.04)
    assert abs(((mp - mm) / (2.0 * eps)) - float(np.sum(grad_ut * du))) < 1e-7

    # G1 Class-A smooth boundary blend
    xg, yg = np.meshgrid(np.linspace(0, 1, 21), np.linspace(0, 0.4, 9), indexing="ij")
    v = np.column_stack([xg.ravel(), yg.ravel(), np.zeros(xg.size)])
    tris = []
    for i in range(20):
        for j in range(8):
            k0 = i * 9 + j
            tris.append((k0, k0 + 9, k0 + 10))
            tris.append((k0, k0 + 10, k0 + 1))
    fixed = v[:, 0] <= 0.301
    w_g1 = class_a_g1_blend_mask(v, fixed, blend_radius=0.20, order="quintic")
    assert np.all(w_g1[fixed] == 0.0)
    near_edge = (v[:, 0] > 0.301) & (v[:, 0] <= 0.36)
    assert np.max(w_g1[near_edge]) < 0.12  # quintic G1 launch (0.1035 << 0.25 linear)
    g_raw = np.ones(len(v), dtype=np.float64)
    g_cls = sobolev_smooth_class_a(g_raw, v, np.asarray(tris), fixed_mask=fixed, length_scale=0.08)
    assert np.all(g_cls[fixed] == 0.0)
    assert np.max(g_cls[v[:, 0] >= 0.7]) > 0.5


def test_p0_preflight_recipes_le_te_lock_and_trust_region_guard() -> None:
    x0 = np.zeros(4)
    bounds = [(-0.02, 0.02), (-0.02, 0.02), (-5.0, 5.0), (-5.0, 5.0)]

    with pytest.raises(ValueError, match="axle lift balance"):
        preflight_optimization_audit(x0, bounds, recipe="oem_drag", constraints_present=(), strict=True)

    rep_ok = preflight_optimization_audit(
        x0, bounds, recipe="oem_drag", constraints_present=("cl_r", "m_dot_rad"), strict=True
    )
    assert rep_ok.passed
    assert any("span ratio" in w for w in rep_ok.warnings)

    with pytest.raises(ValueError, match="drag cap"):
        preflight_optimization_audit(x0, bounds, recipe="fsae_downforce", constraints_present=(), strict=True)

    # FFD LE/TE twist lock
    surf = _cube_surface(0.5, 0.0, 0.1, 0.4, 0.2, 0.05)
    nodes = surf.triangles.reshape(-1, 3)
    lo, hi = nodes.min(0), nodes.max(0)
    cage = FFDCage(nodes, np.vstack([lo, hi]), (3, 2, 2))
    lock = add_le_te_twist_lock(cage)
    assert lock["A_eq"].shape == (4, cage.n_design)

    # TrustRegionStepGuard
    trg = TrustRegionStepGuard(max_step_disp_m=0.005, min_ratio=0.1)
    assert not trg.check_step(np.array([0.008]), -0.01, -0.01).accepted
    assert not trg.check_step(np.array([0.002]), -0.01, +0.002).accepted
    assert not trg.check_step(np.array([0.002]), -0.01, -0.01, mesh_min_jacobian=-1e-5).accepted
    assert trg.check_step(np.array([0.002]), -0.01, -0.008, mesh_min_jacobian=0.1).accepted


def test_p0_driver_enforces_keepout_guardrail() -> None:
    box = _cube_surface(0.0, 0.0, 0.0, 0.2, 0.2, 0.2)
    ko = KeepOutEnvelopeConstraint(box, clearance_m=0.05, rho=40.0, name="battery_pack")
    gr = GeometricGuardrailSet(keepout_constraints=[ko])

    # Parameterized 2-point probe wanting to minimize x[0]^2 + x[1]^2 toward origin (0, 0) inside keep-out!
    class _ProbeParam:
        def eval_surface(self, x):
            return np.array([[float(x[0]), float(x[1]), 0.0]], dtype=np.float64)

        def vjp(self, x, gv):
            return np.array([float(gv[0, 0]), float(gv[0, 1])], dtype=np.float64)

    class _ObjModel:
        param = _ProbeParam()

        def __call__(self, x, compute_grad=True):
            m = {"objective": float(x[0] ** 2 + x[1] ** 2)}
            if not compute_grad:
                return m
            return m, {"objective": np.array([2.0 * x[0], 2.0 * x[1]], dtype=np.float64)}

    opt = FSAEAeroStructOptimizer(
        _ObjModel(),
        differentiation="adjoint",
        guardrails=gr,
        recipe="custom",
        run_preflight=True,
    )
    res = opt.minimize(np.array([0.45, 0.0]), bounds=[(-1.0, 1.0), (-1.0, 1.0)], method="SLSQP", maxiter=25)
    assert res.feasible
    assert res.constraints["battery_pack"] >= -1e-6
    assert float(res.x[0]) >= 0.24  # stopped outside 0.20 + 0.05 keep-out margin
