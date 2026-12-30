"""Phase F2 tests: steady JFNK/Newton, smooth SDF discrete adjoint, and FR FSI-AD workflows."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.optim import (
    CompositeAeroStructParam,
    FFDCage,
    FRCoupledFSIAdjoint,
    FRRigidAeroAdjoint,
    FSAEAeroStructOptimizer,
)
from fsae_aero.physics import (
    FRDiscreteAdjoint,
    FRLinearization,
    HPACFRConfig,
    HPAdaptiveACFRSolver,
    fr_steady_solve,
)
from fsae_aero.physics.coupled_fsi import CoupledFRFSISolver
from fsae_aero.workflows.cad_optimize import optimize_cad_component
from fsae_aero.workflows.fastback import loft


def _pitched_wing_surface(
    *,
    cx: float = 0.50,
    cy: float = 0.50,
    cz: float = 0.50,
    chord: float = 0.28,
    span: float = 0.44,
    thick: float = 0.06,
    pitch_deg: float = 16.0,
) -> ingest.Surface:
    """Create a pitched closed box-wing Surface in tunnel coordinates."""
    hx, hy, hz = 0.5 * chord, 0.5 * span, 0.5 * thick
    v = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=float,
    )
    a = math.radians(pitch_deg)
    rot = np.array(
        [[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]],
        dtype=float,
    )
    v = v @ rot.T + np.array([cx, cy, cz], dtype=float)
    idx = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=int,
    )
    return ingest.from_triangles(v[idx], "pitched_wing")


def _make_octree_p2_solver(surface: ingest.Surface, *, nu: float = 0.05) -> HPAdaptiveACFRSolver:
    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=3,
        node_type="gauss",
        flux_type="bassi_exact",
        init_level=1,
        max_level=1,
        nu=nu,
        rho=1.225,
        zeta=4.0,
        u_ref=1.0,
        ref_area=0.15,
        bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
        inlet_vel=(1.0, 0.0, 0.0),
        domain_origin=(0.0, 0.0, 0.0),
        domain_size=(1.0, 1.0, 1.0),
        ibm_eta=0.05,
        ibm_eps=0.25,
    )
    solver = HPAdaptiveACFRSolver(cfg, mode="octree")
    solver.attach_sdf(SignedDistanceField(surface, eps=cfg.ibm_eps), eps=cfg.ibm_eps)
    return solver


def test_fr_steady_solve_and_jacobian_consistency():
    """Verify PTC/Newton convergence on p=2 octree FR and exact sparse Jacobian vs global FD."""
    surf = _pitched_wing_surface()
    solver = _make_octree_p2_solver(surf)

    res = fr_steady_solve(solver, tol=1e-9, max_newton=20, warmup_steps=4)
    assert res["converged"] is True
    assert res["residual"] < 1e-9
    forces = res["forces"]
    assert forces["Fx"] > 0.0
    assert abs(forces["Fz"]) > 1e-4

    lin = FRLinearization(solver, linear_solver="direct")
    u0 = solver.pack_state()
    rng = np.random.default_rng(7)
    v = rng.normal(size=u0.size)
    u_vec = rng.normal(size=u0.size)

    h = 1e-7
    r_p = solver.pack_state(solver.eval_steady_residual(solver.unpack_state(u0 + h * v)))
    r_m = solver.pack_state(solver.eval_steady_residual(solver.unpack_state(u0 - h * v)))
    jv_fd = (r_p - r_m) / (2.0 * h)
    jv_sp = lin.J @ v
    rel_err = float(np.linalg.norm(jv_sp - jv_fd) / max(np.linalg.norm(jv_fd), 1e-12))
    assert rel_err < 1e-5, f"Jacobian directional FD mismatch: rel={rel_err:.3e}"

    lhs = float(np.dot(u_vec, lin.J @ v))
    rhs = float(np.dot(lin.J.T @ u_vec, v))
    assert abs(lhs - rhs) / max(abs(lhs), 1.0) < 1e-12


def test_fr_discrete_adjoint_vs_finite_difference():
    """Verify FRDiscreteAdjoint drag/lift/vertex gradients against central finite differences."""
    surf = _pitched_wing_surface()
    solver = _make_octree_p2_solver(surf)
    fr_steady_solve(solver, tol=1e-9, max_newton=20, warmup_steps=4)
    u_star = [u.copy() for u in solver.states]

    adj = FRDiscreteAdjoint(solver, linear_solver="direct")
    g_drag = adj.surface_gradient([1.0, 0.0, 0.0])
    g_lift = adj.surface_gradient([0.0, 0.0, 1.0])

    def _eval_forces(shifted_surf: ingest.Surface) -> tuple[float, float]:
        solver.states = [u.copy() for u in u_star]
        solver.attach_sdf(SignedDistanceField(shifted_surf, eps=solver.cfg.ibm_eps), eps=solver.cfg.ibm_eps)
        fr_steady_solve(solver, tol=1e-10, max_newton=15, warmup_steps=0)
        f = solver.compute_brinkman_forces()
        return f["Fx"], f["Fz"]

    delta = 1e-5
    # Test vertex-level perturbation on vertex #0 along +z
    v0 = surf.triangles.reshape(-1, 3)
    nodes, ids = np.unique(v0, axis=0, return_inverse=True)
    tris = ids.reshape(-1, 3)
    g_lift_verts = adj.surface_gradient([0.0, 0.0, 1.0], vertices=nodes, triangles=tris)["grad_vertices"]

    for vid, axis in [(0, 2), (5, 0)]:
        np_p = nodes.copy()
        np_p[vid, axis] += delta
        fx_p, fz_p = _eval_forces(ingest.Surface(np_p[tris], surf.tags))
        np_m = nodes.copy()
        np_m[vid, axis] -= delta
        fx_m, fz_m = _eval_forces(ingest.Surface(np_m[tris], surf.tags))
        fd_fz = (fz_p - fz_m) / (2.0 * delta)
        ad_fz = float(g_lift_verts[vid, axis])
        rel = abs(ad_fz - fd_fz) / max(abs(fd_fz), abs(ad_fz), 1e-4)
        assert rel < 5e-3, f"Vertex ({vid},{axis}) lift adj={ad_fz:.6e} vs fd={fd_fz:.6e} (rel={rel:.3e})"

        if axis == 0:
            g_drag_verts = adj.surface_gradient([1.0, 0.0, 0.0], vertices=nodes, triangles=tris)["grad_vertices"]
            fd_fx = (fx_p - fx_m) / (2.0 * delta)
            ad_fx = float(g_drag_verts[vid, axis])
            rel_d = abs(ad_fx - fd_fx) / max(abs(fd_fx), abs(ad_fx), 1e-4)
            assert rel_d < 5e-3, f"Vertex ({vid},{axis}) drag adj={ad_fx:.6e} vs fd={fd_fx:.6e} (rel={rel_d:.3e})"


def test_fr_rigid_aero_adjoint_ffd_gradient_and_opt(tmp_path: Path):
    """Verify FRRigidAeroAdjoint FFD gradients vs FD and optimize_cad_component(solver_backend='fr')."""
    surf = _pitched_wing_surface(cx=0.35, cy=0.0, cz=0.35, chord=0.26, span=0.40, thick=0.05)
    nodes, ids = np.unique(surf.triangles.reshape(-1, 3), axis=0, return_inverse=True)
    tris = ids.reshape(-1, 3)

    cfg = {
        "speed": 1.0,
        "rho": 1.225,
        "nu": 0.04,
        "wheelbase": 1.55,
        "differentiation": {"enabled": True, "mode": "adjoint"},
        "fsi": {"level": 1, "fr_nu": 0.04, "ibm_eta": 0.05, "ibm_eps": 0.25, "zeta": 4.0},
    }
    plan = BudgetManager("cpu").plan(p=2, level=1, steps=10)
    dom = {"level": 1, "length": 1.0, "origin": (-0.15, -0.50, 0.0)}
    box = [nodes.min(0) - 0.01, nodes.max(0) + 0.01]
    param = FFDCage(nodes, box, (2, 2, 2), symmetry_axis=1)

    model = FRRigidAeroAdjoint(
        nodes,
        tris,
        surf.tags,
        param,
        cfg,
        plan,
        domain=dom,
        p_init=2,
        init_level=1,
        max_level=1,
    )
    x0 = np.zeros(param.n_design, dtype=float)
    vals, grad = model(x0, compute_grad=True)

    # Check active FFD control variable derivatives against central FD
    delta = 1e-5
    active_idx = int(np.argmax(np.abs(grad["CL*A"])))
    xp = x0.copy()
    xp[active_idx] += delta
    vp = model.forward(xp)
    xm = x0.copy()
    xm[active_idx] -= delta
    vm = model.forward(xm)

    for key in ("CL*A", "CD*A", "%Front"):
        fd = (vp[key] - vm[key]) / (2.0 * delta)
        ad = float(grad[key][active_idx])
        rel = abs(ad - fd) / max(abs(fd), abs(ad), 1e-4)
        assert rel < 5e-3, f"FRRigidAeroAdjoint {key} mismatch: adj={ad:.6e} fd={fd:.6e} rel={rel:.3e}"

    out = optimize_cad_component(
        surf,
        cfg,
        plan,
        mode="ffd",
        ffd_shape=(2, 2, 2),
        maxiter=2,
        solver_backend="fr",
        p_init=2,
        output_dir=tmp_path / "fr_opt",
    )
    assert out["summary"]["solver_backend"] == "fr"
    assert out["summary"]["p_order"] == 2
    assert out["summary"]["final"]["CL*A"] <= vals["CL*A"] + 1e-9
    assert Path(out["summary"]["files"]["vtu"]).exists()


def test_fr_coupled_fsi_forward_and_adjoint():
    """Verify CoupledFRFSISolver and FRCoupledFSIAdjoint (p=2 octree FR + Q1 FEM) gradient accuracy."""
    span = 0.50
    chord = 0.24
    thick = 0.045
    rings = [
        [[0.0, y, 0.0], [chord, y, 0.0], [chord, y, thick], [0.0, y, thick]]
        for y in np.linspace(-span / 2.0, span / 2.0, 6)
    ]
    surf = ingest.from_triangles(loft(rings), "front_wing")

    cfg = {
        "speed": 2.0,
        "rho": 1.225,
        "wheelbase": 1.55,
        "steps": 10,
        "differentiation": {"enabled": True, "mode": "adjoint"},
        "fsi": {
            "enabled": True,
            "level": 1,
            "max_outer": 4,
            "displacement_tol": 1e-7,
            "incidence_deg": 14.0,
            "clearance": 0.25,
            "domain_length": 1.0,
            "domain_origin": (-0.30, -0.50, 0.0),
            "fr_nu": 0.08,
            "ibm_eta": 0.04,
            "ibm_eps": 0.25,
            "zeta": 4.0,
            "fluid_tol": 1e-9,
            "structure": {"span": span, "chord": chord, "thickness": thick, "nx": 2, "ny": 4, "nz": 1},
        },
    }
    plan = BudgetManager("cpu").plan(p=2, level=1, steps=10)
    solver = CoupledFRFSISolver(cfg, plan, surface=surf, p_init=2, init_level=1, max_level=1)
    v = solver.reference
    param = FFDCage(v, [v.min(0) - 0.01, v.max(0) + 0.01], (2, 2, 2), symmetry_axis=1)
    composite = CompositeAeroStructParam(param, 1, powers=3)

    model = FRCoupledFSIAdjoint(solver, composite, rear_area=0.0)
    x0 = np.r_[np.zeros(param.n_design), 0.85]
    vals, grad = model(x0, compute_grad=True)
    assert model.result["converged"] is True
    assert model.result["solver_kind"] == "fr_octree"
    assert model.result["p_order"] == 2

    # Check gradient wrt most sensitive shape DOF and stiffness against central FD
    delta = 1e-4
    idx_s = int(np.argmax(np.abs(grad["CL*A"][:-1])))
    for idx_check in (idx_s, len(x0) - 1):
        xp = x0.copy()
        xp[idx_check] += delta
        solver.u_s[:] = 0.0
        vp = model.forward(xp)
        xm = x0.copy()
        xm[idx_check] -= delta
        solver.u_s[:] = 0.0
        vm = model.forward(xm)
        for key in ("CL*A", "CD*A"):
            fd = (vp[key] - vm[key]) / (2.0 * delta)
            ad = float(grad[key][idx_check])
            rel = abs(ad - fd) / max(abs(fd), abs(ad), 1e-4)
            assert rel < 1e-2, (
                f"FRCoupledFSIAdjoint {key}[{idx_check}] adj={ad:.6e} fd={fd:.6e} rel={rel:.3e}"
            )
