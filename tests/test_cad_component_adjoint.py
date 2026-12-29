"""Tests for Gaps 1-4: Krylov steady/adjoint solver, component splitting, RigidAeroAdjoint, and CLI/pipeline wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fsae_aero import cli
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import cutcell_builder, ingest
from fsae_aero.geometry.components import (
    MaskedComponentParam,
    select_component_box,
    split_connected_components,
    write_stl,
)
from fsae_aero.optim import FFDCage, RigidAeroAdjoint
from fsae_aero.physics.cutcell_ac_solver import CutCellACSolver
from fsae_aero.physics.steady_ac import Linearization, steady_solve
from fsae_aero.workflows.cad_optimize import optimize_cad_component
from fsae_aero.workflows.fastback import loft


def _two_element_surface() -> ingest.Surface:
    """Build a synthetic 2-component front wing assembly inside [0, 0.7] x [-0.35, 0.35] x [0.04, 0.22]."""
    r_main = [
        [[0.05, y, 0.045], [0.25, y, 0.045], [0.25, y, 0.085], [0.05, y, 0.075]]
        for y in np.linspace(-0.25, 0.25, 5)
    ]
    r_flap = [
        [[0.22, y, 0.095], [0.36, y, 0.135], [0.36, y, 0.165], [0.22, y, 0.120]]
        for y in np.linspace(-0.24, 0.24, 5)
    ]
    tris = np.vstack([loft(r_main), loft(r_flap)])
    return ingest.from_triangles(tris, "front_wing", units="m", ride_height=0.045)


def test_krylov_gmres_bicgstab_matches_direct_linear_and_adjoint() -> None:
    surf = _two_element_surface()
    mesh = cutcell_builder.build(surf, level=3, length=0.90, origin=(-0.20, -0.45, 0.0))
    plan = BudgetManager("cpu").plan(p=1, level=0, n_cells=960, steps=25, dimension=3)
    cfg = {
        "speed": 25.0,
        "ground_speed": 25.0,
        "rho": 1.225,
        "mu": 1.8e-5,
        "steps": 25,
        "farfield": True,
        "cfl": 0.8,
        "tolerance": 1e-7,
    }
    ac_dir = CutCellACSolver(mesh, cfg, plan, backend="native_cpu")
    res = steady_solve(ac_dir, None, linear_solver="direct")
    assert res["converged"] is True

    lin_dir = Linearization(ac_dir, linear_solver="direct")
    lin_gmres = Linearization(ac_dir, linear_solver="gmres")
    lin_bicg = Linearization(ac_dir, linear_solver="bicgstab")

    rng = np.random.default_rng(42)
    rhs = rng.normal(0.0, 1.0, size=ac_dir.state.shape)
    ref_fwd = lin_dir.solve(rhs)
    ref_adj = lin_dir.transpose(rhs)
    assert np.allclose(lin_gmres.solve(rhs), ref_fwd, rtol=1e-6, atol=1e-7)
    assert np.allclose(lin_bicg.solve(rhs), ref_fwd, rtol=1e-6, atol=1e-7)
    assert np.allclose(lin_gmres.transpose(rhs), ref_adj, rtol=1e-6, atol=1e-7)
    assert np.allclose(lin_bicg.transpose(rhs), ref_adj, rtol=1e-6, atol=1e-7)


def test_component_split_masked_rig_vjp_and_stl_roundtrip(tmp_path: Path) -> None:
    surf = _two_element_surface()
    verts, ids = np.unique(surf.triangles.reshape(-1, 3), axis=0, return_inverse=True)
    tris = ids.reshape(-1, 3)

    comps = split_connected_components(verts, tris)
    assert len(comps) == 2

    sel = select_component_box(verts, tris, region="all")
    assert sel["n_total_components"] == 2

    groups = [c["vertex_indices"] for c in comps]
    pivots = np.vstack([c["centroid"] for c in comps])
    rig = MaskedComponentParam(verts, groups, pivots)
    rng = np.random.default_rng(3)
    x = np.array([0.04, 0.005, -0.003, -0.03, 0.002, 0.004])
    seed = rng.normal(0.0, 1.0, size=verts.shape)
    g_ad = rig.vjp(x, seed)
    eps = 1e-6
    g_fd = np.zeros_like(x)
    for i in range(len(x)):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        g_fd[i] = float(np.sum(seed * (rig.eval_surface(xp) - rig.eval_surface(xm))) / (2 * eps))
    assert np.allclose(g_ad, g_fd, rtol=1e-6, atol=1e-8)

    stl_path = write_stl(tmp_path / "roundtrip.stl", rig.eval_surface(x), tris)
    reloaded = ingest.load(stl_path, units="m", ride_height=None)
    assert len(reloaded.triangles) == len(tris)


def test_rigid_aero_adjoint_gradient_and_opt_workflows(tmp_path: Path) -> None:
    surf = _two_element_surface()
    nodes, ids = np.unique(surf.triangles.reshape(-1, 3), axis=0, return_inverse=True)
    tris = ids.reshape(-1, 3)
    comps = split_connected_components(nodes, tris)
    rig = MaskedComponentParam(nodes, [comps[1]["vertex_indices"]], [comps[1]["centroid"]])
    cfg = cli.case_config("presets/fsae_pipeline.yaml", "adjoint")
    plan = BudgetManager("cpu").plan(p=1, level=0, n_cells=max(960, 8**3), steps=25, dimension=3)
    domain = {"level": 3, "length": 0.90, "origin": (-0.20, -0.45, 0.0)}

    model = RigidAeroAdjoint(
        nodes,
        tris,
        surf.tags,
        rig,
        cfg,
        plan,
        backend="native_cpu",
        domain=domain,
        linear_solver="gmres",
    )
    x0 = np.zeros(rig.n_design)
    vals, grads = model(x0, compute_grad=True)
    g_ad = grads["CL*A"]
    eps = 1e-4
    g_fd = np.zeros_like(x0)
    for i in range(len(x0)):
        xp, xm = x0.copy(), x0.copy()
        xp[i] += eps
        xm[i] -= eps
        g_fd[i] = (model.forward(xp)["CL*A"] - model.forward(xm)["CL*A"]) / (2 * eps)
    rel_err = float(np.linalg.norm(g_ad - g_fd) / max(np.linalg.norm(g_fd), 1e-6))
    assert rel_err < 5e-3

    # Test optimize_cad_component in both rigid_rig and ffd modes + STL/VTU export
    out_rig = optimize_cad_component(
        surf,
        cfg,
        plan,
        region="all",
        mode="rigid_rig",
        maxiter=2,
        linear_solver="gmres",
        output_dir=tmp_path / "opt_rig",
    )
    assert out_rig["summary"]["cad_component_opt"] is True
    assert Path(out_rig["summary"]["files"]["stl"]).is_file()
    assert Path(out_rig["summary"]["files"]["vtu"]).is_file()

    # Test CLI opt --cad on synthetic STL
    stl_in = write_stl(tmp_path / "wing_in.stl", nodes, tris)
    rc = cli.main(
        [
            "opt",
            "--cad",
            str(stl_in),
            "--region",
            "all",
            "--opt-mode",
            "ffd",
            "--linear-solver",
            "gmres",
            "--output",
            str(tmp_path / "cli_cad_opt"),
            "--json",
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_cad_opt" / "optimized_surface.stl").is_file()
