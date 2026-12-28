"""Tests for upstream intellfoam.amr 2:1 balance, dynamic h-AMR, transfer, and hp buckets."""

from __future__ import annotations

import numpy as np

from fsae_aero import compat
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import amr_adapter, cutcell_builder as cb, ingest
from fsae_aero.physics.cutcell_ac_solver import CutCellACSolver
from fsae_aero.physics.steady_ac import Linearization, steady_solve


def _unit_box_surface():
    from fsae_aero.workflows.fastback import loft

    rings = [
        [[-0.2, y, 0.15], [0.2, y, 0.15], [0.2, y, 0.40], [-0.2, y, 0.40]]
        for y in (-0.2, 0.2)
    ]
    return ingest.from_triangles(loft(rings), "front_wing")


def test_cutcell_2to1_balance_and_closure():
    surf = _unit_box_surface()
    mesh = cb.build(
        surf,
        level=4,
        base_level=2,
        length=1.6,
        origin=(-0.8, -0.8, 0.0),
        enforce_2to1=True,
    )
    assert mesh.octants is not None and len(mesh.octants) == len(mesh.dx)
    assert compat.amr_balance.is_2to1_face_balanced(list(mesh.octants))
    assert float(np.max(abs(mesh.closure()))) <= 1e-12


def test_adaptive_h_amr_conservative_transfer_and_hp_buckets():
    surf = _unit_box_surface()
    domain_kw = dict(level=4, base_level=2, length=1.6, origin=(-0.8, -0.8, 0.0))
    mesh0 = cb.build(surf, **domain_kw, enforce_2to1=True)
    plan = BudgetManager("cpu").plan(len(mesh0.dx), steps=20)
    cfg = dict(speed=20.0, ground_speed=20.0, steps=15, cfl=0.8, farfield=True, tolerance=1e-5)
    solver = CutCellACSolver(mesh0, cfg, plan, "native_cpu")
    solver.solve(compute_grad=False)

    eta = amr_adapter.compute_flow_indicator(solver)
    assert np.all(eta >= 0) and eta.max() > 0

    hp = amr_adapter.assign_hp_orders(mesh0, eta, p_min=1, p_max=2, elevate_fraction=0.25)
    assert hp["cut_cells_locked"]
    assert 1 in hp["counts"] and 2 in hp["counts"]
    assert hp["counts"][1] + hp["counts"][2] == len(mesh0.dx)

    mesh1, state1, info = amr_adapter.adapt_cutcell_mesh(
        surf,
        mesh0,
        solver.state,
        eta,
        max_level=5,
        domain_kwargs=domain_kw,
        refine_fraction=0.1,
        max_cells=6000,
        enforce_2to1=True,
    )
    assert info["balanced_2to1"]
    assert info["closure"] <= 1e-12
    assert info["new_cells"] > info["old_cells"]
    assert info["conservation_rel_error"] <= 1e-13
    assert np.isfinite(state1).all()


def test_multi_cycle_adaptive_solve_and_goal_oriented_indicator():
    surf = _unit_box_surface()
    domain_kw = dict(level=4, base_level=2, length=1.6, origin=(-0.8, -0.8, 0.0))
    mesh0 = cb.build(surf, **domain_kw, enforce_2to1=True)
    plan = BudgetManager("cpu").plan(5000, steps=30)
    cfg = dict(
        speed=20.0,
        ground_speed=20.0,
        steps=20,
        cfl=0.8,
        farfield=True,
        tolerance=1e-5,
        reference_area=0.16,
    )
    res = amr_adapter.run_adaptive_cutcell_solve(
        surf,
        cfg,
        plan,
        max_cycles=2,
        max_level=5,
        refine_fraction=0.08,
        max_cells=5000,
        domain_kwargs=domain_kw,
    )
    assert len(res["cycles"]) == 2
    assert all(c["balanced_2to1"] and c["closure"] <= 1e-12 for c in res["cycles"])
    assert res["cycles"][1]["n_cells"] <= 5000
    assert np.isfinite(res["cycles"][-1]["forces"]).all()

    # Goal-oriented adjoint indicator driven by steady_ac Linearization.
    solver = CutCellACSolver(mesh0, dict(cfg, steps=60), plan, "native_cpu")
    steady_solve(solver, None)
    lin = Linearization(solver)
    q_rhs = np.zeros_like(solver.state)
    q_rhs[mesh0.facet_cell, 0] = 1.0
    psi_f = lin.transpose(q_rhs)
    goal_eta = amr_adapter.compute_adjoint_indicator(solver, psi_f)
    assert np.all(goal_eta >= 0) and goal_eta.max() > 0
