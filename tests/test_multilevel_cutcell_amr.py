"""Tests for Phase A1-A4 Multi-Level Cut-Cell h/p AMR, cross-level Delta-SRD, LTS, and turbulence coupling."""

from __future__ import annotations

import numpy as np

from fsae_aero.geometry import cutcell_builder as cb, ingest
from fsae_aero.geometry.drivaer_fastback import build_drivaer_fastback
from fsae_aero.physics.cutcell_ac_solver import CutCellACSolver
from fsae_aero.workflows.fastback import loft


def test_phase_a1_multilevel_cutcell_closure_and_compression():
    car = build_drivaer_fastback()
    uni_l7 = cb.build(
        car, level=7, base_level=2, length=12.8, origin=(-3.2, -6.4, 0), enforce_2to1=True
    )
    ml = cb.build(
        car,
        level=5,
        base_level=2,
        length=12.8,
        origin=(-3.2, -6.4, 0),
        enforce_2to1=True,
        tag_levels={"mirrors": 7, "wheels": 7},
        buffer_layers=1,
    )
    # Mixed cell sizes must exist (L5..L7)
    assert ml.dx.max() / ml.dx.min() >= 4.0
    # Strict discrete Gauss-Green geometric closure across 2:1 hanging faces
    assert float(np.max(abs(ml.closure()))) <= 1e-12
    # Must achieve significant cell compression relative to uniform L7 (>= 35% fewer cells)
    assert len(ml.dx) < 0.65 * len(uni_l7.dx)
    # Mirror facets should be owned by finest L7 cells
    mirror_fac = np.asarray(ml.facet_tag) == "mirrors"
    assert np.any(mirror_fac)
    assert float(ml.dx[ml.facet_cell[mirror_fac]].min()) <= float(ml.dx.min()) * (1.0 + 1e-9)
    # Multi-level SRD must guarantee effective merged volume >= alpha_min * dx^3 for all fluid cells
    small = np.flatnonzero((ml.alpha > 0) & (ml.alpha < 0.5))
    assert len(small) > 0
    assert float((ml.graph.V_hat[small] / (ml.dx[small] ** 3)).min()) >= 0.45


def test_phase_a1_multilevel_freestream_preservation():
    rings = [
        [[-0.18, y, 0.25], [0.18, y, 0.25], [0.18, y, 0.55], [-0.18, y, 0.55]]
        for y in (-0.25, 0.25)
    ]
    surf = ingest.from_triangles(loft(rings), "body")
    ml = cb.build(
        surf,
        level=4,
        base_level=2,
        length=1.6,
        origin=(-0.8, -0.8, 0.0),
        enforce_2to1=True,
        curvature_angle_deg=15.0,
        max_level=6,
        buffer_layers=1,
    )
    assert ml.dx.max() / ml.dx.min() >= 4.0
    assert float(np.max(abs(ml.closure()))) <= 1e-12
    # Zero viscosity + uniform pressure p0 + u0 = 0 => zero RHS force across hanging cut-cell interfaces
    plan = {
        "extension_precision": "f64",
        "cells": 200000,
        "dofs": 800000,
        "estimated_vram_mib": 0.0,
        "ram_budget_mib": 8192.0,
    }
    cfg = {
        "speed": 20.0,
        "ground_speed": 20.0,
        "steps": 1,
        "cfl": 0.5,
        "farfield": True,
        "tolerance": 1e-8,
        "mu": 1e-12,
        "rho": 1.2,
    }
    solver = CutCellACSolver(ml, cfg, plan, backend="native_cpu")
    solver.state[:, 0] = 15.0
    solver.state[:, 1:] = 0.0
    # Verify pure pressure hydrostatic equilibrium: rhs = div(p0 I) + p0 * A_wall * n_wall == 0
    rhs_eq = solver.increment(solver.state)
    # Excluding ground/domain boundary rows where slip speed matches ground_speed=20
    internal = np.ones(len(ml.dx), dtype=bool)
    for ids, _ in solver.boundary:
        internal[ids] = False
    assert float(np.max(abs(rhs_eq[internal]))) <= 1e-11


def test_phase_a2_lts_steady_equivalence_and_multilevel_stability():
    rings = [
        [[-0.18, y, 0.25], [0.18, y, 0.25], [0.18, y, 0.55], [-0.18, y, 0.55]]
        for y in (-0.25, 0.25)
    ]
    surf = ingest.from_triangles(loft(rings), "body")
    plan = {
        "extension_precision": "f64",
        "cells": 200000,
        "dofs": 800000,
        "estimated_vram_mib": 0.0,
        "ram_budget_mib": 8192.0,
    }
    # 1. Steady-state equivalence between global dt and LTS + Delta-SRD on same mesh
    m_uni = cb.build(surf, level=4, base_level=2, length=1.6, origin=(-0.8, -0.8, 0.0), enforce_2to1=True)
    base_cfg = {
        "speed": 20.0,
        "ground_speed": 20.0,
        "steps": 600,
        "cfl": 0.6,
        "farfield": True,
        "tolerance": 1e-7,
        "reference_area": 0.16,
    }
    s_glob = CutCellACSolver(m_uni, dict(base_cfg, local_timestep=False), plan, backend="native_cpu")
    r_glob = s_glob.solve()
    s_lts = CutCellACSolver(m_uni, dict(base_cfg, local_timestep=True), plan, backend="native_cpu")
    r_lts = s_lts.solve()
    assert abs(r_lts["CD"] - r_glob["CD"]) <= 2e-3

    # 2. Multi-level 4x scale jump stability under LTS + cross-level Delta-SRD
    m_ml = cb.build(
        surf,
        level=4,
        base_level=2,
        length=1.6,
        origin=(-0.8, -0.8, 0.0),
        enforce_2to1=True,
        curvature_angle_deg=20.0,
        max_level=6,
        buffer_layers=1,
    )
    assert m_ml.dx.max() / m_ml.dx.min() >= 4.0
    s_ml = CutCellACSolver(m_ml, dict(base_cfg, steps=120, local_timestep="auto"), plan, backend="native_cpu")
    assert s_ml.local_timestep is True
    r_ml = s_ml.solve()
    assert np.isfinite(r_ml["residual"]) and np.isfinite(r_ml["forces"]).all()
    assert r_ml["residual"] < 0.02


def test_phase_a3_progressive_multicycle_amr_and_total_pressure_indicator():
    from fsae_aero.budget import BudgetManager
    from fsae_aero.geometry import amr_adapter

    rings = [
        [[-0.18, y, 0.25], [0.18, y, 0.25], [0.18, y, 0.55], [-0.18, y, 0.55]]
        for y in (-0.25, 0.25)
    ]
    surf = ingest.from_triangles(loft(rings), "body")
    domain_kw = {"level": 4, "base_level": 2, "length": 1.6, "origin": (-0.8, -0.8, 0.0), "enforce_2to1": True}
    plan = BudgetManager("cpu").plan(80000, steps=40)
    cfg = {
        "speed": 20.0,
        "ground_speed": 20.0,
        "steps": 25,
        "cfl": 0.6,
        "farfield": True,
        "tolerance": 1e-5,
        "reference_area": 0.16,
        "local_timestep": "auto",
    }
    res = amr_adapter.run_adaptive_cutcell_solve(
        surf,
        cfg,
        plan,
        backend="native_cpu",
        max_cycles=3,
        max_level=6,
        refine_fraction=0.10,
        max_cells=50000,
        indicator_mode="total_pressure_laplacian",
        mesh_growth_cap=2.4,
        domain_kwargs=domain_kw,
    )
    cycles = res["cycles"]
    assert len(cycles) == 3
    assert cycles[0]["adapt"]["step_level"] == 5
    assert cycles[1]["adapt"]["step_level"] == 6
    assert all(c["balanced_2to1"] and c["closure"] <= 1e-12 for c in cycles)
    assert cycles[0]["adapt"]["conservation_rel_error"] <= 1e-13
    assert cycles[1]["adapt"]["conservation_rel_error"] <= 1e-13
    solver_fin = res["solver"]
    solid = solver_fin.mesh.alpha <= 0.0
    if np.any(solid):
        assert float(np.max(abs(solver_fin.state[solid]))) == 0.0
    assert np.isfinite(cycles[-1]["forces"]).all()
    eta_hyb = amr_adapter.compute_flow_indicator(solver_fin, mode="hybrid")
    assert np.all(eta_hyb >= 0.0) and eta_hyb.max() > 0.0


