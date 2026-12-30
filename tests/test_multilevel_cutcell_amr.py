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

