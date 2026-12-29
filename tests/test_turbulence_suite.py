"""Tests for full IntellFOAM turbulence suite (WALE, SA, k-omega SST, DDES, IDDES) in Cut-Cell & Overset."""

from __future__ import annotations

import numpy as np
import pytest

from fsae_aero import cli
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import cutcell_builder
from fsae_aero.physics.cutcell_ac_solver import CutCellACSolver
from fsae_aero.physics.turbulence import TURB_MODELS
from fsae_aero.workflows.highlift_wing_opt import (
    build_unified_envelope_wing,
    solve_multi_zone_overset_bl,
)
from fsae_aero.workflows.optimization import dirty_wing


@pytest.mark.parametrize("model", TURB_MODELS)
def test_cutcell_supports_all_turbulence_models(model: str) -> None:
    surf = dirty_wing(0.55)
    mesh = cutcell_builder.build(
        surf, level=3, base_level=2, length=0.72, origin=(-0.15, -0.36, 0.0), enforce_2to1=True
    )
    cfg = cli.case_config("presets/fsae_screen.yaml", "off")
    cfg = dict(cfg, steps=10, farfield=True, turb_model=model)
    plan = BudgetManager("auto").plan(n_cells=max(len(mesh.dx), 64), level=3, p=1)
    solver = CutCellACSolver(mesh, cfg, plan, backend="native_cpu")
    res = solver.forward()
    assert np.all(np.isfinite(res["forces"]))
    assert np.isfinite(res["residual"])

    if model == "mixing_length":
        assert solver.turb is None
    elif model == "none":
        assert solver.turb is not None
        assert res["turbulence"]["nu_t_max_ratio"] == 0.0
    else:
        assert solver.turb is not None
        assert res["turbulence"]["model"] == model
        assert res["turbulence"]["nu_t_max_ratio"] > 0.0


@pytest.mark.parametrize("model", ("sa", "sst_2003", "sst_ddes"))
def test_overset_bl_supports_sa_sst_and_ddes(model: str) -> None:
    setup = build_unified_envelope_wing(span=0.55, n_points=14)
    cfg = cli.case_config("presets/fsae_fsi_opt_2d.yaml", "off")
    plan = {
        "extension_precision": "f64",
        "cells": 400000,
        "dofs": 1600000,
        "estimated_vram_mib": 0.0,
        "ram_budget_mib": 8192.0,
    }
    res = solve_multi_zone_overset_bl(
        setup.element_surfaces,
        cfg,
        plan,
        bg_level=4,
        steps=20,
        turb_model=model,
        backend="native_cpu",
    )
    assert res["orphan_cells"] == 0
    assert np.isfinite(res["kpis"]["CL*A"]) and res["kpis"]["CL*A"] > 0.0
    assert np.isfinite(res["kpis"]["CD*A"]) and res["kpis"]["CD*A"] > 0.0
    assert res["turbulence"] is not None
    assert len(res["turbulence"]) == 4
    assert all(t["model"] == model and np.isfinite(t["nu_t_max_ratio"]) for t in res["turbulence"])
    assert max(t["nu_t_max_ratio"] for t in res["turbulence"]) > 0.0
