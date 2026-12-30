"""Verification tests for Milestone 1 embedded 1D pressure-gradient TBLE wall model."""

from __future__ import annotations

import time
import numpy as np

from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import cutcell_builder as cb, ingest
from fsae_aero.physics import kernels
from fsae_aero.physics.cutcell_ac_solver import CutCellACSolver
from fsae_aero.physics.tble_wall_model import solve_tble_1d
from fsae_aero.workflows.fastback import loft


def test_tble_zpg_sign_and_accuracy_vs_spalding():
    rho, mu = 1.204, 1.813e-5
    vel = np.array([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    nrm = np.tile([0.0, 0.0, -1.0], (3, 1))
    dist = np.array([0.004, 0.010, 0.015])  # y+ ~ 100..500 log-layer regime

    ref = kernels.offwall_wall_model(vel, nrm, dist, rho, mu, law="spalding")
    shear, yp, sep = solve_tble_1d(vel, nrm, dist, rho, mu, dp_ds=0.0)

    # Exact opposing sign (negative x shear on fluid for +x tangential flow)
    assert np.all(shear[:, 0] < 0.0)
    assert np.allclose(shear[:, 1:], 0.0, atol=1e-12)
    assert not np.any(sep)
    rel_err = np.abs(shear[:, 0] - ref[:, 0]) / np.abs(ref[:, 0])
    assert float(rel_err.max()) <= 0.12  # 1D TBLE with A+=17 correlates within logarithmic band
    assert float(np.max(np.abs(yp - ref[:, 3]) / ref[:, 3])) <= 0.08


def test_tble_predicts_apg_separation():
    rho, mu = 1.204, 1.813e-5
    vel = np.array([[4.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    nrm = np.tile([0.0, 0.0, -1.0], (2, 1))
    dist = np.array([0.05, 0.05])
    dp = np.array([0.0, 600.0])  # strong adverse pressure gradient

    sp = kernels.offwall_wall_model(vel, nrm, dist, rho, mu, law="spalding")
    shear, _, sep = solve_tble_1d(vel, nrm, dist, rho, mu, dp_ds=dp)

    # Spalding always stays attached (negative shear_x), while strong APG TBLE reverses (shear_x > 0)
    assert sp[1, 0] < 0.0
    assert shear[0, 0] < 0.0 and not sep[0]
    assert shear[1, 0] > 0.0 and sep[1]


def test_tble_cutcell_solver_3d_llm_exchange_and_speed():
    rings = [
        [[-0.18, y, 0.25], [0.18, y, 0.25], [0.18, y, 0.55], [-0.18, y, 0.55]]
        for y in (-0.25, 0.25)
    ]
    surf = ingest.from_triangles(loft(rings), "body")
    m_def = cb.build(surf, level=4, base_level=2, length=1.6, origin=(-0.8, -0.8, 0.0), enforce_2to1=True)
    m_llm = cb.build(
        surf, level=4, base_level=2, length=1.6, origin=(-0.8, -0.8, 0.0),
        enforce_2to1=True, wall_exchange_factor=2.5,
    )
    assert float(m_llm.facet_distance.mean()) > float(m_def.facet_distance.mean())

    plan = BudgetManager("cpu").plan(len(m_llm.dx), steps=80)
    base_cfg = {
        "speed": 20.0, "ground_speed": 20.0, "steps": 60, "cfl": 0.6,
        "farfield": True, "tolerance": 1e-7, "reference_area": 0.16,
    }
    s_sp = CutCellACSolver(m_llm, dict(base_cfg, wall_law="spalding"), plan, backend="native_cpu")
    t0 = time.monotonic()
    r_sp = s_sp.solve()
    t_sp = time.monotonic() - t0

    s_tb = CutCellACSolver(m_llm, dict(base_cfg, wall_law="tble_1d"), plan, backend="native_cpu")
    t1 = time.monotonic()
    r_tb = s_tb.solve()
    t_tb = time.monotonic() - t1

    assert np.isfinite(r_tb["CD"]) and np.isfinite(r_tb["forces"]).all()
    assert r_tb["residual"] < 0.05
    assert s_tb._last_tble_stats is not None
    # Overhead check (generous bound on small CPU test where Python setup dominates)
    assert t_tb < max(t_sp * 2.0, t_sp + 0.5)
    assert abs(r_tb["CD"] - r_sp["CD"]) < 0.25
