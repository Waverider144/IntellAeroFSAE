"""Tests for Katz unified-envelope high-lift 3-element wing and 4-zone Strand Hex-BL Overset solve."""

from __future__ import annotations

import numpy as np

from fsae_aero import cli
from fsae_aero.budget import BudgetManager
from fsae_aero.workflows.highlift_wing_opt import build_unified_envelope_wing
from fsae_aero.workflows.hybrid_solver import run_hybrid_cfd


def test_unified_envelope_wing_positive_overlap_and_slots():
    setup = build_unified_envelope_wing(span=0.55, n_points=14)
    pts = setup.param.eval_surface(setup.x0[:-1]).reshape(3, 2, -1, 3)

    # Verify realistic racing thickness & camber ratios
    for idx, elem in enumerate(setup.elements):
        blk = setup.x0[idx * 11 : idx * 11 + 8]
        t_dist = elem.thickness_distribution(blk)[:, 1]
        c_dist = elem.camber_line(blk)[:, 1]
        assert 0.08 <= float(t_dist.max() / elem.chord) <= 0.15
        assert 0.05 <= float(-c_dist.min() / elem.chord) <= 0.11

    # Verify positive streamwise overlap & non-pinched converging slots
    for idx in range(2):
        a = pts[idx, 0][:, [0, 2]]
        b = pts[idx + 1, 0][:, [0, 2]]
        te_a = a[np.argmax(a[:, 0])]
        le_b = b[np.argmin(b[:, 0])]
        overlap = float(te_a[0] - le_b[0])
        min_dist = float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min())
        assert overlap > 0.002
        assert 0.005 <= min_dist <= 0.015


def test_four_zone_strand_hex_bl_overset_solve():
    setup = build_unified_envelope_wing(span=0.55, n_points=14)
    cfg = cli.case_config("presets/fsae_fsi_opt_2d.yaml", "off")
    cfg["steps"] = 6
    cfg["fr_order"] = 2
    plan = BudgetManager("cpu").plan_fr(n_cells=64, p=2)
    res = run_hybrid_cfd(
        setup.surface,
        cfg,
        plan,
        mesh_mode="fr_overset",
        backend="native_cpu",
    )
    assert res["mesh_mode"] == "fr_overset"
    assert res["orphan_cells"] == 0
    assert res["n_cells"] > 0
    assert np.isfinite(res["kpis"]["CL*A"])
    assert np.isfinite(res["kpis"]["CD*A"]) and res["kpis"]["CD*A"] > 0.0
