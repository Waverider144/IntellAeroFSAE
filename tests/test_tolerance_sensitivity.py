"""Tests for 3D manufacturing-tolerance sensitivity, workshop tornado, and robust opt."""

from __future__ import annotations

import json
import numpy as np
import pytest

from fsae_aero import cli
from fsae_aero.budget import BudgetManager
from fsae_aero.optim import FSAEAeroStructOptimizer, FSAEConstraintSet
from fsae_aero.workflows import optimization, tolerance


def test_workshop_defect_sensitivities_match_finite_differences():
    cfg = cli.case_config("presets/fsae_fsi_opt.yaml", "adjoint")
    plan = BudgetManager("cpu").plan(
        **cfg["mesh"], steps=cfg["steps"], dimension=3
    )
    model, x, _ = optimization.problem(cfg, plan, "native_cpu")
    s = model.solver
    (stiff,) = model.param.eval_structure(x)
    defects = tolerance.build_workshop_defects(
        s.reference, s.triangles, stiffness_factor=stiff
    )
    baseline, rows, envelopes = tolerance.evaluate_workshop_defects(
        model, x, defects, verify_top_k=0
    )
    assert envelopes["CL*A"]["sigma_3"] > 0
    by_name = {r["name"]: r for r in rows}

    # Verify geometric defects and stiffness scatter against central finite differences.
    mode_map = {m.name: m for m in defects}
    base_ref = s.reference.copy()
    base_u_s = s.u_s.copy()
    base_rho = s.wing.rho_elem.copy()

    def eval_perturbed(mode, eps):
        s.reference = base_ref + eps * mode.dX_per_unit
        trial_stiff = stiff + eps * mode.d_stiff_per_unit
        s.wing.rho_elem[:] = model.density * trial_stiff ** (1.0 / s.wing.solid.penal)
        s.u_s[:] = base_u_s
        s.rebuild(s.reference + s.mapper.map_displacement(s.u_s), s.fluid)
        out = s.forward(None, None)["kpis"]
        return out

    try:
        for name, eps in (
            ("pitch_rigging_deg", 1e-3),
            ("ride_height_mm", 5e-3),
            ("surface_thickness_mm", 5e-3),
            ("spanwise_twist_deg", 1e-3),
            ("laminate_stiffness_pct", 5e-2),
        ):
            mode = mode_map[name]
            plus = eval_perturbed(mode, eps)
            minus = eval_perturbed(mode, -eps)
            fd_cla = (plus["CL*A"] - minus["CL*A"]) / (2 * eps)
            adj_cla = by_name[name]["sensitivity_per_unit"]["CL*A"]
            rel = abs(adj_cla - fd_cla) / max(abs(fd_cla), 1e-12)
            assert rel < 1e-2, f"{name}: adj={adj_cla}, fd={fd_cla}, rel={rel}"
    finally:
        s.reference = base_ref
        s.u_s[:] = base_u_s
        s.wing.rho_elem[:] = base_rho
        s.rebuild(s.reference + s.mapper.map_displacement(s.u_s), s.fluid)

    # Also test surface tolerance zone map partition sums to 100%.
    surf_map = tolerance.compute_surface_tolerance_map(
        s.reference,
        s.triangles,
        model.last_surface_gradients["CL*A"],
        baseline["CL*A"],
        perf_budget_pct=1.0,
    )
    area_sum = (
        surf_map["red_area_pct"]
        + surf_map["yellow_area_pct"]
        + surf_map["green_area_pct"]
    )
    assert abs(area_sum - 100.0) < 1e-9
    assert surf_map["min_allowable_mm"] > 0.0


def test_cli_tolerance_workflow_and_diff_off_guard(tmp_path, capsys):
    out_dir = tmp_path / "tol_out"
    rc = cli.main(
        [
            "tolerance",
            "presets/fsae_fsi_opt.yaml",
            "--diff",
            "adjoint",
            "--perf-budget-pct",
            "1.0",
            "--verify-top-k",
            "2",
            "--output",
            str(out_dir),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0 and payload["ok"]
    data = payload["data"]
    assert len(data["tornado"]) == 6
    assert "nonlinear_check" in data["tornado"][0]
    assert data["tornado"][0]["nonlinear_check"]["rel_diff"] < 0.05
    for fname in ("tolerance.vtu", "tolerance_map.svg", "tornado.svg", "tolerance_report.md"):
        assert (out_dir / fname).is_file()

    # --diff off must cleanly reject tolerance analysis without running adjoint.
    rc_off = cli.main(
        [
            "tolerance",
            "presets/fsae_fsi_opt.yaml",
            "--diff",
            "off",
            "--json",
        ]
    )
    payload_off = json.loads(capsys.readouterr().out)
    assert rc_off == 2 and not payload_off["ok"]
    assert "adjoint" in payload_off["errors"][0]["message"].lower()


def test_robust_optimizer_prefers_flatter_minimum():
    # Sharp left valley at x=-0.8 (steep curvature) vs broad flat valley at x=+0.8.
    def model(x, compute_grad=True):
        val = float(x[0])
        sharp = -1.05 * np.exp(-((val + 0.8) / 0.15) ** 2)
        broad = -1.00 * np.exp(-((val - 0.8) / 0.90) ** 2)
        obj = sharp + broad
        metrics = {
            "objective": obj,
            "deflection_200N_mm": 4.0,
            "droop_30mps_mm": 2.0,
            "h_front_mm": 20.0,
            "%Front": 45.0,
        }
        if not compute_grad:
            return metrics
        d_sharp = -1.05 * np.exp(-((val + 0.8) / 0.15) ** 2) * (-2 * (val + 0.8) / 0.15**2)
        d_broad = -1.00 * np.exp(-((val - 0.8) / 0.90) ** 2) * (-2 * (val - 0.8) / 0.90**2)
        grad = {
            "objective": np.array([d_sharp + d_broad]),
            "deflection_200N_mm": np.array([0.0]),
            "droop_30mps_mm": np.array([0.0]),
            "h_front_mm": np.array([0.0]),
            "%Front": np.array([0.0]),
        }
        return metrics, grad

    constraints = FSAEConstraintSet(droop_max_mm=6.0)
    nominal = FSAEAeroStructOptimizer(model, constraints, differentiation="adjoint")
    res_nom = nominal.minimize([-0.6], bounds=[(-1.5, 1.5)], method="SLSQP", maxiter=60)
    assert res_nom.best is not None and res_nom.best["x"][0] < -0.5

    robust = FSAEAeroStructOptimizer(
        model, constraints, differentiation="adjoint", robust_weight=0.5
    )
    res_rob = robust.minimize([0.2], bounds=[(-1.5, 1.5)], method="SLSQP", maxiter=60)
    assert res_rob.best is not None and res_rob.best["x"][0] > 0.3
