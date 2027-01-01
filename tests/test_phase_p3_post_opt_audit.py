"""Phase P3 tests: post-optimization anti-exploit audit gate and engineering report integration."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from fsae_aero.optim import (
    PostOptAuditReport,
    cross_fidelity_verify,
    manufacturing_cliff_audit,
    off_design_polar_audit,
    run_post_opt_audit,
)
from fsae_aero.workflows.report import ReportGenerator


def test_p3_post_opt_audit_passes_genuine_robust_optimum(tmp_path: Path) -> None:
    cf = cross_fidelity_verify(
        baseline_hi=0.320,
        opt_hi=0.292,
        coarse_gain=0.032,
        min_retention=0.70,
        minimize=True,
    )
    assert cf["status"] == "PASS"
    assert cf["passed"]
    assert abs(cf["retention"] - 0.875) < 1e-9

    def _eval_polar(x: np.ndarray, op: dict[str, float]) -> float:
        yaw_deg = float(op["yaw_deg"])
        dh_mm = float(op["dh_mm"])
        base = 0.300 + 0.002 * (yaw_deg**2) + 0.0005 * (dh_mm**2)
        return float(base - 0.025 * x[0] + 0.002 * (x[1] ** 2))

    od = off_design_polar_audit(
        _eval_polar,
        baseline_x=np.array([0.0, 0.0]),
        opt_x=np.array([1.0, 0.2]),
        operating_points=[
            {"yaw_deg": 0.0, "dh_mm": 0.0},
            {"yaw_deg": 5.0, "dh_mm": 0.0},
            {"yaw_deg": -5.0, "dh_mm": 3.0},
        ],
        max_regression_frac=0.25,
        minimize=True,
    )
    assert od["status"] == "PASS"
    assert od["worst_regression_frac"] == 0.0

    mc = manufacturing_cliff_audit(
        grad_x=np.array([0.4, -0.3]),
        tol_sigma_x=np.array([0.01, 0.01]),
        net_gain=0.028,
        max_sigma_to_gain=0.50,
    )
    assert mc["status"] == "PASS"
    assert abs(mc["sigma_1"] - 0.005) < 1e-12

    out_json = tmp_path / "post_audit.json"
    rep = run_post_opt_audit(
        cross_fidelity=cf,
        off_design=od,
        manufacturing_cliff=mc,
        output_path=out_json,
    )
    assert isinstance(rep, PostOptAuditReport)
    assert rep.verdict == "PASS"
    assert out_json.exists()

    gen = ReportGenerator(tmp_path / "rep_pass", title="OEM P3 Sign-off")
    md_path, html_path = gen.generate(
        {"CL*A": -1.82, "CD*A": 0.292, "L/D": 6.23},
        audit_gate=rep.to_dict(),
    )
    md_txt = md_path.read_text(encoding="utf-8")
    html_txt = html_path.read_text(encoding="utf-8")
    assert "## Post-Optimization Audit Gate" in md_txt
    assert "PASS" in md_txt
    assert "Post-Optimization Audit Gate" in html_txt
    assert "Cross-Fidelity Retention" in html_txt


def test_p3_post_opt_audit_flags_sign_reversal_single_point_overfit_and_cliff() -> None:
    # 1. Synthetic coarse false optimum (sign reversal on high fidelity)
    cf_bad = cross_fidelity_verify(
        baseline_hi=0.310,
        opt_hi=0.318,
        coarse_gain=0.025,
        min_retention=0.70,
        minimize=True,
    )
    assert cf_bad["status"] == "FAIL"

    # Low retention warning
    cf_warn = cross_fidelity_verify(
        baseline_hi=0.310,
        opt_hi=0.300,
        coarse_gain=0.030,
        min_retention=0.70,
        minimize=True,
    )
    assert cf_warn["status"] == "WARN"

    # 2. Single-point overfit: improves at yaw=0, explodes drag at yaw=5 deg
    def _overfit_polar(x: np.ndarray, op: dict[str, float]) -> float:
        yaw = abs(float(op["yaw_deg"]))
        return float(0.300 - 0.020 * x[0] + 0.030 * yaw * (x[0] ** 2))

    od_bad = off_design_polar_audit(
        _overfit_polar,
        baseline_x=np.array([0.0]),
        opt_x=np.array([1.0]),
        operating_points=[{"yaw_deg": 0.0}, {"yaw_deg": 5.0}],
        max_regression_frac=0.25,
        minimize=True,
    )
    assert od_bad["status"] == "FAIL"
    assert od_bad["worst_regression_frac"] > 0.25
    assert od_bad["worst_point"] == {"yaw_deg": 5.0}

    # 3. Manufacturing cliff: 1-sigma > 50% of nominal net gain (WARN) and > 100% (FAIL)
    mc_warn = manufacturing_cliff_audit(
        grad_x=np.array([1.2]),
        tol_sigma_x=np.array([0.01]),
        net_gain=0.016,
        max_sigma_to_gain=0.50,
    )
    assert mc_warn["status"] == "WARN"

    mc_fail = manufacturing_cliff_audit(
        grad_x=np.array([2.5]),
        tol_sigma_x=np.array([0.01]),
        net_gain=0.016,
        max_sigma_to_gain=0.50,
    )
    assert mc_fail["status"] == "FAIL"

    rep_warn = run_post_opt_audit(cross_fidelity=cf_warn, manufacturing_cliff=mc_warn)
    assert rep_warn.verdict == "WARN"

    rep_fail = run_post_opt_audit(
        cross_fidelity=cf_bad,
        off_design=od_bad,
        manufacturing_cliff=mc_fail,
    )
    assert rep_fail.verdict == "FAIL"
    assert len(rep_fail.reasons) == 3
