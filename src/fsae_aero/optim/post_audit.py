"""Phase P3 post-optimization anti-exploit audit gate and engineering sign-off checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np


@dataclass
class PostOptAuditReport:
    """Consolidated post-optimization anti-exploit verification report."""

    verdict: Literal["PASS", "WARN", "FAIL"]
    cross_fidelity: dict[str, Any] = field(default_factory=dict)
    off_design: dict[str, Any] = field(default_factory=dict)
    manufacturing_cliff: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dictionary representation."""
        return asdict(self)


def cross_fidelity_verify(
    baseline_hi: float,
    opt_hi: float,
    *,
    coarse_gain: float,
    min_retention: float = 0.70,
    minimize: bool = True,
) -> dict[str, Any]:
    """Verify high-fidelity re-evaluation retains coarse/medium optimization gain.

    Guards against false optima caused by under-resolved cut-cell or low-p
    artifacts that disappear or reverse sign when re-evaluated on higher fidelity.
    """
    b_hi = float(baseline_hi)
    o_hi = float(opt_hi)
    c_gain = float(coarse_gain)
    hi_gain = (b_hi - o_hi) if minimize else (o_hi - b_hi)

    if c_gain > 1e-12:
        retention = hi_gain / c_gain
        if hi_gain <= 0.0:
            status = "FAIL"
            passed = False
        elif retention < float(min_retention):
            status = "WARN"
            passed = False
        else:
            status = "PASS"
            passed = True
    else:
        retention = 1.0 if hi_gain > 0.0 else 0.0
        status = "PASS" if hi_gain > 0.0 else "FAIL"
        passed = status == "PASS"

    return {
        "baseline_hi": b_hi,
        "opt_hi": o_hi,
        "coarse_gain": c_gain,
        "hi_gain": float(hi_gain),
        "retention": float(retention),
        "min_retention": float(min_retention),
        "passed": bool(passed),
        "status": status,
    }


def off_design_polar_audit(
    eval_polar_fn: Callable[[np.ndarray, Mapping[str, Any]], float],
    baseline_x: np.ndarray,
    opt_x: np.ndarray,
    *,
    operating_points: Sequence[dict[str, Any]],
    max_regression_frac: float = 0.25,
    minimize: bool = True,
) -> dict[str, Any]:
    """Audit optimized design across off-design yaw, ride-height, or pitch polar points.

    Guards against single-point overfitting where a tiny gain at the design point
    creates a severe stall or drag cliff at nearby off-design conditions.
    """
    x0 = np.asarray(baseline_x, dtype=np.float64)
    x_opt = np.asarray(opt_x, dtype=np.float64)
    if not operating_points:
        raise ValueError("operating_points must contain at least one operating condition")

    per_point: list[dict[str, Any]] = []
    worst_reg = 0.0
    worst_point: dict[str, Any] | None = None

    for op in operating_points:
        b_val = float(eval_polar_fn(x0, op))
        o_val = float(eval_polar_fn(x_opt, op))
        gain = (b_val - o_val) if minimize else (o_val - b_val)
        reg_frac = abs(gain) / max(abs(b_val), 1e-12) if gain < 0.0 else 0.0
        row = {
            "operating_point": dict(op),
            "baseline": b_val,
            "optimized": o_val,
            "gain": float(gain),
            "regression_frac": float(reg_frac),
        }
        per_point.append(row)
        if reg_frac >= worst_reg:
            worst_reg = float(reg_frac)
            worst_point = dict(op)

    passed = worst_reg <= float(max_regression_frac)
    status = "PASS" if passed else "FAIL"
    return {
        "n_points": len(per_point),
        "max_regression_frac": float(max_regression_frac),
        "worst_regression_frac": float(worst_reg),
        "worst_point": worst_point,
        "per_point": per_point,
        "passed": bool(passed),
        "status": status,
    }


def manufacturing_cliff_audit(
    grad_x: np.ndarray,
    tol_sigma_x: np.ndarray,
    *,
    net_gain: float,
    max_sigma_to_gain: float = 0.50,
) -> dict[str, Any]:
    """Compare RSS 1-sigma manufacturing scatter against predicted optimization net gain.

    Guards against cliff optima whose nominal improvement sits inside routine
    fabrication/assembly tolerance bands (1*sigma = sqrt(sum((g_i * tol_i)^2))).
    """
    g = np.asarray(grad_x, dtype=np.float64).ravel()
    sig = np.asarray(tol_sigma_x, dtype=np.float64).ravel()
    if g.shape != sig.shape:
        raise ValueError(f"Shape mismatch: grad_x {g.shape} vs tol_sigma_x {sig.shape}")
    if np.any(sig < 0.0):
        raise ValueError("tol_sigma_x must be non-negative")

    sigma_1 = float(np.sqrt(np.sum((g * sig) ** 2)))
    gain_val = float(net_gain)
    if gain_val <= 0.0:
        sigma_to_gain = float("inf") if sigma_1 > 0.0 else 1.0
        status = "FAIL"
        passed = False
    else:
        sigma_to_gain = sigma_1 / max(abs(gain_val), 1e-12)
        if sigma_to_gain > 1.0:
            status = "FAIL"
            passed = False
        elif sigma_to_gain > float(max_sigma_to_gain):
            status = "WARN"
            passed = False
        else:
            status = "PASS"
            passed = True

    return {
        "sigma_1": float(sigma_1),
        "net_gain": gain_val,
        "sigma_to_gain": float(sigma_to_gain),
        "max_sigma_to_gain": float(max_sigma_to_gain),
        "passed": bool(passed),
        "status": status,
    }


def run_post_opt_audit(
    *,
    cross_fidelity: Mapping[str, Any] | None = None,
    off_design: Mapping[str, Any] | None = None,
    manufacturing_cliff: Mapping[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> PostOptAuditReport:
    """Aggregate cross-fidelity, off-design polar, and manufacturing cliff audits."""
    cf = dict(cross_fidelity or {})
    od = dict(off_design or {})
    mc = dict(manufacturing_cliff or {})

    statuses: list[str] = []
    reasons: list[str] = []

    if cf:
        st = str(cf.get("status", "PASS" if cf.get("passed", True) else "FAIL")).upper()
        statuses.append(st)
        if st == "FAIL":
            reasons.append(
                f"Cross-fidelity sign reversal or zero gain (hi_gain={cf.get('hi_gain', 0.0):.4g}, "
                f"coarse_gain={cf.get('coarse_gain', 0.0):.4g})."
            )
        elif st == "WARN":
            reasons.append(
                f"Low cross-fidelity retention={cf.get('retention', 0.0):.3f} < "
                f"{cf.get('min_retention', 0.70):.2f}."
            )

    if od:
        st = str(od.get("status", "PASS" if od.get("passed", True) else "FAIL")).upper()
        statuses.append(st)
        if st != "PASS":
            reasons.append(
                f"Off-design polar regression={od.get('worst_regression_frac', 0.0):.3f} exceeds "
                f"{od.get('max_regression_frac', 0.25):.2f} at {od.get('worst_point')}."
            )

    if mc:
        st = str(mc.get("status", "PASS" if mc.get("passed", True) else "FAIL")).upper()
        statuses.append(st)
        if st != "PASS":
            reasons.append(
                f"Manufacturing 1-sigma/net-gain ratio={mc.get('sigma_to_gain', 0.0):.3f} exceeds "
                f"{mc.get('max_sigma_to_gain', 0.50):.2f} threshold."
            )

    if any(s == "FAIL" for s in statuses):
        verdict: Literal["PASS", "WARN", "FAIL"] = "FAIL"
    elif any(s == "WARN" for s in statuses):
        verdict = "WARN"
    else:
        verdict = "PASS"
        if not reasons:
            reasons.append("All active post-optimization anti-exploit checks passed.")

    report = PostOptAuditReport(
        verdict=verdict,
        cross_fidelity=cf,
        off_design=od,
        manufacturing_cliff=mc,
        reasons=reasons,
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report
