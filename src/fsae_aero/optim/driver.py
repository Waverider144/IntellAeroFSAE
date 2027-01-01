"""Constrained minimization of a joint aerodynamic and structural response."""

from collections.abc import Mapping
from dataclasses import dataclass
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, OptimizeResult, minimize

from .guardrails import (
    GeometricGuardrailSet,
    TrustRegionStepGuard,
    preflight_optimization_audit,
)


@dataclass(frozen=True)
class FSAEConstraintSet:
    """Dimensionless margins, feasible when nonnegative.

    Supply positive deflection magnitudes in mm for the 200 N load on
    225 cm² and for droop at 30 m/s, plus undeformed front height in mm.
    Balance is in percentage points. Supply CD*A in m² and equivalent
    stresses in the same units as stress_allow when those limits are set.
    KS and p-norm operate on ratios to the factored allowable.
    """

    droop_max_mm: float = 6.0
    h_min_mm: float = 0.0
    balance: tuple[float, float] = (42.0, 48.0)
    drag_cap: float | None = None
    stress_allow: float | None = None
    safety_factor: float = 2.0
    aggregation: str = "ks"
    rho: float = 50.0

    def __post_init__(self):
        low, high = self.balance
        limits = [self.droop_max_mm, self.h_min_mm, self.safety_factor, self.rho]
        if not np.isfinite(limits).all() or not 0 <= low < high <= 100:
            raise ValueError("invalid constraint limits")
        if self.droop_max_mm <= 0 or self.h_min_mm < 0 or self.safety_factor < 2:
            raise ValueError(
                "require positive droop limit, nonnegative clearance and SF >= 2"
            )
        for limit in (self.drag_cap, self.stress_allow):
            if limit is not None and not (0 < limit < np.inf):
                raise ValueError("drag and stress limits must be finite and positive")
        if self.aggregation not in ("ks", "p-norm") or self.rho <= 1:
            raise ValueError("use ks or p-norm with rho > 1")

    def _stress(self, stress, jac):
        scale = self.safety_factor / self.stress_allow
        ratios = np.atleast_1d(stress).astype(float) * scale
        if (
            ratios.ndim != 1
            or not ratios.size
            or not np.isfinite(ratios).all()
            or np.any(ratios < 0)
        ):
            raise ValueError("expected nonnegative equivalent stresses")
        peak = ratios.max()
        if self.aggregation == "ks":
            exp = np.exp(self.rho * (ratios - peak))
            value = peak + np.log(exp.sum()) / self.rho
            weights = exp / exp.sum()
        elif peak > 0:
            value = peak * np.sum((ratios / peak) ** self.rho) ** (1 / self.rho)
            weights = (ratios / value) ** (self.rho - 1)
        else:
            value, weights = 0.0, np.zeros_like(ratios)
        grad = None if jac is None else scale * (weights @ np.atleast_2d(jac))
        return value, grad

    def evaluate(self, metrics, gradients=None):
        """Return named margins and, if supplied, their design gradients."""
        margins, rows = {}, {}

        # A single affine expression defines both the slack and its gradient.
        def linear(name, offset, scale, **coefficients):
            margins[name] = (
                float(offset + sum(c * metrics[k] for k, c in coefficients.items()))
                / scale
            )
            if gradients is not None:
                rows[name] = (
                    sum(c * np.asarray(gradients[k]) for k, c in coefficients.items())
                    / scale
                )

        linear("scrutineering", 10, 10, deflection_200N_mm=-1)
        linear("droop", self.droop_max_mm, self.droop_max_mm, droop_30mps_mm=-1)
        linear(
            "clearance",
            -self.h_min_mm,
            self.droop_max_mm,
            h_front_mm=1,
            droop_30mps_mm=-1,
        )
        low, high = self.balance
        linear("front_min", -low, high - low, **{"%Front": 1})
        linear("front_max", high, high - low, **{"%Front": -1})
        if self.drag_cap is not None:
            linear("drag", self.drag_cap, self.drag_cap, **{"CD*A": -1})
        if self.stress_allow is not None:
            jac = None if gradients is None else gradients["stress"]
            value, grad = self._stress(metrics["stress"], jac)
            margins["stress"] = 1 - value
            if gradients is not None:
                rows["stress"] = -grad
        return margins, rows


def _bounds(bounds, x):
    if bounds is None:
        return Bounds(np.full_like(x, -np.inf), np.full_like(x, np.inf))
    if isinstance(bounds, Bounds):
        lb, ub = np.broadcast_to(bounds.lb, x.shape), np.broadcast_to(
            bounds.ub, x.shape
        )
    else:
        if len(bounds) != len(x):
            raise ValueError("expected one bound pair per design variable")
        lb = [a if a is not None else -np.inf for a, _ in bounds]
        ub = [b if b is not None else np.inf for _, b in bounds]
    box = Bounds(lb, ub)
    if not np.all((box.lb <= x) & (x <= box.ub)):
        raise ValueError("initial design must lie within the bounds")
    return box


def _differences(fun, x, values, box):
    """Differentiate all responses together, staying inside variable bounds."""
    jac = np.zeros((values.size, x.size))
    for i, h in enumerate(np.cbrt(np.finfo(float).eps) * np.maximum(1, abs(x))):
        left, right = x.copy(), x.copy()
        left[i] = max(x[i] - h, box.lb[i])
        right[i] = min(x[i] + h, box.ub[i])
        if left[i] < right[i]:
            a = fun(left) if left[i] != x[i] else values
            b = fun(right) if right[i] != x[i] else values
            jac[:, i] = (b - a) / (right[i] - left[i])
    return jac


def _adjoint_enabled(config):
    if isinstance(config, str):
        if config not in ("off", "none", "adjoint"):
            raise ValueError("expected differentiation off or adjoint")
        return config == "adjoint"
    if isinstance(config, Mapping):
        enabled, mode = config["enabled"], config["mode"]
    else:
        enabled, mode = config.enabled, config.mode
    if (enabled, mode) not in ((False, "none"), (True, "adjoint")):
        raise ValueError("inconsistent differentiation settings")
    return enabled


class FSAEAeroStructOptimizer:
    """Minimize model(x, compute_grad=...) with shared response evaluations.

    The model returns a metrics dict containing 'objective' and the inputs
    to FSAEConstraintSet. With compute_grad=True return (metrics, gradients)
    with matching keys and the design axis last. Omit constraints for a
    bounds-only problem. The returned OptimizeResult reports the physical
    objective and gradient, history and best feasible accepted iterate.

    SLSQP enforces margins directly. L-BFGS-B and the optional torch methods
    use inequality augmented Lagrangian updates, with maxiter steps per
    subproblem. Default tolerance is 1e-10 for SciPy and 1e-6 for torch.
    A small normalized interior margin protects active limits
    from solver roundoff. Set margin=0 for problems with no strict interior.
    """

    def __init__(
        self,
        model,
        constraints=None,
        *,
        differentiation="off",
        finite_difference=False,
        robust_weight=0.0,
        tolerance_scales=None,
        guardrails: GeometricGuardrailSet | None = None,
        recipe: str = "custom",
        trust_region_guard: TrustRegionStepGuard | None = None,
        run_preflight: bool = False,
        strict_preflight: bool = False,
    ):
        if robust_weight < 0 or not np.isfinite(robust_weight):
            raise ValueError("robust_weight must be finite and nonnegative")
        self.model = model
        self.constraints = constraints
        self.adjoint = _adjoint_enabled(differentiation)
        self.finite_difference = finite_difference
        self.robust_weight = float(robust_weight)
        self.tolerance_scales = (
            None if tolerance_scales is None else np.asarray(tolerance_scales, dtype=float)
        )
        self.guardrails = guardrails
        self.recipe = str(recipe)
        self.trust_region_guard = trust_region_guard
        self.run_preflight = bool(run_preflight)
        self.strict_preflight = bool(strict_preflight)

    def minimize(
        self,
        x0,
        *,
        bounds=None,
        method="SLSQP",
        maxiter=200,
        tol=None,
        margin=1e-7,
        penalty=10.0,
        max_outer=12,
        lr=None,
    ):
        torch = sys.modules.get("torch")
        if not self.finite_difference:
            if not self.adjoint:
                raise ValueError("--diff off requires explicit finite_difference=True")
            if torch is not None and not torch.is_grad_enabled():
                raise ValueError("adjoint optimization disabled under torch.no_grad()")
        if method not in ("SLSQP", "L-BFGS-B", "Adam", "LBFGS"):
            raise ValueError(f"unsupported optimization method {method}")
        if tol is None:
            tol = 1e-6 if method in ("Adam", "LBFGS") else 1e-10
        if (
            maxiter < 1
            or max_outer < 1
            or penalty <= 0
            or tol <= 0
            or margin < 0
            or not np.isfinite([penalty, tol, margin]).all()
        ):
            raise ValueError("invalid optimizer settings")
        x = np.array(x0, dtype=float, copy=True)
        if x.ndim != 1 or not x.size or not np.isfinite(x).all():
            raise ValueError("expected a finite design vector")
        box = _bounds(bounds, x)
        preflight_report = None
        if self.run_preflight or self.guardrails is not None or self.strict_preflight:
            c_names: list[str] = []
            if self.constraints is not None:
                c_names.extend(["front_min", "droop", "clearance"])
                if getattr(self.constraints, "drag_cap", None) is not None:
                    c_names.append("drag")
            init_verts = self.model.param.eval_surface(x) if hasattr(self.model, "param") else None
            preflight_report = preflight_optimization_audit(
                x,
                box,
                recipe=self.recipe,
                constraints_present=c_names,
                guardrails=self.guardrails,
                verts=init_verts,
                strict=self.strict_preflight,
            )
        start = perf_counter()
        history = []
        best = None
        cached_x = None
        cached = None
        nfev = 0

        def responses(z):
            nonlocal nfev
            nfev += 1
            result = self.model(z, compute_grad=not self.finite_difference)
            metrics, gradients = (result, None) if self.finite_difference else result
            margins, rows = {}, {}
            if self.constraints is not None:
                margins, rows = self.constraints.evaluate(metrics, gradients)
            if self.guardrails is not None and hasattr(self.model, "param"):
                verts_z = self.model.param.eval_surface(z)
                g_margins, g_rows = self.guardrails.evaluate(
                    verts_z,
                    param=self.model.param,
                    x=(None if self.finite_difference else z),
                )
                margins.update(g_margins)
                if not self.finite_difference:
                    rows.update(g_rows)
            values = np.array([metrics["objective"], *margins.values()], dtype=float)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError("expected finite scalar responses")
            if self.finite_difference:
                return values, None, margins
            jac = np.array([gradients["objective"], *rows.values()], dtype=float)
            if jac.shape != (len(values), len(z)) or not np.isfinite(jac).all():
                raise ValueError("invalid response Jacobian")
            return values, jac, margins

        def evaluate(z):
            nonlocal cached_x, cached
            if not np.array_equal(z, cached_x):
                values, jac, margins = responses(z)
                if self.finite_difference:
                    jac = _differences(lambda p: responses(p)[0], z, values, box)
                if self.robust_weight > 0.0:
                    scales = (
                        np.ones_like(z)
                        if self.tolerance_scales is None
                        else np.broadcast_to(self.tolerance_scales, z.shape)
                    )

                    def _raw_grad_norm(p):
                        _, j_p, _ = responses(p)
                        if j_p is None:
                            j_p = _differences(
                                lambda q: responses(q)[0], p, responses(p)[0], box
                            )
                        return np.array(
                            [np.sqrt(np.sum((j_p[0] * scales) ** 2) + 1e-16)],
                            dtype=float,
                        )

                    penalty_val = float(
                        np.sqrt(np.sum((jac[0] * scales) ** 2) + 1e-16)
                    )
                    penalty_jac = _differences(
                        _raw_grad_norm, z, np.array([penalty_val]), box
                    )[0]
                    values = values.copy()
                    jac = jac.copy()
                    values[0] += self.robust_weight * penalty_val
                    jac[0] += self.robust_weight * penalty_jac
                cached_x, cached = z.copy(), (values, jac, margins)
            return cached

        def record(z):
            nonlocal best
            values, jac, margins = evaluate(z)
            entry = dict(
                x=z.tolist(),
                objective=float(values[0]),
                constraints=margins,
                grad_norm=float(np.linalg.norm(jac[0])),
                feasible=bool(np.all(values[1:] >= 0)),
                wall_time=perf_counter() - start,
            )
            if not history or history[-1]["x"] != entry["x"]:
                history.append(entry)
            if entry["feasible"] and (
                best is None or entry["objective"] < best["objective"]
            ):
                best = entry

        record(x)
        multipliers = np.zeros(len(history[0]["constraints"]))
        nit = 0

        def objective(z):
            values, jac, _ = evaluate(z)
            if method == "SLSQP" or not multipliers.size:
                return values[0], jac[0]
            # Project onto nonnegative multipliers for g = margin - slack <= 0.
            active = np.maximum(0, multipliers + penalty * (margin - values[1:]))
            extra = (active @ active - multipliers @ multipliers) / (2 * penalty)
            return values[0] + extra, jac[0] - active @ jac[1:]

        for outer in range(max_outer):
            if method in ("Adam", "LBFGS"):
                # Shrink Adam steps as the penalty stiffens near active limits.
                step_size = lr
                if method == "Adam":
                    step_size = (0.03 if lr is None else lr) * 0.25**outer
                result = _torch_minimize(
                    objective, x, box, method, maxiter, tol, step_size, record
                )
            else:
                constraints = ()
                if method == "SLSQP" and multipliers.size:
                    constraints = dict(
                        type="ineq",
                        fun=lambda z: evaluate(z)[0][1:] - margin,
                        jac=lambda z: evaluate(z)[1][1:],
                    )
                options = dict(maxiter=maxiter, ftol=tol)
                if method == "L-BFGS-B":
                    options.update(gtol=tol, ftol=min(tol, 1e-14), maxls=50)
                result = minimize(
                    objective,
                    x,
                    method=method,
                    jac=True,
                    bounds=box,
                    constraints=constraints,
                    callback=record,
                    options=options,
                )
            x = result.x
            nit += result.get("nit", 0)
            record(x)
            if method == "SLSQP" or not multipliers.size or np.all(box.lb == box.ub):
                break
            violation = margin - evaluate(x)[0][1:]
            residual = np.maximum(violation, -multipliers / penalty)
            if (
                np.max(abs(residual)) <= max(tol, margin * 0.1)
                and history[-1]["feasible"]
            ):
                break
            multipliers = np.maximum(0, multipliers + penalty * violation)
            penalty *= 2
        else:
            result.success = False
            result.message = "Augmented Lagrangian iteration limit reached"

        values, jac, margins = evaluate(x)
        feasible = history[-1]["feasible"]
        if not feasible:
            result.success = False
            result.message = f"Infeasible final design. {result.message}"
        return OptimizeResult(
            x=x,
            fun=values[0],
            jac=jac[0],
            nit=nit,
            nfev=nfev,
            success=bool(result.success),
            message=result.message,
            feasible=feasible,
            constraints=margins,
            history=history,
            best=best,
            preflight=(None if preflight_report is None else preflight_report.to_dict()),
        )


def _torch_minimize(objective, x, box, method, maxiter, tol, lr, record):
    """Projected CPU steps with the same NumPy adjoint as the SciPy paths."""
    import torch
    from .. import compat

    param = torch.nn.Parameter(torch.tensor(x, dtype=torch.float64))
    lower, upper = torch.tensor(box.lb), torch.tensor(box.ub)
    if method == "Adam":
        optimizer = torch.optim.Adam([param], lr=lr)
    else:
        optimizer = torch.optim.LBFGS(
            [param],
            lr=1.0 if lr is None else lr,
            max_iter=1,
            tolerance_grad=tol,
            tolerance_change=0,
        )
    loss = compat.AdjointObjectiveModule(objective)

    def closure():
        optimizer.zero_grad()
        value = loss(param)
        value.backward()
        return value

    for step in range(maxiter + 1):
        z = param.detach().numpy().copy()
        _, grad = objective(z)
        if np.max(abs(z - np.clip(z - grad, box.lb, box.ub))) <= tol:
            return OptimizeResult(
                x=z, nit=step, success=True, message="Projected gradient converged"
            )
        if step == maxiter:
            break
        optimizer.step(closure)
        with torch.no_grad():
            param.clamp_(lower, upper)
        record(param.detach().numpy())
    return OptimizeResult(
        x=z, nit=maxiter, success=False, message="Iteration limit reached"
    )
