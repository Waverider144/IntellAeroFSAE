"""OEM multi-point aerodynamic objectives (WAD, axle lift split) & cooling/balance constraints."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class YawQuadraturePoint:
    """One operating yaw sample and normalized quadrature weight."""

    yaw_deg: float
    weight: float
    dynamic_pressure_ratio: float = 1.0


class WindAveragedDragEvaluator:
    """SAE J1252 (6-point azimuth) and OEM discrete-yaw Wind-Averaged Drag (WAD) evaluator."""

    def __init__(
        self,
        mode: str = "oem_3pt",
        *,
        yaw_deg: Sequence[float] = (0.0, 5.0, 10.0),
        weights: Sequence[float] = (0.50, 0.35, 0.15),
        v_road_mps: float = 27.78,
        v_wind_mps: float = 3.129,
        symmetric: bool = True,
    ) -> None:
        m = str(mode or "oem_3pt").strip().lower()
        if m not in ("oem_3pt", "sae_j1252_6pt", "sae_j1252"):
            raise ValueError(f"Unsupported WAD mode {mode!r}; expected 'oem_3pt' or 'sae_j1252_6pt'")
        self.mode = "sae_j1252_6pt" if m in ("sae_j1252_6pt", "sae_j1252") else "oem_3pt"
        self.v_road_mps = float(v_road_mps)
        self.v_wind_mps = float(v_wind_mps)
        self.symmetric = bool(symmetric)
        if self.v_road_mps <= 0.0 or not math.isfinite(self.v_road_mps):
            raise ValueError("v_road_mps must be finite and positive")
        if self.v_wind_mps < 0.0 or not math.isfinite(self.v_wind_mps):
            raise ValueError("v_wind_mps must be finite and non-negative")

        pts: list[YawQuadraturePoint] = []
        if self.mode == "sae_j1252_6pt":
            r = self.v_wind_mps / self.v_road_mps
            phis_deg = (15.0, 45.0, 75.0, 105.0, 135.0, 165.0)
            for phi_d in phis_deg:
                phi = math.radians(phi_d)
                m_ratio = 1.0 + r * r + 2.0 * r * math.cos(phi)
                psi_rad = math.atan2(r * math.sin(phi), 1.0 + r * math.cos(phi))
                psi_deg = math.degrees(psi_rad)
                if self.symmetric or abs(psi_deg) < 1e-12:
                    pts.append(YawQuadraturePoint(psi_deg, m_ratio / 6.0, m_ratio))
                else:
                    pts.append(YawQuadraturePoint(psi_deg, m_ratio / 12.0, m_ratio))
                    pts.append(YawQuadraturePoint(-psi_deg, m_ratio / 12.0, m_ratio))
        else:
            y_arr = [float(y) for y in yaw_deg]
            w_arr = [float(w) for w in weights]
            if len(y_arr) != len(w_arr) or not y_arr:
                raise ValueError("yaw_deg and weights must have matching non-empty length")
            w_sum = sum(w_arr)
            if w_sum <= 0.0 or any(w < 0.0 or not math.isfinite(w) for w in w_arr):
                raise ValueError("WAD weights must be finite, non-negative, and sum > 0")
            for yd, wv in zip(y_arr, w_arr):
                wn = wv / w_sum
                if self.symmetric or abs(yd) < 1e-12:
                    pts.append(YawQuadraturePoint(yd, wn, 1.0))
                else:
                    pts.append(YawQuadraturePoint(yd, 0.5 * wn, 1.0))
                    pts.append(YawQuadraturePoint(-yd, 0.5 * wn, 1.0))
        self.points: tuple[YawQuadraturePoint, ...] = tuple(pts)

    @staticmethod
    def _extract_cd_grad(out: Any, compute_grad: bool) -> tuple[float, np.ndarray | None]:
        if isinstance(out, tuple) and len(out) == 2:
            m_raw, g_raw = out
            cd_val = float(
                m_raw.get("CD", m_raw.get("CD*A", m_raw.get("objective")))
                if isinstance(m_raw, Mapping)
                else m_raw
            )
            if not compute_grad:
                return cd_val, None
            g_arr = (
                g_raw.get("CD", g_raw.get("CD*A", g_raw.get("objective")))
                if isinstance(g_raw, Mapping)
                else g_raw
            )
            return cd_val, np.asarray(g_arr, dtype=np.float64)
        cd_val = float(
            out.get("CD", out.get("CD*A", out.get("objective")))
            if isinstance(out, Mapping)
            else out
        )
        return cd_val, None

    def evaluate(
        self,
        eval_fn: Callable[..., Any],
        x: np.ndarray,
        *,
        compute_grad: bool = False,
    ) -> dict[str, Any]:
        """Evaluate WAD (and weighted adjoint gradient if ``compute_grad=True``)."""
        x_arr = np.asarray(x, dtype=np.float64)
        cd_wad = 0.0
        grad_wad: np.ndarray | None = np.zeros_like(x_arr) if compute_grad else None
        per_yaw: list[dict[str, float]] = []

        for pt in self.points:
            try:
                out = eval_fn(x_arr, pt.yaw_deg, compute_grad=compute_grad)
            except TypeError:
                out = eval_fn(x_arr, pt.yaw_deg)
            cd_i, g_i = self._extract_cd_grad(out, compute_grad)
            cd_wad += pt.weight * cd_i
            if compute_grad and g_i is not None and grad_wad is not None:
                grad_wad += pt.weight * g_i
            per_yaw.append({"yaw_deg": pt.yaw_deg, "weight": pt.weight, "CD": cd_i})

        res: dict[str, Any] = {
            "mode": self.mode,
            "CD_wad": float(cd_wad),
            "per_yaw": per_yaw,
        }
        if compute_grad:
            res["grad_CD_wad"] = grad_wad
        return res


def compute_axle_lift_split(
    cl: float,
    cm: float,
    wheelbase_m: float,
    *,
    x_ref_from_front_m: float | None = None,
    l_ref_m: float | None = None,
    nose_up_positive: bool = True,
) -> dict[str, float]:
    """Split total lift ``CL`` and pitching moment ``CM`` into front/rear axle lift ``CL_f, CL_r``."""
    wb = float(wheelbase_m)
    if wb <= 0.0 or not math.isfinite(wb):
        raise ValueError(f"wheelbase_m must be finite and positive, got {wheelbase_m}")
    a = 0.5 * wb if x_ref_from_front_m is None else float(x_ref_from_front_m)
    b = wb - a
    l_ref = wb if l_ref_m is None else float(l_ref_m)
    sgn = 1.0 if nose_up_positive else -1.0
    cm_term = sgn * (l_ref / wb) * float(cm)
    cl_f = (b / wb) * float(cl) + cm_term
    cl_r = (a / wb) * float(cl) - cm_term
    ab_f = cl_f / float(cl) if abs(cl) > 1e-12 else 0.5
    return {"CL_f": float(cl_f), "CL_r": float(cl_r), "AB_f": float(ab_f)}


def axle_lift_split_gradients(
    dcl: np.ndarray,
    dcm: np.ndarray,
    wheelbase_m: float,
    *,
    x_ref_from_front_m: float | None = None,
    l_ref_m: float | None = None,
    nose_up_positive: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return linear design gradients ``(grad_CL_f, grad_CL_r)`` matching ``compute_axle_lift_split``."""
    wb = float(wheelbase_m)
    if wb <= 0.0 or not math.isfinite(wb):
        raise ValueError(f"wheelbase_m must be finite and positive, got {wheelbase_m}")
    a = 0.5 * wb if x_ref_from_front_m is None else float(x_ref_from_front_m)
    b = wb - a
    l_ref = wb if l_ref_m is None else float(l_ref_m)
    sgn = 1.0 if nose_up_positive else -1.0
    g_cl = np.asarray(dcl, dtype=np.float64)
    g_cm = np.asarray(dcm, dtype=np.float64)
    term = sgn * (l_ref / wb) * g_cm
    return (b / wb) * g_cl + term, (a / wb) * g_cl - term


@dataclass(frozen=True)
class OEMConstraintSet:
    """Dimensionless OEM aerodynamic balance & cooling airflow constraints (>= 0 feasible)."""

    cl_f_bounds: tuple[float, float] | None = None
    cl_r_bounds: tuple[float, float] | None = None
    m_dot_rad_min: float | None = None
    gamma_rad_min: float | None = None
    drag_cap: float | None = None

    def constraint_names(self) -> list[str]:
        names: list[str] = []
        if self.cl_f_bounds is not None:
            names.extend(["cl_f_min", "cl_f_max"])
        if self.cl_r_bounds is not None:
            names.extend(["cl_r_min", "cl_r_max"])
        if self.m_dot_rad_min is not None:
            names.append("m_dot_rad_min")
        if self.gamma_rad_min is not None:
            names.append("gamma_rad_min")
        if self.drag_cap is not None:
            names.append("drag")
        return names

    def evaluate(
        self,
        metrics: Mapping[str, float],
        gradients: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Evaluate dimensionless OEM balance, cooling mass-flow, uniformity & drag margins."""
        margins: dict[str, float] = {}
        rows: dict[str, np.ndarray] = {}

        def _add(name: str, val: float, scale: float, key: str, sign: float) -> None:
            s = max(float(scale), 1e-4)
            margins[name] = float(val / s)
            if gradients is not None and key in gradients:
                rows[name] = sign * np.asarray(gradients[key], dtype=np.float64) / s

        if self.cl_f_bounds is not None:
            lo, hi = float(self.cl_f_bounds[0]), float(self.cl_f_bounds[1])
            span = max(hi - lo, 0.05)
            clf = float(metrics["CL_f"])
            _add("cl_f_min", clf - lo, span, "CL_f", 1.0)
            _add("cl_f_max", hi - clf, span, "CL_f", -1.0)

        if self.cl_r_bounds is not None:
            lo, hi = float(self.cl_r_bounds[0]), float(self.cl_r_bounds[1])
            span = max(hi - lo, 0.05)
            clr = float(metrics["CL_r"])
            _add("cl_r_min", clr - lo, span, "CL_r", 1.0)
            _add("cl_r_max", hi - clr, span, "CL_r", -1.0)

        if self.m_dot_rad_min is not None:
            mmin = float(self.m_dot_rad_min)
            mdot = float(metrics["m_dot_rad"])
            _add("m_dot_rad_min", mdot - mmin, max(abs(mmin), 0.1), "m_dot_rad", 1.0)

        if self.gamma_rad_min is not None:
            gmin = float(self.gamma_rad_min)
            gam = float(metrics["gamma_rad"])
            _add("gamma_rad_min", gam - gmin, max(1.0 - gmin, 0.1), "gamma_rad", 1.0)

        if self.drag_cap is not None:
            dkey = "CD_wad" if "CD_wad" in metrics else ("CD" if "CD" in metrics else "CD*A")
            dcap = float(self.drag_cap)
            _add("drag", dcap - float(metrics[dkey]), max(dcap, 1e-3), dkey, -1.0)

        return margins, rows
