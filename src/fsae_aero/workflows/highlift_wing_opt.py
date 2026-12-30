"""Unified-envelope Katz Fig. 4-50 multi-element high-lift 2D wing optimization & Strand Hex-BL Overset verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..geometry import ingest
from ..optim import (
    CamberThicknessCST,
    FRRigidAeroAdjoint,
    FSAEAeroStructOptimizer,
    MultiElementWingParam,
)
from .fastback import loft


@dataclass
class UnifiedWingSetup:
    """Parametric multi-element unified-envelope wing with safe slot bounds."""

    surface: ingest.Surface
    element_surfaces: list[ingest.Surface]
    param: MultiElementWingParam
    elements: list[CamberThicknessCST]
    x0: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    specs: list[tuple[float, float, float, float]]


def _split_element_surfaces(points: np.ndarray, n_elements: int) -> list[ingest.Surface]:
    pts = points.reshape(n_elements, 2, -1, 3)
    return [ingest.from_triangles(loft(pts[i]), f"elem_{i+1}") for i in range(n_elements)]


def build_unified_envelope_wing(
    *, span: float = 0.55, n_points: int = 14
) -> UnifiedWingSetup:
    """Construct a 3-element unified curved-envelope racing wing (positive overlap, converging slots)."""
    # (chord, aoa_deg, x_le, z_le, wc, wt, te_thick)
    raw_specs = [
        (0.22, 6.8,  0.000, 0.048, [-0.21, -0.34, -0.30, -0.17], [0.29, 0.30, 0.21], 0.0020),
        (0.13, 20.5, 0.212, 0.087, [-0.22, -0.36, -0.31, -0.17], [0.28, 0.28, 0.20], 0.0018),
        (0.09, 35.5, 0.328, 0.142, [-0.19, -0.32, -0.28, -0.15], [0.27, 0.27, 0.19], 0.0016),
    ]
    elements: list[CamberThicknessCST] = []
    design: list[float] = []
    lo_list: list[float] = []
    hi_list: list[float] = []
    specs: list[tuple[float, float, float, float]] = []

    for chord, aoa_deg, x_le, z_le, wc, wt, te in raw_specs:
        sec = CamberThicknessCST(
            4,
            3,
            chord=chord,
            n_points=n_points,
            span_stations=[-span / 2.0, span / 2.0],
            min_thickness_ratio=0.075,
        )
        x_sec = np.r_[wc, wt, te]
        lo_s, hi_s = sec.safe_bounds(
            x_sec,
            camber_radius=0.14,
            thickness_radius=0.05,
            te_radius=0.0,
            min_t_weight=0.16,
        )
        elements.append(sec)
        design.extend(x_sec.tolist())
        lo_list.extend(lo_s.tolist())
        hi_list.extend(hi_s.tolist())

        rig0 = np.array([-np.deg2rad(aoa_deg), z_le, -x_le])
        rig_r = np.array([0.022, 0.0020, 0.0030])  # optimize camber primarily while preserving converging slots
        design.extend(rig0.tolist())
        lo_list.extend((rig0 - rig_r).tolist())
        hi_list.extend((rig0 + rig_r).tolist())
        specs.append((chord, aoa_deg, x_le, z_le))

    param = MultiElementWingParam(elements, np.zeros((3, 3)))
    points = param.eval_surface(design)
    el_surfs = _split_element_surfaces(points, len(elements))
    combined = ingest.Surface(
        np.vstack([s.triangles for s in el_surfs]),
        np.concatenate([s.tags for s in el_surfs]),
    )
    x0 = np.r_[design, 0.85]
    lo = np.r_[lo_list, 0.72]
    hi = np.r_[hi_list, 0.99]
    return UnifiedWingSetup(
        surface=combined,
        element_surfaces=el_surfs,
        param=param,
        elements=elements,
        x0=x0,
        lo=lo,
        hi=hi,
        specs=specs,
    )


def run_fr_highlift_optimization(
    cfg: dict[str, Any],
    plan: dict[str, Any],
    *,
    p_init: int = 2,
    init_level: int = 2,
    max_level: int = 3,
    maxiter: int = 3,
    backend: str = "native_cpu",
) -> dict[str, Any]:
    """Optimize the Katz unified-envelope 3-element wing using smooth SDF FR adjoint (p >= 2)."""
    setup = build_unified_envelope_wing(
        span=float(cfg["fsi"]["structure"]["span"]),
        n_points=14,
    )
    x0 = setup.x0[:-1].copy()
    lo = setup.lo[:-1].copy()
    hi = setup.hi[:-1].copy()
    nodes, ids = np.unique(setup.surface.triangles.reshape(-1, 3), axis=0, return_inverse=True)
    triangles = ids.reshape(-1, 3)

    # Map vertex order between MultiElementWingParam.eval_surface and unique nodes
    eval0 = setup.param.eval_surface(x0)
    map_idx = cKDTree(eval0).query(nodes)[1]

    class _IndexedParam:
        def eval_surface(self, x: np.ndarray) -> np.ndarray:
            return setup.param.eval_surface(x)[map_idx]

        def vjp(self, x: np.ndarray, grad_verts: np.ndarray) -> np.ndarray:
            full_g = np.zeros_like(eval0)
            np.add.at(full_g, map_idx, grad_verts)
            return setup.param.vjp(x, full_g)

    model = FRRigidAeroAdjoint(
        nodes,
        triangles,
        setup.surface.tags,
        _IndexedParam(),
        cfg,
        plan,
        backend,
        domain={"level": init_level, "length": 0.72, "origin": (-0.15, -0.34, 0.0)},
        p_init=max(2, int(p_init)),
        init_level=init_level,
        max_level=max_level,
    )
    init_metrics = model.forward(x0)
    half = 0.5 * (hi - lo)
    active = half > 0
    mid = 0.5 * (lo + hi)
    z0 = np.where(active, (x0 - mid) / np.maximum(half, 1e-12), 0.0)
    history: list[dict[str, float]] = []

    def map_z(z: np.ndarray) -> np.ndarray:
        trial = x0.copy()
        trial[active] = mid[active] + half[active] * z
        return trial

    def responses(z: np.ndarray, compute_grad: bool) -> Any:
        out = model(map_z(z), compute_grad=compute_grad)
        if not compute_grad:
            return dict(out, objective=out["objective"] * 1000.0)
        values, grad = out
        history.append(dict(values))
        rows = {k: (g * half)[active] for k, g in grad.items()}
        values_s = dict(values, objective=values["objective"] * 1000.0)
        rows["objective"] = rows["objective"] * 1000.0
        return values_s, rows

    opt = FSAEAeroStructOptimizer(responses, constraints=None, differentiation="adjoint")
    res = opt.minimize(
        z0[active],
        bounds=[(-1.0, 1.0)] * int(active.sum()),
        method="SLSQP",
        maxiter=max(1, int(maxiter)),
        tol=1e-6,
    )
    x_fin = map_z(res.x)
    fin_metrics = model.forward(x_fin)
    return {
        "setup": setup,
        "p_order": max(2, int(p_init)),
        "x_fin": x_fin,
        "init_fr": init_metrics,
        "fin_fr": fin_metrics,
        "history": history,
        "slsqp_success": bool(res.success),
        "slsqp_message": str(res.message),
        "n_elem": int(model.fluid.n_elem) if model.fluid is not None else 0,
        "total_dofs": int(model.fluid.total_dofs) if model.fluid is not None else 0,
    }
