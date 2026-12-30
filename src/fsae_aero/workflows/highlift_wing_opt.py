"""Unified-envelope Katz Fig. 4-50 multi-element high-lift 2D wing optimization & Strand Hex-BL Overset verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..geometry import ingest
from ..geometry.hex_bl_gen import StrandHexBLConfig, StrandHexBLMesh, generate_strand_hex_bl
from ..geometry.sdf_field import SignedDistanceField
from ..optim import (
    CamberThicknessCST,
    CompositeAeroStructParam,
    CoupledFSIAdjoint,
    FRRigidAeroAdjoint,
    FSAEAeroStructOptimizer,
    FSAEConstraintSet,
    MultiElementWingParam,
)
from ..overset import OversetCoupledACSolver, OversetZone
from ..physics import kernels
from ..physics.ibm_ac_solver import IBMMesh, build_background_octree
from .fastback import loft
from .optimization import SectionWing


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


def _ibm_to_zone(mesh: IBMMesh, *, mixing_length: float = 0.01) -> OversetZone:
    i, j, f_code, area = mesh.faces
    k = f_code // 2
    dir_axis = (k + 1) * (2 * (f_code % 2) - 1)
    d = 0.5 * (mesh.dx[i] + mesh.dx[j])
    abs_d = np.abs(mesh.sdf_data["phi"])
    if abs(float(mesh.origin[2])) < 1e-12:
        abs_d = np.minimum(abs_d, mesh.centers[:, 2])
    lm = np.minimum(0.41 * abs_d, mixing_length)
    metrics = np.column_stack([area, d, 0.5 * (lm[i] + lm[j])])
    return OversetZone(
        name="background_octree",
        centers=mesh.centers,
        volumes=mesh.volume,
        dx=mesh.dx,
        faces=(i.astype(np.int32), j.astype(np.int32), dir_axis.astype(np.int32), area),
        metrics=metrics,
        boundary=mesh.boundary,
        wall_faces=None,
        outer_boundary_cells=None,
        wall_distance=np.maximum(abs_d, 1e-6),
        priority=0,
        origin=mesh.origin,
    )


def solve_multi_zone_overset_bl(
    element_surfaces: list[ingest.Surface],
    cfg: dict[str, Any],
    plan: dict[str, Any],
    *,
    bg_level: int = 5,
    steps: int = 70,
    turb_model: str | None = None,
    backend: str = "native_cpu",
) -> dict[str, Any]:
    """Generate per-element Strand Hex-BL meshes and solve coupled multi-zone Chimera Overset."""
    combined = ingest.Surface(
        np.vstack([s.triangles for s in element_surfaces]),
        np.concatenate([s.tags for s in element_surfaces]),
    )
    bl_cfg = StrandHexBLConfig(
        n_layers=6,
        first_layer_height=0.0005,
        growth_ratio=1.20,
        max_thickness=0.0045,
        slot_safety_margin=0.0008,
    )
    bl_meshes: list[StrandHexBLMesh] = [generate_strand_hex_bl(s, bl_cfg) for s in element_surfaces]
    sdfs = [SignedDistanceField(s) for s in element_surfaces]

    bg_mesh = build_background_octree(
        combined,
        level=bg_level,
        base_level=2,
        length=0.84,
        origin=(-0.18, -0.42, 0.0),
    )
    bg_zone = _ibm_to_zone(bg_mesh, mixing_length=float(cfg.get("mixing_length", 0.01)))
    fg_zones = [
        bl.to_overset_zone(f"elem_{idx+1}_bl", priority=10 + idx)
        for idx, bl in enumerate(bl_meshes)
    ]

    flow_cfg = dict(
        cfg,
        steps=int(steps),
        farfield=True,
        cfl=float(cfg.get("cfl", 0.45)),
        tolerance=float(cfg.get("tolerance", 1e-6)),
        turb_model=turb_model if turb_model is not None else cfg.get("turb_model", "mixing_length"),
    )
    solver = OversetCoupledACSolver(
        [bg_zone, *fg_zones],
        flow_cfg,
        plan,
        solid_sdfs=sdfs,
        double_fringe=True,
        flux_correction=True,
        local_timestep=True,
        backend=backend,
    )
    res = solver.forward()

    q_inf = max(0.5 * solver.rho * solver.speed**2, 1e-12)
    force = np.asarray(res["forces"], dtype=float)
    cda = float(force[0] / q_inf)
    cla = float(-force[2] / q_inf)
    ld = float(cla / max(abs(cda), 1e-12))

    # Extract per-element midspan surface Cp(x/c) directly from body-fitted BL wall cells
    cp_profiles: list[dict[str, np.ndarray]] = []
    yplus_vals: list[np.ndarray] = []
    for idx, fg in enumerate(fg_zones):
        wf = fg.wall_faces
        assert wf is not None
        st_z = solver.states[idx + 1]
        shear_w = kernels.offwall_wall_model(
            st_z[wf["cell"], 1:],
            wf["normal"],
            wf["distance"],
            solver.rho,
            solver.mu,
            law=solver.law,
            **solver.opts,
        )
        if len(shear_w):
            yplus_vals.append(shear_w[:, 3])
        w_cells = wf["cell"]
        wc_xyz = fg.centers[w_cells]
        mid_mask = np.abs(wc_xyz[:, 1]) <= float(np.min(np.abs(wc_xyz[:, 1])) + 0.08)
        x_m = wc_xyz[mid_mask, 0]
        z_m = wc_xyz[mid_mask, 2]
        n_z = wf["normal"][mid_mask, 2]
        cp_m = 2.0 * st_z[w_cells[mid_mask], 0] / max(solver.speed**2, 1e-12)
        x0_e, x1_e = float(x_m.min()), float(x_m.max())
        xc = (x_m - x0_e) / max(x1_e - x0_e, 1e-9)
        cp_profiles.append({"x": x_m, "z": z_m, "xc": xc, "cp": cp_m, "nz": n_z})

    min_jac = min(float(b.qa["min_jacobian"]) for b in bl_meshes)
    yplus_est = float(np.mean(np.concatenate(yplus_vals))) if yplus_vals else 0.0
    return {
        "kpis": {"CL*A": cla, "CD*A": cda, "L/D": ld},
        "n_cells": sum(z.n_cells for z in [bg_zone, *fg_zones]),
        "bl_cells": sum(z.n_cells for z in fg_zones),
        "bg_cells": bg_zone.n_cells,
        "orphan_cells": int(res["orphan_count"]),
        "min_jacobian": min_jac,
        "yplus_est": yplus_est,
        "residual": float(res["residual"]),
        "cp_profiles": cp_profiles,
        "bl_meshes": bl_meshes,
        "solver": solver,
        "turbulence": res.get("turbulence"),
    }


def run_highlift_2d_overset_opt(
    cfg: dict[str, Any],
    plan: dict[str, Any],
    *,
    backend: str = "native_cpu",
    maxiter: int = 12,
) -> dict[str, Any]:
    """Optimize unified-envelope wing with CamberThicknessCST FSI-AD & verify on 4-zone Strand Hex-BL Overset."""
    setup = build_unified_envelope_wing(
        span=float(cfg["fsi"]["structure"]["span"]),
        n_points=14,
    )
    solver = SectionWing(
        cfg,
        dict(plan, extension_precision="f64"),
        backend,
        surface=setup.surface,
    )
    solver.domain.update(length=0.72, origin=(-0.15, -0.34, 0.0), level=5, base_level=5)
    points = setup.param.eval_surface(setup.x0[:-1])
    solver.triangles = cKDTree(points).query(setup.surface.triangles)[1]
    solver.section = True
    pairs = np.arange(len(points)).reshape(3, 2, -1)[:, ::-1].ravel()
    order = cKDTree(np.unique(setup.surface.triangles.reshape(-1, 3), axis=0)).query(points)[1]
    H = solver.mapper.H[order]
    solver.mapper.H = 0.5 * (H + H[pairs])

    composite = CompositeAeroStructParam(setup.param, 1, powers=3)
    model = CoupledFSIAdjoint(
        solver,
        composite,
        rear_area=float(cfg["optimization"].get("rear_area", 0.158)),
    )

    init_cutcell = model(setup.x0, compute_grad=False)
    drag_cap = 1.18 * float(init_cutcell["CD*A"])
    limits = FSAEConstraintSet(
        droop_max_mm=8.0,
        h_min_mm=5.0,
        stress_allow=solver.wing.sigma_allow,
        drag_cap=drag_cap,
    )

    half = 0.5 * (setup.hi - setup.lo)
    active = half > 0
    mid = 0.5 * (setup.lo + setup.hi)
    z0 = np.where(active, (setup.x0 - mid) / np.maximum(half, 1e-12), 0.0)
    history: list[dict[str, float]] = []

    def map_z(z: np.ndarray) -> np.ndarray:
        trial = setup.x0.copy()
        trial[active] = mid[active] + half[active] * z
        return trial

    def responses(z: np.ndarray, compute_grad: bool) -> Any:
        x_cur = map_z(z)
        out = model(x_cur, compute_grad=compute_grad)
        if not compute_grad:
            return dict(out, objective=out["objective"] * 1000.0)
        values, grad = out
        history.append(dict(values))
        rows = {k: (g * half)[active] for k, g in grad.items()}
        values_s = dict(values, objective=values["objective"] * 1000.0)
        rows["objective"] = rows["objective"] * 1000.0
        return values_s, rows

    opt = FSAEAeroStructOptimizer(responses, limits, differentiation="adjoint")
    res = opt.minimize(
        z0[active],
        bounds=[(-1.0, 1.0)] * int(active.sum()),
        method="SLSQP",
        maxiter=maxiter,
        tol=1e-6,
    )
    x_fin = map_z(res.x)
    fin_cutcell = model(x_fin, compute_grad=False)

    opt_pts = setup.param.eval_surface(x_fin[:-1])
    opt_el_surfs = _split_element_surfaces(opt_pts, len(setup.elements))

    overset_init = solve_multi_zone_overset_bl(setup.element_surfaces, cfg, plan, backend=backend)
    overset_opt = solve_multi_zone_overset_bl(opt_el_surfs, cfg, plan, backend=backend)

    return {
        "setup": setup,
        "x_fin": x_fin,
        "init_cutcell": init_cutcell,
        "fin_cutcell": fin_cutcell,
        "history": history,
        "slsqp_success": bool(res.success),
        "slsqp_message": str(res.message),
        "overset_init": overset_init,
        "overset_opt": overset_opt,
        "opt_el_surfs": opt_el_surfs,
    }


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
