"""Local CAD component parametric adjoint optimization (FFDCage & Rigid Rig) + STL/VTU export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..geometry.components import MaskedComponentParam, select_component_box, write_stl
from ..geometry.ingest import Surface, load as load_surface
from ..optim import (
    AdjointVariableScreener,
    ConstrainedKrigingEGO,
    FFDCage,
    FRRigidAeroAdjoint,
    FSAEAeroStructOptimizer,
    GeometricGuardrailSet,
    KeepOutEnvelopeConstraint,
    TrustRegionStepGuard,
    evaluate_curvature_limit,
    sobolev_smooth_class_a,
)
from .report import write_vtu


def optimize_cad_component(
    surface: Surface,
    cfg: dict[str, Any],
    plan: dict[str, Any],
    backend: str = "native_cpu",
    *,
    region: str = "front_wing",
    mode: str = "ffd",
    bounds: Any = None,
    ffd_shape: tuple[int, int, int] = (2, 3, 2),
    symmetry_axis: int | None = 1,
    maxiter: int = 5,
    linear_solver: str = "auto",
    solver_backend: str = "fr",
    p_init: int = 2,
    recipe: str = "fsae_downforce",
    opt_strategy: str = "adjoint_sqp",
    wad_mode: str = "off",
    keepout_stl: Path | str | None = None,
    frozen_tags: Sequence[str] | None = None,
    max_step_mm: float = 5.0,
    strict_preflight: bool = False,
    output_dir: Path | str | None = None,
    max_wall_sec: float | None = None,
) -> dict[str, Any]:
    """Run pure-fluid discrete adjoint, screened EGO, or Class-A sensitivity mapping on external CAD."""
    if mode not in ("ffd", "rigid_rig"):
        raise ValueError(f"Unsupported CAD optimization mode '{mode}'; expected 'ffd' or 'rigid_rig'")
    if solver_backend not in ("fr", "auto"):
        raise ValueError(f"Unsupported solver_backend '{solver_backend}'; expected 'fr'")
    if opt_strategy not in ("adjoint_sqp", "adjoint_ego", "sensitivity_map_only"):
        raise ValueError(f"Unsupported opt_strategy {opt_strategy!r}")
    nodes, ids = np.unique(surface.triangles.reshape(-1, 3), axis=0, return_inverse=True)
    triangles = ids.reshape(-1, 3)

    sel = select_component_box(nodes, triangles, region=region, bounds=bounds)
    box = sel["bounds"]
    mask = sel["vertex_mask"]
    matched = sel["components"]

    lo = nodes.min(0)
    hi = nodes.max(0)
    span_max = float(np.max(hi - lo))
    level = int(cfg.get("fsi", {}).get("level", 3))
    length = max(2.2 * span_max, 0.68)
    origin = (
        float(lo[0] - 0.35 * length),
        float(0.5 * (lo[1] + hi[1]) - 0.5 * length),
        0.0,
    )
    domain = {"level": level, "length": length, "origin": origin}

    # Build parameterization & physical bounds
    min_clr = float(nodes[:, 2].min())
    max_dz_down = max(0.002, min_clr - 0.004)
    if mode == "ffd":
        param: Any = FFDCage(nodes, box, ffd_shape, symmetry_axis=symmetry_axis)
        x0 = np.zeros(param.n_design, dtype=float)
        # Displacements in (nx, ny, nz, 3) flattened: tighter downward limit to avoid ground hit
        lim = np.tile([0.025, 0.025, 0.025], param.n_design // 3)
        lim_lo = np.tile([-0.025, -0.025, -min(0.025, max_dz_down)], param.n_design // 3)
        var_bounds = list(zip(lim_lo.tolist(), lim.tolist()))
    else:
        if matched:
            groups = [c["vertex_indices"] for c in matched[:2]]
            pivots = np.vstack([c["centroid"] for c in matched[:2]])
        elif np.any(mask):
            idx = np.flatnonzero(mask)
            groups = [idx]
            pivots = np.atleast_2d(nodes[idx].mean(0))
        else:
            raise ValueError(f"No vertices found inside selected region '{region}'")
        param = MaskedComponentParam(nodes, groups, pivots)
        x0 = np.zeros(param.n_design, dtype=float)
        var_bounds = []
        max_rad = float(np.deg2rad(6.0))
        for _ in range(len(groups)):
            var_bounds.extend(
                [
                    (-max_rad, max_rad),
                    (-min(0.015, max_dz_down), 0.015),
                    (-0.020, 0.020),
                ]
            )

    model = FRRigidAeroAdjoint(
        nodes,
        triangles,
        surface.tags,
        param,
        cfg,
        plan,
        backend,
        domain=domain,
        p_init=max(2, int(p_init)),
        init_level=level,
        max_level=level,
        linear_solver=linear_solver,
        max_wall_sec=max_wall_sec,
    )
    # P0 geometric & packaging guardrails + trust-region cap
    base_curv_m, _ = evaluate_curvature_limit(nodes, triangles, max_mean_curvature=100.0)
    base_h_est = 100.0 * (1.0 - base_curv_m["curvature_max"])
    curv_cap = max(200.0, 2.5 * max(base_h_est, 1.0))
    keepouts: list[KeepOutEnvelopeConstraint] = []
    if keepout_stl is not None:
        ko_surf = load_surface(keepout_stl, units="auto", ride_height=None, orient=False)
        keepouts.append(KeepOutEnvelopeConstraint(ko_surf, clearance_m=0.002, name="keepout_envelope"))
    guardrails = GeometricGuardrailSet(
        triangles=triangles,
        max_mean_curvature=curv_cap,
        keepout_constraints=keepouts,
        keepout_mask=mask if keepouts else None,
    )
    step_guard = TrustRegionStepGuard(max_step_disp_m=max(float(max_step_mm), 0.1) * 1e-3)
    frozen_mask = ~mask
    if frozen_tags:
        ft_set = {str(t).strip() for t in frozen_tags}
        tri_frozen = np.array([str(t).strip() in ft_set for t in surface.tags], dtype=bool)
        if np.any(tri_frozen):
            frozen_v_idx = np.unique(triangles[tri_frozen].ravel())
            frozen_mask = frozen_mask.copy()
            frozen_mask[frozen_v_idx] = True

    sobolev_sens = np.zeros_like(nodes)
    screening_report_dict: dict[str, Any] | None = None
    ego_evals = 0

    if opt_strategy == "sensitivity_map_only":
        init_metrics, init_grads = model(x0, compute_grad=True)
        raw_sg = model.last_surface_gradients.get("objective", np.zeros_like(nodes))
        span_len = max(float(np.max(nodes.max(0) - nodes.min(0))), 0.1)
        sobolev_sens = sobolev_smooth_class_a(
            raw_sg, nodes, triangles, fixed_mask=frozen_mask, length_scale=0.05 * span_len
        )
        opt_verts = nodes.copy()
        final_metrics = dict(init_metrics)
        res_x = x0.copy()
        res_feasible = True
        res_success = True
        res_constraints = guardrails.evaluate(opt_verts)[0]
        res_history = [{"x": x0.tolist(), "objective": float(init_metrics["objective"]), "feasible": True}]
        preflight_dict = None
    elif opt_strategy == "adjoint_ego":
        init_metrics, init_grads = model(x0, compute_grad=True)
        raw_sg = model.last_surface_gradients.get("objective", np.zeros_like(nodes))
        span_len = max(float(np.max(nodes.max(0) - nodes.min(0))), 0.1)
        sobolev_sens = sobolev_smooth_class_a(
            raw_sg, nodes, triangles, fixed_mask=frozen_mask, length_scale=0.05 * span_len
        )
        screener = AdjointVariableScreener(min_rel_contribution=0.01, max_active=min(6, len(x0)))
        sc_rep = screener.screen(init_grads["objective"], var_bounds)
        screening_report_dict = {
            "active_indices": sc_rep.active_indices,
            "pruned_indices": sc_rep.pruned_indices,
            "cumulative_captured": sc_rep.cumulative_captured,
        }
        act = sc_rep.active_indices
        sub_bounds = [var_bounds[i] for i in act]

        def _ego_eval(x_sub: np.ndarray) -> tuple[float, dict[str, float]]:
            x_full = x0.copy()
            for k_loc, idx_g in enumerate(act):
                x_full[idx_g] = float(x_sub[k_loc])
            m_fwd = model.forward(x_full)
            g_m, _ = guardrails.evaluate(param.eval_surface(x_full))
            return float(m_fwd["objective"]), g_m

        ego = ConstrainedKrigingEGO(sub_bounds, seed=42)
        ego_res = ego.optimize(_ego_eval, max_evals=max(6, min(int(maxiter) * 3, 18)), x0=x0[act])
        ego_evals = int(ego_res.n_evals)
        res_x = x0.copy()
        for k_loc, idx_g in enumerate(act):
            res_x[idx_g] = float(ego_res.best_x[k_loc])
        opt_verts = param.eval_surface(res_x)
        final_metrics = model.forward(res_x)
        res_feasible = bool(ego_res.feasible)
        res_success = bool(ego_res.feasible)
        res_constraints = dict(ego_res.best_constraints)
        res_history = [{"x": x0.tolist(), "objective": float(init_metrics["objective"])}, *ego_res.history]
        preflight_dict = None
    else:
        opt = FSAEAeroStructOptimizer(
            model,
            constraints=None,
            differentiation=cfg.get("differentiation", {"enabled": True, "mode": "adjoint"}),
            guardrails=guardrails,
            recipe=recipe,
            trust_region_guard=step_guard,
            run_preflight=True,
            strict_preflight=strict_preflight,
        )
        res = opt.minimize(
            x0,
            bounds=var_bounds,
            method="SLSQP",
            maxiter=max(1, int(maxiter)),
            tol=1e-6,
        )
        res_x = res.x
        opt_verts = param.eval_surface(res_x)
        final_metrics = model.forward(res_x)
        raw_sg = model.last_surface_gradients.get("objective")
        if raw_sg is not None:
            span_len = max(float(np.max(nodes.max(0) - nodes.min(0))), 0.1)
            sobolev_sens = sobolev_smooth_class_a(
                raw_sg, nodes, triangles, fixed_mask=frozen_mask, length_scale=0.05 * span_len
            )
        res_feasible = bool(res.feasible)
        res_success = bool(res.success)
        res_constraints = dict(res.constraints)
        res_history = res.history
        preflight_dict = getattr(res, "preflight", None)

    ac = model.fluid
    assert ac is not None
    cp_tri = ac.sample_surface_cp(Surface(opt_verts[triangles], surface.tags))

    init_h = res_history[0]
    init_cla = float(init_h["objective"])
    final_cla = float(final_metrics["CL*A"])
    # Minimizing negative CL*A increases downforce (-CL*A)
    gain_pct = 100.0 * (init_cla - final_cla) / max(abs(init_cla), 1e-12)

    files: dict[str, str] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stl_path = write_stl(out / "optimized_surface.stl", opt_verts, triangles)
        vtu_path = write_vtu(
            out / "optimized_surface.vtu",
            opt_verts,
            triangles,
            point_data={
                "displacement_m": opt_verts - nodes,
                "Sobolev Sensitivity (Class-A)": sobolev_sens,
            },
            cell_data={"Cp": cp_tri},
        )
        files = {"stl": str(stl_path), "vtu": str(vtu_path)}

    summary = {
        "cad_component_opt": True,
        "solver_backend": solver_backend,
        "p_order": max(2, int(p_init)) if solver_backend == "fr" else 1,
        "region": region,
        "mode": mode,
        "linear_solver": linear_solver,
        "bounds_m": box.round(4).tolist(),
        "n_components_detected": int(sel["n_total_components"]),
        "n_components_matched": int(len(matched)),
        "n_design": int(param.n_design),
        "initial": {"CL*A": init_cla},
        "final": final_metrics,
        "downforce_gain_pct": round(float(gain_pct), 4),
        "feasible": res_feasible,
        "success": res_success,
        "recipe": recipe,
        "opt_strategy": opt_strategy,
        "wad_mode": wad_mode,
        "frozen_tags": list(frozen_tags) if frozen_tags else [],
        "max_step_mm": float(max_step_mm),
        "guardrail_margins": res_constraints,
        "preflight_report": preflight_dict,
        "screening_report": screening_report_dict,
        "ego_evals": ego_evals,
        "adjoint_iterations": int(model.iterations),
        "evaluations": int(model.evaluations),
        "history": res_history,
        "files": files,
    }
    if output_dir is not None:
        sum_path = Path(output_dir) / "cad_opt_summary.json"
        sum_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        summary["files"]["summary"] = str(sum_path)

    return {
        "summary": summary,
        "optimized_vertices": opt_verts,
        "triangles": triangles,
        "displacement_m": opt_verts - nodes,
        "sobolev_sensitivity_m": sobolev_sens,
        "cp": cp_tri,
    }
