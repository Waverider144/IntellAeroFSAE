"""Local CAD component parametric adjoint optimization (FFDCage & Rigid Rig) + STL/VTU export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry.components import MaskedComponentParam, select_component_box, write_stl
from ..geometry.ingest import Surface
from ..optim import FFDCage, FRRigidAeroAdjoint, FSAEAeroStructOptimizer, RigidAeroAdjoint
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
    solver_backend: str = "cutcell",
    p_init: int = 2,
    output_dir: Path | str | None = None,
    max_wall_sec: float | None = None,
) -> dict[str, Any]:
    """Run pure-fluid discrete adjoint optimization on a selected region of an external CAD surface."""
    if mode not in ("ffd", "rigid_rig"):
        raise ValueError(f"Unsupported CAD optimization mode '{mode}'; expected 'ffd' or 'rigid_rig'")
    if solver_backend not in ("cutcell", "fr"):
        raise ValueError(f"Unsupported solver_backend '{solver_backend}'; expected 'cutcell' or 'fr'")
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

    if solver_backend == "fr":
        model: Any = FRRigidAeroAdjoint(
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
    else:
        model = RigidAeroAdjoint(
            nodes,
            triangles,
            surface.tags,
            param,
            cfg,
            plan,
            backend,
            domain=domain,
            linear_solver=linear_solver,
            max_wall_sec=max_wall_sec,
        )
    opt = FSAEAeroStructOptimizer(
        model,
        constraints=None,
        differentiation=cfg.get("differentiation", {"enabled": True, "mode": "adjoint"}),
    )
    res = opt.minimize(
        x0,
        bounds=var_bounds,
        method="SLSQP",
        maxiter=max(1, int(maxiter)),
        tol=1e-6,
    )

    opt_verts = param.eval_surface(res.x)
    final_metrics = model.forward(res.x)
    ac = model.fluid
    assert ac is not None
    if solver_backend == "fr":
        cp_tri = ac.sample_surface_cp(Surface(opt_verts[triangles], surface.tags))
    else:
        cp_facet = 2.0 * ac.state[ac.mesh.facet_cell, 0] / (ac.speed**2)
        area_tri = np.bincount(ac.mesh.facet_source, ac.mesh.facet_area, minlength=len(triangles))
        tot_tri = np.bincount(ac.mesh.facet_source, ac.mesh.facet_area * cp_facet, minlength=len(triangles))
        cp_tri = np.divide(tot_tri, area_tri, out=np.zeros(len(triangles)), where=area_tri > 0)

    init_h = res.history[0]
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
            point_data={"displacement_m": opt_verts - nodes},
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
        "feasible": bool(res.feasible),
        "success": bool(res.success),
        "adjoint_iterations": int(model.iterations),
        "evaluations": int(model.evaluations),
        "history": res.history,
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
        "cp": cp_tri,
    }
