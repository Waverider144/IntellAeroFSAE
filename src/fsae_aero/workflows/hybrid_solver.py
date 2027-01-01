"""High-order FR h/p-AMR and Nodal Overset FR aerodynamic workflows."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from ..config_schema import validate_capability_matrix
from ..geometry.ingest import Surface
from ..geometry.sdf_field import SignedDistanceField
from ..overset.fr_overset import HighOrderOversetFRCoupler, make_curved_hex_collar_mesh
from ..physics import HPACFRConfig, HPAdaptiveACFRSolver
from ..physics.fr_factory import build_fr_config
from ..physics.octree_lts import BucketedOctreeLTS
from ..physics.octree_pmg import DualTimeBDF2Solver, OctreePMGSolver


def _domain_from_surface(surface: Surface) -> tuple[float, tuple[float, float, float]]:
    lo = surface.triangles.min((0, 1))
    hi = surface.triangles.max((0, 1))
    span_max = float(np.max(hi - lo))
    length = max(2.2 * span_max, 0.68)
    origin = (
        float(lo[0] - 0.35 * length),
        float(0.5 * (lo[1] + hi[1]) - 0.5 * length),
        0.0,
    )
    return length, origin


def run_hybrid_cfd(
    surface: Surface,
    cfg: dict[str, Any],
    plan: dict[str, Any],
    *,
    mesh_mode: str = "fr_hp",
    backend: str = "native_cpu",
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run aerodynamic solve via high-order FR ``fr_hp`` (h/p-AMR) or ``fr_overset`` (p >= 2)."""
    valid_modes = ("fr_hp", "fr_overset")
    if mesh_mode not in valid_modes:
        raise ValueError(f"Unsupported mesh_mode {mesh_mode!r}; expected one of {valid_modes}")
    level = int(cfg.get("fsi", {}).get("level", 4))
    length, origin = _domain_from_surface(surface)
    steps_req = int(cfg.get("steps", 12))
    preview_cap = bool(cfg.get("preview_mode", True))
    flow_cfg = dict(
        cfg,
        farfield=bool(cfg.get("farfield", True)),
        cfl=float(cfg.get("cfl", 0.6)),
        tolerance=float(cfg.get("tolerance", 1e-6)),
    )
    q_inf = max(0.5 * float(flow_cfg.get("rho", 1.225)) * float(flow_cfg["speed"]) ** 2, 1e-12)
    files: dict[str, str] = {}
    sdf = SignedDistanceField(surface)
    p_init = max(2, int(cfg.get("fr_order", 2)))
    speed = max(float(flow_cfg["speed"]), 1e-6)
    backend_req = str(backend).strip().lower()
    fallback_reason: str | None = None

    ti_cfg = cfg.get("time_integration") or {}
    pmg_cfg = cfg.get("multigrid") or {}
    dt_cfg = cfg.get("dual_time") or {}
    lts_cfg = cfg.get("lts") or {}
    mass_cfg = cfg.get("mass_operator") or {}
    adj_cfg = cfg.get("adjoint") or {}

    ti_scheme = str(ti_cfg.get("scheme", "ssprk3")).strip().lower()
    rkc_stages = max(2, int(ti_cfg.get("rkc_stages", 6)))
    pmg_enabled = bool(pmg_cfg.get("enabled", False))
    dual_time_enabled = bool(dt_cfg.get("enabled", False))
    lts_enabled = bool(lts_cfg.get("enabled", False))
    mass_op_type = str(mass_cfg.get("type", "standard")).strip().lower()
    adjoint_mode = str(adj_cfg.get("method", adj_cfg.get("mode", "discrete"))).strip().lower()

    caps = validate_capability_matrix(
        backend=backend_req,
        p_init=p_init,
        turb_model=str(flow_cfg.get("turb_model", "none")),
        time_scheme=ti_scheme,
        lts_enabled=lts_enabled,
        dual_time_enabled=dual_time_enabled,
        pmg_enabled=pmg_enabled,
    )

    if mesh_mode == "fr_hp":
        init_lvl = max(1, min(int(cfg.get("fr_init_level", max(1, level - 2))), 2))
        max_lvl = max(init_lvl, min(level, 6)) if not preview_cap else max(init_lvl, min(level, 4))
        h_min = length / float(1 << max_lvl)
        fr_cfg, phys_meta = build_fr_config(
            flow_cfg,
            domain_origin=origin,
            domain_size=(length, length, length),
            init_level=init_lvl,
            max_level=max_lvl,
            backend=caps["backend"],
            p_init=caps["p_init"],
            ibm_eta=float(flow_cfg.get("ibm_eta", 0.02 * h_min / speed)),
            ibm_eps=float(flow_cfg.get("ibm_eps", 0.65 * h_min)),
        )
        solver = HPAdaptiveACFRSolver(fr_cfg, mode="octree")
        if max_lvl > init_lvl:
            solver.refine_near_surface(sdf, max_lvl, attach=True)
        else:
            solver.attach_sdf(sdf, eps=fr_cfg.ibm_eps)
        n_steps = max(2, min(steps_req, 20)) if preview_cap else max(1, steps_req)
        rtol_eff = float(flow_cfg["tolerance"])
        lts_stats_dict: dict[str, Any] | None = None

        def _run_integrator(steps_count: int) -> dict[str, Any]:
            nonlocal lts_stats_dict
            if dual_time_enabled:
                inner_sc = "rkc2" if ti_scheme in ("rkc2", "rkc") else "rk324"
                bdf = DualTimeBDF2Solver(
                    solver,
                    inner_scheme=inner_sc,
                    rkc_stages=rkc_stages,
                    pmg=None,
                    on_nonconvergence=str(dt_cfg.get("on_nonconvergence", "reject")),
                )
                dt_phys = float(dt_cfg.get("dt_phys", max(h_min / speed, 1e-4)))
                max_inner = max(2, int(dt_cfg.get("max_inner", 12)))
                inner_rtol = float(dt_cfg.get("rtol", max(rtol_eff, 1e-4)))
                bdf_rep = bdf.advance(steps_count, dt_phys=dt_phys, max_inner=max_inner, rtol=inner_rtol)
                eq_r = solver.compute_equation_residuals()
                return {
                    "converged": bool(bdf_rep.converged_all),
                    "status": "converged" if bdf_rep.converged_all else "max_steps_reached",
                    "steps": int(bdf_rep.steps),
                    "residual": float(bdf_rep.final_pseudo_res),
                    "equation_residuals": eq_r,
                }
            if pmg_enabled:
                smoother = "rkc2" if ti_scheme in ("rkc2", "rkc") else "rk324"
                pmg = OctreePMGSolver(
                    solver,
                    smoother=smoother,
                    rkc_stages=rkc_stages,
                    pre_smooth=max(1, int(pmg_cfg.get("pre_smooth", 2))),
                    post_smooth=max(1, int(pmg_cfg.get("post_smooth", 2))),
                )
                pmg_rep = pmg.solve_steady(
                    max_cycles=max(1, int(pmg_cfg.get("n_cycles", steps_count))),
                    rtol=rtol_eff,
                )
                eq_r = solver.compute_equation_residuals()
                return {
                    "converged": bool(pmg_rep.converged),
                    "status": "converged" if pmg_rep.converged else "max_steps_reached",
                    "steps": int(pmg_rep.cycles),
                    "residual": float(pmg_rep.final_res),
                    "equation_residuals": eq_r,
                }
            if lts_enabled:
                lts_order = int(lts_cfg.get("order", 2))
                rb_iv = lts_cfg.get("rebucket_interval")
                lts_drv = BucketedOctreeLTS(
                    solver,
                    order=lts_order,
                    flow_aware=bool(lts_cfg.get("flow_aware", False)),
                    auto_rebucket=bool(lts_cfg.get("auto_rebucket", False)) if "auto_rebucket" in lts_cfg else None,
                    rebucket_interval=(int(rb_iv) if rb_iv is not None and int(rb_iv) > 0 else None),
                    hysteresis_up=float(lts_cfg.get("hysteresis_up", 1.20)),
                )
                st_lts = lts_drv.step_macro(max(1, steps_count))
                lts_stats_dict = dataclasses.asdict(st_lts)
                eq_r = solver.compute_equation_residuals()
                eq_values = [v for v in (eq_r.get("l2") or {}).values() if isinstance(v, (int, float))]
                res_val = float(max(eq_values)) if eq_values else float(solver.last_residual)
                return {
                    "converged": bool(res_val <= rtol_eff),
                    "status": "converged" if res_val <= rtol_eff else "max_steps_reached",
                    "steps": int(st_lts.macro_steps),
                    "residual": res_val,
                    "equation_residuals": eq_r,
                }
            return solver.forward(
                n_steps=steps_count,
                rtol=rtol_eff,
                time_scheme=ti_scheme,
                rkc_stages=rkc_stages,
            )

        res_f = _run_integrator(n_steps)
        total_steps = int(res_f["steps"])
        adapt_rep = None
        if cfg.get("adapt_hp", True) and solver.max_level < 4:
            adapt_rep = solver.adapt_hp(
                indicator_field="speed", dorfler_theta=0.45, smoothness_threshold=0.25
            )
            res_f = _run_integrator(max(2, n_steps // 2))
            total_steps += int(res_f["steps"])
        f_dict = solver.compute_brinkman_forces()
        force = np.array([f_dict["Fx"], f_dict["Fy"], f_dict["Fz"]], dtype=float)
        res = {
            "converged": bool(res_f["converged"]),
            "status": str(res_f["status"]),
            "steps": total_steps,
            "residual": float(res_f["residual"]),
            "equation_residuals": res_f.get("equation_residuals"),
        }
        n_cells = solver.n_elem
        orphan_cells = 0
        min_jac = float(np.min(1.0 / np.maximum(solver._elem_inv_J, 1e-30))) if solver.n_elem else 0.0
        total_dofs = solver.total_dofs
        order_hist = solver.order_histogram
        solver_out = solver
        backend_used = (
            str(lts_stats_dict.get("backend_used", solver.cfg.backend)).lower()
            if lts_stats_dict is not None
            else str(solver.cfg.backend).lower()
        )
        qa = {
            "order_histogram": order_hist,
            "total_dofs": total_dofs,
            "max_level": solver.max_level,
            "watertight": sdf.is_watertight,
            "conservation_error": None if adapt_rep is None else float(adapt_rep.conservation_error),
            "physics_sources": phys_meta,
            "steps_requested": steps_req,
            "preview_cap": preview_cap,
            "time_scheme": ti_scheme,
            "rkc_stages": rkc_stages if ti_scheme in ("rkc2", "rkc") else None,
            "multigrid_used": pmg_enabled,
            "dual_time_used": dual_time_enabled,
            "lts_stats": lts_stats_dict,
            "mass_operator": mass_op_type,
            "adjoint_mode": adjoint_mode,
        }
    else:
        init_lvl = max(1, min(int(cfg.get("fr_init_level", 2)), 2))
        h_box = length / float(1 << init_lvl)
        bg_cfg, phys_meta = build_fr_config(
            flow_cfg,
            domain_origin=origin,
            domain_size=(length, length, length),
            init_level=init_lvl,
            max_level=init_lvl,
            backend=backend_req,
            base_bc_types=("farfield",) * 6,
            p_init=p_init,
            ibm_eta=0.05 * h_box / speed,
            ibm_eps=0.75 * h_box,
        )
        bg = HPAdaptiveACFRSolver(bg_cfg, mode="octree")
        bg.attach_sdf(sdf, eps=bg_cfg.ibm_eps)

        s_lo = surface.triangles.min((0, 1))
        s_hi = surface.triangles.max((0, 1))
        pad = 0.08 * length
        fg_orig = (
            max(origin[0] + 0.02 * length, float(s_lo[0]) - pad),
            max(origin[1] + 0.02 * length, float(s_lo[1]) - pad),
            max(origin[2] + 0.005 * length, float(s_lo[2]) - 0.5 * pad),
        )
        fg_size = (
            min(origin[0] + 0.98 * length - fg_orig[0], float(s_hi[0] - s_lo[0]) + 2.0 * pad),
            min(origin[1] + 0.98 * length - fg_orig[1], float(s_hi[1] - s_lo[1]) + 2.0 * pad),
            min(origin[2] + 0.98 * length - fg_orig[2], float(s_hi[2] - s_lo[2]) + 1.5 * pad),
        )
        fg_mesh = make_curved_hex_collar_mesh(
            fg_orig, fg_size, (2, 2, 2), order=p_init, bc_types=("farfield",) * 6, node_type="gauss"
        )
        fg_cfg = HPACFRConfig(
            p_init=p_init,
            p_min=2,
            p_max=p_init,
            nu=bg_cfg.nu,
            rho=bg_cfg.rho,
            zeta=bg_cfg.zeta,
            u_ref=speed,
            bc_types=("farfield",) * 6,
            inlet_vel=(speed, 0.0, 0.0),
            backend="numpy",
        )
        fg = HPAdaptiveACFRSolver(fg_cfg, mode="curved_hex", dg_mesh=fg_mesh)
        coupler = HighOrderOversetFRCoupler(bg, [fg], hole_margin=0.0)
        n_steps = max(2, min(steps_req, 10)) if preview_cap else max(1, steps_req)
        c_res = coupler.forward(n_steps=n_steps)
        f_dict = bg.compute_brinkman_forces()
        force = np.array([f_dict["Fx"], f_dict["Fy"], f_dict["Fz"]], dtype=float)
        eq_res = bg.compute_equation_residuals()
        ov_conv = bool(c_res.get("converged", False))
        res = {
            "converged": ov_conv,
            "status": "converged" if ov_conv else "max_steps_reached",
            "steps": int(c_res["steps"]),
            "residual": float(c_res["residual"]),
            "equation_residuals": eq_res,
        }
        n_cells = int(bg.n_elem + fg.n_elem)
        orphan_cells = int(c_res["orphan_count"])
        min_jac = float(np.min(fg.dg_mesh.J))
        total_dofs = int(c_res["total_dofs"])
        order_hist = {p_init: n_cells}
        solver_out = bg
        backend_used = str(bg.cfg.backend).lower()
        if backend_req == "cuda":
            fallback_reason = "overset_curved_hex_collar_cpu_coupled"
        qa = {
            "n_hole_elems": int(c_res["n_hole_elems"]),
            "total_dofs": total_dofs,
            "p_order": p_init,
            "physics_sources": phys_meta,
            "steps_requested": steps_req,
            "preview_cap": preview_cap,
        }

    # Compute real %Front aerodynamic balance only when wheelbase is configured
    front_pct: float | None = None
    wb_val = cfg.get("wheelbase_m") or cfg.get("wheelbase")
    if wb_val is not None and float(wb_val) > 1e-6 and solver_out._has_brinkman:
        fx_sum, fz_sum, mx_sum = 0.0, 0.0, 0.0
        for e, o in enumerate(solver_out.octants):
            sig = solver_out._elem_sigma[e]
            if sig is None:
                continue
            lo, hi = o.bounds(origin=solver_out.cfg.domain_origin, size=solver_out.cfg.domain_size)
            J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
            line, _, _, _ = solver_out._ops(int(solver_out.orders[e]))
            w3 = line.weights[:, None, None] * line.weights[None, :, None] * line.weights[None, None, :]
            diff = solver_out.states[e][1:4] - solver_out._elem_solid_vel[e]
            df = (solver_out.cfg.rho * J_e) * (w3 * sig)[None, ...] * diff
            fx_sum += float(np.sum(df[0]))
            fz_sum += float(np.sum(df[2]))
            xyz_e = solver_out.elem_xyz(e)
            mx_sum += float(np.sum(df[2] * xyz_e[..., 0]))
        if abs(fz_sum) > 1e-12:
            cop_x = mx_sum / fz_sum
            front_pct = round(100.0 * (1.0 - cop_x / float(wb_val)), 2)

    cda = float(force[0] / q_inf)
    cla = float(-force[2] / q_inf)
    ld = float(cla / max(abs(cda), 1e-12))
    return {
        "mesh_mode": mesh_mode,
        "status": str(res["status"]),
        "converged": bool(res["converged"]),
        "steps": int(res["steps"]),
        "residual": float(res["residual"]),
        "equation_residuals": res.get("equation_residuals"),
        "backend_requested": backend_req,
        "backend_used": backend_used,
        "fallback_reason": fallback_reason,
        "time_scheme": ti_scheme,
        "n_cells": n_cells,
        "p_order": p_init,
        "total_dofs": total_dofs,
        "order_histogram": order_hist,
        "orphan_cells": orphan_cells,
        "min_jacobian": round(min_jac, 8),
        "yplus_est": None,
        "kpis": {
            "CL*A": round(cla, 5),
            "CD*A": round(cda, 5),
            "L/D": round(ld, 4),
            "%Front": front_pct,
            "force_x_N": round(float(force[0]), 3),
            "force_z_N": round(float(force[2]), 3),
        },
        "solver": solver_out,
        "qa": qa,
        "files": files,
    }
