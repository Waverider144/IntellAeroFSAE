"""High-order FR h/p-AMR and Nodal Overset FR aerodynamic workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..geometry.ingest import Surface
from ..geometry.sdf_field import SignedDistanceField
from ..overset.fr_overset import HighOrderOversetFRCoupler, make_curved_hex_collar_mesh
from ..physics import HPACFRConfig, HPAdaptiveACFRSolver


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
    flow_cfg = dict(
        cfg,
        steps=min(int(cfg.get("steps", 40)), 60),
        farfield=bool(cfg.get("farfield", True)),
        cfl=float(cfg.get("cfl", 0.6)),
        tolerance=float(cfg.get("tolerance", 1e-6)),
    )
    q_inf = max(0.5 * float(flow_cfg.get("rho", 1.225)) * float(flow_cfg["speed"]) ** 2, 1e-12)
    files: dict[str, str] = {}
    sdf = SignedDistanceField(surface)
    p_init = max(2, int(cfg.get("fr_order", 2)))
    rho = float(flow_cfg.get("rho", 1.225))
    speed = max(float(flow_cfg["speed"]), 1e-6)
    nu = float(flow_cfg.get("nu", float(flow_cfg.get("mu", 1.8e-5)) / rho))

    if str(backend).lower() == "cuda" and p_init < 3:
        raise ValueError(
            f"GPU octree FR strictly requires fr_order >= 3 (got fr_order={p_init}; p < 3 is disabled on GPU)"
        )
    backend_req = str(backend).strip().lower()
    p_min_eff = 3 if backend_req == "cuda" else 2
    turb_model = str(flow_cfg.get("turb_model", "none"))
    turb_norm = turb_model.strip().lower()
    # Octree WALE/Smagorinsky compute subgrid viscosity inside the 4-var solver; only 2-eq SST uses 6 vars.
    n_var_eff = 6 if turb_norm in ("sst", "sst_2003", "sst_1994", "sst_wf", "sst_ddes", "sst_iddes") else 4
    fallback_reason: str | None = None

    if mesh_mode == "fr_hp":
        init_lvl = max(1, min(int(cfg.get("fr_init_level", max(1, level - 2))), 2))
        max_lvl = max(init_lvl, min(level, 4))
        h_min = length / float(1 << max_lvl)
        fr_cfg = HPACFRConfig(
            p_init=p_init,
            p_min=p_min_eff,
            p_max=max(p_init, 4),
            node_type="gauss",
            flux_type="bassi_exact",
            init_level=init_lvl,
            max_level=max_lvl,
            nu=max(nu, 0.01 * speed * h_min),
            rho=rho,
            zeta=float(flow_cfg.get("zeta", max(4.0, 0.1 * speed * speed))),
            u_ref=speed,
            ref_area=1.0,
            bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
            inlet_vel=(speed, 0.0, 0.0),
            domain_origin=origin,
            domain_size=(length, length, length),
            ibm_eta=float(flow_cfg.get("ibm_eta", 0.02 * h_min / speed)),
            ibm_eps=float(flow_cfg.get("ibm_eps", 0.65 * h_min)),
            ground_speed=float(flow_cfg.get("ground_speed", speed)),
            turb_model=turb_model,
            n_var=n_var_eff,
            local_timestep=True,
            backend=backend_req,
        )
        solver = HPAdaptiveACFRSolver(fr_cfg, mode="octree")
        if max_lvl > init_lvl:
            solver.refine_near_surface(sdf, max_lvl, attach=True)
        else:
            solver.attach_sdf(sdf, eps=fr_cfg.ibm_eps)
        n_steps = max(2, min(int(flow_cfg.get("steps", 12)), 20))
        rtol_eff = float(flow_cfg["tolerance"])
        res_f = solver.forward(n_steps=n_steps, rtol=rtol_eff)
        total_steps = int(res_f["steps"])
        adapt_rep = None
        if cfg.get("adapt_hp", True) and solver.max_level < 4:
            adapt_rep = solver.adapt_hp(
                indicator_field="speed", dorfler_theta=0.45, smoothness_threshold=0.25
            )
            res_f = solver.forward(n_steps=max(2, n_steps // 2), rtol=rtol_eff)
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
        backend_used = str(solver.cfg.backend).lower()
        qa = {
            "order_histogram": order_hist,
            "total_dofs": total_dofs,
            "max_level": solver.max_level,
            "watertight": sdf.is_watertight,
            "conservation_error": None if adapt_rep is None else float(adapt_rep.conservation_error),
        }
    else:
        init_lvl = max(1, min(int(cfg.get("fr_init_level", 2)), 2))
        h_box = length / float(1 << init_lvl)
        bg_cfg = HPACFRConfig(
            p_init=p_init,
            p_min=p_min_eff,
            p_max=max(p_init, 4),
            node_type="gauss",
            flux_type="bassi_exact",
            init_level=init_lvl,
            max_level=init_lvl,
            nu=max(nu, 0.02 * speed * h_box),
            rho=rho,
            zeta=float(flow_cfg.get("zeta", max(4.0, 0.1 * speed * speed))),
            u_ref=speed,
            bc_types=("farfield",) * 6,
            inlet_vel=(speed, 0.0, 0.0),
            domain_origin=origin,
            domain_size=(length, length, length),
            ibm_eta=0.05 * h_box / speed,
            ibm_eps=0.75 * h_box,
            turb_model=turb_model,
            n_var=n_var_eff,
            backend=backend_req,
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
            rho=rho,
            zeta=bg_cfg.zeta,
            u_ref=speed,
            bc_types=("farfield",) * 6,
            inlet_vel=(speed, 0.0, 0.0),
            backend="numpy",
        )
        fg = HPAdaptiveACFRSolver(fg_cfg, mode="curved_hex", dg_mesh=fg_mesh)
        coupler = HighOrderOversetFRCoupler(bg, [fg], hole_margin=0.0)
        n_steps = max(2, min(int(flow_cfg.get("steps", 6)), 10))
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
        qa = {"n_hole_elems": int(c_res["n_hole_elems"]), "total_dofs": total_dofs, "p_order": p_init}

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
