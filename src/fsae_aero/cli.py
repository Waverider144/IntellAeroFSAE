"""Command line and schema for wing sections and embedded 3D wings."""

import argparse
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import time

import yaml


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def case_config(path, diff):
    from .budget import positive
    from .resources import resolve_resource

    with resolve_resource(path).open() as stream:
        cfg = yaml.safe_load(stream)

    def fields(data, required, optional=()):
        if not isinstance(data, dict) or not set(required) <= data.keys() <= set(
            required
        ) | set(optional):
            raise ValueError(f"Expected fields {required}, optional {optional}")

    fields(
        cfg,
        (
            "name",
            "mesh",
            "speed",
            "ground_speed",
            "rho",
            "mu",
            "wheelbase",
            "steps",
            "wheel_omega",
            "wall_law",
            "radiator",
            "differentiation",
        ),
        (
            "fsi",
            "optimization",
            "wheels",
            "porous_cores",
            "fan_disks",
            "mesh_mode",
            "fr_order",
            "turb_model",
            "residual_interval",
        ),
    )
    if "turb_model" in cfg:
        from .physics.hp_ac_fr_solver import normalize_turb_model

        cfg["turb_model"] = normalize_turb_model(cfg["turb_model"])
    if "mesh_mode" in cfg and cfg["mesh_mode"] not in ("fr_hp", "fr_overset"):
        raise ValueError("mesh_mode must be fr_hp or fr_overset")
    if "fr_order" in cfg:
        p_ord = positive(cfg["fr_order"], "fr_order", True)
        if not 2 <= p_ord <= 4:
            raise ValueError("fr_order must be in 2..4")
    if "residual_interval" in cfg:
        ri = cfg["residual_interval"]
        if ri != "auto":
            positive(ri, "residual_interval", True)
    if "wheels" in cfg:
        from .physics.rotating_wheel import WheelSpec

        if not isinstance(cfg["wheels"], list):
            raise ValueError("wheels must be a list of wheel definitions")
        for idx, item in enumerate(cfg["wheels"]):
            if not isinstance(item, dict):
                raise ValueError(f"wheels[{idx}] must be a mapping")
            if "origin" in item and "center" not in item:
                orig = item["origin"]
                if (
                    not isinstance(orig, (list, tuple))
                    or len(orig) != 3
                    or not all(
                        type(v) in (int, float) and math.isfinite(v) for v in orig
                    )
                ):
                    raise ValueError(f"wheels[{idx}].origin must be 3 finite numbers")
            else:
                WheelSpec(**item)
    if "porous_cores" in cfg:
        from .physics.porous_cooling import PorousCoreSpec

        if not isinstance(cfg["porous_cores"], list):
            raise ValueError("porous_cores must be a list")
        for idx, item in enumerate(cfg["porous_cores"]):
            if not isinstance(item, dict):
                raise ValueError(f"porous_cores[{idx}] must be a mapping")
            spec = PorousCoreSpec(**item)
            if not spec.name or len(spec.center) != 3 or len(spec.size) != 3:
                raise ValueError(f"porous_cores[{idx}] invalid name/center/size")
            if any(not math.isfinite(v) or v <= 0 for v in spec.size):
                raise ValueError(f"porous_cores[{idx}].size must be positive")
            if spec.d_n < 0 or spec.f_n < 0 or not 0.0 <= spec.ags_open_fraction <= 1.0:
                raise ValueError(
                    f"porous_cores[{idx}] invalid d_n/f_n or ags_open_fraction"
                )
    if "fan_disks" in cfg:
        from .physics.porous_cooling import FanDiskSpec

        if not isinstance(cfg["fan_disks"], list):
            raise ValueError("fan_disks must be a list")
        for idx, item in enumerate(cfg["fan_disks"]):
            if not isinstance(item, dict):
                raise ValueError(f"fan_disks[{idx}] must be a mapping")
            spec = FanDiskSpec(**item)
            if (
                not spec.name
                or len(spec.center) != 3
                or spec.r_tip <= 0
                or not 0 <= spec.r_hub < spec.r_tip
                or spec.thickness <= 0
                or spec.rpm < 0
            ):
                raise ValueError(f"fan_disks[{idx}] invalid fan geometry or rpm")
    if "fsi" in cfg:
        opts = cfg["fsi"]
        fields(
            opts,
            (),
            (
                "enabled",
                "structure",
                "clearance",
                "incidence_deg",
                "level",
                "max_outer",
                "relaxation",
                "support_radius",
                "fluid_tol",
                "displacement_tol",
            ),
        )
        if type(opts.get("enabled", True)) is not bool:
            raise ValueError("fsi.enabled must be boolean")
        for key in (
            "clearance",
            "max_outer",
            "support_radius",
            "relaxation",
            "fluid_tol",
            "displacement_tol",
            "level",
        ):
            if key in opts:
                positive(opts[key], key, key in ("level", "max_outer"))
        if not 2 <= opts.get("level", 5) <= 19 or opts.get("relaxation", 0.85) > 1:
            raise ValueError("Invalid octree level or relaxation")
        fields(
            opts.get("structure", {}),
            (),
            (
                "span",
                "chord",
                "thickness",
                "nx",
                "ny",
                "nz",
                "E0",
                "nu",
                "penal",
                "rho_elem",
                "sigma_allow",
            ),
        )
    if "optimization" in cfg:
        opt = cfg["optimization"]
        fields(opt, ("demo", "method", "maxiter", "rear_area"))
        if opt["demo"] not in ("2d", "3d") or opt["method"] not in (
            "SLSQP",
            "L-BFGS-B",
        ):
            raise ValueError("invalid optimization demo or method")
        positive(opt["rear_area"], "rear_area")
        positive(opt["maxiter"], "maxiter", True)
        if (
            not {"span"} <= cfg.get("fsi", {}).get("structure", {}).keys()
            or "level" not in cfg["fsi"]
        ):
            raise ValueError("optimization requires fsi.level and structure.span")
    if not isinstance(cfg["name"], str) or not cfg["name"]:
        raise ValueError("Invalid case name")
    fields(cfg["mesh"], ("p", "level"), ("n_cells", "dofs"))
    fields(cfg["radiator"], ("D", "F"))
    for key in ("speed", "rho", "mu", "wheelbase"):
        positive(cfg[key], key)
    for value in (cfg["wheel_omega"], cfg["ground_speed"], *cfg["radiator"].values()):
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("Expected finite speeds and porous coefficients")
    if min(cfg["radiator"].values()) < 0 or cfg["wall_law"] not in (
        "spalding",
        "reichardt",
    ):
        raise ValueError("Invalid porous coefficient or wall law")
    ad = cfg["differentiation"]
    fields(ad, ("enabled", "mode"))
    if type(ad["enabled"]) is not bool or ad["mode"] != (
        "adjoint" if ad["enabled"] else "none"
    ):
        raise ValueError("Inconsistent differentiation settings")
    if diff:
        cfg["differentiation"] = dict(
            enabled=diff == "adjoint", mode="adjoint" if diff == "adjoint" else "none"
        )
    return cfg


def execute(args):
    from . import compat
    from .budget import BudgetManager, BASE_CELLS, positive

    command = args.command
    if args.max_wall_sec is not None:
        positive(args.max_wall_sec, "max_wall_sec")
    manager = BudgetManager(args.profile, ram_budget_mib=args.ram_budget_mib)
    if command == "doctor":
        info = compat.linkage()
        return dict(compat=info, budget=manager.policy)
    if command == "blind-probe":
        info = compat.linkage()
        prof = (
            dataclasses.asdict(manager.scheduler.profile)
            if manager.scheduler is not None
            else {}
        )
        rec = (
            manager.scheduler.strong_scaling_plan(100_000, max(1, int(prof.get("mpi_size", 1))))
            if manager.scheduler is not None
            else {}
        )
        return dict(
            profile=prof,
            policy=manager.policy,
            scaling_preview=rec,
            compat=info,
        )
    if command == "coastdown":
        from .validation import (
            CoastdownParams,
            fit_coastdown_ab_delta,
            fit_coastdown_integral,
            fit_coastdown_paired,
            invert_linear_pots_downforce,
            load_coastdown_csv,
        )

        mass_kg = positive(float(args.mass_kg), "mass_kg")
        a_ref = positive(float(args.a_ref), "a_ref")
        if args.case and str(args.case).endswith(".json"):
            payload = json.loads(Path(args.case).read_text(encoding="utf-8"))
            if args.pots or "pots" in payload or "k_s_f" in payload:
                pots = payload.get("pots", payload)
                return invert_linear_pots_downforce(
                    pots["v"],
                    pots["dx_fl"],
                    pots["dx_fr"],
                    pots["dx_rl"],
                    pots["dx_rr"],
                    k_s_f=float(pots["k_s_f"]),
                    k_s_r=float(pots["k_s_r"]),
                    mr_f=float(pots["mr_f"]),
                    mr_r=float(pots["mr_r"]),
                    mass_sprung=float(pots["mass_sprung"]),
                    h_cg=float(pots["h_cg"]),
                    wheelbase=float(pots["wheelbase"]),
                    ax=pots.get("ax"),
                    drag_n=pots.get("drag_n"),
                    h_cop=float(pots.get("h_cop", 0.35)),
                    rho=float(pots.get("rho", 1.225)),
                )
            p_raw = payload.get("params", {"mass_kg": mass_kg, "a_ref": a_ref})
            cp_cfg = CoastdownParams(**p_raw)
            if args.ab or ("baseline" in payload and "variant" in payload):
                base = payload["baseline"]
                var = payload["variant"]
                return fit_coastdown_ab_delta(
                    (base["t"], base["v"]),
                    (var["t"], var["v"]),
                    params=cp_cfg,
                    cla_a=float(payload.get("cla_a", base.get("cla", 0.0))),
                    cla_b=float(payload.get("cla_b", var.get("cla", 0.0))),
                )
            if args.paired or ("forward" in payload and "reverse" in payload):
                fwd = payload["forward"]
                rev = payload["reverse"]
                f_tup = (
                    (fwd["t"], fwd["v"], fwd["z"])
                    if fwd.get("z") is not None
                    else (fwd["t"], fwd["v"])
                )
                r_tup = (
                    (rev["t"], rev["v"], rev["z"])
                    if rev.get("z") is not None
                    else (rev["t"], rev["v"])
                )
                return fit_coastdown_paired(f_tup, r_tup, params=cp_cfg)
            return fit_coastdown_integral(
                payload["t"], payload["v"], params=cp_cfg, z=payload.get("z")
            )
        if args.case and str(args.case).endswith(".csv"):
            t_a, v_a, z_a = load_coastdown_csv(args.case)
            cp_cfg = CoastdownParams(mass_kg=mass_kg, a_ref=a_ref)
            return fit_coastdown_integral(t_a, v_a, params=cp_cfg, z=z_a)
        raise ValueError("coastdown requires a .json or .csv telemetry file path")
    if command == "energy-lts":
        from .workflows.vehicle_energy_lts import (
            evaluate_ev_range_sensitivity,
            evaluate_fsae_points_sensitivity,
        )

        payload = json.loads(Path(args.case).read_text(encoding="utf-8")) if (args.case and str(args.case).endswith(".json")) else {}
        mode = payload.get("mode", "both")
        out_el: dict[str, Any] = {}
        if mode in ("oem", "both"):
            out_el["oem_ev"] = evaluate_ev_range_sensitivity(
                cd=float(payload.get("cd", 0.255)),
                a_ref=float(payload.get("a_ref", 2.25)),
                mass_kg=float(payload.get("oem_mass_kg", 2000.0)),
                e_pack_kwh=float(payload.get("e_pack_kwh", 80.0)),
                cycle=str(payload.get("cycle", "wltc")),
            )
        if mode in ("fsae", "both"):
            out_el["fsae_lts"] = evaluate_fsae_points_sensitivity(
                cla=float(payload.get("cla", 3.30)),
                cda=float(payload.get("cda", 1.35)),
                mass_kg=float(payload.get("fsae_mass_kg", 265.0)),
                drs_cda_drop=float(payload.get("drs_cda_drop", 0.30)),
            )
        return out_el
    if command == "delta-report":
        from .post.delta_report import generate_ab_delta_report
        from .post.wake_drag import ab_drag_delta

        if not (args.case and str(args.case).endswith(".json")):
            raise ValueError("delta-report requires a .json file containing baseline_nf and variant_nf")
        payload = json.loads(Path(args.case).read_text(encoding="utf-8"))
        delta = ab_drag_delta(
            payload["baseline_nf"],
            payload["variant_nf"],
            baseline_wake=payload.get("baseline_wake"),
            variant_wake=payload.get("variant_wake"),
            sigma_a=float(payload.get("sigma_a", 0.0)),
            sigma_b=float(payload.get("sigma_b", 0.0)),
            a_ref=payload.get("a_ref"),
            wltp_exp_delta_cda=payload.get("wltp_exp_delta_cda"),
        )
        out_dir = args.output or Path("build/delta_report")
        md_p, js_p = generate_ab_delta_report(
            delta,
            out_dir,
            tolerance_ranking=payload.get("tolerance_ranking"),
        )
        return {**delta, "report_md": str(md_p), "report_json": str(js_p)}
    path = args.case or (
        "presets/fsae_pipeline.yaml"
        if command in ("pipeline", "dynamic", "post")
        else "presets/fsae_fsi_opt.yaml"
        if command in ("opt", "tolerance")
        else "presets/fsae_screen.yaml"
    )
    cfg = case_config(path, args.diff)
    if getattr(args, "turb_model", None) is not None:
        cfg["turb_model"] = args.turb_model
    if args.residual_interval is not None:
        raw_ri = str(args.residual_interval).strip().lower()
        if raw_ri == "auto":
            cfg["residual_interval"] = "auto"
        else:
            try:
                ri_int = int(raw_ri)
            except ValueError as exc:
                raise ValueError("residual_interval must be 'auto' or a positive integer") from exc
            cfg["residual_interval"] = positive(ri_int, "residual_interval", True)
    mesh = cfg["mesh"]
    if mesh.get("n_cells", BASE_CELLS) < BASE_CELLS:
        raise ValueError("n_cells cannot be below the section grid size")
    if command == "check" and args.auto_downgrade:
        raise ValueError("check is strict. Use prep or solve for automatic downgrades")
    limits = dict(steps=cfg["steps"], dimension=2, max_wall_sec=args.max_wall_sec)
    embedded = command in ("aeromap", "report") or cfg.get("fsi", {}).get(
        "enabled", "fsi" in cfg
    )
    if embedded:
        cfg.setdefault("fsi", dict(enabled=False))
        # Upper bound even when a surface update changes the leaf count.
        mesh = dict(
            mesh,
            n_cells=max(
                BASE_CELLS, mesh.get("n_cells", 0), 8 ** cfg["fsi"].get("level", 5)
            ),
        )
        limits.update(dimension=3)
    plan = manager.plan(**mesh, **limits, auto_downgrade=args.auto_downgrade)
    result = dict(name=cfg["name"], budget=plan, differentiation=cfg["differentiation"])
    if command == "check":
        return result
    if args.backend == "cuda":
        if (
            os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
            or not compat.native.cuda_available()
        ):
            raise RuntimeError("CUDA backend unavailable")
        # A simulation profile may never override the physical hardware cap.
        actual = BudgetManager("auto", ram_budget_mib=args.ram_budget_mib)
        actual_plan = actual.plan(
            **dict(mesh, p=plan["p"], level=plan["level"]),
            **limits,
            auto_downgrade=args.auto_downgrade,
        )
        if actual_plan["vram_budget_mib"] is None:
            raise RuntimeError("Cannot determine physical GPU capacity")
        actual_plan["downgraded"] |= plan["downgraded"]
        result["budget"] = plan = actual_plan
    if command == "post":
        from . import post
        from .workflows.pipeline import EngineeringPipeline

        pipe = EngineeringPipeline(
            cfg,
            backend=args.backend,
            output_dir=args.output or "build/post",
            cad_path=args.cad,
        )
        pipe.run(from_stage="import_cad", to_stage="solve")
        ac = pipe._fr_solver if pipe._fr_solver is not None else pipe._model.solver.fluid
        result.update(
            post.run_postprocessing_suite(
                ac,
                kpis=(pipe._solve_result or {}).get("kpis"),
                output_dir=args.output or "build/post",
                post_mode=args.post_mode,
                vd_format=args.vd_format,
            )
        )
        return result
    if command == "dynamic":
        from .geometry.sdf_field import SignedDistanceField
        from .physics import HPACFRConfig, HPAdaptiveACFRSolver, fr_steady_solve
        from .workflows.dynamic_sim import run_dynamic_suite
        from .workflows.hybrid_solver import _domain_from_surface
        from .workflows.pipeline import EngineeringPipeline

        baseline_kpis = None
        static_200n_m = 0.005
        cfd_corner = None
        if args.cad is not None or args.cfd_cornering:
            pipe = EngineeringPipeline(
                cfg,
                backend=args.backend,
                output_dir=args.output or "build/dynamic",
                cad_path=args.cad,
            )
            pipe.run(from_stage="import_cad", to_stage="solve")
            baseline_kpis = (pipe._solve_result or {}).get("kpis")
            if pipe._model is not None:
                pad = pipe._model.solver.wing.solve_statics(
                    pipe._model.solver.wing.pad_load()
                )
                static_200n_m = max(float(abs(pad["u_s"][:, 2]).max()), 1e-4)
            if args.cfd_cornering and pipe._surface is not None:
                length, origin = _domain_from_surface(pipe._surface)
                p_ord = max(2, int(cfg.get("fr_order", 2)))
                spd = max(float(cfg.get("speed", 25.0)), 1e-6)
                rho_c = float(cfg.get("rho", 1.225))
                nu_raw = float(cfg.get("nu", float(cfg.get("mu", 1.8e-5)) / rho_c))
                h_box = length / 2.0
                fr_cfg = HPACFRConfig(
                    p_init=p_ord,
                    p_min=2,
                    p_max=max(p_ord, 4),
                    init_level=1,
                    max_level=1,
                    u_ref=spd,
                    rho=rho_c,
                    nu=max(nu_raw, 0.02 * spd * h_box),
                    zeta=max(4.0, 0.1 * spd * spd),
                    bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
                    inlet_vel=(spd, 0.0, 0.0),
                    ground_speed=float(cfg.get("ground_speed", spd)),
                    domain_origin=origin,
                    domain_size=(length, length, length),
                    ibm_eta=0.02 * h_box / spd,
                    ibm_eps=0.45 * h_box,
                    cornering={"radius_m": 9.125},
                )
                sdf = SignedDistanceField(pipe._surface, eps=fr_cfg.ibm_eps)
                c_solver = HPAdaptiveACFRSolver(fr_cfg, mode="octree")
                c_solver.attach_sdf(sdf, eps=fr_cfg.ibm_eps)
                c_res = fr_steady_solve(c_solver, max_wall_sec=args.max_wall_sec)
                f_vec = c_res["forces"]
                cfd_corner = {
                    "force_x_N": float(f_vec["Fx"]),
                    "force_y_N": float(f_vec["Fy"]),
                    "force_z_N": float(f_vec["Fz"]),
                }
        result.update(
            run_dynamic_suite(
                baseline_kpis,
                maneuver=args.maneuver,
                static_200n_deflection_m=static_200n_m,
                cfd_cornering_check=cfd_corner,
                output_dir=args.output,
            )
        )
        return result
    if command == "pipeline":
        from .workflows.pipeline import EngineeringPipeline

        cfg["mesh_mode"] = args.mesh_mode or cfg.get("mesh_mode", "fr_hp")
        cfg["fr_order"] = max(2, int(args.fr_order))
        cfg.setdefault("cad_opt", {}).update(
            {
                "region": args.region,
                "mode": args.opt_mode,
                "linear_solver": args.linear_solver,
            }
        )
        pipe = EngineeringPipeline(
            cfg,
            backend=args.backend,
            output_dir=args.output or "build/pipeline",
            cad_path=args.cad,
        )
        result.update(pipe.run(from_stage=args.from_stage, to_stage=args.to_stage))
        return result
    if command == "tolerance":
        from .workflows.tolerance import run_tolerance_analysis

        if "optimization" not in cfg:
            raise ValueError("tolerance requires an optimization/fsi preset")
        positive(args.perf_budget_pct, "perf_budget_pct")
        if args.verify_top_k < 0:
            raise ValueError("verify_top_k must be nonnegative")
        result.update(
            run_tolerance_analysis(
                cfg,
                plan,
                args.backend,
                perf_budget_pct=args.perf_budget_pct,
                verify_top_k=args.verify_top_k,
                output=args.output,
                max_wall_sec=args.max_wall_sec,
            )
        )
        return result
    if command == "opt":
        if args.cad is not None:
            from .geometry import ingest
            from .workflows.cad_optimize import optimize_cad_component

            if args.diff is None:
                cfg["differentiation"] = {"enabled": True, "mode": "adjoint"}
            surf = ingest.load(
                args.cad,
                units="auto",
                ride_height=float(cfg.get("fsi", {}).get("clearance", 0.025)),
                orient=False,
                max_triangles=20000,
            )
            maxiter = int(cfg.get("optimization", {}).get("maxiter", 4))
            res = optimize_cad_component(
                surf,
                cfg,
                plan,
                args.backend,
                region=args.region,
                mode=args.opt_mode,
                maxiter=min(maxiter, 8),
                linear_solver=args.linear_solver,
                solver_backend="fr",
                p_init=max(2, int(getattr(args, "fr_order", 2))),
                output_dir=args.output or "build/cad_opt",
                max_wall_sec=args.max_wall_sec,
            )
            result.update(res["summary"])
            return result

        from .workflows.optimization import optimize

        if "optimization" not in cfg:
            raise ValueError("opt requires an optimization preset")
        result.update(
            optimize(
                cfg,
                plan,
                args.backend,
                output=args.output,
                max_wall_sec=args.max_wall_sec,
            )
        )
        return result
    if command == "solve" and getattr(args, "mpi", False):
        from .geometry import ingest
        from .geometry.sdf_field import SignedDistanceField
        from .parallel import DistributedHPACFRSolver, get_mpi_comm, write_distributed_pvtu
        from .physics import HPACFRConfig
        from .workflows import optimization
        from .workflows.hybrid_solver import _domain_from_surface

        comm = get_mpi_comm()
        if args.cad is not None:
            surf = ingest.load(
                args.cad,
                units="auto",
                ride_height=float(cfg.get("fsi", {}).get("clearance", 0.025)),
                orient=False,
                max_triangles=20000,
            )
        else:
            span = float(cfg.get("fsi", {}).get("structure", {}).get("span", 0.55))
            raw_w = optimization.dirty_wing(span)
            surf = ingest.from_triangles(
                raw_w.triangles,
                raw_w.tags,
                units="m",
                ride_height=float(cfg.get("fsi", {}).get("clearance", 0.027)),
                orient=False,
            )
        length, origin = _domain_from_surface(surf)
        level = max(4, min(6, int(cfg.get("fsi", {}).get("level", 4))))
        mpi_mode = args.mesh_mode or cfg.get("mesh_mode", "fr_hp")
        if mpi_mode != "fr_hp":
            raise NotImplementedError("MPI --mpi solve supports --mesh-mode fr_hp")
        if mpi_mode == "fr_hp":

            p_init = max(2, int(getattr(args, "fr_order", 2)))
            backend_req = str(getattr(args, "backend", "native_cpu")).strip().lower()
            if backend_req == "cuda" and p_init < 3:
                raise ValueError(
                    f"GPU octree FR strictly requires fr_order >= 3 (got fr_order={p_init}; p < 3 is disabled on GPU)"
                )
            p_min_eff = 3 if backend_req == "cuda" else 2
            init_lvl = max(1, min(level - 2, 2))
            max_lvl = max(init_lvl, min(level, 3))
            rho = float(cfg.get("rho", 1.225))
            speed = max(float(cfg.get("speed", 25.0)), 1e-6)
            nu = float(cfg.get("nu", float(cfg.get("mu", 1.8e-5)) / rho))
            h_min = length / float(1 << max_lvl)
            sdf = SignedDistanceField(surf)
            fr_cfg = HPACFRConfig(
                p_init=p_init,
                p_min=p_min_eff,
                p_max=max(p_init, 4),
                init_level=init_lvl,
                max_level=max_lvl,
                nu=max(nu, 0.01 * speed * h_min),
                rho=rho,
                zeta=max(4.0, 0.1 * speed * speed),
                u_ref=speed,
                ref_area=1.0,
                bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
                inlet_vel=(speed, 0.0, 0.0),
                domain_origin=origin,
                domain_size=(length, length, length),
                ibm_eta=0.02 * h_min / speed,
                ibm_eps=0.65 * h_min,
                backend=backend_req,
            )
            dist_fr = DistributedHPACFRSolver(fr_cfg, comm=comm, sdf=sdf, backend=args.backend)
            n_steps = max(2, min(int(cfg.get("steps", 8)), 20))
            fr_res = dist_fr.forward(n_steps=n_steps)
            out_info: dict[str, Any] = {
                "mpi_size": int(comm.Get_size()),
                "mesh_mode": "fr_hp",
                "p_order": p_init,
                "forces": [
                    float(fr_res["forces"]["Fx"]),
                    float(fr_res["forces"]["Fy"]),
                    float(fr_res["forces"]["Fz"]),
                ],
                "CD": float(fr_res["CD"]),
                "CL": float(fr_res["CL"]),
                "residual": float(fr_res["residual"]),
                "steps": int(fr_res["steps"]),
                "n_global": int(fr_res["n_global"]),
                "total_dofs": int(fr_res["total_dofs"]),
            }
            if args.output is not None:
                import numpy as np

                n_own = int(dist_fr.n_owned)
                owned_octs = [dist_fr.global_octants[int(g)] for g in dist_fr.owned_global]
                centers = np.array(
                    [o.centroid(origin=fr_cfg.domain_origin, size=fr_cfg.domain_size) for o in owned_octs],
                    dtype=float,
                )
                dx_arr = np.array(
                    [min(fr_cfg.domain_size) / float(1 << o.level) for o in owned_octs],
                    dtype=float,
                )
                p_cell = np.array(
                    [float(dist_fr.local_solver.states[e][0].mean()) * fr_cfg.rho for e in range(n_own)],
                    dtype=float,
                )
                u_cell = np.array(
                    [dist_fr.local_solver.states[e][1:4].mean(axis=(1, 2, 3)) for e in range(n_own)],
                    dtype=float,
                )
                out_info["pvtu_path"] = str(
                    write_distributed_pvtu(
                        args.output,
                        "solution_fr_hp",
                        centers,
                        dx_arr,
                        {"pressure": p_cell, "velocity": u_cell},
                        comm=comm,
                    )
                )
            result.update(out_info)
            return result
    if command == "solve" and (args.mesh_mode is not None or args.cad is not None):
        from .geometry import ingest
        from .workflows import optimization
        from .workflows.hybrid_solver import run_hybrid_cfd

        solve_mode = args.mesh_mode or cfg.get("mesh_mode", "fr_hp")
        if args.cad is not None:
            surf = ingest.load(
                args.cad,
                units="auto",
                ride_height=float(cfg.get("fsi", {}).get("clearance", 0.025)),
                orient=False,
                max_triangles=20000,
            )
        else:
            span = float(cfg.get("fsi", {}).get("structure", {}).get("span", 0.55))
            raw_w = optimization.dirty_wing(span)
            surf = ingest.from_triangles(
                raw_w.triangles,
                raw_w.tags,
                units="m",
                ride_height=float(cfg.get("fsi", {}).get("clearance", 0.027)),
                orient=False,
            )
        cfg["fr_order"] = max(2, int(args.fr_order))
        h_res = dict(
            run_hybrid_cfd(
                surf,
                cfg,
                plan,
                mesh_mode=solve_mode,
                backend=args.backend,
                output_dir=args.output,
            )
        )
        h_res.pop("solver", None)
        result.update(h_res)
        return result
    if embedded:
        from .workflows.wing import run_wing

        result.update(
            run_wing(
                cfg,
                plan,
                args.backend,
                command,
                sweep=args.sweep,
                output=args.output,
                max_wall_sec=args.max_wall_sec,
            )
        )
        return result
    from .physics.hp_ac_fr_solver import SectionSolver

    solver = SectionSolver(cfg, plan, args.backend)
    result["mesh"] = dict(
        fluid_cells=solver.g.n_elem,
        wing_faces=len(solver.e),
        radiator_cells=len(solver.box),
        min_jacobian=float(solver.g.J.min()),
    )
    if command == "solve":
        result.update(solver.solve(max_wall_sec=args.max_wall_sec))
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    start = time.perf_counter()
    parser = Parser(prog="fsae-aero")
    parser.add_argument(
        "command",
        choices="doctor blind-probe check prep solve aeromap opt report tolerance pipeline dynamic post gui desktop coastdown energy-lts delta-report".split(),
    )
    parser.add_argument("case", nargs="?")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--diff", choices=("off", "adjoint"))
    parser.add_argument("--max-wall-sec", type=float)
    parser.add_argument("--ram-budget-mib", type=float)
    parser.add_argument("--profile", default="auto")
    parser.add_argument(
        "--backend", choices=("native_cpu", "cuda"), default="native_cpu"
    )
    parser.add_argument("--auto-downgrade", action="store_true")
    parser.add_argument("--sweep", action="append", default=[], metavar="AXIS=v1,v2")
    parser.add_argument("--output", "--output-dir", type=Path)
    parser.add_argument(
        "--cad",
        type=Path,
        help="External CAD geometry (.CATPart, .cgr, .stl, .obj)",
    )
    parser.add_argument(
        "--maneuver",
        choices=(
            "all",
            "braking_dive",
            "skidpad_cornering",
            "drs_straight_braking",
            "curb_buffeting_fsi",
        ),
        default="all",
    )
    parser.add_argument("--cfd-cornering", action="store_true")
    parser.add_argument(
        "--region",
        choices=("front_wing", "rear_wing", "diffuser", "sidepod", "all"),
        default="front_wing",
    )
    parser.add_argument(
        "--opt-mode",
        choices=("ffd", "rigid_rig"),
        default="ffd",
    )
    parser.add_argument(
        "--linear-solver",
        choices=("auto", "direct", "gmres", "bicgstab"),
        default="auto",
    )
    parser.add_argument(
        "--mesh-mode",
        choices=("fr_hp", "fr_overset"),
        default=None,
        help="FR discretization mode (default: fr_hp)",
    )
    parser.add_argument(
        "--fr-order",
        type=int,
        choices=(2, 3, 4),
        default=2,
        help="FR polynomial order p >= 2 for fr_hp / fr_overset",
    )
    parser.add_argument(
        "--solver-backend",
        choices=("auto", "fr"),
        default="fr",
        help="Discretization backend for CAD adjoint optimization",
    )
    parser.add_argument(
        "--turb-model",
        choices=(
            "mixing_length",
            "none",
            "wale",
            "sa",
            "sst",
            "sst_2003",
            "sst_1994",
            "sst_wf",
            "sst_ddes",
            "sst_iddes",
        ),
        default=None,
    )
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--residual-interval", default=None)
    parser.add_argument("--mass-kg", type=float, default=270.0)
    parser.add_argument("--a-ref", type=float, default=1.10)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--ab", action="store_true")
    parser.add_argument("--pots", action="store_true")
    parser.add_argument(
        "--post-mode",
        choices=("all", "vd", "trad", "vortex", "modal"),
        default="all",
    )
    parser.add_argument(
        "--vd-format",
        choices=("all", "carmaker", "vigrade", "adams", "mat"),
        default="all",
    )
    parser.add_argument("--perf-budget-pct", type=float, default=1.0)
    parser.add_argument("--verify-top-k", type=int, default=2)
    parser.add_argument("--from-stage")
    parser.add_argument("--to-stage")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--window",
        choices=("auto", "qt_gl", "webview", "qt", "app", "tk"),
        default="auto",
    )
    parser.add_argument("--install-shortcut", action="store_true")
    data = {}
    errors = []
    try:
        args = parser.parse_intermixed_args(argv)
        if args.command == "desktop":
            from .gui.desktop import install_desktop_shortcut, launch_desktop

            if args.install_shortcut:
                shortcut = install_desktop_shortcut()
                print(json.dumps({"ok": True, "shortcut": str(shortcut)}))
                return 0
            return launch_desktop(
                window=args.window,
                preset_path=args.case or "presets/fsae_pipeline.yaml",
                backend=args.backend,
                cad_path=args.cad,
            )
        if args.command == "gui":
            from .gui.server import serve

            serve(
                host=args.host,
                port=args.port,
                preset_path=args.case or "presets/fsae_pipeline.yaml",
                backend=args.backend,
                open_browser=not args.no_browser,
                cad_path=args.cad,
            )
            return 0
        data = execute(args)
        if args.command == "doctor":
            info = data["compat"]
            if not (info["probe"].get("ac_v3") and info["fsae_ext"]["loaded"]):
                raise RuntimeError("Check IR_BUILD and FSAE_EXT in linkage diagnostics")
        json.dumps(data, allow_nan=False)
    except (
        ValueError,
        RuntimeError,
        OSError,
        TypeError,
        OverflowError,
        FloatingPointError,
        yaml.YAMLError,
    ) as exc:
        code = (
            "not_yet_implemented"
            if isinstance(exc, NotImplementedError)
            else type(exc).__name__
        )
        errors.append(dict(code=code, message=str(exc)))
        if not data.get("compat"):
            data = {}
    status = 2 if errors else 0
    report = dict(
        schema_version="fsae-aero.cli/1",
        command=argv[0] if argv else None,
        ok=not errors,
        exit_code=status,
        elapsed_ms=round(1000 * (time.perf_counter() - start), 3),
        data=data,
        warnings=[],
        errors=errors,
    )
    args_obj = locals().get("args")
    if not getattr(args_obj, "mpi", False) or (
        __import__("fsae_aero.parallel.comm", fromlist=["get_mpi_comm"])
        .get_mpi_comm()
        .Get_rank()
        == 0
    ):
        print(json.dumps(report, indent=None if "--json" in argv else 2, allow_nan=False))
    return status


if __name__ == "__main__":
    sys.exit(main())
