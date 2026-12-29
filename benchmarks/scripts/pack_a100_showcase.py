#!/usr/bin/env python3
"""Pack a self-contained Colab A100 GPU showcase job for DrivAer V&V and 2D/3D Wing Opt."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fsae_aero import compat


REMOTE_RUNNER = r'''"""Colab A100 high-precision V&V + 2D Overset SST + 3D Front Wing FSI-AD runner."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np


def _run(*cmd: str) -> str:
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.stdout:
        print(proc.stdout, flush=True)
    proc.check_returncode()
    return proc.stdout.strip()


def _ptxas_stats(log: str) -> dict[str, dict[str, int]]:
    expected = {
        f"{op}{bits}_kernel"
        for op in ("sink", "wall", "offwall", "gather", "geom")
        for bits in (32, 64)
    }
    stats: dict[str, dict[str, int]] = {}
    for block in log.split("Function properties for ")[1:]:
        symbol = block.splitlines()[0]
        name = re.search(r"(?:sink|offwall|wall|gather|geom)(?:32|64)_kernel", symbol)
        if not name:
            continue
        numbers = re.search(
            r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
            block,
        )
        registers = re.search(r"Used (\d+) registers", block)
        assert numbers and registers and name[0] not in stats, block
        stack, stores, loads = map(int, numbers.groups())
        assert stack == stores == loads == 0, block
        stats[name[0]] = {
            "registers": int(registers[1]),
            "stack_frame": stack,
            "spill_stores": stores,
            "spill_loads": loads,
        }
    assert stats.keys() == expected, log
    return stats


def _detect_sm_arch() -> tuple[str, str, str]:
    info = _run("nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader")
    line = info.splitlines()[0].strip()
    parts = [p.strip() for p in line.split(",")]
    gpu_name = parts[0]
    cap = parts[1].replace(".", "")
    arch = f"sm_{cap}"
    assert "A100" in gpu_name or int(cap) >= 80, f"Expected A100 / >=sm_80 GPU, got: {line}"
    return line, arch, gpu_name


def _build_native(arch: str) -> dict[str, dict[str, int]]:
    nvcc = ["nvcc", "-std=c++17", f"-arch={arch}", "-Xcompiler=-fPIC"]
    objects: list[str] = []
    logs: list[str] = []
    for unit in ("fsae_ext", "fsae_cutcell_srd"):
        base = f"app/native/{unit}"
        host, device = unit + ".o", unit + "_cuda.o"
        _run(
            "gcc", "-std=c11", "-O3", "-fPIC", "-fopenmp", "-ffp-contract=off",
            "-DFSAE_CUDA", "-c", base + ".c", "-o", host,
        )
        logs.append(
            _run(
                *nvcc, "--fmad=false", "-Xptxas=-v", "-DFSAE_CUDA",
                "-c", base + ".cu", "-o", device,
            )
        )
        objects.extend([host, device])
    stats = _ptxas_stats("\n".join(logs))
    _run(*nvcc, "-shared", *objects, "-lgomp", "-o", "libfsae_ext.so")
    os.environ["FSAE_EXT"] = str(Path("libfsae_ext.so").resolve())

    Path("build-ci").mkdir(exist_ok=True)
    gcc = ["gcc", "-O2", "-fPIC", "-fopenmp", "-Iinclude", "-c"]
    units = "thermal kinetic hypersonic lts solid em amr_mortar".split()
    _run(*gcc, "generated/ir_runtime.c", *[f"src/ir_{u}.c" for u in units])
    for unit in ("fluid", "solvers"):
        _run(*gcc, "-DIR_ENABLE_CUDA", f"src/ir_{unit}.c")
        _run(*nvcc, "-Iinclude", "-DIR_ENABLE_CUDA", "-c", f"src/ir_{unit}.cu", "-o", unit + "_cuda.o")
    _run(
        *nvcc, "-shared",
        *map(str, Path().glob("ir_*.o")),
        "fluid_cuda.o", "solvers_cuda.o",
        "-lgomp", "-o", "build-ci/libintellfoam_probe.so",
    )
    return stats


def _orient_outward(surface):
    from fsae_aero.geometry import ingest

    tris = surface.triangles
    vol = float(np.sum(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) / 6.0)
    if vol < 0.0:
        return ingest.Surface(np.ascontiguousarray(tris[:, ::-1, :]), surface.tags)
    return surface


def run_drivaer_a100(gpu_telemetry: str, arch: str, ptxas: dict, intellfoam_ver: str) -> dict:
    from fsae_aero.budget import BudgetManager
    from fsae_aero.geometry import amr_adapter
    from fsae_aero.geometry.cutcell_builder import build
    from fsae_aero.physics.cutcell_ac_solver import CutCellACSolver
    from fsae_aero.workflows.fastback import fastback, flow_config

    print("\n=== CASE 1: DrivAer Fastback V&V on A100 ===", flush=True)
    car, wheels = fastback()
    bm = BudgetManager("auto")
    policy_snapshot = {
        k: bm.policy[k]
        for k in ("device", "precision", "extension_precision", "vram_budget_mib", "fp64_to_fp32_ratio", "gpu_triad_gb_s")
        if k in bm.policy
    }

    grid_study = []
    fixed_l6 = moving_l6 = None
    fixed_l7 = moving_l7 = None
    sst_l6 = None

    for lvl, n_blocks in ((4, 30), (5, 30), (6, 60), (7, 60)):
        t_b0 = time.monotonic()
        mesh = build(car, level=lvl, length=12.8, origin=(-3.2, -6.4, 0), enforce_2to1=True)
        build_s = float(time.monotonic() - t_b0)
        closure = float(np.max(abs(mesh.closure())))
        balanced = bool(amr_adapter.compat.amr_balance.is_2to1_face_balanced(list(mesh.octants)))
        total_steps = n_blocks * 100
        plan = bm.plan(len(mesh.dx), steps=total_steps)

        def _eval_speed(spd: float, turb: str = "mixing_length", extra_blocks: int = n_blocks) -> dict:
            t_s0 = time.monotonic()
            cfg = dict(flow_config(wheels, spd), turb_model=turb)
            solver = CutCellACSolver(mesh, cfg, plan, backend="cuda")
            hist = [solver.solve() for _ in range(extra_blocks)]
            solve_s = float(time.monotonic() - t_s0)
            tail = hist[len(hist) // 2 :]
            cds = [float(r["CD"]) for r in tail]
            q_area = 0.5 * 1.2 * (26.0**2) * 2.17
            cls = [float(-r["forces"][2] / q_area) for r in tail]
            res_max = float(max(r["residual"] for r in tail))
            out = {
                "cd_mean": float(np.mean(cds)),
                "cd_std": float(np.std(cds)),
                "cl_mean": float(np.mean(cls)),
                "max_tail_residual": res_max,
                "steps": int(sum(r["steps"] for r in hist)),
                "solve_s": solve_s,
                "cell_steps_per_sec": float(len(mesh.dx) * sum(r["steps"] for r in hist) / max(solve_s, 1e-9)),
            }
            if hist[-1].get("turbulence") is not None:
                out["turbulence"] = hist[-1]["turbulence"]
            return out

        mv = _eval_speed(26.0)
        row = {
            "level": lvl,
            "cells": int(len(mesh.dx)),
            "cut_cells": int(np.sum((mesh.alpha > 0) & (mesh.alpha < 1))),
            "solid_cells": int(np.sum(mesh.alpha == 0)),
            "wetted_facets": int(len(mesh.facet_cell)),
            "dx_min_m": float(mesh.dx.min()),
            "closure_max_abs": closure,
            "balanced_2to1": balanced,
            "extension_precision": plan["extension_precision"],
            "vram_budget_mib": plan["vram_budget_mib"],
            "build_s": build_s,
            **mv,
        }
        grid_study.append(row)
        print(f"DrivAer L{lvl} moving:", row, flush=True)
        if lvl == 6:
            moving_l6 = mv
            fixed_l6 = _eval_speed(0.0)
            sst_l6 = _eval_speed(26.0, turb="sst_2003")
            print("DrivAer L6 fixed:", fixed_l6, flush=True)
            print("DrivAer L6 sst_2003:", sst_l6, flush=True)
        elif lvl == 7:
            moving_l7 = mv
            fixed_l7 = _eval_speed(0.0)
            print("DrivAer L7 fixed:", fixed_l7, flush=True)

    # 3-cycle 2:1 balanced h/p AMR (level 4 -> level 7)
    t_amr0 = time.monotonic()
    amr_domain = {"level": 4, "base_level": 2, "length": 12.8, "origin": (-3.2, -6.4, 0), "enforce_2to1": True}
    amr_plan = bm.plan(262144, steps=1800)
    amr_cfg = dict(flow_config(wheels, 26.0), steps=600)
    amr_res = amr_adapter.run_adaptive_cutcell_solve(
        car,
        amr_cfg,
        amr_plan,
        backend="cuda",
        max_cycles=3,
        max_level=7,
        refine_fraction=0.18,
        max_cells=262144,
        domain_kwargs=amr_domain,
    )
    amr_s = float(time.monotonic() - t_amr0)
    amr_cycles = [
        {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()}
        for c in amr_res["cycles"]
    ]
    n_l7 = grid_study[-1]["cells"]
    n_amr = amr_cycles[-1]["n_cells"]

    return {
        "gpu": gpu_telemetry,
        "arch": arch,
        "intellfoam_version": intellfoam_ver,
        "ptxas": ptxas,
        "lmem_zero": True,
        "blind_policy": policy_snapshot,
        "benchmark": {
            "geometry": "Parametric DrivAer Fastback (reference_area=2.17 m^2, U=26.0 m/s)",
            "experimental_cd_ref": 0.243,
            "gpu_telemetry": gpu_telemetry,
            "grid_independence": grid_study,
            "moving_vs_fixed_ground_L6": {
                "moving_ground": moving_l6,
                "fixed_ground": fixed_l6,
                "sst_2003_moving_ground": sst_l6,
                "drag_reduction_moving_ground": float(fixed_l6["cd_mean"] - moving_l6["cd_mean"]),
                "cd_abs_error_vs_ref": float(abs(moving_l6["cd_mean"] - 0.243)),
            },
            "moving_vs_fixed_ground_L7": {
                "moving_ground": moving_l7,
                "fixed_ground": fixed_l7,
                "drag_reduction_moving_ground": float(fixed_l7["cd_mean"] - moving_l7["cd_mean"]),
                "cd_abs_error_vs_ref": float(abs(moving_l7["cd_mean"] - 0.243)),
            },
            "adaptive_h_amr": {
                "wall_s": amr_s,
                "cycles": amr_cycles,
                "cell_ratio_vs_uniform_L7": float(n_amr / max(n_l7, 1)),
            },
        },
    }


def _solve_2d_overset_hr(element_surfaces, cfg, plan, *, bg_level: int, steps: int, turb_model: str):
    from fsae_aero.geometry import ingest
    from fsae_aero.geometry.hex_bl_gen import StrandHexBLConfig, generate_strand_hex_bl
    from fsae_aero.geometry.sdf_field import SignedDistanceField
    from fsae_aero.overset import OversetCoupledACSolver
    from fsae_aero.physics import kernels
    from fsae_aero.physics.ibm_ac_solver import build_background_octree
    from fsae_aero.workflows.highlift_wing_opt import _ibm_to_zone

    combined = ingest.Surface(
        np.vstack([s.triangles for s in element_surfaces]),
        np.concatenate([s.tags for s in element_surfaces]),
    )
    bl_cfg = StrandHexBLConfig(
        n_layers=8,
        first_layer_height=0.00025,
        growth_ratio=1.18,
        max_thickness=0.0042,
        slot_safety_margin=0.0006,
    )
    bl_meshes = [generate_strand_hex_bl(s, bl_cfg) for s in element_surfaces]
    sdfs = [SignedDistanceField(s) for s in element_surfaces]
    bg_mesh = build_background_octree(
        combined, level=bg_level, base_level=2, length=0.84, origin=(-0.18, -0.42, 0.0)
    )
    bg_zone = _ibm_to_zone(bg_mesh, mixing_length=float(cfg.get("mixing_length", 0.01)))
    fg_zones = [bl.to_overset_zone(f"elem_{i+1}_bl", priority=10 + i) for i, bl in enumerate(bl_meshes)]
    flow_cfg = dict(
        cfg,
        steps=int(steps),
        farfield=True,
        cfl=0.45,
        tolerance=1e-6,
        turb_model=turb_model,
    )
    solver = OversetCoupledACSolver(
        [bg_zone, *fg_zones],
        flow_cfg,
        plan,
        solid_sdfs=sdfs,
        double_fringe=True,
        flux_correction=True,
        local_timestep=True,
        backend="cuda",
    )
    res = solver.forward()
    if not np.isfinite(res["residual"]) or not np.isfinite(res["forces"]).all():
        raise RuntimeError(f"Non-finite 2D overset solution at 8 layers: {res}")

    q_inf = max(0.5 * solver.rho * solver.speed**2, 1e-12)
    force = np.asarray(res["forces"], dtype=float)
    cla = float(-force[2] / q_inf)
    cda = float(force[0] / q_inf)
    ld = float(cla / max(abs(cda), 1e-12))

    cp_profiles = []
    yplus_vals = []
    for idx, fg in enumerate(fg_zones):
        wf = fg.wall_faces
        st_z = solver.states[idx + 1]
        shear_w = kernels.offwall_wall_model(
            st_z[wf["cell"], 1:], wf["normal"], wf["distance"], solver.rho, solver.mu, law=solver.law, **solver.opts
        )
        if len(shear_w):
            yplus_vals.append(shear_w[:, 3])
        wc_xyz = fg.centers[wf["cell"]]
        mid_mask = np.abs(wc_xyz[:, 1]) <= float(np.min(np.abs(wc_xyz[:, 1])) + 0.08)
        cp_profiles.append(
            {
                "x": np.round(wc_xyz[mid_mask, 0], 5).tolist(),
                "z": np.round(wc_xyz[mid_mask, 2], 5).tolist(),
                "cp": np.round(2.0 * st_z[wf["cell"][mid_mask], 0] / max(solver.speed**2, 1e-12), 4).tolist(),
                "nz": np.round(wf["normal"][mid_mask, 2], 4).tolist(),
            }
        )

    return {
        "kpis": {"CL*A": cla, "CD*A": cda, "L/D": ld},
        "n_cells": int(sum(z.n_cells for z in [bg_zone, *fg_zones])),
        "bg_cells": int(bg_zone.n_cells),
        "bl_cells": int(sum(z.n_cells for z in fg_zones)),
        "orphan_cells": int(res["orphan_count"]),
        "min_jacobian": float(min(b.qa["min_jacobian"] for b in bl_meshes)),
        "yplus_est": float(np.mean(np.concatenate(yplus_vals))) if yplus_vals else 0.0,
        "residual": float(res["residual"]),
        "turbulence": res.get("turbulence"),
        "cp_profiles": cp_profiles,
        "solver": solver,
        "bl_cfg": {"n_layers": 8, "first_layer_height_m": 0.00025, "growth_ratio": 1.18, "bg_level": bg_level, "steps": steps},
    }


def run_wing2d_a100(gpu_telemetry: str) -> dict:
    from scipy.interpolate import griddata
    from fsae_aero import cli
    from fsae_aero.budget import BudgetManager
    from fsae_aero.optim import CamberThicknessCST, MultiElementWingParam
    from fsae_aero.workflows.highlift_wing_opt import (
        _split_element_surfaces,
        run_highlift_2d_overset_opt,
        solve_multi_zone_overset_bl,
    )

    print("\n=== CASE 2: 2D Unified-Envelope Wing + 8-Layer Strand Hex-BL Overset + sst_2003 ===", flush=True)
    t0 = time.monotonic()
    cfg = cli.case_config("presets/fsae_fsi_opt_2d.yaml", "adjoint")
    plan = BudgetManager("auto").plan(400000, steps=180)
    opt_res = run_highlift_2d_overset_opt(cfg, plan, backend="cuda", maxiter=12)

    # High-res A100 bg_level=7 + 8-layer Strand Hex-BL + k-omega SST (2003) on baseline & optimized
    base_ov_l6 = solve_multi_zone_overset_bl(
        opt_res["setup"].element_surfaces, cfg, plan, bg_level=6, steps=120, turb_model="sst_2003", backend="cuda"
    )
    opt_hr = _solve_2d_overset_hr(
        opt_res["opt_el_surfs"], cfg, plan, bg_level=7, steps=200, turb_model="sst_2003"
    )

    solver_o = opt_hr["solver"]
    all_xz, all_u, all_w, all_mag, all_cp = [], [], [], [], []
    u_inf = float(solver_o.speed)
    for zi, z in enumerate(solver_o.zones):
        act = solver_o.assembly.iblank[zi] != 0
        mid = act & (np.abs(z.centers[:, 1]) < 0.08)
        if np.any(mid):
            vel_z = solver_o.states[zi][mid, 1:]
            p_z = solver_o.states[zi][mid, 0]
            all_xz.append(z.centers[mid][:, [0, 2]])
            all_u.append(vel_z[:, 0] / u_inf)
            all_w.append(vel_z[:, 2] / u_inf)
            all_mag.append(np.linalg.norm(vel_z, axis=1) / u_inf)
            all_cp.append(2.0 * p_z / (u_inf * u_inf))
    xz_arr = np.vstack(all_xz)
    u_arr = np.concatenate(all_u)
    w_arr = np.concatenate(all_w)
    mag_arr = np.concatenate(all_mag)
    cp_arr = np.concatenate(all_cp)

    gx = np.linspace(-0.04, 0.44, 150)
    gz = np.linspace(0.004, 0.22, 90)
    gx_m, gz_m = np.meshgrid(gx, gz)
    speed_grid = np.nan_to_num(griddata(xz_arr, mag_arr, (gx_m, gz_m), method="linear"), nan=1.0)
    u_grid = np.nan_to_num(griddata(xz_arr, u_arr, (gx_m, gz_m), method="linear"), nan=1.0)
    w_grid = np.nan_to_num(griddata(xz_arr, w_arr, (gx_m, gz_m), method="linear"), nan=0.0)
    cp_grid = np.nan_to_num(griddata(xz_arr, cp_arr, (gx_m, gz_m), method="linear"), nan=0.0)

    span = float(cfg["fsi"]["structure"]["span"])
    setup = opt_res["setup"]
    elems_hr = [
        CamberThicknessCST(4, 3, chord=s[0], n_points=56, span_stations=[-span / 2.0, span / 2.0])
        for s in setup.specs
    ]
    param_hr = MultiElementWingParam(elems_hr, np.zeros((3, 3)))
    base_pts_hr = param_hr.eval_surface(setup.x0[:-1]).reshape(3, 2, -1, 3)[:, 0, :, [0, 2]]
    opt_pts_hr = param_hr.eval_surface(opt_res["x_fin"][:-1]).reshape(3, 2, -1, 3)[:, 0, :, [0, 2]]

    wall_s = float(time.monotonic() - t0)
    print(
        f"Wing2D A100 done in {wall_s:.1f}s: cells={opt_hr['n_cells']}, orphans={opt_hr['orphan_cells']}, "
        f"y+={opt_hr['yplus_est']:.2f}, CL*A={opt_hr['kpis']['CL*A']:.4f}, L/D={opt_hr['kpis']['L/D']:.2f}",
        flush=True,
    )
    return {
        "benchmark": "fsae_wing_2d_a100_overset",
        "gpu_telemetry": gpu_telemetry,
        "turb_model": "sst_2003",
        "wall_s": wall_s,
        "slsqp_success": opt_res["slsqp_success"],
        "init_cutcell": {k: float(v) for k, v in opt_res["init_cutcell"].items()},
        "fin_cutcell": {k: float(v) for k, v in opt_res["fin_cutcell"].items()},
        "opt_history": [
            {"objective": float(h["objective"]), "CL*A": float(h["CL*A"]), "CD*A": float(h["CD*A"])}
            for h in opt_res["history"]
        ],
        "overset_baseline_l6_sst": {
            "kpis": base_ov_l6["kpis"],
            "n_cells": base_ov_l6["n_cells"],
            "orphan_cells": base_ov_l6["orphan_cells"],
            "yplus_est": base_ov_l6["yplus_est"],
        },
        "overset_opt_l7_sst": {
            "kpis": opt_hr["kpis"],
            "n_cells": opt_hr["n_cells"],
            "bg_cells": opt_hr["bg_cells"],
            "bl_cells": opt_hr["bl_cells"],
            "orphan_cells": opt_hr["orphan_cells"],
            "min_jacobian": opt_hr["min_jacobian"],
            "yplus_est": opt_hr["yplus_est"],
            "residual": opt_hr["residual"],
            "bl_cfg": opt_hr["bl_cfg"],
            "turbulence": opt_hr["turbulence"],
            "cp_profiles": opt_hr["cp_profiles"],
        },
        "geometry": {
            "baseline_pts_xz": np.round(base_pts_hr, 5).tolist(),
            "opt_pts_xz": np.round(opt_pts_hr, 5).tolist(),
        },
        "field_slice": {
            "gx": np.round(gx, 5).tolist(),
            "gz": np.round(gz, 5).tolist(),
            "speed": np.round(speed_grid, 3).tolist(),
            "u": np.round(u_grid, 3).tolist(),
            "w": np.round(w_grid, 3).tolist(),
            "cp": np.round(cp_grid, 3).tolist(),
        },
    }


def _eval_3d_wing_cutcell(surface, cfg, plan, *, level: int, steps: int, turb_model: str, bm):
    from scipy.spatial import cKDTree
    from fsae_aero.geometry.cutcell_builder import build
    from fsae_aero.physics.cutcell_ac_solver import CutCellACSolver

    lo = surface.triangles.reshape(-1, 3).min(0)
    hi = surface.triangles.reshape(-1, 3).max(0)
    span_max = float(np.max(hi - lo))
    length = max(2.2 * span_max, 0.68)
    origin = (
        float(lo[0] - 0.35 * length),
        float(0.5 * (lo[1] + hi[1]) - 0.5 * length),
        0.0,
    )
    t_b = time.monotonic()
    mesh = build(surface, level=level, length=length, origin=origin, enforce_2to1=True)
    build_s = float(time.monotonic() - t_b)
    p = bm.plan(len(mesh.dx), steps=steps)
    flow_cfg = dict(
        cfg,
        speed=25.0,
        ground_speed=25.0,
        wheel_omega=0.0,
        steps=200,
        farfield=True,
        cfl=0.8,
        tolerance=1e-6,
        turb_model=turb_model,
    )
    solver = CutCellACSolver(mesh, flow_cfg, p, backend="cuda")
    t_s = time.monotonic()
    total_steps = 0
    last = {}
    for _ in range(max(1, steps // 200)):
        last = solver.solve()
        total_steps += int(last["steps"])
        if float(last["residual"]) < 1e-6 and total_steps >= 800:
            break
    solve_s = float(time.monotonic() - t_s)
    q = 0.5 * solver.rho * solver.speed**2
    f = solver.forces(solver.state).sum(0)
    cla = float(f[2] / q)
    cda = float(f[0] / q)
    ld = float(-cla / max(abs(cda), 1e-12))

    # Extract per-triangle Cp mapped cleanly to all triangles of surface
    n_tris = len(surface.triangles)
    cp_facet = 2.0 * solver.state[mesh.facet_cell, 0] / max(solver.speed**2, 1e-12)
    area_tri = np.bincount(mesh.facet_source, mesh.facet_area, minlength=n_tris)
    tot_tri = np.bincount(mesh.facet_source, mesh.facet_area * cp_facet, minlength=n_tris)
    has_area = area_tri > 0
    cp_tri = np.divide(tot_tri, area_tri, out=np.zeros(n_tris), where=has_area)
    if np.any(~has_area) and np.any(has_area):
        centers = surface.triangles.mean(axis=1)
        near = cKDTree(centers[has_area]).query(centers[~has_area])[1]
        cp_tri[~has_area] = cp_tri[has_area][near]

    return {
        "level": level,
        "turb_model": turb_model,
        "n_cells": int(len(mesh.dx)),
        "n_cut_cells": int(np.sum((mesh.alpha > 0) & (mesh.alpha < 1))),
        "n_solid_cells": int(np.sum(mesh.alpha == 0)),
        "n_facets": int(len(mesh.facet_area)),
        "dx_min_m": float(mesh.dx.min()),
        "closure_max_abs": float(np.max(abs(mesh.closure()))),
        "steps": int(total_steps),
        "residual": float(last["residual"]),
        "CL*A": cla,
        "CD*A": cda,
        "L/D": ld,
        "downforce_N": float(-f[2]),
        "drag_N": float(f[0]),
        "build_s": build_s,
        "solve_s": solve_s,
        "throughput_cell_steps_s": float(len(mesh.dx) * total_steps / max(solve_s, 1e-9)),
        "turbulence": last.get("turbulence"),
        "cp_tri": cp_tri,
    }


def run_wing3d_a100(gpu_telemetry: str) -> dict:
    from fsae_aero import cli
    from fsae_aero.budget import BudgetManager
    from fsae_aero.geometry import build_fsae_front_wing, ingest
    from fsae_aero.workflows.cad_optimize import optimize_cad_component

    print("\n=== CASE 3: 3D High-Res Parametric Front Wing FSI-AD + L7 sst_2003 ===", flush=True)
    bm = BudgetManager("auto")
    wing_raw = build_fsae_front_wing(span=1.40, ride_height=0.030)
    wing = _orient_outward(wing_raw)
    cfg = cli.case_config("presets/fsae_fsi_opt.yaml", "adjoint")
    cfg.update(speed=25.0, ground_speed=25.0, wheelbase=1.55)
    cfg["fsi"]["level"] = 6
    plan = bm.plan(400000, steps=100)

    t_gs0 = time.monotonic()
    gs = {}
    for lvl, steps in ((5, 1600), (6, 2400), (7, 3600)):
        r = _eval_3d_wing_cutcell(wing, cfg, plan, level=lvl, steps=steps, turb_model="sst_2003", bm=bm)
        r.pop("cp_tri", None)
        gs[f"L{lvl}"] = r
        print(f"Wing3D Baseline L{lvl} sst_2003:", r, flush=True)

    t_opt0 = time.monotonic()
    opt = optimize_cad_component(
        wing,
        cfg,
        plan,
        backend="cuda",
        region="all",
        mode="ffd",
        ffd_shape=(3, 3, 2),
        symmetry_axis=1,
        maxiter=8,
        linear_solver="gmres",
    )
    opt_wall_s = float(time.monotonic() - t_opt0)
    opt_surf = ingest.Surface(opt["optimized_vertices"][opt["triangles"]], wing.tags)
    opt_surf = _orient_outward(opt_surf)
    summary = opt["summary"]
    print("Wing3D Adjoint Opt L6 summary:", {k: summary[k] for k in ("initial", "final", "downforce_gain_pct", "adjoint_iterations")}, flush=True)

    ver_l6 = _eval_3d_wing_cutcell(opt_surf, cfg, plan, level=6, steps=2400, turb_model="sst_2003", bm=bm)
    ver_l6.pop("cp_tri", None)
    ver_l7 = _eval_3d_wing_cutcell(opt_surf, cfg, plan, level=7, steps=4000, turb_model="sst_2003", bm=bm)
    cp_l7_opt = np.round(ver_l7.pop("cp_tri"), 4).tolist()
    print("Wing3D Optimized L7 sst_2003:", ver_l7, flush=True)

    return {
        "benchmark": "fsae_front_wing_a100_opt_e2e",
        "geometry": {
            "source": "fsae_aero.geometry.build_fsae_front_wing(span=1.40, ride_height=0.030)",
            "triangles": int(len(wing.triangles)),
            "span_m": 1.40,
            "ground_clearance_m": 0.030,
        },
        "gpu_telemetry": gpu_telemetry,
        "turb_model": "sst_2003",
        "baseline_grid_study": gs,
        "adjoint_optimization_L6": {
            **summary,
            "ffd_shape": [3, 3, 2],
            "symmetry_axis": 1,
            "wall_s": opt_wall_s,
        },
        "verification_sst_2003": {
            "L6": ver_l6,
            "L7": ver_l7,
            "optimized_surface_L7_cp": cp_l7_opt,
            "optimized_triangles_shape": list(opt_surf.triangles.shape),
            "optimized_surface_triangles": np.round(opt_surf.triangles, 5).tolist(),
        },
        "total_wall_s": float(time.monotonic() - t_gs0),
    }


def main() -> None:
    gpu_telemetry, arch, _ = _detect_sm_arch()
    print("Detected GPU:", gpu_telemetry, "Target arch:", arch, flush=True)
    ptxas = _build_native(arch)
    os.chdir("app")

    from fsae_aero import compat
    info = compat.linkage()
    assert info["cuda_available"] and info["probe"]["cuda_linked"], info
    local = compat.extension().fsae_local_bytes()
    assert local == 0, local
    print("CUDA linkage OK, local_bytes=0", flush=True)

    c1 = run_drivaer_a100(gpu_telemetry, arch, ptxas, info["intellfoam_version"])
    print("DRIVAER_A100_RESULT=" + json.dumps(c1, allow_nan=False), flush=True)

    c2 = run_wing2d_a100(gpu_telemetry)
    print("WING2D_A100_RESULT=" + json.dumps(c2, allow_nan=False), flush=True)

    c3 = run_wing3d_a100(gpu_telemetry)
    print("WING3D_A100_RESULT=" + json.dumps(c3, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
'''


def build_job(runtime: Path, root: Path = ROOT) -> str:
    tracked = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        .decode()
        .split("\0")
    )
    files: dict[str, Path] = {
        "app/" + name: root / name
        for name in tracked
        if name
        and (
            name.startswith(("src/", "native/", "presets/"))
            or name in ("pyproject.toml", "CMakeLists.txt")
        )
    }
    package = Path(compat.intellfoam.__file__).parent
    files.update(
        {
            "python/intellfoam/" + str(p.relative_to(package)): p
            for p in package.rglob("*.py")
        }
    )
    raw = compat.colab_pack.collect_runtime_bundle(runtime, extra_files=files)
    stream = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(raw)) as source,
        zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as dest,
    ):
        for name in source.namelist():
            if (
                name.startswith(("app/", "include/", "src/"))
                or name in ("generated/ir_runtime.c", "LICENSE")
                or (
                    name.startswith("python/")
                    and (name.endswith(".py") or name.endswith("/colab_t4.json") or name.endswith(".json"))
                )
            ):
                dest.writestr(name, source.read(name))
        dest.writestr("a100_showcase_runner.py", REMOTE_RUNNER)
    payload = stream.getvalue()
    sha = hashlib.sha256(payload).hexdigest()
    b64 = base64.b64encode(payload)
    return f"""import base64,hashlib,io,os,pathlib,subprocess,sys,tempfile,zipfile
payload=base64.b64decode({b64!r})
assert hashlib.sha256(payload).hexdigest()=={sha!r}
with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp).resolve()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for info in zf.infolist():
            target=(root/info.filename).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError(f'Unsafe archive member: {{info.filename}}')
        zf.extractall(root)
    env=dict(os.environ, PYTHONPATH=tmp+'/app/src:'+tmp+'/python', IR_BUILD=tmp+'/build-ci',
             OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    with subprocess.Popen([sys.executable,'-u',tmp+'/a100_showcase_runner.py'],cwd=tmp,env=env,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
        markers = set()
        for line in proc.stdout:
            if not (line.startswith('DRIVAER_A100_RESULT=') or line.startswith('WING2D_A100_RESULT=') or line.startswith('WING3D_A100_RESULT=')):
                print(line, end='', flush=True)
            else:
                key = line.split('=', 1)[0]
                markers.add(key)
                print(line, end='', flush=True)
        if proc.wait() or len(markers) < 3:
            raise RuntimeError(f'A100 showcase failed (markers={{sorted(markers)}})')
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path, help="IntellFOAM runtime root")
    parser.add_argument("output", type=Path, help="Output standalone Colab .py path (outside repo)")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(ROOT.resolve()):
        parser.error("Keep generated standalone Colab scripts outside the repository")
    script = build_job(args.runtime, ROOT)
    args.output.write_text(script, encoding="utf-8")
    args.output.chmod(0o600)
    print(f"Wrote {args.output} ({len(script):,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
