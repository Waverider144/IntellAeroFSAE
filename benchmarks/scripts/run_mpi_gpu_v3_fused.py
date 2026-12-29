"""GPU v3 regression: Live Blind Test + Fused CUDA Kernels (parity, L7, Dense, ~700k Sat, Weak) on 8x RTX 4090 D."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import platform
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

BLIND_PROBE_SCRIPT = """
import json, sys
from mpi4py import MPI
from fsae_aero import compat
from fsae_aero.budget import BudgetManager

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
prof = compat.blind_probe.calibrate_blind(comm=comm, use_cache=False)
bm = BudgetManager("auto")
plan_dense = bm.plan(n_cells=300_000, level=0, p=1)
plan_small = bm.plan(n_cells=8_000, level=0, p=1)
if rank == 0:
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        json.dump({
            "hw_fingerprint": prof.hw_fingerprint,
            "mpi_size": prof.mpi_size,
            "gpu_available": prof.gpu_available,
            "gpu_name": prof.gpu_name,
            "gpu_vram_mib": prof.gpu_vram_mib,
            "cpu_triad_gb_s": prof.cpu_triad_gb_s,
            "cpu_peak_gflops_f64": prof.cpu_peak_gflops_f64,
            "cpu_omp_overhead_s": prof.cpu_omp_overhead_s,
            "gpu_triad_gb_s": prof.gpu_triad_gb_s,
            "gpu_peak_gflops_f64": prof.gpu_peak_gflops_f64,
            "gpu_peak_gflops_f32": prof.gpu_peak_gflops_f32,
            "gpu_fp64_to_fp32_ratio": prof.gpu_fp64_to_fp32_ratio,
            "gpu_launch_latency_s": prof.gpu_launch_latency_s,
            "pcie_h2d_alpha_s": prof.pcie_h2d_alpha_s,
            "pcie_h2d_gb_s": prof.pcie_h2d_gb_s,
            "pcie_d2h_alpha_s": prof.pcie_d2h_alpha_s,
            "pcie_d2h_gb_s": prof.pcie_d2h_gb_s,
            "mpi_alpha_s": prof.mpi_alpha_s,
            "mpi_beta_s_per_byte": prof.mpi_beta_s_per_byte,
            "mpi_bw_gb_s": (1.0 / (prof.mpi_beta_s_per_byte * 1e9)) if prof.mpi_beta_s_per_byte > 0 else 0.0,
            "mpi_allreduce_s": prof.mpi_allreduce_s,
            "calibration_wall_s": prof.calibration_wall_s,
            "policy": bm.policy,
            "plan_dense": plan_dense,
            "plan_small": plan_small,
        }, fh, indent=2)
"""

PARITY_SCRIPT = """
import json, sys
import numpy as np
from mpi4py import MPI
from fsae_aero.geometry import cutcell_builder, ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.physics.ibm_ac_solver import build_background_octree
from fsae_aero.parallel import DistributedCutCellACSolver, DistributedIBMACSolver

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

v = np.array([
    [-0.15, -0.25, 0.08], [0.15, -0.25, 0.08], [0.15, 0.25, 0.08], [-0.15, 0.25, 0.08],
    [-0.15, -0.25, 0.24], [0.15, -0.25, 0.24], [0.15, 0.25, 0.24], [-0.15, 0.25, 0.24],
], dtype=float)
idx = np.array([
    [0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
    [2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5],
])
surf = ingest.from_triangles(v[idx], tags="front_wing", units="m", orient=False)
plan = {"cells": 64, "extension_precision": "f64", "level": 3, "p": 1}
cfg_ibm = {"speed": 20.0, "ground_speed": 20.0, "rho": 1.225, "mu": 1.81e-5, "steps": 20, "farfield": True, "cfl": 0.6, "tolerance": 1e-12, "ibm_eta": 1e-8, "ibm_wall_model": True}
cfg_cc = {"speed": 20.0, "ground_speed": 20.0, "rho": 1.225, "mu": 1.81e-5, "steps": 20, "farfield": False, "cfl": 0.6, "tolerance": 1e-12}

sdf = SignedDistanceField(surf)
ibm_mesh = build_background_octree(surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0), sdf=sdf)
cc_mesh = cutcell_builder.build(surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0), enforce_2to1=True)

d_ibm = DistributedIBMACSolver(ibm_mesh, sdf, cfg_ibm, plan, comm, backend="cuda")
r_ibm = d_ibm.forward()
d_cc = DistributedCutCellACSolver(cc_mesh, cfg_cc, plan, comm, backend="cuda")
r_cc = d_cc.forward()

cpu_ibm_diff = None
cpu_cc_diff = None
if size == 1:
    c_ibm = DistributedIBMACSolver(ibm_mesh, sdf, cfg_ibm, plan, comm, backend="native_cpu")
    c_ibm.forward()
    cpu_ibm_diff = float(np.max(np.abs(d_ibm.state - c_ibm.state)))
    c_cc = DistributedCutCellACSolver(cc_mesh, cfg_cc, plan, comm, backend="native_cpu")
    c_cc.forward()
    cpu_cc_diff = float(np.max(np.abs(d_cc.state - c_cc.state)))

devs = comm.gather(int(d_ibm.gpu_device), root=0)
ibm_sum_sq = d_ibm.sub.sf_comm.allreduce_sum(float(np.sum(d_ibm.state[:d_ibm.sub.n_owned]**2)))
cc_sum_sq = d_cc.sub.sf_comm.allreduce_sum(float(np.sum(d_cc.state[:d_cc.sub.n_owned]**2)))

if rank == 0:
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        json.dump({
            "devices": devs,
            "cpu_ibm_diff": cpu_ibm_diff,
            "cpu_cc_diff": cpu_cc_diff,
            "ibm_force": r_ibm["forces"].tolist(),
            "ibm_sum_sq": ibm_sum_sq,
            "cc_force": r_cc["forces"].tolist(),
            "cc_sum_sq": cc_sum_sq,
        }, fh)
"""

SCALING_WORKER = """
import json, pickle, sys, time
import numpy as np
from mpi4py import MPI
from fsae_aero.geometry import cutcell_builder, ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.parallel import DistributedCutCellACSolver, DistributedIBMACSolver
from fsae_aero.physics.ibm_ac_solver import build_background_octree
from fsae_aero.workflows.optimization import dirty_wing

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
mode = sys.argv[1]
n_steps = int(sys.argv[2])
out_path = sys.argv[3]
sat_pkl = sys.argv[4] if len(sys.argv) > 4 else ""

plan = {"cells": 10_000_000, "extension_precision": "f64", "level": 4, "p": 1}

if mode in ("l7_ibm", "l7_cutcell"):
    raw = dirty_wing(0.55)
    surf = ingest.from_triangles(raw.triangles, raw.tags, units="m", ride_height=0.027, orient=False)
    cfg = {
        "speed": 30.0, "ground_speed": 30.0, "rho": 1.225, "mu": 1.81e-5,
        "steps": n_steps, "farfield": (mode == "l7_ibm"), "cfl": 0.6,
        "tolerance": 1e-12, "ibm_eta": 1e-8, "ibm_wall_model": True,
        "residual_interval": 1,
    }
    if mode == "l7_ibm":
        sdf = SignedDistanceField(surf)
        mesh = build_background_octree(surf, level=7, base_level=4, length=1.6, origin=(-0.45, -0.8, 0.0), halo=2, sdf=sdf)
        solver = DistributedIBMACSolver(mesh, sdf, cfg, plan, comm, backend="cuda")
    else:
        mesh = cutcell_builder.build(surf, level=7, base_level=4, length=1.6, origin=(-0.45, -0.8, 0.0), halo=2, enforce_2to1=True)
        solver = DistributedCutCellACSolver(mesh, cfg, plan, comm, backend="cuda")
elif mode in ("dense_ibm", "dense_cutcell"):
    raw = dirty_wing(0.55)
    surf = ingest.from_triangles(raw.triangles, raw.tags, units="m", ride_height=0.027, orient=False)
    cfg = {
        "speed": 30.0, "ground_speed": 30.0, "rho": 1.225, "mu": 1.81e-5,
        "steps": n_steps, "farfield": (mode == "dense_ibm"), "cfl": 0.6,
        "tolerance": 1e-12, "ibm_eta": 1e-8, "ibm_wall_model": True,
        "residual_interval": "auto",
    }
    if mode == "dense_ibm":
        sdf = SignedDistanceField(surf)
        mesh = build_background_octree(surf, level=7, base_level=6, length=1.6, origin=(-0.45, -0.8, 0.0), halo=2, sdf=sdf)
        solver = DistributedIBMACSolver(mesh, sdf, cfg, plan, comm, backend="cuda")
    else:
        mesh = cutcell_builder.build(surf, level=7, base_level=6, length=1.6, origin=(-0.45, -0.8, 0.0), halo=1, enforce_2to1=True)
        solver = DistributedCutCellACSolver(mesh, cfg, plan, comm, backend="cuda")
elif mode == "sat_ibm":
    with open(sat_pkl, "rb") as fh:
        mesh, sdf = pickle.load(fh)
    cfg = {
        "speed": 30.0, "ground_speed": 30.0, "rho": 1.225, "mu": 1.81e-5,
        "steps": n_steps, "farfield": True, "cfl": 0.6,
        "tolerance": 1e-12, "ibm_eta": 1e-8, "ibm_wall_model": True,
        "residual_interval": "auto",
    }
    solver = DistributedIBMACSolver(mesh, sdf, cfg, plan, comm, backend="cuda")
else:
    v_box = np.array([
        [-0.08, -0.09, 0.08], [0.08, -0.09, 0.08], [0.08, 0.09, 0.08], [-0.08, 0.09, 0.08],
        [-0.08, -0.09, 0.16], [0.08, -0.09, 0.16], [0.08, 0.09, 0.16], [-0.08, 0.09, 0.16],
    ], dtype=float)
    idx_box = np.array([
        [0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
        [2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5],
    ])
    base_tris = v_box[idx_box]
    offsets = [
        (0.0, -0.6, 0.0), (0.0, 0.6, 0.0),
        (0.9, -0.6, 0.0), (0.9, 0.6, 0.0),
        (0.0, -0.6, 0.85), (0.0, 0.6, 0.85),
        (0.9, -0.6, 0.85), (0.9, 0.6, 0.85),
    ]
    tris_list = [base_tris + np.array(offsets[k])[None, None, :] for k in range(size)]
    surf = ingest.from_triangles(np.vstack(tris_list), tags="convoy", units="m", orient=False)
    sdf = SignedDistanceField(surf)
    mesh = build_background_octree(surf, level=8, base_level=4, length=3.2, origin=(-0.6, -1.6, 0.0), halo=2, sdf=sdf)
    cfg = {
        "speed": 30.0, "ground_speed": 30.0, "rho": 1.225, "mu": 1.81e-5,
        "steps": n_steps, "farfield": True, "cfl": 0.6,
        "tolerance": 1e-12, "ibm_eta": 1e-8, "ibm_wall_model": True,
        "residual_interval": "auto",
    }
    solver = DistributedIBMACSolver(mesh, sdf, cfg, plan, comm, backend="cuda")

# Warmup (3 steps)
solver.cfg["steps"] = 3
solver.forward()
solver.state[:] = 0.0
solver.state[:, 1] = solver.speed
solver.cfg["steps"] = n_steps

comm.Barrier()
t0 = time.perf_counter()
res = solver.forward()
comm.Barrier()
t1 = time.perf_counter()
wall_s = float(comm.allreduce(t1 - t0, op=MPI.MAX))

devs = comm.gather(int(solver.gpu_device), root=0)
n_own = int(solver.sub.n_owned)
min_own = int(comm.allreduce(n_own, op=MPI.MIN))
max_own = int(comm.allreduce(n_own, op=MPI.MAX))
tot_own = int(comm.allreduce(n_own, op=MPI.SUM))
tot_gh = int(comm.allreduce(int(solver.sub.n_ghost), op=MPI.SUM))

if rank == 0:
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({
            "mode": mode,
            "ranks": size,
            "gpu_devices": devs,
            "n_steps": n_steps,
            "n_cells": tot_own,
            "cells_per_rank_avg": tot_own / size,
            "owned_min": min_own,
            "owned_max": max_own,
            "ghost_total": tot_gh,
            "load_imbalance": float(res["load_imbalance"]),
            "wall_s": wall_s,
            "step_ms": 1000.0 * wall_s / n_steps,
            "cells_per_s": tot_own * n_steps / max(wall_s, 1e-12),
            "forces": [float(x) for x in res["forces"]],
        }, fh, indent=2)
"""


def _build_sat_cache(sat_pkl: Path) -> int:
    from fsae_aero.geometry import ingest
    from fsae_aero.geometry.sdf_field import SignedDistanceField
    from fsae_aero.physics.ibm_ac_solver import build_background_octree

    v = np.array(
        [
            [-0.45, -0.65, 0.06], [0.55, -0.65, 0.06], [0.55, 0.65, 0.06], [-0.45, 0.65, 0.06],
            [-0.45, -0.65, 0.66], [0.55, -0.65, 0.66], [0.55, 0.65, 0.66], [-0.45, 0.65, 0.66],
        ],
        dtype=float,
    )
    idx = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ]
    )
    surf = ingest.from_triangles(v[idx], tags="sat_box", units="m", orient=False)
    sdf = SignedDistanceField(surf)
    mesh = build_background_octree(
        surf, level=8, base_level=6, length=1.6, origin=(-0.6, -0.8, 0.0), halo=4, sdf=sdf
    )
    with open(sat_pkl, "wb") as fh:
        pickle.dump((mesh, sdf), fh, protocol=pickle.HIGHEST_PROTOCOL)
    return int(len(mesh.dx))


def main() -> None:
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        raise RuntimeError("mpirun not found")
    tmp = ROOT / "build" / "gpu_v3_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    # 1. Live Blind Probe + BudgetManager("auto") verification (8 GPUs, no cache)
    bp_script = tmp / "blind_probe.py"
    bp_script.write_text(BLIND_PROBE_SCRIPT, encoding="utf-8")
    bp_json = tmp / "blind_probe.json"
    subprocess.run([mpirun, "-np", "8", sys.executable, str(bp_script), str(bp_json)], env=env, check=True)
    blind = json.loads(bp_json.read_text(encoding="utf-8"))
    pol = blind["policy"]
    assert pol["scheduler_source"] == "blind_test", f"unexpected scheduler_source: {pol}"
    assert blind["gpu_available"], "expected GPU available during blind probe"
    assert blind["gpu_fp64_to_fp32_ratio"] < 0.05, f"unexpected f64/f32 ratio: {blind['gpu_fp64_to_fp32_ratio']}"
    assert pol["extension_precision"] == "f32" and pol["precision"] == "mixed", f"unexpected policy: {pol}"
    print(
        f"V3_BLIND gpu={blind['gpu_name']} triad={blind['gpu_triad_gb_s']:.1f}GB/s "
        f"f64={blind['gpu_peak_gflops_f64']:.1f}GF f32={blind['gpu_peak_gflops_f32']:.1f}GF "
        f"ratio={blind['gpu_fp64_to_fp32_ratio']:.4f} launch={blind['gpu_launch_latency_s']*1e6:.2f}us "
        f"pcie_h2d={blind['pcie_h2d_gb_s']:.2f}GB/s mpi_alpha={blind['mpi_alpha_s']*1e6:.2f}us "
        f"cal_wall={blind['calibration_wall_s']:.3f}s policy=({pol['precision']},{pol['extension_precision']})"
    )

    # 2. Parity: CPU vs GPU + 1-GPU vs 4-GPU
    p_script = tmp / "parity.py"
    p_script.write_text(PARITY_SCRIPT, encoding="utf-8")
    p1, p4 = tmp / "p1.json", tmp / "p4.json"
    subprocess.run([mpirun, "-np", "1", sys.executable, str(p_script), str(p1)], env=env, check=True)
    subprocess.run([mpirun, "-np", "4", sys.executable, str(p_script), str(p4)], env=env, check=True)

    d1 = json.loads(p1.read_text(encoding="utf-8"))
    d4 = json.loads(p4.read_text(encoding="utf-8"))
    assert d4["devices"] == [0, 1, 2, 3], f"unexpected gpu mapping: {d4['devices']}"
    assert d1["cpu_ibm_diff"] < 1e-12 and d1["cpu_cc_diff"] < 1e-12, f"CPU-GPU parity failed: {d1}"
    f1_i, f4_i = np.array(d1["ibm_force"]), np.array(d4["ibm_force"])
    f1_c, f4_c = np.array(d1["cc_force"]), np.array(d4["cc_force"])
    ibm_f_rel = float(np.max(np.abs(f1_i - f4_i)) / max(float(np.max(np.abs(f1_i))), 1.0))
    cc_f_rel = float(np.max(np.abs(f1_c - f4_c)) / max(float(np.max(np.abs(f1_c))), 1.0))
    ibm_s_rel = abs(d1["ibm_sum_sq"] - d4["ibm_sum_sq"]) / max(d1["ibm_sum_sq"], 1.0)
    cc_s_rel = abs(d1["cc_sum_sq"] - d4["cc_sum_sq"]) / max(d1["cc_sum_sq"], 1.0)
    print(
        f"V3_PARITY devices={d4['devices']} cpu_ibm={d1['cpu_ibm_diff']:.2e} cpu_cc={d1['cpu_cc_diff']:.2e} "
        f"ibm_1vs4_f={ibm_f_rel:.2e} ibm_1vs4_s={ibm_s_rel:.2e} cc_1vs4_f={cc_f_rel:.2e} cc_1vs4_s={cc_s_rel:.2e}"
    )
    assert ibm_f_rel < 1e-12 and ibm_s_rel < 1e-12
    assert cc_f_rel < 1e-12 and cc_s_rel < 1e-12

    # 3. Build cached ~700k-cell GPU-saturating mesh once
    sat_pkl = tmp / "sat_ibm.pkl"
    n_sat = _build_sat_cache(sat_pkl)
    print(f"V3_SAT_CACHE built {n_sat} cells -> {sat_pkl}")

    # 4. Scaling benchmarks
    w_script = tmp / "worker.py"
    w_script.write_text(SCALING_WORKER, encoding="utf-8")
    rank_counts = [1, 2, 4, 8]
    suites = [
        ("l7_ibm", 20, "strong"),
        ("l7_cutcell", 20, "strong"),
        ("dense_ibm", 40, "strong"),
        ("dense_cutcell", 40, "strong"),
        ("sat_ibm", 40, "strong"),
        ("weak_dense_ibm", 40, "weak"),
    ]
    results: dict[str, list[dict]] = {}
    for mode, n_steps, kind in suites:
        rows = []
        for np_cnt in rank_counts:
            out_j = tmp / f"{mode}_np{np_cnt}.json"
            cmd = [mpirun, "-np", str(np_cnt), sys.executable, str(w_script), mode, str(n_steps), str(out_j)]
            if mode == "sat_ibm":
                cmd.append(str(sat_pkl))
            subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
            rec = json.loads(out_j.read_text(encoding="utf-8"))
            assert rec["gpu_devices"] == list(range(np_cnt))
            rows.append(rec)
        t1 = rows[0]["wall_s"]
        for rec in rows:
            if kind == "strong":
                sp = t1 / max(rec["wall_s"], 1e-12)
                rec["speedup"] = round(sp, 4)
                rec["efficiency"] = round(sp / rec["ranks"], 4)
            else:
                rec["weak_efficiency"] = round(t1 / max(rec["wall_s"], 1e-12), 4)
        results[mode] = rows

    sc_path = ROOT / "benchmarks" / "scorecards" / "mpi_gpu_4090d_v3_fused.json"
    sc_path.parent.mkdir(parents=True, exist_ok=True)
    sc_path.write_text(
        json.dumps(
            {
                "host": {
                    "node": platform.node(),
                    "gpu": f"8x {blind['gpu_name']} ({int(blind['gpu_vram_mib'])} MiB)",
                    "python": platform.python_version(),
                },
                "blind_probe": blind,
                "parity": {
                    "devices": d4["devices"],
                    "cpu_ibm_diff": d1["cpu_ibm_diff"],
                    "cpu_cc_diff": d1["cpu_cc_diff"],
                    "ibm_1vs4_force_rel": ibm_f_rel,
                    "ibm_1vs4_state_rel": ibm_s_rel,
                    "cc_1vs4_force_rel": cc_f_rel,
                    "cc_1vs4_state_rel": cc_s_rel,
                },
                "rank_counts": rank_counts,
                **results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    md = [
        "# GPU-Resident Fused Multi-GPU MPI Scaling Report v3 — 8x NVIDIA GeForce RTX 4090 D",
        "",
        f"- **Node / Toolchain**: `{platform.node()}`, CUDA `sm_89`, `backend='cuda'` (Blind Test zero-hardcoding scheduler + 7 fused native `.cu` kernels eliminating ~614 micro-launches/step).",
        f"- **Live Blind Hardware Probe (`use_cache=False`, `mpirun -np 8`)**: `{blind['gpu_name']}`, DRAM Triad `{blind['gpu_triad_gb_s']:.1f} GB/s`, FP64 `{blind['gpu_peak_gflops_f64']:.1f} GFLOP/s` vs FP32 `{blind['gpu_peak_gflops_f32']:.1f} GFLOP/s` (`R_fma={blind['gpu_fp64_to_fp32_ratio']:.4f}`), launch latency `{blind['gpu_launch_latency_s']*1e6:.2f} us`, PCIe H2D `{blind['pcie_h2d_gb_s']:.2f} GB/s`, MPI `alpha={blind['mpi_alpha_s']*1e6:.2f} us` (`{blind['mpi_bw_gb_s']:.2f} GB/s`), total calibration wall `{blind['calibration_wall_s']:.3f} s` -> `BudgetManager('auto')` selected `precision='{pol['precision']}'`, `extension_precision='{pol['extension_precision']}'`, `scheduler_source='{pol['scheduler_source']}'`.",
        f"- **Parity (`devices={d4['devices']}`)**: GPU vs CPU `ibm={d1['cpu_ibm_diff']:.2e}`, `cc={d1['cpu_cc_diff']:.2e}`; 1-GPU vs 4-GPU `ibm_force={ibm_f_rel:.2e}` (`state={ibm_s_rel:.2e}`) / `cc_force={cc_f_rel:.2e}` (`state={cc_s_rel:.2e}`).",
    ]

    titles = {
        "l7_ibm": "L7 Strong Scaling (Apples-to-Apples vs v1 & v2) — 3D Front Wing WM-IBM (20 steps)",
        "l7_cutcell": "L7 Strong Scaling (Apples-to-Apples vs v1 & v2) — 3D Front Wing Cut-Cell (20 steps)",
        "dense_ibm": "Dense Strong Scaling — 3D Front Wing WM-IBM ~284k Cells (40 steps)",
        "dense_cutcell": "Dense Strong Scaling — 3D Front Wing Cut-Cell ~278k Cells (40 steps)",
        "sat_ibm": f"GPU-Saturating Strong Scaling — {n_sat:,}-Cell Box WM-IBM (40 steps)",
        "weak_dense_ibm": "Weak Scaling — Multi-Body WM-IBM (40 steps)",
    }
    for mode, _, kind in suites:
        md += ["", f"## {titles[mode]}", ""]
        if kind == "strong":
            md += [
                "| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Step (ms) | Throughput (cells/s) | Speedup | Parallel Eff. |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in results[mode]:
                md.append(
                    f"| {r['ranks']} | {r['n_cells']:,} | {r['owned_min']:,}/{r['owned_max']:,} | {r['ghost_total']:,} | {r['load_imbalance']:.3f} | {r['wall_s']:.4f} | {r['step_ms']:.3f} | {r['cells_per_s']:,.0f} | {r['speedup']:.2f}x | {100*r['efficiency']:.1f}% |"
                )
        else:
            md += [
                "| GPUs | Total Cells | Avg Cells/GPU | Ghost Cells | Load Imbal. | Wall Time (s) | Step (ms) | Throughput (cells/s) | Weak Eff. |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in results[mode]:
                md.append(
                    f"| {r['ranks']} | {r['n_cells']:,} | {r['cells_per_rank_avg']:,.0f} | {r['ghost_total']:,} | {r['load_imbalance']:.3f} | {r['wall_s']:.4f} | {r['step_ms']:.3f} | {r['cells_per_s']:,.0f} | {100*r['weak_efficiency']:.1f}% |"
                )

    rep_path = ROOT / "benchmarks" / "reports" / "mpi_gpu_4090d_v3_fused.md"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Wrote {sc_path} and {rep_path}")


if __name__ == "__main__":
    main()
