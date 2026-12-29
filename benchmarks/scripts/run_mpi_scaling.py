"""Local mpirun Strong Scaling & Weak Scaling benchmark for IntellAero-FSAE (M5)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
WORKER_SCRIPT = """
import json, sys, time
import numpy as np
from mpi4py import MPI
from fsae_aero.geometry import cutcell_builder, ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.physics.ibm_ac_solver import build_background_octree
from fsae_aero.parallel import DistributedCutCellACSolver, DistributedIBMACSolver
from fsae_aero.workflows.optimization import dirty_wing

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
mode = sys.argv[1]      # strong_ibm | strong_cutcell | weak_ibm
n_steps = int(sys.argv[2])
out_path = sys.argv[3]

plan = {"cells": 2_000_000, "extension_precision": "f64", "level": 4, "p": 1}

if mode in ("strong_ibm", "strong_cutcell"):
    raw = dirty_wing(0.55)
    surf = ingest.from_triangles(
        raw.triangles,
        raw.tags,
        units="m",
        ride_height=0.027,
        orient=False,
    )
    cfg = {
        "speed": 30.0,
        "ground_speed": 30.0,
        "rho": 1.225,
        "mu": 1.81e-5,
        "steps": n_steps,
        "farfield": True if mode == "strong_ibm" else False,
        "cfl": 0.6,
        "tolerance": 1e-12,
        "ibm_eta": 1e-8,
        "ibm_wall_model": True,
    }
    if mode == "strong_ibm":
        sdf = SignedDistanceField(surf)
        mesh = build_background_octree(
            surf, level=7, base_level=4, length=1.6, origin=(-0.45, -0.8, 0.0), halo=2, sdf=sdf
        )
        solver = DistributedIBMACSolver(mesh, sdf, cfg, plan, comm)
    else:
        mesh = cutcell_builder.build(
            surf, level=7, base_level=4, length=1.6, origin=(-0.45, -0.8, 0.0), halo=2, enforce_2to1=True
        )
        solver = DistributedCutCellACSolver(mesh, cfg, plan, comm)
else:
    # Weak scaling: p non-overlapping wing segments inside [0, 2.4]^3 with base_level=3, level=7, halo=2
    # Keeps ~constant owned refined cells per rank across np = 1, 2, 4, 8.
    v_box = np.array([
        [-0.08, -0.09, 0.08], [0.08, -0.09, 0.08], [0.08, 0.09, 0.08], [-0.08, 0.09, 0.08],
        [-0.08, -0.09, 0.16], [0.08, -0.09, 0.16], [0.08, 0.09, 0.16], [-0.08, 0.09, 0.16],
    ], dtype=float)
    idx_box = np.array([
        [0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
        [2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5],
    ])
    base_tris = v_box[idx_box]
    # Place up to 8 well-separated copies inside [-0.6, 1.8] x [-0.9, 1.5] x [0, 2.4]
    offsets = [
        (0.0, -0.5, 0.0), (0.0, 0.5, 0.0),
        (0.7, -0.5, 0.0), (0.7, 0.5, 0.0),
        (0.0, -0.5, 0.65), (0.0, 0.5, 0.65),
        (0.7, -0.5, 0.65), (0.7, 0.5, 0.65),
    ]
    tris_list = [base_tris + np.array(offsets[k])[None, None, :] for k in range(size)]
    surf = ingest.from_triangles(np.vstack(tris_list), tags="convoy", units="m", orient=False)
    sdf = SignedDistanceField(surf)
    mesh = build_background_octree(
        surf, level=7, base_level=3, length=2.4, origin=(-0.6, -1.2, 0.0), halo=2, sdf=sdf
    )
    cfg = {
        "speed": 30.0,
        "ground_speed": 30.0,
        "rho": 1.225,
        "mu": 1.81e-5,
        "steps": n_steps,
        "farfield": True,
        "cfl": 0.6,
        "tolerance": 1e-12,
        "ibm_eta": 1e-8,
        "ibm_wall_model": True,
    }
    solver = DistributedIBMACSolver(mesh, sdf, cfg, plan, comm)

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

n_own = int(solver.sub.n_owned)
n_gh = int(solver.sub.n_ghost)
min_own = int(comm.allreduce(n_own, op=MPI.MIN))
max_own = int(comm.allreduce(n_own, op=MPI.MAX))
tot_own = int(comm.allreduce(n_own, op=MPI.SUM))
tot_gh = int(comm.allreduce(n_gh, op=MPI.SUM))

if rank == 0:
    payload = {
        "mode": mode,
        "ranks": size,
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
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
"""


def main() -> None:
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        raise RuntimeError("mpirun not found in PATH")

    rank_counts = [1, 2, 4, 8]
    n_steps = 20
    tmp_dir = ROOT / "build" / "mpi_bench_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    worker = tmp_dir / "bench_worker.py"
    worker.write_text(WORKER_SCRIPT, encoding="utf-8")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    results: dict[str, list[dict]] = {
        "strong_ibm": [],
        "strong_cutcell": [],
        "weak_ibm": [],
    }
    for mode in ("strong_ibm", "strong_cutcell", "weak_ibm"):
        for np_cnt in rank_counts:
            out_json = tmp_dir / f"{mode}_np{np_cnt}.json"
            subprocess.run(
                [mpirun, "-np", str(np_cnt), sys.executable, str(worker), mode, str(n_steps), str(out_json)],
                cwd=str(ROOT),
                env=env,
                check=True,
            )
            rec = json.loads(out_json.read_text(encoding="utf-8"))
            results[mode].append(rec)

        t1 = results[mode][0]["wall_s"]
        for rec in results[mode]:
            p = rec["ranks"]
            if mode.startswith("strong"):
                speedup = t1 / max(rec["wall_s"], 1e-12)
                rec["speedup"] = round(speedup, 4)
                rec["efficiency"] = round(speedup / p, 4)
            else:
                weak_eff = t1 / max(rec["wall_s"], 1e-12)
                rec["weak_efficiency"] = round(weak_eff, 4)

    scorecard = {
        "host": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "omp_num_threads": 1,
        },
        "rank_counts": rank_counts,
        "steps_measured": n_steps,
        "strong_ibm": results["strong_ibm"],
        "strong_cutcell": results["strong_cutcell"],
        "weak_ibm": results["weak_ibm"],
    }

    sc_path = ROOT / "benchmarks" / "scorecards" / "mpi_cpu_scaling.json"
    sc_path.parent.mkdir(parents=True, exist_ok=True)
    sc_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    md_lines = [
        "# Local Multi-Rank MPI CPU Scaling Report (M5)",
        "",
        f"- **Environment**: pure local CPU (`mpirun -np 1,2,4,8`, `OMP_NUM_THREADS=1`, `{n_steps}` timed steps after 3-step warmup).",
        "",
        "## Strong Scaling — 3D Front Wing (L7 WM-IBM)",
        "",
        "| Ranks | Total Cells | Min/Max Owned | Ghost Cells | Load Imbalance | Wall Time (s) | Throughput (cells/s) | Speedup | Parallel Eff. |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results["strong_ibm"]:
        md_lines.append(
            f"| {r['ranks']} | {r['n_cells']:,} | {r['owned_min']:,}/{r['owned_max']:,} | {r['ghost_total']:,} | {r['load_imbalance']:.3f} | {r['wall_s']:.4f} | {r['cells_per_s']:,.0f} | {r['speedup']:.2f}x | {100*r['efficiency']:.1f}% |"
        )

    md_lines += [
        "",
        "## Strong Scaling — 3D Front Wing (L7 Cut-Cell + 2-Layer Delta-SRD)",
        "",
        "| Ranks | Total Cells | Min/Max Owned | Ghost Cells | Load Imbalance | Wall Time (s) | Throughput (cells/s) | Speedup | Parallel Eff. |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results["strong_cutcell"]:
        md_lines.append(
            f"| {r['ranks']} | {r['n_cells']:,} | {r['owned_min']:,}/{r['owned_max']:,} | {r['ghost_total']:,} | {r['load_imbalance']:.3f} | {r['wall_s']:.4f} | {r['cells_per_s']:,.0f} | {r['speedup']:.2f}x | {100*r['efficiency']:.1f}% |"
        )

    md_lines += [
        "",
        "## Weak Scaling — Scaled Multi-Body L7 WM-IBM (~Fixed Owned Cells/Rank)",
        "",
        "| Ranks | Total Cells | Avg Cells/Rank | Ghost Cells | Load Imbalance | Wall Time (s) | Throughput (cells/s) | Weak Eff. |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results["weak_ibm"]:
        md_lines.append(
            f"| {r['ranks']} | {r['n_cells']:,} | {r['cells_per_rank_avg']:,.0f} | {r['ghost_total']:,} | {r['load_imbalance']:.3f} | {r['wall_s']:.4f} | {r['cells_per_s']:,.0f} | {100*r['weak_efficiency']:.1f}% |"
        )

    rep_path = ROOT / "benchmarks" / "reports" / "mpi_cpu_scaling.md"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Wrote {sc_path} and {rep_path}")


if __name__ == "__main__":
    main()
