"""Minimal NVTX-marked CUDA-resident MPI runner for nsys v3 launch-collapse profiling."""

from __future__ import annotations

import argparse
import time
from mpi4py import MPI

from fsae_aero.geometry import cutcell_builder, ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.parallel import DistributedCutCellACSolver, DistributedIBMACSolver
from fsae_aero.physics.ibm_ac_solver import build_background_octree
from fsae_aero.workflows.optimization import dirty_wing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("strong_ibm", "strong_cutcell"), required=True)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    plan = {"cells": 10_000_000, "extension_precision": "f64", "level": 4, "p": 1}
    raw = dirty_wing(0.55)
    surf = ingest.from_triangles(raw.triangles, raw.tags, units="m", ride_height=0.027, orient=False)
    cfg = {
        "speed": 30.0,
        "ground_speed": 30.0,
        "rho": 1.225,
        "mu": 1.81e-5,
        "steps": 3,
        "farfield": (args.mode == "strong_ibm"),
        "cfl": 0.6,
        "tolerance": 1e-12,
        "ibm_eta": 1e-8,
        "ibm_wall_model": True,
        "residual_interval": 1,
    }
    if args.mode == "strong_ibm":
        sdf = SignedDistanceField(surf)
        mesh = build_background_octree(
            surf, level=7, base_level=4, length=1.6, origin=(-0.45, -0.8, 0.0), halo=2, sdf=sdf
        )
        solver = DistributedIBMACSolver(mesh, sdf, cfg, plan, comm, backend="cuda")
    else:
        mesh = cutcell_builder.build(
            surf, level=7, base_level=4, length=1.6, origin=(-0.45, -0.8, 0.0), halo=2, enforce_2to1=True
        )
        solver = DistributedCutCellACSolver(mesh, cfg, plan, comm, backend="cuda")

    # Warmup
    solver.forward()
    solver.state[:] = 0.0
    solver.state[:, 1] = solver.speed
    solver.cfg["steps"] = args.steps

    from cupy.cuda import nvtx  # type: ignore

    comm.Barrier()
    t0 = time.perf_counter()
    nvtx.RangePush("measure_20_steps")
    res = solver.forward()
    nvtx.RangePop()
    comm.Barrier()
    t1 = time.perf_counter()
    if rank == 0:
        print(
            f"NSYS_V3_DONE mode={args.mode} ranks={comm.Get_size()} "
            f"steps={res['steps']} wall_s={t1 - t0:.4f}"
        )


if __name__ == "__main__":
    main()
