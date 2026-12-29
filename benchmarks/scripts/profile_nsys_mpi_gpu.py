"""NVTX + wall-clock phase-instrumented runner for Nsight Systems (nsys) GPU MPI profiling."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import numpy as np
from mpi4py import MPI

from fsae_aero.geometry import cutcell_builder, ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.parallel import DistributedCutCellACSolver, DistributedIBMACSolver
from fsae_aero.physics import kernels
from fsae_aero.physics.ibm_ac_solver import build_background_octree
from fsae_aero.workflows.optimization import dirty_wing


class _PhaseProfiler:
    """Nested-safe exclusive phase timer paired with CuPy NVTX ranges."""

    def __init__(self, use_nvtx: bool = True) -> None:
        self.use_nvtx = use_nvtx
        self.nvtx = None
        if use_nvtx:
            try:
                from cupy.cuda import nvtx  # type: ignore

                self.nvtx = nvtx
            except Exception:
                self.nvtx = None
        self.enabled = False
        self.exclusive: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self._stack: list[tuple[str, float, float]] = []

    def reset(self) -> None:
        self.exclusive.clear()
        self.calls.clear()
        self._stack.clear()

    @contextmanager
    def span(self, name: str):
        if not self.enabled:
            yield
            return
        if self.nvtx is not None:
            self.nvtx.RangePush(name)
        t0 = time.perf_counter()
        self._stack.append((name, t0, 0.0))
        try:
            yield
        finally:
            t1 = time.perf_counter()
            _, start_t, child_t = self._stack.pop()
            tot = t1 - start_t
            excl = max(0.0, tot - child_t)
            self.exclusive[name] = self.exclusive.get(name, 0.0) + excl
            self.calls[name] = self.calls.get(name, 0) + 1
            if self._stack:
                pname, pstart, pchild = self._stack[-1]
                self._stack[-1] = (pname, pstart, pchild + tot)
            if self.nvtx is not None:
                self.nvtx.RangePop()


def _instrument_solver(solver, profiler: _PhaseProfiler, mode: str) -> None:
    orig_ac_faces = kernels._ac_faces
    orig_offwall = kernels.offwall_wall_model
    orig_bcast = solver.sub.sf_comm.bcast
    orig_allreduce = solver.comm.allreduce

    def wrapped_ac_faces(*args, **kwargs):
        with profiler.span("ac_faces"):
            return orig_ac_faces(*args, **kwargs)

    def wrapped_offwall(*args, **kwargs):
        with profiler.span("boundary_and_wm_cuda"):
            return orig_offwall(*args, **kwargs)

    def wrapped_bcast(arr):
        with profiler.span("mpi_halo_bcast"):
            return orig_bcast(arr)

    def wrapped_allreduce(val, op=None):
        with profiler.span("mpi_residual_allreduce"):
            return orig_allreduce(val, op=op)

    kernels._ac_faces = wrapped_ac_faces
    kernels.offwall_wall_model = wrapped_offwall
    solver.sub.sf_comm.bcast = wrapped_bcast

    # Wrap comm.allreduce cleanly (comm may be Cython immutable object -> proxy in solver)
    class _CommProxy:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, item):
            return getattr(self._inner, item)

        def allreduce(self, val, op=None):
            return wrapped_allreduce(val, op=op)

        def Barrier(self):
            return self._inner.Barrier()

    solver.comm = _CommProxy(solver.comm)

    if mode == "strong_ibm":
        orig_rhs = solver._explicit_rhs_local
        orig_stage = solver._implicit_stage_owned

        def wrapped_rhs(state):
            with profiler.span("rk_stage_update"):
                return orig_rhs(state)

        def wrapped_stage(base, state_eval):
            with profiler.span("rk_stage_update"):
                return orig_stage(base, state_eval)

        solver._explicit_rhs_local = wrapped_rhs
        solver._implicit_stage_owned = wrapped_stage
    else:
        orig_wall = solver._wall_source_local
        orig_raw = solver._raw_increment
        orig_inc = solver._increment_owned

        def wrapped_wall(state):
            with profiler.span("boundary_and_wm_cuda"):
                return orig_wall(state)

        def wrapped_raw(state, wall=None):
            with profiler.span("rk_stage_update"):
                return orig_raw(state, wall)

        class _CSRTimed:
            def __init__(self, mat, label):
                self._mat = mat
                self._label = label

            def __matmul__(self, x):
                with profiler.span(self._label):
                    return self._mat @ x

            def __getattr__(self, item):
                return getattr(self._mat, item)

        solver.sub.srd_M_local = _CSRTimed(solver.sub.srd_M_local, "srd_redistribution")
        solver.sub.srd_MT_local = _CSRTimed(solver.sub.srd_MT_local, "srd_redistribution")

        def wrapped_inc(state, wall=None):
            with profiler.span("srd_redistribution"):
                return orig_inc(state, wall)

        solver._wall_source_local = wrapped_wall
        solver._raw_increment = wrapped_raw
        solver._increment_owned = wrapped_inc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("strong_ibm", "strong_cutcell"), required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    plan = {"cells": 4_000_000, "extension_precision": "f64", "level": 4, "p": 1}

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

    profiler = _PhaseProfiler(use_nvtx=True)
    _instrument_solver(solver, profiler, args.mode)

    # 3-step warmup (unprofiled)
    solver.forward()
    solver.state[:] = 0.0
    solver.state[:, 1] = solver.speed
    solver.cfg["steps"] = args.steps

    profiler.reset()
    comm.Barrier()
    profiler.enabled = True
    with profiler.span("forward_total"):
        res = solver.forward()
    profiler.enabled = False
    comm.Barrier()

    wall_loc = sum(profiler.exclusive.values())
    phases = sorted(
        set().union(*comm.allgather(list(profiler.exclusive.keys())))
    )
    phase_max = {
        p: float(comm.allreduce(profiler.exclusive.get(p, 0.0), op=MPI.MAX))
        for p in phases
    }
    phase_rank0 = {p: profiler.exclusive.get(p, 0.0) for p in phases}
    calls_rank0 = {p: profiler.calls.get(p, 0) for p in phases}
    wall_max = float(comm.allreduce(wall_loc, op=MPI.MAX))
    tot_own = int(comm.allreduce(int(solver.sub.n_owned), op=MPI.SUM))

    if rank == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": args.mode,
            "ranks": size,
            "gpu_device": int(solver.gpu_device),
            "n_steps": args.steps,
            "n_cells": tot_own,
            "n_owned_rank0": int(solver.sub.n_owned),
            "n_ghost_rank0": int(solver.sub.n_ghost),
            "wall_rank0_s": wall_loc,
            "wall_max_s": wall_max,
            "exclusive_rank0_s": phase_rank0,
            "exclusive_max_s": phase_max,
            "calls_rank0": calls_rank0,
            "forces": [float(x) for x in res["forces"]],
        }
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
