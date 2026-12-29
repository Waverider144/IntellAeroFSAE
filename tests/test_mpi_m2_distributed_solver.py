"""M2 tests: 1-rank vs 4-rank mpirun parity for DistributedIBMACSolver and DistributedCutCellACSolver."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_mpirun_1vs4_ibm_and_cutcell_parity(tmp_path: Path) -> None:
    """Verify mpirun -np 1 and -np 4 match to < 1e-12 for WM-IBM and Cut-Cell Delta-SRD."""
    mpirun = shutil.which("mpirun")
    assert mpirun is not None
    script = tmp_path / "mpi_m2_check.py"
    out_np1 = tmp_path / "out_1.json"
    out_np4 = tmp_path / "out_4.json"
    script.write_text(
        """
import json, sys
import numpy as np
from mpi4py import MPI
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import cutcell_builder, ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.physics.ibm_ac_solver import IBMACSolver, build_background_octree
from fsae_aero.physics.cutcell_ac_solver import CutCellACSolver
from fsae_aero.parallel import DistributedCutCellACSolver, DistributedIBMACSolver

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

# Build deterministic 3D box wing in tunnel [0, 1.6]
v = np.array([
    [-0.15, -0.25, 0.08], [0.15, -0.25, 0.08], [0.15, 0.25, 0.08], [-0.15, 0.25, 0.08],
    [-0.15, -0.25, 0.24], [0.15, -0.25, 0.24], [0.15, 0.25, 0.24], [-0.15, 0.25, 0.24],
], dtype=float)
idx = np.array([
    [0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
    [2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5],
])
surf = ingest.from_triangles(v[idx], tags="front_wing", units="m", orient=False)
# Pin FP64 extension precision for exact <1e-12 comparison against FP64 serial SRD
# when Blind Test selects f32 extension_precision on consumer GPUs (e.g. RTX 4090).
plan = {**BudgetManager("auto").plan(n_cells=64, level=3, p=1), "extension_precision": "f64"}
cfg_ibm = {"speed": 20.0, "ground_speed": 20.0, "rho": 1.225, "mu": 1.81e-5, "steps": 20, "farfield": True, "cfl": 0.6, "tolerance": 1e-12, "ibm_eta": 1e-8, "ibm_wall_model": True}
cfg_cc = {"speed": 20.0, "ground_speed": 20.0, "rho": 1.225, "mu": 1.81e-5, "steps": 20, "farfield": False, "cfl": 0.6, "tolerance": 1e-12}

sdf = SignedDistanceField(surf)
ibm_mesh = build_background_octree(surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0), sdf=sdf)
cc_mesh = cutcell_builder.build(surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0), enforce_2to1=True)

d_ibm = DistributedIBMACSolver(ibm_mesh, sdf, cfg_ibm, plan, comm)
r_ibm = d_ibm.forward()

d_cc = DistributedCutCellACSolver(cc_mesh, cfg_cc, plan, comm)
r_cc = d_cc.forward()

# Check parity against direct single-rank reference when size == 1
if size == 1:
    s_ibm = IBMACSolver(ibm_mesh, sdf, cfg_ibm, plan)
    sr_ibm = s_ibm.forward()
    assert np.max(np.abs(d_ibm.state[:d_ibm.sub.n_owned] - s_ibm.state)) < 1e-13
    s_cc = CutCellACSolver(cc_mesh, cfg_cc, plan)
    sr_cc = s_cc.forward()
    assert np.max(np.abs(d_cc.state[:d_cc.sub.n_owned] - s_cc.state)) < 1e-12

# Gather global state norm & forces across ranks to verify 1-rank == 4-rank parity
ibm_sum_sq = d_ibm.sub.sf_comm.allreduce_sum(float(np.sum(d_ibm.state[:d_ibm.sub.n_owned]**2)))
cc_sum_sq = d_cc.sub.sf_comm.allreduce_sum(float(np.sum(d_cc.state[:d_cc.sub.n_owned]**2)))

if rank == 0:
    payload = {
        "ibm_force": r_ibm["forces"].tolist(),
        "ibm_residual": r_ibm["residual"],
        "ibm_sum_sq": ibm_sum_sq,
        "cc_force": r_cc["forces"].tolist(),
        "cc_residual": r_cc["residual"],
        "cc_sum_sq": cc_sum_sq,
    }
    with open(sys.argv[1], "w") as fh:
        json.dump(payload, fh)
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    subprocess.run([mpirun, "-np", "1", sys.executable, str(script), str(out_np1)], env=env, check=True)
    subprocess.run([mpirun, "-np", "4", sys.executable, str(script), str(out_np4)], env=env, check=True)

    d1 = json.loads(out_np1.read_text(encoding="utf-8"))
    d4 = json.loads(out_np4.read_text(encoding="utf-8"))
    import numpy as np

    f1_ibm, f4_ibm = np.array(d1["ibm_force"]), np.array(d4["ibm_force"])
    assert np.max(np.abs(f1_ibm - f4_ibm)) / max(float(np.max(np.abs(f1_ibm))), 1.0) < 1e-12
    assert abs(d1["ibm_sum_sq"] - d4["ibm_sum_sq"]) / max(d1["ibm_sum_sq"], 1.0) < 1e-13
    f1_cc, f4_cc = np.array(d1["cc_force"]), np.array(d4["cc_force"])
    assert np.max(np.abs(f1_cc - f4_cc)) / max(float(np.max(np.abs(f1_cc))), 1.0) < 1e-12
    assert abs(d1["cc_sum_sq"] - d4["cc_sum_sq"]) / max(d1["cc_sum_sq"], 1.0) < 1e-13
