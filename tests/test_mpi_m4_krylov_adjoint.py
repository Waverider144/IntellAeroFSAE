"""M4 tests: distributed CGS2-GMRES Krylov solver and parallel discrete WM-IBM adjoint."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_mpirun_4_cgs2_gmres_and_parallel_ibm_adjoint(tmp_path: Path) -> None:
    """Verify 4-rank CGS2-GMRES, <Jv,y>==<v,J^T y>, and 4-rank vs serial + FD IBMAdjoint."""
    mpirun = shutil.which("mpirun")
    assert mpirun is not None
    script = tmp_path / "mpi_m4_check.py"
    out_np1 = tmp_path / "out_1.json"
    out_np4 = tmp_path / "out_4.json"
    script.write_text(
        """
import json, sys
import numpy as np
from mpi4py import MPI
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.physics.ibm_ac_solver import IBMACSolver, build_background_octree
from fsae_aero.physics.ibm_adjoint import IBMAdjoint, ibm_steady_solve
from fsae_aero.parallel import (
    DistributedIBMACSolver,
    DistributedIBMAdjoint,
    DistributedIBMLinearization,
    distributed_cgs2_gmres,
    distributed_ibm_steady_solve,
)

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

v = np.array([
    [-0.15, -0.20, 0.12], [0.15, -0.20, 0.12], [0.15, 0.24, 0.12], [-0.15, 0.24, 0.12],
    [-0.15, -0.20, 0.30], [0.15, -0.20, 0.30], [0.15, 0.24, 0.30], [-0.15, 0.24, 0.30],
], dtype=float)
idx = np.array([
    [0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
    [2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5],
])
base_tris = v[idx]
surf = ingest.from_triangles(base_tris, tags="body", units="m", orient=False)
sdf = SignedDistanceField(surf)
mesh = build_background_octree(surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0), sdf=sdf)
plan = BudgetManager("auto").plan(n_cells=64, level=3, p=1)

# 1. Test CGS2-GMRES + exact <J v, y> == <v, J^T y> with WM-IBM enabled
cfg_wm = {
    "speed": 18.0, "ground_speed": 18.0, "rho": 1.225, "mu": 1.81e-5,
    "steps": 25, "farfield": True, "cfl": 0.6, "tolerance": 1e-9,
    "ibm_eta": 1e-8, "ibm_eps": 0.09, "ibm_wall_model": True,
}
d_wm = DistributedIBMACSolver(mesh, sdf, cfg_wm, plan, comm)
d_wm.forward()
lin = DistributedIBMLinearization(d_wm)
rng = np.random.default_rng(77 + rank)
n_dof_own = 4 * d_wm.sub.n_owned
v_vec = rng.normal(size=n_dof_own)
y_vec = rng.normal(size=n_dof_own)
jv = lin.matvec(v_vec)
jty = lin.rmatvec(y_vec)
lhs = d_wm.sub.sf_comm.allreduce_sum(float(np.dot(jv, y_vec)))
rhs = d_wm.sub.sf_comm.allreduce_sum(float(np.dot(v_vec, jty)))
rel_adj = abs(lhs - rhs) / max(abs(lhs), 1.0)
assert rel_adj < 1e-11, f"<Jv, y> vs <v, J^Ty> rel_adj={rel_adj}"

rhs_lin = rng.normal(size=n_dof_own)
x_gmres, rel_res, _ = distributed_cgs2_gmres(
    lin.matvec, rhs_lin, comm, precond=lin._precond, restart=50, rtol=1e-10, maxiter=400
)
assert rel_res < 1e-9, f"GMRES rel_res={rel_res}"

# 2. Smooth Brinkman Newton solve + distributed discrete adjoint vs serial & FD
cfg_smooth = {
    "speed": 18.0, "ground_speed": 18.0, "rho": 1.225, "mu": 1.81e-5,
    "steps": 35, "farfield": True, "cfl": 0.6, "tolerance": 1e-9,
    "ibm_eta": 1e-4, "ibm_eps": 0.09, "ibm_wall_model": False,
}
d_sol = DistributedIBMACSolver(mesh, sdf, cfg_smooth, plan, comm)
d_sol.forward()
st = distributed_ibm_steady_solve(d_sol, max_wall_sec=60.0)
assert st["converged"]
adj_res = DistributedIBMAdjoint(d_sol).surface_gradient([1.0, 0.0, 0.0])
tgrad = adj_res["total_translation_grad"]
drag = float(d_sol.forces()[0])

serial_tgrad = None
fd_dz = None
if size == 1:
    s_sol = IBMACSolver(mesh, sdf, cfg_smooth, plan)
    s_sol.forward()
    ibm_steady_solve(s_sol, max_wall_sec=60.0, linear_solver="direct")
    serial_tgrad = IBMAdjoint(s_sol, linear_solver="direct").surface_gradient([1.0, 0.0, 0.0])["total_translation_grad"]

    def _drag_dz(dz):
        sh = ingest.from_triangles(base_tris + np.array([0.0, 0.0, dz]), tags="body", units="m", orient=False)
        sdf_s = SignedDistanceField(sh)
        mesh_s = build_background_octree(surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0), sdf=sdf_s)
        sol_s = IBMACSolver(mesh_s, sdf_s, cfg_smooth, plan)
        sol_s.forward()
        ibm_steady_solve(sol_s, max_wall_sec=60.0, linear_solver="direct")
        return float(sol_s.forces(sol_s.state)[0])

    h = 1e-5
    fd_dz = (_drag_dz(h) - _drag_dz(-h)) / (2.0 * h)

if rank == 0:
    with open(sys.argv[1], "w") as fh:
        json.dump(
            {
                "drag": drag,
                "tgrad": tgrad.tolist(),
                "serial_tgrad": serial_tgrad.tolist() if serial_tgrad is not None else None,
                "fd_dz": fd_dz,
            },
            fh,
        )
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    subprocess.run([mpirun, "-np", "1", sys.executable, str(script), str(out_np1)], env=env, check=True)
    subprocess.run([mpirun, "-np", "4", sys.executable, str(script), str(out_np4)], env=env, check=True)

    import numpy as np

    d1 = json.loads(out_np1.read_text(encoding="utf-8"))
    d4 = json.loads(out_np4.read_text(encoding="utf-8"))

    g_serial = np.array(d1["serial_tgrad"], dtype=float)
    g_1 = np.array(d1["tgrad"], dtype=float)
    g_4 = np.array(d4["tgrad"], dtype=float)
    fd_dz = float(d1["fd_dz"])

    assert np.linalg.norm(g_1 - g_serial) / max(np.linalg.norm(g_serial), 1.0) < 1e-7
    assert np.linalg.norm(g_4 - g_serial) / max(np.linalg.norm(g_serial), 1.0) < 1e-7
    assert abs(g_4[2] - fd_dz) / max(abs(fd_dz), 1e-6) < 1e-3
