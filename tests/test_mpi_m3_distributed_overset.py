"""M3 tests: MPI-distributed overset assembly, MLS W/W^T exactness, and fringe flux conservation."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_mpirun_4_distributed_overset_exchange_and_adjoint(tmp_path: Path) -> None:
    """Verify 4-rank DistributedOversetExchange: 0 orphans, linear exactness, flux corr, W/W^T."""
    mpirun = shutil.which("mpirun")
    assert mpirun is not None
    script = tmp_path / "mpi_m3_check.py"
    script.write_text(
        """
import numpy as np
from mpi4py import MPI
from fsae_aero.overset.assembly import ACTIVE, RECEPTOR, OversetZone, assemble_overset
from fsae_aero.parallel import distribute_overset_zones

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

def make_uniform_zone(name, origin, length, n, *, outer_fringe=False, solid_center=None, solid_r=0.0, priority=0):
    h = length / n
    gx = origin[0] + (np.arange(n) + 0.5) * h
    gy = origin[1] + (np.arange(n) + 0.5) * h
    gz = origin[2] + (np.arange(n) + 0.5) * h
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    centers = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    dx = np.full(len(centers), h, dtype=float)
    volumes = dx**3
    # Internal faces
    idx_grid = np.arange(len(centers)).reshape(n, n, n)
    fi_l, fj_l, fc_l = [], [], []
    for ax in range(3):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[ax] = slice(0, n - 1)
        sl_b[ax] = slice(1, n)
        a = idx_grid[tuple(sl_a)].ravel()
        b = idx_grid[tuple(sl_b)].ravel()
        fi_l.append(a)
        fj_l.append(b)
        fc_l.append(np.full(len(a), ax + 1, dtype=np.int32))
    fi = np.concatenate(fi_l).astype(np.int32)
    fj = np.concatenate(fj_l).astype(np.int32)
    fc = np.concatenate(fc_l).astype(np.int32)
    fa = np.full(len(fi), h * h, dtype=float)
    metrics = np.column_stack([fa, np.full(len(fi), h), np.full(len(fi), 0.01)])

    outer = None
    if outer_fringe:
        I, J, K = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
        shell = (I == 0) | (I == n - 1) | (J == 0) | (J == n - 1) | (K == 0) | (K == n - 1)
        outer = np.flatnonzero(shell.ravel())

    solid_mask = None
    wdist = np.full(len(centers), 10.0, dtype=float)
    if solid_center is not None and solid_r > 0:
        d = np.linalg.norm(centers - np.asarray(solid_center)[None, :], axis=1) - solid_r
        solid_mask = d < 0.0
        wdist = np.maximum(d, 0.0)

    return OversetZone(
        name=name,
        centers=centers,
        volumes=volumes,
        dx=dx,
        faces=(fi, fj, fc, fa),
        metrics=metrics,
        outer_boundary_cells=outer,
        wall_distance=wdist,
        solid_mask=solid_mask,
        priority=priority,
        origin=np.asarray(origin, dtype=float),
        bbox=(np.asarray(origin, dtype=float), np.asarray(origin, dtype=float) + length),
    )

z_bg = make_uniform_zone("bg", (-1.0, -1.0, -1.0), 2.0, 14, outer_fringe=False, priority=0)
z_fg = make_uniform_zone("fg", (-0.45, -0.45, -0.45), 0.9, 10, outer_fringe=True, solid_center=(0.0, 0.0, 0.0), solid_r=0.14, priority=1)
zones = [z_bg, z_fg]
asm = assemble_overset(zones, double_fringe=True)
assert asm.orphan_count == 0

ex, owned_g_by_z = distribute_overset_zones(zones, asm, comm, k_stencil=16)
assert ex.orphan_count == 0

# 1. Verify linear field reproduction < 1e-11 across 4 ranks
q_lin = {}
q_exact = {}
for zi, og in enumerate(owned_g_by_z):
    c = zones[zi].centers[og]
    vals = np.column_stack([
        1.0 + 0.3 * c[:, 0] - 0.2 * c[:, 1] + 0.5 * c[:, 2],
        2.0 * c[:, 0] + c[:, 1] - 0.4 * c[:, 2],
    ])
    q_exact[zi] = vals.copy()
    q_in = vals.copy()
    rec_mask = ex.slices[zi].iblank == RECEPTOR
    q_in[rec_mask] = 0.0
    q_lin[zi] = q_in

out_lin = ex.forward_exchange(q_lin)
max_err_loc = 0.0
for zi in (0, 1):
    rec = ex.slices[zi].iblank == RECEPTOR
    if np.any(rec):
        max_err_loc = max(max_err_loc, float(np.max(np.abs(out_lin[zi][rec] - q_exact[zi][rec]))))
max_err = comm.allreduce(max_err_loc, op=MPI.MAX)
assert max_err < 1e-11, f"linear error too large: {max_err}"

# 2. Verify global fringe mass-flux conservation < 1e-13
rng = np.random.default_rng(100 + rank)
u_list, n_list, a_list = [], [], []
for zi in (0, 1):
    rec = ex.slices[zi].iblank == RECEPTOR
    cnt = int(np.sum(rec))
    if cnt:
        u_list.append(rng.normal(size=(cnt, 3)) + np.array([15.0, 0.2, -0.3]))
        norms = ex.slices[zi].centers[rec]
        norms = norms / np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-12)
        n_list.append(norms)
        a_list.append(ex.slices[zi].dx[rec] ** 2)
u_loc = np.vstack(u_list) if u_list else np.empty((0, 3))
n_loc = np.vstack(n_list) if n_list else np.empty((0, 3))
a_loc = np.concatenate(a_list) if a_list else np.empty(0)
u_corr = ex.apply_global_fringe_flux_correction(u_loc, n_loc, a_loc)
net_loc = float(np.sum((u_corr * n_loc).sum(1) * a_loc)) if len(u_corr) else 0.0
net_glob = comm.allreduce(net_loc, op=MPI.SUM)
assert abs(net_glob) < 1e-13, f"global net flux residual too large: {net_glob}"

# 3. Verify exact discrete <W q, psi> == <q, W^T psi> across 4 ranks to < 1e-13
q_rand = {zi: rng.normal(size=(len(owned_g_by_z[zi]), 4)) for zi in (0, 1)}
psi_rand = {zi: rng.normal(size=(len(owned_g_by_z[zi]), 4)) for zi in (0, 1)}
wq = ex.receptor_only_w(q_rand)
wt_psi = ex.adjoint_exchange_wt(psi_rand)

lhs_loc = sum(float(np.sum(wq[zi] * psi_rand[zi])) for zi in (0, 1))
rhs_loc = sum(float(np.sum(q_rand[zi] * wt_psi[zi])) for zi in (0, 1))
lhs = comm.allreduce(lhs_loc, op=MPI.SUM)
rhs = comm.allreduce(rhs_loc, op=MPI.SUM)
assert abs(lhs) > 1.0
rel = abs(lhs - rhs) / max(abs(lhs), 1.0)
assert rel < 1e-13, f"W/W^T adjoint mismatch: {rel}"
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    subprocess.run([mpirun, "-np", "4", sys.executable, str(script)], env=env, check=True)
