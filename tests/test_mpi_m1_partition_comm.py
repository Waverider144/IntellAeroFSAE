"""M1 tests: Weighted Morton SFC partitioning and 4-rank mpirun StarForestComm parity."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from fsae_aero.parallel import compute_cell_weights, weighted_sfc_partition


def test_weighted_morton_sfc_partition_balance() -> None:
    """Weighted Morton SFC balances heterogeneous Cut-Cell / IBM weights across 4 ranks."""
    ix, iy, iz = np.meshgrid(np.arange(8), np.arange(8), np.arange(8), indexing="ij")
    centers = 0.1 * (np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]) + 0.5)
    cut_mask = (np.linalg.norm(centers - 0.4, axis=1) < 0.22)
    band_mask = (~cut_mask) & (np.linalg.norm(centers - 0.4, axis=1) < 0.32)
    w = compute_cell_weights(len(centers), cut_mask=cut_mask, band_mask=band_mask)
    part = weighted_sfc_partition(centers, n_parts=4, weights=w)
    assert part.n_parts == 4 and len(part.part_ids) == len(centers)
    assert part.load_imbalance < 1.08
    assert all(np.any(part.part_ids == r) for r in range(4))


def test_mpirun_4rank_starforest_bcast_and_adjoint_identity(tmp_path: Path) -> None:
    """Run mpirun -np 4 to verify forward bcast and reverse reduce_add adjoint <Px,y>==<x,P^Ty>."""
    mpirun = shutil.which("mpirun")
    assert mpirun is not None
    script = tmp_path / "mpi_m1_check.py"
    script.write_text(
        """
import numpy as np
from mpi4py import MPI
from fsae_aero.parallel import StarForestComm, weighted_sfc_partition

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
assert size == 4

n_x, n_y, n_z = 6, 6, 6
n_tot = n_x * n_y * n_z
ix, iy, iz = np.meshgrid(np.arange(n_x), np.arange(n_y), np.arange(n_z), indexing="ij")
centers = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) + 0.5
part = weighted_sfc_partition(centers, n_parts=4)
pids = part.part_ids

# Build 6-neighbor grid adjacency
idx_g = np.arange(n_tot).reshape(n_x, n_y, n_z)
nbrs = [set() for _ in range(n_tot)]
for u, v in (
    (idx_g[:-1].ravel(), idx_g[1:].ravel()),
    (idx_g[:, :-1].ravel(), idx_g[:, 1:].ravel()),
    (idx_g[:, :, :-1].ravel(), idx_g[:, :, 1:].ravel()),
):
    for a, b in zip(u.tolist(), v.tolist()):
        nbrs[a].add(b); nbrs[b].add(a)

owned_g = np.flatnonzero(pids == rank)
g2l = {int(g): i for i, g in enumerate(owned_g)}
send_sets = {}
ghost_by_peer = {}
for li, ge in enumerate(owned_g.tolist()):
    for nb in nbrs[ge]:
        pr = int(pids[nb])
        if pr != rank:
            send_sets.setdefault(pr, set()).add(li)
            ghost_by_peer.setdefault(pr, set()).add(nb)

ghost_g = []
recv_map = {}
for pr in sorted(ghost_by_peer):
    slots = []
    for ge in sorted(ghost_by_peer[pr]):
        slot = len(owned_g) + len(ghost_g)
        ghost_g.append(ge)
        g2l[ge] = slot
        slots.append(slot)
    recv_map[pr] = np.asarray(slots, dtype=np.int32)
send_map = {pr: np.asarray(sorted(send_sets[pr]), dtype=np.int32) for pr in sorted(send_sets)}

sf = StarForestComm(comm, send_map, recv_map, len(owned_g), len(ghost_g))

# Random vector x on owned, y on ghost
rng = np.random.default_rng(100 + rank)
x_owned = rng.normal(size=(len(owned_g), 4))
y_ghost = rng.normal(size=(len(ghost_g), 4))

buf = np.zeros((len(owned_g) + len(ghost_g), 4), dtype=float)
buf[:len(owned_g)] = x_owned
sf.bcast(buf)
px_ghost = buf[len(owned_g):]
# Verify exact bcast against known global function f(center)
f_owned = np.column_stack([centers[owned_g, 0], centers[owned_g, 1], centers[owned_g, 2], np.sum(centers[owned_g], 1)])
f_buf = np.zeros((len(owned_g) + len(ghost_g), 4), dtype=float)
f_buf[:len(owned_g)] = f_owned
sf.bcast(f_buf)
f_ghost_expected = np.column_stack([centers[ghost_g, 0], centers[ghost_g, 1], centers[ghost_g, 2], np.sum(centers[ghost_g], 1)]) if ghost_g else np.zeros((0, 4))
assert np.max(np.abs(f_buf[len(owned_g):] - f_ghost_expected)) < 1e-14

# Verify discrete adjoint identity <P x, y> == <x, P^T y>
lhs = sf.allreduce_sum(float(np.sum(px_ghost * y_ghost)))
pt_y = sf.reduce_add(y_ghost, np.zeros_like(x_owned))
rhs = sf.allreduce_sum(float(np.sum(x_owned * pt_y)))
assert abs(lhs - rhs) < 1e-13, f"Adjoint identity mismatch: {lhs} vs {rhs}"
if rank == 0:
    print("M1_OK", abs(lhs - rhs))
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [mpirun, "-np", "4", sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "M1_OK" in proc.stdout
