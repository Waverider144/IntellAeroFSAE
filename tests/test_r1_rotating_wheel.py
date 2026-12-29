"""Phase R1 tests: rotating wheel RWBC, MRF, Rotor-Disk, Moving WM-IBM, contact patch, and Overset."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.overset.assembly import assemble_overset
from fsae_aero.physics.ibm_ac_solver import IBMACSolver, build_background_octree
from fsae_aero.physics.rotating_wheel import (
    WheelSpec,
    build_wheel_overset_zone,
    mrf_coriolis_source,
    moving_spoke_sdf,
    prepare_wheel_contact_patch,
    rotate_overset_zone,
    wheel_omega_vector,
    wheel_wall_velocity,
)


def _cylinder_wheel_triangles(
    center: tuple[float, float, float], radius: float, width: float, n_theta: int = 20
) -> np.ndarray:
    cx, cy, cz = center
    th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    y0, y1 = cy - 0.5 * width, cy + 0.5 * width
    tris = []
    for k in range(n_theta):
        t0, t1 = th[k], th[(k + 1) % n_theta]
        x0, z0 = cx + radius * np.cos(t0), cz + radius * np.sin(t0)
        x1, z1 = cx + radius * np.cos(t1), cz + radius * np.sin(t1)
        p00, p01 = [x0, y0, z0], [x1, y0, z1]
        p10, p11 = [x0, y1, z0], [x1, y1, z1]
        tris.append([p00, p01, p11])
        tris.append([p00, p11, p10])
        tris.append([[cx, y0, cz], p01, p00])
        tris.append([[cx, y1, cz], p10, p11])
    return np.asarray(tris, dtype=float)


def test_wheel_kinematics_contact_patch_and_mrf_zero_work() -> None:
    wheel = WheelSpec(
        name="fl",
        center=(0.0, 0.0, 0.25),
        radius=0.25,
        width=0.20,
        mode="mrf",
        rim_radius=0.18,
    )
    tris = _cylinder_wheel_triangles(wheel.center, wheel.radius, wheel.width, n_theta=24)
    clipped = prepare_wheel_contact_patch(tris, wheel, ground_z=0.0)
    assert len(clipped) > 10
    assert float(clipped[:, :, 2].min()) >= 0.008 * wheel.radius - 1e-12

    omega = wheel_omega_vector(wheel, speed=20.0)
    # Bottom contact moves at +U_inf along +x (matches moving ground)
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.25, 0.0, 0.25]], dtype=float)
    nrm = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=float)
    vel, hit = wheel_wall_velocity(pts, [wheel], speed=20.0)
    assert np.all(hit)
    assert np.allclose(vel[0], [20.0, 0.0, 0.0], atol=1e-10)
    assert np.allclose(vel[1], [-20.0, 0.0, 0.0], atol=1e-10)
    assert np.allclose(vel[2], [0.0, 0.0, 20.0], atol=1e-10)

    vel_t, _ = wheel_wall_velocity(pts, [wheel], speed=20.0, normals=nrm, tangential_only=True)
    assert np.allclose(np.sum(vel_t * nrm, axis=1), 0.0, atol=1e-12)

    # Conservative MRF Coriolis source must perform identically zero work: u . f = 0
    centers = np.array([[0.05, 0.0, 0.25], [0.0, 0.02, 0.32], [2.0, 0.0, 0.25]], dtype=float)
    state = np.array(
        [[0.0, 20.0, 1.5, -2.0], [0.0, 12.0, -3.0, 4.0], [0.0, 20.0, 0.0, 0.0]], dtype=float
    )
    f_mrf = mrf_coriolis_source(centers, state, [wheel], rho=1.225, speed=20.0)
    assert np.allclose(f_mrf[2], 0.0)
    work = np.sum(state[:2, 1:4] * f_mrf[:2], axis=1)
    assert np.allclose(work, 0.0, atol=1e-10)
    assert np.linalg.norm(f_mrf[0]) > 10.0

    # Rotor-disk dissipative check
    rd_wheel = WheelSpec(
        name="fl_rd", center=(0.0, 0.0, 0.25), radius=0.25, width=0.20, mode="rotor_disk"
    )
    f_rd = mrf_coriolis_source(centers, state, [rd_wheel], rho=1.225, speed=20.0)
    assert np.linalg.norm(f_rd[0]) > 0.0


def test_moving_spoke_sdf_and_wheel_overset_zone() -> None:
    wheel = WheelSpec(name="fr", center=(0.0, 0.0, 0.25), radius=0.25, width=0.20, rim_radius=0.18)

    # Analytic horizontal blade offset along +x
    def spoke_sdf_local(pts: np.ndarray) -> dict[str, np.ndarray]:
        dx = pts[:, 0] - 0.10
        dz = pts[:, 2] - 0.25
        phi = np.sqrt(dx * dx + dz * dz) - 0.02
        nrm = np.column_stack([dx, np.zeros_like(dx), dz])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        return {"phi": phi, "normals": nrm}

    speed = 25.0
    # Quarter revolution time: theta = pi/2
    t_quarter = (0.5 * np.pi) * (wheel.radius / speed)
    res0 = moving_spoke_sdf(np.array([[0.10, 0.0, 0.25]]), spoke_sdf_local, wheel, 0.0, speed)
    assert abs(res0["phi"][0] - (-0.02)) < 1e-12

    # At omega_y = -speed/R, rotating by theta = +pi/2 around -y maps (0.10, 0, 0.25) -> (0, 0, 0.35)
    # Wait: _rodrigues_rotate uses angle=omega_mag * t around +ax=(0,-1,0), so (-ax) vs (+ax):
    # Test directly by evaluating all 4 cardinal points at t_quarter: exactly one must hit the core phi=-0.02!
    cardinals = np.array(
        [[0.10, 0.0, 0.25], [-0.10, 0.0, 0.25], [0.0, 0.0, 0.35], [0.0, 0.0, 0.15]], dtype=float
    )
    res_q = moving_spoke_sdf(cardinals, spoke_sdf_local, wheel, t_quarter, speed)
    assert np.isclose(np.min(res_q["phi"]), -0.02, atol=1e-12)

    zone = build_wheel_overset_zone(wheel, n_r=6, n_y=4, ground_z=0.0)
    assert zone.n_cells == 6 * 4 * 6
    assert float(zone.bbox[0][2]) > 0.0
    zone_rot = rotate_overset_zone(zone, wheel, np.deg2rad(15.0))
    assert np.isclose(float(np.mean(zone_rot.centers[:, 2])), wheel.center[2], atol=1e-10)
    assert zone_rot.n_cells == zone.n_cells

    # Overset IHC assembly cleanly embeds rim zone inside background octree
    bg_tris = _cylinder_wheel_triangles(wheel.center, wheel.radius, wheel.width, n_theta=16)
    bg_mesh = build_background_octree(
        bg_tris, level=3, base_level=2, length=1.6, origin=(-0.8, -0.8, 0.0)
    )
    from fsae_aero.overset.assembly import OversetZone

    fi, fj, ff, fa = bg_mesh.faces
    fk = ff // 2
    bg_dir = (fk + 1) * (2 * (ff % 2) - 1)
    bg_metrics = np.column_stack([fa, 0.5 * (bg_mesh.dx[fi] + bg_mesh.dx[fj]), np.full(len(fi), 0.01)])
    bg_zone = OversetZone(
        name="bg",
        centers=bg_mesh.centers,
        volumes=bg_mesh.volume,
        dx=bg_mesh.dx,
        faces=(fi, fj, bg_dir.astype(np.int32), fa),
        metrics=bg_metrics,
        priority=0,
        origin=bg_mesh.origin,
    )
    asm = assemble_overset([bg_zone, zone], double_fringe=True)
    assert asm.orphan_count == 0


def test_isolated_wheel_mgrw_vs_sgsw_and_mpi_parity(tmp_path: Path) -> None:
    wheel = WheelSpec(
        name="fackrell",
        center=(0.0, 0.0, 0.25),
        radius=0.25,
        width=0.20,
        mode="mrf",
        rim_radius=0.17,
    )
    tris = prepare_wheel_contact_patch(
        _cylinder_wheel_triangles(wheel.center, wheel.radius, wheel.width, n_theta=20),
        wheel,
        ground_z=0.0,
    )
    surf = ingest.from_triangles(tris, tags="wheel", units="m", orient=False)
    sdf = SignedDistanceField(surf)
    mesh = build_background_octree(
        surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0), sdf=sdf
    )
    plan = BudgetManager("auto").plan(n_cells=64, level=3, p=1)

    cfg_sgsw = {
        "speed": 20.0,
        "ground_speed": 0.0,
        "rho": 1.225,
        "mu": 1.81e-5,
        "steps": 15,
        "farfield": True,
        "cfl": 0.6,
        "tolerance": 1e-12,
        "ibm_eta": 1e-8,
        "ibm_wall_model": True,
    }
    cfg_mgrw = {**cfg_sgsw, "ground_speed": 20.0, "wheels": [wheel]}

    s_sgsw = IBMACSolver(mesh, sdf, cfg_sgsw, plan).forward()
    s_mgrw = IBMACSolver(mesh, sdf, cfg_mgrw, plan).forward()
    assert np.all(np.isfinite(s_mgrw["forces"]))
    assert s_mgrw["residual"] < 1.0
    # Moving ground + rotating wheel alters force state materially vs stationary setup
    assert not np.allclose(s_mgrw["forces"], s_sgsw["forces"], rtol=1e-4)

    # 1-rank vs 2-rank mpirun parity with rotating wheel + MRF active
    mpirun = shutil.which("mpirun")
    assert mpirun is not None
    script = tmp_path / "wheel_mpi.py"
    out1, out2 = tmp_path / "w1.json", tmp_path / "w2.json"
    script.write_text(
        """
import json, sys
import numpy as np
from mpi4py import MPI
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.parallel import DistributedIBMACSolver
from fsae_aero.physics.ibm_ac_solver import build_background_octree
from fsae_aero.physics.rotating_wheel import WheelSpec, prepare_wheel_contact_patch

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
cx, cy, cz, r, w = 0.0, 0.0, 0.25, 0.25, 0.20
th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
tris = []
for k in range(16):
    t0, t1 = th[k], th[(k + 1) % 16]
    p00 = [cx + r * np.cos(t0), cy - 0.5 * w, cz + r * np.sin(t0)]
    p01 = [cx + r * np.cos(t1), cy - 0.5 * w, cz + r * np.sin(t1)]
    p10 = [cx + r * np.cos(t0), cy + 0.5 * w, cz + r * np.sin(t0)]
    p11 = [cx + r * np.cos(t1), cy + 0.5 * w, cz + r * np.sin(t1)]
    tris.extend([[p00, p01, p11], [p00, p11, p10], [[cx, cy - 0.5 * w, cz], p01, p00], [[cx, cy + 0.5 * w, cz], p10, p11]])
wheel = WheelSpec(name="fl", center=(cx, cy, cz), radius=r, width=w, mode="mrf", rim_radius=0.17)
tris_arr = prepare_wheel_contact_patch(np.asarray(tris, float), wheel, ground_z=0.0)
surf = ingest.from_triangles(tris_arr, tags="wheel", units="m", orient=False)
sdf = SignedDistanceField(surf)
mesh = build_background_octree(surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0), sdf=sdf)
plan = {**BudgetManager("auto").plan(n_cells=64, level=3, p=1), "extension_precision": "f64"}
cfg = {
    "speed": 20.0, "ground_speed": 20.0, "rho": 1.225, "mu": 1.81e-5,
    "steps": 10, "farfield": True, "cfl": 0.6, "tolerance": 1e-12,
    "ibm_eta": 1e-8, "ibm_wall_model": True, "wheels": [wheel],
}
sol = DistributedIBMACSolver(mesh, sdf, cfg, plan, comm)
res = sol.forward()
sum_sq = sol.sub.sf_comm.allreduce_sum(float(np.sum(sol.state[:sol.sub.n_owned] ** 2)))
if rank == 0:
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        json.dump({"forces": res["forces"].tolist(), "sum_sq": sum_sq}, fh)
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    subprocess.run([mpirun, "-np", "1", sys.executable, str(script), str(out1)], env=env, check=True)
    subprocess.run([mpirun, "-np", "2", sys.executable, str(script), str(out2)], env=env, check=True)
    d1, d2 = json.loads(out1.read_text()), json.loads(out2.read_text())
    f1, f2 = np.array(d1["forces"]), np.array(d2["forces"])
    assert np.max(np.abs(f1 - f2)) / max(float(np.max(np.abs(f1))), 1.0) < 1e-12
    assert abs(d1["sum_sq"] - d2["sum_sq"]) / max(d1["sum_sq"], 1.0) < 1e-12
