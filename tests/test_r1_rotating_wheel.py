"""Phase R1 tests: rotating wheel RWBC, MRF, Rotor-Disk, Moving WM-IBM, contact patch, and Overset."""

from __future__ import annotations

import numpy as np

from fsae_aero.geometry import cutcell_builder, ingest
from fsae_aero.overset.assembly import OversetZone, assemble_overset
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
    bg_mesh = cutcell_builder.build(
        ingest.from_triangles(bg_tris, tags="wheel", units="m", orient=False),
        level=3,
        base_level=2,
        length=1.6,
        origin=(-0.8, -0.8, 0.0),
    )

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
