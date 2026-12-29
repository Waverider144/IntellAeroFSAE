"""Phase R2 tests: Darcy-Forchheimer porous cooling, fan disk, AGS, and Rank-1 adjoint."""

from __future__ import annotations

import numpy as np

from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.physics.ibm_ac_solver import IBMACSolver, build_background_octree
from fsae_aero.physics.porous_cooling import (
    FanDiskSpec,
    PorousCoreSpec,
    actuator_disk_fan_source,
    build_porous_tensors,
    evaluate_cooling_ntu,
    fit_darcy_forchheimer,
    obfo_gradient_projection,
    point_implicit_porous_step,
    porous_adjoint_vjp,
    porous_mask,
)


def test_nnls_fitting_point_implicit_stability_and_analytical_dp() -> None:
    rho, mu = 1.225, 1.81e-5
    L_phys, L_cfd = 0.04, 0.08
    d_true, f_true = 2.0e6, 25.0
    v = np.linspace(1.0, 14.0, 12)
    dp_true = (mu * d_true * v + 0.5 * rho * f_true * v**2) * L_phys
    d_fit, f_fit, rms = fit_darcy_forchheimer(v, dp_true, L_phys, L_cfd=L_cfd, rho=rho, mu=mu)
    assert rms < 1e-10
    assert np.isclose(d_fit, d_true * (L_phys / L_cfd), rtol=1e-6)
    assert np.isclose(f_fit, f_true * (L_phys / L_cfd), rtol=1e-6)

    # Even with noisy low-speed bench points, NNLS prevents negative viscous resistance
    rng = np.random.default_rng(7)
    dp_noisy = np.maximum(0.0, dp_true + rng.normal(0.0, 8.0, size=len(v)))
    d_n, f_n, _ = fit_darcy_forchheimer(v, dp_noisy, L_phys, rho=rho, mu=mu)
    assert d_n >= 0.0 and f_n >= 0.0

    # Inclined core at 1000x transverse anisotropy must remain A-stable with large dt
    core = PorousCoreSpec(
        name="sidepod_rad",
        center=(0.0, 0.0, 0.2),
        size=(0.1, 0.3, 0.3),
        normal=(np.cos(np.deg2rad(35.0)), 0.0, np.sin(np.deg2rad(35.0))),
        d_n=1.0e5,
        f_n=15.0,
        anisotropy_ratio=1000.0,
    )
    D, F, R = build_porous_tensors(core)
    dt = 0.05  # intentionally huge vs explicit limit (~1e-4)
    u = np.array([[10.0, 2.0, -5.0]], dtype=float)
    chi = np.array([1.0], dtype=float)
    for _ in range(40):
        # Fixed-point relaxation under constant driving body acceleration a_drive
        a_drive = 15.0 * R[:, 0][None, :]
        u = point_implicit_porous_step(
            u + dt * a_drive, u, D[None], F[None], chi, dt, mu / rho
        )
    assert np.all(np.isfinite(u))
    # High transverse resistance straightens flow along core normal en
    u_local = u[0] @ R
    assert abs(u_local[1]) + abs(u_local[2]) < 0.02 * abs(u_local[0])
    # Normal force balance: rho * (nu*dn*un + 0.5*fn*|u|*un) == rho * 15.0
    um = float(np.linalg.norm(u[0]))
    residual_mom = (mu / rho) * core.d_n * u_local[0] + 0.5 * core.f_n * um * u_local[0] - 15.0
    assert abs(residual_mom) < 1e-4


def test_porous_adjoint_vjp_exact_against_finite_differences() -> None:
    rho, mu = 1.225, 1.81e-5
    core = PorousCoreSpec(
        name="core",
        center=(0.0, 0.0, 0.0),
        size=(0.1, 0.2, 0.2),
        normal=(0.8, 0.6, 0.0),
        d_n=4.0e5,
        f_n=32.0,
        anisotropy_ratio=25.0,
    )
    D, F, _ = build_porous_tensors(core)
    u = np.array([[6.2, -2.1, 1.3], [0.8, 3.4, -0.9]], dtype=float)
    ua = np.array([[1.1, -0.7, 0.4], [-0.3, 1.5, 0.8]], dtype=float)
    chi = np.array([1.0, 0.65], dtype=float)

    def sink_scalar(u_in: np.ndarray) -> float:
        um = np.sqrt(np.sum(u_in * u_in, axis=1) + 1e-12)[:, None]
        S = -chi[:, None] * (mu * (u_in @ D.T) + 0.5 * rho * um * (u_in @ F.T))
        return float(np.sum(S * ua))

    grad_ad = porous_adjoint_vjp(u, ua, D[None], F[None], chi, rho, mu, eps=1e-6)
    eps_fd = 1e-7
    grad_fd = np.zeros_like(u)
    for i in range(u.shape[0]):
        for j in range(3):
            up = u.copy()
            um = u.copy()
            up[i, j] += eps_fd
            um[i, j] -= eps_fd
            grad_fd[i, j] = (sink_scalar(up) - sink_scalar(um)) / (2.0 * eps_fd)

    rel_err = float(np.max(np.abs(grad_ad - grad_fd)) / np.max(np.abs(grad_fd)))
    assert rel_err < 1e-7

    # Verify omitting the Rank-1 term would cause large error (>10%)
    umag = np.linalg.norm(u, axis=1)[:, None]
    grad_no_rank1 = -chi[:, None] * (mu * (ua @ D) + 0.5 * rho * umag * (ua @ F))
    rel_err_no_rank1 = float(np.max(np.abs(grad_no_rank1 - grad_fd)) / np.max(np.abs(grad_fd)))
    assert rel_err_no_rank1 > 0.10


def test_ntu_jensen_uniformity_fan_disk_obfo_and_solver_ags_sweep() -> None:
    core = PorousCoreSpec(
        name="rad",
        center=(0.1, 0.0, 0.25),
        size=(0.08, 0.30, 0.30),
        d_n=3.0e5,
        f_n=12.0,
        UA_ref=600.0,
        v_ref=8.0,
    )
    ys = np.linspace(-0.12, 0.12, 4)
    zs = np.linspace(0.13, 0.37, 4)
    gy, gz = np.meshgrid(ys, zs, indexing="ij")
    centers = np.column_stack([np.full(16, 0.1), gy.ravel(), gz.ravel()])
    vol = np.full(16, 0.08 * 0.075 * 0.075)

    st_uni = np.zeros((16, 4))
    st_uni[:, 1] = 8.0
    st_mal = np.zeros((16, 4))
    # Same mean speed (8 m/s) but maldistributed across core face
    st_mal[:, 1] = np.where(gy.ravel() < 0.0, 14.0, 2.0)
    ntu_uni = evaluate_cooling_ntu(centers, st_uni, core, volumes=vol, nx=4, ny=4)
    ntu_mal = evaluate_cooling_ntu(centers, st_mal, core, volumes=vol, nx=4, ny=4)
    assert np.isclose(ntu_uni["uniformity_gamma"], 1.0, atol=1e-12)
    assert ntu_mal["uniformity_gamma"] < 0.70
    # Jensen's inequality: uniform flow strictly rejects more heat than maldistributed flow
    assert ntu_uni["Q_kW"] > ntu_mal["Q_kW"]

    # Fan disk active vs windmilling
    fan_on = FanDiskSpec(name="f1", center=(0.18, 0.0, 0.25), rpm=3200.0, swirl_ratio=0.15)
    fan_off = FanDiskSpec(name="f1", center=(0.18, 0.0, 0.25), rpm=0.0)
    f_pts = np.array([[0.18, 0.08, 0.25], [0.18, 0.0, 0.25]])
    f_st = np.array([[0.0, 4.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]])
    src_on = actuator_disk_fan_source(f_pts, f_st, fan_on, rho=1.225)
    src_off = actuator_disk_fan_source(f_pts, f_st, fan_off, rho=1.225)
    assert src_on[0, 0] > 0.0 and abs(src_on[0, 2]) > 0.0
    assert np.allclose(src_on[1], 0.0)  # hub masked out
    assert src_off[0, 0] < 0.0  # windmilling drag

    # OBFO projection: when g_drag . g_flow > 0, projected gradient is orthogonal to g_flow
    gd = np.array([3.0, 4.0, -1.0])
    gf = np.array([1.0, 1.0, 0.0])
    gp = obfo_gradient_projection(gd, gf)
    assert abs(float(np.dot(gp, gf))) < 1e-12

    # End-to-end IBMACSolver open vs partial-closed AGS + Fan Disk
    v = np.array(
        [
            [-0.1, -0.2, 0.12], [0.1, -0.2, 0.12], [0.1, 0.2, 0.12], [-0.1, 0.2, 0.12],
            [-0.1, -0.2, 0.22], [0.1, -0.2, 0.22], [0.1, 0.2, 0.22], [-0.1, 0.2, 0.22],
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
    surf = ingest.from_triangles(v[idx], tags="duct_pod", units="m", orient=False)
    sdf = SignedDistanceField(surf)
    mesh = build_background_octree(
        surf, level=3, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0), sdf=sdf
    )
    plan = BudgetManager("auto").plan(n_cells=64, level=3, p=1)
    rad_open = PorousCoreSpec(
        name="core", center=(0.4, 0.0, 0.25), size=(0.30, 0.60, 0.50), ags_open_fraction=1.0
    )
    rad_shut = PorousCoreSpec(
        name="core", center=(0.4, 0.0, 0.25), size=(0.30, 0.60, 0.50), ags_open_fraction=0.25
    )
    base_cfg = {"speed": 20.0, "ground_speed": 20.0, "rho": 1.225, "mu": 1.81e-5, "steps": 12, "ibm_eta": 1e-8}
    sol_open = IBMACSolver(mesh, sdf, {**base_cfg, "porous_cores": [rad_open]}, plan)
    r_open = sol_open.forward()
    m_open = sol_open.cooling_metrics()[0]
    sol_shut = IBMACSolver(mesh, sdf, {**base_cfg, "porous_cores": [rad_shut]}, plan)
    r_shut = sol_shut.forward()
    m_shut = sol_shut.cooling_metrics()[0]
    assert m_open["m_dot_air_kg_s"] > m_shut["m_dot_air_kg_s"] > 0.0
    assert r_open["forces"][0] != r_shut["forces"][0]
