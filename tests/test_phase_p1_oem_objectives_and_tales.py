"""Phase P1 tests: SAE J1252 / 3pt WAD, axle lift split, cooling constraints & time-averaged LES adjoint."""

from __future__ import annotations

import numpy as np
import pytest

from fsae_aero import compat
from fsae_aero.geometry.ingest import from_triangles
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.optim import (
    FSAEAeroStructOptimizer,
    OEMConstraintSet,
    TimeAveragedLESAdjoint,
    WindAveragedDragEvaluator,
    axle_lift_split_gradients,
    compute_axle_lift_split,
)
from fsae_aero.physics import HPACFRConfig, HPAdaptiveACFRSolver


def _cube_surface(cx: float, cy: float, cz: float, hx: float, hy: float, hz: float):
    v = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    idx = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3),
        (1, 2, 6), (1, 6, 5),
    ]
    tris = np.array([[v[a], v[b], v[c]] for a, b, c in idx], dtype=np.float64)
    return from_triangles(tris, ["body"] * len(tris), units="m", ride_height=None, orient=False)


def test_p1_wad_3pt_and_sae_j1252_with_exact_gradients() -> None:
    wad_3 = WindAveragedDragEvaluator(mode="oem_3pt", yaw_deg=(0.0, 5.0, 10.0), weights=(0.50, 0.35, 0.15))
    wad_j = WindAveragedDragEvaluator(mode="sae_j1252_6pt", v_road_mps=27.78, v_wind_mps=3.129)
    assert len(wad_j.points) == 6
    assert abs(sum(p.weight for p in wad_3.points) - 1.0) < 1e-12
    # Dynamic pressure weighting sum > 1 under ambient wind in J1252
    assert sum(p.weight for p in wad_j.points) > 1.0

    def _aero(x: np.ndarray, yaw_deg: float, compute_grad: bool = False):
        psi = float(yaw_deg) / 10.0
        cd = 0.25 + 0.04 * (x[0] - 0.3 - 0.2 * psi) ** 2 + 0.02 * (x[1] + 0.1) ** 2 + 0.015 * psi * psi
        if not compute_grad:
            return cd
        g = np.array([0.08 * (x[0] - 0.3 - 0.2 * psi), 0.04 * (x[1] + 0.1)], dtype=np.float64)
        return cd, g

    x0 = np.array([0.1, -0.2], dtype=np.float64)
    out = wad_3.evaluate(_aero, x0, compute_grad=True)
    eps = 1e-6
    for j in range(2):
        xp, xm = x0.copy(), x0.copy()
        xp[j] += eps
        xm[j] -= eps
        fd = (wad_3.evaluate(_aero, xp)["CD_wad"] - wad_3.evaluate(_aero, xm)["CD_wad"]) / (2.0 * eps)
        assert abs(float(out["grad_CD_wad"][j]) - fd) < 1e-7

    out_j = wad_j.evaluate(_aero, x0, compute_grad=True)
    for j in range(2):
        xp, xm = x0.copy(), x0.copy()
        xp[j] += eps
        xm[j] -= eps
        fd_j = (wad_j.evaluate(_aero, xp)["CD_wad"] - wad_j.evaluate(_aero, xm)["CD_wad"]) / (2.0 * eps)
        assert abs(float(out_j["grad_CD_wad"][j]) - fd_j) < 1e-7


def test_p1_axle_lift_split_and_cooling_protected_optimization() -> None:
    split = compute_axle_lift_split(cl=-0.12, cm=-0.04, wheelbase_m=2.8, x_ref_from_front_m=1.4)
    assert abs((split["CL_f"] + split["CL_r"]) - (-0.12)) < 1e-12
    assert abs(split["CL_f"] - (-0.10)) < 1e-12
    assert abs(split["CL_r"] - (-0.02)) < 1e-12
    gf, gr = axle_lift_split_gradients(np.array([1.0, 0.2]), np.array([0.0, 1.0]), wheelbase_m=2.8)
    assert np.allclose(gf + gr, np.array([1.0, 0.2]))

    # Coupled drag + cooling + rear axle lift optimization: closing grille (x[0]<0) cuts CD but starves m_dot_rad!
    cset = OEMConstraintSet(
        cl_f_bounds=(-0.20, 0.05),
        cl_r_bounds=(-0.20, 0.02),
        m_dot_rad_min=0.85,
        gamma_rad_min=0.80,
    )

    def _model(x: np.ndarray, compute_grad: bool = True):
        # x[0]: grille opening adjustment, x[1]: rear diffuser trim
        cd = 0.26 + 0.025 * x[0] + 0.02 * (x[1] - 0.5) ** 2
        mdot = 0.90 + 0.30 * x[0]
        gam = 0.85 - 0.05 * x[1] ** 2
        cl_f = -0.05 - 0.02 * x[0]
        cl_r = -0.02 + 0.10 * x[1]
        metrics = {
            "objective": float(cd),
            "CD": float(cd),
            "CL_f": float(cl_f),
            "CL_r": float(cl_r),
            "m_dot_rad": float(mdot),
            "gamma_rad": float(gam),
        }
        if not compute_grad:
            return metrics
        grads = {
            "objective": np.array([0.025, 0.04 * (x[1] - 0.5)], dtype=np.float64),
            "CD": np.array([0.025, 0.04 * (x[1] - 0.5)], dtype=np.float64),
            "CL_f": np.array([-0.02, 0.0], dtype=np.float64),
            "CL_r": np.array([0.0, 0.10], dtype=np.float64),
            "m_dot_rad": np.array([0.30, 0.0], dtype=np.float64),
            "gamma_rad": np.array([0.0, -0.10 * x[1]], dtype=np.float64),
        }
        return metrics, grads

    opt = FSAEAeroStructOptimizer(_model, constraints=cset, differentiation="adjoint")
    res = opt.minimize(np.array([0.1, 0.1]), bounds=[(-0.5, 0.5), (-0.5, 0.5)], method="SLSQP", maxiter=25)
    assert res.feasible
    assert float(res.x[0]) >= -(0.90 - 0.85) / 0.30 - 1e-6  # cooling constraint blocks grille closure exploit
    assert res.constraints["cl_r_max"] >= -1e-6
    assert res.constraints["m_dot_rad_min"] >= -1e-6


def test_p1_time_averaged_les_adjoint_cpu_and_gpu() -> None:
    surf = _cube_surface(0.5, 0.5, 0.5, 0.12, 0.12, 0.12)
    sdf = SignedDistanceField(surf, eps=0.08)

    cfg_cpu = HPACFRConfig(
        p_init=2, p_min=2, p_max=4, init_level=1, max_level=1,
        turb_model="wale", nu=1e-3, rho=1.225, zeta=16.0, u_ref=4.0,
        bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
        inlet_vel=(4.0, 0.0, 0.0),
        domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0),
        ibm_eta=0.02, ibm_eps=0.10, cfl=0.15, backend="native_cpu",
    )
    slv_cpu = HPAdaptiveACFRSolver(cfg_cpu, mode="octree")
    slv_cpu.attach_sdf(sdf, eps=0.10)
    tales = TimeAveragedLESAdjoint(atc_damping=0.05, nu_t_floor=1e-4)
    res_cpu = tales.solve_octree(
        slv_cpu, n_avg_steps=3, force_weights=(1.0, 0.0, 0.0),
        vertices=sdf.nodes, triangles=sdf.tri_ids,
    )
    assert res_cpu.converged
    assert res_cpu.stored_trajectory_states == 0
    assert res_cpu.mean_nu_t >= 1e-4
    assert res_cpu.grad_vertices is not None and np.all(np.isfinite(res_cpu.grad_vertices))
    assert float(np.linalg.norm(res_cpu.grad_vertices)) > 0.0

    # GPU p=3 WALE-LES + Time-Averaged LES Adjoint on cluster
    ext = compat.extension()
    if ext.fsae_cuda_enabled() and ext.fsae_octree_fr_cuda_available():
        cfg_gpu = HPACFRConfig(
            p_init=3, p_min=3, p_max=4, init_level=1, max_level=1,
            turb_model="wale", nu=1e-3, rho=1.225, zeta=16.0, u_ref=4.0,
            bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
            inlet_vel=(4.0, 0.0, 0.0),
            domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0),
            ibm_eta=0.02, ibm_eps=0.10, cfl=0.12, backend="cuda",
        )
        slv_gpu = HPAdaptiveACFRSolver(cfg_gpu, mode="octree")
        slv_gpu.attach_sdf(sdf, eps=0.10)
        res_gpu = tales.solve_octree(
            slv_gpu, n_avg_steps=3, force_weights=(1.0, 0.0, 0.0),
            vertices=sdf.nodes, triangles=sdf.tri_ids,
        )
        assert res_gpu.converged
        assert res_gpu.grad_vertices is not None and np.all(np.isfinite(res_gpu.grad_vertices))
        assert float(np.linalg.norm(res_gpu.grad_vertices)) > 0.0
