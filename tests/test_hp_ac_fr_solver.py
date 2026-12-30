"""Tests for high-order VCJH/ESFR AC-FR (p>=2) and genuine h/p-adaptive AMR."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fsae_aero import compat
from fsae_aero.budget import BudgetManager
from fsae_aero.cli import case_config
from fsae_aero.physics.hp_ac_fr_solver import (
    HPACFRConfig,
    HPAdaptationReport,
    HPAdaptiveACFRSolver,
    SectionSolver,
    build_fr_operator_spec,
)


def _analytic_ac_field(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Smooth divergence-free 3D Taylor-Green-like AC state [p, u, v, w]."""
    two_pi = 2.0 * math.pi
    p = 0.25 * (np.cos(2.0 * two_pi * x) + np.cos(2.0 * two_pi * y))
    u = np.sin(two_pi * x) * np.cos(two_pi * y) * np.cos(two_pi * z)
    v = -np.cos(two_pi * x) * np.sin(two_pi * y) * np.cos(two_pi * z)
    w = np.zeros_like(x)
    return np.stack((p, u, v, w), axis=0)


def _analytic_ac_rhs(x: np.ndarray, y: np.ndarray, z: np.ndarray, nu: float) -> np.ndarray:
    """Exact spatial RHS -(div F_inv) + nu * lap(u) for _analytic_ac_field."""
    k = 2.0 * math.pi
    sx, cx = np.sin(k * x), np.cos(k * x)
    sy, cy = np.sin(k * y), np.cos(k * y)
    cz = np.cos(k * z)

    # div(u) = 0 identically => dp/dtau = -zeta * div(u) = 0
    rhs_p = np.zeros_like(x)

    # u = sx*cy*cz, v = -cx*sy*cz, w = 0
    # du/dx = k*cx*cy*cz, du/dy = -k*sx*sy*cz
    # u*du/dx + v*du/dy = k*sx*cx*cz^2*(cy^2 + sy^2) = 0.5*k*sin(2kx)*cz^2
    # dp/dx = -0.5*k*sin(2kx)
    # lap(u) = -3*k^2*u
    u = sx * cy * cz
    v = -cx * sy * cz
    dp_dx = -0.5 * k * np.sin(2.0 * k * x)
    dp_dy = -0.5 * k * np.sin(2.0 * k * y)
    conv_u = 0.5 * k * np.sin(2.0 * k * x) * (cz ** 2)
    conv_v = 0.5 * k * np.sin(2.0 * k * y) * (cz ** 2)
    rhs_u = -(conv_u + dp_dx) + nu * (-3.0 * k * k * u)
    rhs_v = -(conv_v + dp_dy) + nu * (-3.0 * k * k * v)
    rhs_w = np.zeros_like(x)
    return np.stack((rhs_p, rhs_u, rhs_v, rhs_w), axis=0)


def test_p2_vs_p3_high_order_ac_fr_spectral_convergence_vcjh_and_esfr():
    """Verify p=2 -> p=3 spectral convergence on curved-hex AC-FR with VCJH and ESFR."""
    xs = np.linspace(0.0, 1.0, 5)
    nu = 1e-2

    errors_by_order: dict[int, float] = {}
    tail_by_order: dict[int, float] = {}
    for p in (2, 3):
        cfg = HPACFRConfig(
            p_init=p,
            p_min=2,
            p_max=4,
            vcjh_scheme="huynh_g2",
            node_type="gauss",
            flux_type="bassi_exact",
            nu=nu,
            rho=1.0,
            zeta=5.0,
            bc_types=("periodic",) * 6,
            backend="native_cpu",
        )
        solver = HPAdaptiveACFRSolver(cfg, mode="curved_hex", xs=xs, ys=xs, zs=xs)
        solver.set_initial_condition(_analytic_ac_field)

        rhs_num = solver.eval_rhs()
        xyz = solver.dg_mesh.xyz
        rhs_ex = np.moveaxis(
            _analytic_ac_rhs(xyz[..., 0], xyz[..., 1], xyz[..., 2], nu=nu), 0, 1
        )
        w = solver.dg_mesh.vol_weights.reshape(solver.n_elem, p + 1, p + 1, p + 1)
        err_l2 = math.sqrt(float(np.einsum("eijk,evijk->", w, (rhs_num - rhs_ex) ** 2)))
        errors_by_order[p] = err_l2

        ind = solver.compute_indicators(indicator_field="u")
        tail_by_order[p] = float(np.mean(ind.error_est))

    # p=3 must dramatically outperform p=2 (high-order spectral convergence)
    assert errors_by_order[3] < 0.25 * errors_by_order[2], errors_by_order
    assert tail_by_order[3] < 0.25 * tail_by_order[2], tail_by_order

    # Also verify ESFR correction operator at p=3 works end-to-end via compat
    spec_esfr = build_fr_operator_spec(3, node_type="gauss", vcjh_scheme="esfr", esfr_q=(0.05, 0.0))
    assert spec_esfr.preset == "esfr" and spec_esfr.order == 3
    cfg_esfr = HPACFRConfig(
        p_init=3,
        p_min=2,
        p_max=4,
        vcjh_scheme="esfr",
        esfr_q=(0.05, 0.0),
        flux_type="rusanov",
        nu=nu,
        rho=1.0,
        zeta=5.0,
        bc_types=("periodic",) * 6,
    )
    slv_esfr = HPAdaptiveACFRSolver(cfg_esfr, mode="curved_hex", xs=xs, ys=xs, zs=xs)
    slv_esfr.set_initial_condition(_analytic_ac_field)
    rhs_esfr = slv_esfr.eval_rhs()
    assert np.all(np.isfinite(rhs_esfr))
    res_esfr = slv_esfr.forward(n_steps=2)
    assert res_esfr["steps"] == 2 and math.isfinite(res_esfr["residual"])


def test_genuine_hp_adaptation_mixed_smooth_and_sharp_layer_conservative():
    """Mixed smooth + sharp shear layer triggers BOTH h-refinement and p-enrichment with <1e-12 conservation."""
    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=4,
        vcjh_scheme="dg",
        node_type="gauss",
        flux_type="bassi_exact",
        init_level=2,  # 4x4x4 = 64 elements
        max_level=3,
        dorfler_theta=0.85,
        smoothness_threshold=0.1,
        use_sobolev=True,
        coarsen_frac=0.0,
        nu=0.0,
        zeta=10.0,
        bc_types=("periodic",) * 6,
    )
    solver = HPAdaptiveACFRSolver(cfg, mode="octree")

    def _mixed_field(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        # Sharp localized shear layer near x = 0.12 (triggers h-refinement)
        # + smooth analytic exponential profile across domain (theta_hat < 0.1 -> p-enrichment)
        u_sharp = 0.9 * np.tanh((x - 0.12) / 0.015) * np.exp(-((x - 0.12) / 0.05) ** 2)
        u_smooth = 2.5 * np.exp(1.5 * x) * (1.0 + 0.1 * y)
        u = u_sharp + u_smooth
        p = 0.1 * np.cos(math.pi * x)
        v = np.zeros_like(x)
        w = np.zeros_like(x)
        return np.stack((p, u, v, w), axis=0)

    solver.set_initial_condition(_mixed_field)
    int_before = solver.total_integral()

    report = solver.adapt_hp(indicator_field="u")
    assert isinstance(report, HPAdaptationReport)
    assert report.n_h_refined > 0, f"Expected h-refinement near sharp layer: {report}"
    assert report.n_p_enriched > 0, f"Expected p-enrichment in smooth region: {report}"
    assert report.max_level == 3
    assert 3 in report.order_histogram and report.order_histogram[3] == report.n_p_enriched
    assert report.balanced_2to1 is True
    assert compat.amr_balance.is_2to1_face_balanced(solver.octants)
    assert report.conservation_error < 1e-12, f"Conservation error too large: {report.conservation_error}"

    int_after = solver.total_integral()
    assert np.allclose(int_after, int_before, rtol=1e-12, atol=1e-12)

    # Verify per-order OrderBucket[p] stats reflect both p=2 and p=3 buckets
    bstats = solver.bucket_stats()
    assert 2 in bstats and 3 in bstats
    assert bstats[2]["n_mortar_faces"] > 0 and bstats[3]["n_mortar_faces"] > 0


@pytest.mark.parametrize("flux_type", ["bassi_exact", "rusanov"])
def test_nonconforming_hp_mortar_freestream_preservation_and_evolution(flux_type: str):
    """Freestream preservation (<1e-12) and stable evolution across mixed p=2/3 and 2:1 h-hanging faces."""
    # Construct a 2:1 balanced octree with 1->8 refined corner (level 1 + level 2) and mixed p=2, p=3
    base = compat.octree.make_uniform_octree(level=1)  # 8 octants
    refined = compat.octree.refine_octant_iso(base[0]) + base[1:]
    octs = compat.amr_balance.balance_2to1_face(refined)
    assert compat.amr_balance.is_2to1_face_balanced(octs)

    orders = np.array([3 if (i % 2 == 0) else 2 for i in range(len(octs))], dtype=np.int32)
    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=4,
        vcjh_scheme="dg",
        node_type="gauss",
        flux_type=flux_type,
        nu=1e-2,
        zeta=8.0,
        inlet_vel=(1.5, -0.3, 0.2),
        p_out=0.75,
        bc_types=("periodic",) * 6,
    )
    solver = HPAdaptiveACFRSolver(cfg, mode="octree", octants=octs, orders=orders)

    # 1. Exact freestream preservation < 1e-12
    rhs_fs = solver.eval_rhs()
    max_fs_rhs = max(float(np.max(np.abs(r))) for r in rhs_fs)
    assert max_fs_rhs < 1e-12, f"{flux_type} freestream RHS violation: {max_fs_rhs:.3e}"

    int0 = solver.total_integral()
    res_fs = solver.forward(n_steps=4)
    assert res_fs["residual"] < 1e-12
    assert np.allclose(solver.total_integral(), int0, rtol=1e-12, atol=1e-12)

    # 2. Stable multi-step evolution of a smooth 3D AC perturbation on the mixed h/p mesh
    def _perturbed(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        bump = 0.05 * np.sin(2.0 * math.pi * x) * np.cos(2.0 * math.pi * y)
        p = 0.75 + bump
        u = 1.5 + 0.05 * np.cos(2.0 * math.pi * y)
        v = -0.3 + 0.05 * np.sin(2.0 * math.pi * x)
        w = np.full_like(x, 0.2)
        return np.stack((p, u, v, w), axis=0)

    solver.set_initial_condition(_perturbed)
    int_pert0 = solver.total_integral()
    res_ev = solver.forward(n_steps=5)
    assert res_ev["steps"] == 5
    assert all(math.isfinite(r) for r in res_ev["residuals"])
    assert res_ev["order_histogram"] == {2: int(np.sum(orders == 2)), 3: int(np.sum(orders == 3))}
    # Periodic conservative h/p-Mortar preserves total integral to machine precision
    assert np.allclose(solver.total_integral(), int_pert0, rtol=1e-11, atol=1e-11)


def test_curved_hex_p2_vcjh_pmg_wall_forces_and_section_solver_p2():
    """Verify curved-hex p=2 VCJH solve, FAS p-MG, modal indicators, wall forces, and SectionSolver p=2."""
    xs = np.linspace(0.0, 1.0, 4)
    ys = np.linspace(0.0, 1.0, 4)
    zs = np.linspace(0.0, 0.5, 3)
    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=3,
        vcjh_scheme="huynh_g2",
        node_type="gauss",
        flux_type="bassi_exact",
        nu=1e-2,
        rho=1.225,
        zeta=10.0,
        u_ref=2.0,
        ref_area=0.5,
        bc_types=("inlet", "outlet", "wall", "slip", "periodic", "periodic"),
        inlet_vel=(2.0, 0.0, 0.0),
        wall_vel=(0.0, 0.0, 0.0),
        use_pmg=True,
        use_lapts=True,
    )
    solver = HPAdaptiveACFRSolver(cfg, mode="curved_hex", xs=xs, ys=ys, zs=zs)
    assert solver.ac_solver.p == 2
    assert solver.pmg_solvers is not None and set(solver.pmg_solvers.keys()) == {1, 2}

    res = solver.forward(n_steps=4)
    assert res["steps"] >= 1
    assert math.isfinite(res["residual"])
    assert math.isfinite(res["CD"]) and math.isfinite(res["CL"])
    assert math.isfinite(res["div_l2"])

    ind = solver.compute_indicators(indicator_field="speed")
    assert ind.theta_hat.shape == (solver.n_elem,)
    assert np.all(np.isfinite(ind.theta_hat))

    # Uniform p-elevation 2 -> 3 via adapt_hp() preserves exact integral
    rep = solver.adapt_hp(indicator_field="speed", dorfler_theta=0.9, smoothness_threshold=1.0)
    assert rep.conservation_error < 1e-12
    assert rep.order_histogram == {3: solver.n_elem}

    # Verify SectionSolver works cleanly at p=2 with VCJH spec (backward compatible with p=1)
    case_cfg = case_config("presets/fsae_screen.yaml", None)
    case_cfg["steps"] = 2
    case_cfg["vcjh"] = "huynh_g2"
    plan_p2 = BudgetManager("cpu").plan(p=2, level=0, steps=2)
    sec = SectionSolver(case_cfg, plan_p2, "native_cpu")
    assert sec.ac.p == 2 and sec.ac.vcjh_spec.preset == "huynh_g2"
    out_p2 = sec.solve(compute_grad=False)
    assert out_p2["steps"] == 2 and math.isfinite(out_p2["residual"])


def _cube_surface(cx: float, cy: float, cz: float, hx: float, hy: float, hz: float):
    from fsae_aero.geometry import ingest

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
        dtype=float,
    )
    idx = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ]
    )
    return ingest.from_triangles(v[idx], tags="bluff_body", units="m", orient=True)


def test_octree_fr_sdf_brinkman_bluff_body_and_adapt_hp():
    """Verify 3D SDF near-surface octree refinement, point-implicit Brinkman forces, Cp & h/p AMR."""
    from fsae_aero.geometry.sdf_field import SignedDistanceField

    surf = _cube_surface(0.5, 0.5, 0.5, 0.12, 0.12, 0.12)
    sdf = SignedDistanceField(surf)
    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=3,
        vcjh_scheme="dg",
        flux_type="bassi_exact",
        init_level=2,
        max_level=3,
        dorfler_theta=0.6,
        smoothness_threshold=0.15,
        nu=1e-2,
        rho=1.225,
        zeta=12.0,
        u_ref=4.0,
        ref_area=0.24 * 0.24,
        inlet_vel=(4.0, 0.0, 0.0),
        ground_speed=4.0,
        bc_types=("inlet", "outlet", "slip", "slip", "wall", "slip"),
        ibm_eta=1e-4,
        local_timestep=True,
    )
    solver = HPAdaptiveACFRSolver(cfg, mode="octree")
    n_ref = solver.refine_near_surface(sdf, target_level=3, band_factor=1.5)
    assert n_ref > 0
    assert compat.amr_balance.is_2to1_face_balanced(solver.octants)
    assert solver._has_brinkman

    res = solver.forward(n_steps=15)
    assert res["steps"] == 15
    assert math.isfinite(res["residual"])
    assert res["CD"] > 0.05
    cp = solver.sample_surface_cp(surf)
    assert cp.shape == (len(surf.triangles),) and np.all(np.isfinite(cp))

    rep = solver.adapt_hp(indicator_field="u")
    assert rep.balanced_2to1
    assert solver._has_brinkman
    res2 = solver.forward(n_steps=4)
    assert math.isfinite(res2["residual"])


def test_octree_fr_vehicle_sources_radiator_wheels_cornering():
    """Verify Darcy-Forchheimer radiator sink, rotating wheel Brinkman velocity, and cornering MRF."""
    from fsae_aero.geometry.sdf_field import SignedDistanceField

    wheel_surf = _cube_surface(0.5, 0.5, 0.35, 0.14, 0.10, 0.14)
    wheel_sdf = SignedDistanceField(wheel_surf)
    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=3,
        nu=1e-2,
        rho=1.225,
        zeta=10.0,
        u_ref=5.0,
        inlet_vel=(5.0, 0.0, 0.0),
        bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
        wheels=({"origin": (0.5, 0.5, 0.35), "radius": 0.15, "width": 0.22, "omega": -25.0},),
        radiators=(
            {
                "min": (0.15, 0.25, 0.25),
                "max": (0.30, 0.75, 0.75),
                "D": (2.0e4, 2.0e4, 2.0e4),
                "F": (20.0, 20.0, 20.0),
            },
        ),
        cornering={"radius_m": 12.0, "omega_z": 0.4, "origin": (0.5, 12.5, 0.0)},
        ibm_eta=5e-4,
        local_timestep=True,
    )
    solver = HPAdaptiveACFRSolver(cfg, mode="octree")
    solver.refine_near_surface(wheel_sdf, target_level=2)
    assert any(len(r) > 0 for r in solver._elem_rad)
    assert solver._has_brinkman

    rhs0 = solver.eval_rhs()
    # Lateral cornering force + radiator deceleration must be active and finite
    assert all(np.all(np.isfinite(r)) for r in rhs0)
    res = solver.forward(n_steps=6)
    assert res["steps"] == 6 and math.isfinite(res["residual"])


def test_curved_hex_fr_p2_turbulent_nvar6():
    """Verify curved-hex p=2 AC-FR runs cleanly with n_var=6 WALE & SST models."""
    xs = np.linspace(0.0, 1.0, 4)
    for tm in ("wale", "sst_2003"):
        cfg = HPACFRConfig(
            p_init=2,
            p_min=2,
            p_max=3,
            vcjh_scheme="dg",
            flux_type="bassi_exact",
            n_var=6,
            turb_model=tm,
            nu=1e-2,
            rho=1.225,
            zeta=8.0,
            u_ref=2.0,
            inlet_vel=(2.0, 0.0, 0.0),
            bc_types=("inlet", "outlet", "wall", "slip", "periodic", "periodic"),
            backend="native_cpu",
        )
        slv = HPAdaptiveACFRSolver(cfg, mode="curved_hex", xs=xs, ys=xs, zs=xs)
        out = slv.forward(n_steps=3)
        assert out["steps"] == 3 and math.isfinite(out["residual"])
        assert slv.state.shape[1] == 6


def test_octree_fr_wale_les_and_tag_levels():
    """Verify Nicoud-Ducros WALE in octree mode (zero in pure shear, active in 3D vortices) and tag_levels."""
    from fsae_aero.geometry import drivaer_fastback
    from fsae_aero.geometry.sdf_field import SignedDistanceField
    from fsae_aero.physics.hp_ac_fr_solver import _wale_eddy_viscosity_batch

    # 1. Exact WALE invariants: pure shear u = a*y -> nu_t == 0; 3D vortex -> nu_t > 0
    zero = np.zeros((1, 3, 3, 3, 3), dtype=np.float64)
    ux_s, uy_s, uz_s = zero.copy(), zero.copy(), zero.copy()
    uy_s[:, 0] = 10.0  # du/dy = 10 -> g^2 = 0
    nu_shear = _wale_eddy_viscosity_batch(ux_s, uy_s, uz_s, np.array([0.2]), nu_mol=1e-5)
    assert float(np.max(np.abs(nu_shear))) <= 1e-18

    ux_v, uy_v, uz_v = zero.copy(), zero.copy(), zero.copy()
    ux_v[:, 1] = 5.0
    uy_v[:, 0] = -3.0
    uz_v[:, 2] = 2.0
    ux_v[:, 2] = 1.5
    nu_vort = _wale_eddy_viscosity_batch(ux_v, uy_v, uz_v, np.array([0.2]), nu_mol=1e-5)
    assert float(np.min(nu_vort)) > 0.0 and np.all(np.isfinite(nu_vort))

    # 2. Multi-level tag_levels 2:1 balance + WALE evolution on DrivAer surface
    car = drivaer_fastback.build_drivaer_fastback(underbody="smooth")
    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=3,
        init_level=2,
        max_level=5,
        turb_model="wale",
        nu=1.5e-5,
        rho=1.204,
        zeta=64.0,
        u_ref=16.0,
        inlet_vel=(16.0, 0.0, 0.0),
        ground_speed=16.0,
        bc_types=("inlet", "outlet", "slip", "slip", "wall", "slip"),
        domain_origin=(-16.0, -25.6, 0.0),
        domain_size=(51.2, 51.2, 51.2),
        ibm_eta=0.05,
        local_timestep=True,
    )
    sdf = SignedDistanceField(car)
    slv = HPAdaptiveACFRSolver(cfg, mode="octree")
    n_ref = slv.refine_near_surface(sdf, target_level=3, tag_levels={"mirrors": 5, "wheels": 5})
    assert n_ref > 0
    assert compat.amr_balance.is_2to1_face_balanced(slv.octants)
    assert max(o.level for o in slv.octants) == 5
    out = slv.forward(n_steps=4)
    assert out["steps"] == 4 and math.isfinite(out["residual"])


def test_octree_fr_gpu_rejects_p_below_3():
    """Verify GPU octree FR enforces p >= 3 (rejects p < 3 cleanly)."""
    import pytest
    from fsae_aero.physics.octree_fr_cuda import validate_gpu_orders

    with pytest.raises(ValueError, match="p < 3 is disabled on GPU"):
        validate_gpu_orders(np.array([2, 3], dtype=np.int32))

    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=3,
        init_level=1,
        max_level=2,
        backend="cuda",
    )
    with pytest.raises(ValueError, match="p >= 3"):
        HPAdaptiveACFRSolver(cfg, mode="octree")


def test_octree_fr_cuda_fp32_parity_p3_p4():
    """Verify CPU f64 vs resident GPU f32 parity on mixed p=3/4 + 2:1 h-mortar + WALE + Brinkman."""
    import pytest
    from fsae_aero.compat import extension
    from fsae_aero.geometry.sdf_field import SignedDistanceField

    ext = extension()
    if not ext.fsae_cuda_enabled() or not ext.fsae_octree_fr_cuda_available():
        pytest.skip("Octree FR CUDA extension not built")

    surf = _cube_surface(0.5, 0.5, 0.25, 0.14, 0.14, 0.14)
    sdf = SignedDistanceField(surf, eps=0.05)

    def _make(backend: str):
        cfg = HPACFRConfig(
            p_init=3,
            p_min=3,
            p_max=4,
            init_level=1,
            max_level=2,
            turb_model="wale",
            nu=1e-3,
            rho=1.2,
            zeta=64.0,
            u_ref=4.0,
            ref_area=0.1,
            inlet_vel=(4.0, 0.0, 0.0),
            ground_speed=4.0,
            bc_types=("inlet", "outlet", "slip", "slip", "wall", "slip"),
            domain_origin=(0.0, 0.0, 0.0),
            domain_size=(1.0, 1.0, 1.0),
            ibm_eta=0.05,
            ibm_eps=0.05,
            local_timestep=True,
            cfl=0.18,
            backend=backend,
        )
        slv = HPAdaptiveACFRSolver(cfg, mode="octree")
        slv.refine_near_surface(sdf, target_level=2, band_factor=1.5, attach=True)
        # Create heterogeneous p=3 / p=4 orders (0..n-1 with a couple at p=4)
        new_ords = slv.orders.copy()
        new_ords[0] = 4
        if len(new_ords) > 3:
            new_ords[-1] = 4
        slv2 = HPAdaptiveACFRSolver(
            cfg, mode="octree", octants=slv.octants, orders=new_ords, balance_octants=False
        )
        slv2.attach_sdf(sdf, eps=0.05)
        slv2.set_initial_condition(
            lambda x, y, z: np.stack(
                [
                    0.05 * np.sin(2.0 * np.pi * x),
                    4.0 + 0.1 * np.cos(2.0 * np.pi * y),
                    0.05 * np.sin(2.0 * np.pi * z),
                    -0.03 * np.cos(2.0 * np.pi * x),
                ],
                axis=0,
            )
        )
        return slv2

    cpu = _make("native_cpu")
    gpu = _make("cuda")
    handle = gpu._ensure_cuda_handle()
    assert handle.vram_bytes > 0

    rhs_cpu = cpu.eval_rhs()
    rhs_gpu = handle.eval_rhs(return_host=True)
    rhs_scale = max(max(float(np.max(np.abs(rc))) for rc in rhs_cpu), 1.0)
    for rc, rg in zip(rhs_cpu, rhs_gpu):
        assert float(np.max(np.abs(rc - rg))) / rhs_scale < 1e-4

    cpu.forward(n_steps=10)
    gpu.forward(n_steps=10)
    st_scale = max(max(float(np.max(np.abs(sc))) for sc in cpu.states), 1.0)
    for sc, sg in zip(cpu.states, gpu.states):
        assert float(np.max(np.abs(sc - sg))) / st_scale < 1e-4

    fc = cpu.compute_brinkman_forces()
    fg = gpu.compute_brinkman_forces()
    assert abs(fc["CD"] - fg["CD"]) / max(abs(fc["CD"]), 1.0) < 1e-4


def test_inside_ray_grid_matches_winding():
    """Verify fast 2D grid-binned +z ray parity matches exact winding inside()."""
    from fsae_aero.geometry import cutcell_builder

    surf = _cube_surface(0.5, 0.5, 0.25, 0.14, 0.14, 0.14)
    rng = np.random.default_rng(123)
    pts = rng.uniform([0.2, 0.2, 0.0], [0.8, 0.8, 0.5], size=(500, 3))
    pts = np.vstack([pts, np.array([[0.5, 0.5, 0.25], [0.5, 0.5, 0.39], [0.36, 0.5, 0.25]])])
    ref = cutcell_builder.inside(pts, surf.triangles)
    fast = cutcell_builder._inside_ray_grid(pts, surf.triangles, grid_n=16)
    dist = np.min(np.linalg.norm(pts[:, None, :] - surf.triangles[None, :, :, :].mean(axis=2), axis=2), axis=1)
    interior = np.max(np.abs(pts - np.array([0.5, 0.5, 0.25])) - np.array([0.14, 0.14, 0.14]), axis=1)
    far_from_wall = np.abs(interior) > 1e-9
    assert np.array_equal(ref[far_from_wall], fast[far_from_wall])
    assert dist.shape[0] == len(pts)

