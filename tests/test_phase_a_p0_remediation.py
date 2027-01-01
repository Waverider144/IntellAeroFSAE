"""Phase A regression tests: P0 clearance for convergence contract, RKC2, AMR/LTS/PMG/BDF2, DualView & CUDA dispatch."""

from __future__ import annotations

import math
import numpy as np
import pytest

from fsae_aero import compat
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.parallel.distributed_fr import DistributedHPACFRSolver
from fsae_aero.physics import (
    BucketedOctreeLTS,
    DualTimeBDF2Solver,
    HPACFRConfig,
    HPAdaptiveACFRSolver,
    OctreePMGSolver,
    rkc2_step_octree,
)
from fsae_aero.workflows.hybrid_solver import run_hybrid_cfd


def _cube_surface(cx: float = 0.5, cy: float = 0.5, cz: float = 0.5, half: float = 0.12):
    v = np.array(
        [
            [cx - half, cy - half, cz - half],
            [cx + half, cy - half, cz - half],
            [cx + half, cy + half, cz - half],
            [cx - half, cy + half, cz - half],
            [cx - half, cy - half, cz + half],
            [cx + half, cy - half, cz + half],
            [cx + half, cy + half, cz + half],
            [cx - half, cy + half, cz + half],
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
    return ingest.from_triangles(v[idx], tags="bluff_body", units="m", orient=True)


def test_p0_01_02_hybrid_cfd_honest_convergence_and_real_residuals(tmp_path):
    """Unconverged 2-step FR solve must not report converged=True or synthetic 0.9/0.7/0.8 / %Front=47.0."""
    surf = _cube_surface()
    cfg = {
        "speed": 20.0,
        "rho": 1.225,
        "nu": 0.02,
        "steps": 2,
        "tolerance": 1e-12,
        "fr_order": 3,
        "fr_init_level": 1,
        "fsi": {"level": 2},
        "adapt_hp": False,
        "turb_model": "none",
    }
    plan = BudgetManager("cpu").plan_fr(n_cells=64, p=3, steps=2)
    res = run_hybrid_cfd(surf, cfg, plan, mesh_mode="fr_hp", output_dir=tmp_path / "h")

    assert res["converged"] is False
    assert res["status"] == "max_steps_reached"
    assert res["steps"] == 2
    assert res["yplus_est"] is None
    assert res["kpis"]["%Front"] is None
    eq = res["equation_residuals"]["l2"]
    assert all(k in eq for k in ("continuity", "x_mom", "y_mom", "z_mom"))
    # Must not match synthetic fixed scaling ratios (0.9 / 0.7 / 0.8)
    c_val = max(float(eq["continuity"]), 1e-30)
    assert not (
        math.isclose(eq["x_mom"] / c_val, 0.9, rel_tol=1e-6)
        and math.isclose(eq["y_mom"] / c_val, 0.7, rel_tol=1e-6)
        and math.isclose(eq["z_mom"] / c_val, 0.8, rel_tol=1e-6)
    )
    assert res["backend_requested"] == "native_cpu"
    assert res["backend_used"] == "native_cpu"


def test_p0_05_rkc2_divergence_guard_no_nan_commit():
    """RKC2 must reject huge/NaN time steps without committing NaN state or bogus finite residual."""
    cfg = HPACFRConfig(
        p_init=2, p_min=2, p_max=4, init_level=1, max_level=1, turb_model="none",
        nu=0.35, zeta=16.0, u_ref=2.0, bc_types=("periodic",) * 6,
        domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0),
        local_timestep=True, backend="native_cpu",
    )
    slv = HPAdaptiveACFRSolver(cfg, mode="octree")
    slv.set_initial_condition(
        lambda x, y, z: np.stack(
            [0.05 * np.sin(2 * np.pi * x), 2.0 + 0.1 * np.cos(2 * np.pi * y), np.zeros_like(x), np.zeros_like(x)],
            axis=0,
        )
    )
    snap_u = [u.copy() for u in slv.states]
    t0 = slv.time_s
    c0 = slv.step_count

    for bad_dt in (100.0, 1e8, float("nan"), -0.01):
        with pytest.raises(ValueError):
            rkc2_step_octree(slv, dt_vec=bad_dt, s=6)
        for u_cur, u_ref in zip(slv.states, snap_u):
            assert np.all(np.isfinite(u_cur))
            assert np.array_equal(u_cur, u_ref)
        assert slv.time_s == t0
        assert slv.step_count == c0


def test_p0_04_h_amr_8_to_64_lts_pmg_bdf2_lifecycle():
    """h-AMR refinement (8 -> 64 elems) must trigger automatic LTS/p-MG/BDF2 rebuilds without IndexError."""
    surf = _cube_surface(0.5, 0.5, 0.5, 0.08)
    sdf = SignedDistanceField(surf, eps=0.04)
    cfg = HPACFRConfig(
        p_init=2, p_min=1, p_max=4, init_level=1, max_level=2, turb_model="none",
        nu=1e-4, zeta=8.0, u_ref=1.5, bc_types=("periodic",) * 6,
        domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0),
        local_timestep=True, cfl=0.16, backend="native_cpu",
    )
    slv = HPAdaptiveACFRSolver(cfg, mode="octree")
    assert slv.n_elem == 8
    slv.set_initial_condition(
        lambda x, y, z: np.stack(
            [
                0.2 + 0.02 * np.exp(-15.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2)),
                1.5 + 0.05 * np.sin(2.0 * np.pi * x),
                np.zeros_like(x),
                np.zeros_like(x),
            ],
            axis=0,
        )
    )
    v0 = slv.topology_version

    # Construct LTS (even with auto_rebucket=False), p-MG, and BDF2 on 8-elem mesh
    lts = BucketedOctreeLTS(slv, order=2, max_buckets=4, auto_rebucket=False)
    pmg = OctreePMGSolver(slv, p_coarse_min=1, pre_smooth=1, post_smooth=1, coarse_smooth=2)
    dts = DualTimeBDF2Solver(slv, inner_scheme="rk324", on_nonconvergence="warn")
    dts.step_physical(0.05, max_inner=3, rtol=1e-12, on_nonconvergence="warn")

    # Perform 8 -> 64 uniform h-refinement by splitting every octant
    kids_octs = []
    kids_ords = []
    kids_states = []
    for e, o in enumerate(slv.octants):
        kids = compat.octree.refine_octant_iso(o)
        uk = compat.amr_transfer.transfer_parent_to_children_1to8(
            slv.states[e], p_dst=int(slv.orders[e]), node_type=slv.cfg.node_type
        )
        for cid, ko in enumerate(kids):
            kids_octs.append(ko)
            kids_ords.append(int(slv.orders[e]))
            kids_states.append(uk[cid])
    slv.octants = kids_octs
    slv.orders = np.asarray(kids_ords, dtype=np.int32)
    slv.states = kids_states
    slv.rebuild_topology()
    assert slv.n_elem == 64
    assert slv.topology_version > v0

    # All three integrators must survive topology resize cleanly without IndexError
    q0 = lts.total_conserved()
    st_lts = lts.step_macro(1)
    q1 = lts.total_conserved()
    assert st_lts.topology_rebuilds == 2
    assert float(np.max(np.abs(q1 - q0))) / max(float(np.max(np.abs(q0))), 1.0) < 1e-12

    r_pmg = pmg.v_cycle()
    assert math.isfinite(r_pmg)

    conv_b, iters_b, r_bdf = dts.step_physical(0.05, max_inner=3, rtol=1e-12, on_nonconvergence="warn")
    assert dts.restarted_after_amr is True
    assert math.isfinite(r_bdf) and iters_b == 3


def test_p0_06_dualview_ownership_and_no_stale_device_overwrite():
    """Host/Device dirty-flag ownership prevents flow_aware rebucketing or handle rebuild from overwriting newer state."""
    surf = _cube_surface(0.5, 0.5, 0.5, 0.04)
    sdf = SignedDistanceField(surf, eps=0.02)
    cfg = HPACFRConfig(
        p_init=2, p_min=2, p_max=4, init_level=1, max_level=2, turb_model="none",
        nu=1e-4, zeta=8.0, u_ref=1.5, bc_types=("periodic",) * 6,
        domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0),
        local_timestep=True, cfl=0.16, backend="native_cpu",
    )
    slv = HPAdaptiveACFRSolver(cfg, mode="octree")
    slv.refine_near_surface(sdf, target_level=2, band_factor=0.6, attach=False)
    slv.set_initial_condition(
        lambda x, y, z: np.stack(
            [0.2 + 0.04 * np.sin(2 * np.pi * x), 1.5 + 0.08 * np.cos(2 * np.pi * y), np.zeros_like(x), np.zeros_like(x)],
            axis=0,
        )
    )
    # Attach mock CUDA handle whose VRAM holds frozen initial state and overwrites host if download_states() is called
    stale_snapshot = [u.copy() for u in slv.states]

    class _MockHandle:
        def __init__(self):
            self.downloads = 0
            self.uploads = 0

        def download_states(self):
            self.downloads += 1
            slv.states = [u.copy() for u in stale_snapshot]

        def upload_states(self):
            self.uploads += 1

        def close(self):
            pass

    mock_h = _MockHandle()
    slv._cuda_handle = mock_h
    slv._device_dirty = False
    slv._host_dirty = True

    lts = BucketedOctreeLTS(slv, order=2, max_buckets=6, flow_aware=True, auto_rebucket=True, rebucket_interval=1)
    u_before = [u.copy() for u in slv.states]
    lts.step_macro(1)
    max_delta = max(float(np.max(np.abs(a - b))) for a, b in zip(slv.states, u_before))
    assert max_delta > 1e-4
    # Mock device was clean (_device_dirty=False), so should_rebucket() must not pull stale VRAM over host states
    assert mock_h.downloads == 0
    slv._cuda_handle = None

    # Real CUDA DualView check when CUDA is available
    ext = compat.extension()
    if ext.fsae_cuda_enabled() and ext.fsae_octree_fr_cuda_available():
        cfg_g = HPACFRConfig(
            p_init=3, p_min=3, p_max=4, init_level=1, max_level=2, turb_model="none",
            nu=1e-4, zeta=8.0, u_ref=1.5, bc_types=("periodic",) * 6,
            domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0),
            local_timestep=True, cfl=0.16, backend="cuda",
        )
        g_slv = HPAdaptiveACFRSolver(cfg_g, mode="octree")
        g_slv.set_initial_condition(
            lambda x, y, z: np.stack(
                [0.2 + 0.04 * np.sin(2 * np.pi * x), 1.5 + 0.08 * np.cos(2 * np.pi * y), np.zeros_like(x), np.zeros_like(x)],
                axis=0,
            )
        )
        lts_g = BucketedOctreeLTS(g_slv, order=2, max_buckets=4, flow_aware=True, auto_rebucket=True, rebucket_interval=1)
        u0_g = [u.copy() for u in g_slv.states]
        lts_g.step_macro(2)
        g_slv.sync_cuda_to_host()
        delta_g = max(float(np.max(np.abs(a - b))) for a, b in zip(g_slv.states, u0_g))
        assert delta_g > 1e-4


def test_bdf2_strict_transactional_reject_and_dt_cutback():
    """Default on_nonconvergence='reject' must halve dt_phys, restore backup state, and never advance phys_time_s on failure."""
    cfg = HPACFRConfig(
        p_init=2, p_min=2, p_max=4, init_level=1, max_level=1, turb_model="none",
        nu=1e-3, zeta=8.0, u_ref=1.5, bc_types=("periodic",) * 6,
        domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0),
        local_timestep=True, cfl=0.16, backend="native_cpu",
    )
    slv = HPAdaptiveACFRSolver(cfg, mode="octree")
    slv.set_initial_condition(
        lambda x, y, z: np.stack(
            [0.1 * np.sin(2 * np.pi * x), 1.5 + 0.1 * np.cos(2 * np.pi * y), np.zeros_like(x), np.zeros_like(x)],
            axis=0,
        )
    )
    dts = DualTimeBDF2Solver(slv, inner_scheme="rk324", on_nonconvergence="reject", max_step_rejections=2, dt_cut_factor=0.5)
    snap_u = [u.copy() for u in slv.states]
    conv, iters, _ = dts.step_physical(0.1, max_inner=2, rtol=1e-15)
    assert conv is False
    # 1 initial + 2 retries = 3 attempts * 2 inner iters = 6
    assert dts.rejected_attempts == 3
    assert iters == 6
    assert dts.phys_time_s == 0.0
    assert dts.history == []
    for u_cur, u_ref in zip(slv.states, snap_u):
        assert np.array_equal(u_cur, u_ref)


def test_p0_03_hybrid_and_mpi_cuda_backend_dispatch(tmp_path):
    """CUDA backend requires p >= 3 cleanly and sets p_min=3 without ValueError or silent CPU fallback."""
    surf = _cube_surface()
    cfg_bad = {"speed": 20.0, "rho": 1.225, "steps": 2, "fr_order": 2, "fr_init_level": 1, "fsi": {"level": 2}}
    plan = BudgetManager("cpu").plan_fr(n_cells=8, p=2, steps=2)
    with pytest.raises(ValueError, match="p >= 3|fr_order >= 3"):
        run_hybrid_cfd(surf, cfg_bad, plan, mesh_mode="fr_hp", backend="cuda", output_dir=tmp_path / "bad")

    # Distributed CUDA config with p_min=3 must construct cleanly (unless libfsae CUDA itself is unbuilt)
    from mpi4py import MPI

    sdf = SignedDistanceField(surf)
    fr_cfg_ok = HPACFRConfig(p_init=3, p_min=3, p_max=4, init_level=1, max_level=1, backend="cuda")
    ext = compat.extension()
    if ext.fsae_cuda_enabled() and ext.fsae_octree_fr_cuda_available():
        dist_fr = DistributedHPACFRSolver(fr_cfg_ok, comm=MPI.COMM_WORLD, sdf=sdf, backend="cuda")
        assert dist_fr.backend == "cuda"
        res_f = dist_fr.forward(n_steps=2)
        assert res_f["steps"] == 2
    else:
        assert fr_cfg_ok.p_min == 3
