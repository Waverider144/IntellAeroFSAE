"""Tests for zero-hardcoding Blind Test BudgetManager & adaptive scheduler wiring."""

from __future__ import annotations

import numpy as np

from fsae_aero import compat
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.parallel import DistributedHPACFRSolver, get_mpi_comm
from fsae_aero.physics import HPACFRConfig


def test_budget_manager_auto_uses_blind_probe_without_gpu_name_table(monkeypatch) -> None:
    fake_prof = compat.blind_probe.BlindHardwareProfile(
        hw_fingerprint="blind_fake_gpu",
        mpi_size=1,
        cpu_triad_gb_s=45.0,
        cpu_peak_gflops_f64=100.0,
        cpu_omp_overhead_s=4e-6,
        gpu_available=True,
        gpu_name="TOTALLY_UNKNOWN_CUSTOM_ASIC",
        gpu_vram_mib=24564.0,
        gpu_triad_gb_s=850.0,
        gpu_peak_gflops_f64=1200.0,
        gpu_peak_gflops_f32=76800.0,
        gpu_fp64_to_fp32_ratio=0.0156,
        gpu_launch_latency_s=4e-6,
        pcie_h2d_alpha_s=1.5e-5,
        pcie_h2d_gb_s=20.0,
        pcie_d2h_alpha_s=1.5e-5,
        pcie_d2h_gb_s=20.0,
        mpi_alpha_s=0.0,
        mpi_beta_s_per_byte=0.0,
        mpi_allreduce_s=0.0,
        calibration_wall_s=0.05,
        cache_hit=True,
    )
    monkeypatch.setattr(compat.blind_probe, "calibrate_blind", lambda **kw: fake_prof)

    bm = BudgetManager("auto")
    assert bm.policy["scheduler_source"] == "blind_test"
    assert bm.policy["device"] == "TOTALLY_UNKNOWN_CUSTOM_ASIC"
    # Empirical 1:64 ratio triggers mixed f32 extension precision WITHOUT matching any name
    assert bm.policy["extension_precision"] == "f32"
    assert bm.policy["precision"] == "mixed"
    assert bm.policy["ac_precision"] == "f64"
    assert bm.policy["total_vram_mib"] == 24564.0


def test_distributed_fr_blind_scheduler(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    v = np.array(
        [
            [-0.15, -0.25, 0.08], [0.15, -0.25, 0.08], [0.15, 0.25, 0.08], [-0.15, 0.25, 0.08],
            [-0.15, -0.25, 0.24], [0.15, -0.25, 0.24], [0.15, 0.25, 0.24], [-0.15, 0.25, 0.24],
        ],
        dtype=float,
    )
    idx = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ]
    )
    surf = ingest.from_triangles(v[idx], tags="wing", units="m", orient=False)
    plan = BudgetManager("auto").plan_fr(n_cells=64, p=2)
    assert plan["p"] >= 2
    sdf = SignedDistanceField(surf, eps=0.25)
    fr_cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=4,
        init_level=1,
        max_level=2,
        nu=0.05,
        rho=1.225,
        u_ref=20.0,
        bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
        inlet_vel=(20.0, 0.0, 0.0),
        domain_origin=(-0.6, -0.8, 0.0),
        domain_size=(1.6, 1.6, 1.6),
        ibm_eta=0.05,
        ibm_eps=0.25,
    )
    sol = DistributedHPACFRSolver(fr_cfg, comm=get_mpi_comm(), sdf=sdf, backend="native_cpu")
    res = sol.forward(n_steps=4)
    assert res["steps"] == 4
    assert np.isfinite(res["residual"])
