"""Phase C product integration tests: GPU subset LTS, T1-T4 pipeline/CLI/UI wiring."""

from __future__ import annotations

import json
import numpy as np
import pytest

from fsae_aero import cli, compat
from fsae_aero.config_schema import case_config
from fsae_aero.geometry.ingest import from_triangles
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.physics import HPACFRConfig, HPAdaptiveACFRSolver
from fsae_aero.physics.octree_lts import BucketedOctreeLTS
from fsae_aero.workflows import optimization
from fsae_aero.workflows.hybrid_solver import run_hybrid_cfd
from fsae_aero.workflows.pipeline import EngineeringPipeline


def _wing_surface():
    raw_w = optimization.dirty_wing(0.55)
    return from_triangles(raw_w.triangles, raw_w.tags, units="m", ride_height=0.027, orient=False)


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
    tri_idx = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3),
        (1, 2, 6), (1, 6, 5),
    ]
    tris = np.array([[v[a], v[b], v[c]] for a, b, c in tri_idx], dtype=np.float64)
    return from_triangles(tris, ["body"] * len(tris), units="m", ride_height=None, orient=False)


def test_c2_hybrid_cfd_dispatches_t1_t4_and_rejects_conflicts() -> None:
    surf = _wing_surface()
    base_cfg = case_config("presets/fsae_pipeline.yaml", "off")
    base_cfg["fsi"]["level"] = 3
    base_cfg["steps"] = 2
    base_cfg["adapt_hp"] = False

    # Conflict: LTS + DualTime must fail fast in capability matrix
    bad_cfg = dict(base_cfg, lts={"enabled": True, "order": 2}, dual_time={"enabled": True, "dt_phys": 0.01})
    with pytest.raises(ValueError, match="simultaneously"):
        run_hybrid_cfd(surf, bad_cfg, {}, mesh_mode="fr_hp", backend="native_cpu")

    # RK3(2)4
    res_rk324 = run_hybrid_cfd(
        surf,
        dict(base_cfg, time_integration={"scheme": "rk324"}),
        {},
        mesh_mode="fr_hp",
        backend="native_cpu",
    )
    assert res_rk324["time_scheme"] == "rk324"
    assert res_rk324["qa"]["time_scheme"] == "rk324"

    # RKC2(4)
    res_rkc2 = run_hybrid_cfd(
        surf,
        dict(base_cfg, time_integration={"scheme": "rkc2", "rkc_stages": 4}),
        {},
        mesh_mode="fr_hp",
        backend="native_cpu",
    )
    assert res_rkc2["time_scheme"] == "rkc2"
    assert res_rkc2["qa"]["rkc_stages"] == 4

    # FAS p-Multigrid
    res_pmg = run_hybrid_cfd(
        surf,
        dict(base_cfg, multigrid={"enabled": True, "n_cycles": 2, "pre_smooth": 1, "post_smooth": 1}),
        {},
        mesh_mode="fr_hp",
        backend="native_cpu",
    )
    assert res_pmg["qa"]["multigrid_used"] is True

    # Dual-Time BDF2 (warn mode for 2-step smoke budget)
    res_bdf = run_hybrid_cfd(
        surf,
        dict(base_cfg, dual_time={"enabled": True, "dt_phys": 0.05, "max_inner": 2, "on_nonconvergence": "warn"}),
        {},
        mesh_mode="fr_hp",
        backend="native_cpu",
    )
    assert res_bdf["qa"]["dual_time_used"] is True

    # Bucketed Octree LTS with periodic + flow-aware rebucketing
    res_lts = run_hybrid_cfd(
        surf,
        dict(base_cfg, lts={"enabled": True, "order": 2, "rebucket_interval": 1, "flow_aware": True}),
        {},
        mesh_mode="fr_hp",
        backend="native_cpu",
    )
    lts_st = res_lts["qa"]["lts_stats"]
    assert lts_st is not None
    assert lts_st["macro_steps"] >= 2
    assert lts_st["rebucket_count"] >= 1


def test_c2_c4_pipeline_schema_and_ui_param_updates(tmp_path) -> None:
    cfg = case_config("presets/fsae_pipeline.yaml", "off")
    pipe = EngineeringPipeline(cfg, backend="native_cpu", output_dir=tmp_path / "pipe_c")
    props = pipe.node_properties()
    solve_keys = {p["key"] for p in props["solve"]}
    opt_keys = {p["key"] for p in props["fsi_ad_optimize"]}
    assert {
        "time_scheme", "rkc_stages", "pmg_enabled", "dual_time_dt",
        "lts_enabled", "lts_order", "lts_rebucket_interval", "lts_flow_aware", "wafr_enabled",
    } <= solve_keys
    assert {"adjoint_mode", "revolve_slots"} <= opt_keys

    pipe.update_param("solve", "time_scheme", "rkc2")
    pipe.update_param("solve", "rkc_stages", 5)
    pipe.update_param("solve", "lts_enabled", "on")
    pipe.update_param("solve", "lts_order", "3")
    pipe.update_param("solve", "lts_rebucket_interval", 4)
    pipe.update_param("solve", "lts_flow_aware", "on")
    pipe.update_param("solve", "wafr_enabled", "on")
    pipe.update_param("fsi_ad_optimize", "adjoint_mode", "revolve")
    pipe.update_param("fsi_ad_optimize", "revolve_slots", 12)
    pipe.update_param("physics_fsi", "ground_bc", "stationary_wall")

    # Enabling PMG while LTS is active must fail
    with pytest.raises(ValueError, match="simultaneously"):
        pipe.update_param("solve", "pmg_enabled", "on")

    snap = pipe.snapshot()
    s_map = {p["key"]: p["value"] for p in snap["properties"]["solve"]}
    assert s_map["time_scheme"] == "rkc2"
    assert s_map["rkc_stages"] == 5
    assert s_map["lts_enabled"] == "on"
    assert s_map["lts_order"] == "3"
    assert s_map["wafr_enabled"] == "on"


def test_c3_cli_t1_t4_flags_end_to_end(capsys) -> None:
    rc1 = cli.main([
        "solve", "presets/fsae_pipeline.yaml",
        "--mesh-mode", "fr_hp", "--time-scheme", "rkc2", "--rkc-stages", "4",
        "--ground-bc", "stationary_wall", "--json",
    ])
    assert rc1 == 0
    rep1 = json.loads(capsys.readouterr().out)
    assert rep1["ok"] is True
    assert rep1["data"]["time_scheme"] == "rkc2"
    assert rep1["data"]["qa"]["physics_sources"]["ground_bc"] == "stationary_wall"

    rc2 = cli.main([
        "solve", "presets/fsae_pipeline.yaml",
        "--mesh-mode", "fr_hp", "--lts-order", "2",
        "--lts-rebucket-interval", "1", "--lts-flow-aware", "--json",
    ])
    assert rc2 == 0
    rep2 = json.loads(capsys.readouterr().out)
    assert rep2["ok"] is True
    assert rep2["data"]["qa"]["lts_stats"]["rebucket_count"] >= 1


def test_c1_gpu_subset_lts_execution_conservation_and_parity() -> None:
    ext = compat.extension()
    if not (ext.fsae_cuda_enabled() and ext.fsae_octree_fr_cuda_available()):
        pytest.skip("CUDA octree FR kernel unavailable on this host")

    surf = _cube_surface(0.5, 0.5, 0.5, 0.08, 0.08, 0.08)
    sdf = SignedDistanceField(surf, eps=0.04)

    def _build_solver(backend: str) -> HPAdaptiveACFRSolver:
        cfg = HPACFRConfig(
            p_init=3, p_min=3, p_max=4, init_level=2, max_level=3, turb_model="none",
            nu=1e-4, zeta=8.0, u_ref=1.5, bc_types=("periodic",) * 6,
            domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0),
            local_timestep=True, cfl=0.14, backend=backend,
        )
        slv = HPAdaptiveACFRSolver(cfg, mode="octree")
        slv.refine_near_surface(sdf, target_level=3, band_factor=0.6, attach=False)
        slv.set_initial_condition(
            lambda x, y, z: np.stack(
                [
                    0.2 + 0.04 * np.exp(-15.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2)),
                    1.5 + 0.08 * np.sin(2.0 * np.pi * x),
                    0.05 * np.cos(2.0 * np.pi * y),
                    -0.04 * np.sin(2.0 * np.pi * z),
                ],
                axis=0,
            )
        )
        return slv

    cpu_slv = _build_solver("native_cpu")
    gpu_slv = _build_solver("cuda")
    lts_cpu = BucketedOctreeLTS(cpu_slv, order=2, max_buckets=4)
    lts_gpu = BucketedOctreeLTS(gpu_slv, order=2, max_buckets=4)

    q0 = lts_gpu.total_conserved()
    lts_cpu.step_macro(2)
    st_gpu = lts_gpu.step_macro(2)
    q1 = lts_gpu.total_conserved()

    assert st_gpu.backend_used == "cuda"
    assert st_gpu.subset_rhs_calls > 0
    assert st_gpu.host_device_bytes > 0
    rel_cons = float(np.max(np.abs(q1 - q0))) / max(float(np.max(np.abs(q0))), 1.0)
    assert rel_cons < 1e-4

    gpu_slv.sync_cuda_to_host()
    scale = max(max(float(np.max(np.abs(a))) for a in cpu_slv.states), 1.0)
    err = max(float(np.max(np.abs(a - b))) for a, b in zip(cpu_slv.states, gpu_slv.states)) / scale
    assert err < 2e-4
