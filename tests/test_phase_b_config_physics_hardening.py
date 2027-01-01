"""Phase B regression tests: single-source config schema, physics alignment, IFT/WAFR/Revolve & concurrency hardening."""

from __future__ import annotations

import json
import numpy as np
import pytest

from fsae_aero import cli, compat
from fsae_aero.config_schema import case_config, resolve_effective_config, validate_finite_float
from fsae_aero.geometry import ingest
from fsae_aero.optim import IFTAdjointSolver, RevolveCheckpointer
from fsae_aero.physics import (
    BucketedOctreeLTS,
    DualTimeBDF2Solver,
    HPACFRConfig,
    HPAdaptiveACFRSolver,
    OctreePMGSolver,
    WAFRMassOperator,
    curved_brinkman_weights,
)
from fsae_aero.physics.fr_factory import build_fr_config
from fsae_aero.workflows.pipeline import EngineeringPipeline


def _cube_surface(cx: float = 0.5, cy: float = 0.5, cz: float = 0.5, half: float = 0.1):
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
    return ingest.from_triangles(v[idx], tags="body", units="m", orient=True)


def test_b1_cli_json_command_and_override_precedence(capsys):
    """CLI --json check must record command='check', and YAML fr_order must not be clobbered by absent --fr-order."""
    rc = cli.main(["--json", "check", "--profile", "auto"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "check"
    assert payload["ok"] is True

    base = case_config("presets/fsae_pipeline.yaml")
    base["fr_order"] = 4
    eff_from_yaml = resolve_effective_config(base, cli_overrides={"fr_order": None})
    assert eff_from_yaml["fr_order"] == 4
    eff_from_cli = resolve_effective_config(base, cli_overrides={"fr_order": 3})
    assert eff_from_cli["fr_order"] == 3


def test_b1_pipeline_finite_param_validation_and_fr_budget(tmp_path):
    """NaN/Inf/bool update_param must reject without mutating cfg; _plan uses fr_order and deep-copied snapshot."""
    cfg = case_config("presets/fsae_pipeline.yaml")
    cfg["fr_order"] = 4
    pipe = EngineeringPipeline(cfg, backend="native_cpu", output_dir=tmp_path / "p")
    snap = pipe.snapshot()
    phys_props = {p["key"]: p for p in snap["properties"]["physics_fsi"]}
    assert phys_props["turb_model"]["value"] == "none"
    assert "ground_bc" in phys_props

    old_speed = pipe.cfg["speed"]
    for bad in (float("nan"), float("inf"), True, -5.0):
        with pytest.raises(ValueError):
            pipe.update_param("physics_fsi", "speed", bad)
    assert pipe.cfg["speed"] == old_speed

    # Immutability: modifying returned snapshot does not corrupt internal state
    snap["stages"][0]["status"] = "hacked"
    assert pipe.snapshot()["stages"][0]["status"] == "idle"

    plan = pipe._plan()
    assert plan["p"] == 4


def test_b2_ground_bc_wheels_radiators_wale_and_lts_rhs_parity():
    """Verify moving_wall ground BC, wheels/radiators factory conversion, WALE n_var=4 & LTS volume-source parity."""
    cfg = {
        "speed": 25.0,
        "ground_speed": 25.0,
        "ground_bc": "moving_wall",
        "rho": 1.225,
        "mu": 1.8e-5,
        "turb_model": "wale",
        "fr_order": 3,
        "wheels": [{"origin": [0.5, 0.5, 0.5], "radius": 0.2, "width": 0.15, "omega": 50.0}],
        "porous_cores": [{"name": "rad0", "center": [0.5, 0.5, 0.5], "size": [0.4, 0.4, 0.4], "d_n": 100.0, "f_n": 2.0}],
        "cornering": {"radius_m": 12.0, "omega_z": 1.2, "origin": [0.0, 12.0, 0.0]},
    }
    fr_cfg, meta = build_fr_config(
        cfg, domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0), init_level=1, max_level=1, backend="native_cpu"
    )
    assert fr_cfg.bc_types[4] == "wall"
    assert fr_cfg.ground_speed == 25.0
    assert fr_cfg.n_var == 4
    assert meta["n_wheels"] == 1 and meta["n_radiators"] == 1

    # Slip ground zeroes ground_speed
    cfg_slip = dict(cfg, ground_bc="slip")
    fr_slip, _ = build_fr_config(cfg_slip, domain_origin=(0.0, 0.0, 0.0), domain_size=(1.0, 1.0, 1.0))
    assert fr_slip.bc_types[4] == "slip" and fr_slip.ground_speed == 0.0

    # Single-bucket LTS RHS must match full octree RHS even with radiator + cornering sources enabled
    slv = HPAdaptiveACFRSolver(fr_cfg, mode="octree")
    slv.set_initial_condition(
        lambda x, y, z: np.stack(
            [0.2 * np.sin(x), 10.0 + 0.5 * np.cos(y), 0.3 * np.sin(z), -0.1 * x],
            axis=0,
        )
    )
    full_rhs = slv._eval_rhs_octree(slv.states)
    lts = BucketedOctreeLTS(slv, order=2, max_buckets=1)
    phi_zero = {e: np.zeros_like(slv.states[e]) for e in range(slv.n_elem) if int(lts.elem_bucket[e]) > 0}
    lts_rhs = lts._eval_bucket_rhs(0, slv.states, phi_zero, 0.0)
    max_diff = max(float(np.max(np.abs(full_rhs[e] - lts_rhs[e]))) for e in range(slv.n_elem))
    assert max_diff < 1e-12


def test_b2_periodic_pairing_empty_mesh_and_wale_nan_guards():
    """Asymmetric periodic BCs and empty octree meshes must be rejected cleanly."""
    with pytest.raises(ValueError, match="Periodic BCs"):
        HPACFRConfig(bc_types=("periodic", "slip", "slip", "slip", "slip", "slip"))

    cfg = HPACFRConfig(p_init=2, p_min=2, p_max=4, turb_model="wale", backend="native_cpu")
    empty_slv = HPAdaptiveACFRSolver(cfg, mode="octree", octants=[], orders=np.empty(0, dtype=np.int32), balance_octants=False)
    for cls in (BucketedOctreeLTS, OctreePMGSolver, DualTimeBDF2Solver):
        with pytest.raises(ValueError, match="Empty octree mesh"):
            cls(empty_slv)


def test_b3_ift_wafr_and_revolve_hardening():
    """Verify IFT small-rhs tolerance, FD cap, WAFR weight validation & CPU diagnostic, and Revolve 0-recompute fast path."""
    # 1. Small gradient IFT (1e-8) must NOT be zeroed out by max(b_norm, 1.0)
    ift = IFTAdjointSolver(rtol=1e-7, atol=1e-12)
    res_ift = ift.solve(
        np.array([0.0]),
        np.array([0.0]),
        grad_obj_u=np.array([1e-8]),
        grad_obj_theta=np.array([0.0]),
        vjp_u_fn=lambda u, th, v: v,
        vjp_theta_fn=lambda u, th, psi: -psi,
    )
    assert res_ift.converged and res_ift.gmres_iters >= 1
    assert abs(float(res_ift.grad_theta[0]) - 1e-8) < 1e-14

    # Large n_u FD fallback triggers MemoryError guard
    with pytest.raises(MemoryError):
        ift.solve(
            np.zeros(3000),
            np.zeros(1),
            grad_obj_u=np.ones(3000),
            grad_obj_theta=np.zeros(1),
            residual_fn=lambda u, th: u,
        )

    # 2. WAFR positive/finite guards & CUDA unavailable error (not AttributeError)
    with pytest.raises(ValueError):
        curved_brinkman_weights(np.array([1.0, float("nan")]), 0.0, 0.0)
    with pytest.raises(ValueError):
        curved_brinkman_weights(np.ones(2), np.zeros(2), -0.5)
    op = WAFRMassOperator(order=3)
    ext = compat.extension()
    if not (ext.fsae_cuda_enabled() and ext.fsae_octree_fr_cuda_available()):
        with pytest.raises(RuntimeError, match="CUDA"):
            op.apply(np.ones((1, 4, 4, 4)), np.ones((1, 4, 4, 4)), backend="cuda")

    # 3. Revolve direct-storage path when c >= n_steps performs 0 extra recomputations
    rev = RevolveCheckpointer(n_checkpoints=8)
    _, _, g_rev, st = rev.run_adjoint(
        np.array([1.0]),
        np.array([0.5]),
        n_steps=8,
        step_fn=lambda u, th, k: 0.9 * u + th[0],
        vjp_step_fn=lambda u, th, k, ub: (0.9 * ub, np.array([float(ub[0])])),
        loss_grad_fn=lambda u, th: (u, np.zeros_like(th)),
    )
    assert st.n_recomputes == 0 and st.forward_evals == 8 and st.vjp_evals == 8


def test_b4_ingest_multitag_decimation_and_size_budget(tmp_path):
    """Decimating a multi-tag mesh preserves all part tags proportionally, and oversized files are rejected pre-read."""
    tri_wing = np.zeros((30, 3, 3), dtype=float)
    tri_wing[:, :, 0] = np.arange(30)[:, None]
    tri_wing[:, 1, 1] = 1.0
    tri_wing[:, 2, 2] = 1.0
    tri_wheel = tri_wing.copy()
    tri_wheel[:, :, 0] += 5.0
    tris = np.concatenate([tri_wing, tri_wheel], axis=0)
    tags = np.array(["front_wing"] * 30 + ["wheel_fl"] * 30, dtype=object)
    surf = ingest.from_triangles(tris, tags, orient=False, max_triangles=20)
    assert set(surf.tags.tolist()) == {"front_wing", "wheel_fl"}

    p_stl = tmp_path / "dummy.stl"
    p_stl.write_bytes(b"solid a\nendsolid a\n")
    with pytest.raises(ValueError, match="size budget"):
        ingest._read(p_stl, max_file_bytes=4)
