"""Unit and E2E tests for FSAE dynamic aerodynamics, curved-flow MRF, and 7-DOF coupling."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from urllib.request import Request, urlopen

import numpy as np

from fsae_aero import cli
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.gui.server import create_server
from fsae_aero.physics import HPACFRConfig, HPAdaptiveACFRSolver, fr_steady_solve
from fsae_aero.physics.dynamic_vehicle import (
    DynamicAeroMap,
    NewmarkWingFSI,
    SevenDOFVehicleSimulator,
    VehicleParams,
)
from fsae_aero.workflows.dynamic_sim import run_dynamic_suite
from fsae_aero.workflows.fastback import loft


def test_fr_cornering_mrf_curved_flow() -> None:
    rings = [
        [[0.0, y, 0.0], [0.25, y, 0.0], [0.25, y, 0.05], [0.0, y, 0.05]]
        for y in np.linspace(-0.25, 0.25, 7)
    ]
    surf = ingest.from_triangles(loft(rings), "front_wing", ride_height=0.05)
    fr_cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=4,
        init_level=1,
        max_level=1,
        u_ref=15.0,
        rho=1.225,
        nu=0.3,
        zeta=22.5,
        bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
        inlet_vel=(15.0, 0.0, 0.0),
        ground_speed=15.0,
        domain_origin=(-0.25, -0.40, 0.0),
        domain_size=(0.80, 0.80, 0.80),
        ibm_eta=0.05,
        ibm_eps=0.25,
        cornering={"radius_m": 9.125},
    )
    sdf = SignedDistanceField(surf, eps=fr_cfg.ibm_eps)
    solver = HPAdaptiveACFRSolver(fr_cfg, mode="octree")
    solver.attach_sdf(sdf, eps=fr_cfg.ibm_eps)
    res = fr_steady_solve(solver, warmup_steps=3, max_newton=20)
    forces = np.asarray([res["forces"]["Fx"], res["forces"]["Fy"], res["forces"]["Fz"]], dtype=float)
    assert np.all(np.isfinite(forces))
    assert abs(forces[1]) > 0.0


def test_seven_dof_maneuvers_and_newmark_fsi(tmp_path: Path) -> None:
    out = run_dynamic_suite(
        {"CL*A": -3.15, "CD*A": 1.22, "%Front": 46.5},
        maneuver="all",
        static_200n_deflection_m=0.005,
        output_dir=tmp_path / "dyn",
    )
    m = out["maneuvers"]
    bk = m["braking_dive"]["kpis"]
    assert 20.0 < bk["braking_distance_m"] < 45.0
    assert bk["min_hf_mm"] < 30.0
    assert bk["max_pitch_deg"] > 0.2
    assert bk["hysteresis_loop_area"] > 0.0

    sk = m["skidpad_cornering"]["kpis"]
    assert 4.0 < sk["skidpad_time_s"] < 7.0
    assert 0.60 <= sk["cornering_retention_ratio"] < 1.0
    assert sk["lateral_g"] > 1.2

    drs = m["drs_straight_braking"]["kpis"]
    assert drs["drag_reduction_pct"] > 15.0
    assert 0.05 < drs["recovery_lag_s"] < 0.35

    cb = m["curb_buffeting_fsi"]["kpis"]
    assert cb["tlv_rms_pct"] > 0.1
    assert cb["dynamic_amplification_factor"] >= 1.0
    assert Path(out["files"]["markdown"]).is_file()
    assert Path(out["files"]["html"]).is_file()
    assert Path(out["files"]["json"]).is_file()

    # Standalone Newmark check
    t = np.linspace(0.0, 0.5, 501)
    nw = NewmarkWingFSI(static_200n_deflection_m=0.005)
    resp = nw.solve(t, 200.0 * (1.0 + 0.3 * np.sin(2.0 * np.pi * 20.0 * t)))
    assert resp["peak_wing_droop_mm"] > 5.0


def test_dynamic_cli_and_gui_api(tmp_path: Path) -> None:
    rc = cli.main(
        [
            "dynamic",
            "--maneuver",
            "all",
            "--output",
            str(tmp_path / "cli_dyn"),
            "--json",
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_dyn" / "dynamic_results.json").is_file()

    # Also test Server REST /api/pipeline/dynamic
    server = create_server("127.0.0.1", 0, preset_path="presets/fsae_pipeline.yaml")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = Request(
            f"http://127.0.0.1:{port}/api/pipeline/dynamic",
            data=json.dumps({"maneuver": "all"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["ok"] is True
        dyn = payload["pipeline"]["dynamic"]
        assert set(dyn["maneuvers"]) == {
            "braking_dive",
            "skidpad_cornering",
            "drs_straight_braking",
            "curb_buffeting_fsi",
        }
    finally:
        server.shutdown()
        server.server_close()
