"""Comprehensive unit and E2E tests for Phase 1-3 OEM & FSAE post-processing suite."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
from urllib.request import Request, urlopen

import numpy as np
from scipy.io import loadmat

from fsae_aero import cli, post
from fsae_aero.gui.server import create_server


def test_phase1_vd_bridge_and_traditional_cfd(tmp_path: Path) -> None:
    table = post.build_aeromap_table({"CL*A": -3.10, "CD*A": 1.18, "%Front": 46.5}, wheelbase=1.55)
    sens = post.compute_vd_sensitivities(table)
    assert math.isclose(sens["CLA_f"] + sens["CLA_r"], sens["CLA_total"], rel_tol=1e-4, abs_tol=1e-4)
    assert 0.0 < sens["x_CoP_m"] < 1.55
    assert sens["Cn_beta_per_deg"] > 0.0

    cool = post.compute_cooling_pareto(
        mdot_kg_s=0.45, cda_open=1.24, cda_blanked=1.18, v_face_normal=np.full(10, 6.0)
    )
    assert math.isclose(cool["delta_CDA_cool"], 0.06, abs_tol=1e-6)
    assert math.isclose(cool["uniformity_gamma_u"], 1.0, abs_tol=1e-6)

    bundle = post.export_vd_bundle(table, tmp_path / "vd")
    assert Path(bundle["carmaker"]).read_text().startswith("#INFOFILE1.1")
    assert "[FRONT_DOWNFORCE]" in Path(bundle["vigrade"]).read_text()
    assert "[CX_MAP]" in Path(bundle["adams"]).read_text()
    mat = loadmat(bundle["simulink_mat"])
    assert "CLA_f" in mat and "CDA" in mat

    # Cumulative X force conservation check
    rng = np.random.default_rng(11)
    xc = rng.uniform(-0.5, 1.5, (100, 3))
    f = rng.normal(0.0, 2.0, (100, 3))
    f[:, 0] = np.abs(f[:, 0]) + 0.5
    q = 500.0
    cum = post.cumulative_force_development(xc, f, q_inf=q, n_bins=25)
    assert math.isclose(cum["total_CDA"], float(f[:, 0].sum() / q), rel_tol=1e-5)

    yp = post.yplus_quality_report(np.array([0.5, 12.0, 60.0, 350.0]), np.ones(4))
    assert math.isclose(
        yp["pct_viscous_sublayer_lt_1"]
        + yp["pct_buffer_1_to_30"]
        + yp["pct_log_law_30_to_300"]
        + yp["pct_gt_300"],
        100.0,
        abs_tol=0.1,
    )


def test_phase2_liutex_analytical_onorato_and_exergy() -> None:
    # Cell 0: pure shear u = 10*y -> eigenvalues 0, so Liutex MUST be 0 (zero shear contamination)
    # Cell 1: solid-body vortex (u=-5*y, v=5*x) -> omega_z = 10, exact Liutex = 10.0, Omega_R ~ 1.0
    grad = np.zeros((2, 3, 3), dtype=float)
    grad[0, 0, 1] = 10.0
    grad[1, 0, 1] = -5.0
    grad[1, 1, 0] = 5.0
    vx = post.identify_vortices(grad)
    assert vx["liutex_mag"][0] == 0.0 and vx["omega_r"][0] < 1e-6
    assert math.isclose(float(vx["liutex_mag"][1]), 10.0, rel_tol=1e-6)
    assert vx["omega_r"][1] > 0.99
    assert math.isclose(float(abs(vx["liutex_vec"][1, 2])), 10.0, rel_tol=1e-6)

    # Onorato incompressible wake drag breakdown (cyclostrophic vortex core + axial deficit)
    y = np.linspace(-1.0, 1.0, 21)
    z = np.linspace(0.0, 1.0, 11)
    yy, zz = np.meshgrid(y, z, indexing="ij")
    r2 = yy**2 + (zz - 0.5) ** 2
    u = 30.0 * (1.0 - 0.25 * np.exp(-r2 / 0.12))
    v = -14.0 * (zz - 0.5) * np.exp(-r2 / 0.15)
    w = 14.0 * yy * np.exp(-r2 / 0.15)
    p = -0.5 * 1.225 * (v**2 + w**2)
    decomp = post.onorato_wake_decomposition(y, z, u, v, w, p, rho=1.225, u_inf=30.0)
    assert decomp["D_profile_N"] > 0.0
    assert decomp["D_induced_N"] > 0.0
    assert math.isclose(decomp["D_total_wake_N"], decomp["D_profile_N"] + decomp["D_induced_N"], abs_tol=1e-3)

    ex = post.volumetric_exergy_destruction(grad, np.array([0.1, 0.1]), mu=1.8e-5, mu_t=0.01, u_inf=30.0)
    assert ex["total_exergy_W"] > 0.0 and ex["equivalent_drag_N"] > 0.0


def test_phase3_pod_exact_dmd_psd_curle() -> None:
    dt = 0.002
    n_t = 256
    t = np.arange(n_t) * dt
    phi1 = np.sin(np.linspace(0, np.pi, 32))
    phi2 = np.cos(np.linspace(0, np.pi, 32))
    f1, f2 = 12.0, 27.0
    X = np.outer(phi1, 2.0 * np.sin(2.0 * np.pi * f1 * t)) + np.outer(phi2, 1.0 * np.cos(2.0 * np.pi * f2 * t))

    pod = post.snapshot_pod(X, n_modes=4)
    assert math.isclose(sum(pod["energy_ratio"]), 1.0, rel_tol=1e-5)

    dmd = post.exact_dmd(X, dt=dt, rank=4)
    top_freqs = sorted(f for f in dmd["frequencies_hz"] if f > 1.0)[:2]
    assert math.isclose(top_freqs[0], f1, abs_tol=1e-2)
    assert math.isclose(top_freqs[1], f2, abs_tol=1e-2)

    p_sig = 25.0 * np.sin(2.0 * np.pi * 25.0 * t)
    psd = post.surface_pressure_psd(p_sig, fs=1.0 / dt)
    assert abs(psd["peak_freq_hz"] - 25.0) <= 5.0

    p_hist = np.vstack([15.0 * np.sin(2.0 * np.pi * 20.0 * t), 5.0 * np.cos(2.0 * np.pi * 20.0 * t)])
    curle = post.curle_acoustic_power(p_hist, dt=dt)
    assert curle["I_curle_W_m2"][0] > curle["I_curle_W_m2"][1]
    assert curle["peak_Lw_db"] > 0.0


def test_post_cli_and_gui_endpoint_e2e(tmp_path: Path, capsys) -> None:
    rc = cli.main(["post", "--output", str(tmp_path / "cli_post"), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0 and payload["ok"]
    data = payload["data"]
    assert "vd_bridge" in data and "advanced_vortex" in data and "modal_acoustics" in data
    assert Path(data["files"]["carmaker"]).is_file()
    assert Path(data["files"]["simulink_mat"]).is_file()
    assert Path(data["files"]["vortex_vtu"]).is_file()

    # Filtered CLI modes: VD CarMaker-only and Vortex-only
    rc_vd = cli.main(
        [
            "post",
            "--post-mode",
            "vd",
            "--vd-format",
            "carmaker",
            "--output",
            str(tmp_path / "cli_vd_car"),
            "--json",
        ]
    )
    vd_out = json.loads(capsys.readouterr().out)
    assert rc_vd == 0 and vd_out["ok"]
    vd_data = vd_out["data"]
    assert vd_data["post_mode"] == "vd" and vd_data["vd_format"] == "carmaker"
    assert "vd_bridge" in vd_data
    assert "advanced_vortex" not in vd_data and "trad_post" not in vd_data
    assert Path(vd_data["files"]["carmaker"]).is_file()
    assert Path(vd_data["files"]["json"]).is_file()
    assert "simulink_mat" not in vd_data["files"] and "vortex_vtu" not in vd_data["files"]

    rc_vx = cli.main(
        [
            "post",
            "--post-mode",
            "vortex",
            "--output",
            str(tmp_path / "cli_vortex"),
            "--json",
        ]
    )
    vx_out = json.loads(capsys.readouterr().out)
    assert rc_vx == 0 and vx_out["ok"]
    vx_data = vx_out["data"]
    assert vx_data["post_mode"] == "vortex"
    assert "advanced_vortex" in vx_data and "wake_drag_exergy" in vx_data
    assert "vd_bridge" not in vx_data and "modal_acoustics" not in vx_data
    assert Path(vx_data["files"]["vortex_vtu"]).is_file()

    server = create_server("127.0.0.1", 0, preset_path="presets/fsae_pipeline.yaml")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = Request(
            f"http://127.0.0.1:{port}/api/pipeline/post",
            data=json.dumps({"post_mode": "all", "vd_format": "all"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=45) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        assert out["ok"] is True
        pp = out["pipeline"]["postprocessing"]
        assert "wake_drag_exergy" in pp and "trad_post" in pp
    finally:
        server.shutdown()
        server.server_close()
