"""Tests verifying CLI & GUI full parity with Phase A/B and Phase R1-R4."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from urllib.request import Request, urlopen

import numpy as np
import pytest
import yaml

from fsae_aero import cli
from fsae_aero.gui.server import create_server
from fsae_aero.workflows.pipeline import EngineeringPipeline


def _sim_coast(t: np.ndarray, v0: float, f0: float, f2: float, m: float, grade: float = 0.0):
    v = np.zeros_like(t)
    v[0] = v0
    for k in range(len(t) - 1):
        dt = float(t[k + 1] - t[k])
        acc = -(f0 + f2 * (v[k] ** 2) + m * 9.80665 * grade) / (1.03 * m)
        v[k + 1] = max(1.0, v[k] + dt * acc)
    return v


def test_cli_blind_probe_and_yaml_schema(tmp_path: Path, capsys):
    rc = cli.main(["blind-probe", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["ok"]
    assert out["data"]["policy"]["scheduler_source"] == "blind_test"
    assert "cpu_triad_gb_s" in out["data"]["profile"]
    assert "recommended_ranks" in out["data"]["scaling_preview"]

    base = yaml.safe_load(Path("presets/fsae_pipeline.yaml").read_text(encoding="utf-8"))
    base["mesh_mode"] = "fr_hp"
    base["residual_interval"] = "auto"
    base["wheels"] = [
        {"name": "fl", "center": [0.4, 0.6, 0.228], "radius": 0.228, "width": 0.185, "mode": "mrf"}
    ]
    base["porous_cores"] = [
        {"name": "rad0", "center": [1.0, 0.25, 0.3], "size": [0.06, 0.3, 0.24], "ags_open_fraction": 0.75}
    ]
    base["fan_disks"] = [
        {"name": "fan0", "center": [1.05, 0.25, 0.3], "r_hub": 0.03, "r_tip": 0.12, "rpm": 3200.0}
    ]
    cfg_path = tmp_path / "r12.yaml"
    cfg_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    loaded = cli.case_config(cfg_path, None)
    assert loaded["residual_interval"] == "auto"
    assert loaded["wheels"][0]["mode"] == "mrf"

    bad = dict(base, porous_cores=[{"name": "rad0", "center": [1.0, 0.2, 0.3], "size": [0.06, 0.3, 0.24], "ags_open_fraction": 1.5}])
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        cli.case_config(bad_path, None)


def test_cli_coastdown_modes_and_delta_report(tmp_path: Path, capsys):
    rho, a_ref, mass = 1.225, 1.10, 270.0
    t = np.linspace(0.0, 12.0, 121)
    v_f = _sim_coast(t, 32.0, 30.0, 0.5 * rho * 0.85, mass, grade=0.005)
    v_r = _sim_coast(t, 32.0, 30.0, 0.5 * rho * 0.85, mass, grade=-0.005)

    csv_p = tmp_path / "run.csv"
    csv_lines = ["t,v"] + [f"{ti:.3f},{vi:.4f}" for ti, vi in zip(t, _sim_coast(t, 32.0, 30.0, 0.5 * rho * 0.85, mass))]
    csv_p.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    rc_csv = cli.main(["coastdown", str(csv_p), "--mass-kg", "270", "--a-ref", "1.10", "--json"])
    res_csv = json.loads(capsys.readouterr().out)
    assert rc_csv == 0 and abs(res_csv["data"]["CDA_m2"] - 0.85) < 0.05

    paired_p = tmp_path / "paired.json"
    paired_p.write_text(
        json.dumps({"params": {"mass_kg": mass, "a_ref": a_ref, "rho_meas": rho}, "forward": {"t": t.tolist(), "v": v_f.tolist()}, "reverse": {"t": t.tolist(), "v": v_r.tolist()}}),
        encoding="utf-8",
    )
    rc_pair = cli.main(["coastdown", str(paired_p), "--paired", "--json"])
    res_pair = json.loads(capsys.readouterr().out)
    assert rc_pair == 0 and abs(res_pair["data"]["estimated_grade_pct"] - 0.5) < 0.1

    ab_p = tmp_path / "ab.json"
    ab_p.write_text(
        json.dumps({"params": {"mass_kg": mass, "a_ref": a_ref, "rho_meas": rho, "c_rr": 0.0}, "baseline": {"t": t.tolist(), "v": v_f.tolist()}, "variant": {"t": t.tolist(), "v": _sim_coast(t, 32.0, 30.0, 0.5 * rho * 0.78, mass, grade=0.005).tolist()}}),
        encoding="utf-8",
    )
    rc_ab = cli.main(["coastdown", str(ab_p), "--ab", "--json"])
    res_ab = json.loads(capsys.readouterr().out)
    assert rc_ab == 0 and res_ab["data"]["delta_CDA_m2"] < 0.0

    vs = np.linspace(12.0, 30.0, 10)
    dfz = 0.5 * rho * 3.0 * (vs**2)
    pots_p = tmp_path / "pots.json"
    pots_p.write_text(
        json.dumps({"v": vs.tolist(), "dx_fl": (0.25 * dfz / 50000.0).tolist(), "dx_fr": (0.25 * dfz / 50000.0).tolist(), "dx_rl": (0.25 * dfz / 50000.0).tolist(), "dx_rr": (0.25 * dfz / 50000.0).tolist(), "k_s_f": 50000.0, "k_s_r": 50000.0, "mr_f": 1.0, "mr_r": 1.0, "mass_sprung": 220.0, "h_cg": 0.27, "wheelbase": 1.55}),
        encoding="utf-8",
    )
    rc_pots = cli.main(["coastdown", str(pots_p), "--pots", "--json"])
    res_pots = json.loads(capsys.readouterr().out)
    assert rc_pots == 0 and abs(res_pots["data"]["CLA_m2"] - 3.0) < 0.02

    nf_base = {"Cd_total": 0.300, "parts": {"fw": {"Cd_p": 0.25, "Cd_f": 0.05, "Cd": 0.30}}, "x_stations": [0.0, 1.0], "Cd_cumulative": [0.15, 0.30]}
    nf_var = {"Cd_total": 0.285, "parts": {"fw": {"Cd_p": 0.235, "Cd_f": 0.05, "Cd": 0.285}}, "x_stations": [0.0, 1.0], "Cd_cumulative": [0.14, 0.285]}
    wake_b = {"Cd_wake": 0.30, "Cd_pt_loss": 0.22, "Cd_maskell_vortex": 0.08}
    wake_v = {"Cd_wake": 0.285, "Cd_pt_loss": 0.21, "Cd_maskell_vortex": 0.075}
    tol = [{"mode": "fw_pitch", "sensitivity_per_unit": -0.012, "std_dev": 0.5, "one_sigma_impact": 0.006}]
    d_in = tmp_path / "delta.json"
    d_in.write_text(json.dumps({"baseline_nf": nf_base, "variant_nf": nf_var, "baseline_wake": wake_b, "variant_wake": wake_v, "tolerance_ranking": tol}), encoding="utf-8")
    rc_d = cli.main(["delta-report", str(d_in), "--output", str(tmp_path / "d_out"), "--json"])
    res_d = json.loads(capsys.readouterr().out)
    assert rc_d == 0 and "wake_delta" in res_d["data"]
    assert "fw_pitch" in (tmp_path / "d_out" / "delta_report.md").read_text(encoding="utf-8")


def test_gui_server_r1_r4_endpoints_and_ui_parity(tmp_path: Path):
    cfg = cli.case_config("presets/fsae_pipeline.yaml", "adjoint")
    pipe = EngineeringPipeline(cfg, output_dir=tmp_path / "pipe")
    snap = pipe.update_param("physics_fsi", "wheel_model", "mrf")
    snap = pipe.update_param("physics_fsi", "ags_opening", 0.6)
    snap = pipe.update_param("solve", "residual_interval", "10")
    assert snap["blind_hardware"]["scheduler_source"] in ("blind_test", "fallback")
    assert snap["cooling_summary"]["ags_open_fraction"] == 0.6

    server = create_server("127.0.0.1", 0, preset_path="presets/fsae_pipeline.yaml")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urlopen(f"{base}/").read().decode("utf-8")
        js = urlopen(f"{base}/static/app.js").read().decode("utf-8")
        assert 'data-post-section="delta"' in html
        assert 'data-post-section="coastdown"' in html
        assert 'data-post-section="energy"' in html
        assert "phys_wheel" in js and "phys_cooling" in js and "sol_hw" in js
        assert "龙卷风" not in js and "龙卷风" not in html

        hw = json.loads(urlopen(f"{base}/api/hardware").read().decode("utf-8"))
        assert hw["ok"] and "device" in hw["hardware"]

        req_d = Request(f"{base}/api/post/delta", data=json.dumps({"variant_scale": 0.92, "sobolev_radius": 0.08}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        rd = json.loads(urlopen(req_d).read().decode("utf-8"))
        assert rd["ok"] and rd["pipeline"]["delta_report"]["delta_counts"] < 0.0
        assert rd["pipeline"]["delta_report"]["sobolev"]["roughness_reduction_pct"] > 0.0

        req_c = Request(
            f"{base}/api/post/coastdown",
            data=json.dumps({"mode": "single", "mass_kg": 270.0, "a_ref": 1.10, "csv_text": "t,v,z\n0,32,0\n1,29.9,0\n2,28.0,0\n3,26.3,0\n4,24.8,0\n5,23.5,0\n6,22.2,0\n7,21.1,0\n"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        rc_http = json.loads(urlopen(req_c).read().decode("utf-8"))
        assert rc_http["ok"] and rc_http["pipeline"]["coastdown"]["metrics"]["CDA_m2"] > 0.0

        req_e = Request(f"{base}/api/post/energy-lts", data=json.dumps({"cycle": "cltc", "cd": 0.25, "e_pack_kwh": 80.0}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        re_http = json.loads(urlopen(req_e).read().decode("utf-8"))
        assert re_http["ok"] and re_http["pipeline"]["energy_lts"]["oem_ev"]["range_km"] > 200.0
        assert re_http["pipeline"]["energy_lts"]["fsae_lts"]["total_points"] > 100.0
    finally:
        server.shutdown()
        server.server_close()
