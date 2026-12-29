"""Tests for 7-stage engineering pipeline, CFD/Opt showcase catalog, and Studio GUI server."""

from __future__ import annotations

import json
import threading
from urllib.request import Request, urlopen

import numpy as np

from fsae_aero import cli
from fsae_aero.gui.server import create_server
from fsae_aero.workflows import pipeline, showcase


def test_showcase_catalog_has_pure_cfd_and_optimization_cases():
    catalog = showcase.load_showcase_catalog()
    categories = {c["category"] for c in catalog}
    assert categories == {"pure_cfd", "optimization"}
    assert len(catalog) == 7
    assert any(c["id"] == "opt_3d_fsae_front_wing_e2e" and c["visibility"] == "tutorial" for c in catalog)
    assert any(c["id"] == "opt_3d_dirty_wing_fsiad" and c["visibility"] == "ci" for c in catalog)
    tutorials_only = showcase.load_showcase_catalog(include_ci=False)
    assert all(c["visibility"] == "tutorial" for c in tutorials_only)
    fw_case = showcase.load_showcase_case("opt_3d_fsae_front_wing_e2e")
    assert 2000 <= fw_case["mesh"]["n_triangles"] <= 4000
    for item in catalog:
        case = showcase.load_showcase_case(item["id"])
        mesh = case["mesh"]
        verts = np.asarray(mesh["vertices"])
        tris = np.asarray(mesh["triangles"])
        assert verts.ndim == 2 and verts.shape[1] == 3 and np.isfinite(verts).all()
        assert tris.ndim == 2 and tris.shape[1] == 3 and tris.min() >= 0
        assert len(mesh["fields"]) >= 1
        assert len(case["kpis"]) >= 4


def test_engineering_pipeline_7_stages_and_dirty_propagation(tmp_path):
    cfg = cli.case_config("presets/fsae_pipeline.yaml", "off")
    pipe = pipeline.EngineeringPipeline(cfg, output_dir=tmp_path / "pipe_off")
    snap = pipe.run()
    assert len(snap["stages"]) == 7
    assert all(s["status"] == "converged" for s in snap["stages"])
    assert snap["stages"][5]["summary"]["skipped_diff_off"] is True
    assert (tmp_path / "pipe_off" / "report" / "report.md").is_file()

    # Upstream edit must mark cutcell_mesh and all downstream stages out_of_date.
    edited = pipe.update_param("cutcell_mesh", "level", 3)
    by_id = {s["stage_id"]: s["status"] for s in edited["stages"]}
    assert by_id["import_cad"] == "converged"
    for downstream in (
        "cutcell_mesh",
        "physics_fsi",
        "solve",
        "aeromap_tolerance",
        "fsi_ad_optimize",
        "report",
    ):
        assert by_id[downstream] == "out_of_date"


def test_cli_pipeline_with_adjoint_and_gui_server(tmp_path, capsys):
    rc = cli.main(
        [
            "pipeline",
            "presets/fsae_pipeline.yaml",
            "--diff",
            "adjoint",
            "--to-stage",
            "report",
            "--output",
            str(tmp_path / "cli_pipe"),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0 and payload["ok"]
    by_id = {s["stage_id"]: s["status"] for s in payload["data"]["stages"]}
    assert all(status == "converged" for status in by_id.values())

    server = create_server("127.0.0.1", 0, preset_path="presets/fsae_pipeline.yaml")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urlopen(f"{base}/").read().decode("utf-8")
        assert "IntellAero-FSAE Studio" in html
        assert "btnLangToggle" in html and "btnThemeToggle" in html
        assert "切割体网格" in html and "标量场" in html
        assert 'id="solverPage"' in html and 'id="postStudioPage"' in html
        assert 'id="btnOpenPostPage"' in html and 'id="btnBackToSolver"' in html
        assert 'data-menu="tutorials"' in html
        assert 'data-open-tab="post"' not in html
        css = urlopen(f"{base}/static/style.css").read().decode("utf-8")
        assert "body.chrome-dark" in css and "--plot-bg" in css and ".post-page" in css
        js = urlopen(f"{base}/static/app.js").read().decode("utf-8")
        assert "I18N" in js and "applyTheme" in js and "标量场景" in js
        assert "switchPage" in js and "renderPostStudioPage" in js
        assert 'activeCaseId: "live_pipeline"' in js and 'c.visibility !== "ci"' in js
        assert 'id: "post"' not in js

        cat = json.loads(urlopen(f"{base}/api/catalog").read().decode("utf-8"))
        assert cat["ok"] and len(cat["cases"]) == 7

        case = json.loads(
            urlopen(f"{base}/api/case/pure_3d_drivaer_fastback").read().decode("utf-8")
        )
        assert case["ok"] and case["case"]["mesh"]["n_triangles"] > 0

        req = Request(
            f"{base}/api/pipeline/param",
            data=json.dumps({"stage_id": "physics_fsi", "key": "speed", "value": 28.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        upd = json.loads(urlopen(req).read().decode("utf-8"))
        assert upd["ok"]

        req_run = Request(
            f"{base}/api/pipeline/run",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        ran = json.loads(urlopen(req_run, timeout=60).read().decode("utf-8"))
        assert ran["ok"]
        assert all(s["status"] == "converged" for s in ran["pipeline"]["stages"])
        assert ran["pipeline"]["tolerance"]["tornado"][0]["cla_1sigma_pct"] > 0
        assert len(ran["pipeline"]["residual_history"]) >= 1
        assert len(ran["pipeline"]["design_table"]) >= 1

        req_clr = Request(
            f"{base}/api/pipeline/clear",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        clr = json.loads(urlopen(req_clr, timeout=15).read().decode("utf-8"))
        assert clr["ok"] and clr["pipeline"]["residual_history"] == []

        req_init = Request(
            f"{base}/api/pipeline/init",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        inited = json.loads(urlopen(req_init, timeout=30).read().decode("utf-8"))
        assert inited["ok"]
        inited_st = {s["stage_id"]: s["status"] for s in inited["pipeline"]["stages"]}
        assert inited_st["physics_fsi"] == "converged" and inited_st["solve"] == "idle"
    finally:
        server.shutdown()
        server.server_close()
