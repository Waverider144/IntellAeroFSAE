"""Phase 4 tests: Hybrid CLI --mesh-mode (ibm / overset_hybrid), remesh-free sweep, & pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from fsae_aero import cli
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.workflows import optimization, pipeline
from fsae_aero.workflows.hybrid_solver import run_overset_rigid_sweep


def test_cli_solve_ibm_and_overset_hybrid(tmp_path: Path, capsys) -> None:
    """Verify CLI solve works cleanly with --mesh-mode ibm and --mesh-mode overset_hybrid."""
    rc_ibm = cli.main(
        [
            "solve",
            "presets/fsae_pipeline.yaml",
            "--mesh-mode",
            "ibm",
            "--output",
            str(tmp_path / "ibm_out"),
            "--json",
        ]
    )
    out_ibm = json.loads(capsys.readouterr().out)
    assert rc_ibm == 0 and out_ibm["ok"]
    d_ibm = out_ibm["data"]
    assert d_ibm["mesh_mode"] == "ibm"
    assert d_ibm["orphan_cells"] == 0 and d_ibm["n_cells"] > 0
    assert np.isfinite(d_ibm["kpis"]["CL*A"]) and d_ibm["kpis"]["CD*A"] > 0

    rc_hyb = cli.main(
        [
            "solve",
            "presets/fsae_pipeline.yaml",
            "--mesh-mode",
            "overset_hybrid",
            "--output",
            str(tmp_path / "hyb_out"),
            "--json",
        ]
    )
    out_hyb = json.loads(capsys.readouterr().out)
    assert rc_hyb == 0 and out_hyb["ok"]
    d_hyb = out_hyb["data"]
    assert d_hyb["mesh_mode"] == "overset_hybrid"
    assert d_hyb["orphan_cells"] == 0 and d_hyb["min_jacobian"] > 0.0
    assert Path(d_hyb["files"]["hybrid_bl_vtu"]).is_file()


def test_remesh_free_overset_rigid_sweep_and_pipeline_param(tmp_path: Path) -> None:
    """Verify remesh-free pitch/clearance sweep and EngineeringPipeline mesh_mode toggle."""
    cfg = cli.case_config("presets/fsae_pipeline.yaml", "off")
    cfg["steps"] = 25
    plan = BudgetManager("auto").plan(n_cells=64, level=3, p=1)
    raw_w = optimization.dirty_wing(0.5)
    surf = ingest.from_triangles(raw_w.triangles, raw_w.tags, units="m", ride_height=0.030, orient=False)

    sw = run_overset_rigid_sweep(
        surf, cfg, plan, pitch_degs=(-2.0, 2.0), dz_mm=(0.0, 5.0)
    )
    assert sw["remesh_free"] is True
    assert sw["background_rebuilds"] == 1 and sw["bl_rebuilds"] == 1
    assert sw["n_poses"] == 4
    assert all(r["orphan_cells"] == 0 and np.isfinite(r["CL*A"]) for r in sw["sweep"])

    # Verify EngineeringPipeline exposes mesh_mode on cutcell_mesh and runs cleanly
    pipe = pipeline.EngineeringPipeline(cfg, output_dir=tmp_path / "pipe_hyb")
    props = pipe.node_properties()["cutcell_mesh"]
    assert any(p["key"] == "mesh_mode" for p in props)
    pipe.update_param("cutcell_mesh", "mesh_mode", "ibm")
    snap = pipe.run(from_stage="import_cad", to_stage="solve")
    by_id = {s["stage_id"]: s for s in snap["stages"]}
    assert by_id["cutcell_mesh"]["summary"]["mesh_mode"] == "ibm"
    assert by_id["solve"]["status"] == "converged"
