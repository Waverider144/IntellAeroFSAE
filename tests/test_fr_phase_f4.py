"""Phase F4 tests: high-order FR post-processing, hybrid/pipeline workflows, CLI & MPI FR integration."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from fsae_aero import cli
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.physics import HPACFRConfig, HPAdaptiveACFRSolver
from fsae_aero.post import adv_vortex, run_postprocessing_suite
from fsae_aero.workflows.hybrid_solver import run_hybrid_cfd
from fsae_aero.workflows.pipeline import EngineeringPipeline


def _wing_box_surface() -> ingest.Surface:
    v = np.array(
        [
            [0.32, -0.20, 0.18],
            [0.62, -0.20, 0.22],
            [0.62, 0.20, 0.22],
            [0.32, 0.20, 0.18],
            [0.32, -0.20, 0.25],
            [0.62, -0.20, 0.29],
            [0.62, 0.20, 0.29],
            [0.32, 0.20, 0.25],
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
        ],
        dtype=int,
    )
    return ingest.from_triangles(v[idx], "wing_box")


def test_fr_postprocessing_exact_polynomial_grad_and_suite(tmp_path: Path):
    """Verify exact p=2 FR velocity gradients (< 1e-12) and full Phase 1-3 FR post-processing suite."""
    def _swirl_poly2(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        p = 0.2 * x - 0.1 * z
        u = 2.0 * x * x - 0.5 * y * z + 1.2
        v = 1.5 * y * y + 0.8 * x * z - 0.4
        w = 0.7 * z * z - 1.1 * x * y + 0.3
        return np.stack((p, u, v, w), axis=0)

    def _exact_grad(c: np.ndarray) -> np.ndarray:
        x, y, z = c[:, 0], c[:, 1], c[:, 2]
        g = np.zeros((len(c), 3, 3), dtype=np.float64)
        g[:, 0, 0] = 4.0 * x
        g[:, 0, 1] = -0.5 * z
        g[:, 0, 2] = -0.5 * y
        g[:, 1, 0] = 0.8 * z
        g[:, 1, 1] = 3.0 * y
        g[:, 1, 2] = 0.8 * x
        g[:, 2, 0] = -1.1 * y
        g[:, 2, 1] = -1.1 * x
        g[:, 2, 2] = 1.4 * z
        return g

    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=3,
        init_level=1,
        max_level=2,
        nu=0.02,
        u_ref=1.5,
        bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
        inlet_vel=(1.5, 0.0, 0.0),
    )
    fr_oct = HPAdaptiveACFRSolver(cfg, mode="octree")
    fr_oct.set_initial_condition(_swirl_poly2)
    centers, grad_u, vols, _ = adv_vortex.compute_fr_velocity_gradient(fr_oct)
    err_oct = float(np.max(np.abs(grad_u - _exact_grad(centers))))
    assert err_oct < 1e-12, f"Octree FR grad mismatch: {err_oct:.3e}"
    assert np.allclose(vols.sum(), 1.0, rtol=1e-13)

    fr_hex = HPAdaptiveACFRSolver(cfg, mode="curved_hex")
    fr_hex.set_initial_condition(_swirl_poly2)
    c_h, g_h, v_h, _ = adv_vortex.compute_fr_velocity_gradient(fr_hex)
    err_hex = float(np.max(np.abs(g_h - _exact_grad(c_h))))
    assert err_hex < 1e-12, f"CurvedHex FR grad mismatch: {err_hex:.3e}"
    assert np.allclose(v_h.sum(), 1.0, rtol=1e-13)

    surf = _wing_box_surface()
    out_dir = tmp_path / "fr_post"
    suite = run_postprocessing_suite(
        fr_oct,
        surface=surf,
        kpis={"CL*A": -0.45, "CD*A": 0.12, "%Front": 48.0},
        output_dir=out_dir,
        post_mode="all",
        vd_format="all",
    )
    assert suite["solver_kind"] == "fr"
    assert "vd_bridge" in suite
    assert "trad_post" in suite and "surface_cp_stats" in suite["trad_post"]
    assert "advanced_vortex" in suite
    assert "wake_drag_exergy" in suite
    assert "modal_acoustics" in suite
    assert Path(suite["files"]["vortex_vtu"]).is_file()
    assert Path(suite["files"]["summary_json"]).is_file()


def test_hybrid_cfd_fr_hp_and_fr_overset(tmp_path: Path):
    """Verify run_hybrid_cfd supports fr_hp and fr_overset modes cleanly with p >= 2."""
    surf = _wing_box_surface()
    cfg = {
        "speed": 20.0,
        "rho": 1.225,
        "nu": 0.05,
        "steps": 6,
        "fr_order": 2,
        "fr_init_level": 1,
        "fsi": {"level": 2},
    }
    plan = BudgetManager("cpu").plan_fr(n_cells=64, p=2, steps=6)
    assert plan["p"] == 2

    res_hp = run_hybrid_cfd(surf, cfg, plan, mesh_mode="fr_hp", output_dir=tmp_path / "hp")
    assert res_hp["mesh_mode"] == "fr_hp"
    assert res_hp["p_order"] == 2
    assert res_hp["orphan_cells"] == 0
    assert res_hp["total_dofs"] > 0
    assert res_hp["solver"] is not None

    res_ov = run_hybrid_cfd(surf, cfg, plan, mesh_mode="fr_overset", output_dir=tmp_path / "ov")
    assert res_ov["mesh_mode"] == "fr_overset"
    assert res_ov["p_order"] == 2
    assert res_ov["orphan_cells"] == 0
    assert res_ov["total_dofs"] > 0


def test_pipeline_and_cli_fr_hp_end_to_end(tmp_path: Path, monkeypatch):
    """Verify EngineeringPipeline and CLI (serial + mpirun -np 2) with mesh_mode='fr_hp' and fr_order=2."""
    cfg = cli.case_config("presets/fsae_pipeline.yaml", None)
    cfg["steps"] = 4
    cfg["mesh_mode"] = "fr_hp"
    cfg["fr_order"] = 2
    cfg["fr_init_level"] = 1
    cfg["fsi"]["level"] = 2

    pipe = EngineeringPipeline(cfg, backend="native_cpu", output_dir=tmp_path / "pipe")
    snap = pipe.run(from_stage="import_cad", to_stage="solve")
    stages_map = {s["stage_id"]: s for s in snap["stages"]}
    assert stages_map["cutcell_mesh"]["status"] == "converged"
    assert stages_map["cutcell_mesh"]["summary"]["p_order"] == 2
    assert stages_map["solve"]["summary"]["mesh_mode"] == "fr_hp"

    snap_post = pipe.run_postprocessing(post_mode="vortex")
    assert snap_post["postprocessing"]["solver_kind"] == "fr"
    props = pipe.node_properties()
    assert "fr_hp" in props["cutcell_mesh"][0]["options"]
    assert props["cutcell_mesh"][1]["key"] == "fr_order"

    # Serial CLI invocation
    stl_path = tmp_path / "wing.stl"
    from fsae_aero.geometry.components import write_stl

    surf = _wing_box_surface()
    verts, ids = np.unique(surf.triangles.reshape(-1, 3), axis=0, return_inverse=True)
    write_stl(stl_path, verts, ids.reshape(-1, 3))

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    rc = cli.main(
        [
            "solve",
            "presets/fsae_pipeline.yaml",
            "--cad",
            str(stl_path),
            "--mesh-mode",
            "fr_hp",
            "--fr-order",
            "2",
            "--diff",
            "off",
            "--json",
        ]
    )
    assert rc == 0

    mpirun = shutil.which("mpirun")
    assert mpirun is not None
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            mpirun,
            "-np",
            "2",
            sys.executable,
            "-m",
            "fsae_aero.cli",
            "solve",
            "presets/fsae_pipeline.yaml",
            "--cad",
            str(stl_path),
            "--mesh-mode",
            "fr_hp",
            "--fr-order",
            "2",
            "--mpi",
            "--diff",
            "off",
            "--json",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["data"]["mesh_mode"] == "fr_hp"
    assert payload["data"]["p_order"] == 2
    assert payload["data"]["mpi_size"] == 2
