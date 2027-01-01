"""Phase P2 tests: Adjoint variable screening, constrained Matern-5/2 EGO & Class-A G1 delivery."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from fsae_aero.config_schema import case_config
from fsae_aero.geometry import ingest
from fsae_aero.optim import AdjointVariableScreener, ConstrainedKrigingEGO
from fsae_aero.workflows.cad_optimize import optimize_cad_component
from fsae_aero.workflows.pipeline import EngineeringPipeline


def _loft_rings(rings):
    tris = []
    for r0, r1 in zip(rings[:-1], rings[1:]):
        n = len(r0)
        for i in range(n):
            j = (i + 1) % n
            tris.append([r0[i], r0[j], r1[j]])
            tris.append([r0[i], r1[j], r1[i]])
    return np.asarray(tris, dtype=np.float64)


def _wing_with_frozen_hub_surface():
    span = 0.50
    chord = 0.24
    thick = 0.045
    z0 = 0.06
    ys = np.linspace(-span / 2.0, span / 2.0, 7)
    rings = [
        [[0.0, y, z0], [chord, y, z0], [chord, y, z0 + thick], [0.0, y, z0 + thick]]
        for y in ys
    ]
    tris = _loft_rings(rings)
    tags = ["body_frozen" if float(tri[:, 1].mean()) < -0.10 else "front_wing" for tri in tris]
    return ingest.from_triangles(tris, tags, units="m", ride_height=None, orient=False)


def test_p2_adjoint_screener_and_constrained_matern52_ego() -> None:
    screener = AdjointVariableScreener(min_rel_contribution=0.05, max_active=2)
    grad = np.array([0.001, -2.5, 0.002, 1.8, -0.0005], dtype=np.float64)
    bounds = [(-1.0, 1.0)] * 5
    rep = screener.screen(grad, bounds)
    assert rep.active_indices == [1, 3]
    assert set(rep.pruned_indices) == {0, 2, 4}
    assert rep.cumulative_captured > 0.99

    # Constrained EGO: minimize (x0 - 0.5)^2 + (x1 - 0.5)^2 subject to margin = x0 + x1 - 1.2 >= 0
    # Constrained minimum lies at x = (0.6, 0.6), f = 0.02
    def _eval(x: np.ndarray):
        f = float((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2)
        margin = float(x[0] + x[1] - 1.2)
        return f, {"sum_ge_1.2": margin}

    ego = ConstrainedKrigingEGO([(0.0, 1.0), (0.0, 1.0)], n_init=6, seed=7)
    res = ego.optimize(_eval, max_evals=14)
    assert res.feasible
    assert res.best_constraints["sum_ge_1.2"] >= 0.0
    assert res.best_f < 0.06  # unconstrained min is infeasible; true constrained opt is 0.02
    assert res.n_evals == 14


def test_p2_sensitivity_map_only_class_a_and_adjoint_ego_cad(tmp_path: Path) -> None:
    surf = _wing_with_frozen_hub_surface()
    cfg = {
        "speed": 2.0,
        "rho": 1.225,
        "mu": 1.8e-5,
        "nu": 0.02,
        "ref_area": 0.12,
        "fsi": {"level": 1, "zeta": 8.0, "fr_nu": 0.05},
        "differentiation": {"enabled": True, "mode": "adjoint"},
    }
    plan = {"p": 2, "level": 1, "precision": "float64", "device": "cpu"}

    # 1. sensitivity_map_only for Class-A styling handoff
    out_sens = optimize_cad_component(
        surf,
        cfg,
        plan,
        mode="ffd",
        ffd_shape=(2, 2, 2),
        maxiter=1,
        opt_strategy="sensitivity_map_only",
        frozen_tags=("body_frozen",),
        output_dir=tmp_path / "sens_only",
    )
    assert np.allclose(out_sens["displacement_m"], 0.0)
    assert np.all(np.isfinite(out_sens["sobolev_sensitivity_m"]))
    vtu_text = Path(out_sens["summary"]["files"]["vtu"]).read_text(encoding="utf-8")
    assert "Sobolev Sensitivity (Class-A)" in vtu_text

    # 2. Hybrid adjoint_ego path
    out_ego = optimize_cad_component(
        surf,
        cfg,
        plan,
        mode="ffd",
        ffd_shape=(2, 2, 2),
        maxiter=2,
        opt_strategy="adjoint_ego",
        output_dir=tmp_path / "adj_ego",
    )
    assert out_ego["summary"]["opt_strategy"] == "adjoint_ego"
    assert out_ego["summary"]["screening_report"] is not None
    assert out_ego["summary"]["ego_evals"] >= 6


def test_p2_pipeline_exposes_opt_recipe_strategy_wad(tmp_path: Path) -> None:
    cfg = case_config("presets/fsae_pipeline.yaml", "adjoint")
    pipe = EngineeringPipeline(cfg, backend="native_cpu", output_dir=tmp_path / "pipe_p2")
    props = pipe.node_properties()["fsi_ad_optimize"]
    keys = {p["key"] for p in props}
    assert {"opt_recipe", "opt_strategy", "wad_mode", "max_step_mm"} <= keys

    pipe.update_param("fsi_ad_optimize", "opt_recipe", "oem_drag")
    pipe.update_param("fsi_ad_optimize", "opt_strategy", "adjoint_ego")
    pipe.update_param("fsi_ad_optimize", "wad_mode", "sae_j1252_6pt")
    pipe.update_param("fsi_ad_optimize", "max_step_mm", 3.5)
    snap = pipe.snapshot()
    m = {p["key"]: p["value"] for p in snap["properties"]["fsi_ad_optimize"]}
    assert m["opt_recipe"] == "oem_drag"
    assert m["opt_strategy"] == "adjoint_ego"
    assert m["wad_mode"] == "sae_j1252_6pt"
    assert float(m["max_step_mm"]) == 3.5
