import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from fsae_aero import compat
from fsae_aero.budget import BudgetExceededError, BudgetManager
from fsae_aero.cli import main, case_config
from fsae_aero.physics.cutcell_ac_solver import SectionSolver, ZeroOverheadADSwitch
from fsae_aero.physics.kernels import evaluate

SCREEN = Path("presets/fsae_screen.yaml")


def command(capsys, *args, ok=True):
    status = main([*args, "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] == ok and status == report["exit_code"] == (
        0 if ok else 2
    ), report
    assert (
        report["elapsed_ms"] > 0 and report["schema_version"] and "warnings" in report
    )
    return report["data"] if ok else report["errors"][0]


def test_doctor(capsys):
    data = command(capsys, "doctor", "--profile", "t4")
    assert data["compat"]["probe"]["ac_v3"] and data["compat"]["fsae_ext"]["loaded"]
    assert data["compat"]["intellfoam_version"]
    assert data["budget"]["precision"] == "mixed"


@pytest.mark.parametrize(
    "name",
    [
        "Tesla T4",
        "RTX 3060",
        "RTX 4060",
        {"name": "low fp64", "fp64_to_fp32_ratio": 0.125},
    ],
)
def test_policy(name):
    manager = BudgetManager(name, total_vram_mib=100)
    assert manager.policy["extension_precision"] == "f32"
    assert manager.policy["vram_budget_mib"] == 80
    with pytest.raises(BudgetExceededError, match="VRAM"):
        manager.plan(p=4, level=1)
    plan = manager.plan(p=4, level=1, auto_downgrade=True)
    assert (
        plan["downgraded"] and plan["level"] == 0 and plan["estimated_vram_mib"] <= 80
    )


def test_limits(capsys, tmp_path):
    cfg = yaml.safe_load(SCREEN.read_text())
    path = tmp_path / "case.yaml"
    for key, value, reason in (
        ("p", 0, "ValueError"),
        ("level", 10, "BudgetExceededError"),
        ("dofs", 10**11, "BudgetExceededError"),
    ):
        path.write_text(yaml.safe_dump({**cfg, "mesh": {**cfg["mesh"], key: value}}))
        error = command(capsys, "check", str(path), "--profile", "t4", ok=False)
        assert error["code"] == reason
        if reason == "BudgetExceededError":
            assert "80%" in error["message"]
    for flag in ("--max-wall-sec", "--ram-budget-mib"):
        assert (
            command(capsys, "check", flag, "0.01", ok=False)["code"]
            == "BudgetExceededError"
        )
    path.write_text("speed: .nan")
    command(capsys, "check", str(path), ok=False)


def test_presets_and_mesh(capsys):
    for path in Path("presets").glob("*.yaml"):
        assert not command(capsys, "check", str(path))["differentiation"]["enabled"]
    mesh = command(capsys, "prep")["mesh"]
    assert (
        mesh["wing_faces"] == 50
        and mesh["radiator_cells"] == 32
        and mesh["min_jacobian"] > 0
    )


def test_wing(capsys):
    result = command(capsys, "solve", "--diff", "off")
    assert result["backend"] == "CPU-C11-FR-AC-v3"
    k = result["kpis"]
    assert k["CL*A"] < 0 < k["CD*A"] and 0 < k["%Front"] < 100 and k["mdot_rad"] > 0
    assert len(k["component_forces"]) == 4 and k["y+"]["mean"] > 0


def test_sources_and_ground():
    cfg = case_config(SCREEN, None)
    solver = SectionSolver(cfg, BudgetManager().plan(), "native_cpu")
    U = np.zeros((solver.g.n_elem, 4, 2, 2, 2))
    U[:, 1] = cfg["speed"]
    rhs = solver.rhs(U)
    assert rhs[solver.box, 1].mean() < 0
    assert solver.ac.wall_vel[0] == cfg["ground_speed"]
    cfg["wheel_omega"] = 12.0
    assert np.max(abs(solver.rhs(U)[solver.wheel] - rhs[solver.wheel])) > 1


def test_ad_bypass(monkeypatch):
    calls = []

    def forward():
        calls.append("forward")

    def adjoint(run):
        calls.extend(["allocate", "checkpoint"])
        run()

    off = ZeroOverheadADSwitch(compat.DifferentiationConfig())
    on = ZeroOverheadADSwitch(compat.DifferentiationConfig(True, "adjoint"))
    off.run(forward, adjoint, True)
    on.run(forward, adjoint, False)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(is_grad_enabled=lambda: False)
    )
    on.run(forward, adjoint)
    assert calls == ["forward"] * 3
    monkeypatch.delitem(sys.modules, "torch")
    on.run(forward, adjoint)
    assert calls[3:] == ["allocate", "checkpoint", "forward"]


def test_no_grad():
    torch = pytest.importorskip("torch")
    switch = ZeroOverheadADSwitch(compat.DifferentiationConfig(True, "adjoint"))
    with torch.no_grad():
        assert switch.run(lambda: 42, None) == 42


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_darcy(precision):
    rows = np.random.default_rng(7).uniform(-3, 3, (4097, 9))
    u = rows[:, :3]
    rows[:, 3:] = np.abs(rows[:, 3:])
    expected = (
        -1.8e-5 * rows[:, 3:6] * u
        - 0.6 * rows[:, 6:] * np.linalg.norm(u, axis=1, keepdims=True) * u
    )
    np.testing.assert_allclose(
        evaluate("sink", rows, 1.2, 1.8e-5, precision=precision),
        expected,
        rtol=4e-7 if precision == "f32" else 1e-14,
    )


@pytest.mark.parametrize("mode,law", list(enumerate(("spalding", "reichardt"))))
def test_wall(mode, law):
    speed = np.array([0.0, 0.001, 1.0, 5.0, 25.0])
    rows = np.column_stack([0.6 * speed, 0.8 * speed, 0 * speed, np.full(5, 0.01)])
    ut, yp, *_ = compat.wall_function(speed, 0.01, 1.5e-5, law=law)
    expected = np.column_stack([-(1.2 * ut**2)[:, None] * [0.6, 0.8, 0], yp])
    np.testing.assert_allclose(
        evaluate("wall", rows, 1.2, 1.8e-5, mode=mode), expected, rtol=1e-12
    )


def test_downgrade_host_and_time():
    host = BudgetManager("cpu", ram_budget_mib=25)
    assert host.plan(p=2, auto_downgrade=True)["p"] == 1
    assert BudgetManager("cpu").plan(p=2, max_wall_sec=1, auto_downgrade=True)["p"] == 1


def test_forward_pass_count(tmp_path, capsys, monkeypatch):
    cfg = yaml.safe_load(SCREEN.read_text())
    cfg.update(differentiation=dict(enabled=True, mode="adjoint"), steps=2)
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(cfg))
    calls = []
    original = SectionSolver.rhs

    def count(solver, U):
        calls.append(1)
        return original(solver, U)

    monkeypatch.setattr(SectionSolver, "rhs", count)
    result = command(capsys, "solve", str(path), "--diff", "off")
    assert not result["differentiation"]["enabled"]
    assert len(calls) == 4 * cfg["steps"]
    solver = SectionSolver(cfg, BudgetManager().plan(), "native_cpu")
    solver.solve(
        compute_grad=False, adjoint=lambda _: pytest.fail("adjoint initialized")
    )
    assert len(calls) == 8 * cfg["steps"]
