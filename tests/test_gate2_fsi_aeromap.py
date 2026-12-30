import json
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from fsae_aero.budget import BudgetManager
from fsae_aero.cli import case_config, main
from fsae_aero.physics.coupled_fsi import CoupledFSISolver

CASE = "presets/gate2_wing.yaml"


@pytest.fixture(scope="module")
def coupled():
    cfg = case_config(CASE, "off")
    solver = CoupledFSISolver(
        cfg, BudgetManager("cpu").plan_fr(n_cells=8, p=2), p_init=2, init_level=1, max_level=1
    )
    result = solver.solve(adjoint=lambda _: pytest.fail("unexpected adjoint"))
    return solver, result


def test_two_way_equilibrium(coupled):
    solver, result = coupled
    fsi = result["fsi"]
    rows = fsi["history"]
    assert result["converged"] and result["residual"] < solver.tol
    assert 1 <= len(rows) <= solver.max_outer
    assert rows[-1]["displacement_residual"] <= solver.atol
    assert np.isfinite(rows[-1]["omega"])
    assert np.all(np.isfinite(rows[-1]["forces"]))
    assert rows[0]["clearance"] == pytest.approx(0.025, abs=1e-4)
    assert fsi["droop"] >= 0.0
    assert fsi["clearance"] > 0.0 and np.isfinite(fsi["clearance"])
    for row in rows:
        assert row["closure"] <= 1e-12
        assert min(row["solid_min_jacobian"], row["min_jacobian"], row["clearance"]) > 0
    assert not solver.wing.solid._last_meta["sensitivity_computed"]
    assert not solver.wing.solid._last_meta["adjoint_solved"]


def test_live_virtual_work(coupled):
    solver, result = coupled
    ua = solver.vertices - solver.reference
    np.testing.assert_allclose(ua, solver.mapper.apply_H(solver.u_s), atol=1e-15)
    work = np.vdot(ua, solver.f_a)
    assert abs(work) > 0 and abs(work - np.vdot(solver.u_s, solver.f_s)) / abs(work) < 1e-12
    assert result["fsi"]["virtual_work_error"] < 1e-12
    fx, fz, mx = solver.brinkman_cop_x()
    np.testing.assert_allclose(solver.f_s.sum(0)[[0, 2]], [fx, fz], atol=1e-10)
    np.testing.assert_allclose(
        np.cross(ua + solver.reference, solver.f_a).sum(0),
        np.cross(solver.reference, solver.f_a).sum(0) + np.cross(ua, solver.f_a).sum(0),
        atol=1e-10,
    )


def test_scrutineering(coupled):
    wing = coupled[0].wing
    assert wing.pad_load()[:, 2].sum() == pytest.approx(-200)
    pad = wing.scrutineering_200N_test()["pad_200N"]
    assert pad["passed"] and 0 < pad["delta_z"] <= 0.010


def test_outer_overhead(coupled):
    # Compare to the timed pure fluid calls on exactly the same leaf sets.
    # The remote gate additionally times independent rigid forward solves.
    result = coupled[1]
    assert 0 < result["fluid_s"] <= result["solve_s"] < 1.15 * result["fluid_s"]


def cli(capsys, *args):
    status = main([*args, "--diff", "off", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert status == 0 and payload["ok"], payload
    assert payload["schema_version"] == "fsae-aero.cli/1"
    return payload["data"]


def test_aeromap_cli(tmp_path, capsys):
    data = cli(
        capsys, "aeromap", CASE, "--sweep", "speed=75,74", "--output", str(tmp_path)
    )
    assert data["n_converged"] == 2 and data["fsi"]["droop"] > 0
    rows = json.loads(Path(data["files"]["json"]).read_text())
    assert data["aeromap"] == rows and rows[1]["warm_from"] == 0
    assert rows[0]["CL*A"] != rows[1]["CL*A"]
    assert len(Path(data["files"]["csv"]).read_text().splitlines()) == 3


def test_report_cli(tmp_path, capsys):
    data = cli(capsys, "report", CASE, "--output", str(tmp_path))
    files = {name: Path(path) for name, path in data["files"].items()}
    for name in ("markdown", "html"):
        text = files[name].read_text()
        assert "200 N pad" in text and "Wing response" in text and "Aero map" in text
    mesh = ET.parse(files["vtu"])
    for name in ("Cp", "u_s"):
        field = mesh.find(f".//DataArray[@Name='{name}']")
        assert np.linalg.norm(np.fromstring(field.text, sep=" ")) > 0
    if shutil.which("pvpython"):
        assert files["png"].read_bytes().startswith(b"\x89PNG")


def test_solve_cli(capsys):
    data = cli(capsys, "solve", CASE)
    assert data["converged"] and data["fsi"]["clearance"] > 0
    assert data["mesh"]["closure"] <= 1e-12
