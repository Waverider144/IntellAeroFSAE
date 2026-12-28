import csv
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from scipy.sparse import isspmatrix_csr

from fsae_aero.geometry.fsi_mapper import WendlandC2Mapper
from fsae_aero.physics.struct_wing_fem import WingStructFEMSolver
from fsae_aero.workflows.aeromap import AeroMapRunner
from fsae_aero.workflows.report import ReportGenerator


@pytest.fixture
def wing():
    return WingStructFEMSolver(nx=4, ny=10, nz=3, backend="scipy")


def test_work_and_translation(wing):
    rng = np.random.default_rng(7)
    x, y = rng.uniform([0, -0.7], [0.3, 0.7], (273, 2)).T
    aero = np.column_stack([x, y, 0.04 + 0.003 * np.sin(10 * x)])
    transfer = WendlandC2Mapper(wing.nodes, aero, 0.2)
    assert isspmatrix_csr(transfer.H) and transfer.H.nnz <= len(aero) * 16
    translation = np.array([1.0, -0.3, 0.8])
    np.testing.assert_allclose(
        transfer.apply_H(np.tile(translation, (len(wing.nodes), 1))),
        np.tile(translation, (len(aero), 1)),
        atol=1e-13,
        rtol=0,
    )
    np.testing.assert_allclose(
        transfer.apply_H(np.ones(len(wing.nodes))), 1.0, atol=1e-13, rtol=0
    )
    u = rng.normal(size=wing.nodes.shape)
    f = rng.normal(size=aero.shape)
    ua = transfer.map_displacement(u)
    fs = transfer.map_force(f)
    np.testing.assert_allclose(transfer.apply_H_T(f.ravel()), fs.ravel())
    np.testing.assert_allclose(transfer.apply_H(u.ravel()), ua.ravel())
    np.testing.assert_allclose(fs.sum(axis=0), f.sum(axis=0), atol=1e-12)
    assert abs(np.vdot(ua, f) - np.vdot(u, fs)) / abs(np.vdot(ua, f)) < 1e-12
    assert transfer.virtual_work_error(u, f) < 1e-12
    downforce = np.zeros_like(f)
    downforce[:, 2] = -1.0
    result = wing.solve_statics(transfer.map_force(downforce))
    assert result["delta_z"] > 0
    assert result["compliance"] == pytest.approx(
        np.vdot(transfer.apply_H(result["u_s"]), downforce)
    )


def test_kernel_and_support():
    mapper = WendlandC2Mapper(
        [[0, 0, 0]], [[0, 0, 0], [0, 0.5, 0]], 1, partition_of_unity=False
    )
    np.testing.assert_allclose(mapper.apply_H([1]), [1, 3 / 16])
    with pytest.raises(ValueError, match="Uncovered"):
        WendlandC2Mapper([[0, 0, 0]], [[1, 0, 0]], 1)


def test_pad_and_stiffness(wing):
    f = wing.pad_load()
    np.testing.assert_allclose(f.sum(axis=0), [0, 0, -200])
    np.testing.assert_allclose(f[:, 2] @ wing.nodes / -200, [0.225, 0.625, 0.04])
    assert set(wing.regions) == {"mount", "skin", "spar", "core", "endplate"}
    results = wing.scrutineering_200N_test(point_load=True)
    assert results["passed"]
    assert 0 < results["pad_200N"]["delta_z"] <= 0.010
    assert 0 < results["point_50N"]["delta_z"] <= 0.005
    stat = wing.solve_statics(f)
    u = stat["u_s"]
    assert np.all(u.ravel()[wing.mask] == 0)
    assert stat["compliance"] == pytest.approx(np.vdot(f, u))
    assert stat["pnorm_mises"] >= stat["sigma_max"] > 0
    assert stat["SF"] == pytest.approx(wing.sigma_allow / stat["sigma_max"])
    np.testing.assert_allclose(wing.solve_adjoint(f), u)
    softer = WingStructFEMSolver(nx=4, ny=10, E0=32.5e9, backend="scipy")
    assert softer.solve_statics(f)["delta_z"] == pytest.approx(2 * stat["delta_z"])
    assert not wing.scrutineering_200N_test(rho_elem=0.1)["passed"]


@pytest.mark.parametrize("method", ["compliance_and_grad", "pnorm_mises_and_grad"])
def test_gradients_and_forward_bypass(wing, method, monkeypatch):
    f = wing.pad_load()
    objective = getattr(wing, method)
    rho = np.full(wing.mesh.n_elem, 0.8)
    value, grad = objective(f, rho)[:2]
    direction = np.random.default_rng(77).uniform(0.1, 1.0, len(rho))
    calls = []
    solve = wing.solid._solve_linear

    def record(*args, **kwargs):
        calls.append(True)
        return solve(*args, **kwargs)

    monkeypatch.setattr(wing.solid, "_solve_linear", record)
    forward, no_grad = objective(f, rho, compute_grad=False)[:2]
    assert len(calls) == 1 and no_grad is None and forward == pytest.approx(value)
    assert not wing.solid._last_meta["sensitivity_computed"]
    assert not wing.solid._last_meta["adjoint_solved"]
    eps = 1.0e-5
    plus, minus = [
        objective(f, rho + h * direction, compute_grad=False)[0] for h in (eps, -eps)
    ]
    assert grad @ direction == pytest.approx((plus - minus) / (2 * eps), rel=1e-4)
    stat = wing.solve_statics(f, rho)
    assert len(calls) == 4
    assert value == pytest.approx(stat[method.removesuffix("_and_grad")])


def _evaluate(p, warm_state=None):
    h, pitch, yaw = p["ride_height_front"], p["pitch_deg"], p["yaw_deg"]
    lift = -3 + 10 * h + 0.2 * pitch + 0.01 * yaw
    return {
        "CL*A": lift,
        "CD*A": 1.2,
        "L/D": -lift / 1.2,
        "%Front": 45 + yaw,
        "CoP_x": 1.6 * (0.55 - yaw / 100),
    }, p


def test_sweep_and_export(tmp_path):
    calls = []

    def evaluate(p, warm_state=None):
        calls.append(warm_state)
        return _evaluate(p)

    runner = AeroMapRunner(evaluate, cache_size=20)
    rows = runner.sweep(
        ride_height_front=[0.025, 0.033, 0.05],
        ride_height_rear=[0.06],
        pitch_deg=[0, 1],
        yaw_deg=[0, 2],
        speed=[20],
    )
    assert runner.n_converged == len(rows) == 12 and not runner.budget_exhausted
    assert calls[0] is None
    assert calls[2]["yaw_deg"] == 0 and rows[2]["warm_from"] == 0
    for row, seed in zip(rows[1:], calls[1:]):
        assert seed and row["wall_sec"] >= 0
        assert row["%Front"] == 45 + row["yaw_deg"]
        assert row["dCLA_dhf"] == pytest.approx(10)
        assert row["dCLA_dpitch"] == pytest.approx(0.2)
    assert json.loads(runner.export_json(tmp_path / "map.json").read_text()) == rows
    with runner.export_csv(tmp_path / "map.csv").open() as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == 12 and float(data[-1]["%Front"]) == 47


def test_failed_states_and_budget():
    points = [(h, 0.05, 0, 0, 20) for h in (0.025, 0.03, 0.04)]

    def evaluate(p, warm_state=None):
        if p["ride_height_front"] == 0.03:
            return {"converged": False}, "failed"
        assert warm_state != "failed"
        return _evaluate(p)

    runner = AeroMapRunner(evaluate)
    rows = runner.run(points)
    assert rows[1]["dCLA_dhf"] is None and rows[2]["warm_from"] == 0
    limited = AeroMapRunner(evaluate, max_wall_sec=0)
    assert limited.run(points) == [] and limited.budget_exhausted


def test_report_and_vtu(tmp_path, wing):
    report = ReportGenerator(tmp_path)
    rows = AeroMapRunner(_evaluate).run([(0.03, 0.05, 0, 0, 20)])
    kpis = {
        **rows[0],
        "component_forces": {"<wing>": [2, 0, -3]},
        "y+": {"mean": 20},
        "mdot_rad": 1.3,
    }
    result = wing.solve_statics(wing.pad_load())
    md, html = report.generate(
        kpis, aeromap=rows, fsi=result, scrutineering=wing.scrutineering_200N_test()
    )
    for path in (md, html):
        content = path.read_text()
        for token in (
            "&lt;wing&gt;",
            "delta_z",
            "200 N pad",
            "CL*A (m²)",
            "Peak von Mises stress (Pa)",
            "Aero map",
            "%Front",
            "Radiator",
            "y+",
        ):
            assert token in content
        assert "<wing>" not in content
    assert "<table>" in html.read_text()
    cp = np.linspace(-1, 1, len(wing.nodes))
    vtu = report.write_vtu(
        tmp_path / "wing.vtu",
        wing.nodes,
        wing.mesh.cells,
        {"Cp": cp, "u_s": result["u_s"]},
        {"rho": wing.rho_elem},
    )
    piece = ET.parse(vtu).find("UnstructuredGrid/Piece")
    assert int(piece.attrib["NumberOfCells"]) == wing.mesh.n_elem

    def field(name):
        return np.fromstring(piece.find(f".//DataArray[@Name='{name}']").text, sep=" ")

    np.testing.assert_array_equal(field("u_s"), result["u_s"].ravel())
    np.testing.assert_array_equal(field("Cp"), cp)
    np.testing.assert_array_equal(field("rho"), wing.rho_elem)
    assert (field("types") == 12).all()
    np.testing.assert_array_equal(
        field("connectivity")[:8], wing.mesh.cells[0, [0, 4, 6, 2, 1, 5, 7, 3]]
    )
    surface = report.write_vtu(
        tmp_path / "face.vtu", wing.nodes, [[0, 1, 2]], cell_data={"Cp": [1.0]}
    )
    assert ET.parse(surface).find(".//DataArray[@Name='types']").text == "5"
    assert report.render(vtu, pvpython="missing-renderer") is None and vtu.is_file()
