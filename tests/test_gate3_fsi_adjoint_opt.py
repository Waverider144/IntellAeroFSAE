"""Gate 3 acceptance on the same primal and transpose used in the demos."""

import json
import os
from pathlib import Path
from time import perf_counter
import tracemalloc
import numpy as np
import pytest
from fsae_aero import cli, compat
from fsae_aero.geometry import cutcell_builder as cb, ingest
from fsae_aero.physics import FRLinearization, kernels
from fsae_aero.workflows.optimization import problem

BACKEND = os.getenv("FSAE_GATE3_BACKEND", "native_cpu")
CASES = {"2d": "presets/fsae_fsi_opt_2d.yaml", "3d": "presets/fsae_fsi_opt.yaml"}


def record(key, data):
    path = os.getenv("FSAE_GATE3_RESULTS")
    if path:
        (Path(path) / (key + ".json")).write_text(json.dumps(data, allow_nan=False))


def setup_problem(name, diff="adjoint"):
    return problem(cli.case_config(CASES[name], diff), dict(cells=4096), BACKEND)


@pytest.mark.parametrize("demo", CASES)
def test_total_derivatives(demo):
    model, x, bounds = setup_problem(demo)
    values, grad = model(x)
    iterations = model.iterations
    assert iterations and max(model.residuals.values()) <= 1.0e-8
    cols = np.flatnonzero(bounds[:, 1] > x)
    rows = []
    for j in cols:
        step = (bounds[j, 1] - x[j]) * 1e-3
        v = np.eye(len(x))[j] * step
        left = model(x - v, compute_grad=False)
        right = model(x + v, compute_grad=False)
        rows.append([(right[k] - left[k]) / (2 * step) for k in values])
    assert iterations == model.iterations
    errors = {}
    for k, fd in zip(values, np.array(rows).T):
        errors[k] = float(np.linalg.norm(grad[k][cols] - fd) / np.linalg.norm(fd))
        if k == "CL*A":
            assert fd[-1] != 0
            errors["stiffness"] = float(abs(grad[k][-1] / fd[-1] - 1))
    print(demo, errors)
    assert max(errors.values()) < 0.01
    record(
        "gradient_" + demo,
        dict(
            columns=cols.tolist(),
            relative_errors=errors,
            adjoint_residuals=model.residuals,
        ),
    )


def test_geometry_vjp():
    rng = np.random.default_rng(48)
    v = rng.uniform(0.13, 0.88, (4, 3))
    s = ingest.from_triangles(v[[[1, 2, 3], [0, 2, 1], [0, 2, 3], [0, 1, 3]]])
    d = rng.normal(size=v.shape)
    dt = d[(s.triangles[..., None, :] == v).all(-1).argmax(-1)]

    def build(h):
        return cb.build(
            ingest.Surface(s.triangles + h * dt, s.tags),
            level=3,
            length=1,
            origin=np.zeros(3),
        )

    h = 1e-7
    mesh, left, right = build(0), build(-h), build(h)
    for key in (
        "alpha",
        "beta",
        "n_wall",
        "A_wall",
        "facet_area",
        "facet_center",
        "facet_normal",
        "x_c",
    ):
        seed = rng.normal(size=getattr(mesh, key).shape)
        g = kernels.fsae_cutcell_geom_vjp(s, mesh, **{key: seed})
        fd = np.vdot(getattr(right, key) - getattr(left, key), seed) / (2 * h)
        np.testing.assert_allclose(np.vdot(g, dt), fd, rtol=1e-6, atol=1e-8)


def test_ac_jacobian():
    model, x, _ = setup_problem("3d")
    model.forward(x)
    ac = model.solver.fluid
    rng = np.random.default_rng(43)
    ac.states = [u + 0.05 * rng.normal(size=u.shape) for u in ac.states]
    lin = FRLinearization(ac, ptc_inv_dtau=0.0)
    v_list = [rng.normal(size=u.shape) for u in ac.states]
    v = ac.pack_state(v_list)
    h = 1e-6
    u_plus = [u + h * dv for u, dv in zip(ac.states, v_list)]
    u_minus = [u - h * dv for u, dv in zip(ac.states, v_list)]
    fd = ac.pack_state(ac.eval_steady_residual(u_plus)) - ac.pack_state(
        ac.eval_steady_residual(u_minus)
    )
    np.testing.assert_allclose(lin.J @ v, fd / (2 * h), rtol=2e-5, atol=1e-7)


def test_off_dispatch(monkeypatch):
    model, x, _ = setup_problem("3d", "off")

    def forbidden(*a, **kw):
        pytest.fail("allocated reverse data or ran adjoint")

    monkeypatch.setattr(model, "_differentiate", forbidden)
    monkeypatch.setattr(model.solver.wing, "solve_adjoint", forbidden)
    direct = model.forward

    # Measure the wrapper exclusive of the exact same forward call. This
    # cancels nonlinear iteration count and scheduling noise between solves.
    def timed(x):
        nonlocal inner, peak
        t = perf_counter()
        result = direct(x)
        inner = perf_counter() - t
        peak = tracemalloc.get_traced_memory()[1]
        return result

    inner = peak = 0
    monkeypatch.setattr(model, "forward", timed)
    tracemalloc.start()
    try:
        start = perf_counter()
        result = model(x)
        overhead = (perf_counter() - start - inner) / inner
        memory = (tracemalloc.get_traced_memory()[1] - peak) / peak
    finally:
        tracemalloc.stop()
    assert overhead < 0.02 and memory < 0.02 and model.iterations == 0
    model.enabled = True
    assert model(x, compute_grad=False)["objective"] == pytest.approx(
        result["objective"]
    )
    record(
        "off",
        dict(
            time_fraction=overhead,
            python_peak_fraction=memory,
            iterations=model.iterations,
        ),
    )


def test_torch_backward(monkeypatch):
    torch = pytest.importorskip("torch")
    model, x, _ = setup_problem("3d")
    module = model.as_torch_module()
    assert isinstance(module, compat.AdjointObjectiveModule)
    device = "cuda" if BACKEND == "cuda" else "cpu"
    p = torch.tensor(x, device=device, requires_grad=True)
    seen = []
    original = compat.torch_bridge.cuda_array_via_dlpack

    def observe(*args, **kwargs):
        buf, view = original(*args, **kwargs)
        seen.append(view.__dlpack_device__()[0])
        return buf, view

    monkeypatch.setattr(compat.torch_bridge, "cuda_array_via_dlpack", observe)
    with torch.no_grad():
        assert not module(p).requires_grad and model.iterations == 0
        assert isinstance(model(x), dict) and model.iterations == 0
    module(p).backward()
    assert p.grad.device == p.device and model.iterations
    if device == "cuda":
        assert seen == [compat.dlpack.K_DL_CUDA]
    grad = p.grad.cpu().numpy()
    np.testing.assert_allclose(grad, model(x)[1]["objective"], rtol=2e-5, atol=1e-7)
    record(
        "torch",
        dict(
            device=device, dlpack_device=seen, gradient_norm=float(np.linalg.norm(grad))
        ),
    )


@pytest.mark.parametrize(
    "demo,diff", [("3d", "off"), ("2d", "adjoint"), ("3d", "adjoint")]
)
def test_cli_opt(demo, diff, tmp_path, capsys):
    status = cli.main(
        [
            "opt",
            CASES[demo],
            "--diff",
            diff,
            "--json",
            "--backend",
            BACKEND,
            "--output",
            str(tmp_path),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert status == 0, result
    d = result["data"]
    if diff == "off":
        assert d["evaluations"] == 1 and not d["adjoint_iterations"]
        return
    assert d["adjoint_iterations"] > 0
    final = d["final"]
    assert final["CL*A"] <= d["initial"]["CL*A"] + 1e-9
    assert final["deflection_200N_mm"] <= 10 and final["droop_30mps_mm"] <= 8
    assert d["SF"] >= 2
    assert d["seconds"] < (300 if demo == "2d" else 1800)
    artifacts = {k: Path(v).stat().st_size for k, v in d.pop("files").items()}
    assert all(artifacts[k] > 0 for k in ("svg", "markdown", "vtu"))
    if BACKEND == "cuda":
        assert d["structure_backend"] == "CUDA-MatrixFree"
    record(
        "demo_" + demo,
        dict(**d, artifact_bytes=artifacts, cli_elapsed_ms=result["elapsed_ms"]),
    )
