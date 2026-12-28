"""CPU checks for the independent Gate 3 design and optimization interfaces."""

import numpy as np
import pytest

from fsae_aero import compat
from fsae_aero.optim import (
    CompositeAeroStructParam,
    CSTAirfoil,
    FFDCage,
    FSAEAeroStructOptimizer,
    FSAEConstraintSet,
    MultiElementWingParam,
)


def central_jacobian(fun, x):
    dx = 1e-5 * np.eye(len(x))
    return np.stack([(fun(x + d) - fun(x - d)) / 2e-5 for d in dx], axis=-1)


def assert_relative(actual, expected):
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-7


def check_surface(param, x):
    surface = param.eval_surface(x)
    seed = np.random.default_rng(43).normal(size=surface.shape)
    jac = central_jacobian(param.eval_surface, x)
    expected = np.einsum("ij,ijk->k", seed, jac)
    assert_relative(param.vjp(x, seed), expected)


def cage():
    points = [[0, 0, 0], [1, -1, 0.5], [1, 1, 0.5], [1.3, 0.2, 1], [3, 0, 0]]
    fixed = np.zeros((3, 3, 2), bool)
    fixed[:, :, 0] = True
    return FFDCage(
        points, [(0, 2), (-1, 1), (0, 1)], (3, 3, 2), symmetry_axis=1, fixed_mask=fixed
    )


def test_ffd_mask_symmetry_and_local_support():
    param = cage()
    x = np.random.default_rng(2).normal(size=param.n_design)
    dx = param.eval_surface(x) - param.reference
    np.testing.assert_array_equal(dx[[0, -1]], 0)
    np.testing.assert_allclose(dx[1], dx[2] * [1, -1, 1])
    np.testing.assert_allclose(param.B.sum(axis=1), [1, 1, 1, 1, 0])
    check_surface(param, x)


def test_ffd_jacobian():
    rng = np.random.default_rng(123)
    surface = rng.uniform(-1, 1, size=(10, 3))
    param = FFDCage(surface, [[-1] * 3, [1] * 3], (3, 2, 4))
    x = rng.normal(size=param.n_design)
    jac = central_jacobian(param.eval_surface, x).reshape(-1, len(x))
    assert_relative(np.kron(param.B, np.eye(3)), jac)
    np.testing.assert_allclose(param.eval_surface(np.ones_like(x)), surface + 1)
    check_surface(param, x)


@pytest.mark.parametrize("stations", [None, [-0.7, 0.0, 0.7]])
def test_cst(stations):
    param = CSTAirfoil(3, chord=0.4, n_points=19, span_stations=stations)
    x = np.array([0.15, 0.24, 0.17, -0.13, -0.12, -0.1, 0.002])
    section = param.eval_surface(x)[:37]
    np.testing.assert_allclose(section[[0, 18, -1], 0], [0.4, 0, 0.4])
    np.testing.assert_allclose(section[[0, 18, -1], -1], [0.001, 0, -0.001])
    if stations is not None:
        np.testing.assert_allclose(param.eval_surface(x)[:, 1], np.repeat(stations, 37))
    check_surface(param, x)
    x[-1] = 0
    closed = param.eval_surface(x)
    np.testing.assert_array_equal(closed[0], closed[36])


def wing():
    elements = [cage(), CSTAirfoil(2, n_points=7), [[1, 0, 0], [1.2, 0, 0]]]
    return MultiElementWingParam(elements, [[1, 0, 0.5], [0.2, 0, 0], [1, 0, 0]])


def test_wing_rigging_and_composite():
    param = wing()
    x = np.random.default_rng(9).uniform(-0.2, 0.2, param.n_design)
    x[-3:] = [np.pi / 2, 0.1, 0.05]
    np.testing.assert_allclose(
        param.eval_surface(x)[-2:], [[0.95, 0, 0.1], [0.95, 0, -0.1]]
    )
    check_surface(param, x)
    combined = CompositeAeroStructParam(param, 2, powers=[1, 3])
    design = np.r_[x, 0.4, 0.8]
    check_surface(combined, design)
    seed = np.ones_like(param.eval_surface(x))
    grad = combined.vjp(design, seed)
    np.testing.assert_array_equal(grad[-2:], 0)
    np.testing.assert_allclose(combined.eval_structure(design), [0.4, 0.512])
    weights = np.array([2, -0.3])

    def loss(z):
        return (
            combined.eval_surface(z) * seed
        ).sum() + weights @ combined.eval_structure(z)

    assert_relative(combined.vjp(design, seed, weights), central_jacobian(loss, design))


LIMITS = FSAEConstraintSet(h_min_mm=18, drag_cap=1.0, stress_allow=100.0)
START = [1.4, 0.8, 0]
BOUNDS = [(0.5, 2), (0.5, 2), (-2, 2)]


def surrogate(x, *, compute_grad):
    """Load, stiffness and trim. Static and aero limits imply k >= 1, f <= k.

    The balance cap implies b <= 1 - (f - 1)/3. Substituting all three
    inequalities into the linear objective gives its minimum at (1, 1, 1).
    The nonnegative quadratic term vanishes there too.
    """
    f, k, b = x
    metrics = {
        "objective": -f + 2 * k - 0.3 * b + 0.25 * np.sum((x - 1) ** 2),
        "deflection_200N_mm": 10 / k,
        "droop_30mps_mm": 6 * f / k,
        "h_front_mm": 25 + f,
        "%Front": 45 + 3 * b + f - 1,
        "CD*A": 0.2 + 0.6 * f,
        "stress": np.array([40 * f / k, 30 / k]),
    }
    if not compute_grad:
        return metrics
    return metrics, {
        "objective": [-1, 2, -0.3] + 0.5 * (x - 1),
        "deflection_200N_mm": [0, -10 / k**2, 0],
        "droop_30mps_mm": [6 / k, -6 * f / k**2, 0],
        "h_front_mm": [1, 0, 0],
        "%Front": [1, 0, 3],
        "CD*A": [0.6, 0, 0],
        "stress": [[40 / k, -40 * f / k**2, 0], [0, -30 / k**2, 0]],
    }


@pytest.mark.parametrize("aggregation", ["ks", "p-norm"])
def test_constraint_jacobian(aggregation):
    limits = FSAEConstraintSet(
        aggregation=aggregation, rho=8, stress_allow=100, drag_cap=1
    )
    x = np.array([0.8, 1.1, 0.1])
    _, rows = limits.evaluate(*surrogate(x, compute_grad=True))

    def margins(z):
        m, _ = limits.evaluate(surrogate(z, compute_grad=False))
        return np.array(list(m.values()))

    assert_relative(np.stack(list(rows.values())), central_jacobian(margins, x))
    with pytest.raises(ValueError, match="SF"):
        FSAEConstraintSet(safety_factor=1.9)


@pytest.mark.parametrize("method", ["SLSQP", "L-BFGS-B"])
def test_coupled_optimum(method):
    calls = []

    def model(x, *, compute_grad):
        calls.append(compute_grad)
        return surrogate(x, compute_grad=compute_grad)

    opt = FSAEAeroStructOptimizer(
        model,
        LIMITS,
        differentiation=compat.DifferentiationConfig(enabled=True, mode="adjoint"),
    )
    r = opt.minimize(START, method=method, bounds=BOUNDS)
    assert r.success and r.feasible, r.message
    assert all(calls) and r.nfev == len(calls)
    np.testing.assert_allclose(r.x, np.ones(3), atol=1e-6)
    assert r.fun == pytest.approx(0.7, abs=1e-6)
    assert min(r.constraints.values()) > 0
    m = surrogate(r.x, compute_grad=False)
    assert 9.99999 < m["deflection_200N_mm"] <= 10
    assert 5.99999 < m["droop_30mps_mm"] <= 6
    assert m["h_front_mm"] - m["droop_30mps_mm"] >= 18
    assert 47.99999 < m["%Front"] <= 48
    assert m["CD*A"] <= 1 and max(m["stress"]) <= 50
    assert r.best["objective"] == min(
        h["objective"] for h in r.history if h["feasible"]
    )
    assert r.history[-1]["grad_norm"] == pytest.approx(np.linalg.norm(r.jac))
    assert r.history[-1]["wall_time"] > 0 and not r.history[0]["feasible"]


def test_diff_off_and_bounded_fallback():
    calls = []

    def model(x, *, compute_grad):
        calls.append(compute_grad)
        assert all(a <= v <= b for v, (a, b) in zip(x, BOUNDS))
        return surrogate(x, compute_grad=compute_grad)

    with pytest.raises(ValueError, match="--diff off"):
        FSAEAeroStructOptimizer(model).minimize(START)
    assert not calls
    opt = FSAEAeroStructOptimizer(
        model,
        LIMITS,
        differentiation={"enabled": False, "mode": "none"},
        finite_difference=True,
    )
    r = opt.minimize([2, 0.8, 0], bounds=BOUNDS)
    assert r.success and calls and not any(calls)
    np.testing.assert_allclose(r.x, np.ones(3), atol=1e-6)


def test_torch_surface_and_scalar_adjoint():
    torch = pytest.importorskip("torch")
    param = CompositeAeroStructParam(wing(), 2, powers=[1, 3])
    x = torch.linspace(
        0.01, 0.8, param.n_design, dtype=torch.double, requires_grad=True
    )
    surface = param.as_torch_module()
    assert isinstance(surface, torch.nn.Module)
    assert torch.autograd.gradcheck(surface, (x,), fast_mode=True)
    calls = []

    def objective(points, stiffness, *, compute_grad):
        calls.append(compute_grad)
        value = np.square(points).sum() + stiffness.sum()
        return (value, 2 * points, np.ones_like(stiffness)) if compute_grad else value

    loss = param.as_torch_module(objective)
    assert isinstance(loss.loss, compat.AdjointObjectiveModule)
    value = loss(x)
    value.backward()
    z = x.detach().numpy()
    expected = param.vjp(z, 2 * param.eval_surface(z), [1, 1])
    np.testing.assert_allclose(x.grad.numpy(), expected)
    with torch.no_grad():
        assert loss(x) == value
        with pytest.raises(ValueError, match="no_grad"):
            FSAEAeroStructOptimizer(surrogate, differentiation="adjoint").minimize(
                START
            )
    assert not loss(x, compute_grad=False).requires_grad
    assert calls == [True, False, False]


@pytest.mark.parametrize("method", ["Adam", "LBFGS"])
def test_torch_optimizer(method):
    pytest.importorskip("torch")

    def model(x, *, compute_grad):
        assert compute_grad
        return {"objective": (x[0] - 2) ** 2}, {"objective": 2 * (x - 2)}

    r = FSAEAeroStructOptimizer(model, differentiation="adjoint").minimize(
        [0.0], method=method, bounds=[(-1, 1)]
    )
    assert r.success and r.x[0] == 1


@pytest.mark.parametrize("method", ["SLSQP", "L-BFGS-B"])
def test_infeasible_fixed_design(method):
    opt = FSAEAeroStructOptimizer(surrogate, LIMITS, differentiation="adjoint")
    result = opt.minimize(START, bounds=list(zip(START, START)), method=method)
    assert not result.feasible and not result.success
    assert result.best is None and result.nit == 0


@pytest.mark.parametrize("method", ["Adam", "LBFGS"])
def test_torch_coupled_optimum(method):
    pytest.importorskip("torch")
    opt = FSAEAeroStructOptimizer(surrogate, LIMITS, differentiation="adjoint")
    result = opt.minimize(START, method=method, bounds=BOUNDS)
    assert result.success and result.feasible, result.message
    np.testing.assert_allclose(result.x, np.ones(3), atol=1e-5)


@pytest.mark.parametrize("aggregation", ["ks", "p-norm"])
def test_stress_extremes(aggregation):
    limits = FSAEConstraintSet(stress_allow=100, aggregation=aggregation)
    m, g = surrogate(np.ones(3), compute_grad=True)
    m["stress"] = [1e10, 1e10]
    margins, rows = limits.evaluate(m, g)
    assert margins["stress"] < 0 and np.isfinite(margins["stress"])
    assert np.isfinite(rows["stress"]).all()
    m["stress"] = [np.nan]
    with pytest.raises(ValueError, match="stresses"):
        limits.evaluate(m)
