import numpy as np
import pytest
from scipy.spatial import ConvexHull

from fsae_aero import compat
from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest, cutcell_builder as cc
from fsae_aero.physics import kernels
from fsae_aero.physics.cutcell_ac_solver import CutCellACSolver


def loft(rings):
    faces = []
    for a, b in zip(rings, rings[1:]):
        for j in range(len(a)):
            faces.extend([[a[j - 1], a[j], b[j]], [a[j - 1], b[j], b[j - 1]]])
    for ring in (rings[0], rings[-1]):
        for j in range(2, len(ring)):
            faces.append([ring[0], ring[j - 1], ring[j]])
    return np.asarray(faces)


def fastback():
    # SI. Smooth floor, recessed wheel arches, sloping backlight and rear deck.
    axles = (0.91, 3.696)
    stations = np.array(
        [
            # x, half width, roof, belt, floor
            [0, 0.5, 0.5, 0.45, 0.37],
            [0.05, 0.64, 0.615, 0.55, 0.26],
            [0.16, 0.76, 0.68, 0.61, 0.19],
            [0.32, 0.835, 0.75, 0.7, 0.15],
            [0.6, 0.888, 0.79, 0.74, 0.15],
            [1.27, 0.894, 0.86, 0.79, 0.15],
            [1.48, 0.89, 0.987, 0.805, 0.15],
            [1.91, 0.89, 1.30, 0.84, 0.15],
            [2.1, 0.89, 1.369, 0.85, 0.15],
            [2.28, 0.88, 1.407, 0.86, 0.15],
            [2.8, 0.88, 1.42, 0.88, 0.15],
            [3.12, 0.89, 1.38, 0.89, 0.15],
            [3.86, 0.88, 1.09, 0.88, 0.15],
            [4.12, 0.86, 0.995, 0.87, 0.16],
            [4.46, 0.81, 0.92, 0.83, 0.235],
            [4.56, 0.75, 0.895, 0.81, 0.295],
            [4.61, 0.69, 0.83, 0.72, 0.36],
        ]
    )
    rings = []
    arch = np.array([-0.39, -0.36, -0.29, -0.18, 0, 0.18, 0.29, 0.36, 0.39])
    for x in np.unique(
        np.r_[stations[:, 0], axles[0] + arch, axles[1] + arch].round(6)
    ):
        w, roof, belt, floor = [
            np.interp(x, stations[:, 0], col) for col in stations.T[1:]
        ]
        d = min(abs(x - a) for a in axles)
        ceiling = max(
            floor + 0.005, np.interp(d, arch[4:], [0.69, 0.65, 0.55, 0.41, 0.15])
        )
        inner = min(0.64, w - 0.06)
        side = [
            [x, inner, floor],
            [x, inner, ceiling],
            [x, w - 0.04, ceiling],
            [x, w, belt - 0.025],
            [x, w - 0.025, belt],
            [x, 0.8 * w, roof - 0.04],
            [x, 0.6 * w, roof],
        ]
        rings.append(side + [[x, -y, z] for x, y, z in reversed(side)])
    body = loft(rings)
    tire = []
    wheels = []
    theta = np.arange(24) * np.pi / 12
    for axle in axles:
        for y in (-0.77, 0.77):
            wheels.append(dict(origin=(axle, y, 0.32)))
            tire.extend(
                loft(
                    [
                        np.column_stack(
                            [
                                axle + 0.32 * np.cos(theta),
                                np.full(24, b),
                                0.32 + 0.32 * np.sin(theta),
                            ]
                        )
                        for b in [y - 0.105, y + 0.105]
                    ]
                )
            )
    car = ingest.from_triangles(
        np.concatenate([body, tire]), ["body"] * len(body) + ["wheels"] * len(tire)
    )
    return car, wheels


def box(size, center, angle=0):
    c, s = np.cos(angle), np.sin(angle)
    p = (np.indices((2, 2, 2)).reshape(3, -1).T - 0.5) * size
    p = p @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) + center
    return p[ConvexHull(p).simplices]


def wings():
    return np.vstack(
        [
            box([0.35, 1.2, 0.05], [0.45 * j, 0, 0.15 + j * 0.1], 0.1 * j)
            for j in range(3)
        ]
    )


def check_mesh(m):
    for v in vars(m).values():
        if isinstance(v, np.ndarray) and v.dtype.kind == "f":
            assert np.isfinite(v).all()
    assert np.max(abs(m.closure())) <= 1e-12
    for x in (m.alpha, m.beta):
        assert x.min() >= 0 and x.max() <= 1
    assert np.any((m.alpha > 0) & (m.alpha < 1))
    w = m.A_wall > 0
    np.testing.assert_allclose(np.linalg.norm(m.n_wall[w], axis=1), 1, atol=1e-14)
    assert np.all(m.alpha[m.exchange[w]] >= m.alpha_min)
    np.testing.assert_allclose(
        m.x_ex[w], m.x_wall[w] - 1.25 * m.dx[w, None] * m.n_wall[w]
    )
    assert np.all(abs(m.x_c - m.centers) <= m.dx[:, None] * 0.500000000001)


@pytest.mark.parametrize("shape", ["sphere", "wings", "angled"])
def test_exact_moments(shape):
    if shape == "sphere":
        p = np.random.default_rng(1).normal(size=(100, 3))
        p /= np.linalg.norm(p, axis=1)[:, None]
        hull = ConvexHull(p)
        t = p[hull.simplices]
        volume = hull.volume
    elif shape == "wings":
        t = wings()
        volume = 3 * 0.35 * 1.2 * 0.05
    else:
        t = box([1.1, 0.61, 0.36], [0.12, 0, 0.31], 0.63)
        volume = 1.1 * 0.61 * 0.36
    m = cc.build(t, length=3, level=4)
    check_mesh(m)
    assert m.volume.sum() == pytest.approx(27 - volume, abs=1e-13)
    # Independent facet integration also tests the winding and aperture signs.
    wall = np.zeros_like(m.centers)
    np.add.at(wall, m.facet_cell, m.facet_normal * m.facet_area[:, None])
    assert (
        np.max(abs(wall / m.dx[:, None] ** 2 + m.beta[:, 1::2] - m.beta[:, ::2]))
        <= 1e-12
    )
    if shape == "angled":
        np.testing.assert_allclose(
            m.volume @ m.x_c, (27 - volume) * np.array([0.12, 0, 0.31]), atol=1e-13
        )
    assert len(np.unique(m.dx)) > 1


def test_dirty_stl(tmp_path):
    t = wings() * 1000
    path = tmp_path / "front_wing.stl"
    dirty = np.concatenate([t[1:], t[2:4, ::-1], np.zeros((1, 3, 3))])
    path.write_text(
        "solid wing\n"
        + "".join(
            "facet normal 0 0 0\nouter loop\n"
            + "".join("vertex %g %g %g\n" % tuple(p) for p in tri)
            + "endloop\nendfacet\n"
            for tri in dirty
        )
        + "endsolid\n"
    )
    surface = ingest.load(path, ride_height=0.03)
    assert len(surface.triangles) == len(t) - 1
    assert set(surface.tags) == {"front_wing"}
    assert surface.triangles[:, :, 2].min() == pytest.approx(0.03)
    assert np.ptp(surface.triangles[:, :, 1]) == pytest.approx(1.2)
    check_mesh(cc.build(surface, level=4))


def test_binary_obj(tmp_path):
    import struct

    path = tmp_path / "body.stl"
    path.write_bytes(
        b"solid".ljust(80)
        + struct.pack("<I12fH", 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0)
    )
    obj = tmp_path / "parts.obj"
    obj.write_text("g wheels\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\nf -4 -3 -2 -1\n")
    s = ingest.load([path, obj])
    assert list(s.tags) == ["body", "wheels", "wheels"]


@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_srd(precision):
    m = cc.build(box([1.1, 0.61, 0.36], [0.12, 0, 0.31], 0.63), level=4)
    x = np.random.default_rng(12).normal(size=(len(m.dx), 6))
    g = m.graph
    assert g.N.max() > 1
    q = (g.M @ (g.weights[:, None] * x)) / np.where(g.V_hat > 0, g.V_hat, 1)[:, None]
    reference = (g.M.T @ q) / g.N[:, None]
    tol = 1e-13 if precision == "f64" else 1e-6
    for kernel in (kernels.weighted_srd_step, kernels.delta_srd_step):
        y = kernel(x, g, precision=precision)
        np.testing.assert_allclose(m.volume @ y, m.volume @ x, rtol=0, atol=tol)
        np.testing.assert_allclose(
            y[m.alpha > 0], reference[m.alpha > 0], rtol=0, atol=tol
        )
        assert not np.any(kernel(x * 0, g, precision=precision))


@pytest.mark.parametrize("cfl", [0.5, 0.65, 0.8])
def test_srd_cfl(cfl):
    volume = np.ones(40)
    volume[0] = 1e-3
    graph = cc.neighborhoods(volume, [(0, 1)])
    u = np.sin(np.arange(40) * np.pi / 20)
    initial = volume @ u
    for _ in range(200):
        # Periodic unit-speed upwind advection. Raw local CFL reaches 800.
        delta = cfl * (np.roll(u, 1) - u) / volume
        u += kernels.delta_srd_step(delta, graph)
        assert max(abs(u)) < 2
    assert abs(volume @ u - initial) < 1e-13


@pytest.mark.parametrize("law", ["spalding", "reichardt"])
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_offwall(law, precision):
    dx = 0.008
    alpha = 0.05
    d = 1.25 * dx
    speeds = np.array([0.0, 0.01, 1.0, 20.0, 35.0])
    ut, yp, *_ = compat.wall_function(speeds, d, 1.5e-5, law=law)
    v = np.column_stack([speeds + 3, speeds * 0, speeds / alpha])
    result = kernels.offwall_wall_model(
        v,
        [0, 0, 1],
        d,
        1.2,
        1.8e-5,
        wall_velocity=(3, 0, 0),
        law=law,
        precision=precision,
    )
    np.testing.assert_allclose(
        result,
        np.column_stack([-1.2 * ut**2, 0 * ut, 0 * ut, yp]),
        rtol=2e-6 if precision == "f32" else 1e-12,
    )


@pytest.mark.parametrize("profile", ["rtx4060", "t4"])
@pytest.mark.parametrize("count", [150000, 300000])
def test_tier1(profile, count):
    plan = BudgetManager(profile).plan(count, p=1)
    assert (
        plan["estimated_vram_mib"]
        <= plan["vram_budget_mib"]
        <= 0.8 * plan["total_vram_mib"]
    )
    assert plan["cells"] == count and plan["extension_precision"] == "f32"


def test_ac_sources_and_ad():
    m = cc.build(wings(), origin=(-0.55, -1, 0), length=2, level=4)
    plan = BudgetManager("cpu").plan(len(m.dx))
    cfg = dict(speed=18, ground_speed=18, steps=4, alpha_min=0.5)
    ac = CutCellACSolver(m, cfg, plan)
    before = ac.increment(ac.state)
    region = dict(min=[-0.55, -1, 0], max=[1.45, 1, 2])
    cfg.update(
        radiators=[dict(region, D=100, F=1)],
        mrf_zones=[dict(region, origin=[0, 0, 0], omega=[0, 0, 1])],
    )
    ac = CutCellACSolver(m, cfg, plan)
    diff = ac.increment(ac.state) - before
    assert np.mean(diff[:, 1]) < 0 and np.max(abs(diff[:, 2])) > 0
    r = ac.solve(compute_grad=False, adjoint=lambda _: pytest.fail("adjoint invoked"))
    assert r["steps"] == 4 and np.isfinite(r["forces"]).all()
    assert np.linalg.norm(r["forces"]) > 0
    # Gauge invariance on a closed surface.
    shift = ac.state.copy()
    shift[:, 0] += 1e3
    np.testing.assert_allclose(ac.forces(shift).sum(0), r["forces"], atol=1e-10)


def test_interior_conservation():
    state = np.random.default_rng(0).normal(size=(4, 4))
    faces = [[0, 1, -1], [0, 2, 2], [1, 3, 3], [2, 3, 1]]
    rhs = kernels._ac_faces(faces, [[0.1, 0.32, 0.01]] * 4, state, 2.0, 1.5e-5, 1.0)
    np.testing.assert_allclose(rhs.sum(0), 0.0, atol=1e-14)


def test_five_percent_exchange():
    # Aligned plate at x=0.95 leaves a 5% fluid sliver in the unit cell.
    m = cc.build(
        box([1.95, 2.0, 2.0], [-0.025, 0.0, 0.0]),
        level=3,
        length=8.0,
        origin=(-4, -4, -4),
    )
    ids = np.flatnonzero(np.isclose(m.alpha, 0.05))
    assert len(ids) == 4
    assert np.all(m.alpha[m.exchange[ids]] == 1)
    speed = np.full((len(m.dx), 3), [0.0, 10.0, 0.0])
    speed[ids, 1] = 200.0
    distance = np.linalg.norm(m.x_ex[ids] - m.x_wall[ids], axis=1)
    tau = kernels.offwall_wall_model(
        speed[m.exchange[ids]], m.n_wall[ids], distance, 1.2, 1.8e-5
    )
    expected = compat.wall_function(np.full(len(ids), 10.0), 1.25, 1.5e-5)[0]
    np.testing.assert_allclose(tau[:, 1], -1.2 * expected**2, rtol=1e-12)


def test_apg():
    args = ([[12.0, 0.0, 0.0]], [0, 0, 1], 0.01, 1.2, 1.8e-5)
    equilibrium = kernels.offwall_wall_model(*args)
    adverse = kernels.offwall_wall_model(*args, dp_ds=10.0)
    assert equilibrium[0, 0] < adverse[0, 0] < 0


def test_drivaer_fastback_screen():
    """Fixed-budget regression on a parametric shape, not a grid convergence study."""
    car, wheels = fastback()
    mesh = cc.build(car, level=6, length=12.8, origin=(-3.2, -6.4, 0))
    check_mesh(mesh)
    plan = BudgetManager("cpu").plan(len(mesh.dx), steps=6000)
    cfg = dict(
        speed=26.0,
        reference_area=2.17,
        steps=100,
        cfl=0.8,
        fourth=True,
        dissipation=0.05,
        mixing_length=0.018,
        wall_interval=10,
        damping_rate=10.0,
        filter_time=0.01,
        wheels=wheels,
    )

    def sample(speed):
        solver = CutCellACSolver(
            mesh, dict(cfg, ground_speed=speed, wheel_omega=-speed / 0.32), plan
        )
        # Continue from the previous state including the wake filter. Average
        # the entire second half to avoid picking a single transient iterate.
        history = [solver.solve() for _ in range(60)]
        tail = history[30:]
        assert max(r["residual"] for r in tail) < 0.005
        drag = np.array([r["CD"] for r in tail])
        print(speed, drag.mean(), drag.std(), tail[-1]["residual"])
        return drag.mean()

    moving = sample(26.0)
    fixed = sample(0.0)
    assert abs(moving - 0.243) <= 0.012
    assert moving - fixed < 0


def test_linear_redistribution():
    graph = cc.neighborhoods([0.01, 0.2, 1, 1], [(0, 2), (1, 2), (1, 3)])
    x = np.random.default_rng(9).normal(size=(4, 3))
    gradient = np.arange(6).reshape(2, 3)
    y = x @ gradient.T + 1
    reconstructed = kernels.weighted_srd_step(
        y, graph, centroids=x, gradients=np.broadcast_to(gradient, (4, 2, 3))
    )
    np.testing.assert_allclose(reconstructed, y, atol=1e-14)


def test_gwn_nonmanifold():
    a = box([1, 1, 1], [0, 0, 0])
    b = box([1, 1, 1], [0.65, 0, 0], 0.1)
    t = ingest.from_triangles(np.concatenate([a, b])).triangles
    np.testing.assert_array_equal(
        cc.inside([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [2.0, 0.0, 0.0]], t),
        [True, True, False],
    )
    spur = np.array([a[0, 0], a[0, 1], [0.2, 0.5, 0.8]])
    check_mesh(cc.build(np.concatenate([a, b, [spur]]), level=4))
