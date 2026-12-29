"""Tests for decoupled chordwise camber + thickness higher-order CST parameterization."""

from __future__ import annotations

import numpy as np

from fsae_aero.optim import CamberThicknessCST, MultiElementWingParam


def test_camber_thickness_decoupling_and_bounds():
    sec = CamberThicknessCST(4, 3, chord=0.22, n_points=25, min_thickness_ratio=0.05)
    x0 = np.array([-0.10, -0.25, -0.20, -0.08, 0.32, 0.34, 0.30, 0.004])

    t0 = sec.thickness_distribution(x0)
    x_camber_only = x0.copy()
    x_camber_only[:4] += np.array([0.05, -0.12, 0.08, -0.04])
    assert np.allclose(sec.thickness_distribution(x_camber_only), t0, atol=1e-14)

    c0 = sec.camber_line(x0)
    x_thick_only = x0.copy()
    x_thick_only[4:7] += np.array([0.03, -0.02, 0.04])
    x_thick_only[-1] += 0.002
    assert np.allclose(sec.camber_line(x_thick_only), c0, atol=1e-14)

    lo, hi = sec.safe_bounds(x0, min_t_weight=0.10)
    assert np.all(lo[4:7] >= 0.10)
    assert np.all(hi >= lo)
    margin, _ = sec.thickness_constraint(x0)
    assert margin > 0.0


def test_camber_thickness_analytical_vjp_and_constraint_grad():
    rng = np.random.default_rng(7)
    for stations in (None, [-0.25, 0.25]):
        sec = CamberThicknessCST(4, 3, chord=0.18, n_points=19, span_stations=stations)
        x0 = np.array([-0.15, -0.28, -0.22, -0.10, 0.25, 0.22, 0.18, 0.005])
        surf = sec.eval_surface(x0)
        seed = rng.standard_normal(surf.shape)
        vjp = sec.vjp(x0, seed)

        eps = 1e-7
        fd = np.zeros_like(x0)
        for i in range(len(x0)):
            dx = np.zeros_like(x0)
            dx[i] = eps
            fd[i] = np.sum(seed * (sec.eval_surface(x0 + dx) - sec.eval_surface(x0 - dx))) / (2.0 * eps)
        assert np.allclose(vjp, fd, atol=1e-9, rtol=1e-9)

    # Check thickness_constraint gradient vs FD
    sec2 = CamberThicknessCST(3, 3, chord=0.18, n_points=25)
    x2 = np.array([-0.12, -0.25, -0.10, 0.22, 0.19, 0.24, 0.004])
    _, grad = sec2.thickness_constraint(x2)
    eps = 1e-7
    fd_g = np.zeros_like(x2)
    for i in range(len(x2)):
        dx = np.zeros_like(x2)
        dx[i] = eps
        m_p, _ = sec2.thickness_constraint(x2 + dx)
        m_m, _ = sec2.thickness_constraint(x2 - dx)
        fd_g[i] = (m_p - m_m) / (2.0 * eps)
    assert np.allclose(grad, fd_g, atol=1e-9, rtol=1e-9)

    # Check composition inside MultiElementWingParam
    e1 = CamberThicknessCST(4, 3, chord=0.18, n_points=12, span_stations=[-0.2, 0.2])
    e2 = CamberThicknessCST(4, 3, chord=0.115, n_points=12, span_stations=[-0.2, 0.2])
    rig = MultiElementWingParam([e1, e2], np.zeros((2, 3)))
    x_rig = np.r_[
        [-0.1, -0.2, -0.2, -0.08, 0.24, 0.24, 0.22, 0.004, -0.14, 0.06, 0.0],
        [-0.15, -0.3, -0.25, -0.1, 0.22, 0.22, 0.20, 0.004, -0.28, 0.10, -0.19],
    ]
    pts = rig.eval_surface(x_rig)
    seed_r = rng.standard_normal(pts.shape)
    vjp_r = rig.vjp(x_rig, seed_r)
    fd_r = np.zeros_like(x_rig)
    for i in range(len(x_rig)):
        dx = np.zeros_like(x_rig)
        dx[i] = eps
        fd_r[i] = np.sum(seed_r * (rig.eval_surface(x_rig + dx) - rig.eval_surface(x_rig - dx))) / (2.0 * eps)
    assert np.allclose(vjp_r, fd_r, atol=1e-8, rtol=1e-8)
