"""Phase R3 tests: near-field/Cogotti/Maskell drag decomposition, Sobolev smoother, and Delta Report."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fsae_aero.optim.sobolev_smoother import project_sensitivity_to_modes, sobolev_smooth_gradient
from fsae_aero.post.delta_report import generate_ab_delta_report
from fsae_aero.post.wake_drag import (
    ab_drag_delta,
    cogotti_micro_drag_plane,
    nearfield_drag_buildup,
)


def _cube_surface(p_fn) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 6 subdivided quad patches forming a closed watertight cube [0,1]x[-0.5,0.5]x[0,1]
    fc, fn, fa, pids = [], [], [], []
    n_sub = 4
    pts_1d = (np.arange(n_sub) + 0.5) / n_sub
    a, b = np.meshgrid(pts_1d, pts_1d, indexing="ij")
    d_area = (1.0 / n_sub) ** 2
    specs = [
        ("front_bumper", (1, 0), -1.0),
        ("rear_base", (1, 1), 1.0),
        ("left_side", (0, 0), -1.0),
        ("right_side", (0, 1), 1.0),
        ("underbody", (2, 0), -1.0),
        ("roof", (2, 1), 1.0),
    ]
    for name, (ax, side), sgn in specs:
        for u_v, v_v in zip(a.ravel(), b.ravel()):
            if ax == 1:  # x=0 or x=1 -> front/rear
                c = [float(side), float(u_v - 0.5), float(v_v)]
                n = [sgn, 0.0, 0.0]
            elif ax == 0:
                c = [float(u_v), float(-0.5 + side), float(v_v)]
                n = [0.0, sgn, 0.0]
            else:
                c = [float(u_v), float(v_v - 0.5), float(side)]
                n = [0.0, 0.0, sgn]
            fc.append(c)
            fn.append(n)
            fa.append(d_area)
            pids.append(name)
    fc_arr = np.asarray(fc, dtype=float)
    fn_arr = np.asarray(fn, dtype=float)
    fa_arr = np.asarray(fa, dtype=float)
    p_arr = p_fn(fc_arr)
    tau = np.zeros((len(fc_arr), 3), dtype=float)
    tau[:, 0] = 2.0
    return fc_arr, fn_arr, fa_arr, p_arr, tau, np.asarray(pids)


def test_nearfield_buildup_p_ref_invariance_and_ab_delta(tmp_path: Path) -> None:
    fc, fn, fa, p_a, tau, pids = _cube_surface(lambda x: 100.0 * (1.0 - x[:, 0]))
    nf_a1 = nearfield_drag_buildup(
        fc, fn, fa, p_a, tau, pids, rho=1.225, u_inf=20.0, a_ref=1.0, p_ref=0.0, n_bins=20, outward_from_body=True
    )
    nf_a2 = nearfield_drag_buildup(
        fc, fn, fa, p_a, tau, pids, rho=1.225, u_inf=20.0, a_ref=1.0, p_ref=42.5, n_bins=20, outward_from_body=True
    )
    assert np.isclose(nf_a1["Cd_total"], nf_a2["Cd_total"], atol=1e-12)
    assert np.isclose(
        sum(p["Cd"] for p in nf_a1["parts"].values()), nf_a1["Cd_cumulative"][-1], atol=1e-12
    )

    # Variant B lowers front pressure drag
    p_b = np.where(fc[:, 0] < 0.1, 80.0, p_a)
    nf_b = nearfield_drag_buildup(
        fc, fn, fa, p_b, tau, pids, rho=1.225, u_inf=20.0, a_ref=1.0, p_ref=0.0, n_bins=20, outward_from_body=True
    )
    delta = ab_drag_delta(
        nf_a1, nf_b, sigma_a=0.0005, sigma_b=0.0005, a_ref=1.0, wltp_exp_delta_cda=nf_b["Cd_total"] - nf_a1["Cd_total"]
    )
    assert delta["delta_Cd"] < 0.0
    assert delta["statistically_significant"] is True
    assert delta["wltp_r154_pass"] is True
    assert delta["waterfall"][0]["part"] == "front_bumper"

    md_p, js_p = generate_ab_delta_report(delta, tmp_path)
    assert md_p.exists() and js_p.exists()
    assert "front_bumper" in md_p.read_text(encoding="utf-8")


def test_cogotti_micro_drag_and_maskell_fft_vortex_drag() -> None:
    ny, nz = 64, 64
    y = np.linspace(-2.0, 2.0, ny)
    z = np.linspace(-2.0, 2.0, nz)
    yy, zz = np.meshgrid(y, z, indexing="ij")
    u_inf, rho, a_ref = 30.0, 1.225, 1.0

    # Lamb-Oseen counter-rotating vortex pair + Gaussian total-pressure wake deficit
    rc = 0.25
    gam = 6.0
    v = np.zeros_like(yy)
    w = np.zeros_like(yy)
    for y0, sgn in ((-0.5, 1.0), (0.5, -1.0)):
        r2 = (yy - y0) ** 2 + zz**2
        fac = sgn * (gam / (2.0 * np.pi)) * (1.0 - np.exp(-r2 / rc**2)) / np.maximum(r2, 1e-8)
        v += -fac * zz
        w += fac * (yy - y0)

    r2_c = yy**2 + zz**2
    u = u_inf * (1.0 - 0.55 * np.exp(-r2_c / 0.18))
    p = -0.5 * rho * (v**2 + w**2)

    wk = cogotti_micro_drag_plane(y, z, u, v, w, p, rho=rho, u_inf=u_inf, a_ref=a_ref)
    assert wk["Cd_wake"] > 0.0
    assert wk["high_loss_core_fraction"] > 0.0
    assert wk["Cd_maskell_vortex"] > 0.0
    # Maskell FFT integral must agree closely with direct cross-flow kinetic energy
    assert np.isclose(wk["Cd_maskell_vortex"], wk["Cd_vortex_ke"], rtol=0.08)


def test_sobolev_surface_smoother_and_mode_projection() -> None:
    # Build planar subdivided triangle grid [0,1]x[0,1]
    nx, ny = 10, 10
    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny)])
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + (j + 1)
            d = i * ny + (j + 1)
            tris.append([a, b, c])
            tris.append([a, c, d])
    tris_arr = np.asarray(tris, dtype=int)

    # Smooth signal + checkerboard high-frequency noise
    idx_i = np.repeat(np.arange(nx), ny)
    idx_j = np.tile(np.arange(ny), nx)
    checker = ((-1.0) ** (idx_i + idx_j)) * 0.5
    g_raw = np.sin(np.pi * verts[:, 0]) * np.sin(np.pi * verts[:, 1]) + checker
    fixed = (verts[:, 0] == 0.0) | (verts[:, 0] == 1.0)

    g_smooth = sobolev_smooth_gradient(g_raw, verts, tris_arr, length_scale=0.15, fixed_mask=fixed)
    assert np.allclose(g_smooth[fixed], 0.0)
    # Strict descent inner product <g_tilde, g_raw> > 0 and high-frequency energy damped
    assert float(np.dot(g_smooth, g_raw)) > 0.0
    assert float(np.std(g_smooth - np.sin(np.pi * verts[:, 0]) * np.sin(np.pi * verts[:, 1]))) < float(np.std(checker))

    # CAD / tolerance projection
    areas = np.ones(len(verts)) / len(verts)
    modes = {"hood_flush": np.sin(np.pi * verts[:, 0]), "side_skirt": np.ones(len(verts))}
    proj = project_sensitivity_to_modes(
        g_smooth, areas, modes, std_devs={"hood_flush": 0.002, "side_skirt": 0.0005}
    )
    assert 0.0 <= proj["parametric_effectiveness"] <= 1.0
    assert proj["tolerance_sigma"] > 0.0
    assert len(proj["tolerance_ranking"]) == 2
