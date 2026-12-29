"""Phase 2 tests: IHC assembly, free-stream preservation, fringe flux balance, & dW/dxr adjoint."""

from __future__ import annotations

import numpy as np

from fsae_aero.budget import BudgetManager
from fsae_aero.overset import (
    ACTIVE,
    HOLE,
    RECEPTOR,
    OversetCoupledACSolver,
    OversetZone,
    apply_fringe_flux_correction,
    assemble_overset,
    build_interpolation_operator,
    overset_steady_solve,
)
from fsae_aero.overset.interpolation import recompute_weights


def _uniform_box_zone(
    name: str,
    origin: tuple[float, float, float],
    shape: tuple[int, int, int],
    dx: float,
    *,
    priority: int = 0,
    with_farfield: bool = False,
    mark_outer_receptors: bool = False,
    internal_wall_box: tuple[int, int, int, int, int, int] | None = None,
) -> OversetZone:
    """Create a uniform Cartesian hex OversetZone compatible with kernels._ac_faces."""
    nx, ny, nz = shape
    n_cells = nx * ny * nz
    idx_grid = np.arange(n_cells).reshape(nx, ny, nz)
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    orig = np.asarray(origin, dtype=float)
    centers = orig + dx * (np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]) + 0.5)
    dx_arr = np.full(n_cells, dx, dtype=float)
    volumes = dx_arr**3

    solid = np.zeros((nx, ny, nz), dtype=bool)
    if internal_wall_box is not None:
        i0, i1, j0, j1, k0, k1 = internal_wall_box
        solid[i0:i1, j0:j1, k0:k1] = True

    fi_l, fj_l, fd_l = [], [], []
    # X faces (+1)
    m = (~solid[:-1, :, :]) & (~solid[1:, :, :])
    u, v = idx_grid[:-1, :, :][m], idx_grid[1:, :, :][m]
    fi_l.append(u); fj_l.append(v); fd_l.append(np.full(len(u), 1, dtype=np.int32))
    # Y faces (+2)
    m = (~solid[:, :-1, :]) & (~solid[:, 1:, :])
    u, v = idx_grid[:, :-1, :][m], idx_grid[:, 1:, :][m]
    fi_l.append(u); fj_l.append(v); fd_l.append(np.full(len(u), 2, dtype=np.int32))
    # Z faces (+3)
    m = (~solid[:, :, :-1]) & (~solid[:, :, 1:])
    u, v = idx_grid[:, :, :-1][m], idx_grid[:, :, 1:][m]
    fi_l.append(u); fj_l.append(v); fd_l.append(np.full(len(u), 3, dtype=np.int32))

    fi = np.concatenate(fi_l)
    fj = np.concatenate(fj_l)
    fdir = np.concatenate(fd_l)
    farea = np.full(len(fi), dx * dx, dtype=float)
    metrics = np.column_stack([farea, np.full(len(fi), dx), np.full(len(fi), 0.005)])

    boundary: list[tuple[np.ndarray, np.ndarray]] = []
    if with_farfield:
        faces_b = [
            idx_grid[0, :, :].ravel(),
            idx_grid[-1, :, :].ravel(),
            idx_grid[:, 0, :].ravel(),
            idx_grid[:, -1, :].ravel(),
            idx_grid[:, :, 0].ravel(),
            idx_grid[:, :, -1].ravel(),
        ]
        boundary = [(ids, np.full(len(ids), dx * dx, dtype=float)) for ids in faces_b]

    outer_rec = None
    if mark_outer_receptors:
        outer = (
            (ix == 0)
            | (ix == nx - 1)
            | (iy == 0)
            | (iy == ny - 1)
            | (iz == 0)
            | (iz == nz - 1)
        )
        outer_rec = np.flatnonzero(outer.ravel() & (~solid.ravel()))

    wall_faces = None
    wdist = np.full(n_cells, 1e9, dtype=float)
    if internal_wall_box is not None:
        wc, wn, wd, wa = [], [], [], []
        i0, i1, j0, j1, k0, k1 = internal_wall_box
        # Fluid cells adjacent to solid box faces (normal points fluid -> solid)
        pairs = [
            (idx_grid[i0 - 1, j0:j1, k0:k1].ravel(), (1.0, 0.0, 0.0)),
            (idx_grid[i1, j0:j1, k0:k1].ravel(), (-1.0, 0.0, 0.0)),
            (idx_grid[i0:i1, j0 - 1, k0:k1].ravel(), (0.0, 1.0, 0.0)),
            (idx_grid[i0:i1, j1, k0:k1].ravel(), (0.0, -1.0, 0.0)),
            (idx_grid[i0:i1, j0:j1, k0 - 1].ravel(), (0.0, 0.0, 1.0)),
            (idx_grid[i0:i1, j0:j1, k1].ravel(), (0.0, 0.0, -1.0)),
        ]
        for ids, nvec in pairs:
            wc.append(ids)
            wn.append(np.broadcast_to(nvec, (len(ids), 3)))
            wd.append(np.full(len(ids), 0.5 * dx))
            wa.append(np.full(len(ids), dx * dx))
        wall_faces = {
            "cell": np.concatenate(wc),
            "normal": np.vstack(wn),
            "distance": np.concatenate(wd),
            "area": np.concatenate(wa),
        }
        box_ctr = np.mean(centers[solid.ravel()], axis=0)
        wdist = np.linalg.norm(centers - box_ctr, axis=1)

    return OversetZone(
        name=name,
        centers=centers,
        volumes=volumes,
        dx=dx_arr,
        faces=(fi, fj, fdir, farea),
        metrics=metrics,
        boundary=boundary,
        wall_faces=wall_faces,
        outer_boundary_cells=outer_rec,
        wall_distance=wdist,
        solid_mask=solid.ravel() if internal_wall_box is not None else None,
        priority=priority,
        origin=orig,
    )


def test_overset_ihc_freestream_and_fringe_flux_conservation() -> None:
    """Verify IHC classification (0 orphans), linear field exactness, and flux conservation."""
    bg = _uniform_box_zone(
        "background", (-0.96, -0.96, 0.0), (12, 12, 12), dx=0.16, priority=0, with_farfield=True
    )
    fg = _uniform_box_zone(
        "wing_patch",
        (-0.56, -0.56, 0.32),
        (14, 14, 14),
        dx=0.08,
        priority=10,
        mark_outer_receptors=True,
    )
    asm = assemble_overset([bg, fg], double_fringe=True)
    assert asm.orphan_count == 0
    assert (asm.iblank[0] == HOLE).sum() > 0
    assert (asm.iblank[0] == RECEPTOR).sum() > 0
    assert (asm.iblank[1] == ACTIVE).sum() > 0
    assert (asm.iblank[1] == RECEPTOR).sum() > 0

    interp = build_interpolation_operator([bg, fg], asm)
    # Test exact linear field reproduction across W: u(x) = a + B x
    plan = BudgetManager("auto").plan(n_cells=16, level=3, p=1)
    cfg = {"speed": 20.0, "ground_speed": 20.0, "rho": 1.225, "mu": 1.81e-5, "steps": 12, "farfield": True}
    solver = OversetCoupledACSolver([bg, fg], cfg, plan, flux_correction=False)

    def lin_fn(pts: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                3.5 + 1.2 * pts[:, 0] - 0.7 * pts[:, 1],
                20.0 + 0.5 * pts[:, 2],
                -0.4 * pts[:, 0] + 0.9 * pts[:, 1],
                0.3 * pts[:, 2] - 0.2 * pts[:, 0],
            ]
        )

    flat = solver.pack_state([lin_fn(bg.centers), lin_fn(fg.centers)])
    ex_vals = interp.W[interp.receptor_global] @ flat
    err_lin = np.max(np.abs(ex_vals - flat[interp.receptor_global]))
    assert err_lin < 1e-11, f"Linear field reproduction error={err_lin}"

    # Free-stream preservation in forward explicit solver
    res_fs = solver.forward()
    assert res_fs["orphan_count"] == 0
    max_vel_drift = max(
        float(np.max(np.abs(st[solver.assembly.iblank[zi] == ACTIVE, 1] - 20.0)))
        for zi, st in enumerate(solver.states)
    )
    assert max_vel_drift < 1e-11

    # Tang/Chandar fringe mass-flux conservation test
    u_fr = np.random.default_rng(7).normal(0.0, 2.0, size=(24, 3))
    n_fr = np.tile([1.0, 0.0, 0.0], (24, 1))
    a_fr = np.full(24, 0.01)
    u_corr = apply_fringe_flux_correction(u_fr, n_fr, a_fr)
    net_flux = abs(float(np.sum((u_corr * n_fr).sum(1) * a_fr)))
    assert net_flux < 1e-13


def test_overset_coupled_steady_and_dw_dxr_adjoint_fd() -> None:
    """Verify two-zone steady solve and exact dW/dx_r rigid-translation adjoint vs FD."""
    plan = BudgetManager("auto").plan(n_cells=16, level=3, p=1)
    cfg = {
        "speed": 15.0,
        "ground_speed": 15.0,
        "rho": 1.225,
        "mu": 1.81e-5,
        "steps": 30,
        "farfield": True,
        "tolerance": 1e-9,
    }

    def solve_zone_dz(dz: float, freeze_from: OversetCoupledACSolver | None = None) -> tuple[float, np.ndarray | None, OversetCoupledACSolver]:
        bg = _uniform_box_zone(
            "bg", (-0.64, -0.64, 0.0), (8, 8, 8), dx=0.16, priority=0, with_farfield=True
        )
        fg = _uniform_box_zone(
            "fg",
            (-0.32, -0.32, 0.32 + dz),
            (8, 8, 8),
            dx=0.08,
            priority=10,
            mark_outer_receptors=True,
            internal_wall_box=(3, 5, 3, 5, 3, 5),
        )
        sol = OversetCoupledACSolver([bg, fg], cfg, plan, flux_correction=False)
        if freeze_from is not None:
            sol.assembly = freeze_from.assembly
            sol.interp = recompute_weights([bg, fg], freeze_from.interp)
        st = overset_steady_solve(sol, 60.0, linear_solver="direct")
        assert st["converged"]
        drag = float(sol.forces()[0])
        if dz == 0.0:
            grad = sol.rigid_translation_gradient([1.0, 0.0, 0.0], moving_zone_idx=1, linear_solver="direct")
            return drag, grad["grad_translation"], sol
        return drag, None, sol

    j0, adj_grad, base_sol = solve_zone_dz(0.0)
    assert adj_grad is not None and np.isfinite(j0) and j0 > 0.0
    h = 2e-4
    jp, _, _ = solve_zone_dz(h, freeze_from=base_sol)
    jm, _, _ = solve_zone_dz(-h, freeze_from=base_sol)
    fd_dz = (jp - jm) / (2.0 * h)
    adj_dz = float(adj_grad[2])
    rel_err = abs(adj_dz - fd_dz) / max(abs(fd_dz), 1e-8)
    assert rel_err < 1e-3, f"Overset adjoint dz={adj_dz:.6e} vs FD dz={fd_dz:.6e}"
