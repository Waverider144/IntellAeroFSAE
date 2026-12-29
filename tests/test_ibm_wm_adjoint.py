"""Phase 1 tests: Force-source-term WM-IBM, dirty CAD robustness, and smooth SDF adjoint."""

from __future__ import annotations

import numpy as np

from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.physics.ibm_ac_solver import IBMACSolver, build_background_octree
from fsae_aero.physics.ibm_adjoint import IBMAdjoint, ibm_steady_solve


def _box_surface(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> np.ndarray:
    """12 watertight triangles for an axis-aligned box."""
    v = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=float,
    )
    idx = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ]
    )
    return v[idx]


def test_ibm_full_cfl_stability_and_dirty_cad() -> None:
    """Verify eta=1e-10 pointwise-implicit stability and dirty non-watertight CAD handling."""
    tris = _box_surface(-0.18, 0.18, -0.25, 0.25, 0.08, 0.28)
    # Intentionally delete 2 triangles (~16.7%) to simulate non-watertight dirty CAD
    dirty_tris = tris[:-2]
    dirty_surf = ingest.from_triangles(dirty_tris, tags="body", units="m", orient=False)
    sdf = SignedDistanceField(dirty_surf)
    assert sdf.is_watertight is False

    mesh = build_background_octree(
        dirty_surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0)
    )
    assert np.all(mesh.alpha == 1.0)
    assert np.any(mesh.sdf_data["phi"] < 0.0)
    assert np.any(mesh.sdf_data["phi"] > 0.0)

    plan = BudgetManager("auto").plan(n_cells=16, level=3, p=1)
    cfg = {
        "speed": 20.0,
        "ground_speed": 20.0,
        "rho": 1.225,
        "mu": 1.81e-5,
        "steps": 45,
        "farfield": True,
        "cfl": 0.65,
        "tolerance": 1e-8,
        "ibm_eta": 1e-10,
        "ibm_wall_model": True,
    }
    ibm = IBMACSolver(mesh, sdf, cfg, plan, backend="native_cpu")
    res = ibm.forward()
    assert np.isfinite(res["residual"])
    assert np.all(np.isfinite(ibm.state))
    assert np.all(np.isfinite(res["forces"]))
    assert res["forces"][0] > 0.0  # positive streamwise drag
    assert len(ibm.band_ids) > 0
    shear = ibm.wall_model_shear(ibm.state)
    assert shear.shape == (len(ibm.band_ids), 3) and np.all(np.isfinite(shear))


def test_ibm_steady_solve_and_smooth_sdf_adjoint_fd() -> None:
    """Verify IBMAdjoint translation gradient matches central finite differences."""
    base_tris = _box_surface(-0.15, 0.15, -0.22, 0.22, 0.12, 0.30)
    surf = ingest.from_triangles(base_tris, tags="body", units="m", orient=False)
    sdf = SignedDistanceField(surf)
    mesh = build_background_octree(
        surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0)
    )
    plan = BudgetManager("auto").plan(n_cells=16, level=3, p=1)
    cfg = {
        "speed": 18.0,
        "ground_speed": 18.0,
        "rho": 1.225,
        "mu": 1.81e-5,
        "steps": 35,
        "farfield": True,
        "cfl": 0.6,
        "tolerance": 1e-9,
        "ibm_eta": 1e-4,
        "ibm_eps": 0.09,
        "ibm_wall_model": False,
        "farfield": True,
    }

    def solve_for_dz(dz: float) -> tuple[float, np.ndarray | None]:
        shifted = ingest.from_triangles(
            base_tris + np.array([0.0, 0.0, dz]), tags="body", units="m", orient=False
        )
        sdf_s = SignedDistanceField(shifted)
        mesh_s = build_background_octree(
            surf, level=4, base_level=2, length=1.6, origin=(-0.6, -0.8, 0.0), sdf=sdf_s
        )
        sol = IBMACSolver(mesh_s, sdf_s, cfg, plan, backend="native_cpu")
        sol.forward()
        st = ibm_steady_solve(sol, 60.0, linear_solver="direct")
        assert st["converged"]
        drag = float(sol.forces(sol.state)[0])
        if dz == 0.0:
            adj = IBMAdjoint(sol, linear_solver="direct")
            g = adj.surface_gradient([1.0, 0.0, 0.0])
            return drag, g["total_translation_grad"]
        return drag, None

    j0, adj_grad = solve_for_dz(0.0)
    assert adj_grad is not None and np.isfinite(j0)
    h = 1e-4
    jp, _ = solve_for_dz(h)
    jm, _ = solve_for_dz(-h)
    fd_dz = (jp - jm) / (2.0 * h)
    adj_dz = float(adj_grad[2])
    rel_err = abs(adj_dz - fd_dz) / max(abs(fd_dz), 1e-6)
    assert rel_err < 1e-3, f"adjoint dz={adj_dz:.6e} vs fd dz={fd_dz:.6e}"

    # Verify GMRES krylov mode also solves smoothly with WM-IBM active
    cfg_wm = dict(cfg, ibm_eta=1e-8, ibm_wall_model=True)
    sol_wm = IBMACSolver(mesh, sdf, cfg_wm, plan, backend="native_cpu")
    sol_wm.forward()
    st_wm = ibm_steady_solve(sol_wm, 60.0, linear_solver="gmres")
    assert st_wm["converged"]
    g_wm = IBMAdjoint(sol_wm, linear_solver="gmres").surface_gradient([1.0, 0.0, 1.0])
    assert np.all(np.isfinite(g_wm["grad_nodes"]))
