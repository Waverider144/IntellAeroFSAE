"""Phase 3 tests: Multi-Strand Hex-BL generator, slot clipping, Jacobian positivity, & Overset coupling."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import ingest
from fsae_aero.geometry.hex_bl_gen import StrandHexBLConfig, generate_strand_hex_bl
from fsae_aero.overset import ACTIVE, RECEPTOR, OversetCoupledACSolver, OversetZone, assemble_overset


def _bg_box_zone(origin: tuple[float, float, float], shape: tuple[int, int, int], dx: float) -> OversetZone:
    nx, ny, nz = shape
    n = nx * ny * nz
    idx_g = np.arange(n).reshape(nx, ny, nz)
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    orig = np.asarray(origin, dtype=float)
    centers = orig + dx * (np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]) + 0.5)
    fi = np.concatenate([idx_g[:-1, :, :].ravel(), idx_g[:, :-1, :].ravel(), idx_g[:, :, :-1].ravel()])
    fj = np.concatenate([idx_g[1:, :, :].ravel(), idx_g[:, 1:, :].ravel(), idx_g[:, :, 1:].ravel()])
    fdir = np.concatenate([np.full(idx_g[:-1, :, :].size, 1, dtype=np.int32), np.full(idx_g[:, :-1, :].size, 2, dtype=np.int32), np.full(idx_g[:, :, :-1].size, 3, dtype=np.int32)])
    farea = np.full(len(fi), dx * dx, dtype=float)
    boundary = [(ids, np.full(len(ids), dx * dx, dtype=float)) for ids in (idx_g[0, :, :].ravel(), idx_g[-1, :, :].ravel(), idx_g[:, 0, :].ravel(), idx_g[:, -1, :].ravel(), idx_g[:, :, 0].ravel(), idx_g[:, :, -1].ravel())]
    return OversetZone("background", centers, np.full(n, dx**3), np.full(n, dx), (fi, fj, fdir, farea), np.column_stack([farea, np.full(len(fi), dx), np.full(len(fi), 0.005)]), boundary=boundary, priority=0, origin=orig)


def _box_tris(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> np.ndarray:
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


def test_strand_hex_bl_slot_clipping_and_positive_jacobian(tmp_path: Path) -> None:
    """Two-element wing with 12 mm narrow slot clips cleanly with det J > 0 everywhere."""
    # Mainplane z=[0.04, 0.08] and flap z=[0.092, 0.132] -> 12 mm narrow slot gap!
    main_tris = _box_tris(-0.18, 0.08, -0.25, 0.25, 0.040, 0.080)
    flap_tris = _box_tris(-0.04, 0.22, -0.25, 0.25, 0.092, 0.132)
    surf = ingest.from_triangles(
        np.concatenate([main_tris, flap_tris]), tags="front_wing", units="m", orient=True
    )
    cfg = StrandHexBLConfig(
        n_layers=6,
        first_layer_height=0.001,
        growth_ratio=1.25,
        max_thickness=0.025,
        sharp_angle_deg=45.0,
        slot_safety_margin=0.0012,
    )
    bl = generate_strand_hex_bl(surf, cfg)
    assert bl.qa["min_jacobian"] > 0.0
    assert bl.qa["mean_orthogonality"] > 0.7
    assert bl.qa["clipped_fraction"] > 0.0  # narrow 12 mm slot triggers clipping
    assert bl.qa["sharp_edges"] > 0
    assert np.all(bl.cell_volumes > 0.0)
    assert len(bl.outer_boundary_cells) == bl.qa["n_strands"]

    vtu_path = bl.write_bl_vtu(tmp_path / "front_wing_bl.vtu")
    assert vtu_path.is_file() and vtu_path.stat().st_size > 1000


def test_strand_hex_bl_overset_coupling_and_transform() -> None:
    """Foreground Strand Hex-BL couples with background octree with 0 orphans & moves rigidly."""
    wing_tris = _box_tris(-0.14, 0.14, -0.28, 0.28, 0.14, 0.22)
    surf = ingest.from_triangles(wing_tris, tags="front_wing", units="m", orient=True)
    bl_cfg = StrandHexBLConfig(
        n_layers=5,
        first_layer_height=0.003,
        growth_ratio=1.25,
        max_thickness=0.035,
    )
    bl = generate_strand_hex_bl(surf, bl_cfg)
    fg_zone = bl.to_overset_zone("front_wing_bl", priority=10)
    bg_zone = _bg_box_zone((-0.64, -0.64, 0.0), (8, 8, 8), dx=0.16)

    asm = assemble_overset([bg_zone, fg_zone], double_fringe=True)
    assert asm.orphan_count == 0
    assert (asm.iblank[1] == ACTIVE).sum() > 0
    assert (asm.iblank[1] == RECEPTOR).sum() == len(fg_zone.outer_boundary_cells)

    plan = BudgetManager("auto").plan(n_cells=16, level=3, p=1)
    cfg = {"speed": 20.0, "ground_speed": 20.0, "rho": 1.225, "mu": 1.81e-5, "steps": 25, "farfield": True}
    sol = OversetCoupledACSolver([bg_zone, fg_zone], cfg, plan)
    res = sol.forward()
    assert res["orphan_count"] == 0
    assert np.all(np.isfinite(res["forces"]))
    assert res["forces"][0] > 0.0

    # Verify rigid pitch + dz transform requires zero BL regeneration
    bl_pitched = bl.transform_rigid(pitch_deg=3.0, dz=-0.015)
    assert bl_pitched.qa["n_cells"] == bl.qa["n_cells"]
    fg2 = bl_pitched.to_overset_zone("front_wing_bl", priority=10)
    asm2 = assemble_overset([bg_zone, fg2], double_fringe=True)
    assert asm2.orphan_count == 0
