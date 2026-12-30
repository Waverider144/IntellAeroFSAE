"""Verification tests for Milestone 2 selective 3D mStrand, SDF auto-clipping & Cut-Cell Overset."""

from __future__ import annotations

import numpy as np

from fsae_aero.budget import BudgetManager
from fsae_aero.geometry import cutcell_builder as cb, drivaer_fastback
from fsae_aero.geometry.fsae_front_wing import build_fsae_front_wing
from fsae_aero.geometry.hex_bl_gen import StrandHexBLConfig, generate_strand_hex_bl
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.overset import (
    OversetCoupledACSolver,
    assemble_overset,
    cutcell_mesh_to_overset_zone,
)


def test_selective_3d_mstrand_implicit_and_clipping():
    wing = build_fsae_front_wing(span=0.50, ride_height=0.020)
    # Place ground ~10 mm below mainplane minimum so lower wing strands must clip
    cfg_exp = StrandHexBLConfig(
        n_layers=10,
        first_layer_height=0.0005,
        growth_ratio=1.35,
        max_thickness=0.045,
        include_tags=("mainplane", "flap1", "flap2"),
        ground_z=0.015,
        slot_safety_margin=0.002,
        implicit_coords=False,
    )
    cfg_imp = StrandHexBLConfig(
        n_layers=10,
        first_layer_height=0.0005,
        growth_ratio=1.35,
        max_thickness=0.045,
        include_tags=("mainplane", "flap1", "flap2"),
        ground_z=0.015,
        slot_safety_margin=0.002,
        implicit_coords=True,
    )
    bl_exp = generate_strand_hex_bl(wing, cfg_exp)
    bl_imp = generate_strand_hex_bl(wing, cfg_imp)

    assert bl_exp.qa["min_jacobian"] > 0.0
    assert bl_imp.qa["min_jacobian"] > 0.0
    assert bl_imp.qa["ground_clipped_faces"] > 0
    assert bl_imp.qa["n_cells"] == bl_exp.qa["n_cells"]
    # Implicit representation stores empty VTK coordinate/connectivity arrays -> >= 2.8x smaller
    assert len(bl_imp.points) == 0 and len(bl_imp.hexes_vtk) == 0
    assert bl_imp.memory_bytes() < 0.38 * bl_exp.memory_bytes()

    # Verify SDF obstacle auto-clipping on DrivAer mirrors against DrivAer body SDF
    car = drivaer_fastback.build_drivaer_fastback()
    car_sdf = SignedDistanceField(car)
    mirror_bl = generate_strand_hex_bl(
        car,
        StrandHexBLConfig(
            n_layers=6,
            first_layer_height=0.001,
            growth_ratio=1.25,
            max_thickness=0.03,
            include_tags=("mirrors",),
            implicit_coords=True,
        ),
        obstacle_sdfs=[car_sdf],
    )
    assert mirror_bl.qa["min_jacobian"] > 0.0
    assert mirror_bl.qa["n_cells"] > 0


def test_cutcell_mstrand_hybrid_overset_and_line_implicit_ar():
    wing = build_fsae_front_wing(span=0.40, ride_height=0.05)
    # High-aspect-ratio thin first cell (dy1 = 1e-4 m -> AR > 200 vs surface triangle size)
    bl = generate_strand_hex_bl(
        wing,
        StrandHexBLConfig(
            n_layers=6,
            first_layer_height=1e-4,
            growth_ratio=1.6,
            max_thickness=0.025,
            include_tags=("mainplane",),
            ground_z=0.0,
            implicit_coords=True,
        ),
    )
    bg_mesh = cb.build(
        wing,
        level=4,
        base_level=2,
        length=1.6,
        origin=(-0.5, -0.8, 0.0),
        enforce_2to1=True,
    )
    bg_zone = cutcell_mesh_to_overset_zone(bg_mesh, name="cutcell_bg", priority=0)
    fg_zone = bl.to_overset_zone(name="wing_mstrand", priority=10)

    asm = assemble_overset([bg_zone, fg_zone], double_fringe=True)
    assert asm.orphan_count == 0
    assert asm.zone_stats[1]["active"] > 0

    plan = BudgetManager("cpu").plan(bg_zone.n_cells + fg_zone.n_cells, steps=60)
    cfg = {
        "speed": 25.0,
        "ground_speed": 25.0,
        "steps": 30,
        "cfl": 0.6,
        "farfield": True,
        "tolerance": 1e-7,
        "reference_area": 0.08,
    }
    solver = OversetCoupledACSolver(
        [bg_zone, fg_zone],
        cfg,
        plan,
        local_timestep=True,
        line_implicit_strands=True,
        backend="native_cpu",
    )
    assert solver._strand_smoothers[1] is not None
    out = solver.solve(compute_grad=False) if hasattr(solver, "solve") else solver.forward()
    assert out["orphan_count"] == 0
    assert np.isfinite(out["residual"]) and out["residual"] < 0.5
    assert np.isfinite(out["forces"]).all()


def test_drivaer_conformal_sharp_fan_mstrand_closure():
    car = drivaer_fastback.build_drivaer_fastback(underbody="smooth")
    wheels_mask = np.asarray([str(tag) == "wheels" for tag in car.tags], dtype=bool)
    wheels_surf = type(car)(triangles=car.triangles[wheels_mask], tags=car.tags[wheels_mask])
    wheels_sdf = SignedDistanceField(wheels_surf)
    bl = generate_strand_hex_bl(
        car,
        StrandHexBLConfig(
            n_layers=10,
            first_layer_height=0.003,
            growth_ratio=1.35,
            max_thickness=0.16,
            include_tags=("body", "underbody", "mirrors"),
            ground_z=0.0,
            slot_safety_margin=0.002,
            implicit_coords=True,
        ),
        obstacle_sdfs=[wheels_sdf],
    )
    assert bl.qa["n_fan_stacks"] > 0
    assert bl.qa["max_rel_closure"] < 1e-12
    assert bl.qa["min_jacobian"] > 0.0
    pts, hexs = bl.materialize_vtk()
    assert len(pts) > 0 and len(hexs) == bl.qa["n_cells"]
