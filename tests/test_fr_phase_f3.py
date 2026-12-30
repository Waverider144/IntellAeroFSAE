"""Phase F3 tests: batched OrderBucket[p] octree FR, high-order Overset FR + SlidingMortar, and MPI HPAdaptiveACFRSolver."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from fsae_aero import compat
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.overset import (
    HighOrderOversetFRCoupler,
    SlidingWheelFRCoupler,
    make_curved_hex_collar_mesh,
)
from fsae_aero.parallel import DistributedHPACFRSolver
from fsae_aero.physics import HPACFRConfig, HPAdaptiveACFRSolver


def _box_surface(cx: float = 0.5, cy: float = 0.5, cz: float = 0.5, h: float = 0.12) -> ingest.Surface:
    v = np.array(
        [
            [cx - h, cy - h, cz - h],
            [cx + h, cy - h, cz - h],
            [cx + h, cy + h, cz - h],
            [cx - h, cy + h, cz - h],
            [cx - h, cy - h, cz + h],
            [cx + h, cy - h, cz + h],
            [cx + h, cy + h, cz + h],
            [cx - h, cy + h, cz + h],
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
        ],
        dtype=int,
    )
    return ingest.from_triangles(v[idx], "box")


def _make_mixed_hp_octree() -> tuple[list, np.ndarray]:
    base = compat.octree.make_uniform_octree(1)  # 8 octants
    refined: list = []
    for cid_parent, o in enumerate(base):
        if cid_parent in (0, 3):
            refined.extend(compat.octree.refine_octant_iso(o))
        else:
            refined.append(o)
    octs = compat.amr_balance.sort_octants_morton(compat.amr_balance.balance_2to1_face(refined))
    orders = np.array([3 if (i % 3 == 0) else 2 for i in range(len(octs))], dtype=np.int32)
    return octs, orders


def test_octree_fr_batched_rhs_exact_parity_and_speedup():
    """Verify batched OrderBucket[p] _eval_rhs_octree matches element-wise stencil to < 1e-13."""
    octs, orders = _make_mixed_hp_octree()
    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=4,
        nu=0.03,
        zeta=5.0,
        u_ref=1.5,
        bc_types=("inlet", "outlet", "slip", "slip", "wall", "farfield"),
        inlet_vel=(1.5, 0.1, 0.0),
        ground_speed=1.2,
        ibm_eta=0.05,
        ibm_eps=0.18,
    )
    solver = HPAdaptiveACFRSolver(cfg, mode="octree", octants=octs, orders=orders)
    solver.attach_sdf(SignedDistanceField(_box_surface(), eps=0.18), eps=0.18)

    rng = np.random.default_rng(11)
    for e in range(solver.n_elem):
        solver.states[e] += 0.08 * rng.normal(size=solver.states[e].shape)

    r_batched = solver.eval_steady_residual()
    max_diff = 0.0
    for e in range(solver.n_elem):
        r_local = solver.eval_local_steady_residual(solver.states, e)[e]
        diff = float(np.max(np.abs(r_batched[e] - r_local)))
        if diff > max_diff:
            max_diff = diff
    assert max_diff < 1e-13, f"Batched vs element-wise residual mismatch: {max_diff:.3e}"

    # Benchmark 64-element p=2 octree RHS (< 25 ms/eval)
    cfg_bench = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=3,
        init_level=2,
        max_level=2,
        nu=0.02,
        bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
    )
    s_bench = HPAdaptiveACFRSolver(cfg_bench, mode="octree")
    for e in range(s_bench.n_elem):
        s_bench.states[e] += 0.02 * rng.normal(size=s_bench.states[e].shape)
    t0 = time.perf_counter()
    for _ in range(10):
        s_bench.eval_rhs()
    per_eval = (time.perf_counter() - t0) / 10.0
    assert per_eval < 0.025, f"Batched 64-elem p=2 eval_rhs too slow: {per_eval*1000:.2f} ms"


def test_high_order_overset_fr_freestream_poly_and_sliding_wheel():
    """Verify p=2 Octree<->CurvedHex Overset FR (0 orphans, FSP, exact p=2 poly) and SlidingMortar."""
    bg_cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=3,
        init_level=2,
        max_level=2,
        nu=0.01,
        zeta=8.0,
        u_ref=1.5,
        bc_types=("farfield",) * 6,
        inlet_vel=(1.5, -0.2, 0.1),
        p_out=0.25,
    )
    bg = HPAdaptiveACFRSolver(bg_cfg, mode="octree")

    # Affinely sheared non-axis-aligned foreground block inside [0.22, 0.78]^3
    # so p=2 physical-space polynomials lie strictly inside the p=2 reference basis,
    # while testing non-Cartesian curved-hex geometry metrics.
    def _shear_warp(xyz: np.ndarray) -> np.ndarray:
        out = xyz.copy()
        out[..., 0] += 0.08 * (xyz[..., 1] - 0.5)
        out[..., 2] += 0.06 * (xyz[..., 0] - 0.5)
        return out

    fg_mesh = make_curved_hex_collar_mesh(
        origin=(0.24, 0.24, 0.24),
        size=(0.52, 0.52, 0.52),
        n_xyz=(2, 2, 2),
        order=2,
        bc_types=("farfield",) * 6,
        node_type="gauss",
        warp_fn=_shear_warp,
    )
    fg_cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=3,
        nu=0.01,
        zeta=8.0,
        u_ref=1.5,
        bc_types=("farfield",) * 6,
        inlet_vel=(1.5, -0.2, 0.1),
        p_out=0.25,
        backend="numpy",
    )
    fg = HPAdaptiveACFRSolver(fg_cfg, mode="curved_hex", dg_mesh=fg_mesh)

    coupler = HighOrderOversetFRCoupler(bg, [fg], hole_margin=0.01)
    assert coupler.orphan_count == 0
    assert len(coupler.bg_hole_elems) > 0

    # 1. Exact freestream preservation over coupled steps
    res_fs = coupler.forward(n_steps=3)
    assert res_fs["residual"] < 1e-12, f"Overset freestream violation: {res_fs['residual']:.3e}"

    # 2. Exact degree-2 polynomial transfer in both directions (Octree <-> CurvedHex)
    def _poly2(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        q0 = 0.25 + 0.4 * x * x - 0.3 * y * z + 0.1 * x - 0.2 * z
        q1 = 1.50 + 0.2 * x * y + 0.15 * z * z - 0.1 * y
        q2 = -0.20 + 0.25 * y * y - 0.35 * x * z
        q3 = 0.10 + 0.15 * x * z + 0.20 * y - 0.05 * x * x
        return np.stack((q0, q1, q2, q3), axis=0)

    bg.set_initial_condition(_poly2)
    fg.set_initial_condition(_poly2)

    fg_rec_vals = coupler.interpolate_bg_to_fg(apply_to_fg_bcs=False)[0]
    for (e_f, f_f), vals in fg_rec_vals.items():
        xyz_e = fg.dg_mesh.xyz[e_f]
        r = fg.dg_mesh.rL if (f_f % 2 == 0) else fg.dg_mesh.rR
        if f_f in (0, 1):
            fpts = np.einsum("i,ijkd->jkd", r, xyz_e)
        elif f_f in (2, 3):
            fpts = np.einsum("j,ijkd->ikd", r, xyz_e)
        else:
            fpts = np.einsum("k,ijkd->ijd", r, xyz_e)
        exact_face = _poly2(fpts[..., 0], fpts[..., 1], fpts[..., 2])
        err_bf = float(np.max(np.abs(vals - exact_face)))
        assert err_bf < 1e-12, f"bg->fg poly2 error too high: {err_bf:.3e}"

    bg_hole_vals = coupler.interpolate_fg_to_bg(apply_to_bg_state=False)
    for bg_e, vals in bg_hole_vals.items():
        xyz_b = bg.elem_xyz(bg_e)
        exact_b = _poly2(xyz_b[..., 0], xyz_b[..., 1], xyz_b[..., 2])
        err_fb = float(np.max(np.abs(vals - exact_b)))
        assert err_fb < 1e-12, f"fg->bg curved poly2 error too high: {err_fb:.3e}"

    # 3. Coupled evolution of a smooth perturbation
    def _bump(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2
        amp = 0.05 * np.exp(-25.0 * r2)
        return np.stack((0.25 + amp, 1.5 + 0.5 * amp, -0.2 - 0.3 * amp, 0.1 + 0.2 * amp), axis=0)

    bg.set_initial_condition(_bump)
    fg.set_initial_condition(_bump)
    res_ev = coupler.forward(n_steps=3)
    assert math.isfinite(res_ev["residual"])

    # 4. SlidingWheelFRCoupler rotating wheel conservation test
    rotor_th = np.linspace(0.0, 2.0 * math.pi, 17)
    stator_th = np.linspace(0.0, 2.0 * math.pi, 25)
    wheel = SlidingWheelFRCoupler(rotor_th, stator_th, omega=42.0, radius=0.3185)
    flux_rotor = np.sin(np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)) + 2.0
    for t_val in (0.0, 0.13, 0.37):
        ri, si = wheel.project_flux(flux_rotor, t_val, backend="native_cpu", paired=False)
        cerr = wheel.conservation_error(ri, si)
        assert cerr < 1e-13, f"SlidingWheel conservation error at t={t_val}: {cerr:.3e}"


def test_distributed_hp_ac_fr_serial_and_mpi_parity():
    """Verify DistributedHPACFRSolver (np=1 and mpirun -np 2) matches serial HPAdaptiveACFRSolver to < 1e-12."""
    octs, orders = _make_mixed_hp_octree()
    surf = _box_surface(0.5, 0.5, 0.5, 0.12)
    sdf = SignedDistanceField(surf, eps=0.18)
    cfg = HPACFRConfig(
        p_init=2,
        p_min=2,
        p_max=4,
        nu=0.02,
        zeta=6.0,
        u_ref=1.4,
        ref_area=0.1,
        bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
        inlet_vel=(1.4, 0.0, 0.0),
        ibm_eta=0.05,
        ibm_eps=0.18,
    )

    def _ic(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        bump = 0.03 * np.sin(2.0 * math.pi * x) * np.cos(2.0 * math.pi * y)
        return np.stack((bump, 1.4 + 0.02 * np.cos(2.0 * math.pi * z), 0.1 * bump, -0.05 * bump), axis=0)

    serial = HPAdaptiveACFRSolver(cfg, mode="octree", octants=octs, orders=orders)
    serial.attach_sdf(sdf, eps=0.18)
    serial.set_initial_condition(_ic)
    res_s1 = serial.forward(n_steps=4)
    rep_s = serial.adapt_hp(indicator_field="speed", dorfler_theta=0.45, smoothness_threshold=0.2)
    res_s2 = serial.forward(n_steps=2)
    int_s = serial.total_integral()

    # Single-rank distributed check
    dist1 = DistributedHPACFRSolver(cfg, octants=octs, orders=orders, sdf=sdf)
    dist1.set_initial_condition(_ic)
    res_d1 = dist1.forward(n_steps=4)
    rep_d1 = dist1.adapt_hp(indicator_field="speed", dorfler_theta=0.45, smoothness_threshold=0.2)
    res_d1_post = dist1.forward(n_steps=2)
    int_d1 = dist1.total_integral()
    assert abs(res_d1["residual"] - res_s1["residual"]) < 1e-13
    assert abs(res_d1_post["residual"] - res_s2["residual"]) < 1e-13
    assert rep_d1.order_histogram == rep_s.order_histogram
    assert np.allclose(int_d1, int_s, rtol=1e-13, atol=1e-13)

    # Subprocess mpirun -np 2 exact parity check
    repo_root = Path(__file__).resolve().parents[1]
    script = """
import json, math, sys
import numpy as np
from fsae_aero import compat
from fsae_aero.geometry import ingest
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.parallel import DistributedHPACFRSolver
from fsae_aero.physics import HPACFRConfig

base = compat.octree.make_uniform_octree(1)
refined = []
for cid, o in enumerate(base):
    if cid in (0, 3):
        refined.extend(compat.octree.refine_octant_iso(o))
    else:
        refined.append(o)
octs = compat.amr_balance.sort_octants_morton(compat.amr_balance.balance_2to1_face(refined))
orders = np.array([3 if (i % 3 == 0) else 2 for i in range(len(octs))], dtype=np.int32)

h = 0.12; cx = cy = cz = 0.5
v = np.array([[cx-h,cy-h,cz-h],[cx+h,cy-h,cz-h],[cx+h,cy+h,cz-h],[cx-h,cy+h,cz-h],[cx-h,cy-h,cz+h],[cx+h,cy-h,cz+h],[cx+h,cy+h,cz+h],[cx-h,cy+h,cz+h]], float)
idx = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]], int)
sdf = SignedDistanceField(ingest.from_triangles(v[idx], "box"), eps=0.18)

cfg = HPACFRConfig(
    p_init=2, p_min=2, p_max=4, nu=0.02, zeta=6.0, u_ref=1.4, ref_area=0.1,
    bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
    inlet_vel=(1.4, 0.0, 0.0), ibm_eta=0.05, ibm_eps=0.18,
)
def _ic(x, y, z):
    bump = 0.03 * np.sin(2.0 * math.pi * x) * np.cos(2.0 * math.pi * y)
    return np.stack((bump, 1.4 + 0.02 * np.cos(2.0 * math.pi * z), 0.1 * bump, -0.05 * bump), axis=0)

sol = DistributedHPACFRSolver(cfg, octants=octs, orders=orders, sdf=sdf)
sol.set_initial_condition(_ic)
r1 = sol.forward(n_steps=4)
rep = sol.adapt_hp(indicator_field="speed", dorfler_theta=0.45, smoothness_threshold=0.2)
r2 = sol.forward(n_steps=2)
tot = sol.total_integral()
if sol.rank == 0:
    print("PARITY_JSON:" + json.dumps({
        "res1": r1["residual"],
        "res2": r2["residual"],
        "cd": r2["CD"],
        "cl": r2["CL"],
        "integral": tot.tolist(),
        "n_global": sol.n_global,
        "orders": {str(k): v for k, v in rep.order_histogram.items()},
        "cons_err": rep.conservation_error,
    }))
"""
    proc = subprocess.run(
        ["mpirun", "-np", "2", sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("PARITY_JSON:"):
            payload = json.loads(line.split("PARITY_JSON:", 1)[1])
            break
    assert payload is not None, f"Missing PARITY_JSON in stdout:\n{proc.stdout}\n{proc.stderr}"
    assert abs(payload["res1"] - res_s1["residual"]) < 1e-12
    assert abs(payload["res2"] - res_s2["residual"]) < 1e-12
    assert abs(payload["cd"] - res_s2["CD"]) < 1e-12
    assert abs(payload["cl"] - res_s2["CL"]) < 1e-12
    assert np.allclose(payload["integral"], int_s, rtol=1e-12, atol=1e-12)
    assert payload["n_global"] == rep_s.n_elem_after
    assert {int(k): v for k, v in payload["orders"].items()} == rep_s.order_histogram
    assert payload["cons_err"] < 1e-12
