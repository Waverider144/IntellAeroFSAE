"""Small steady wing design problems for the Gate 3 regression."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree

from ..geometry import ingest
from ..optim import (
    CSTAirfoil,
    MultiElementWingParam,
    FFDCage,
    CompositeAeroStructParam,
    FRCoupledFSIAdjoint,
    FSAEAeroStructOptimizer,
    FSAEConstraintSet,
)
from ..physics.coupled_fsi import CoupledFRFSISolver
from .fastback import loft
from .report import write_vtu


def section(span):
    elements = []
    design = []
    widths = []
    for chord, angle, height, start in [
        (0.18, 0.16, 0.061, 0),
        (0.115, 0.29, 0.103, 0.19),
        (0.085, 0.38, 0.149, 0.316),
    ]:
        elements.append(
            CSTAirfoil(1, chord=chord, n_points=6, span_stations=[-span / 2, span / 2])
        )
        design.extend([0.27, -0.34, 0.006, -angle, height, -start])
        widths.extend([0.012, 0.012, 0, 0.009, 0.001, 0])
    param = MultiElementWingParam(elements, np.zeros((3, 3)))
    points = param.eval_surface(design)
    surface = ingest.from_triangles(
        np.vstack([loft(r) for r in points.reshape(3, 2, -1, 3)]), "front_wing"
    )
    return surface, param, design, widths


def dirty_wing(span):
    # Millimetre CAD export with repeated faces, mixed winding and a collapsed triangle.
    profile = np.array(
        [
            [0, 0.012],
            [0.046, 0],
            [0.26, 0.034],
            [0.334, 0.077],
            [0.334, 0.09],
            [0.08, 0.065],
            [0.021, 0.048],
        ]
    )
    rings = [
        [[x, y, z + 0.012 * (2 * y / span) ** 2] for x, z in profile]
        for y in np.linspace(-span / 2, span / 2, 6)
    ]
    t = loft(rings) * 1000
    t[::3] = t[::3, ::-1]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "front_wing.stl"
        with path.open("w") as stream:
            print("solid front_wing", file=stream)
            for triangle in np.vstack([t, t[:4], np.zeros((1, 3, 3))]):
                print("facet normal 0 0 0\nouter loop", file=stream)
                for v in triangle:
                    print("vertex", *v, file=stream)
                print("endloop\nendfacet", file=stream)
            print("endsolid", file=stream)
        return ingest.load(path, ride_height=None)


def problem(cfg, plan, backend="native_cpu", max_wall_sec=None):
    """Build FR-backed FSI-AD optimization problem."""
    if cfg["speed"] <= 0 or not cfg["fsi"].get("enabled", True):
        raise ValueError("optimization requires positive speed and enabled FSI")
    opts = cfg["optimization"]
    span = cfg["fsi"]["structure"]["span"]
    surface = dirty_wing(span)
    p_init = max(2, int(cfg.get("fr_order", 2)))
    default_init = 1 if backend != "cuda" else max(1, min(int(cfg["fsi"].get("level", 2)), 2))
    init_lvl = max(1, int(cfg.get("fr_init_level", default_init)))
    max_lvl = max(init_lvl, int(cfg.get("fr_max_level", init_lvl)))
    solver = CoupledFRFSISolver(
        cfg, plan, backend, surface=surface, p_init=p_init, init_level=init_lvl, max_level=max_lvl
    )
    v = solver.reference
    param = FFDCage(v, [v.min(0), v.max(0)], (3, 2, 1), symmetry_axis=1)
    design = [0.0] * param.n_design
    widths = [0.0, 0.0, 0.002] * (param.n_design // 3)
    composite = CompositeAeroStructParam(param, 1, powers=3)
    model = FRCoupledFSIAdjoint(
        solver, composite, rear_area=opts["rear_area"], max_wall_sec=max_wall_sec
    )
    x = np.r_[design, 0.85]
    radius = np.r_[widths, 0.14]
    return model, x, np.column_stack((x - radius, x + radius))


def optimize(cfg, plan, backend, *, output=None, max_wall_sec=None):
    """Run FR-backed wing optimization."""
    default_init = 1 if backend != "cuda" else max(1, min(int(cfg.get("fsi", {}).get("level", 2)), 2))
    init_lvl = max(1, int(cfg.get("fr_init_level", default_init)))
    max_lvl = max(init_lvl, int(cfg.get("fr_max_level", init_lvl)))
    return run_fr_wing_optimization(
        cfg,
        plan,
        backend,
        p_init=max(2, int(cfg.get("fr_order", 2))),
        init_level=init_lvl,
        max_level=max_lvl,
        maxiter=min(int(cfg.get("optimization", {}).get("maxiter", 3)), 4 if backend != "cuda" else 12),
        max_wall_sec=max_wall_sec,
        output=output,
    )


def report(folder, s, data):
    """Export the final deformed triangulation and pressure projection."""
    folder.mkdir(parents=True, exist_ok=True)
    cp = s.surface_cp()
    vtu = write_vtu(
        folder / "wing.vtu",
        s.vertices,
        s.triangles,
        point_data={"displacement_m": s.vertices - s.reference},
        cell_data={"Cp": cp},
    )
    title = (
        "Three-element section" if data["demo"] == "2d" else "Front wing from dirty STL"
    )
    svg = folder / "wing.svg"
    x, y, z = s.vertices.T
    u = x + 0.42 * y
    v = z + 0.22 * y
    scale = min(660 / np.ptp(u), 215 / np.ptp(v))
    points = np.column_stack((40 + scale * (u - u.min()), 295 - scale * (v - v.min())))
    limit = max(abs(cp))
    shapes = []
    for i in y[s.triangles].mean(1).argsort()[::-1]:
        color = "#d45224" if cp[i] > 0 else "#176da4"
        coords = " ".join(f"{a:.2f},{b:.2f}" for a, b in points[s.triangles[i]])
        shapes.append(
            f'<polygon points="{coords}" fill="{color}" fill-opacity="{.2+.8*abs(cp[i])/limit:.3f}"><title>Cp {cp[i]:.4g}</title></polygon>'
        )
    svg.write_text(
        f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 355">
<rect width="760" height="355" fill="#f5f7fa"/>
<g font-family="sans-serif" fill="#17324c">
<text x="36" y="40" font-size="22" font-weight="bold">{title} · 30 m/s</text>
<g stroke="#19334d" stroke-width=".45">
{chr(10).join(shapes)}
</g>
<text x="36" y="332" font-size="15">Pressure coefficient   <tspan fill="#176da4">negative</tspan> / <tspan fill="#d45224">positive</tspan>     ·     peak |Cp| {limit:.3f}     ·     clearance {data['clearance_mm']:.2f} mm</text>
</g></svg>
"""
    )
    md = folder / "wing.md"
    lines = [
        f"# {title}",
        "",
        "![Deformed wing pressure](wing.svg)",
        "",
        "| Response | Initial | Final |",
        "|---|---:|---:|",
    ]
    for k, label in [
        ("CL*A", "CL A (m²)"),
        ("CD*A", "CD A (m²)"),
        ("%Front", "Front (%)"),
        ("deflection_200N_mm", "200 N pad (mm)"),
        ("droop_30mps_mm", "Droop (mm)"),
        ("stress", "Peak von Mises (Pa)"),
    ]:
        lines.append(f"| {label} | {data['initial'][k]:.5g} | {data['final'][k]:.5g} |")
    lines.extend(
        [
            "",
            f"Stress safety factor {data['SF']:.4g}. The rear axle has a fixed downforce area of {data['rear_area']} m².",
            "",
            "This coarse screening model uses an effective isotropic solid. Validate the laminate and loads independently before fabrication.",
            "",
            "[Open the deformed surface in ParaView](wing.vtu)",
            "",
        ]
    )
    md.write_text("\n".join(lines))
    return dict(markdown=str(md), svg=str(svg), vtu=str(vtu))


def run_fr_wing_optimization(
    cfg: dict,
    plan: dict,
    backend: str = "native_cpu",
    *,
    p_init: int = 2,
    init_level: int = 2,
    max_level: int = 3,
    maxiter: int = 3,
    max_wall_sec: float | None = None,
    output: str | Path | None = None,
) -> dict:
    """Run partitioned FSI-AD wing optimization backed by high-order ``HPAdaptiveACFRSolver`` (p >= 2)."""
    start = perf_counter()
    span = cfg["fsi"]["structure"]["span"]
    surface = dirty_wing(span)
    solver = CoupledFRFSISolver(
        cfg,
        plan,
        backend,
        surface=surface,
        p_init=max(2, int(p_init)),
        init_level=init_level,
        max_level=max_level,
    )
    v = solver.reference
    param = FFDCage(v, [v.min(0), v.max(0)], (3, 2, 1), symmetry_axis=1)
    composite = CompositeAeroStructParam(param, 1, powers=3)
    rear_area = float(cfg.get("optimization", {}).get("rear_area", 0.0))
    model = FRCoupledFSIAdjoint(
        solver, composite, rear_area=rear_area, max_wall_sec=max_wall_sec
    )
    x0 = np.r_[np.zeros(param.n_design), 0.85]
    radius = np.r_[np.tile([0.0, 0.0, 0.002], param.n_design // 3), 0.14]
    bounds = np.column_stack((x0 - radius, x0 + radius))
    limits = FSAEConstraintSet(
        droop_max_mm=8.0, h_min_mm=5.0, stress_allow=solver.wing.sigma_allow
    )
    scale = bounds[:, 1] - x0
    active = scale > 0
    initial_vals = None

    def design(z: np.ndarray) -> np.ndarray:
        trial = x0.copy()
        trial[active] += scale[active] * z
        return trial

    def responses(z: np.ndarray, compute_grad: bool):
        nonlocal initial_vals
        out = model(design(z), compute_grad=compute_grad)
        if not compute_grad:
            if initial_vals is None:
                initial_vals = dict(out)
            return dict(out, objective=out["objective"] * 1000.0)
        values, grad = out
        if initial_vals is None:
            initial_vals = dict(values)
        rows = {k: (g * scale)[active] for k, g in grad.items()}
        values_s = dict(values, objective=values["objective"] * 1000.0)
        rows["objective"] *= 1000.0
        return values_s, rows

    diff_cfg = cfg.get("differentiation", {})
    diff_enabled = bool(diff_cfg.get("enabled", True))
    diff_mode = str(diff_cfg.get("mode", "adjoint")) if diff_enabled else "off"

    if not diff_enabled or diff_mode == "off":
        final_vals = model(x0, compute_grad=False)
        margins, _ = limits.evaluate(final_vals)
        res_dict = {
            "backend": backend,
            "solver_kind": "fr_octree",
            "p_order": max(2, int(p_init)),
            "demo": cfg.get("optimization", {}).get("demo", "3d"),
            "rear_area": rear_area,
            "SF": float(solver.wing.sigma_allow / max(final_vals["stress"], 1e-12)),
            "clearance_mm": float(final_vals["h_front_mm"] - final_vals["droop_30mps_mm"]),
            "initial": final_vals,
            "final": final_vals,
            "design": x0.tolist(),
            "initial_design": x0.tolist(),
            "constraints": margins,
            "feasible": bool(min(margins.values()) >= 0.0),
            "success": True,
            "adjoint_iterations": 0,
            "evaluations": 1,
            "n_elem": int(solver.fluid.n_elem) if solver.fluid is not None else 0,
            "total_dofs": int(solver.fluid.total_dofs) if solver.fluid is not None else 0,
            "seconds": perf_counter() - start,
            "structure_backend": solver.wing.solid._last_meta["backend_used"],
            "history": [],
        }
        if output is not None:
            res_dict["files"] = report(Path(output), solver, res_dict)
        return res_dict

    opt = FSAEAeroStructOptimizer(responses, limits, differentiation=diff_mode)
    res = opt.minimize(
        np.zeros(int(active.sum())),
        bounds=[(-1.0, 1.0)] * int(active.sum()),
        method="SLSQP",
        maxiter=max(1, int(maxiter)),
        tol=1e-5,
    )
    x_fin = design(np.asarray(res.best["x"])) if res.best is not None else x0
    final_vals = model(x_fin, compute_grad=False)
    margins, _ = limits.evaluate(final_vals)
    res_dict = {
        "backend": backend,
        "solver_kind": "fr_octree",
        "p_order": max(2, int(p_init)),
        "demo": cfg.get("optimization", {}).get("demo", "3d"),
        "rear_area": rear_area,
        "SF": float(solver.wing.sigma_allow / max(final_vals["stress"], 1e-12)),
        "clearance_mm": float(final_vals["h_front_mm"] - final_vals["droop_30mps_mm"]),
        "initial": initial_vals if initial_vals is not None else final_vals,
        "final": final_vals,
        "design": x_fin.tolist(),
        "initial_design": x0.tolist(),
        "constraints": margins,
        "feasible": bool(min(margins.values()) >= 0.0),
        "success": bool(res.success),
        "adjoint_iterations": int(model.iterations),
        "evaluations": int(model.evaluations),
        "n_elem": int(solver.fluid.n_elem) if solver.fluid is not None else 0,
        "total_dofs": int(solver.fluid.total_dofs) if solver.fluid is not None else 0,
        "seconds": perf_counter() - start,
        "structure_backend": solver.wing.solid._last_meta["backend_used"],
        "history": [],
    }
    if output is not None:
        res_dict["files"] = report(Path(output), solver, res_dict)
    return res_dict
