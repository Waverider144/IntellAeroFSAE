"""Small steady wing design problems for the Gate 3 regression."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree

from ..geometry import ingest, cutcell_builder as cb
from ..optim import (
    CSTAirfoil,
    MultiElementWingParam,
    FFDCage,
    CompositeAeroStructParam,
    CoupledFSIAdjoint,
    FRCoupledFSIAdjoint,
    FSAEAeroStructOptimizer,
    FSAEConstraintSet,
)
from ..physics.coupled_fsi import CoupledFRFSISolver, CoupledFSISolver, _warm_start
from ..physics.cutcell_ac_solver import CutCellACSolver
from ..physics.steady_ac import steady_solve
from .fastback import loft
from .report import write_vtu


class DesignWing(CoupledFSISolver):
    def solve_flow(self, remaining):
        return steady_solve(self.fluid, remaining)


class SectionWing(DesignWing):
    """One interior x-z slab of a uniform extrusion, with symmetry in y."""

    def rebuild(self, vertices, previous=None):
        if not hasattr(self, "section"):
            return super().rebuild(vertices, previous)
        if vertices[:, 2].min() <= 0:
            raise ValueError("wing intersects ground")
        self.vertices = vertices
        self.full_mesh = m = cb.build(
            ingest.Surface(vertices[self.triangles], self.tags), **self.domain
        )
        h = m.dx.min()
        self.span_scale = np.ptp(self.wing.y) / h
        self.cells = c = np.flatnonzero(abs(m.centers[:, 1] - h / 2) < h / 4)
        ids = np.full(len(m.dx), -1)
        ids[c] = np.arange(len(c))
        self.facets = w = np.flatnonzero(ids[m.facet_cell] >= 0)
        i, j, f, a = m.faces
        keep = (ids[i] >= 0) & (ids[j] >= 0)
        i, j, f, a = ids[i[keep]], ids[j[keep]], f[keep], a[keep]
        good = np.flatnonzero(m.alpha[c] >= m.alpha_min)
        tree = cKDTree(m.centers[c[good]])

        def sample(x):
            return good[tree.query(x)[1]]

        donor = sample(
            m.facet_center[w] - m.facet_distance[w, None] * m.facet_normal[w]
        )
        small = np.flatnonzero((m.alpha[c] > 0) & (m.alpha[c] < m.alpha_min))
        ex = sample(m.x_ex[c])
        graph = cb.neighborhoods(m.volume[c], list(zip(small, ex[small])))
        fields = {
            key: getattr(m, key)[c]
            for key in "centers dx alpha beta volume x_c A_wall n_wall x_wall x_ex".split()
        }
        fields.update(
            {key: getattr(m, key)[w] for key in vars(m) if key.startswith("facet_")}
        )
        fields.update(facet_cell=ids[m.facet_cell[w]], facet_exchange=donor)
        slab = replace(m, **fields, exchange=ex, graph=graph, faces=(i, j, f, a))
        self.closure = float(abs(slab.closure()).max())
        self.fluid = CutCellACSolver(slab, self.flow, self.plan, self.backend)
        # Both spanwise faces are symmetry planes. Suppress the farfield
        # flux on the upper one. The two symmetry pressures cancel.
        self.fluid.boundary[3] = (np.array([], int), np.array([]))
        if previous is not None:
            _warm_start(self.fluid, previous)

    def expand_seeds(self, seeds):
        out = {}
        for k, b in seeds.items():
            out[k] = np.zeros_like(getattr(self.full_mesh, k))
            out[k][self.facets if k.startswith("facet_") else self.cells] = b
        return out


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
    if cfg["speed"] <= 0 or not cfg["fsi"].get("enabled", True):
        raise ValueError("optimization requires positive speed and enabled FSI")
    opts = cfg["optimization"]
    two = opts["demo"] == "2d"
    span = cfg["fsi"]["structure"]["span"]
    level = cfg["fsi"]["level"]
    if two:
        surface, param, design, widths = section(span)
    elif opts["demo"] == "3d":
        surface = dirty_wing(span)
    else:
        raise ValueError("expected 2d or 3d")
    plan = dict(plan, extension_precision="f64")
    solver = (SectionWing if two else DesignWing)(cfg, plan, backend, surface=surface)
    solver.domain.update(length=0.68, origin=(-0.143, -0.34, 0))
    if two:
        points = param.eval_surface(design)
        solver.triangles = cKDTree(points).query(surface.triangles)[1]
        solver.domain.update(base_level=level)
        solver.section = True
        # Project displacement onto a constant span mode and transfer the
        # integrated section load with its exact transpose.
        pairs = np.arange(len(points)).reshape(3, 2, -1)[:, ::-1].ravel()
        order = cKDTree(np.unique(surface.triangles.reshape(-1, 3), axis=0)).query(
            points
        )[1]
        H = solver.mapper.H[order]
        solver.mapper.H = 0.5 * (H + H[pairs])
    else:
        v = solver.reference
        param = FFDCage(v, [v.min(0), v.max(0)], (3, 2, 1), symmetry_axis=1)
        design = [0.0] * param.n_design
        widths = [0, 0, 0.002] * 6
    composite = CompositeAeroStructParam(param, 1, powers=3)
    model = CoupledFSIAdjoint(
        solver, composite, rear_area=opts["rear_area"], max_wall_sec=max_wall_sec
    )
    x = np.r_[design, 0.85]
    radius = np.r_[widths, 0.14]
    return model, x, np.column_stack((x - radius, x + radius))


def optimize(cfg, plan, backend, *, output=None, max_wall_sec=None):
    start = perf_counter()
    opts = cfg["optimization"]
    model, x, bounds = problem(cfg, plan, backend, max_wall_sec)
    if max_wall_sec is not None:
        model.deadline = start + max_wall_sec
    limits = FSAEConstraintSet(
        droop_max_mm=8, h_min_mm=5, stress_allow=model.solver.wing.sigma_allow
    )
    s = model.solver
    data = dict(
        backend=backend,
        demo=opts["demo"],
        rear_area=opts["rear_area"],
        initial_design=x.tolist(),
        precision=s.plan["extension_precision"],
    )
    if model.grad_enabled():
        # Optimize dimensionless increments and scale the area by 1000
        # for SciPy. Report all history in physical coordinates and m².
        scale = bounds[:, 1] - x
        active = scale > 0

        def design(z):
            trial = x.copy()
            trial[active] += scale[active] * z
            return trial

        def responses(z, compute_grad):
            values, grad = model(design(z), compute_grad=compute_grad)
            if "initial" not in data:
                data["initial"] = values
            rows = {k: (g * scale)[active] for k, g in grad.items()}
            values = dict(values, objective=values["objective"] * 1000)
            rows["objective"] *= 1000
            return values, rows

        optimizer = FSAEAeroStructOptimizer(
            responses, limits, differentiation="adjoint"
        )
        result = optimizer.minimize(
            np.zeros(active.sum()),
            bounds=[(-1, 1)] * active.sum(),
            method=opts["method"],
            maxiter=opts["maxiter"],
            tol=0.01 if opts["demo"] == "2d" else 1e-5,
        )
        if result.best is None:
            raise RuntimeError("no feasible iterate")
        x = design(np.asarray(result.best["x"]))
        for row in result.history:
            row["objective"] /= 1000
            row["grad_norm"] /= 1000
            row["x"] = design(np.asarray(row["x"])).tolist()
        data.update(
            history=result.history, success=result.success, message=str(result.message)
        )
    values = model(x, compute_grad=False)
    data.setdefault("initial", values)
    margins, _ = limits.evaluate(values)
    data.update(
        final=values,
        design=x.tolist(),
        constraints=margins,
        feasible=bool(min(margins.values()) >= 0),
        SF=s.wing.sigma_allow / values["stress"],
        adjoint_iterations=model.iterations,
        adjoint_residuals=model.residuals,
        evaluations=model.evaluations,
        structure_backend=model.result["fsi"]["structure_backend"],
        cells=len(s.fluid.mesh.dx),
        residual=model.result["residual"],
        clearance_mm=model.result["fsi"]["clearance"] * 1000,
    )
    if output is not None:
        data["files"] = report(Path(output), s, data)
    model.remaining()
    data["seconds"] = perf_counter() - start
    return data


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
        values, grad = model(design(z), compute_grad=compute_grad)
        if initial_vals is None:
            initial_vals = dict(values)
        rows = {k: (g * scale)[active] for k, g in grad.items()}
        values_s = dict(values, objective=values["objective"] * 1000.0)
        rows["objective"] *= 1000.0
        return values_s, rows

    opt = FSAEAeroStructOptimizer(responses, limits, differentiation="adjoint")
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
    return {
        "backend": backend,
        "solver_kind": "fr_octree",
        "p_order": max(2, int(p_init)),
        "initial": initial_vals if initial_vals is not None else final_vals,
        "final": final_vals,
        "design": x_fin.tolist(),
        "constraints": margins,
        "feasible": bool(min(margins.values()) >= 0.0),
        "success": bool(res.success),
        "adjoint_iterations": int(model.iterations),
        "evaluations": int(model.evaluations),
        "n_elem": int(solver.fluid.n_elem) if solver.fluid is not None else 0,
        "total_dofs": int(solver.fluid.total_dofs) if solver.fluid is not None else 0,
        "seconds": perf_counter() - start,
    }
