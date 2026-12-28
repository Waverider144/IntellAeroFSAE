"""Steady partitioned front wing. SI units, +x downstream and +z up."""

from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .. import compat
from ..budget import BudgetExceededError
from ..geometry import cutcell_builder, ingest
from ..geometry.fsi_mapper import WendlandC2Mapper
from ..workflows.fastback import loft
from .cutcell_ac_solver import CutCellACSolver, ZeroOverheadADSwitch
from .struct_wing_fem import WingStructFEMSolver


def _nodal_load(vertices, triangles, mesh, forces):
    """Integrate piecewise constant facet traction against linear STL hats."""
    ids = triangles[mesh.facet_source]
    a, b, c = vertices[ids].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    normal /= (normal * normal).sum(1)[:, None]
    p = mesh.facet_center - a
    v = (normal * np.cross(p, c - a)).sum(1)
    w = (normal * np.cross(b - a, p)).sum(1)
    out = np.zeros_like(vertices)
    for i, weight in enumerate((1 - v - w, v, w)):
        np.add.at(out, ids[:, i], forces * weight[:, None])
    return out


def _warm_start(fluid, previous):
    """Sample only previously fluid leaves, including newly uncovered cells."""
    old, new = previous.mesh, fluid.mesh
    ids = np.flatnonzero(old.alpha > 0)
    nearest = cKDTree(old.centers[ids]).query(new.centers)[1]
    ratio = fluid.speed / previous.speed
    fluid.state[:] = previous.state[ids[nearest]] * [ratio**2, ratio, ratio, ratio]


class CoupledFSISolver:
    """Box wing in a moving-ground tunnel with a fixed material transfer map.

    The FEM axes rotate with incidence and yaw. All interface quantities are
    stored in tunnel axes. A rigid evaluation uses the same fluid operator.
    """

    def __init__(self, cfg, plan, backend="native_cpu", *, point=None, surface=None):
        self.cfg, self.plan, self.backend = cfg, plan, backend
        opts = cfg.get("fsi", {})
        self.enabled = opts.get("enabled", True)
        self.max_outer = opts.get("max_outer", 4)
        self.atol = opts.get("displacement_tol", 5e-5)
        self.omega = opts.get("relaxation", 0.85)
        if not (1 <= self.max_outer and 0 < self.omega <= 1 and self.atol > 0):
            raise ValueError("Invalid FSI convergence settings")
        dimensions = dict(span=1.4, chord=0.3, thickness=0.05, nx=3, ny=10, nz=2)
        dimensions.update(opts.get("structure", {}))
        span, chord, thickness = (dimensions[k] for k in ("span", "chord", "thickness"))
        if surface is None:
            rings = [
                [[0, y, 0], [chord, y, 0], [chord, y, thickness], [0, y, thickness]]
                for y in np.linspace(-span / 2, span / 2, 17)
            ]
            surface = ingest.from_triangles(loft(rings), "front_wing")
        self.tags = surface.tags
        nodes, ids = np.unique(
            surface.triangles.reshape(-1, 3), axis=0, return_inverse=True
        )
        self.triangles = ids.reshape(-1, 3)
        point = point or {}
        h = point.get("ride_height_front", opts.get("clearance", 0.025))
        rake = np.arctan2(
            point.get("ride_height_rear", h) - h, cfg.get("wheelbase", 1.6)
        )
        pitch = (
            np.deg2rad(opts.get("incidence_deg", 12) + point.get("pitch_deg", 0)) + rake
        )
        yaw = np.deg2rad(point.get("yaw_deg", 0))
        c, s = np.cos(pitch), np.sin(pitch)
        a, b = np.cos(yaw), np.sin(yaw)
        self.rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ [
            [a, b, 0],
            [-b, a, 0],
            [0, 0, 1],
        ]
        self.reference = nodes @ self.rotation
        self.reference[:, 2] += h - self.reference[:, 2].min()
        if self.enabled:
            self.wing = WingStructFEMSolver(
                **dimensions, backend="cuda" if backend == "cuda" else "scipy"
            )
            self.mapper = WendlandC2Mapper(
                self.wing.nodes, nodes, opts.get("support_radius", 0.2)
            )
            self.u_s = np.zeros_like(self.wing.nodes)
        self.domain = dict(
            level=opts.get("level", 5), length=1.76, origin=(-0.72, -0.88, 0)
        )
        self.flow = dict(
            cfg, farfield=True, cfl=0.8, tolerance=opts.get("fluid_tol", 1e-6)
        )
        self.rebuild(self.reference)

    def rebuild(self, vertices, previous=None):
        if not np.isfinite(vertices).all() or vertices[:, 2].min() <= 0:
            raise ValueError("Wing intersects ground or has invalid coordinates")
        surface = ingest.Surface(vertices[self.triangles], self.tags)
        mesh = cutcell_builder.build(surface, **self.domain)
        self.closure = float(np.max(abs(mesh.closure())))
        if (
            not self.closure <= 1e-12
            or not np.all(mesh.dx > 0)
            or np.any(mesh.volume < 0)
        ):
            raise ValueError("Invalid Cartesian metrics or cut-cell closure")
        self.vertices = vertices
        self.fluid = CutCellACSolver(mesh, self.flow, self.plan, self.backend)
        if previous is not None:
            _warm_start(self.fluid, previous)

    def solve_flow(self, remaining):
        return self.fluid.solve(compute_grad=False, max_wall_sec=remaining)

    def surface_cp(self):
        """Area-average the final cut pressures on the parent triangles."""
        m = self.fluid.mesh
        cp = 2 * self.fluid.state[m.facet_cell, 0] / self.fluid.speed**2
        area = np.bincount(m.facet_source, m.facet_area, minlength=len(self.triangles))
        total = np.bincount(m.facet_source, m.facet_area * cp, minlength=len(area))
        return np.divide(total, area, out=np.zeros_like(area), where=area > 0)

    def solve(
        self, *, warm_state=None, max_wall_sec=None, compute_grad=None, adjoint=None
    ):
        switch = ZeroOverheadADSwitch(
            compat.DifferentiationConfig(**self.cfg.get("differentiation", {}))
        )
        return switch.run(
            lambda: self.forward(warm_state, max_wall_sec), adjoint, compute_grad
        )

    def forward(self, warm_state, max_wall_sec):
        start = perf_counter()
        if warm_state is not None:
            _warm_start(self.fluid, warm_state)
        previous = None
        history = []
        omega = self.omega
        fluid_s = 0.0
        outer = self.max_outer if self.enabled else 1
        for k in range(outer):
            # Inexact block GS. Relax the wake concurrently with the structure,
            # reserving the full fluid solve for the final equilibrium check.
            limit = self.cfg["steps"]
            if k < outer - 1:
                limit = min(limit, 140 + 40 * k)
            self.fluid.cfg = dict(self.flow, steps=limit)
            before = perf_counter()
            remaining = (
                None if max_wall_sec is None else max_wall_sec - (before - start)
            )
            flow = self.solve_flow(remaining)
            fluid_s += perf_counter() - before
            mesh = self.fluid.mesh
            force = self.fluid.forces(self.fluid.state) * getattr(
                self, "span_scale", 1.0
            )
            row = dict(
                steps=flow["steps"],
                residual=flow["residual"],
                closure=self.closure,
                clearance=float(self.vertices[:, 2].min()),
                forces=force.sum(0).tolist(),
                cells=len(mesh.dx),
                min_jacobian=float((mesh.dx.min() / 2) ** 3),
            )
            history.append(row)
            if not self.enabled:
                break
            row["solid_min_jacobian"] = self.wing.min_jacobian(
                self.u_s @ self.rotation.T
            )
            self.f_a = _nodal_load(self.vertices, self.triangles, mesh, force)
            self.f_s = self.mapper.map_force(self.f_a)
            stat = self.wing.solve_statics(self.f_s @ self.rotation.T)
            trial = stat.pop("u_s") @ self.rotation
            residual = trial - self.u_s
            if previous is not None:
                diff = residual - previous
                norm2 = np.vdot(diff, diff)
                if norm2 > 0:
                    omega = float(
                        np.clip(-omega * np.vdot(previous, diff) / norm2, 0.1, 1.25)
                    )
            error = float(abs(residual).max())
            row.update(
                displacement_residual=error,
                omega=omega,
                virtual_work_error=self.mapper.virtual_work_error(trial, self.f_a),
            )
            if k == outer - 1 or (k and error <= self.atol and flow["converged"]):
                break
            previous = residual
            self.u_s += omega * residual
            self.rebuild(
                self.reference + self.mapper.map_displacement(self.u_s), self.fluid
            )

        elapsed = perf_counter() - start
        if max_wall_sec is not None and elapsed > max_wall_sec:
            raise BudgetExceededError("wing solve exceeded time budget")
        drag, _, lift = force.sum(0)
        if abs(lift) < 1e-12 or abs(drag) < 1e-12:
            raise ValueError("Undefined wing balance or L/D")
        cop = float(force[:, 2] @ mesh.facet_center[:, 0] / lift)
        q = 0.5 * self.fluid.rho * self.fluid.speed**2
        kpis = {
            "CL*A": lift / q,
            "CD*A": drag / q,
            "L/D": -lift / drag,
            "CoP_x": cop,
            "%Front": 100 * (1 - cop / self.cfg.get("wheelbase", 1.6)),
            "component_forces": {"front_wing": row["forces"]},
        }
        result = dict(
            backend=self.backend,
            steps=sum(r["steps"] for r in history),
            residual=flow["residual"],
            converged=flow["converged"],
            kpis=kpis,
            fluid_s=fluid_s,
            solve_s=elapsed,
        )
        if self.enabled:
            result["converged"] &= bool(k and error <= self.atol)
            result["fsi"] = dict(
                **stat,
                history=history,
                outer_iterations=len(history),
                droop=float((self.reference - self.vertices)[:, 2].max()),
                clearance=row["clearance"],
                virtual_work_error=max(r["virtual_work_error"] for r in history),
                structure_backend=self.wing.solid._last_meta["backend_used"],
                coupling_overhead_pct=100 * (elapsed - fluid_s) / fluid_s,
            )
        return result
