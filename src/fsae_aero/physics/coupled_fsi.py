"""Steady partitioned front wing. SI units, +x downstream and +z up."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .. import compat
from ..budget import BudgetExceededError
from ..geometry import cutcell_builder, ingest
from ..geometry.fsi_mapper import WendlandC2Mapper
from ..geometry.sdf_field import SignedDistanceField
from .cutcell_ac_solver import CutCellACSolver, ZeroOverheadADSwitch
from .fr_adjoint import fr_steady_solve
from .hp_ac_fr_solver import HPACFRConfig, HPAdaptiveACFRSolver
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
            from ..workflows.fastback import loft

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
                compliance_s=stat.get("compliance", 0.0),
                coupling_overhead_pct=100 * (elapsed - fluid_s) / fluid_s,
            )
        return result


def _fr_warm_start(fluid: HPAdaptiveACFRSolver, previous: HPAdaptiveACFRSolver) -> None:
    """Transfer octree FR fields conservatively or re-sample onto new mesh."""
    if fluid.n_elem == previous.n_elem and list(fluid.orders.tolist()) == list(previous.orders.tolist()):
        fluid.states = [u.copy() for u in previous.states]
        return
    # Interpolate via cell centroids across differing topologies
    old_c = np.array(
        [o.centroid(origin=previous.cfg.domain_origin, size=previous.cfg.domain_size) for o in previous.octants]
    )
    old_mean = np.array([u.mean(axis=(1, 2, 3)) for u in previous.states])
    new_c = np.array(
        [o.centroid(origin=fluid.cfg.domain_origin, size=fluid.cfg.domain_size) for o in fluid.octants]
    )
    nearest = cKDTree(old_c).query(new_c)[1]
    ratio = fluid.cfg.u_ref / max(previous.cfg.u_ref, 1e-12)
    scale = np.array([ratio ** 2, ratio, ratio, ratio], dtype=np.float64)
    for e in range(fluid.n_elem):
        val = old_mean[nearest[e], :4] * scale
        fluid.states[e][:4] = val[:, None, None, None]


def _brinkman_nodal_load(
    fluid: HPAdaptiveACFRSolver,
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> np.ndarray:
    """Scatter Gauss-node Brinkman forces onto surface vertices via closest barycentric hats."""
    out = np.zeros_like(vertices, dtype=np.float64)
    rho = float(fluid.cfg.rho)
    for e, o in enumerate(fluid.octants):
        sig = fluid._elem_sigma[e]
        q_e = fluid._elem_sdf_query[e]
        if sig is None or q_e is None:
            continue
        lo, hi = o.bounds(origin=fluid.cfg.domain_origin, size=fluid.cfg.domain_size)
        J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
        line, _, _, _ = fluid._ops(int(fluid.orders[e]))
        w3 = (
            line.weights[:, None, None]
            * line.weights[None, :, None]
            * line.weights[None, None, :]
        )
        sv = fluid._elem_solid_vel[e]
        df = (rho * J_e) * (w3 * sig)[None, ...] * (fluid.states[e][1:4] - sv)
        df_pts = np.moveaxis(df, 0, -1).reshape(-1, 3)
        tri_ids = q_e["tri_ids"]
        bary = q_e["bary"]
        for k in range(3):
            np.add.at(out, triangles[tri_ids, k], df_pts * bary[:, k : k + 1])
    return out


class CoupledFRFSISolver:
    """Partitioned steady wing FSI backed by high-order ``HPAdaptiveACFRSolver`` (p >= 2)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        plan: dict[str, Any],
        backend: str = "native_cpu",
        *,
        point: dict[str, Any] | None = None,
        surface: ingest.Surface | None = None,
        p_init: int = 2,
        init_level: int = 2,
        max_level: int = 3,
        linear_solver: str = "auto",
    ) -> None:
        self.cfg, self.plan, self.backend = cfg, plan, backend
        opts = cfg.get("fsi", {})
        self.enabled = opts.get("enabled", True)
        self.max_outer = opts.get("max_outer", 4)
        self.atol = opts.get("displacement_tol", 5e-5)
        self.omega = opts.get("relaxation", 0.85)
        self.linear_solver = linear_solver
        if not (1 <= self.max_outer and 0 < self.omega <= 1 and self.atol > 0):
            raise ValueError("Invalid FSI convergence settings")

        dimensions = dict(span=1.4, chord=0.3, thickness=0.05, nx=3, ny=10, nz=2)
        dimensions.update(opts.get("structure", {}))
        span, chord, thickness = (dimensions[k] for k in ("span", "chord", "thickness"))
        if surface is None:
            from ..workflows.fastback import loft

            rings = [
                [[0, y, 0], [chord, y, 0], [chord, y, thickness], [0, y, thickness]]
                for y in np.linspace(-span / 2, span / 2, 17)
            ]
            surface = ingest.from_triangles(loft(rings), "front_wing")
        self.tags = surface.tags
        nodes, ids = np.unique(surface.triangles.reshape(-1, 3), axis=0, return_inverse=True)
        self.triangles = ids.reshape(-1, 3)

        point = point or {}
        h = point.get("ride_height_front", opts.get("clearance", 0.025))
        rake = np.arctan2(point.get("ride_height_rear", h) - h, cfg.get("wheelbase", 1.6))
        pitch = np.deg2rad(opts.get("incidence_deg", 12) + point.get("pitch_deg", 0)) + rake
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

        p_eff = max(2, int(p_init))
        rho = float(cfg.get("rho", 1.225))
        speed = float(cfg.get("speed", 30.0))
        nu = float(cfg.get("nu", float(cfg.get("mu", 1.8e-5)) / rho))
        # Ensure modest effective viscosity on coarse grids for clean steady Newton convergence
        lo = self.reference.min(0)
        hi = self.reference.max(0)
        span_max = float(np.max(hi - lo))
        length = float(opts.get("domain_length", max(2.2 * span_max, 0.8)))
        origin = tuple(
            opts.get(
                "domain_origin",
                (
                    float(lo[0] - 0.35 * length),
                    float(0.5 * (lo[1] + hi[1]) - 0.5 * length),
                    0.0,
                ),
            )
        )
        lvl_init = max(1, int(init_level))
        lvl_max = max(lvl_init, int(max_level))
        h_box = length / float(1 << lvl_init)
        nu_eff = max(nu, float(opts.get("fr_nu", 0.02 * speed * h_box)))
        ibm_eta = float(opts.get("ibm_eta", 0.02 * h_box / max(speed, 1e-6)))
        ibm_eps = float(opts.get("ibm_eps", 0.45 * h_box))

        self.fr_cfg = HPACFRConfig(
            p_init=p_eff,
            p_min=2,
            p_max=max(p_eff, int(opts.get("p_max", 4))),
            node_type="gauss",
            flux_type="bassi_exact",
            init_level=lvl_init,
            max_level=lvl_max,
            nu=nu_eff,
            rho=rho,
            zeta=float(opts.get("zeta", max(4.0, speed * speed * 0.1))),
            u_ref=speed,
            ref_area=float(cfg.get("ref_area", 1.0)),
            bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
            inlet_vel=(speed, 0.0, 0.0),
            p_out=0.0,
            domain_origin=origin,
            domain_size=(length, length, length),
            ibm_eta=ibm_eta,
            ibm_eps=ibm_eps,
            ground_speed=float(cfg.get("ground_speed", speed)),
        )
        self.tol = float(opts.get("fluid_tol", 1e-7))
        self.vertices = self.reference.copy()
        self.fluid: HPAdaptiveACFRSolver | None = None
        self.rebuild(self.reference)

    def rebuild(self, vertices: np.ndarray, previous: HPAdaptiveACFRSolver | None = None) -> None:
        if not np.isfinite(vertices).all() or vertices[:, 2].min() <= 0:
            raise ValueError("Wing intersects ground or has invalid coordinates")
        self.vertices = np.asarray(vertices, dtype=np.float64).copy()
        surface = ingest.Surface(self.vertices[self.triangles], self.tags)
        sdf = SignedDistanceField(surface, eps=self.fr_cfg.ibm_eps)
        if previous is not None and self.fluid is previous:
            self.fluid.attach_sdf(sdf, eps=self.fr_cfg.ibm_eps)
        else:
            solver = HPAdaptiveACFRSolver(self.fr_cfg, mode="octree")
            if self.fr_cfg.max_level > self.fr_cfg.init_level:
                solver.refine_near_surface(sdf, self.fr_cfg.max_level, attach=True)
            else:
                solver.attach_sdf(sdf, eps=self.fr_cfg.ibm_eps)
            if previous is not None:
                _fr_warm_start(solver, previous)
            self.fluid = solver
        self.closure = 0.0

    def solve_flow(self, remaining: float | None = None) -> dict[str, Any]:
        assert self.fluid is not None
        return fr_steady_solve(
            self.fluid,
            max_wall_sec=remaining,
            tol=self.tol,
            warmup_steps=3 if self.fluid.step_count == 0 else 0,
            linear_solver=self.linear_solver,
        )

    def surface_cp(self) -> np.ndarray:
        """Evaluate surface Cp on parent triangles from the FR nodal expansion."""
        assert self.fluid is not None
        surf = ingest.Surface(self.vertices[self.triangles], self.tags)
        return self.fluid.sample_surface_cp(surf)

    def brinkman_cop_x(self) -> tuple[float, float, float]:
        """Return exact Brinkman quadrature ``(Fx, Fz, sum(x * df_z))``."""
        assert self.fluid is not None
        fx = 0.0
        fz = 0.0
        mx = 0.0
        rho = float(self.fluid.cfg.rho)
        for e, o in enumerate(self.fluid.octants):
            sig = self.fluid._elem_sigma[e]
            if sig is None:
                continue
            lo, hi = o.bounds(
                origin=self.fluid.cfg.domain_origin, size=self.fluid.cfg.domain_size
            )
            J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
            line, _, _, _ = self.fluid._ops(int(self.fluid.orders[e]))
            w3 = (
                line.weights[:, None, None]
                * line.weights[None, :, None]
                * line.weights[None, None, :]
            )
            sv = self.fluid._elem_solid_vel[e]
            diff = self.fluid.states[e][1:4] - sv
            df = (rho * J_e) * (w3 * sig)[None, ...] * diff
            fx += float(np.sum(df[0]))
            fz += float(np.sum(df[2]))
            xyz_e = self.fluid.elem_xyz(e)
            mx += float(np.sum(df[2] * xyz_e[..., 0]))
        return fx, fz, mx

    def forward(self, warm_state: HPAdaptiveACFRSolver | None = None, max_wall_sec: float | None = None) -> dict[str, Any]:
        start = perf_counter()
        assert self.fluid is not None
        if warm_state is not None:
            _fr_warm_start(self.fluid, warm_state)
        previous = None
        history: list[dict[str, Any]] = []
        omega = self.omega
        fluid_s = 0.0
        outer = self.max_outer if self.enabled else 1
        error = 0.0
        k = 0
        stat: dict[str, Any] = {}
        flow: dict[str, Any] = {}

        for k in range(outer):
            before = perf_counter()
            remaining = None if max_wall_sec is None else max_wall_sec - (before - start)
            flow = self.solve_flow(remaining)
            fluid_s += perf_counter() - before
            forces_d = flow["forces"]
            force_vec = np.array([forces_d["Fx"], forces_d["Fy"], forces_d["Fz"]], dtype=np.float64)
            row: dict[str, Any] = {
                "steps": flow["steps"],
                "residual": flow["residual"],
                "closure": 0.0,
                "clearance": float(self.vertices[:, 2].min()),
                "forces": force_vec.tolist(),
                "cells": self.fluid.n_elem,
                "total_dofs": self.fluid.total_dofs,
            }
            history.append(row)
            if not self.enabled:
                break
            row["solid_min_jacobian"] = self.wing.min_jacobian(self.u_s @ self.rotation.T)
            self.f_a = _brinkman_nodal_load(self.fluid, self.vertices, self.triangles)
            self.f_s = self.mapper.map_force(self.f_a)
            stat = self.wing.solve_statics(self.f_s @ self.rotation.T)
            trial = stat.pop("u_s") @ self.rotation
            residual = trial - self.u_s
            if previous is not None:
                diff = residual - previous
                norm2 = np.vdot(diff, diff)
                if norm2 > 0:
                    omega = float(np.clip(-omega * np.vdot(previous, diff) / norm2, 0.1, 1.25))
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
            self.rebuild(self.reference + self.mapper.map_displacement(self.u_s), self.fluid)

        elapsed = perf_counter() - start
        if max_wall_sec is not None and elapsed > max_wall_sec:
            raise BudgetExceededError("FR wing FSI solve exceeded time budget")
        drag, lift, mx = self.brinkman_cop_x()
        q = 0.5 * self.fluid.cfg.rho * (self.fluid.cfg.u_ref ** 2)
        cop = float(mx / lift) if abs(lift) > 1e-12 else 0.0
        wb = float(self.cfg.get("wheelbase", 1.6))
        front_pct = (
            100.0 * (1.0 - cop / wb)
            if abs(lift) > 1e-12
            else 50.0
        )
        kpis = {
            "CL*A": float(lift / q),
            "CD*A": float(drag / q),
            "L/D": float(-lift / max(abs(drag), 1e-12)),
            "CoP_x": cop,
            "%Front": float(front_pct),
            "component_forces": {"front_wing": [drag, 0.0, lift]},
        }
        result: dict[str, Any] = {
            "backend": self.backend,
            "solver_kind": "fr_octree",
            "p_order": int(self.fluid.cfg.p_init),
            "steps": sum(r["steps"] for r in history),
            "residual": flow.get("residual", 0.0),
            "converged": bool(flow.get("converged", False)),
            "kpis": kpis,
            "fluid_s": fluid_s,
            "solve_s": elapsed,
        }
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
                coupling_overhead_pct=100.0 * (elapsed - fluid_s) / max(fluid_s, 1e-12),
            )
        return result
