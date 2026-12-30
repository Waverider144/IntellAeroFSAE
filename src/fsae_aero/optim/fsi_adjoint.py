"""Partitioned discrete adjoint on a fixed material interface.

The design surface is in tunnel coordinates. One global stiffness factor
scales the laminate stiffness and stress tensor, with fixed relative region
densities. The rear axle contribution is a fixed positive downforce area.
"""

from __future__ import annotations

from time import perf_counter
import sys
from typing import Any
import numpy as np

from .. import compat
from ..budget import BudgetExceededError
from ..geometry import cutcell_builder, ingest
from ..geometry.ingest import Surface
from ..geometry.sdf_field import SignedDistanceField
from ..geometry.sensitivity import CutCellVJP
from ..physics.coupled_fsi import CoupledFRFSISolver, _brinkman_nodal_load
from ..physics.cutcell_ac_solver import CutCellACSolver
from ..physics.fr_adjoint import FRDiscreteAdjoint, FRLinearization, fr_steady_solve
from ..physics.hp_ac_fr_solver import HPACFRConfig, HPAdaptiveACFRSolver
from ..physics.steady_ac import Linearization, steady_solve


class LoadTransfer:
    """Transpose of linear triangle hats, including motion of their support."""

    def __init__(self, solver):
        m = solver.fluid.mesh
        self.ids = solver.triangles[m.facet_source]
        a, b, c = solver.vertices[self.ids].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= (normal * normal).sum(1)[:, None]
        db = np.cross(c - a, normal)
        dc = np.cross(normal, b - a)
        self.derivative = np.stack((-db - dc, db, dc), axis=1)
        self.weights = np.einsum("ijk,ik->ij", self.derivative, m.facet_center - a) + [
            1,
            0,
            0,
        ]
        self.force = solver.fluid.forces(solver.fluid.state) * getattr(
            solver, "span_scale", 1.0
        )

    def reverse(self, v):
        seed = v[self.ids]
        force = np.einsum("ij,ijk->ik", self.weights, seed)
        bw = np.einsum("ijk,ik->ij", seed, self.force)
        center = np.einsum("ij,ijk->ik", bw, self.derivative)
        # Differentiate sum w_i X_i = centroid in the tangent plane.
        corners = -self.weights[:, :, None] * center[:, None, :]
        return force, center, corners


def stress_partials(wing, u, stiffness):
    s = wing.solid
    strain = np.einsum("eij,ej->ei", s.B_ctr, u.ravel()[s.h1_v.l2g])
    modulus = s.E0 * wing.rho_elem**s.penal
    stress = (strain @ s.C0_voigt.T) * modulus[:, None]
    dev = stress.copy()
    dev[:, :3] -= dev[:, :3].mean(1)[:, None]
    coeff = dev * 1.5
    coeff[:, 3:] *= 2
    vm = np.sqrt((dev * coeff).sum(1))
    k = vm.argmax()
    b = np.zeros_like(u)
    np.add.at(
        b.ravel(),
        s.h1_v.l2g[k],
        modulus[k] * (coeff[k] / vm[k]) @ s.C0_voigt @ s.B_ctr[k],
    )
    return b, vm[k] / stiffness


class CoupledFSIAdjoint:
    """Callable optimizer model for a CoupledFSISolver and composite map."""

    def __init__(
        self,
        solver: Any,
        param: Any,
        *,
        rear_area: float = 0.0,
        max_wall_sec: float | None = None,
    ) -> None:
        self.solver, self.param = solver, param
        self.density = solver.wing.rho_elem.copy()
        self.rear_area = rear_area
        self.deadline = None if max_wall_sec is None else perf_counter() + max_wall_sec
        ad = solver.cfg.get("differentiation", {})
        self.enabled = ad.get("enabled", False) and ad.get("mode") == "adjoint"
        self.iterations = 0
        self.residuals = {}
        self.evaluations = 0
        self.last_surface_gradients: dict[str, np.ndarray] = {}
        self.last_stiffness_gradients: dict[str, float] = {}

    def remaining(self) -> float | None:
        if self.deadline is not None:
            t = self.deadline - perf_counter()
            if t <= 0:
                raise BudgetExceededError("optimization exceeded --max-wall-sec")
            return t

    def forward(self, x: np.ndarray) -> dict[str, float]:
        self.remaining()
        s = self.solver
        s.reference = self.param.eval_surface(x)
        (stiff,) = self.param.eval_structure(x)
        s.wing.rho_elem[:] = self.density * stiff ** (1 / s.wing.solid.penal)
        s.rebuild(
            s.reference + s.mapper.map_displacement(s.u_s),
            s.fluid if self.evaluations else None,
        )
        self.result = r = s.forward(None, self.remaining())
        self.evaluations += 1
        if not r["converged"]:
            raise RuntimeError(f"FSI failed to converge: {r['fsi']['history'][-1]}")
        k = r["kpis"]
        lift = k["CL*A"]
        pad = s.wing.solve_statics(s.wing.pad_load())
        # Rear load acts at the rear axle, so its moment about that axle is zero.
        front = k["%Front"] * lift / (lift - self.rear_area)
        return {
            "objective": lift,
            "CL*A": lift,
            "CD*A": k["CD*A"],
            "%Front": front,
            "deflection_200N_mm": float(1000 * abs(pad["u_s"][:, 2]).max()),
            "droop_30mps_mm": 1000 * r["fsi"]["droop"],
            "h_front_mm": float(1000 * s.reference[:, 2].min()),
            "stress": r["fsi"]["sigma_max"],
        }

    def grad_enabled(self) -> bool:
        torch = sys.modules.get("torch")
        return self.enabled and (torch is None or torch.is_grad_enabled())

    def __call__(
        self, x: np.ndarray, *, compute_grad: bool = True
    ) -> dict[str, Any] | tuple[dict[str, float], dict[str, np.ndarray]]:
        if not compute_grad or not self.grad_enabled():
            return self.forward(x)
        return self._differentiate(x)

    def as_torch_module(self) -> Any:
        # The upstream autograd.Function runs forward inside no_grad, after
        # checking requires_grad and the caller's grad mode. Its CUDA backward
        # seed is transferred through DeviceTensorView (kDLCUDA).
        def objective(x):
            values, grad = self._differentiate(x)
            return values["objective"], grad["objective"]

        module = compat.AdjointObjectiveModule(
            objective, forward_only_fn=lambda x: self.forward(x)["objective"]
        )
        return module if self.enabled else lambda x: module(x.detach())

    def _differentiate(self, x):
        values = self.forward(x)
        s = self.solver
        ac = s.fluid
        m = ac.mesh
        (stiff,) = self.param.eval_structure(x)
        lin = Linearization(ac)
        load = LoadTransfer(s)
        geom = CutCellVJP(
            Surface(s.vertices[s.triangles], s.tags),
            getattr(s, "full_mesh", m),
            **ac.opts,
        )
        q = 0.5 * ac.rho * ac.speed**2
        span = getattr(s, "span_scale", 1.0)
        grad = {}
        surface_grads: dict[str, np.ndarray] = {}
        stiff_grads: dict[str, float] = {}
        zero = np.zeros_like(s.vertices)
        height = zero.copy()
        height[s.reference[:, 2].argmin(), 2] = 1000
        grad["h_front_mm"] = self.param.vjp(x, height)
        surface_grads["h_front_mm"] = height
        stiff_grads["h_front_mm"] = 0.0
        grad["deflection_200N_mm"] = self.param.vjp(
            x, zero, [-values["deflection_200N_mm"] / stiff]
        )
        surface_grads["deflection_200N_mm"] = zero
        stiff_grads["deflection_200N_mm"] = -values["deflection_200N_mm"] / stiff
        for name in ("CL*A", "CD*A", "%Front", "droop_30mps_mm", "stress"):
            direct = np.zeros_like(load.force)
            centroid = np.zeros_like(direct)
            bu = np.zeros_like(s.u_s)
            bs = 0.0
            if name in ("CL*A", "CD*A"):
                direct[:, 2 if name == "CL*A" else 0] = 1 / q
            elif name == "%Front":
                L = s.cfg["wheelbase"]
                denom = q * (values["CL*A"] - self.rear_area)
                direct[:, 2] = (
                    100 * (1 - m.facet_center[:, 0] / L) - values[name]
                ) / denom
                centroid[:, 0] = -100 * load.force[:, 2] / (L * denom)
            elif name == "stress":
                bu, bs = stress_partials(s.wing, s.u_s @ s.rotation.T, stiff)
                bu = bu @ s.rotation
            else:
                b = zero.copy()
                b[(s.reference - s.vertices)[:, 2].argmax(), 2] = -1000
                bu = s.mapper.map_force(b)
            # lam = -psi_s. Include the explicit geometry dependence of
            # applied loads in both the structural RHS and the total derivative.
            lam = np.zeros_like(bu)
            for step in range(30):
                self.remaining()
                force, center, corners = load.reverse(s.mapper.map_displacement(lam))
                bf = span * (force + direct)
                psi = lin.transpose(-lin.load_state(bf))
                seeds = lin.geometry(psi, bf, center + centroid)
                if hasattr(s, "full_mesh"):
                    seeds = s.expand_seeds(seeds)
                gx = geom(**seeds)
                bx = zero.copy()
                np.add.at(bx, s.triangles, gx)
                np.add.at(bx, load.ids, corners)
                rhs = bu + s.mapper.map_force(bx)
                rhs = rhs @ s.rotation.T
                rhs.ravel()[s.wing.mask] = 0
                trial = s.wing.solve_adjoint(rhs) @ s.rotation
                self.iterations += 1
                if step == 0:
                    scale = max(np.linalg.norm(rhs), 1e-30)
                else:
                    # K lam is exactly the previous block RHS.
                    drop = np.linalg.norm(rhs - previous) / scale
                    if drop <= 1e-9:
                        self.residuals[name] = float(drop)
                        break
                previous = rhs
                lam = trial
            else:
                raise RuntimeError(f"adjoint did not converge for {name}")
            ds = float(bs - np.vdot(lam, s.f_s) / stiff)
            surface_grads[name] = bx.copy()
            stiff_grads[name] = ds
            grad[name] = self.param.vjp(x, bx, [ds])
        grad["objective"] = grad["CL*A"]
        surface_grads["objective"] = surface_grads["CL*A"]
        stiff_grads["objective"] = stiff_grads["CL*A"]
        self.last_surface_gradients = surface_grads
        self.last_stiffness_gradients = stiff_grads
        return values, grad


class RigidAeroAdjoint:
    """Pure-fluid discrete adjoint optimizer model for external 3D CAD surfaces."""

    def __init__(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        tags: np.ndarray,
        param: Any,
        cfg: dict[str, Any],
        plan: dict[str, Any],
        backend: str = "native_cpu",
        *,
        domain: dict[str, Any],
        linear_solver: str = "auto",
        max_wall_sec: float | None = None,
    ) -> None:
        self.reference = np.asarray(vertices, dtype=float).copy()
        self.triangles = np.asarray(triangles, dtype=int).copy()
        self.tags = np.asarray(tags)
        self.param = param
        self.cfg = cfg
        self.plan = plan
        self.backend = backend
        self.domain = dict(domain)
        self.linear_solver = linear_solver
        self.deadline = None if max_wall_sec is None else perf_counter() + max_wall_sec
        ad = cfg.get("differentiation", {})
        self.enabled = ad.get("enabled", True) and ad.get("mode", "adjoint") == "adjoint"
        self.flow_cfg = dict(
            cfg,
            steps=max(25, int(cfg.get("steps", 25))),
            farfield=True,
            cfl=0.8,
            tolerance=max(float(cfg.get("fsi", {}).get("fluid_tol", 1e-6)), 1e-7),
            linear_solver=linear_solver,
        )
        self.evaluations = 0
        self.iterations = 0
        self.fluid: CutCellACSolver | None = None
        self.vertices = self.reference.copy()
        self.last_surface_gradients: dict[str, np.ndarray] = {}
        self.last_metrics: dict[str, float] | None = None

    def remaining(self) -> float | None:
        if self.deadline is not None:
            t = self.deadline - perf_counter()
            if t <= 0:
                raise BudgetExceededError("CAD adjoint optimization exceeded --max-wall-sec")
            return t
        return None

    def grad_enabled(self) -> bool:
        torch = sys.modules.get("torch")
        return self.enabled and (torch is None or torch.is_grad_enabled())

    def forward(self, x: np.ndarray) -> dict[str, float]:
        self.remaining()
        verts = self.param.eval_surface(x)
        if not np.isfinite(verts).all() or verts[:, 2].min() <= 0:
            raise ValueError("Deformed CAD geometry intersects ground or is non-finite")
        self.vertices = verts
        surface = Surface(verts[self.triangles], self.tags)
        mesh = cutcell_builder.build(surface, enforce_2to1=True, **self.domain)
        if float(np.max(abs(mesh.closure()))) > 1e-12:
            raise ValueError("Invalid Cut-Cell closure during CAD optimization")
        ac = CutCellACSolver(mesh, self.flow_cfg, self.plan, self.backend)
        if self.fluid is not None:
            from ..physics.coupled_fsi import _warm_start

            _warm_start(ac, self.fluid)
        else:
            warm_cfg = dict(self.flow_cfg, steps=min(20, int(self.flow_cfg.get("steps", 20))))
            ac_warm = CutCellACSolver(mesh, warm_cfg, self.plan, self.backend)
            ac_warm.state = ac.state
            ac_warm.forward(self.remaining())
        try:
            res = steady_solve(ac, self.remaining(), linear_solver=self.linear_solver)
        except RuntimeError:
            warm_cfg = dict(self.flow_cfg, steps=35)
            prev_cfg = ac.cfg
            ac.cfg = warm_cfg
            ac.forward(self.remaining())
            ac.cfg = prev_cfg
            res = steady_solve(ac, self.remaining(), linear_solver=self.linear_solver)

        self.fluid = ac
        self.evaluations += 1
        force = ac.forces(ac.state)
        q = 0.5 * ac.rho * ac.speed**2
        total_f = force.sum(0)
        lift = float(total_f[2] / q)
        drag = float(total_f[0] / q)
        wb = float(self.cfg.get("wheelbase", 1.55))
        front_pct = (
            float(100.0 * (force[:, 2] * (1.0 - mesh.facet_center[:, 0] / wb)).sum() / max(abs(total_f[2]), 1e-12))
            if abs(total_f[2]) > 1e-12
            else 50.0
        )
        metrics = {
            "objective": lift,
            "CL*A": lift,
            "CD*A": drag,
            "L/D": float(-lift / max(abs(drag), 1e-12)),
            "%Front": front_pct,
            "h_front_mm": float(1000.0 * verts[:, 2].min()),
            "steps": int(res["steps"]),
            "residual": float(res["residual"]),
        }
        self.last_metrics = metrics
        return metrics

    def __call__(
        self, x: np.ndarray, *, compute_grad: bool = True
    ) -> dict[str, float] | tuple[dict[str, float], dict[str, np.ndarray]]:
        if not compute_grad or not self.grad_enabled():
            return self.forward(x)
        return self._differentiate(x)

    def _differentiate(self, x: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        values = self.forward(x)
        assert self.fluid is not None
        ac = self.fluid
        m = ac.mesh
        lin = Linearization(ac, linear_solver=self.linear_solver)
        geom = CutCellVJP(Surface(self.vertices[self.triangles], self.tags), m, **ac.opts)
        force = ac.forces(ac.state)
        q = 0.5 * ac.rho * ac.speed**2
        wb = float(self.cfg.get("wheelbase", 1.55))
        grad: dict[str, np.ndarray] = {}
        surface_grads: dict[str, np.ndarray] = {}
        zero = np.zeros_like(self.vertices)
        height = zero.copy()
        height[self.vertices[:, 2].argmin(), 2] = 1000.0
        grad["h_front_mm"] = self.param.vjp(x, height)
        surface_grads["h_front_mm"] = height

        for name in ("CL*A", "CD*A", "%Front"):
            bf = np.zeros_like(force)
            centroid = np.zeros_like(bf)
            if name in ("CL*A", "CD*A"):
                bf[:, 2 if name == "CL*A" else 0] = 1.0 / q
            else:
                denom = q * values["CL*A"]
                if abs(denom) > 1e-12:
                    bf[:, 2] = (100.0 * (1.0 - m.facet_center[:, 0] / wb) - values["%Front"]) / denom
                    centroid[:, 0] = -100.0 * force[:, 2] / (wb * denom)
            psi = lin.transpose(-lin.load_state(bf))
            seeds = lin.geometry(psi, bf, centroid)
            gx = geom(**seeds)
            bx = zero.copy()
            np.add.at(bx, self.triangles, gx)
            self.iterations += 1
            surface_grads[name] = bx
            grad[name] = self.param.vjp(x, bx)

        grad["objective"] = grad["CL*A"]
        surface_grads["objective"] = surface_grads["CL*A"]
        self.last_surface_gradients = surface_grads
        return values, grad


class FRRigidAeroAdjoint:
    """Pure-fluid smooth SDF discrete adjoint backed by ``HPAdaptiveACFRSolver`` (p >= 2)."""

    def __init__(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        tags: np.ndarray,
        param: Any,
        cfg: dict[str, Any],
        plan: dict[str, Any],
        backend: str = "native_cpu",
        *,
        domain: dict[str, Any] | None = None,
        p_init: int = 2,
        init_level: int | None = None,
        max_level: int | None = None,
        linear_solver: str = "auto",
        max_wall_sec: float | None = None,
    ) -> None:
        self.reference = np.asarray(vertices, dtype=float).copy()
        self.triangles = np.asarray(triangles, dtype=int).copy()
        self.tags = np.asarray(tags)
        self.param = param
        self.cfg = cfg
        self.plan = plan
        self.backend = backend
        self.linear_solver = linear_solver
        self.deadline = None if max_wall_sec is None else perf_counter() + max_wall_sec
        ad = cfg.get("differentiation", {})
        self.enabled = ad.get("enabled", True) and ad.get("mode", "adjoint") == "adjoint"

        dom = dict(domain or {})
        lo = self.reference.min(0)
        hi = self.reference.max(0)
        span_max = float(np.max(hi - lo))
        length = float(dom.get("length", max(2.2 * span_max, 0.8)))
        origin = tuple(
            dom.get(
                "origin",
                (
                    float(lo[0] - 0.35 * length),
                    float(0.5 * (lo[1] + hi[1]) - 0.5 * length),
                    0.0,
                ),
            )
        )
        opts = cfg.get("fsi", {})
        lvl_init = int(init_level if init_level is not None else dom.get("level", opts.get("level", 2)))
        lvl_init = max(1, lvl_init)
        lvl_max = int(max_level if max_level is not None else lvl_init)
        p_eff = max(2, int(p_init))
        rho = float(cfg.get("rho", 1.225))
        speed = float(cfg.get("speed", 30.0))
        nu = float(cfg.get("nu", float(cfg.get("mu", 1.8e-5)) / rho))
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
        self.tol = max(float(opts.get("fluid_tol", 1e-7)), 1e-8)
        self.evaluations = 0
        self.iterations = 0
        self.fluid: HPAdaptiveACFRSolver | None = None
        self.vertices = self.reference.copy()
        self.last_surface_gradients: dict[str, np.ndarray] = {}
        self.last_metrics: dict[str, float] | None = None

    def remaining(self) -> float | None:
        if self.deadline is not None:
            t = self.deadline - perf_counter()
            if t <= 0:
                raise BudgetExceededError("FR CAD adjoint optimization exceeded --max-wall-sec")
            return t
        return None

    def grad_enabled(self) -> bool:
        torch = sys.modules.get("torch")
        return self.enabled and (torch is None or torch.is_grad_enabled())

    def _brinkman_force_and_mx(self) -> tuple[float, float, float]:
        assert self.fluid is not None
        fx = 0.0
        fz = 0.0
        mx = 0.0
        rho = float(self.fluid.cfg.rho)
        for e, o in enumerate(self.fluid.octants):
            sig = self.fluid._elem_sigma[e]
            if sig is None:
                continue
            lo, hi = o.bounds(origin=self.fluid.cfg.domain_origin, size=self.fluid.cfg.domain_size)
            J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
            line, _, _, _ = self.fluid._ops(int(self.fluid.orders[e]))
            w3 = (
                line.weights[:, None, None]
                * line.weights[None, :, None]
                * line.weights[None, None, :]
            )
            diff = self.fluid.states[e][1:4] - self.fluid._elem_solid_vel[e]
            df = (rho * J_e) * (w3 * sig)[None, ...] * diff
            fx += float(np.sum(df[0]))
            fz += float(np.sum(df[2]))
            mx += float(np.sum(df[2] * self.fluid.elem_xyz(e)[..., 0]))
        return fx, fz, mx

    def forward(self, x: np.ndarray) -> dict[str, float]:
        self.remaining()
        verts = self.param.eval_surface(x)
        if not np.isfinite(verts).all() or verts[:, 2].min() <= 0:
            raise ValueError("Deformed CAD geometry intersects ground or is non-finite")
        self.vertices = verts
        surface = Surface(verts[self.triangles], self.tags)
        sdf = SignedDistanceField(surface, eps=self.fr_cfg.ibm_eps)
        if self.fluid is None:
            ac = HPAdaptiveACFRSolver(self.fr_cfg, mode="octree")
            if self.fr_cfg.max_level > self.fr_cfg.init_level:
                ac.refine_near_surface(sdf, self.fr_cfg.max_level, attach=True)
            else:
                ac.attach_sdf(sdf, eps=self.fr_cfg.ibm_eps)
            warmup = 3
        else:
            ac = self.fluid
            ac.attach_sdf(sdf, eps=self.fr_cfg.ibm_eps)
            warmup = 0

        res = fr_steady_solve(
            ac,
            max_wall_sec=self.remaining(),
            tol=self.tol,
            warmup_steps=warmup,
            linear_solver=self.linear_solver,
        )
        self.fluid = ac
        self.evaluations += 1

        drag_f, lift_f, mx_f = self._brinkman_force_and_mx()
        q = 0.5 * ac.cfg.rho * (ac.cfg.u_ref ** 2)
        lift = float(lift_f / q)
        drag = float(drag_f / q)
        wb = float(self.cfg.get("wheelbase", 1.55))
        front_pct = (
            float(100.0 * (lift_f - mx_f / wb) / lift_f)
            if abs(lift_f) > 1e-12
            else 50.0
        )
        metrics = {
            "objective": lift,
            "CL*A": lift,
            "CD*A": drag,
            "L/D": float(-lift / max(abs(drag), 1e-12)),
            "%Front": front_pct,
            "h_front_mm": float(1000.0 * verts[:, 2].min()),
            "steps": int(res["steps"]),
            "residual": float(res["residual"]),
        }
        self.last_metrics = metrics
        return metrics

    def __call__(
        self, x: np.ndarray, *, compute_grad: bool = True
    ) -> dict[str, float] | tuple[dict[str, float], dict[str, np.ndarray]]:
        if not compute_grad or not self.grad_enabled():
            return self.forward(x)
        return self._differentiate(x)

    def _differentiate(self, x: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        values = self.forward(x)
        assert self.fluid is not None
        ac = self.fluid
        lin = FRLinearization(ac, linear_solver=self.linear_solver, ptc_inv_dtau=0.0)
        adj = FRDiscreteAdjoint(ac, linear_solver=self.linear_solver, linearization=lin)

        q = 0.5 * ac.cfg.rho * (ac.cfg.u_ref ** 2)
        wb = float(self.cfg.get("wheelbase", 1.55))
        grad: dict[str, np.ndarray] = {}
        surface_grads: dict[str, np.ndarray] = {}
        zero = np.zeros_like(self.vertices)
        height = zero.copy()
        height[self.vertices[:, 2].argmin(), 2] = 1000.0
        grad["h_front_mm"] = self.param.vjp(x, height)
        surface_grads["h_front_mm"] = height

        _, fz, _ = self._brinkman_force_and_mx()
        for name in ("CL*A", "CD*A", "%Front"):
            if name == "CL*A":
                out = adj.surface_gradient(
                    [0.0, 0.0, 1.0 / q],
                    vertices=self.vertices,
                    triangles=self.triangles,
                )
            elif name == "CD*A":
                out = adj.surface_gradient(
                    [1.0 / q, 0.0, 0.0],
                    vertices=self.vertices,
                    triangles=self.triangles,
                )
            else:
                if abs(fz) > 1e-12:
                    front_val = values["%Front"]
                    out = adj.surface_gradient(
                        [0.0, 0.0, 0.0],
                        spatial_weights_fn=lambda xyz, fv=front_val, denom=fz: np.stack(
                            [
                                np.zeros_like(xyz[..., 0]),
                                np.zeros_like(xyz[..., 0]),
                                (100.0 * (1.0 - xyz[..., 0] / wb) - fv) / denom,
                            ],
                            axis=-1,
                        ),
                        vertices=self.vertices,
                        triangles=self.triangles,
                    )
                else:
                    out = {"grad_vertices": zero.copy()}
            self.iterations += 1
            bx = out["grad_vertices"]
            surface_grads[name] = bx
            grad[name] = self.param.vjp(x, bx)

        grad["objective"] = grad["CL*A"]
        surface_grads["objective"] = surface_grads["CL*A"]
        self.last_surface_gradients = surface_grads
        return values, grad


class FRCoupledFSIAdjoint:
    """Partitioned discrete adjoint for ``CoupledFRFSISolver`` (p >= 2 octree FR + Q1 FEM)."""

    def __init__(
        self,
        solver: CoupledFRFSISolver,
        param: Any,
        *,
        rear_area: float = 0.0,
        max_wall_sec: float | None = None,
    ) -> None:
        self.solver, self.param = solver, param
        self.density = solver.wing.rho_elem.copy()
        self.rear_area = rear_area
        self.deadline = None if max_wall_sec is None else perf_counter() + max_wall_sec
        ad = solver.cfg.get("differentiation", {})
        self.enabled = ad.get("enabled", False) and ad.get("mode") == "adjoint"
        self.iterations = 0
        self.residuals: dict[str, float] = {}
        self.evaluations = 0
        self.last_surface_gradients: dict[str, np.ndarray] = {}
        self.last_stiffness_gradients: dict[str, float] = {}

    def remaining(self) -> float | None:
        if self.deadline is not None:
            t = self.deadline - perf_counter()
            if t <= 0:
                raise BudgetExceededError("FR FSI optimization exceeded --max-wall-sec")
            return t
        return None

    def forward(self, x: np.ndarray) -> dict[str, float]:
        self.remaining()
        s = self.solver
        s.reference = self.param.eval_surface(x)
        (stiff,) = self.param.eval_structure(x)
        s.wing.rho_elem[:] = self.density * stiff ** (1.0 / s.wing.solid.penal)
        s.rebuild(
            s.reference + s.mapper.map_displacement(s.u_s),
            s.fluid if self.evaluations else None,
        )
        self.result = r = s.forward(None, self.remaining())
        self.evaluations += 1
        if not r["converged"]:
            raise RuntimeError(f"FR FSI failed to converge: {r['fsi']['history'][-1]}")
        k = r["kpis"]
        lift = k["CL*A"]
        pad = s.wing.solve_statics(s.wing.pad_load())
        denom_lift = lift - self.rear_area
        front = k["%Front"] * lift / denom_lift if abs(denom_lift) > 1e-12 else k["%Front"]
        return {
            "objective": lift,
            "CL*A": lift,
            "CD*A": k["CD*A"],
            "%Front": front,
            "deflection_200N_mm": float(1000.0 * abs(pad["u_s"][:, 2]).max()),
            "droop_30mps_mm": 1000.0 * r["fsi"]["droop"],
            "h_front_mm": float(1000.0 * s.reference[:, 2].min()),
            "stress": r["fsi"]["sigma_max"],
        }

    def grad_enabled(self) -> bool:
        torch = sys.modules.get("torch")
        return self.enabled and (torch is None or torch.is_grad_enabled())

    def __call__(
        self, x: np.ndarray, *, compute_grad: bool = True
    ) -> dict[str, Any] | tuple[dict[str, float], dict[str, np.ndarray]]:
        if not compute_grad or not self.grad_enabled():
            return self.forward(x)
        return self._differentiate(x)

    def as_torch_module(self) -> Any:
        def objective(x):
            values, grad = self._differentiate(x)
            return values["objective"], grad["objective"]

        module = compat.AdjointObjectiveModule(
            objective, forward_only_fn=lambda x: self.forward(x)["objective"]
        )
        return module if self.enabled else lambda x: module(x.detach())

    def _differentiate(self, x: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        values = self.forward(x)
        s = self.solver
        ac = s.fluid
        assert ac is not None
        (stiff,) = self.param.eval_structure(x)
        lin = FRLinearization(ac, linear_solver=s.linear_solver, ptc_inv_dtau=0.0)
        adj = FRDiscreteAdjoint(ac, linear_solver=s.linear_solver, linearization=lin)

        q = 0.5 * ac.cfg.rho * (ac.cfg.u_ref ** 2)
        span = float(getattr(s, "span_scale", 1.0))
        grad: dict[str, np.ndarray] = {}
        surface_grads: dict[str, np.ndarray] = {}
        stiff_grads: dict[str, float] = {}
        zero = np.zeros_like(s.vertices)

        height = zero.copy()
        height[s.reference[:, 2].argmin(), 2] = 1000.0
        grad["h_front_mm"] = self.param.vjp(x, height)
        surface_grads["h_front_mm"] = height
        stiff_grads["h_front_mm"] = 0.0

        grad["deflection_200N_mm"] = self.param.vjp(
            x, zero, [-values["deflection_200N_mm"] / stiff]
        )
        surface_grads["deflection_200N_mm"] = zero
        stiff_grads["deflection_200N_mm"] = -values["deflection_200N_mm"] / stiff

        _, fz, _ = s.brinkman_cop_x()
        wb = float(s.cfg.get("wheelbase", 1.6))

        for name in ("CL*A", "CD*A", "%Front", "droop_30mps_mm", "stress"):
            bu = np.zeros_like(s.u_s)
            bs = 0.0
            direct_elem_w: list[np.ndarray | None] = [None] * ac.n_elem

            if name in ("CL*A", "CD*A"):
                axis = 2 if name == "CL*A" else 0
                for e in range(ac.n_elem):
                    sig = ac._elem_sigma[e]
                    if sig is None:
                        continue
                    w_e = np.zeros((3, *sig.shape), dtype=np.float64)
                    w_e[axis] = span / q
                    direct_elem_w[e] = w_e
            elif name == "%Front":
                denom = q * (values["CL*A"] - self.rear_area)
                if abs(denom) > 1e-12:
                    for e in range(ac.n_elem):
                        sig = ac._elem_sigma[e]
                        if sig is None:
                            continue
                        w_e = np.zeros((3, *sig.shape), dtype=np.float64)
                        w_e[2] = (
                            span * (100.0 * (1.0 - ac.elem_xyz(e)[..., 0] / wb) - values[name])
                        ) / denom
                        direct_elem_w[e] = w_e
            elif name == "stress":
                bu, bs = stress_partials(s.wing, s.u_s @ s.rotation.T, stiff)
                bu = bu @ s.rotation
            else:
                b = zero.copy()
                b[(s.reference - s.vertices)[:, 2].argmax(), 2] = -1000.0
                bu = s.mapper.map_force(b)

            lam = np.zeros_like(bu)
            scale = 1.0
            previous = None
            for step in range(30):
                self.remaining()
                v_surf = s.mapper.map_displacement(lam)
                tot_w: list[np.ndarray | None] = [None] * ac.n_elem
                for e in range(ac.n_elem):
                    sig = ac._elem_sigma[e]
                    q_e = ac._elem_sdf_query[e]
                    if sig is None or q_e is None:
                        continue
                    w_v_flat = np.zeros((len(q_e["tri_ids"]), 3), dtype=np.float64)
                    for k in range(3):
                        w_v_flat += v_surf[s.triangles[q_e["tri_ids"], k]] * q_e["bary"][:, k : k + 1]
                    w_v = np.moveaxis(w_v_flat.reshape(*sig.shape, 3), -1, 0) * span
                    if direct_elem_w[e] is not None:
                        w_v = w_v + direct_elem_w[e]  # type: ignore[operator]
                    tot_w[e] = w_v

                bx = adj.surface_gradient(
                    [0.0, 0.0, 0.0],
                    elem_weights=tot_w,
                    vertices=s.vertices,
                    triangles=s.triangles,
                )["grad_vertices"]
                rhs = bu + s.mapper.map_force(bx)
                rhs = rhs @ s.rotation.T
                rhs.ravel()[s.wing.mask] = 0.0
                trial = s.wing.solve_adjoint(rhs) @ s.rotation
                self.iterations += 1
                if step == 0:
                    scale = max(float(np.linalg.norm(rhs)), 1e-30)
                else:
                    assert previous is not None
                    drop = float(np.linalg.norm(rhs - previous)) / scale
                    if drop <= 1e-9:
                        self.residuals[name] = drop
                        break
                previous = rhs
                lam = trial
            else:
                raise RuntimeError(f"FR FSI adjoint did not converge for {name}")

            ds = float(bs - np.vdot(lam, s.f_s) / stiff)
            surface_grads[name] = bx.copy()
            stiff_grads[name] = ds
            grad[name] = self.param.vjp(x, bx, [ds])

        grad["objective"] = grad["CL*A"]
        surface_grads["objective"] = surface_grads["CL*A"]
        stiff_grads["objective"] = stiff_grads["CL*A"]
        self.last_surface_gradients = surface_grads
        self.last_stiffness_gradients = stiff_grads
        return values, grad
