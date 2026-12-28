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
from ..geometry.ingest import Surface
from ..geometry.sensitivity import CutCellVJP
from ..physics.steady_ac import Linearization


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
