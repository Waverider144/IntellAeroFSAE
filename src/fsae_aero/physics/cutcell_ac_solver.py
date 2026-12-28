"""Gate 0 body-fitted AC-FR section. All distances are in metres."""

from dataclasses import dataclass
from itertools import product
import sys
import time

import numpy as np
from .. import compat
from ..budget import BudgetExceededError
from . import aero_kpis, kernels


@dataclass(frozen=True)
class ZeroOverheadADSwitch:
    config: compat.DifferentiationConfig

    def run(self, forward, adjoint, compute_grad=None):
        if (
            compute_grad is False
            or not self.config.enabled
            or self.config.mode == "none"
        ):
            return forward()
        torch = sys.modules.get("torch")
        if torch is not None and not torch.is_grad_enabled():
            return forward()
        if adjoint is None:
            raise NotImplementedError(
                "The coupled wing adjoint is scheduled for Gate 3"
            )
        return adjoint(forward)


def section(p, level):
    # Remove three strips from the logical grid. Raise their trailing edges
    # with a continuous shear that vanishes at the ground and tunnel roof.
    s = 2**level
    nx, ny = 48 * s, 20 * s
    x, y, z = np.meshgrid(
        np.arange(nx + 1) / s, np.arange(ny + 1) / s, [0, 1], indexing="ij"
    )
    rise = np.interp(
        x, [0, 8, 18, 20, 27, 29, 34, 36, 48], [0, 0, 1.4, 1.4, 3, 3, 4.6, 0, 0]
    )
    y = y + rise * np.interp(y, [0, 4, 9, 20], [0, 1, 1, 0])
    vertices = np.column_stack([0.025 * x.ravel(), 0.025 * y.ravel(), z.ravel()])
    labels = np.zeros((nx, ny), int)
    for i, (a, b, j) in enumerate(((8, 18, 4), (20, 27, 5), (29, 34, 6)), 1):
        labels[a * s : b * s, j * s : (j + 1) * s] = i
    ix, iy = np.nonzero(labels == 0)
    cells = np.stack(
        [
            2 * ((ix + dx) * (ny + 1) + iy + dy) + dz
            for dx, dy, dz in product(range(2), repeat=3)
        ],
        axis=1,
    )
    mesh = compat.CurvedHexDGMesh.from_hex_mesh(
        vertices, cells, order=p, node_type="gauss"
    )
    if mesh.J.min() <= 0:
        raise ValueError("Nonpositive element Jacobian")
    mesh.face_bc_ids[ix == 0, 0] = 3
    mesh.face_bc_ids[ix == nx - 1, 1] = 4
    mesh.face_bc_ids[iy == 0, 2] = 2
    # Remaining outer faces are symmetry planes, including the unit span ends.
    wall = np.zeros((len(ix), 4), int)
    for f, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        wall[:, f] = np.pad(labels, 1)[ix + dx + 1, iy + dy + 1]
    e, f = np.nonzero(wall)
    return mesh, e, f, wall[e, f]


class SectionSolver:
    def __init__(self, cfg, plan, backend):
        self.cfg = cfg
        self.rho = cfg["rho"]
        self.mu = cfg["mu"]
        self.opts = dict(cuda=backend == "cuda", precision=plan["extension_precision"])
        g, e, f, self.labels = section(plan["p"], plan["level"])
        self.g, self.e, self.f = g, e, f
        u = cfg["speed"]
        self.ac = compat.IncompressibleACHexFR(
            None,
            dg_mesh=g,
            nu=self.mu / self.rho,
            rho=self.rho,
            zeta=4 * u * u,
            wall_vel=(cfg["ground_speed"], 0, 0),
            inlet_vel=(u, 0, 0),
            backend=backend,
        )
        self.centers = g.xyz.mean((1, 2, 3))
        self.weights = g.vol_weights / g.vol_elem[:, None]
        self.normals = g.face_normals[e, f].mean((1, 2))
        self.area = np.einsum("fij,i,j->f", g.face_sJ[e, f], g.w_1d, g.w_1d)
        self.wall_xyz = self.trace(g.xyz)
        # Sample one cell behind the wall-adjacent cell along the inward direction.
        other = g.neighbors[e, f ^ 1]
        self.exchange = np.where(other < 0, e, other)
        self.distance = np.einsum(
            "ij,ij->i", self.wall_xyz - self.centers[self.exchange], self.normals
        )
        x, y, _ = self.centers.T
        self.box = np.flatnonzero((x > 0.9) & (x < 1.0) & (y > 0.125) & (y < 0.325))
        self.wheel = (x - 1.1) ** 2 + (y - 0.1) ** 2 < 0.09**2
        self.dt = 0.22 * g.h_min_elem.min() / ((2 * g.order + 1) * 4 * u)

    def trace(self, field):
        # Plane faces on trilinear extrusions. Interpolate to each wall then
        # integrate the remaining two reference coordinates with Gauss weights.
        g = self.g
        out = np.empty((len(self.e), field.shape[-1]))
        for f in range(4):
            mask = self.f == f
            values = np.moveaxis(field[self.e[mask]], 1 + f // 2, 1)
            out[mask] = (
                np.einsum(
                    "eijkv,i,j,k->ev", values, g.rR if f % 2 else g.rL, g.w_1d, g.w_1d
                )
                / 4
            )
        return out

    def sources(self, U):
        velocity = np.einsum(
            "evn,en->ev", U[:, 1:].reshape(len(U), 3, -1), self.weights
        )
        v = velocity[self.exchange]
        normal = self.normals
        slip = v - (v * normal).sum(1)[:, None] * normal
        shear = kernels.evaluate(
            "wall",
            np.column_stack([slip, self.distance]),
            self.rho,
            self.mu,
            mode=int(self.cfg["wall_law"] == "reichardt"),
            **self.opts,
        )[:, :3]
        rad = self.cfg["radiator"]
        coeff = np.broadcast_to([rad["D"]] * 3 + [rad["F"]] * 3, (len(self.box), 6))
        sink = kernels.evaluate(
            "sink",
            np.column_stack([velocity[self.box], coeff]),
            self.rho,
            self.mu,
            **self.opts,
        )
        return velocity, shear, sink

    def rhs(self, U):
        rhs = self.ac.eval_rhs(U)
        velocity, shear, sink = self.sources(U)
        accel = np.zeros_like(velocity)
        np.add.at(
            accel,
            self.e,
            shear * (self.area / self.g.vol_elem[self.e])[:, None] / self.rho,
        )
        accel[self.box] += sink / self.rho
        omega = self.cfg["wheel_omega"]
        if omega:
            accel[self.wheel] += compat.mrf(
                self.centers[self.wheel],
                velocity[self.wheel],
                (0, 0, omega),
                origin=(1.1, 0.1, 0.5),
            )
        rhs[:, 1:] += accel[:, :, None, None, None]
        return rhs

    def kpis(self, U):
        v, shear, sink = self.sources(U)
        pressure = self.rho * self.trace(U[:, 0, ..., None])[:, 0]
        wing = dict(
            x=self.wall_xyz,
            area=self.area,
            n=self.normals,
            pressure=pressure,
            traction=shear,
            distance=self.distance,
            rho=np.full_like(pressure, self.rho),
            nu=np.full_like(pressure, self.mu / self.rho),
        )
        vol = self.g.vol_elem[self.box]
        # Average streamwise mass flux through the 0.10 m deep core.
        rad = dict(
            velocity=v[self.box],
            area=vol / 0.1,
            n=np.broadcast_to([1.0, 0, 0], (len(vol), 3)),
            rho=np.full_like(vol, self.rho),
        )
        return aero_kpis.integrate(wing, self.labels, rad, -vol @ sink, self.cfg)

    def solve(self, *, compute_grad=None, adjoint=None, max_wall_sec=None):
        switch = ZeroOverheadADSwitch(
            compat.DifferentiationConfig(**self.cfg["differentiation"])
        )
        return switch.run(lambda: self.forward(max_wall_sec), adjoint, compute_grad)

    def forward(self, max_wall_sec):
        start = time.monotonic()
        state = np.zeros((self.g.n_elem, 4) + (self.ac.m,) * 3)
        state[:, 1] = self.cfg["speed"]
        stop = compat.ResidualEarlyStop()
        for step in range(1, self.cfg["steps"] + 1):
            new, _ = compat.step_rk324_embedded(self.rhs, state, self.dt)
            residual = float(np.max(abs(new - state)) / self.cfg["speed"] ** 2)
            if not np.isfinite(residual):
                raise ValueError("AC-FR diverged")
            state = new
            if max_wall_sec is not None and time.monotonic() - start > max_wall_sec:
                raise BudgetExceededError("solve exceeded --max-wall-sec")
            ctx = compat.FunctionObjectContext(
                step, step * self.dt, residual, {}, self.dt, None, None
            )
            if stop.on_step(ctx).get("stop"):
                break
        return dict(
            backend=self.ac.backend_used,
            steps=step,
            dt=float(self.dt),
            residual=residual,
            converged=stop.triggered,
            kpis=self.kpis(state),
        )
