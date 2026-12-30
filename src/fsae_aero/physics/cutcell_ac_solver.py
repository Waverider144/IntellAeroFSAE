"""Gate 0 body-fitted AC-FR section. All distances are in metres."""

from dataclasses import dataclass
from itertools import product
import sys
import time

import numpy as np
from .. import compat
from ..budget import BudgetExceededError
from . import aero_kpis, kernels
from .tble_wall_model import compute_facet_dp_ds, solve_tble_1d
from .turbulence import FVTurbulenceZone, normalize_turb_model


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
                "Pass an adjoint callback or use opt with a composite design"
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
        vcjh_opt = plan.get("vcjh", cfg.get("vcjh", None))
        ac_flux_opt = plan.get("ac_flux", cfg.get("ac_flux", "rusanov"))
        self.ac = compat.IncompressibleACHexFR(
            None,
            dg_mesh=g,
            nu=self.mu / self.rho,
            rho=self.rho,
            zeta=4 * u * u,
            ac_flux=ac_flux_opt,
            vcjh=vcjh_opt,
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


class CutCellACSolver:
    """Cell-average AC finite volumes on nonconforming Cartesian leaves.

    The state uses the AC-FR convention [p/rho,u,v,w]. The zero-order
    flux correction is the sum of integrated numerical face fluxes / V.
    Algebraic Prandtl mixing length closes the mean momentum equations.
    """

    def __init__(self, mesh, cfg, plan, backend="native_cpu"):
        from scipy.spatial import cKDTree

        self.mesh = m = mesh
        if not len(m.facet_cell):
            raise ValueError("no wetted facets")
        self.cfg = cfg
        if not (
            cfg.get("steps", 500) > 0
            and cfg.get("wall_interval", 1) > 0
            and cfg.get("reference_area", 1) > 0
            and cfg.get("cfl", 0.6) > 0
        ):
            raise ValueError("invalid iteration, reference area or CFL")
        if backend not in ("native_cpu", "cpu", "cuda"):
            raise ValueError("expected CPU or CUDA backend")
        self.speed = u = float(cfg["speed"])
        self.rho = cfg.get("rho", 1.2)
        self.mu = cfg.get("mu", 1.8e-5)
        self.c = np.sqrt(cfg.get("zeta", 4 * u * u))
        if (
            not np.isfinite([u, self.rho, self.mu, self.c]).all()
            or min(self.rho, self.mu, u, self.c) <= 0
        ):
            raise ValueError("positive flow scales required")
        if cfg.get("alpha_min", m.alpha_min) != m.alpha_min:
            raise ValueError("rebuild neighborhoods with requested alpha_min")
        if len(m.dx) > plan["cells"]:
            raise BudgetExceededError("mesh exceeds planned cell count")
        self.opts = dict(cuda=backend == "cuda", precision=plan["extension_precision"])
        lts_cfg = cfg.get("local_timestep", False)
        if lts_cfg == "auto":
            self.local_timestep = bool(np.max(m.dx) / np.maximum(np.min(m.dx), 1e-12) >= 4.0)
        else:
            self.local_timestep = bool(lts_cfg)
        cfl = float(cfg.get("cfl", 0.6))
        if self.local_timestep:
            self.dt_cell = cfl * m.dx / (3.0 * (self.c + u))
            self.dt = float(np.min(self.dt_cell))
            self.scale = np.divide(
                self.dt_cell, m.volume, out=np.zeros_like(m.volume), where=m.volume > 0
            )
        else:
            self.dt = cfl * min(m.dx) / (3 * (self.c + u))
            self.dt_cell = np.full(len(m.dx), self.dt, dtype=float)
            self.scale = np.divide(
                self.dt, m.volume, out=np.zeros_like(m.volume), where=m.volume > 0
            )
        self.law = cfg.get("wall_law", "spalding")
        i, j, f, area = m.faces
        k = f // 2
        self.faces = np.column_stack([i, j, (k + 1) * (2 * (f % 2) - 1)]).astype(
            np.int32
        )
        d = 0.5 * (m.dx[i] + m.dx[j])
        # Distance-limited mixing length, with an outer layer cap.
        distance = cKDTree(m.facet_center).query(m.x_c)[0]
        if abs(m.origin[2]) < 1e-12:
            distance = np.minimum(distance, m.x_c[:, 2])
        self.turb_model = normalize_turb_model(cfg.get("turb_model", "mixing_length"))
        if self.turb_model == "mixing_length":
            lm = np.minimum(0.41 * distance, cfg.get("mixing_length", 0.01))
            self.metrics = np.column_stack([area, d, 0.5 * (lm[i] + lm[j])])
            self.turb: FVTurbulenceZone | None = None
        else:
            self.metrics = np.column_stack([area, d, np.zeros_like(area)])
            self.turb = FVTurbulenceZone(
                self.turb_model,
                n_cells=len(m.dx),
                faces_packed=self.faces,
                face_area=area,
                face_dist=d,
                volumes=m.volume,
                dx=m.dx,
                wall_distance=distance,
                rho=self.rho,
                mu=self.mu,
                speed=self.speed,
                turbulence_intensity=cfg.get("turbulence_intensity", 0.01),
                viscosity_ratio=cfg.get("viscosity_ratio", 1.0),
                alpha=m.alpha,
            )
        self.dissipation = cfg.get("dissipation", 1.0)
        self.boundary = []
        end = (m.centers + 0.5 * m.dx[:, None]).max(0)
        for face in range(6):
            axis = face // 2
            sign = 2 * (face % 2) - 1
            coord = m.centers[:, axis] + sign * 0.5 * m.dx
            boundary = m.origin if sign < 0 else end
            ids = np.flatnonzero(
                np.isclose(coord, boundary[axis], rtol=0, atol=1e-12)
                & (m.beta[:, face] > 0)
            )
            self.boundary.append((ids, m.beta[ids, face] * m.dx[ids] ** 2))
        self.ground, self.garea = self.boundary[4]
        if abs(m.origin[2]) > 1e-12:
            self.ground = self.ground[:0]
            self.garea = self.garea[:0]
        self.wheel_velocity = np.zeros_like(m.facet_center)
        wheels = cfg.get("wheels", [])
        tire = np.flatnonzero(m.facet_tag == "wheels")
        if wheels and len(tire):
            axle = np.array([wheel["origin"] for wheel in wheels])
            wheel_id = cKDTree(axle).query(m.facet_center[tire])[1]
            for k, wheel in enumerate(wheels):
                ids = tire[wheel_id == k]
                omega = wheel.get("omega", cfg.get("wheel_omega", 0.0))
                if np.isscalar(omega):
                    omega = (0.0, omega, 0.0)
                self.wheel_velocity[ids] = np.cross(
                    omega, m.facet_center[ids] - axle[k]
                )
        self.boxes = []
        for kind in ("radiators", "mrf_zones"):
            for box in cfg.get(kind, []):
                ids = np.flatnonzero(
                    ((m.x_c >= box["min"]) & (m.x_c <= box["max"])).all(1)
                    & (m.alpha > 0)
                )
                self.boxes.append((kind, ids, box))
        cornering = cfg.get("cornering")
        if cornering is not None:
            radius = float(cornering["radius_m"])
            if not np.isfinite(radius) or abs(radius) < 1e-6:
                raise ValueError("cornering radius_m must be finite and nonzero")
            omega_z = float(cornering.get("omega_z", u / radius))
            origin = tuple(cornering.get("origin", (0.0, radius, 0.0)))
            self.cornering_frame = (
                (0.0, 0.0, omega_z),
                origin,
                np.flatnonzero(m.alpha > 0),
            )
        else:
            self.cornering_frame = None
        self.wall_ids = np.flatnonzero(m.A_wall > 0)
        self.facet_distance = m.facet_distance
        self.sampler = m.facet_exchange
        self._grad_denom: np.ndarray | None = None
        if self.law == "tble_1d":
            denom3 = np.zeros((len(m.dx), 3), dtype=float)
            fi, fj = self.faces[:, 0], self.faces[:, 1]
            ax = np.abs(self.faces[:, 2]) - 1
            ad = self.metrics[:, 0] * self.metrics[:, 1]
            for k in range(3):
                mk = ax == k
                if np.any(mk):
                    adk = ad[mk]
                    denom3[:, k] = np.bincount(fi[mk], weights=adk, minlength=len(m.dx)) + np.bincount(
                        fj[mk], weights=adk, minlength=len(m.dx)
                    )
            self._grad_denom = np.maximum(denom3, 1e-30)
        self._last_tble_stats: dict[str, float] | None = None
        self.state = np.zeros((len(m.dx), 4))
        self.state[:, 1] = u

    def shear(self, state):
        if self.law == "tble_1d":
            dp_cfg = self.cfg.get("dp_ds")
            if dp_cfg is None:
                assert self._grad_denom is not None
                max_dp = 8.0 * self.rho * (self.speed**2) / np.maximum(self.facet_distance, 1e-4)
                dp_ds = compute_facet_dp_ds(
                    state[:, 0],
                    self.faces,
                    self.metrics[:, 0],
                    self.metrics[:, 1],
                    self._grad_denom,
                    self.sampler,
                    self.mesh.facet_normal,
                    state[self.sampler, 1:],
                    self.rho,
                    wall_velocity=self.wheel_velocity,
                    max_dp_ds=float(np.max(max_dp)) if len(max_dp) else None,
                )
            else:
                dp_ds = dp_cfg
            shear_xyz, yp, sep = solve_tble_1d(
                state[self.sampler, 1:],
                self.mesh.facet_normal,
                self.facet_distance,
                self.rho,
                self.mu,
                wall_velocity=self.wheel_velocity,
                dp_ds=dp_ds,
                n_nodes=int(self.cfg.get("tble_nodes", 22)),
                growth_ratio=float(self.cfg.get("tble_growth", 1.35)),
                n_picard=int(self.cfg.get("tble_picard", 5)),
            )
            self._last_tble_stats = {
                "mean_yplus": float(np.mean(yp)) if len(yp) else 0.0,
                "separated_frac": float(np.mean(sep)) if len(sep) else 0.0,
            }
            return shear_xyz
        return kernels.offwall_wall_model(
            state[self.sampler, 1:],
            self.mesh.facet_normal,
            self.facet_distance,
            self.rho,
            self.mu,
            wall_velocity=self.wheel_velocity,
            law=self.law,
            dp_ds=self.cfg.get("dp_ds"),
            **self.opts,
        )[:, :3]

    def wall_source(self, state):
        m = self.mesh
        vel = state[:, 1:]
        rhs = np.zeros_like(state)
        g = self.ground
        if len(g):
            ground = kernels.offwall_wall_model(
                vel[g],
                (0, 0, -1),
                0.5 * m.dx[g],
                self.rho,
                self.mu,
                wall_velocity=(self.cfg.get("ground_speed", 0), 0, 0),
                law="spalding" if self.law == "tble_1d" else self.law,
                **self.opts,
            )
            rhs[g, 1:] += ground[:, :3] * (self.garea / self.rho)[:, None]
        shear = self.shear(state) * m.facet_area[:, None] / self.rho
        for k in range(3):
            rhs[:, k + 1] += np.bincount(
                m.facet_cell, shear[:, k], minlength=len(state)
            )
        return rhs

    def increment(self, state, wall=None):
        raw = self.raw_increment(state, wall)
        return kernels.delta_srd_step(raw, self.mesh.graph, **self.opts)

    def raw_increment(self, state, wall=None):
        """Return the AC update before conservative redistribution."""
        m = self.mesh
        if state.shape != self.state.shape:
            raise ValueError("expected one AC state per mesh cell")
        vel = state[:, 1:]
        rhs = kernels._ac_faces(
            self.faces,
            self.metrics,
            state,
            self.c,
            self.mu / self.rho,
            self.dissipation,
            self.cfg.get("fourth", False),
        )
        # Default tunnel has a prescribed velocity inlet and gauge pressure outlet.
        for f, (ids, area) in enumerate(self.boundary):
            axis = f // 2
            sign = 2 * (f % 2) - 1
            if self.cfg.get("farfield", False) and f != 4:
                # Incoming invariant from uniform flow, outgoing from interior.
                normal = vel[ids, axis] * sign
                target = self.speed * sign if axis == 0 else 0.0
                un = 0.5 * (normal + target + state[ids, 0] / self.c)
                p = 0.5 * (state[ids, 0] + self.c * (normal - target))
                v = np.where((un > 0)[:, None], vel[ids], [self.speed, 0.0, 0.0])
                v[:, axis] = un * sign
                rhs[ids, 0] -= area * self.c**2 * un
                rhs[ids, 1:] -= (area * un)[:, None] * v
                rhs[ids, axis + 1] -= sign * area * p
            elif f == 0:
                rhs[ids, 0] += area * self.c**2 * self.speed
                rhs[ids, 1] += area * (self.speed**2 + state[ids, 0])
            elif f == 1:
                q = area * vel[ids, 0]
                rhs[ids, 0] -= q * self.c**2
                rhs[ids, 1:] -= q[:, None] * vel[ids]
            else:
                rhs[ids, axis + 1] -= sign * area * state[ids, 0]
        rhs += self.wall_source(state) if wall is None else wall
        if self.turb is not None:
            rhs[:, 1:] += self.turb.momentum_diffusion_rhs(vel)
        w = self.wall_ids
        rhs[w, 1:] -= (state[w, 0] * m.A_wall[w])[:, None] * m.n_wall[w]
        for kind, ids, box in self.boxes:
            if kind == "radiators":
                coeff = np.broadcast_to(
                    np.r_[np.broadcast_to(box["D"], 3), np.broadcast_to(box["F"], 3)],
                    (len(ids), 6),
                )
                source = (
                    kernels.evaluate(
                        "sink",
                        np.column_stack([vel[ids], coeff]),
                        self.rho,
                        self.mu,
                        **self.opts,
                    )
                    / self.rho
                )
            else:
                source = compat.mrf(
                    m.x_c[ids], vel[ids], box["omega"], origin=box["origin"]
                )
            rhs[ids, 1:] += source * m.volume[ids, None]
        if self.cornering_frame is not None:
            omega, origin, c_ids = self.cornering_frame
            if len(c_ids):
                rhs[c_ids, 1:] += (
                    compat.mrf(m.x_c[c_ids], vel[c_ids], omega, origin=origin)
                    * m.volume[c_ids, None]
                )
        if self.local_timestep:
            lam_term = self.dt_cell * (6.0 * (self.mu / self.rho)) / np.maximum(m.dx**2, 1e-12)
            visc_precond = 1.0 / (1.0 + lam_term)
            rhs[:, 1:] *= visc_precond[:, None]
        return rhs * self.scale[:, None]

    def forces(self, state):
        m = self.mesh
        pressure = self.rho * state[m.facet_cell, 0]
        return (pressure[:, None] * m.facet_normal - self.shear(state)) * m.facet_area[
            :, None
        ]

    def solve(self, *, compute_grad=None, adjoint=None, max_wall_sec=None, history=None):
        switch = ZeroOverheadADSwitch(
            compat.DifferentiationConfig(**self.cfg.get("differentiation", {}))
        )
        return switch.run(
            lambda: self.forward(max_wall_sec, history=history), adjoint, compute_grad
        )

    def forward(self, max_wall_sec=None, *, history=None):
        start = time.monotonic()
        state = self.state
        tol = self.cfg.get("tolerance", 1e-6)
        # Selective frequency damping of periodic wake modes. Exact split
        # solution of du/dt = -chi (u-mean), dmean/dt = (u-mean)/T.
        # The feedback vanishes at every stationary solution.
        chi = self.cfg.get("damping_rate", 0.0)
        if chi:
            if chi < 0 or self.cfg.get("filter_time", 0) <= 0:
                raise ValueError("positive damping rate and filter time required")
            mean = getattr(self, "_mean", state).copy()
            rate = 1 / self.cfg["filter_time"]
            dt_sfd = self.dt_cell[:, None] if self.local_timestep else self.dt
            factor = -np.expm1(-dt_sfd * (chi + rate)) / (chi + rate)
        for step in range(1, self.cfg.get("steps", 500) + 1):
            if (step - 1) % self.cfg.get("wall_interval", 1) == 0:
                wall = self.wall_source(state)
            delta = self.increment(state, wall)
            residual = (
                max(abs(delta[:, 0]).max() / self.c, abs(delta[:, 1:]).max())
                / self.speed
            )
            if history is not None:
                history.append(
                    {
                        "iter": step,
                        "continuity": float(abs(delta[:, 0]).max() / self.c / self.speed),
                        "residual": float(residual),
                    }
                )
            if not np.isfinite(residual):
                raise FloatingPointError("cut-cell AC diverged")
            if residual < tol:
                break
            stage = state + delta
            stage = 0.75 * state + 0.25 * (stage + self.increment(stage, wall))
            state = (state + 2 * (stage + self.increment(stage, wall))) / 3
            if chi:
                change = factor * (state - mean)
                state -= chi * change
                mean += rate * change
            if self.turb is not None:
                self.turb.step(
                    state,
                    self.scale,
                    active_mask=(self.mesh.alpha > 0),
                    wall_faces={"cell": self.mesh.facet_cell, "distance": self.mesh.facet_distance},
                )
            if max_wall_sec is not None and time.monotonic() - start > max_wall_sec:
                raise BudgetExceededError("cut-cell solve exceeded time budget")
        self.state = state
        if chi:
            self._mean = mean
        force = self.forces(state).sum(0)
        cd = force[0] / (
            0.5 * self.rho * self.speed**2 * self.cfg.get("reference_area", 1.0)
        )
        out = dict(
            steps=step,
            residual=float(residual),
            converged=bool(residual < tol),
            forces=force,
            CD=float(cd),
            dt=self.dt,
        )
        if self.turb is not None:
            out["turbulence"] = self.turb.summary()
        return out
