"""Force-source-term Immersed Boundary Method (Brinkman + Tamaki-Kawai WM-IBM)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .. import compat
from ..budget import BudgetExceededError
from ..geometry import cutcell_builder
from ..geometry.ingest import Surface, from_triangles
from ..geometry.sdf_field import SignedDistanceField
from . import kernels
from .porous_cooling import (
    actuator_disk_fan_source,
    build_porous_tensors,
    coerce_fan_disks,
    coerce_porous_cores,
    evaluate_cooling_ntu,
    point_implicit_porous_step,
    porous_mask,
)
from .rotating_wheel import coerce_wheels, mrf_coriolis_source, wheel_wall_velocity


@dataclass
class IBMMesh:
    """2:1 balanced Cartesian octree mesh with full unclipped cells (alpha=1)."""

    origin: np.ndarray
    centers: np.ndarray
    dx: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    volume: np.ndarray
    x_c: np.ndarray
    anchor: np.ndarray
    size: np.ndarray
    extent: int
    length: float
    faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    boundary: list[tuple[np.ndarray, np.ndarray]]
    octants: tuple
    sdf_data: dict[str, np.ndarray]


def build_background_octree(
    surface: Surface | np.ndarray,
    *,
    level: int = 5,
    base_level: int = 2,
    origin: tuple[float, float, float] | np.ndarray | None = None,
    length: float | None = None,
    halo: int = 1,
    enforce_2to1: bool = True,
    sdf: SignedDistanceField | None = None,
) -> IBMMesh:
    """Build a 2:1 balanced background octree refined around surface (dirty CAD safe)."""
    if not isinstance(surface, Surface):
        surface = from_triangles(surface, orient=False)
    t = np.asarray(surface.triangles, dtype=float)
    lo, hi = t.min((0, 1)), t.max((0, 1))
    if length is None:
        length = float(1.6 * np.max(hi - lo))
    origin_arr = np.asarray(
        origin if origin is not None else 0.5 * (lo + hi - length), dtype=float
    )
    if (
        origin_arr.shape != (3,)
        or not np.isfinite(origin_arr).all()
        or not np.isfinite(length)
        or length <= 0.0
    ):
        raise ValueError("invalid cube origin or length")
    extent = 1 << level
    h = length / extent
    pts_grid = np.vstack([t.reshape(-1, 3), t.mean(1)])
    coords = np.floor((pts_grid - origin_arr) / h).astype(int)
    coords = np.clip(coords, 0, extent - 1)
    coords = np.unique(coords, axis=0)
    offsets = np.indices((2 * halo + 1,) * 3).reshape(3, -1).T - halo
    anchor, size, leaves = cutcell_builder._leaves(
        coords, level, base_level, offsets, enforce_2to1=enforce_2to1
    )
    n_cells = len(anchor)
    alpha = np.ones(n_cells, dtype=float)
    beta = np.ones((n_cells, 6), dtype=float)
    i, j, f, face_u = cutcell_builder._faces(anchor, size, beta, alpha, extent)
    faces = (i, j, f, face_u * (h * h))
    dx = size * h
    centers = origin_arr + (anchor + 0.5 * size[:, None]) * h
    volume = dx**3

    boundary: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(6):
        k = f // 2
        s = f % 2
        ids = np.flatnonzero(anchor[:, k] + s * size == s * extent)
        boundary.append((ids, dx[ids] ** 2))

    sdf_obj = sdf if sdf is not None else SignedDistanceField(surface)
    sdf_data = sdf_obj.query(centers)
    return IBMMesh(
        origin=origin_arr,
        centers=centers,
        dx=dx,
        alpha=alpha,
        beta=beta,
        volume=volume,
        x_c=centers.copy(),
        anchor=anchor,
        size=size,
        extent=extent,
        length=float(length),
        faces=faces,
        boundary=boundary,
        octants=leaves,
        sdf_data=sdf_data,
    )


class IBMACSolver:
    """Artificial-compressibility solver with pointwise-implicit Brinkman + WM-IBM."""

    def __init__(
        self,
        mesh: IBMMesh,
        sdf: SignedDistanceField,
        cfg: dict[str, Any],
        plan: dict[str, Any],
        backend: str = "native_cpu",
    ) -> None:
        if backend not in ("native_cpu", "cpu", "cuda"):
            raise ValueError("expected CPU or CUDA backend")
        if len(mesh.dx) > plan["cells"]:
            raise BudgetExceededError("IBM mesh exceeds planned cell count")

        self.mesh = mesh
        self.sdf = sdf
        self.cfg = cfg
        self.plan = plan
        self.backend = backend
        self.speed = float(cfg["speed"])
        self.rho = float(cfg.get("rho", 1.225))
        self.mu = float(cfg.get("mu", 1.81e-5))
        self.c = float(np.sqrt(cfg.get("zeta", 4.0 * self.speed**2)))
        self.law = cfg.get("wall_law", "spalding")
        self.dissipation = float(cfg.get("dissipation", 1.0))
        self.opts = dict(cuda=(backend == "cuda"), precision=plan["extension_precision"])

        self.dt = float(cfg.get("cfl", 0.6) * np.min(mesh.dx) / (3.0 * (self.c + self.speed)))
        self.scale = self.dt / mesh.volume

        i, j, f, area = mesh.faces
        k = f // 2
        self.faces = np.column_stack([i, j, (k + 1) * (2 * (f % 2) - 1)]).astype(np.int32)
        d = 0.5 * (mesh.dx[i] + mesh.dx[j])
        phi = mesh.sdf_data["phi"]
        abs_d = np.abs(phi)
        if abs(mesh.origin[2]) < 1e-12:
            abs_d = np.minimum(abs_d, mesh.centers[:, 2])
        lm = np.minimum(0.41 * abs_d, float(cfg.get("mixing_length", 0.01)))
        self.metrics = np.column_stack([area, d, 0.5 * (lm[i] + lm[j])])

        self.ground = np.empty(0, dtype=int)
        self.garea = np.empty(0, dtype=float)
        if abs(mesh.origin[2]) < 1e-12:
            self.ground, self.garea = mesh.boundary[4]

        # Brinkman penalization parameters (implicit update allows arbitrarily tiny eta)
        self.eps = float(cfg.get("ibm_eps", 0.75 * float(np.min(mesh.dx))))
        self.eta = float(cfg.get("ibm_eta", 1e-10))
        self.chi = sdf.indicator(phi, self.eps)
        self.sigma = self.chi / self.eta
        self.body_velocity = np.broadcast_to(
            np.asarray(cfg.get("body_velocity", (0.0, 0.0, 0.0)), dtype=float),
            (len(mesh.dx), 3),
        ).copy()
        self.wheels = coerce_wheels(cfg.get("wheels"))
        self._has_mrf_wheels = any(w.mode in ("mrf", "rotor_disk") for w in self.wheels)
        if self.wheels:
            w_vel, w_hit = wheel_wall_velocity(mesh.centers, self.wheels, self.speed)
            self.body_velocity[w_hit] = w_vel[w_hit]

        self.porous_cores = coerce_porous_cores(cfg.get("porous_cores"))
        self.fan_disks = coerce_fan_disks(cfg.get("fan_disks"))
        self._has_porous = bool(self.porous_cores)
        if self._has_porous:
            n_c = len(mesh.dx)
            self._porous_chi = np.zeros(n_c, dtype=float)
            self._porous_D = np.zeros((n_c, 3, 3), dtype=float)
            self._porous_F = np.zeros((n_c, 3, 3), dtype=float)
            self._per_core_chi: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = []
            for core in self.porous_cores:
                chi_k = porous_mask(mesh.centers, core, dx=mesh.dx)
                D_k, F_k, _ = build_porous_tensors(core)
                self._porous_chi += chi_k
                self._porous_D += chi_k[:, None, None] * D_k[None, :, :]
                self._porous_F += chi_k[:, None, None] * F_k[None, :, :]
                self._per_core_chi.append((core, chi_k, D_k, F_k))
            # Avoid double-counting chi in weighted D/F where chi > 0
            nz = self._porous_chi > 1e-12
            self._porous_D[nz] /= self._porous_chi[nz, None, None]
            self._porous_F[nz] /= self._porous_chi[nz, None, None]
            self._porous_chi = np.clip(self._porous_chi, 0.0, 1.0)
        else:
            self._per_core_chi = []

        # Conservation-consistent Tamaki & Kawai (2021) WM-IBM off-wall reconstruction
        self.enable_wm = bool(cfg.get("ibm_wall_model", True))
        band = (phi > 0.0) & (phi <= 2.2 * mesh.dx)
        self.band_ids = np.flatnonzero(band)
        self.band_normals = mesh.sdf_data["normals"][self.band_ids]
        self.band_h_wm = 2.0 * mesh.dx[self.band_ids]
        self.band_area = mesh.dx[self.band_ids] ** 2
        if self.wheels and len(self.band_ids):
            self._wheel_band_vel = wheel_wall_velocity(
                mesh.centers[self.band_ids],
                self.wheels,
                self.speed,
                normals=self.band_normals,
                tangential_only=True,
            )[0]
        else:
            self._wheel_band_vel = np.zeros((0, 3), dtype=float)
        fluid_ids = np.flatnonzero(phi > 0.0)
        if len(self.band_ids) and len(fluid_ids):
            x_ref = (
                mesh.sdf_data["closest"][self.band_ids]
                + self.band_h_wm[:, None] * self.band_normals
            )
            tree = cKDTree(mesh.centers[fluid_ids])
            k_nn = min(6, len(fluid_ids))
            dists, nbrs = tree.query(x_ref, k=k_nn)
            if k_nn == 1:
                dists = dists[:, None]
                nbrs = nbrs[:, None]
            w = 1.0 / np.maximum(dists, 1e-12) ** 2
            w /= w.sum(1, keepdims=True)
            self.band_ref_cells = fluid_ids[nbrs]
            self.band_ref_weights = w
        else:
            self.band_ref_cells = np.empty((0, 1), dtype=int)
            self.band_ref_weights = np.empty((0, 1), dtype=float)

        self.state = np.zeros((len(mesh.dx), 4), dtype=float)
        self.state[:, 1] = self.speed

    def refresh_sdf(self) -> None:
        """Re-evaluate SDF indicators on existing fixed background mesh (no remeshing)."""
        self.mesh.sdf_data = self.sdf.query(self.mesh.centers)
        phi = self.mesh.sdf_data["phi"]
        self.chi = self.sdf.indicator(phi, self.eps)
        self.sigma = self.chi / self.eta

    def wall_model_shear(self, state: np.ndarray) -> np.ndarray:
        """Evaluate Tamaki-Kawai (2021) off-wall shear on the fluid for band cells."""
        if not (self.enable_wm and len(self.band_ids)):
            return np.zeros((0, 3), dtype=float)
        u_ref = np.einsum("bk,bkj->bj", self.band_ref_weights, state[self.band_ref_cells, 1:])
        if len(self._wheel_band_vel):
            u_ref = u_ref - self._wheel_band_vel
        return kernels.offwall_wall_model(
            u_ref,
            self.band_normals,
            self.band_h_wm,
            self.rho,
            self.mu,
            law=self.law,
            **self.opts,
        )[:, :3]

    def explicit_rhs(self, state: np.ndarray) -> np.ndarray:
        """Volume-integrated RHS (flux + farfield + ground + WM-IBM), excluding Brinkman."""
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
        farfield = bool(self.cfg.get("farfield", True))
        for f, (ids, area) in enumerate(self.mesh.boundary):
            if not len(ids):
                continue
            axis = f // 2
            sign = 2 * (f % 2) - 1
            if farfield and f != 4:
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

        if len(self.ground):
            ground = kernels.offwall_wall_model(
                vel[self.ground],
                (0, 0, -1),
                0.5 * self.mesh.dx[self.ground],
                self.rho,
                self.mu,
                wall_velocity=(self.cfg.get("ground_speed", 0.0), 0.0, 0.0),
                law=self.law,
                **self.opts,
            )
            rhs[self.ground, 1:] += ground[:, :3] * (self.garea / self.rho)[:, None]

        if self.enable_wm and len(self.band_ids):
            shear = self.wall_model_shear(state)
            rhs[self.band_ids, 1:] += shear * (self.band_area / self.rho)[:, None]

        if self._has_mrf_wheels:
            f_mrf = mrf_coriolis_source(self.mesh.centers, state, self.wheels, self.rho, self.speed)
            rhs[:, 1:] += (self.mesh.volume / self.rho)[:, None] * f_mrf

        for fan in self.fan_disks:
            f_fan = actuator_disk_fan_source(self.mesh.centers, state, fan, self.rho)
            rhs[:, 1:] += (self.mesh.volume / self.rho)[:, None] * f_fan

        return rhs

    def balance_residual(self, state: np.ndarray) -> np.ndarray:
        """Full volume-integrated steady balance (explicit_rhs - V * sigma * (u - Vb))."""
        bal = self.explicit_rhs(state)
        bal[:, 1:] -= (self.mesh.volume * self.sigma)[:, None] * (
            state[:, 1:] - self.body_velocity
        )
        return bal

    def _implicit_stage(
        self, base: np.ndarray, state_eval: np.ndarray, substep: float
    ) -> np.ndarray:
        """Pointwise-implicit Brinkman + Darcy-Forchheimer porous stage update."""
        dt_sub = substep * self.dt
        rhs = self.explicit_rhs(state_eval) * self.scale[:, None]
        nxt = np.empty_like(base)
        nxt[:, 0] = base[:, 0] + substep * rhs[:, 0]
        if self._has_porous:
            u_star = base[:, 1:] + substep * rhs[:, 1:]
            nxt[:, 1:] = point_implicit_porous_step(
                u_star,
                state_eval[:, 1:],
                self._porous_D,
                self._porous_F,
                self._porous_chi,
                dt_sub,
                self.mu / self.rho,
                sigma=self.sigma,
                body_vel=self.body_velocity,
            )
            return nxt
        denom = 1.0 + dt_sub * self.sigma
        nxt[:, 1:] = (
            base[:, 1:]
            + substep * rhs[:, 1:]
            + (dt_sub * self.sigma)[:, None] * self.body_velocity
        ) / denom[:, None]
        return nxt

    def increment(self, state: np.ndarray) -> np.ndarray:
        """Effective single-step pointwise-implicit increment (for residual check)."""
        return self._implicit_stage(state, state, 1.0) - state

    def cooling_metrics(self, state: np.ndarray | None = None) -> list[dict[str, Any]]:
        """Evaluate per-core epsilon-NTU heat rejection, Weltens gamma, and porous drag."""
        st = self.state if state is None else state
        if not self._has_porous:
            return []
        u = st[:, 1:]
        umag = np.linalg.norm(u, axis=1)
        out = []
        for core, chi_k, D_k, F_k in self._per_core_chi:
            ntu_rec = evaluate_cooling_ntu(
                self.mesh.centers, st, core, volumes=self.mesh.volume, rho=self.rho
            )
            Du = u @ D_k.T
            Fu = u @ F_k.T
            f_core = chi_k[:, None] * (self.mu * Du + 0.5 * self.rho * umag[:, None] * Fu)
            ntu_rec["porous_drag_N"] = float(np.sum(f_core[:, 0] * self.mesh.volume))
            out.append(ntu_rec)
        return out

    def forces(self, state: np.ndarray) -> np.ndarray:
        """Total aerodynamic force vector (3,) from Brinkman + WM-IBM + porous core sink."""
        f_brinkman = (
            self.rho
            * (self.mesh.volume * self.sigma)[:, None]
            * (state[:, 1:] - self.body_velocity)
        ).sum(0)
        f_wm = np.zeros(3, dtype=float)
        if self.enable_wm and len(self.band_ids):
            f_wm = -(self.wall_model_shear(state) * self.band_area[:, None]).sum(0)
        f_porous = np.zeros(3, dtype=float)
        if self._has_porous:
            u = state[:, 1:]
            umag = np.linalg.norm(u, axis=1)[:, None]
            f_sink = self._porous_chi[:, None] * (
                self.mu * np.einsum("nij,nj->ni", self._porous_D, u)
                + 0.5 * self.rho * umag * np.einsum("nij,nj->ni", self._porous_F, u)
            )
            f_porous = (f_sink * self.mesh.volume[:, None]).sum(0)
        return f_brinkman + f_wm + f_porous

    def forward(
        self, max_wall_sec: float | None = None, *, history: list[dict[str, float]] | None = None
    ) -> dict[str, Any]:
        """Advance explicit AC fluxes with pointwise-implicit Brinkman penalization."""
        start = time.monotonic()
        state = self.state.copy()
        tol = float(self.cfg.get("tolerance", 1e-6))
        steps = int(self.cfg.get("steps", 500))
        residual = np.inf
        step = 0
        for step in range(1, steps + 1):
            s1 = self._implicit_stage(state, state, 1.0)
            delta = s1 - state
            residual = float(
                max(np.max(np.abs(delta[:, 0])) / self.c, np.max(np.abs(delta[:, 1:])))
                / self.speed
            )
            if history is not None:
                history.append(
                    {
                        "iter": step,
                        "continuity": float(np.max(np.abs(delta[:, 0])) / self.c / self.speed),
                        "residual": residual,
                    }
                )
            if not np.isfinite(residual):
                raise FloatingPointError("IBM-AC solver diverged")
            if residual < tol:
                break
            # TVD RK3 with pointwise-implicit Brinkman per stage
            s2_star = self._implicit_stage(s1, s1, 1.0)
            s2 = 0.75 * state + 0.25 * s2_star
            s3_star = self._implicit_stage(s2, s2, 1.0)
            state = (state + 2.0 * s3_star) / 3.0
            if max_wall_sec is not None and time.monotonic() - start > max_wall_sec:
                raise BudgetExceededError("IBM-AC solve exceeded time budget")

        self.state = state
        force = self.forces(state)
        q = 0.5 * self.rho * (self.speed**2)
        cd = float(force[0] / (q * float(self.cfg.get("reference_area", 1.0))))
        return dict(
            steps=step,
            residual=float(residual),
            converged=bool(residual < tol),
            forces=force,
            CD=cd,
            dt=self.dt,
        )
