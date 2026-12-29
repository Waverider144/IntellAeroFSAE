"""Rotating wheel, contact-patch plinth, MRF, Moving WM-IBM, and rim Overset helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..overset.assembly import OversetZone


@dataclass
class WheelSpec:
    """Specification of a rotating vehicle wheel and optional rim MRF/Overset zone."""

    name: str
    center: tuple[float, float, float]
    radius: float
    width: float
    axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    omega: float | None = None
    mode: str = "rwbc"  # "rwbc" | "mrf" | "moving_ibm" | "rotor_disk"
    rim_radius: float | None = None
    contact_plinth_height: float | None = None
    contact_cut_deg: float = 15.0
    rotor_c_drag: float = 0.15
    rotor_swirl_coeff: float = 0.05

    def __post_init__(self) -> None:
        if self.mode not in ("rwbc", "mrf", "moving_ibm", "rotor_disk"):
            raise ValueError(f"Unsupported wheel mode: {self.mode}")
        if self.radius <= 0.0 or self.width <= 0.0:
            raise ValueError("Wheel radius and width must be positive")
        if self.rim_radius is None:
            self.rim_radius = 0.72 * float(self.radius)
        if self.contact_plinth_height is None:
            self.contact_plinth_height = 0.008 * float(self.radius)


def coerce_wheels(wheels: Sequence[WheelSpec | dict[str, Any]] | None) -> list[WheelSpec]:
    """Normalize config dicts or WheelSpec objects into a list of WheelSpec."""
    if not wheels:
        return []
    out: list[WheelSpec] = []
    for item in wheels:
        if isinstance(item, WheelSpec):
            out.append(item)
        elif isinstance(item, dict):
            out.append(WheelSpec(**item))
        else:
            raise TypeError(f"Expected WheelSpec or dict, got {type(item).__name__}")
    return out


def wheel_omega_vector(wheel: WheelSpec, speed: float) -> np.ndarray:
    """Return angular velocity vector omega [rad/s] matching +x ground speed (+speed, 0, 0)."""
    ax = np.asarray(wheel.axis, dtype=float)
    norm = float(np.linalg.norm(ax))
    if norm <= 1e-12:
        raise ValueError("Wheel axis cannot be zero vector")
    ax = ax / norm
    if wheel.omega is not None:
        return float(wheel.omega) * ax
    # At bottom contact r - c = (0, 0, -R), omega x (0, 0, -R) = (-omega_y * R, 0, 0) = (+speed, 0, 0)
    return (-float(speed) / float(wheel.radius)) * ax


def wheel_cylinder_mask(
    points: np.ndarray,
    wheel: WheelSpec,
    *,
    radial_max: float | None = None,
    pad: float = 1.0,
) -> np.ndarray:
    """Boolean mask of points inside the cylindrical envelope of a wheel."""
    pts = np.asarray(points, dtype=float)
    c = np.asarray(wheel.center, dtype=float)
    ax = np.asarray(wheel.axis, dtype=float)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    rel = pts - c[None, :]
    axial = rel @ ax
    radial_vec = rel - axial[:, None] * ax[None, :]
    r_sq = np.sum(radial_vec * radial_vec, axis=1)
    r_lim = (float(wheel.radius) if radial_max is None else float(radial_max)) * float(pad)
    half_w = 0.5 * float(wheel.width) * float(pad)
    return (np.abs(axial) <= half_w) & (r_sq <= r_lim * r_lim)


def wheel_wall_velocity(
    points: np.ndarray,
    wheels: Sequence[WheelSpec],
    speed: float,
    *,
    normals: np.ndarray | None = None,
    tangential_only: bool = False,
    pad_factor: float = 1.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute surface velocity omega x (x - center) for points inside any wheel envelope."""
    pts = np.asarray(points, dtype=float)
    vel = np.zeros((len(pts), 3), dtype=float)
    hit = np.zeros(len(pts), dtype=bool)
    if not len(pts) or not wheels:
        return vel, hit

    for w in wheels:
        m = wheel_cylinder_mask(pts, w, pad=pad_factor)
        if not np.any(m):
            continue
        omega = wheel_omega_vector(w, speed)
        rel = pts[m] - np.asarray(w.center, dtype=float)[None, :]
        uw = np.cross(omega[None, :], rel)
        if tangential_only and normals is not None:
            n_m = np.asarray(normals[m], dtype=float)
            uw = uw - np.sum(uw * n_m, axis=1, keepdims=True) * n_m
        vel[m] = uw
        hit |= m
    return vel, hit


def prepare_wheel_contact_patch(
    triangles: np.ndarray,
    wheel: WheelSpec,
    *,
    ground_z: float = 0.0,
) -> np.ndarray:
    """Flatten wheel bottom within plinth height + enforce contact cut-angle to prevent sliver cells."""
    tris = np.asarray(triangles, dtype=float).copy()
    if tris.ndim != 3 or tris.shape[1:] != (3, 3):
        raise ValueError("Expected triangles shaped (M, 3, 3)")
    h_plinth = float(wheel.contact_plinth_height or (0.008 * wheel.radius))
    z_plinth = float(ground_z) + h_plinth
    cut_rad = np.deg2rad(np.clip(float(wheel.contact_cut_deg), 5.0, 30.0))
    z_cut = float(wheel.center[2]) - float(wheel.radius) * float(np.cos(cut_rad))
    z_floor = max(z_plinth, min(z_cut, z_plinth + 0.02 * float(wheel.radius)))

    pts = tris.reshape(-1, 3)
    in_w = wheel_cylinder_mask(pts, wheel, pad=1.05)
    below = in_w & (pts[:, 2] < z_floor)
    pts[below, 2] = z_floor
    tris = pts.reshape(-1, 3, 3)

    # Drop degenerate triangles collapsed by plinth clipping
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    return np.ascontiguousarray(tris[areas > 1e-12], dtype=float)


def mrf_coriolis_source(
    centers: np.ndarray,
    state: np.ndarray,
    wheels: Sequence[WheelSpec],
    rho: float,
    speed: float,
) -> np.ndarray:
    """Volumetric body force density f [N/m^3] for MRF rim zones and Rotor-Disk spokes."""
    pts = np.asarray(centers, dtype=float)
    st = np.asarray(state, dtype=float)
    u = st[:, 1:4]
    f_vol = np.zeros((len(pts), 3), dtype=float)
    if not len(pts) or not wheels:
        return f_vol

    for w in wheels:
        if w.mode not in ("mrf", "rotor_disk"):
            continue
        r_rim = float(w.rim_radius or 0.72 * w.radius)
        m = wheel_cylinder_mask(pts, w, radial_max=r_rim, pad=1.0)
        if not np.any(m):
            continue
        omega = wheel_omega_vector(w, speed)
        if w.mode == "mrf":
            # Exact conservative Coriolis source: -rho * (omega x u), zero work u . f = 0
            f_vol[m] -= float(rho) * np.cross(omega[None, :], u[m])
        else:
            ax = np.asarray(w.axis, dtype=float)
            ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
            rel = pts[m] - np.asarray(w.center, dtype=float)[None, :]
            axial = rel @ ax
            r_vec = rel - axial[:, None] * ax[None, :]
            r_norm = np.linalg.norm(r_vec, axis=1)
            r_mask = r_norm >= 0.22 * r_rim
            if not np.any(r_mask):
                continue
            u_m = u[m][r_mask]
            rel_m = rel[r_mask]
            uw = np.cross(omega[None, :], rel_m)
            ur = u_m - uw
            ur_mag = np.linalg.norm(ur, axis=1, keepdims=True)
            e_theta = np.cross(ax[None, :], r_vec[r_mask] / np.maximum(r_norm[r_mask, None], 1e-12))
            ur_theta = np.sum(ur * e_theta, axis=1, keepdims=True)
            f_disk = -0.5 * float(rho) * ur_mag * (
                float(w.rotor_c_drag) * ur - float(w.rotor_swirl_coeff) * ur_theta * e_theta
            )
            idx_m = np.flatnonzero(m)[r_mask]
            f_vol[idx_m] += f_disk
    return f_vol


def _rodrigues_rotate(vecs: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    k_dot_v = np.sum(vecs * ax[None, :], axis=1, keepdims=True)
    return vecs * c + np.cross(ax[None, :], vecs) * s + ax[None, :] * k_dot_v * (1.0 - c)


def moving_spoke_sdf(
    points: np.ndarray,
    spoke_sdf_local: Any,
    wheel: WheelSpec,
    t: float,
    speed: float,
) -> dict[str, np.ndarray]:
    """Evaluate SDF of rotating spokes at time t by rotating query points without remeshing."""
    pts = np.asarray(points, dtype=float)
    c = np.asarray(wheel.center, dtype=float)
    omega = wheel_omega_vector(wheel, speed)
    omega_mag = float(np.linalg.norm(omega))
    ax = omega / max(omega_mag, 1e-12)
    theta = omega_mag * float(t)
    pts_local = _rodrigues_rotate(pts - c[None, :], ax, -theta) + c[None, :]
    res = spoke_sdf_local.query(pts_local) if hasattr(spoke_sdf_local, "query") else spoke_sdf_local(pts_local)
    out = dict(res)
    if "normals" in out:
        out["normals"] = _rodrigues_rotate(np.asarray(out["normals"], dtype=float), ax, theta)
    if "closest" in out:
        out["closest"] = _rodrigues_rotate(np.asarray(out["closest"], dtype=float) - c[None, :], ax, theta) + c[None, :]
    return out


def build_wheel_overset_zone(
    wheel: WheelSpec,
    *,
    n_r: int = 6,
    n_y: int = 4,
    ground_z: float = 0.0,
    priority: int = 2,
) -> OversetZone:
    """Build a rim-interior Cartesian overset sub-grid strictly clear of the ground contact patch."""
    r_rim = float(wheel.rim_radius or 0.72 * wheel.radius)
    max_half = min(r_rim, float(wheel.center[2]) - float(ground_z) - 0.03 * float(wheel.radius))
    if max_half <= 0.0:
        raise ValueError("Wheel rim overset radius intersects ground plane")

    nx = max(4, int(n_r))
    ny = max(2, int(n_y))
    nz = max(4, int(n_r))
    dx_x = (2.0 * max_half) / nx
    dx_y = float(wheel.width) / ny
    dx_z = (2.0 * max_half) / nz

    cx, cy, cz = wheel.center
    xs = cx - max_half + (np.arange(nx) + 0.5) * dx_x
    ys = cy - 0.5 * float(wheel.width) + (np.arange(ny) + 0.5) * dx_y
    zs = cz - max_half + (np.arange(nz) + 0.5) * dx_z
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    centers = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    n_cells = len(centers)
    dx_h = np.full(n_cells, min(dx_x, dx_y, dx_z), dtype=float)
    vol = np.full(n_cells, dx_x * dx_y * dx_z, dtype=float)

    idx_grid = np.arange(n_cells, dtype=np.int32).reshape(nx, ny, nz)
    fi_list, fj_list, fd_list, fa_list, d_list = [], [], [], [], []
    # x-faces (+1), y-faces (+2), z-faces (+3)
    pairs = [
        (idx_grid[:-1, :, :].ravel(), idx_grid[1:, :, :].ravel(), 1, dx_y * dx_z, dx_x),
        (idx_grid[:, :-1, :].ravel(), idx_grid[:, 1:, :].ravel(), 2, dx_x * dx_z, dx_y),
        (idx_grid[:, :, :-1].ravel(), idx_grid[:, :, 1:].ravel(), 3, dx_x * dx_y, dx_z),
    ]
    for ii, jj, ax_code, area, dist in pairs:
        fi_list.append(ii)
        fj_list.append(jj)
        fd_list.append(np.full(len(ii), ax_code, dtype=np.int32))
        fa_list.append(np.full(len(ii), area, dtype=float))
        d_list.append(np.full(len(ii), dist, dtype=float))

    fi = np.concatenate(fi_list)
    fj = np.concatenate(fj_list)
    fd = np.concatenate(fd_list)
    fa = np.concatenate(fa_list)
    metrics = np.column_stack([fa, np.concatenate(d_list), np.full(len(fi), 0.004, dtype=float)])

    outer = np.unique(
        np.concatenate(
            [
                idx_grid[0, :, :].ravel(),
                idx_grid[-1, :, :].ravel(),
                idx_grid[:, 0, :].ravel(),
                idx_grid[:, -1, :].ravel(),
                idx_grid[:, :, 0].ravel(),
                idx_grid[:, :, -1].ravel(),
            ]
        )
    )
    rel_r = np.sqrt((centers[:, 0] - cx) ** 2 + (centers[:, 2] - cz) ** 2)
    wall_dist = np.maximum(0.05 * max_half, 0.3 * max_half - rel_r)

    return OversetZone(
        name=f"{wheel.name}_rim_overset",
        centers=centers,
        volumes=vol,
        dx=dx_h,
        faces=(fi, fj, fd, fa),
        metrics=metrics,
        outer_boundary_cells=outer,
        wall_distance=wall_dist,
        priority=int(priority),
        origin=np.array([cx - max_half, cy - 0.5 * float(wheel.width), cz - max_half], dtype=float),
        bbox=(
            np.array([cx - max_half, cy - 0.5 * float(wheel.width), cz - max_half], dtype=float),
            np.array([cx + max_half, cy + 0.5 * float(wheel.width), cz + max_half], dtype=float),
        ),
    )


def rotate_overset_zone(zone: OversetZone, wheel: WheelSpec, dtheta: float) -> OversetZone:
    """Rigidly rotate an overset rim zone's cell centers around the wheel axle by dtheta [rad]."""
    c = np.asarray(wheel.center, dtype=float)[None, :]
    ax = np.asarray(wheel.axis, dtype=float)
    rotated_centers = _rodrigues_rotate(zone.centers - c, ax, float(dtheta)) + c
    pad = 0.55 * zone.dx[:, None]
    return OversetZone(
        name=zone.name,
        centers=rotated_centers,
        volumes=zone.volumes,
        dx=zone.dx,
        faces=zone.faces,
        metrics=zone.metrics,
        boundary=zone.boundary,
        wall_faces=zone.wall_faces,
        outer_boundary_cells=zone.outer_boundary_cells,
        wall_distance=zone.wall_distance,
        solid_mask=zone.solid_mask,
        priority=zone.priority,
        origin=rotated_centers.min(0) - 0.5 * zone.dx.min(),
        bbox=((rotated_centers - pad).min(0), (rotated_centers + pad).max(0)),
    )
