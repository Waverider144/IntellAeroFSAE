"""High-resolution parametric TUM DrivAer Fastback Smooth-Underbody geometry (~5,500 tris)."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from .ingest import Surface


def _loft_closed_rings(rings: list[np.ndarray], *, cap_ends: bool = True) -> np.ndarray:
    """Loft ordered closed cross-section rings into a non-degenerate triangle array."""
    faces: list[list[np.ndarray]] = []
    for a, b in zip(rings, rings[1:]):
        n = len(a)
        for j in range(n):
            jm = j - 1
            faces.append([a[jm], a[j], b[j]])
            faces.append([a[jm], b[j], b[jm]])
    if cap_ends:
        for ring, flip in ((rings[0], True), (rings[-1], False)):
            cx = ring.mean(axis=0)
            n = len(ring)
            for j in range(n):
                jm = j - 1
                if flip:
                    faces.append([cx, ring[j], ring[jm]])
                else:
                    faces.append([cx, ring[jm], ring[j]])
    arr = np.asarray(faces, dtype=float)
    e1 = arr[:, 1] - arr[:, 0]
    e2 = arr[:, 2] - arr[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    return arr[areas > 1e-10]


def _box_prism(profile_xz: np.ndarray, y0: float, y1: float) -> np.ndarray:
    r0 = np.column_stack([profile_xz[:, 0], np.full(len(profile_xz), y0), profile_xz[:, 1]])
    r1 = np.column_stack([profile_xz[:, 0], np.full(len(profile_xz), y1), profile_xz[:, 1]])
    return _loft_closed_rings([r0, r1], cap_ends=True)


def _wheel_mesh(cx: float, cy: float, cz: float, *, radius: float = 0.32, width: float = 0.21) -> np.ndarray:
    """Build a 36-segment sculpted tire + recessed rim wheel assembly."""
    n_theta = 36
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)
    hw = 0.5 * width
    # Axial profile: (y_local, radial_fraction) from inner rim -> rounded shoulders -> outer rim dish
    sign = 1.0 if cy >= 0 else -1.0
    axial_spec = [
        (-sign * hw * 0.85, 0.62 * radius),
        (-sign * hw, 0.88 * radius),
        (-sign * hw * 0.90, radius),
        (0.0, radius * 1.005),
        (sign * hw * 0.90, radius),
        (sign * hw, 0.88 * radius),
        (sign * hw * 0.80, 0.64 * radius),
        (sign * hw * 0.58, 0.58 * radius),
    ]
    rings = []
    for dy, rad in axial_spec:
        rings.append(
            np.column_stack([cx + rad * ct, np.full(n_theta, cy + dy), cz + rad * st])
        )
    return _loft_closed_rings(rings, cap_ends=True)


def _side_mirror_mesh(side: float) -> np.ndarray:
    """Build a streamlined L/R exterior side mirror housing + stalk."""
    # Stalk from A-pillar beltline shoulder
    stalk_profile = np.array(
        [[1.62, 0.835], [1.73, 0.842], [1.72, 0.865], [1.63, 0.858]], dtype=float
    )
    y_base = side * 0.875
    y_mid = side * 0.945
    stalk = _box_prism(stalk_profile, min(y_base, y_mid), max(y_base, y_mid))

    # Teardrop aerodynamic mirror cap lofted laterally
    n_cap = 14
    phi = np.linspace(0.0, 2.0 * np.pi, n_cap, endpoint=False)
    rings = []
    for frac, y_off in ((0.68, 0.935), (1.0, 0.975), (0.95, 1.035), (0.55, 1.075)):
        rx = 0.092 * frac
        rz = 0.056 * frac
        x_pts = 1.69 + rx * np.cos(phi) + 0.025 * (1.0 - np.cos(phi))
        z_pts = 0.895 + rz * np.sin(phi)
        rings.append(np.column_stack([x_pts, np.full(n_cap, side * y_off), z_pts]))
    housing = _loft_closed_rings(rings, cap_ends=True)
    return np.vstack([stalk, housing])


def build_drivaer_fastback() -> Surface:
    """Build a high-resolution (~5,500-tri) TUM DrivAer Fastback Smooth Underbody geometry."""
    axles = (0.91, 3.696)
    # TUM DrivAer Fastback longitudinal stations:
    # [x, half_width, roof_z, belt_z, floor_z, cabin_width_factor]
    stations = np.array(
        [
            [0.00, 0.480, 0.440, 0.390, 0.310, 0.86],
            [0.04, 0.620, 0.545, 0.480, 0.215, 0.86],
            [0.14, 0.745, 0.640, 0.565, 0.165, 0.86],
            [0.30, 0.825, 0.720, 0.650, 0.150, 0.86],
            [0.60, 0.885, 0.790, 0.730, 0.150, 0.86],
            [0.91, 0.892, 0.825, 0.765, 0.150, 0.86],
            [1.28, 0.892, 0.862, 0.790, 0.150, 0.86],
            [1.50, 0.890, 0.995, 0.806, 0.150, 0.79],
            [1.82, 0.888, 1.245, 0.832, 0.150, 0.68],
            [2.08, 0.886, 1.368, 0.848, 0.150, 0.63],
            [2.32, 0.884, 1.410, 0.860, 0.150, 0.61],
            [2.78, 0.884, 1.420, 0.876, 0.150, 0.61],
            [3.16, 0.888, 1.375, 0.886, 0.150, 0.63],
            [3.56, 0.886, 1.215, 0.885, 0.150, 0.67],
            [3.88, 0.876, 1.078, 0.878, 0.155, 0.72],
            [4.15, 0.855, 0.985, 0.866, 0.180, 0.78],
            [4.44, 0.805, 0.915, 0.825, 0.245, 0.83],
            [4.56, 0.745, 0.888, 0.802, 0.295, 0.85],
            [4.61, 0.680, 0.828, 0.725, 0.355, 0.85],
        ],
        dtype=float,
    )

    interp_w = PchipInterpolator(stations[:, 0], stations[:, 1])
    interp_roof = PchipInterpolator(stations[:, 0], stations[:, 2])
    interp_belt = PchipInterpolator(stations[:, 0], stations[:, 3])
    interp_floor = PchipInterpolator(stations[:, 0], stations[:, 4])
    interp_cwf = PchipInterpolator(stations[:, 0], stations[:, 5])

    # Cluster x stations finely near nose, wheelhouses, A-pillar, and rear backlight
    xs = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 0.35, 9),
                np.linspace(0.35, 1.38, 17),
                np.linspace(1.38, 2.35, 12),
                np.linspace(2.35, 3.22, 8),
                np.linspace(3.22, 4.18, 16),
                np.linspace(4.18, 4.61, 9),
            ]
        ).round(5)
    )

    arch_r = 0.405
    rings: list[np.ndarray] = []
    for x in xs:
        w = float(interp_w(x))
        roof = float(interp_roof(x))
        belt = float(interp_belt(x))
        floor = float(interp_floor(x))
        cwf = float(interp_cwf(x))

        d_axle = min(abs(x - axles[0]), abs(x - axles[1]))
        if d_axle < arch_r:
            u = float(np.sqrt(max(0.0, 1.0 - (d_axle / arch_r) ** 2)))
            z_arch = max(floor + 0.025, 0.32 + 0.385 * u)
            y_well = min(0.625, w - 0.16)
        else:
            z_arch = floor + 0.018
            y_well = w - 0.065

        glass_w = cwf * w
        shoulder_w = w - 0.022
        mid_gl_w = 0.50 * shoulder_w + 0.50 * glass_w
        z_gl_mid = 0.52 * belt + 0.48 * roof

        # 12 points along starboard half (y >= 0), bottom center -> side -> roof center
        half_yz = [
            (0.0, floor),
            (min(0.615, y_well - 0.01), floor + 0.004),
            (y_well, 0.55 * (floor + z_arch)),
            (y_well + 0.015, z_arch),
            (w - 0.032, max(z_arch + 0.012, floor + 0.035)),
            (w, min(belt - 0.055, max(z_arch + 0.09, floor + 0.14))),
            (w - 0.008, belt - 0.022),
            (shoulder_w, belt),
            (mid_gl_w, z_gl_mid),
            (glass_w, roof - 0.038),
            (0.52 * glass_w, roof - 0.009),
            (0.0, roof),
        ]
        # Mirror cleanly without duplicating centerline points (0, floor) or (0, roof)
        full_yz = half_yz + [(-yy, zz) for yy, zz in reversed(half_yz[1:-1])]
        ring = np.array([[float(x), float(yy), float(zz)] for yy, zz in full_yz], dtype=float)
        rings.append(ring)

    body_tris = _loft_closed_rings(rings, cap_ends=True)

    wheel_tris: list[np.ndarray] = []
    for axle in axles:
        for side in (-1.0, 1.0):
            wheel_tris.append(_wheel_mesh(axle, side * 0.76, 0.32, radius=0.32, width=0.21))
    wheels_arr = np.vstack(wheel_tris)

    mirrors_arr = np.vstack([_side_mirror_mesh(-1.0), _side_mirror_mesh(1.0)])

    # 4 longitudinal rear diffuser underbody strakes
    strake_profile = np.array(
        [[3.86, 0.148], [4.56, 0.165], [4.56, 0.280], [4.10, 0.175]], dtype=float
    )
    diffuser_tris = np.vstack(
        [_box_prism(strake_profile, y0 - 0.005, y0 + 0.005) for y0 in (-0.48, -0.18, 0.18, 0.48)]
    )

    all_tris = np.vstack([body_tris, wheels_arr, mirrors_arr, diffuser_tris])
    tags = (
        ["body"] * len(body_tris)
        + ["wheels"] * len(wheels_arr)
        + ["mirrors"] * len(mirrors_arr)
        + ["underbody"] * len(diffuser_tris)
    )
    return Surface(np.ascontiguousarray(all_tris, dtype=float), np.asarray(tags, dtype=object))
