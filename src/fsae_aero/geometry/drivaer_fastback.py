"""High-resolution parametric TUM DrivAer Fastback Smooth-Underbody (F_S_wM_wW) geometry."""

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


def _ensure_outward(tris: np.ndarray) -> np.ndarray:
    """Ensure a closed surface component has positive signed volume (outward normals)."""
    vol = float(np.sum(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) / 6.0)
    return np.ascontiguousarray(tris[:, ::-1, :] if vol < 0.0 else tris, dtype=float)


def _box_prism(profile_xz: np.ndarray, y0: float, y1: float) -> np.ndarray:
    r0 = np.column_stack([profile_xz[:, 0], np.full(len(profile_xz), y0), profile_xz[:, 1]])
    r1 = np.column_stack([profile_xz[:, 0], np.full(len(profile_xz), y1), profile_xz[:, 1]])
    return _ensure_outward(_loft_closed_rings([r0, r1], cap_ends=True))


def _rect_solid(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> np.ndarray:
    prof = np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], dtype=float)
    return _box_prism(prof, y0, y1)


def _tube_prism(
    pts_xyz: list[tuple[float, float, float]],
    radius: float,
    *,
    n_circ: int = 12,
) -> np.ndarray:
    """Loft a closed circular exhaust tube along centerline waypoints in (x, y, z)."""
    ang = np.linspace(0.0, 2.0 * np.pi, n_circ, endpoint=False)
    cy_off = radius * np.cos(ang)
    cz_off = radius * np.sin(ang)
    rings = [
        np.column_stack(
            [
                np.full(n_circ, float(px)),
                float(py) + cy_off,
                float(pz) + cz_off,
            ]
        )
        for px, py, pz in pts_xyz
    ]
    return _ensure_outward(_loft_closed_rings(rings, cap_ends=True))


def _smooth_window(x: float, x0: float, x1: float, edge: float = 0.10) -> float:
    up = 1.0 if x >= x0 + edge else (0.0 if x <= x0 else 0.5 * (1.0 - float(np.cos(np.pi * (x - x0) / edge))))
    dn = 1.0 if x <= x1 - edge else (0.0 if x >= x1 else 0.5 * (1.0 - float(np.cos(np.pi * (x1 - x) / edge))))
    return float(up * dn)


def _wheel_mesh(cx: float, cy: float, cz: float, *, radius: float = 0.3185, width: float = 0.226) -> np.ndarray:
    """Build a 36-segment sculpted tire + recessed rim wheel assembly (1:1 TUM spec)."""
    n_theta = 36
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)
    hw = 0.5 * width
    sign = 1.0 if cy >= 0 else -1.0
    axial_spec = [
        (-sign * hw * 0.86, 0.62 * radius),
        (-sign * hw, 0.89 * radius),
        (-sign * hw * 0.90, radius),
        (0.0, radius * 1.004),
        (sign * hw * 0.90, radius),
        (sign * hw, 0.89 * radius),
        (sign * hw * 0.80, 0.64 * radius),
        (sign * hw * 0.58, 0.58 * radius),
    ]
    rings = [
        np.column_stack([cx + rad * ct, np.full(n_theta, cy + dy), cz + rad * st])
        for dy, rad in axial_spec
    ]
    return _ensure_outward(_loft_closed_rings(rings, cap_ends=True))


def _side_mirror_mesh(side: float) -> np.ndarray:
    """Build a streamlined L/R exterior side mirror housing + stalk (W_mirrors = 2.030 m)."""
    stalk_profile = np.array(
        [[1.62, 0.836], [1.73, 0.842], [1.72, 0.865], [1.63, 0.859]], dtype=float
    )
    y_base = side * 0.902
    y_mid = side * 0.935
    stalk = _box_prism(stalk_profile, min(y_base, y_mid), max(y_base, y_mid))

    n_cap = 14
    phi = np.linspace(0.0, 2.0 * np.pi, n_cap, endpoint=False)
    rings = []
    for frac, y_off in ((0.68, 0.935), (1.0, 0.962), (0.94, 0.992), (0.54, 1.015)):
        rx = 0.088 * frac
        rz = 0.052 * frac
        x_pts = 1.69 + rx * np.cos(phi) + 0.022 * (1.0 - np.cos(phi))
        z_pts = 0.895 + rz * np.sin(phi)
        rings.append(np.column_stack([x_pts, np.full(n_cap, side * y_off), z_pts]))
    housing = _ensure_outward(_loft_closed_rings(rings, cap_ends=True))
    return np.vstack([stalk, housing])


def drivaer_fastback_wheels() -> list[dict[str, tuple[float, float, float]]]:
    """Return 1:1 TUM DrivAer Fastback wheel hub origins (front track 1.521 m, rear 1.527 m)."""
    return [
        {"origin": (0.910, -0.7603, 0.3205)},
        {"origin": (0.910, 0.7603, 0.3205)},
        {"origin": (3.696, -0.7634, 0.3205)},
        {"origin": (3.696, 0.7634, 0.3205)},
    ]


def _detailed_underbody_hardware() -> np.ndarray:
    """Build watertight TUM F_D_wM_wW underbody hardware solids (engine sump, exhaust, tank, axle, muffler)."""
    parts = [
        # Engine oil sump + bellhousing / front gearbox block
        _rect_solid(0.76, 1.48, -0.155, 0.155, 0.146, 0.236),
        # Front lower suspension wishbone / subframe links (L/R)
        _rect_solid(0.83, 0.99, -0.60, -0.32, 0.195, 0.236),
        _rect_solid(0.83, 0.99, 0.32, 0.60, 0.195, 0.236),
        # Central exhaust pipe in transmission tunnel
        _tube_prism(
            [(1.48, -0.055, 0.205), (2.05, -0.055, 0.205), (2.66, -0.045, 0.205)],
            radius=0.030,
        ),
        # Central silencer / resonator box
        _rect_solid(2.66, 3.16, -0.125, 0.125, 0.158, 0.258),
        # Asymmetric saddle fuel tank (-y / passenger side ahead of rear axle)
        _rect_solid(2.80, 3.30, -0.55, -0.22, 0.172, 0.252),
        # Rear differential + transverse rear subframe / lower arms
        _rect_solid(3.52, 3.82, -0.11, 0.11, 0.185, 0.272),
        _rect_solid(3.60, 3.76, -0.60, -0.18, 0.212, 0.256),
        _rect_solid(3.60, 3.76, 0.18, 0.60, 0.212, 0.256),
        # Rear S-pipe -> asymmetric +y rear muffler -> dual tailpipes
        _tube_prism(
            [(3.16, 0.04, 0.210), (3.44, 0.18, 0.215), (3.76, 0.36, 0.220), (3.96, 0.44, 0.225)],
            radius=0.028,
        ),
        _rect_solid(3.96, 4.40, 0.32, 0.56, 0.188, 0.292),
        _tube_prism([(4.40, 0.40, 0.225), (4.58, 0.40, 0.225)], radius=0.026),
        _tube_prism([(4.40, 0.48, 0.225), (4.58, 0.48, 0.225)], radius=0.026),
        # Spare-wheel trunk tub cavity projection inside rear apron
        _rect_solid(3.88, 4.38, -0.38, 0.16, 0.225, 0.298),
    ]
    return np.ascontiguousarray(np.vstack(parts), dtype=float)


def tum_drivaer_domain_kwargs(
    *,
    body_level: int = 8,
    feature_level: int = 10,
    detailed_underbody: bool = False,
) -> dict[str, object]:
    """Return strict TUM / AutoCFD1 51.2 m free-air domain kwargs (blockage ratio = 0.082%)."""
    tag_levels = {"mirrors": int(feature_level), "wheels": int(feature_level)}
    if detailed_underbody:
        tag_levels["underbody_detailed"] = int(feature_level)
    return {
        "level": int(body_level),
        "base_level": 2,
        "length": 51.2,
        "origin": (-16.0, -25.6, 0.0),
        "enforce_2to1": True,
        "tag_levels": tag_levels,
        "buffer_layers": 1,
    }


def tum_drivaer_flow_config(
    wheels,
    *,
    moving_ground: bool = True,
    turb_model: str = "mixing_length",
    cfl: float = 0.6,
    farfield: bool = True,
    steps: int = 100,
) -> dict[str, object]:
    """Return strict AutoCFD1 / TUM Re_L = 4.89e6 free-air flow config (U=16 m/s, 1:1 scale)."""
    speed = 16.0
    ground_speed = speed if moving_ground else 0.0
    wheel_omega = -speed / 0.3185 if moving_ground else 0.0
    return {
        "speed": speed,
        "ground_speed": ground_speed,
        "wheel_omega": wheel_omega,
        "rho": 1.204,
        "mu": 1.813e-5,
        "reference_area": 2.16,
        "steps": int(steps),
        "cfl": float(cfl),
        "fourth": True,
        "dissipation": 0.05,
        "mixing_length": 0.018,
        "wall_interval": 10,
        "damping_rate": 10.0,
        "filter_time": 0.01,
        "turb_model": turb_model,
        "turbulence_intensity": 0.001,
        "viscosity_ratio": 10.0,
        "local_timestep": "auto",
        "farfield": bool(farfield),
        "wheels": wheels,
    }


def build_drivaer_fastback(*, underbody: str = "smooth") -> Surface:
    """Build a 1:1 TUM DrivAer Fastback geometry ('smooth' F_S_wM_wW or 'detailed' F_D_wM_wW)."""
    mode = str(underbody).strip().lower()
    if mode not in ("smooth", "detailed"):
        raise ValueError(f"underbody must be 'smooth' or 'detailed', got {underbody!r}")
    axles = (0.910, 3.696)  # Wheelbase = 2.786 m
    # TUM DrivAer Fastback longitudinal stations (L=4.613 m, W_body=1.820 m, H=1.418 m, 19.3-deg backlight):
    # [x, half_width, roof_z, belt_z, floor_z, cabin_width_factor]
    stations = np.array(
        [
            [0.000, 0.495, 0.445, 0.395, 0.295, 0.86],
            [0.045, 0.635, 0.548, 0.482, 0.210, 0.86],
            [0.150, 0.760, 0.642, 0.568, 0.162, 0.86],
            [0.320, 0.842, 0.722, 0.652, 0.146, 0.86],
            [0.620, 0.902, 0.790, 0.732, 0.144, 0.86],
            [0.910, 0.910, 0.826, 0.766, 0.144, 0.86],
            [1.280, 0.910, 0.864, 0.792, 0.149, 0.86],
            [1.500, 0.908, 0.996, 0.808, 0.152, 0.79],
            [1.820, 0.905, 1.244, 0.834, 0.156, 0.68],
            [2.080, 0.902, 1.366, 0.850, 0.160, 0.63],
            [2.320, 0.900, 1.408, 0.862, 0.164, 0.61],
            [2.780, 0.900, 1.418, 0.878, 0.171, 0.61],
            [3.160, 0.902, 1.372, 0.888, 0.177, 0.63],
            [3.560, 0.896, 1.212, 0.886, 0.183, 0.67],
            [3.880, 0.884, 1.080, 0.878, 0.200, 0.72],
            [4.150, 0.860, 0.990, 0.866, 0.234, 0.78],
            [4.440, 0.810, 0.922, 0.828, 0.272, 0.83],
            [4.560, 0.752, 0.895, 0.805, 0.289, 0.85],
            [4.613, 0.688, 0.838, 0.735, 0.296, 0.85],
        ],
        dtype=float,
    )

    interp_w = PchipInterpolator(stations[:, 0], stations[:, 1])
    interp_roof = PchipInterpolator(stations[:, 0], stations[:, 2])
    interp_belt = PchipInterpolator(stations[:, 0], stations[:, 3])
    interp_floor = PchipInterpolator(stations[:, 0], stations[:, 4])
    interp_cwf = PchipInterpolator(stations[:, 0], stations[:, 5])

    x_parts = [
        np.linspace(0.0, 0.35, 9),
        np.linspace(0.35, 1.38, 17),
        np.linspace(1.38, 2.35, 12),
        np.linspace(2.35, 3.22, 8),
        np.linspace(3.22, 4.18, 16),
        np.linspace(4.18, 4.613, 9),
    ]
    if mode == "detailed":
        x_parts.append(np.array([0.48, 1.08, 1.18, 2.75, 3.30, 3.45, 3.75, 4.46]))
    xs = np.unique(np.concatenate(x_parts).round(5))

    arch_r = 0.395
    rings: list[np.ndarray] = []
    for x in xs:
        w = float(interp_w(x))
        roof = float(interp_roof(x))
        belt = float(interp_belt(x))
        floor = float(interp_floor(x))
        cwf = float(interp_cwf(x))

        d_axle = min(abs(x - axles[0]), abs(x - axles[1]))
        if d_axle < arch_r:
            blend = 0.5 * (1.0 + float(np.cos(np.pi * d_axle / arch_r)))
            arch_profile = 0.3205 + 0.365 * np.sqrt(max(0.0, 1.0 - (d_axle / arch_r) ** 2))
            z_arch = max(floor + 0.018, floor + blend * (arch_profile - floor))
            y_well = min(0.625, w - (0.065 + 0.220 * blend))
        else:
            z_arch = floor + 0.016
            y_well = min(0.625, w - 0.065)

        glass_w = cwf * w
        shoulder_w = w - 0.022
        mid_gl_w = 0.50 * shoulder_w + 0.50 * glass_w
        z_gl_mid = 0.52 * belt + 0.48 * roof

        if mode == "smooth":
            under_pts = [
                (0.0, floor),
                (min(0.625, y_well - 0.012), floor + 0.003),
            ]
        else:
            y_flat = max(0.06, min(0.610, y_well - 0.015))
            y_tun = min(0.18, 0.36 * y_flat)
            y_tun_out = min(0.21, 0.44 * y_flat)
            y_rib0 = min(0.46, 0.72 * y_flat)
            y_rib1 = min(0.54, 0.86 * y_flat)
            b_eng = _smooth_window(float(x), 0.48, 1.18, 0.10)
            b_tun = _smooth_window(float(x), 1.08, 3.35, 0.14)
            b_rib = _smooth_window(float(x), 1.12, 3.30, 0.12)
            b_fuel = _smooth_window(float(x), 2.75, 3.45, 0.10)
            b_rear = _smooth_window(float(x), 3.45, 4.48, 0.10)
            z_cap = belt - 0.10
            z_center = min(z_cap, floor + max(0.110 * b_eng, 0.135 * b_tun, 0.120 * b_rear))
            z_midbay = min(z_cap, floor + max(0.105 * b_eng, 0.018 * b_rib, 0.095 * b_fuel, 0.115 * b_rear))
            z_rib = min(z_cap, max(0.128, floor - 0.022 * b_rib + 0.042 * b_eng + 0.095 * b_rear))
            under_pts = [
                (0.0, z_center),
                (y_tun, z_center),
                (y_tun_out, z_midbay),
                (y_rib0, z_midbay),
                (y_rib1, z_rib),
                (y_flat, floor + 0.003),
            ]

        half_yz = under_pts + [
            (y_well, 0.55 * (floor + z_arch)),
            (y_well + 0.016, z_arch),
            (w - 0.032, max(z_arch + 0.012, floor + 0.032)),
            (w, min(belt - 0.055, max(z_arch + 0.085, floor + 0.135))),
            (w - 0.008, belt - 0.022),
            (shoulder_w, belt),
            (mid_gl_w, z_gl_mid),
            (glass_w, roof - 0.038),
            (0.52 * glass_w, roof - 0.009),
            (0.0, roof),
        ]
        full_yz = half_yz + [(-yy, zz) for yy, zz in reversed(half_yz[1:-1])]
        ring = np.array([[float(x), float(yy), float(zz)] for yy, zz in full_yz], dtype=float)
        rings.append(ring)

    body_tris = _ensure_outward(_loft_closed_rings(rings, cap_ends=True))
    be1 = body_tris[:, 1] - body_tris[:, 0]
    be2 = body_tris[:, 2] - body_tris[:, 0]
    bn = np.cross(be1, be2)
    bn_len = np.maximum(np.linalg.norm(bn, axis=1), 1e-12)
    nz_body = bn[:, 2] / bn_len
    cz_body = body_tris[:, :, 2].mean(axis=1)
    underbody_mask = (nz_body < -0.55) & (cz_body < 0.34)
    body_tags = ["underbody" if bool(u) else "body" for u in underbody_mask]

    wheel_tris: list[np.ndarray] = []
    for wspec in drivaer_fastback_wheels():
        cx, cy, cz = wspec["origin"]
        wheel_tris.append(_wheel_mesh(cx, cy, cz, radius=0.3185, width=0.226))
    wheels_arr = np.vstack(wheel_tris)

    mirrors_arr = np.vstack([_side_mirror_mesh(-1.0), _side_mirror_mesh(1.0)])

    parts = [body_tris, wheels_arr, mirrors_arr]
    tags = body_tags + ["wheels"] * len(wheels_arr) + ["mirrors"] * len(mirrors_arr)
    if mode == "detailed":
        hw_arr = _detailed_underbody_hardware()
        parts.append(hw_arr)
        tags = tags + ["underbody_detailed"] * len(hw_arr)
    all_tris = np.vstack(parts)
    return Surface(np.ascontiguousarray(all_tris, dtype=float), np.asarray(tags, dtype=object))
