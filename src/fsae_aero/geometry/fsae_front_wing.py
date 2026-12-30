"""High-resolution parametric 3-element FSAE front wing with endplates and outwash vanes."""

from __future__ import annotations

from typing import Any

import numpy as np

from .ingest import Surface


def _cst_airfoil_loop(
    n_chord: int,
    *,
    chord: float,
    camber: float = 0.085,
    thickness: float = 0.11,
    te_half: float = 0.0012,
) -> np.ndarray:
    """Return a closed (M, 2) inverted-camber airfoil contour (suction side below)."""
    beta = np.linspace(0.0, np.pi, max(6, int(n_chord)))
    s = 0.5 * (1.0 - np.cos(beta))  # cosine clustering at LE and TE
    class_shape = np.sqrt(np.maximum(s, 0.0)) * (1.0 - s)
    # Inverted airfoil: camber dips downward (-z) for ground-effect suction peak
    camber_line = -camber * (4.0 * s * (1.0 - s) + 0.18 * np.sin(np.pi * s))
    half_t = 0.5 * thickness * (class_shape * 2.6 + (1.0 - s) * 0.05) + te_half * s
    z_top = camber_line + half_t
    z_bot = camber_line - half_t
    # Loop from TE along top to LE, then along bottom back to TE (skip duplicate LE/TE)
    x_top = s[::-1] * chord
    z_t = z_top[::-1] * chord
    x_bot = s[1:-1] * chord
    z_b = z_bot[1:-1] * chord
    xs = np.concatenate([x_top, x_bot])
    zs = np.concatenate([z_t, z_b])
    return np.column_stack([xs, zs])


def _loft_rings(rings: list[np.ndarray]) -> np.ndarray:
    """Loft ordered closed cross-section rings into a closed triangulated surface."""
    faces: list[list[np.ndarray]] = []
    for a, b in zip(rings, rings[1:]):
        n = len(a)
        for j in range(n):
            jm = j - 1
            faces.append([a[jm], a[j], b[j]])
            faces.append([a[jm], b[j], b[jm]])
    # End caps
    for ring, flip in ((rings[0], True), (rings[-1], False)):
        for j in range(2, len(ring)):
            if flip:
                faces.append([ring[0], ring[j], ring[j - 1]])
            else:
                faces.append([ring[0], ring[j - 1], ring[j]])
    arr = np.asarray(faces, dtype=float)
    e1 = arr[:, 1] - arr[:, 0]
    e2 = arr[:, 2] - arr[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    arr = arr[areas > 1e-10]
    vol = float(np.sum(np.einsum("ij,ij->i", arr[:, 0], np.cross(arr[:, 1], arr[:, 2]))) / 6.0)
    return np.ascontiguousarray(arr[:, ::-1, :] if vol < 0.0 else arr, dtype=float)


def _wing_element(
    *,
    y_stations: np.ndarray,
    n_chord: int,
    chord_fn: Any,
    x_offset_fn: Any,
    z_offset_fn: Any,
    aoa_deg_fn: Any,
    camber: float,
    thickness: float,
) -> np.ndarray:
    rings: list[np.ndarray] = []
    for y in y_stations:
        c = float(chord_fn(y))
        aoa = np.deg2rad(float(aoa_deg_fn(y)))
        loop = _cst_airfoil_loop(n_chord, chord=c, camber=camber, thickness=thickness)
        # Rotate around leading edge (nose-down negative pitch for downforce: TE moves +z)
        x0 = loop[:, 0]
        z0 = loop[:, 1]
        xr = x0 * np.cos(aoa) - z0 * np.sin(aoa) + float(x_offset_fn(y))
        zr = x0 * np.sin(aoa) + z0 * np.cos(aoa) + float(z_offset_fn(y))
        yr = np.full_like(xr, float(y))
        rings.append(np.column_stack([xr, yr, zr]))
    return _loft_rings(rings)


def _closed_box_prism(
    profile_xz: np.ndarray, y0: float, y1: float
) -> np.ndarray:
    """Extrude an ordered closed 2D (x, z) polygon along [y0, y1] into triangles."""
    r0 = np.column_stack([profile_xz[:, 0], np.full(len(profile_xz), y0), profile_xz[:, 1]])
    r1 = np.column_stack([profile_xz[:, 0], np.full(len(profile_xz), y1), profile_xz[:, 1]])
    return _loft_rings([r0, r1])


def build_fsae_front_wing(
    *,
    span: float = 1.40,
    ride_height: float = 0.030,
) -> Surface:
    """Build a ~3,000-triangle 3-element FSAE front wing with endplates and outwash vanes."""
    half = 0.5 * float(span)
    all_tris: list[np.ndarray] = []
    all_tags: list[str] = []

    def _add(tris: np.ndarray, tag: str) -> None:
        all_tris.append(tris)
        all_tags.extend([tag] * len(tris))

    # 1. Mainplane: full span, center arch + gentle outboard sweep + wash-in
    ys_main = np.linspace(-half + 0.008, half - 0.008, 19)
    main_tris = _wing_element(
        y_stations=ys_main,
        n_chord=18,
        chord_fn=lambda y: 0.26 - 0.025 * (abs(y) / half) ** 2,
        x_offset_fn=lambda y: 0.045 * (abs(y) / half) ** 1.6,
        z_offset_fn=lambda y: 0.038 + 0.014 * (1.0 - (abs(y) / half) ** 1.4) + 0.012 * (abs(y) / half) ** 3,
        aoa_deg_fn=lambda y: 6.5 + 2.5 * (abs(y) / half),
        camber=0.075,
        thickness=0.11,
    )
    _add(main_tris, "mainplane")

    # 2. Mid Flap (flap1): slotted full-span flap above/behind mainplane
    ys_f1 = np.linspace(-half + 0.012, half - 0.012, 17)
    f1_tris = _wing_element(
        y_stations=ys_f1,
        n_chord=13,
        chord_fn=lambda y: 0.155 - 0.020 * (abs(y) / half) ** 2,
        x_offset_fn=lambda y: 0.252 + 0.030 * (abs(y) / half) ** 1.6,
        z_offset_fn=lambda y: 0.095 + 0.012 * (abs(y) / half) ** 2,
        aoa_deg_fn=lambda y: 21.0 + 4.0 * np.sin(0.5 * np.pi * abs(y) / half),
        camber=0.09,
        thickness=0.10,
    )
    _add(f1_tris, "flap1")

    # 3. Split Rear Upper Flaps (flap2): L/R high-camber flaps clearing central nosecone
    for side in (-1.0, 1.0):
        ys_f2 = np.linspace(side * 0.14, side * (half - 0.015), 9)
        if ys_f2[0] > ys_f2[-1]:
            ys_f2 = ys_f2[::-1]
        f2_tris = _wing_element(
            y_stations=ys_f2,
            n_chord=11,
            chord_fn=lambda y: 0.115 - 0.018 * (abs(y) / half),
            x_offset_fn=lambda y: 0.378 + 0.022 * (abs(y) / half),
            z_offset_fn=lambda y: 0.165 + 0.018 * (abs(y) / half),
            aoa_deg_fn=lambda y: 36.0 + 6.0 * (abs(y) / half),
            camber=0.095,
            thickness=0.095,
        )
        _add(f2_tris, "flap2")

    # 4. Sculpted L/R Endplates + Ground-Effect Footplates
    ep_profile = np.array(
        [
            [-0.02, 0.025],
            [0.12, 0.020],
            [0.50, 0.024],
            [0.56, 0.105],
            [0.54, 0.278],
            [0.34, 0.285],
            [0.15, 0.200],
            [0.01, 0.090],
        ],
        dtype=float,
    )
    foot_profile = np.array(
        [
            [-0.01, 0.020],
            [0.47, 0.022],
            [0.47, 0.032],
            [-0.01, 0.030],
        ],
        dtype=float,
    )
    for side in (-1.0, 1.0):
        y_in = side * (half - 0.008)
        y_out = side * half
        ep_tris = _closed_box_prism(ep_profile, min(y_in, y_out), max(y_in, y_out))
        _add(ep_tris, "endplate")
        y_f0 = side * (half - 0.002)
        y_f1 = side * (half + 0.042)
        _add(_closed_box_prism(foot_profile, min(y_f0, y_f1), max(y_f0, y_f1)), "endplate")

    # 5. Outboard Endplate Diveplanes + Under-Wing Strakes (vane)
    dive_profile = np.array(
        [
            [0.06, 0.105],
            [0.24, 0.155],
            [0.24, 0.165],
            [0.06, 0.115],
        ],
        dtype=float,
    )
    strake_profile = np.array(
        [
            [0.03, 0.022],
            [0.28, 0.026],
            [0.27, 0.048],
            [0.04, 0.040],
        ],
        dtype=float,
    )
    for side in (-1.0, 1.0):
        y_d0 = side * half
        y_d1 = side * (half + 0.055)
        _add(_closed_box_prism(dive_profile, min(y_d0, y_d1), max(y_d0, y_d1)), "vane")
        for y_st in (side * 0.24, side * 0.50):
            _add(_closed_box_prism(strake_profile, y_st - 0.003, y_st + 0.003), "vane")

    tris = np.vstack(all_tris)
    tris[:, :, 2] += float(ride_height) - float(tris[:, :, 2].min())
    return Surface(np.ascontiguousarray(tris, dtype=float), np.asarray(all_tags, dtype=object))
