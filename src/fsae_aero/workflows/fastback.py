"""Parametric Fastback screening geometry and fixed-budget flow conditions."""

import numpy as np
from ..geometry import ingest


def loft(rings):
    faces = []
    for a, b in zip(rings, rings[1:]):
        for j in range(len(a)):
            faces.extend([[a[j - 1], a[j], b[j]], [a[j - 1], b[j], b[j - 1]]])
    for ring in (rings[0], rings[-1]):
        for j in range(2, len(ring)):
            faces.append([ring[0], ring[j - 1], ring[j]])
    return np.asarray(faces)


def fastback():
    # SI. Smooth floor, recessed wheel arches, sloping backlight and rear deck.
    axles = (0.91, 3.696)
    stations = np.array(
        [
            # x, half width, roof, belt, floor
            [0, 0.5, 0.5, 0.45, 0.37],
            [0.05, 0.64, 0.615, 0.55, 0.26],
            [0.16, 0.76, 0.68, 0.61, 0.19],
            [0.32, 0.835, 0.75, 0.7, 0.15],
            [0.6, 0.888, 0.79, 0.74, 0.15],
            [1.27, 0.894, 0.86, 0.79, 0.15],
            [1.48, 0.89, 0.987, 0.805, 0.15],
            [1.91, 0.89, 1.30, 0.84, 0.15],
            [2.1, 0.89, 1.369, 0.85, 0.15],
            [2.28, 0.88, 1.407, 0.86, 0.15],
            [2.8, 0.88, 1.42, 0.88, 0.15],
            [3.12, 0.89, 1.38, 0.89, 0.15],
            [3.86, 0.88, 1.09, 0.88, 0.15],
            [4.12, 0.86, 0.995, 0.87, 0.16],
            [4.46, 0.81, 0.92, 0.83, 0.235],
            [4.56, 0.75, 0.895, 0.81, 0.295],
            [4.61, 0.69, 0.83, 0.72, 0.36],
        ]
    )
    rings = []
    arch = np.array([-0.39, -0.36, -0.29, -0.18, 0, 0.18, 0.29, 0.36, 0.39])
    for x in np.unique(
        np.r_[stations[:, 0], axles[0] + arch, axles[1] + arch].round(6)
    ):
        w, roof, belt, floor = [
            np.interp(x, stations[:, 0], col) for col in stations.T[1:]
        ]
        d = min(abs(x - a) for a in axles)
        ceiling = max(
            floor + 0.005, np.interp(d, arch[4:], [0.69, 0.65, 0.55, 0.41, 0.15])
        )
        inner = min(0.64, w - 0.06)
        side = [
            [x, inner, floor],
            [x, inner, ceiling],
            [x, w - 0.04, ceiling],
            [x, w, belt - 0.025],
            [x, w - 0.025, belt],
            [x, 0.8 * w, roof - 0.04],
            [x, 0.6 * w, roof],
        ]
        rings.append(side + [[x, -y, z] for x, y, z in reversed(side)])
    body = loft(rings)
    tire = []
    wheels = []
    theta = np.arange(24) * np.pi / 12
    for axle in axles:
        for y in (-0.77, 0.77):
            wheels.append(dict(origin=(axle, y, 0.32)))
            tire.extend(
                loft(
                    [
                        np.column_stack(
                            [
                                axle + 0.32 * np.cos(theta),
                                np.full(24, b),
                                0.32 + 0.32 * np.sin(theta),
                            ]
                        )
                        for b in [y - 0.105, y + 0.105]
                    ]
                )
            )
    car = ingest.from_triangles(
        np.concatenate([body, tire]), ["body"] * len(body) + ["wheels"] * len(tire)
    )
    return car, wheels


def flow_config(wheels, ground_speed):
    return dict(
        ground_speed=ground_speed,
        wheel_omega=-ground_speed / 0.32,
        speed=26.0,
        reference_area=2.17,
        steps=100,
        cfl=0.8,
        fourth=True,
        dissipation=0.05,
        mixing_length=0.018,
        wall_interval=10,
        damping_rate=10.0,
        filter_time=0.01,
        wheels=wheels,
    )
