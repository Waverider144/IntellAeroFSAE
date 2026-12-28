"""Warm-started operating-point sweeps with local, axis-aligned sensitivities."""

from collections import defaultdict
from collections.abc import Mapping
import csv
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np


AXES = ("ride_height_front", "ride_height_rear", "pitch_deg", "yaw_deg", "speed")
METRICS = ("CL*A", "CD*A", "L/D", "%Front", "CoP_x")
SLOPES = {"ride_height_front": "dCLA_dhf", "pitch_deg": "dCLA_dpitch"}
COLUMNS = (*AXES, *METRICS, *SLOPES.values(), "converged", "warm_from", "wall_sec")


def _point(values):
    if isinstance(values, Mapping):
        values = [values[k] for k in AXES]
    point = dict(zip(AXES, map(float, values), strict=True))
    if not all(np.isfinite(v) for v in point.values()) or point["speed"] <= 0:
        raise ValueError("Expected finite coordinates and positive speed")
    return point


def _sensitivities(rows):
    # Fix all other coordinates. Average replicates before differencing.
    for axis, name in SLOPES.items():
        lines = defaultdict(lambda: defaultdict(list))
        for row in rows:
            row[name] = None
            if row["converged"]:
                key = tuple(row[k] for k in AXES if k != axis)
                lines[key][row[axis]].append(row)
        for line in lines.values():
            if len(line) < 2:
                continue
            x = sorted(line)
            y = [np.mean([r["CL*A"] for r in line[v]]) for v in x]
            for v, slope in zip(x, np.gradient(y, x, edge_order=min(2, len(x) - 1))):
                for r in line[v]:
                    r[name] = float(slope)


class AeroMapRunner:
    """Call eval_point(point_dict, warm_state=...) -> (kpi_dict, state).

    Inputs use metres, degrees and m/s. Supply independent state snapshots
    that the evaluator can reuse without mutating. The nearest cached solve
    is selected by distance in range-normalized operating coordinates.
    Missing 'converged' denotes a successful evaluation. The wall budget
    limits starting new points, allowing an active evaluation to finish.
    """

    def __init__(self, eval_point, *, max_wall_sec=None, cache_size=2):
        if max_wall_sec is not None and (
            not np.isfinite(max_wall_sec) or max_wall_sec < 0
        ):
            raise ValueError("Expected a nonnegative wall budget")
        if cache_size < 0:
            raise ValueError("Expected a nonnegative cache size")
        self.eval_point = eval_point
        self.max_wall_sec = max_wall_sec
        self.cache_size = cache_size
        self.rows = []

    def sweep(self, **axes):
        """Run a Cartesian product of the five named coordinate sequences."""
        if set(axes) != set(AXES):
            raise ValueError(f"Expected exactly {AXES}")
        return self.run(product(*(axes[k] for k in AXES)))

    def run(self, points):
        """Evaluate mappings or five-tuples in input order. warm_from is zero-based."""
        start = perf_counter()
        points = [_point(p) for p in points]
        coords = np.array([list(p.values()) for p in points])
        if points:
            span = np.ptp(coords, axis=0)
            coords /= np.where(span, span, 1.0)
        cache = {}
        self.rows = []
        for i, point in enumerate(points):
            if (
                self.max_wall_sec is not None
                and perf_counter() - start >= self.max_wall_sec
            ):
                break
            source = min(
                reversed(cache),
                key=lambda j: np.linalg.norm(coords[i] - coords[j]),
                default=None,
            )
            begin = perf_counter()
            kpis, state = self.eval_point(point.copy(), warm_state=cache.get(source))
            elapsed = perf_counter() - begin
            ok = bool(kpis.get("converged", True))
            row = dict(point, converged=ok, warm_from=source, wall_sec=elapsed)
            for name in METRICS:
                value = kpis.get(name)
                row[name] = (
                    float(value) if value is not None and np.isfinite(value) else None
                )
                if ok and row[name] is None:
                    raise ValueError(f"Missing or invalid {name} at point {i}")
            self.rows.append(row)
            if ok and state is not None and self.cache_size:
                if len(cache) == self.cache_size:
                    del cache[next(iter(cache))]
                cache[i] = state
            del state
        _sensitivities(self.rows)
        self.wall_sec = perf_counter() - start
        self.budget_exhausted = len(self.rows) < len(points)
        self.n_converged = sum(r["converged"] for r in self.rows)
        return self.rows

    def export_csv(self, path):
        path = Path(path)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)
        return path

    def export_json(self, path):
        path = Path(path)
        path.write_text(
            json.dumps(self.rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return path
