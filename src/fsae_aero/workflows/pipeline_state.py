"""Pipeline stage definitions, state containers, and surface mesh payload serialization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

STAGE_ORDER: tuple[tuple[str, str, str], ...] = (
    ("import_cad", "1. Import CAD", "Geometry"),
    ("cutcell_mesh", "2. Cut-Cell Mesh", "Cut-Cell Mesh"),
    ("physics_fsi", "3. Physics & FSI", "Continua & Physics"),
    ("solve", "4. Steady Solve", "Solvers & Stopping Criteria"),
    ("aeromap_tolerance", "5. AeroMap / Tolerance", "Reports & Monitors"),
    ("fsi_ad_optimize", "6. FSI-AD Optimize", "Design & Optimization"),
    ("report", "7. Report", "Pipeline & Reports"),
)


@dataclass
class StageState:
    """Execution status, metrics, and timing for one pipeline stage."""

    stage_id: str
    label: str
    tree_branch: str
    status: str = "idle"
    elapsed_s: float = 0.0
    summary: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "label": self.label,
            "tree_branch": self.tree_branch,
            "status": self.status,
            "elapsed_s": self.elapsed_s,
            "summary": self.summary,
            "error": self.error,
        }


def _surface_to_mesh_payload(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    cp: np.ndarray | None = None,
    disp_mm: np.ndarray | None = None,
    allow_mm: np.ndarray | None = None,
    zone_code: np.ndarray | None = None,
    max_render_triangles: int = 12000,
) -> dict[str, Any]:
    """Pack surface triangle meshes and scalar fields for Web Studio / Qt GL viewports."""
    v = np.asarray(vertices, dtype=float)
    tri = np.asarray(triangles, dtype=int)
    total_tri = int(len(tri))
    step = 1
    if total_tri > max_render_triangles:
        step = max(1, int(np.ceil(total_tri / max_render_triangles)))
        tri = tri[::step]
        used_verts, inv = np.unique(tri.ravel(), return_inverse=True)
        v = v[used_verts]
        if disp_mm is not None:
            disp_mm = np.asarray(disp_mm, dtype=float)[used_verts]
        tri = inv.reshape(-1, 3)
    n_tri = int(len(tri))
    fields: dict[str, list[float]] = {}
    if cp is not None:
        fields["Cp"] = np.asarray(cp, dtype=float)[::step].round(6).tolist()
    if disp_mm is not None:
        fields["Displacement (mm)"] = (
            np.asarray(disp_mm, dtype=float)[tri].mean(1).round(5).tolist()
        )
    if allow_mm is not None:
        fields["Tolerance (mm)"] = (
            np.asarray(allow_mm, dtype=float)[::step].round(4).tolist()
        )
    if zone_code is not None:
        fields["Zone (0=G,1=Y,2=R)"] = (
            np.asarray(zone_code, dtype=float)[::step].round(1).tolist()
        )
    if not fields:
        fields["Z Elevation (m)"] = v[tri, 2].mean(1).round(5).tolist()
    return {
        "vertices": v.round(6).tolist(),
        "triangles": tri.tolist(),
        "n_vertices": int(len(v)),
        "n_triangles": n_tri,
        "total_triangles": total_tri,
        "fields": fields,
    }
