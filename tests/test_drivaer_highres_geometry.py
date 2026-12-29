"""Verification tests for high-resolution TUM DrivAer Fastback geometry and Tutorial showcase."""

from __future__ import annotations

import numpy as np

from fsae_aero.geometry import build_drivaer_fastback
from fsae_aero.workflows import showcase


def test_drivaer_fastback_highres_geometry_metrics():
    surf = build_drivaer_fastback()
    tris = surf.triangles
    assert tris.ndim == 3 and tris.shape[1:] == (3, 3)
    assert 4000 <= len(tris) <= 8500
    assert np.isfinite(tris).all()

    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    assert float(areas.min()) > 1e-10

    # Check TUM DrivAer Fastback overall dimensions (~4.61 m x ~1.78+mirrors x ~1.42 m)
    length_x = float(tris[:, :, 0].max() - tris[:, :, 0].min())
    height_z = float(tris[:, :, 2].max() - tris[:, :, 2].min())
    span_y = float(tris[:, :, 1].max() - tris[:, :, 1].min())
    assert 4.55 <= length_x <= 4.66
    assert 1.38 <= height_z <= 1.46
    assert 1.90 <= span_y <= 2.25  # includes L/R side mirrors
    assert set(surf.tags.tolist()) == {"body", "wheels", "mirrors", "underbody"}


def test_drivaer_showcase_uses_highres_mesh():
    case = showcase.load_showcase_case("pure_3d_drivaer_fastback")
    mesh = case["mesh"]
    assert mesh["n_triangles"] >= 4000
    assert "Cp" in mesh["fields"]
    assert "Velocity |U|/U_inf" in mesh["fields"]
