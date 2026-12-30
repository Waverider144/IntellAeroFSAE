"""Verification tests for high-resolution TUM DrivAer Fastback geometry and Tutorial showcase."""

from __future__ import annotations

import numpy as np

from fsae_aero.geometry import (
    build_drivaer_fastback,
    cutcell_builder as cb,
    drivaer_fastback_wheels,
    tum_drivaer_domain_kwargs,
    tum_drivaer_flow_config,
)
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


def test_drivaer_detailed_underbody_and_tum_freeair_bc():
    det = build_drivaer_fastback(underbody="detailed")
    tris = det.triangles
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    assert float(areas.min()) > 1e-10
    assert set(det.tags.tolist()) == {"body", "wheels", "mirrors", "underbody", "underbody_detailed"}

    # Strict TUM 1:1 free-air BC (Re=4.89e6 -> U=16 m/s, farfield=True, 51.2 m domain)
    wheels = drivaer_fastback_wheels()
    cfg = tum_drivaer_flow_config(wheels, moving_ground=True)
    assert cfg["speed"] == 16.0
    assert cfg["rho"] == 1.204
    assert cfg["mu"] == 1.813e-5
    assert cfg["farfield"] is True
    assert cfg["reference_area"] == 2.16

    dkw = tum_drivaer_domain_kwargs(body_level=7, feature_level=8, detailed_underbody=True)
    assert dkw["length"] == 51.2
    mesh = cb.build(det, **dkw)
    assert float(np.max(abs(mesh.closure()))) <= 1e-12
    small = np.flatnonzero((mesh.alpha > 0) & (mesh.alpha < 0.5))
    assert len(small) > 0
    assert float((mesh.graph.V_hat[small] / (mesh.dx[small] ** 3)).min()) >= 0.45


def test_drivaer_showcase_uses_highres_mesh():
    case = showcase.load_showcase_case("pure_3d_drivaer_fastback")
    mesh = case["mesh"]
    assert mesh["n_triangles"] >= 4000
    assert "Cp" in mesh["fields"]
    assert "Velocity |U|/U_inf" in mesh["fields"]
