"""CI verification tests for high-resolution 3-element parametric FSAE front wing."""

from __future__ import annotations

import numpy as np

from fsae_aero.geometry import build_fsae_front_wing
from fsae_aero.geometry.sdf_field import SignedDistanceField
from fsae_aero.workflows import showcase


def test_parametric_fsae_front_wing_geometry_and_sdf():
    surf = build_fsae_front_wing(span=1.40, ride_height=0.030)
    tris = surf.triangles
    assert tris.ndim == 3 and tris.shape[1:] == (3, 3)
    assert 2000 <= len(tris) <= 4000
    assert np.isfinite(tris).all()

    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    assert float(areas.min()) > 1e-10
    assert np.isclose(float(tris[:, :, 2].min()), 0.030, atol=1e-9)
    # Symmetric span around y=0
    assert np.isclose(float(tris[:, :, 1].min()), -float(tris[:, :, 1].max()), atol=1e-6)
    assert set(surf.tags.tolist()) == {"mainplane", "flap1", "flap2", "endplate", "vane"}

    # Verify non-pinched, non-intersecting slot clearances across multi-element gaps
    tags = np.asarray(surf.tags)
    m_pts = tris[tags == "mainplane"].reshape(-1, 3)
    f1_pts = tris[tags == "flap1"].reshape(-1, 3)
    f2_pts = tris[tags == "flap2"].reshape(-1, 3)
    d12 = float(np.linalg.norm(m_pts[::3, None, :] - f1_pts[None, ::3, :], axis=-1).min())
    d23 = float(np.linalg.norm(f1_pts[::3, None, :] - f2_pts[None, ::3, :], axis=-1).min())
    assert 0.008 <= d12 <= 0.030
    assert 0.008 <= d23 <= 0.030

    sdf = SignedDistanceField(surf)
    q = sdf.query(np.array([[0.15, 0.0, 0.05], [0.5, 0.70, 0.15]]))
    assert "phi" in q and np.isfinite(q["phi"]).all()


def test_highres_front_wing_default_showcase_case():
    case = showcase.load_showcase_case("opt_3d_fsae_front_wing_e2e")
    mesh = case["mesh"]
    assert 2000 <= mesh["n_triangles"] <= 4000
    assert "Cp" in mesh["fields"]
    assert len(case["kpis"]) >= 5
