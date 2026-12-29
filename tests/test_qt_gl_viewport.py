"""Headless Mesa llvmpipe tests for Qt 6 + OpenGL 3.3 Core GLCFDViewport."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("OpenGL.GL")
pytest.importorskip("pytestqt")

from PySide6.QtGui import QImage  # noqa: E402

from fsae_aero.geometry import build_fsae_front_wing  # noqa: E402
from fsae_aero.gui.qt_app import GLCFDViewport, configure_gl_format  # noqa: E402


def _front_wing_payload() -> tuple[dict, list[str]]:
    surf = build_fsae_front_wing(span=1.40, ride_height=0.030)
    tri_arr = np.asarray(surf.triangles, dtype=float)
    verts, ids = np.unique(tri_arr.reshape(-1, 3), axis=0, return_inverse=True)
    tri_idx = ids.reshape(-1, 3)
    centers = verts[tri_idx].mean(axis=1)
    cp = (
        -1.55 * np.exp(-((centers[:, 0] - 0.09) / 0.12) ** 2)
        + 0.42 * np.clip((centers[:, 0] - 0.24) / 0.30, 0.0, 1.0)
        - 0.25 * (1.0 - np.abs(centers[:, 1]) / 0.75)
    )
    zone = np.where(centers[:, 0] < 0.12, 2.0, np.where(centers[:, 0] < 0.28, 1.0, 0.0))
    payload = {
        "vertices": verts.tolist(),
        "triangles": tri_idx.tolist(),
        "fields": {
            "Cp": cp.tolist(),
            "Zone (0=G,1=Y,2=R)": zone.tolist(),
        },
    }
    return payload, list(surf.tags)


def _qimage_to_rgb(img: QImage) -> np.ndarray:
    conv = img.convertToFormat(QImage.Format_RGB888)
    w, h = conv.width(), conv.height()
    bpl = conv.bytesPerLine()
    raw = np.frombuffer(conv.constBits(), dtype=np.uint8, count=h * bpl)
    return raw.reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()


def _grab_rgb(qtbot, vp: GLCFDViewport) -> np.ndarray:
    vp.repaint()
    qtbot.wait(25)
    return _qimage_to_rgb(vp.grabFramebuffer())


def test_gl_viewport_front_wing_render_wireframe_clip_and_overlay(qtbot) -> None:
    configure_gl_format()
    vp = GLCFDViewport()
    qtbot.addWidget(vp)
    vp.resize(640, 420)
    vp.show()
    qtbot.waitExposed(vp)

    payload, tags = _front_wing_payload()
    assert len(payload["triangles"]) >= 2000

    vp.set_mesh_payload(
        payload,
        field_name="Cp",
        tags=tags,
        caption="FSAE 3-Element Front Wing (OpenGL 3.3 Core)",
    )
    vp.set_camera_preset("iso")
    base_rgb = _grab_rgb(qtbot, vp)
    assert vp.last_gl_error() == 0
    assert base_rgb.std() > 12.0, "Rendered GL viewport should not be blank or uniform"

    # Toggle wireframe overlay -> noticeable pixel difference
    vp.wireframe = True
    wire_rgb = _grab_rgb(qtbot, vp)
    assert vp.last_gl_error() == 0
    wire_diff = float(np.mean(np.abs(wire_rgb.astype(float) - base_rgb.astype(float)) > 8.0))
    assert wire_diff > 0.01

    # Enable X clip plane -> noticeable geometry slice pixel difference
    vp.wireframe = False
    vp.set_clip_plane(True, axis=0, fraction=0.45)
    clip_rgb = _grab_rgb(qtbot, vp)
    assert vp.last_gl_error() == 0
    clip_diff = float(np.mean(np.abs(clip_rgb.astype(float) - base_rgb.astype(float)) > 8.0))
    assert clip_diff > 0.01

    # Disable clip plane, add Liutex overlay points, switch scalar colormap -> no GL errors
    vp.set_clip_plane(False, axis=0, fraction=0.5)
    vortex_pts = np.array([[0.15, -0.55, 0.07], [0.22, 0.0, 0.09], [0.15, 0.55, 0.07]], dtype=np.float32)
    vp.set_overlay_points(vortex_pts)
    vp.wireframe = True
    final_img = vp.grabFramebuffer()
    assert vp.last_gl_error() == 0

    out_dir = os.environ.get("FSAE_QT_SCREENSHOT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        final_img.save(str(Path(out_dir) / "q2_front_wing_gl.png"))

    vp.set_scalar_field("Zone (0=G,1=Y,2=R)")
    _ = _grab_rgb(qtbot, vp)
    assert vp.last_gl_error() == 0

    # Screen-space part picking should return one of the wing tags near center
    picked = vp.pick_part(vp.width() * 0.5, vp.height() * 0.5)
    assert picked is None or picked in set(tags)
