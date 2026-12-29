"""Headless Mesa llvmpipe tests for Qt 6 StudioMainWindow shell, docks, tree, and properties."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("OpenGL.GL")
pytest.importorskip("pytestqt")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QTreeWidgetItemIterator  # noqa: E402

from fsae_aero.gui.qt_app import StudioMainWindow, configure_gl_format  # noqa: E402
from fsae_aero.gui.qt_app.i18n import NODE_PROP_KEYS  # noqa: E402
from fsae_aero.workflows.showcase import load_showcase_catalog  # noqa: E402


def _select_tree_node(win: StudioMainWindow, target_node_id: str) -> None:
    it = QTreeWidgetItemIterator(win.sim_tree)
    while it.value() is not None:
        item = it.value()
        data = item.data(0, Qt.UserRole)
        if data and data[0] == target_node_id:
            win.sim_tree.setCurrentItem(item)
            return
        it += 1
    raise AssertionError(f"Tree node {target_node_id!r} not found")


def test_mainwindow_blank_start_tree_filter_validation_i18n_and_theme(qtbot, tmp_path: Path) -> None:
    configure_gl_format()
    win = StudioMainWindow(
        preset_path="presets/fsae_pipeline.yaml",
        backend="native_cpu",
        output_dir=tmp_path / "studio_qt",
    )
    qtbot.addWidget(win)
    win.resize(1360, 840)
    win.show()
    qtbot.waitExposed(win)

    # 1. Clean blank startup (no auto-loaded case or mesh) & ANSYS-style dock corner
    assert win._active_case_id == "live_pipeline"
    assert win.gl_viewport._vertex_count == 0
    assert win.dock_tree.isVisible()
    assert win.dock_props.isVisible()
    assert win.dock_console.isVisible()
    assert win.corner(Qt.BottomLeftCorner) == Qt.LeftDockWidgetArea
    assert win.dock_console.geometry().left() >= win.dock_tree.geometry().right() - 4

    # 2. Tutorials menu excludes CI-only cases
    tut_ids = {t["id"] for t in win.tutorials}
    ci_ids = {c["id"] for c in load_showcase_catalog(include_ci=True) if c["visibility"] == "ci"}
    assert tut_ids
    assert ci_ids
    assert all(t["visibility"] != "ci" for t in win.tutorials)
    assert tut_ids.isdisjoint(ci_ids)
    assert len(win.m_tut.actions()) == len(win.tutorials)

    # 3. Node-scoped Properties filtering across phys_wheel / phys_cooling / stopping
    _select_tree_node(win, "phys_wheel")
    qtbot.wait(20)
    assert win.prop_editor._node_id == "phys_wheel"
    assert win.prop_editor.table.rowCount() == len(NODE_PROP_KEYS["phys_wheel"])

    _select_tree_node(win, "phys_cooling")
    qtbot.wait(20)
    assert win.prop_editor._node_id == "phys_cooling"
    assert win.prop_editor.table.rowCount() > len(NODE_PROP_KEYS["phys_cooling"])

    _select_tree_node(win, "stopping")
    qtbot.wait(20)
    assert win.prop_editor._node_id == "stopping"
    assert win.prop_editor.table.rowCount() >= len(NODE_PROP_KEYS["stopping"])

    # 4. Negative parameter guardrail displays inline banner & reverts value
    _select_tree_node(win, "phys_fluid")
    qtbot.wait(20)
    speed_before = float(win.pipeline.snapshot()["stages"][2]["summary"].get("speed", 25.0))
    win._on_param_edited("physics_fsi", "speed", -5.0)
    assert win.prop_editor.error_banner.isVisible()
    assert float(win.pipeline.snapshot()["stages"][2]["summary"].get("speed", speed_before)) > 0.0

    # 5. Language toggle (ZH <-> EN) and Theme toggle (Light <-> Dark) and Dock layout reset
    assert win._lang == "zh"
    win.toggle_language()
    assert win._lang == "en"
    assert "IntellAero-FSAE Studio" in win.windowTitle()
    win.toggle_theme()
    assert win._dark is True
    assert win.gl_viewport.dark_bg is True
    win.toggle_theme()
    assert win._dark is False
    win.toggle_language()
    assert win._lang == "zh"
    win.reset_dock_layout()

    # 6. Load a non-CI 3D Tutorial showcase case into the OpenGL viewport & verify GL render
    chosen_id = "opt_3d_fsae_front_wing_e2e" if "opt_3d_fsae_front_wing_e2e" in tut_ids else win.tutorials[0]["id"]
    win.select_case(chosen_id)
    win.gl_viewport.wireframe = True
    win.gl_viewport.repaint()
    qtbot.wait(60)
    assert win.gl_viewport._vertex_count > 1000
    assert win.gl_viewport.last_gl_error() == 0

    out_dir = os.environ.get("FSAE_QT_SCREENSHOT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        win.grab().save(str(Path(out_dir) / "q3_mainwindow.png"))
