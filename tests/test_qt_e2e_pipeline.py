"""End-to-end headless Mesa llvmpipe Qt tests: Init -> Run -> Post Studio (7 tabs) -> Liutex GL -> Detach -> Macro."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("OpenGL.GL")
pytest.importorskip("pytestqt")

from fsae_aero.gui.qt_app import StudioMainWindow, configure_gl_format  # noqa: E402


def _run_and_wait(qtbot, win: StudioMainWindow, trigger_fn, *, timeout_ms: int = 45000) -> None:
    with qtbot.waitSignal(win.operationCompleted, timeout=timeout_ms, raising=True):
        trigger_fn()
    worker = win._worker
    if worker is not None:
        qtbot.waitUntil(lambda: not worker.isRunning(), timeout=5000)
    qtbot.wait(20)


def test_qt_e2e_init_run_post_studio_liutex_detach_and_macro(qtbot, tmp_path: Path) -> None:
    configure_gl_format()
    win = StudioMainWindow(
        preset_path="presets/fsae_pipeline.yaml",
        backend="native_cpu",
        output_dir=tmp_path / "studio_qt_e2e",
    )
    qtbot.addWidget(win)
    win.resize(1380, 860)
    win.show()
    qtbot.waitExposed(win)

    # 1. Initialize Solution
    _run_and_wait(qtbot, win, win.init_solution)
    assert win.gl_viewport._vertex_count > 0

    # 2. Full Pipeline Run (stages + residuals + mesh)
    _run_and_wait(qtbot, win, win.run_all)
    snap = win._snapshot
    assert len(snap.get("residual_history") or []) > 0
    assert win.gl_viewport._vertex_count > 0
    assert win.gl_viewport.last_gl_error() == 0

    # 3. Switch to Post Studio & run Phase 1-3 Post-Processing
    win.central_stack.setCurrentIndex(1)
    qtbot.wait(20)
    _run_and_wait(qtbot, win, lambda: win.run_postprocessing("all"))
    assert "CLA_f=" in win.post_studio.lbl_vd_summary.text()
    assert win.post_studio.tbl_vd_files.rowCount() >= 1
    assert "y+ mean=" in win.post_studio.lbl_trad_kpis.text()
    assert win.post_studio.tbl_trad_comp.rowCount() >= 1
    assert "Liutex cores=" in win.post_studio.lbl_adv_summary.text()
    assert win.post_studio.tbl_liutex.rowCount() >= 1

    # 4. A/B Delta & Sobolev filter
    win.post_studio.tabs.setCurrentIndex(4)
    _run_and_wait(qtbot, win, lambda: win.run_delta(1.03, 0.15))
    assert not win.post_studio.lbl_delta_err.isVisible()
    assert "Delta=" in win.post_studio.lbl_delta_kpis.text()
    assert win.post_studio.tbl_delta.rowCount() >= 1

    # 5. Track Coastdown (both single & linear pot suspension modes)
    win.post_studio.tabs.setCurrentIndex(5)
    win.post_studio.cmb_coast_mode.setCurrentText("single")
    _run_and_wait(qtbot, win, win.post_studio._emit_coastdown)
    assert not win.post_studio.lbl_coast_err.isVisible()
    assert "Mode=single" in win.post_studio.lbl_coast_result.text()

    win.post_studio.cmb_coast_mode.setCurrentText("pots")
    qtbot.waitUntil(win.post_studio.grp_pots.isVisible, timeout=2000)
    _run_and_wait(qtbot, win, win.post_studio._emit_coastdown)
    assert not win.post_studio.lbl_coast_err.isVisible()
    assert "Mode=pots" in win.post_studio.lbl_coast_result.text()

    # 6. EV Range (WLTC/CLTC) & FSAE 5-Event LTS Points
    win.post_studio.tabs.setCurrentIndex(6)
    _run_and_wait(qtbot, win, win.post_studio._emit_energy)
    assert "Range=" in win.post_studio.lbl_energy_kpis.text()
    assert win.post_studio.tbl_fsae_events.rowCount() == 5

    # Show OEM Advanced tab (tab 3) and capture Post Studio screenshot
    win.post_studio.tabs.setCurrentIndex(3)
    qtbot.wait(50)
    out_dir = os.environ.get("FSAE_QT_SCREENSHOT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        win.grab().save(str(Path(out_dir) / "q4_post_studio.png"))

    # 7. Overlay Liutex vortex cores in 3D OpenGL scene -> switches back to Solver Scene tab
    win.post_studio.btn_overlay_liutex.click()
    qtbot.wait(50)
    assert win.central_stack.currentIndex() == 0
    assert win.ws_tabs.currentIndex() == 0
    assert win.gl_viewport._pts_count > 0
    assert win.gl_viewport.last_gl_error() == 0

    # 8. Detach Post Studio to independent multi-monitor window
    win.detach_post_studio()
    qtbot.wait(40)
    assert win._detached_post_win is not None
    assert win._detached_post_win.isVisible()

    # 9. Macro Recorder reproducibility export
    script = win.macro.to_python_script()
    ast.parse(script)
    assert "pipe.initialize_solution()" in script
    assert "pipe.run(" in script
    assert "pipe.run_postprocessing(" in script
