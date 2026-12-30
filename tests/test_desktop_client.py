"""Tests for the out-of-the-box local native desktop client and launcher."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from fsae_aero.gui import desktop, tk_app
from fsae_aero.gui.server import StudioAppState


def test_desktop_backend_detection_order(monkeypatch):
    monkeypatch.setattr(desktop, "find_spec", lambda name: object() if name == "webview" else None)
    assert desktop.detect_desktop_backend("auto") == "webview"

    monkeypatch.setattr(desktop, "find_spec", lambda name: object() if name.startswith("PySide6") else None)
    assert desktop.detect_desktop_backend("auto") == "qt"

    monkeypatch.setattr(desktop, "find_spec", lambda _name: None)
    monkeypatch.setattr(desktop, "_find_chromium_binary", lambda: "/usr/bin/chromium")
    assert desktop.detect_desktop_backend("auto") == "app"

    monkeypatch.setattr(desktop, "_find_chromium_binary", lambda: None)
    monkeypatch.setattr(desktop, "_has_tkinter", lambda: True)
    assert desktop.detect_desktop_backend("auto") == "tk"

    with pytest.raises(ValueError):
        desktop.detect_desktop_backend("invalid")


def test_desktop_backend_detection_unmocked():
    chosen = desktop.detect_desktop_backend("auto")
    assert chosen in ("webview", "qt", "qt_gl", "app", "tk")


def test_desktop_app_mode_launches_standalone_window_and_cleans_up(monkeypatch):
    recorded: dict[str, object] = {}

    class FakeProc:
        def wait(self):
            return 0

    def fake_popen(cmd):
        recorded["cmd"] = list(cmd)
        return FakeProc()

    monkeypatch.setattr(desktop, "_find_chromium_binary", lambda: "/usr/bin/chromium")
    monkeypatch.setattr(desktop.subprocess, "Popen", fake_popen)

    rc = desktop.launch_desktop(window="app", preset_path="presets/fsae_pipeline.yaml")
    assert rc == 0
    cmd = recorded["cmd"]
    assert cmd[0] == "/usr/bin/chromium"
    assert any(arg.startswith("--app=http://127.0.0.1:") for arg in cmd)
    assert "--no-first-run" in cmd
    profile_arg = next(arg for arg in cmd if arg.startswith("--user-data-dir="))
    profile_dir = Path(profile_arg.split("=", 1)[1])
    assert not profile_dir.exists()


def test_install_desktop_shortcut_and_shell_launcher(tmp_path):
    shortcut = desktop.install_desktop_shortcut(tmp_path, workdir=Path.cwd())
    text = shortcut.read_text()
    assert shortcut.is_file()
    assert "Name=IntellAero-FSAE Studio" in text
    assert "fsae_aero.cli desktop --window auto" in text

    script = Path("scripts/intellaero-studio.sh")
    assert script.is_file() and os.access(script, os.X_OK)
    subprocess.run(["bash", "-n", str(script)], check=True)


def test_tk_math_helpers_and_optional_window_smoke():
    pts = tk_app.project_vertices(np.eye(3), 0.0, 0.0)
    assert pts.shape == (3, 3)
    assert tk_app.lut_hex(0.9, "Zone (0=G,1=Y,2=R)") == "#d93829"
    assert tk_app.lut_hex(0.1, "Zone (0=G,1=Y,2=R)") == "#2a8f5c"
    assert tk_app.lut_hex(0.5, "Cp").startswith("#")

    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        pytest.skip("No GUI display available for tkinter smoke test")

    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    try:
        app = tk_app.IntellAeroTkApp(
            root, StudioAppState(preset_path="presets/fsae_pipeline.yaml")
        )
        root.update_idletasks()
        assert len(app.catalog) == 7
        assert len(app.pipeline_snap["stages"]) == 7
        assert len(app.step_buttons) == 7
    finally:
        root.destroy()
