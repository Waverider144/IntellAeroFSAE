"""Out-of-the-box local native desktop client launcher (zero browser tabs)."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Sequence

from .server import create_server

WINDOW_TITLE = "IntellAero-FSAE Studio"


def _find_chromium_binary(platform_name: str | None = None) -> str | None:
    plat = platform_name or sys.platform
    if plat == "win32":
        for name in ("msedge", "msedge.exe", "chrome", "chrome.exe", "brave", "brave.exe"):
            found = shutil.which(name)
            if found:
                return found
        win_candidates = [
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
            / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
            / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("LocalAppData", ""))
            / "Google" / "Chrome" / "Application" / "chrome.exe",
        ]
        for cand in win_candidates:
            if str(cand) and cand.is_file():
                return str(cand)
        return None
    for name in (
        "google-chrome",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "brave-browser",
    ):
        found = shutil.which(name)
        if found:
            return found
    return None


def _has_qt_webengine() -> str | None:
    for root, sub in (
        ("PySide6", "PySide6.QtWebEngineWidgets"),
        ("PyQt6", "PyQt6.QtWebEngineWidgets"),
    ):
        try:
            if find_spec(root) is not None and find_spec(sub) is not None:
                return sub
        except ModuleNotFoundError:
            continue
    return None


def _has_tkinter() -> bool:
    return find_spec("tkinter") is not None


def detect_desktop_backend(preferred: str = "auto") -> str:
    """Pick best available native desktop window backend."""
    if preferred != "auto":
        if preferred not in ("webview", "qt", "qt_gl", "app", "tk"):
            raise ValueError(f"Unsupported desktop backend: {preferred}")
        return preferred
    if find_spec("PySide6") is not None and find_spec("OpenGL") is not None:
        return "qt_gl"
    if find_spec("webview") is not None:
        return "webview"
    if _has_qt_webengine() is not None:
        return "qt"
    if _find_chromium_binary() is not None:
        return "app"
    if _has_tkinter():
        return "tk"
    raise RuntimeError("No local desktop GUI toolkit (qt_gl, webview, qt, app, or tk) found")


def _launch_app_window(
    url: str,
    *,
    width: int = 1440,
    height: int = 900,
    binary: str | None = None,
) -> subprocess.Popen[bytes]:
    exe = binary or _find_chromium_binary()
    if not exe:
        raise RuntimeError("Standalone app window requires Chromium/Chrome/Edge")
    profile_dir = tempfile.mkdtemp(prefix="intellaero-studio-")
    cmd = [
        exe,
        f"--app={url}",
        f"--window-size={width},{height}",
        "--class=IntellAeroFSAEStudio",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    proc = subprocess.Popen(cmd)
    proc._studio_profile_dir = profile_dir  # type: ignore[attr-defined]
    return proc


def _launch_webview(url: str, width: int, height: int) -> None:
    import webview  # type: ignore[import-not-found]

    webview.create_window(WINDOW_TITLE, url, width=width, height=height)
    webview.start()


def _launch_qt(url: str, width: int, height: int) -> None:
    pkg = _has_qt_webengine()
    if pkg == "PySide6.QtWebEngineWidgets":
        from PySide6.QtCore import QUrl  # type: ignore[import-not-found]
        from PySide6.QtWebEngineWidgets import QWebEngineView  # type: ignore[import-not-found]
        from PySide6.QtWidgets import QApplication, QMainWindow  # type: ignore[import-not-found]
    else:
        from PyQt6.QtCore import QUrl  # type: ignore[import-not-found]
        from PyQt6.QtWebEngineWidgets import QWebEngineView  # type: ignore[import-not-found]
        from PyQt6.QtWidgets import QApplication, QMainWindow  # type: ignore[import-not-found]

    app = QApplication(sys.argv[:1])
    win = QMainWindow()
    win.setWindowTitle(WINDOW_TITLE)
    win.resize(width, height)
    view = QWebEngineView()
    view.setUrl(QUrl(url))
    win.setCentralWidget(view)
    win.show()
    app.exec()


def launch_desktop(
    *,
    window: str = "auto",
    preset_path: Path | str = "presets/fsae_pipeline.yaml",
    backend: str = "native_cpu",
    width: int = 1440,
    height: int = 900,
    cad_path: Path | str | None = None,
) -> int:
    """Launch IntellAero-FSAE Studio as a standalone local desktop window."""
    chosen = detect_desktop_backend(window)
    if chosen == "qt_gl":
        from .qt_app import launch_qt_gl

        return launch_qt_gl(preset_path=preset_path, backend=backend, cad_path=cad_path)
    if chosen == "tk":
        from .tk_app import launch_tk

        return launch_tk(preset_path=preset_path, backend=backend, cad_path=cad_path)

    server = create_server(
        "127.0.0.1", 0, preset_path=preset_path, backend=backend, cad_path=cad_path
    )
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        if chosen == "webview":
            _launch_webview(url, width, height)
        elif chosen == "qt":
            _launch_qt(url, width, height)
        elif chosen == "app":
            proc = _launch_app_window(url, width=width, height=height)
            profile_dir = getattr(proc, "_studio_profile_dir", None)
            try:
                proc.wait()
            finally:
                if profile_dir:
                    shutil.rmtree(profile_dir, ignore_errors=True)
    finally:
        server.shutdown()
        server.server_close()
    return 0


def install_desktop_shortcut(
    target_dir: Path | str | None = None,
    *,
    workdir: Path | str | None = None,
    platform_name: str | None = None,
) -> Path:
    """Write a native OS shortcut launching IntellAero-FSAE Studio directly."""
    plat = platform_name or sys.platform
    cwd = Path(workdir) if workdir is not None else Path.cwd()
    if plat == "win32":
        dest_dir = Path(target_dir) if target_dir is not None else Path.home() / "Desktop"
        dest_dir.mkdir(parents=True, exist_ok=True)
        bat_file = dest_dir / "IntellAero-FSAE-Studio.bat"
        bat_content = "\r\n".join(
            [
                "@echo off",
                f'cd /d "{cwd}"',
                f'"{sys.executable}" -m fsae_aero.cli desktop --window auto %*',
                "",
            ]
        )
        bat_file.write_text(bat_content, encoding="utf-8")
        return bat_file

    dest_dir = (
        Path(target_dir)
        if target_dir is not None
        else Path.home() / ".local" / "share" / "applications"
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    desktop_file = dest_dir / "intellaero-fsae-studio.desktop"
    content = "\n".join(
        [
            "[Desktop Entry]",
            "Type=Application",
            "Name=IntellAero-FSAE Studio",
            "Comment=FSAE Cut-Cell CFD, Tolerance & FSI-AD Workstation",
            f"Exec={sys.executable} -m fsae_aero.cli desktop --window auto",
            f"Path={cwd}",
            "Terminal=false",
            "Categories=Science;Engineering;",
            "",
        ]
    )
    desktop_file.write_text(content)
    os.chmod(desktop_file, 0o755)
    return desktop_file


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="intellaero-studio")
    parser.add_argument("case", nargs="?", default="presets/fsae_pipeline.yaml")
    parser.add_argument(
        "--window",
        choices=("auto", "qt_gl", "webview", "qt", "app", "tk"),
        default="auto",
    )
    parser.add_argument(
        "--backend", choices=("native_cpu", "cuda"), default="native_cpu"
    )
    parser.add_argument("--cad", type=Path, default=None)
    parser.add_argument("--install-shortcut", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.install_shortcut:
        path = install_desktop_shortcut()
        print(f"Installed desktop shortcut: {path}")
        return 0
    return launch_desktop(
        window=args.window,
        preset_path=args.case,
        backend=args.backend,
        cad_path=args.cad,
    )


if __name__ == "__main__":
    sys.exit(main())
