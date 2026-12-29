# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir spec for IntellAero-FSAE Studio (Qt 6 + OpenGL 3.3 Core)."""

from importlib.util import find_spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPEC).resolve().parents[2]
LAUNCHER = ROOT / "packaging" / "windows" / "launcher.py"

datas = [
    (str(ROOT / "presets"), "presets"),
    (str(ROOT / "benchmarks" / "scorecards"), "benchmarks/scorecards"),
]
binaries = []
hiddenimports = [
    "OpenGL.platform.win32",
    "OpenGL.arrays.numpymodule",
    "fsae_aero.compat",
    "fsae_aero.gui.qt_app",
]

for pkg in ("fsae_aero", "OpenGL"):
    d, b, h = collect_all(pkg)
    datas.extend(d)
    binaries.extend(b)
    hiddenimports.extend(h)

if find_spec("intellfoam") is not None:
    d, b, h = collect_all("intellfoam")
    datas.extend(d)
    binaries.extend(b)
    hiddenimports.extend(h)

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebChannel",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "tkinter",
    "matplotlib",
    "pytest",
    "pytestqt",
]

a = Analysis(
    [str(LAUNCHER)],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="IntellAero-FSAE",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="IntellAero-FSAE",
)
