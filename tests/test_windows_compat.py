"""Tests for Windows cross-platform support (CMake, host_memory, DLL lookup, launchers)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

from fsae_aero import budget, compat
from fsae_aero.gui import desktop


def test_windows_host_memory_uses_global_memory_status():
    class FakeKernel32:
        def GlobalMemoryStatusEx(self, ptr):
            # dwLength (4B) + dwMemoryLoad (4B) + ullTotalPhys (8B) -> ullAvailPhys sits at index 2 of uint64
            arr64 = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint64))
            arr64[2] = 8 * (1024**3)
            return 1

    fake_windll = SimpleNamespace(kernel32=FakeKernel32())
    with mock.patch.object(sys, "platform", "win32"):
        with mock.patch.object(ctypes, "windll", fake_windll, create=True):
            mib = budget.host_memory()
    assert abs(mib - 8192.0) < 1e-3


def test_compat_extension_candidates_per_platform():
    win = compat._default_extension_candidates("win32")
    mac = compat._default_extension_candidates("darwin")
    lin = compat._default_extension_candidates("linux")
    assert any(p.name == "fsae_ext.dll" for p in win)
    assert any(p.name == "libfsae_ext.dylib" for p in mac)
    assert any(p.name == "libfsae_ext.so" for p in lin)


def test_desktop_windows_browser_detection_and_shortcut(tmp_path: Path):
    fake_edge = tmp_path / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    fake_edge.parent.mkdir(parents=True)
    fake_edge.write_text("", encoding="utf-8")

    with mock.patch("shutil.which", return_value=None):
        with mock.patch.dict("os.environ", {"ProgramFiles(x86)": str(tmp_path), "ProgramFiles": str(tmp_path), "LocalAppData": str(tmp_path)}):
            found = desktop._find_chromium_binary("win32")
    assert found is not None and found.endswith("msedge.exe")

    shortcut = desktop.install_desktop_shortcut(tmp_path / "dest", workdir=tmp_path, platform_name="win32")
    assert shortcut.name == "IntellAero-FSAE-Studio.bat"
    text = shortcut.read_text(encoding="utf-8")
    assert "-m fsae_aero.cli desktop --window auto" in text
    assert f'cd /d "{tmp_path}"' in text


def test_cmake_exports_and_windows_launchers_exist():
    root = Path(__file__).resolve().parents[1]
    cmake = (root / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "FSAE_EXT_EXPORTS=1" in cmake
    assert "if(NOT MSVC)" in cmake and "/fp:precise" in cmake
    assert "RUNTIME DESTINATION bin" in cmake

    srd_h = (root / "native" / "fsae_cutcell_srd.h").read_text(encoding="utf-8")
    ext_h = (root / "native" / "fsae_ext.h").read_text(encoding="utf-8")
    assert "FSAE_API" in srd_h and "__declspec(dllexport)" in srd_h
    assert "FSAE_API int fsae_cuda_enabled(void);" in ext_h

    bat = (root / "scripts" / "intellaero-studio.bat").read_text(encoding="utf-8")
    wsl_bat = (root / "scripts" / "intellaero-studio-wsl.bat").read_text(encoding="utf-8")
    guide = (root / "docs" / "WINDOWS_GUIDE.md").read_text(encoding="utf-8")
    assert "fsae_aero.cli desktop" in bat
    assert "wslpath" in wsl_bat and "--app=" in wsl_bat
    assert "WebView2" in guide and "WSL2" in guide
