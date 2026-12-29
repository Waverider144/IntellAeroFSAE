"""Resource & user-writable path helpers for normal and PyInstaller-frozen apps."""

from __future__ import annotations

from pathlib import Path
import sys


def bundle_root() -> Path:
    """Return the runtime bundle root (PyInstaller _MEIPASS when frozen, else repo root)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parents[2]


def resolve_resource(path: str | Path) -> Path:
    """Resolve a preset or data asset path across working directory and frozen bundle."""
    candidate = Path(path)
    if candidate.exists():
        return candidate
    bundled = bundle_root() / candidate
    if bundled.exists():
        return bundled
    return candidate


def default_user_output_dir() -> Path:
    """Return a user-writable output directory for GUI runs (safe under Program Files)."""
    if getattr(sys, "frozen", False):
        return Path.home() / "IntellAero-FSAE-Runs"
    return Path("build/studio_qt")
