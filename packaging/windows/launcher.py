"""PyInstaller frozen-app GUI entrypoint for IntellAero-FSAE Studio on Windows."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="IntellAero-FSAE",
        description="Launch IntellAero-FSAE Studio (Qt 6 + OpenGL 3.3 Core)",
    )
    parser.add_argument(
        "--case",
        default="presets/fsae_pipeline.yaml",
        help="Path to pipeline YAML preset",
    )
    parser.add_argument(
        "--cad",
        default=None,
        help="Optional external CAD geometry (.CATPart, .cgr, .stl, .obj)",
    )
    parser.add_argument(
        "--backend",
        default="native_cpu",
        choices=("native_cpu", "cuda"),
        help="Solver execution backend",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional run output directory (defaults to user home directory when frozen)",
    )
    return parser


def _show_error_dialog(title: str, message: str) -> None:
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv[:1])
        QMessageBox.critical(None, title, message)
        _ = app
    except Exception:  # noqa: BLE001
        print(f"[{title}] {message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if find_spec("intellfoam") is None:
        _show_error_dialog(
            "IntellAero-FSAE Studio - Missing Runtime",
            "Runtime dependency 'intellfoam' (>=2.4.0) was not bundled or found in PYTHONPATH.\n\n"
            "Rebuild the Windows installer with -IntellFoamWheel or -IntellFoamPath, or run with "
            "the IntellFOAM runtime wheel installed.",
        )
        return 2

    from fsae_aero.gui.qt_app import launch_qt_gl

    return launch_qt_gl(
        preset_path=args.case,
        backend=args.backend,
        output_dir=args.output_dir,
        cad_path=args.cad,
    )


if __name__ == "__main__":
    raise SystemExit(main())
