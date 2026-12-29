"""Qt 6 + OpenGL 3.3 Core Profile entrypoint and surface format setup."""

from __future__ import annotations

from pathlib import Path
import sys

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from ...resources import default_user_output_dir, resolve_resource
from .main_window import StudioMainWindow


def configure_gl_format() -> None:
    """Configure OpenGL 3.3 Core Profile + MSAA 4x before QApplication creation."""
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.OpenGL)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setVersion(3, 3)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setSamples(4)
    fmt.setSwapBehavior(QSurfaceFormat.DoubleBuffer)
    QSurfaceFormat.setDefaultFormat(fmt)


def launch_qt_gl(
    *,
    preset_path: str | Path = "presets/fsae_pipeline.yaml",
    backend: str = "native_cpu",
    output_dir: str | Path | None = None,
    cad_path: str | Path | None = None,
) -> int:
    """Launch the native Qt 6 + OpenGL 3.3 Core Studio workstation."""
    configure_gl_format()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    resolved_preset = resolve_resource(preset_path)
    resolved_out = Path(output_dir) if output_dir is not None else default_user_output_dir()
    win = StudioMainWindow(
        preset_path=resolved_preset,
        backend=backend,
        output_dir=resolved_out,
        cad_path=cad_path,
    )
    win.show()
    return int(app.exec())
