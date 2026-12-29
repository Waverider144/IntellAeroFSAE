"""Background QThread worker running EngineeringPipeline operations safely off GUI thread."""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QThread, Signal


class PipelineWorker(QThread):
    """Execute one callable against Studio state on a background QThread."""

    completed = Signal(str, dict)
    failed = Signal(str, str)

    def __init__(self, op_name: str, fn: Callable[[], dict[str, Any]], parent: Any = None) -> None:
        super().__init__(parent)
        self.op_name = op_name
        self._fn = fn

    def run(self) -> None:
        try:
            snap = self._fn()
            self.completed.emit(self.op_name, snap)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(self.op_name, str(exc))
