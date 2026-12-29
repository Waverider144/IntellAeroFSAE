"""Node-scoped Properties editor with inline error guardrails and value revert."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHeaderView,
    QLabel,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .i18n import COOL_BLIND_LABELS, NODE_PROP_KEYS, PROP_LABELS_ZH


class PropertyEditorWidget(QWidget):
    """Displays node-scoped editable parameters + localized cooling/blind-test readouts."""

    paramChanged = Signal(str, str, object)  # (stage_id, key, value)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._lang = "zh"
        self._snapshot: dict[str, Any] | None = None
        self._node_id = "root"
        self._node_label = "fsae_pipeline"
        self._stage_id = "solve"

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        self.error_banner = QLabel()
        self.error_banner.setWordWrap(True)
        self.error_banner.setStyleSheet(
            "background-color: #fef2f2; color: #dc2626; border: 1px solid #dc2626; padding: 4px 6px; font-weight: 600;"
        )
        self.error_banner.hide()
        lay.addWidget(self.error_banner)

        self.table = QTableWidget(0, 2)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        lay.addWidget(self.table, 1)

    def set_language(self, lang: str) -> None:
        self._lang = lang
        self.table.setHorizontalHeaderLabels(
            ["属性" if lang == "zh" else "Property", "数值" if lang == "zh" else "Value"]
        )
        self.refresh()

    def set_context(self, node_id: str, node_label: str, stage_id: str) -> None:
        self._node_id = node_id
        self._node_label = node_label
        self._stage_id = stage_id
        self.error_banner.hide()
        self.refresh()

    def update_snapshot(self, snapshot: dict[str, Any]) -> None:
        self._snapshot = snapshot
        self.refresh()

    def show_error_and_revert(self, message: str) -> None:
        """Display inline red validation error and revert controls to last valid snapshot."""
        self.error_banner.setText(message)
        self.error_banner.show()
        self.refresh()

    def clear_error(self) -> None:
        self.error_banner.hide()

    def refresh(self) -> None:
        if self._snapshot is None:
            self.table.setRowCount(0)
            return

        all_props = (self._snapshot.get("properties") or {}).get(self._stage_id, [])
        allow_keys = NODE_PROP_KEYS.get(self._node_id)
        props = (
            [p for p in all_props if p["key"] in allow_keys]
            if allow_keys is not None
            else list(all_props)
        )

        extra_rows: list[tuple[str, str]] = []
        st_obj = next(
            (s for s in self._snapshot.get("stages", []) if s["stage_id"] == self._stage_id),
            None,
        )
        if st_obj and st_obj.get("summary"):
            for k, v in st_obj["summary"].items():
                if not isinstance(v, dict):
                    extra_rows.append((str(k), str(v)))

        if self._node_id == "phys_cooling" and self._snapshot.get("cooling_summary"):
            for k, v in self._snapshot["cooling_summary"].items():
                extra_rows.append(self._format_readout(k, v))
        elif self._node_id == "sol_hw" and self._snapshot.get("blind_hardware"):
            for k, v in self._snapshot["blind_hardware"].items():
                extra_rows.append(self._format_readout(k, v))

        self.table.setRowCount(len(props) + len(extra_rows))
        row_idx = 0
        for p in props:
            key = p["key"]
            lbl = PROP_LABELS_ZH.get(key, p["label"]) if self._lang == "zh" else p["label"]
            name_item = QTableWidgetItem(f"{lbl} ({p['unit']})")
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row_idx, 0, name_item)

            if p["type"] == "select":
                cb = QComboBox()
                cb.addItems([str(o) for o in p["options"]])
                cb.setCurrentText(str(p["value"]))
                cb.currentTextChanged.connect(
                    lambda val, k=key: self.paramChanged.emit(self._stage_id, k, val)
                )
                self.table.setCellWidget(row_idx, 1, cb)
            elif p["type"] == "int":
                sb = QSpinBox()
                sb.setRange(-100000, 100000)
                sb.setValue(int(p["value"]))
                sb.editingFinished.connect(
                    lambda s=sb, k=key: self.paramChanged.emit(self._stage_id, k, int(s.value()))
                )
                self.table.setCellWidget(row_idx, 1, sb)
            else:
                dsb = QDoubleSpinBox()
                dsb.setDecimals(5)
                dsb.setRange(-1e12, 1e12)
                dsb.setSingleStep(float(p.get("step", 0.1) or 0.1))
                dsb.setValue(float(p["value"]))
                dsb.editingFinished.connect(
                    lambda s=dsb, k=key: self.paramChanged.emit(self._stage_id, k, float(s.value()))
                )
                self.table.setCellWidget(row_idx, 1, dsb)
            row_idx += 1

        for k_lbl, val_str in extra_rows:
            k_item = QTableWidgetItem(k_lbl)
            k_item.setFlags(k_item.flags() & ~Qt.ItemIsEditable)
            v_item = QTableWidgetItem(val_str)
            v_item.setFlags(v_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row_idx, 0, k_item)
            self.table.setItem(row_idx, 1, v_item)
            row_idx += 1

    def _format_readout(self, k: str, v: Any) -> tuple[str, str]:
        meta = COOL_BLIND_LABELS.get(k)
        lbl = (meta[0] if self._lang == "zh" else meta[1]) if meta else k
        if k == "gpu_vram_mib" and v is None:
            val_str = "无 (CPU 模式)" if self._lang == "zh" else "N/A (CPU)"
        elif isinstance(v, float):
            val_str = f"{v:.4g}"
        else:
            val_str = str(v)
        return lbl, val_str
