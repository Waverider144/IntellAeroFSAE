"""STAR-CCM+-style simulation tree widget with live status dots and context actions."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QTreeWidget, QTreeWidgetItem

from .i18n import tr

_STATUS_COLORS = {
    "idle": "#94a3b8",
    "running": "#0284c7",
    "converged": "#16a34a",
    "out_of_date": "#d97706",
    "error": "#dc2626",
}


def _dot_icon(status: str) -> QIcon:
    pm = QPixmap(12, 12)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(_STATUS_COLORS.get(status, "#94a3b8")))
    p.setPen(Qt.NoPen)
    p.drawEllipse(2, 2, 8, 8)
    p.end()
    return QIcon(pm)


class SimulationTreeWidget(QTreeWidget):
    """Hierarchical simulation tree mirroring STAR-CCM+ workflow nodes."""

    nodeSelected = Signal(str, str, str, str)  # (node_id, label, stage_id, tab_id)
    contextActionRequested = Signal(str, str, str)  # (action, stage_id, tab_id)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_context_menu)
        self.currentItemChanged.connect(self._on_current_changed)
        self._lang = "zh"
        self._selected_node_id = "root"

    def set_language(self, lang: str) -> None:
        self._lang = lang

    def _labels(self, cad_label: str) -> dict[str, str]:
        zh = self._lang == "zh"
        return {
            "root": "fsae_pipeline",
            "geometry": "几何模型 (Geometry)" if zh else "Geometry",
            "parts": f"部件 ({cad_label})" if zh else f"Parts ({cad_label})",
            "ops": "操作 (2:1 切割体 / IBM / 混合网格)" if zh else "Operations (2:1 Cut-Cell / IBM / Hybrid)",
            "continua": "连续体 (Continua)" if zh else "Continua",
            "phys_fluid": "物理场 1 (人工压缩 + 壁面函数)" if zh else "Physics 1 (Incompressible AC + WallLaw)",
            "phys_solid": "物理场 2 (CFRP 翼面有限元)" if zh else "Physics 2 (CFRP Wing FEM)",
            "phys_wheel": "旋转车轮与轮罩 (RWBC / MRF / WM-IBM)" if zh else "Rotating Wheels & Wheelhouse",
            "phys_cooling": "散热器多孔介质与 AGS / 风扇" if zh else "Porous Radiator, AGS & Fan",
            "regions": "区域与边界 (Regions)" if zh else "Regions",
            "reg_fluid": "流体域 (入口 / 出口 / 移动地面)" if zh else "Fluid (Inlet, Outlet, MovingGround)",
            "reg_fsi": "流固接口 (Wendland C2 RBF)" if zh else "Interfaces (Wendland C2 FSI)",
            "solvers": "求解器 (AC-FR + Delta-SRD + 伴随)" if zh else "Solvers (AC-FR + Delta-SRD + Adjoint)",
            "sol_hw": "硬件盲测与并行调度 (Blind-Test + MPI)" if zh else "Blind-Test Hardware & MPI Scheduler",
            "stopping": "停止准则 (最大步数 / 残差步长)" if zh else "Stopping Criteria (Max Steps / Interval)",
            "reports": "报告 (CL*A, CD*A, 200N 车检)" if zh else "Reports (CL*A, CD*A, 200N Pad)",
            "monitors": "监视器 (连续性 / 动量 / FSI_du)" if zh else "Monitors (Continuity, Momentum, FSI_du)",
            "plots": "图表 (Plots)" if zh else "Plots",
            "plt_res": "残差曲线" if zh else "Residuals",
            "plt_mon": "监视器 / 公差敏感性排序" if zh else "Monitor / Tolerance Sensitivity Ranking",
            "scenes": "场景 (Scenes)" if zh else "Scenes",
            "sc_scalar": "3D OpenGL 标量场景" if zh else "3D OpenGL Scalar Scene",
            "design_studies": "设计研究与优化" if zh else "Design Studies",
            "ds_1": "设计研究 1 (FSI-AD 伴随优化)" if zh else "Design Study 1 (FSI-AD Optimization)",
            "ds_rep": "自动化工程报告" if zh else "Automated Engineering Report",
        }

    def rebuild(self, snapshot: dict[str, Any] | None) -> None:
        """Populate tree items and status dots from pipeline snapshot."""
        st_map = {s["stage_id"]: s["status"] for s in (snapshot or {}).get("stages", [])}
        tree_raw = (snapshot or {}).get("tree", [])
        cad_label = "CAD"
        if tree_raw and tree_raw[0].get("children"):
            cad_label = str(tree_raw[0]["children"][0].get("label", "CAD"))
        lbl = self._labels(cad_label)

        spec = (
            "root", "solve", "",
            [
                ("geometry", "import_cad", "", [
                    ("parts", "import_cad", "", []),
                    ("ops", "cutcell_mesh", "", []),
                ]),
                ("continua", "physics_fsi", "", [
                    ("phys_fluid", "physics_fsi", "", []),
                    ("phys_solid", "physics_fsi", "", []),
                    ("phys_wheel", "physics_fsi", "", []),
                    ("phys_cooling", "physics_fsi", "", []),
                ]),
                ("regions", "physics_fsi", "", [
                    ("reg_fluid", "physics_fsi", "", []),
                    ("reg_fsi", "physics_fsi", "", []),
                ]),
                ("solvers", "solve", "", [
                    ("sol_hw", "solve", "", []),
                ]),
                ("stopping", "solve", "", []),
                ("reports", "aeromap_tolerance", "", []),
                ("monitors", "solve", "", []),
                ("plots", "solve", "", [
                    ("plt_res", "solve", "residuals", []),
                    ("plt_mon", "aeromap_tolerance", "monitor", []),
                ]),
                ("scenes", "solve", "", [
                    ("sc_scalar", "solve", "scene", []),
                ]),
                ("design_studies", "fsi_ad_optimize", "", [
                    ("ds_1", "fsi_ad_optimize", "design_table", []),
                    ("ds_rep", "report", "", []),
                ]),
            ],
        )

        self.blockSignals(True)
        self.clear()
        selected_item: QTreeWidgetItem | None = None

        def _add(parent: Any, node_tup: tuple[str, str, str, list[Any]]) -> QTreeWidgetItem:
            nonlocal selected_item
            nid, sid, tab, children = node_tup
            text = lbl.get(nid, nid)
            item = QTreeWidgetItem([text])
            item.setData(0, Qt.UserRole, (nid, text, sid, tab))
            item.setIcon(0, _dot_icon(st_map.get(sid, "idle")))
            if isinstance(parent, QTreeWidget):
                parent.addTopLevelItem(item)
            else:
                parent.addChild(item)
            if nid == self._selected_node_id:
                selected_item = item
            for ch in children:
                _add(item, ch)
            return item

        _add(self, spec)
        self.expandAll()
        if selected_item is not None:
            self.setCurrentItem(selected_item)
        self.blockSignals(False)

    def _on_current_changed(self, current: QTreeWidgetItem | None, _prev: Any) -> None:
        if current is None:
            return
        data = current.data(0, Qt.UserRole)
        if not data:
            return
        nid, text, sid, tab = data
        self._selected_node_id = nid
        self.nodeSelected.emit(nid, text, sid, tab)

    def _open_context_menu(self, pos: Any) -> None:
        item = self.itemAt(pos)
        if item is None:
            return
        data = item.data(0, Qt.UserRole)
        if not data:
            return
        _nid, _text, sid, tab = data
        menu = QMenu(self)
        act_step = menu.addAction(tr(self._lang, "act_step"))
        act_init = menu.addAction(tr(self._lang, "act_init"))
        act_clear = menu.addAction(tr(self._lang, "act_clear"))
        act_all = menu.addAction(tr(self._lang, "act_run_all"))
        chosen = menu.exec(self.viewport().mapToGlobal(pos))
        if chosen == act_step:
            self.contextActionRequested.emit("run_stage", sid, tab)
        elif chosen == act_init:
            self.contextActionRequested.emit("init", sid, tab)
        elif chosen == act_clear:
            self.contextActionRequested.emit("clear", sid, tab)
        elif chosen == act_all:
            self.contextActionRequested.emit("run_all", sid, tab)
