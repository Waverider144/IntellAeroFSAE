"""Main Qt 6 + OpenGL 3.3 Core workstation window for IntellAero-FSAE Studio."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import numpy as np
from PySide6.QtCore import QByteArray, QSettings, Qt, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QStackedWidget,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ...config_schema import case_config
from ...workflows.pipeline import EngineeringPipeline
from ...workflows.showcase import load_showcase_case, load_showcase_catalog
from .gl_viewport import GLCFDViewport
from .i18n import tr
from .macro_recorder import MacroRecorder
from .post_studio import PostProcessingStudioWidget
from .prop_editor import PropertyEditorWidget
from .sim_tree import SimulationTreeWidget
from .theme import get_stylesheet
from .worker import PipelineWorker


class _CurvePlotWidget(QWidget):
    """Zero-dependency pure-Qt 2D curve / bar chart widget for headless-safe plotting."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._mode = "empty"
        self._title = ""
        self._series: list[tuple[str, QColor, list[float]]] = []
        self._bars: list[tuple[str, float]] = []
        self._log_y = False
        self._dark = False
        self._empty_text = "No plot data yet."

    def set_dark(self, dark: bool) -> None:
        self._dark = dark
        self.update()

    def set_empty(self, msg: str) -> None:
        self._mode = "empty"
        self._empty_text = msg
        self.update()

    def set_lines(
        self, title: str, series: list[tuple[str, QColor, list[float]]], *, log_y: bool = False
    ) -> None:
        self._mode = "line"
        self._title = title
        self._series = series
        self._log_y = log_y
        self.update()

    def set_bars(self, title: str, bars: list[tuple[str, float]]) -> None:
        self._mode = "bar"
        self._title = title
        self._bars = bars
        self.update()

    def paintEvent(self, _event: Any) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        bg = QColor("#131720") if self._dark else QColor("#ffffff")
        fg = QColor("#e2e8f0") if self._dark else QColor("#0f172a")
        sub = QColor("#94a3b8") if self._dark else QColor("#475569")
        grid = QColor("#2a3242") if self._dark else QColor("#e2e8f0")
        p.fillRect(0, 0, w, h, bg)

        if self._mode == "empty":
            p.setPen(sub)
            p.drawText(24, 48, self._empty_text)
            p.end()
            return

        pL, pR, pT, pB = 64, 150, 36, 40
        iW, iH = max(w - pL - pR, 40), max(h - pT - pB, 40)
        p.setPen(fg)
        p.drawText(pL, 22, self._title)
        p.setPen(QPen(sub, 1))
        p.drawRect(pL, pT, iW, iH)

        if self._mode == "bar" and self._bars:
            max_v = max(1e-6, *(abs(v) for _, v in self._bars))
            gw = iW / len(self._bars)
            bw = max(12.0, gw * 0.55)
            for idx, (lbl, v) in enumerate(self._bars):
                bh = (abs(v) / max_v) * iH
                gx = pL + idx * gw + (gw - bw) * 0.5
                gy = pT + iH - bh
                p.fillRect(int(gx), int(gy), int(bw), max(2, int(bh)), QColor("#3b82f6"))
                p.setPen(sub)
                short = lbl[:12] + "…" if len(lbl) > 12 else lbl
                p.drawText(int(pL + idx * gw), pT + iH + 16, int(gw), 16, Qt.AlignCenter, short)
            p.drawText(4, pT + 10, f"{max_v:.3g}")
            p.drawText(4, pT + iH, "0")
            p.end()
            return

        if self._mode == "line" and self._series:
            all_vals = [v for _, _, vs in self._series for v in vs]
            if not all_vals:
                p.end()
                return
            if self._log_y:
                pos = [v for v in all_vals if v > 0]
                min_exp = max(-16, min(-6, int(np.floor(np.log10(min(pos)))) - 1)) if pos else -6
                span_e = max(6, -min_exp)
                for e in range(min_exp, 1, 2 if span_e > 10 else 1):
                    y = pT + ((0 - e) / span_e) * iH
                    p.setPen(QPen(grid, 1, Qt.DashLine))
                    p.drawLine(pL, int(y), pL + iW, int(y))
                    p.setPen(sub)
                    p.drawText(6, int(y + 4), f"1e{e}")
                for idx, (name, col, vs) in enumerate(self._series):
                    p.setPen(QPen(col, 2))
                    pts = []
                    for i, v in enumerate(vs):
                        x = pL + (iW * 0.5 if len(vs) == 1 else (i / (len(vs) - 1)) * iW)
                        lv = max(min_exp, min(0.0, float(np.log10(max(v, 10.0**min_exp)))))
                        y = pT + ((0 - lv) / span_e) * iH
                        pts.append((x, y))
                    for a, b in zip(pts, pts[1:]):
                        p.drawLine(int(a[0]), int(a[1]), int(b[0]), int(b[1]))
                    p.drawText(pL + iW + 12, pT + 18 + idx * 18, name)
            else:
                lo, hi = min(all_vals), max(all_vals)
                if abs(hi - lo) < 1e-12:
                    lo -= 0.1
                    hi += 0.1
                p.setPen(sub)
                p.drawText(6, pT + 10, f"{hi:.4g}")
                p.drawText(6, pT + iH, f"{lo:.4g}")
                for idx, (name, col, vs) in enumerate(self._series):
                    p.setPen(QPen(col, 2))
                    pts = []
                    for i, v in enumerate(vs):
                        x = pL + (iW * 0.5 if len(vs) == 1 else (i / (len(vs) - 1)) * iW)
                        y = pT + iH - ((v - lo) / (hi - lo)) * iH
                        pts.append((x, y))
                    for a, b in zip(pts, pts[1:]):
                        p.drawLine(int(a[0]), int(a[1]), int(b[0]), int(b[1]))
                    p.drawText(pL + iW + 12, pT + 18 + idx * 18, name)
        p.end()


class StudioMainWindow(QMainWindow):
    """STAR-CCM+-style Qt 6 + OpenGL 3.3 Core workstation shell."""

    operationCompleted = Signal(str, dict)
    operationFailed = Signal(str, str)

    def __init__(
        self,
        preset_path: str | Path = "presets/fsae_pipeline.yaml",
        *,
        backend: str = "native_cpu",
        output_dir: str | Path = "build/studio_qt",
        cad_path: str | Path | None = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("IntellAeroStudioMainWindow")
        self.preset_path = str(preset_path)
        self.backend = backend
        self.output_dir = Path(output_dir)
        cfg = case_config(self.preset_path, "adjoint")
        self.pipeline = EngineeringPipeline(
            cfg,
            backend=backend,
            output_dir=self.output_dir,
            cad_path=cad_path,
        )
        self.macro = MacroRecorder(preset_path=self.preset_path, backend=backend)
        self._lang = "zh"
        self._dark = False
        self._active_case_id = "live_pipeline"
        self._active_tutorial: dict[str, Any] | None = None
        self._worker: PipelineWorker | None = None
        self._detached_post_win: QMainWindow | None = None
        self._snapshot = self.pipeline.snapshot()
        self._default_state: QByteArray | None = None

        self.resize(1440, 900)
        self._build_ui()
        self._build_menus_and_toolbar()
        self._default_state = self.saveState()
        self._restore_layout_settings()
        self._apply_theme()
        self._apply_language()
        self.refresh_all(self._snapshot)

    def _build_ui(self) -> None:
        # Central stack: index 0 = Solver workspace, index 1 = Post-Processing Studio
        self.central_stack = QStackedWidget()
        self.setCentralWidget(self.central_stack)

        solver_page = QWidget()
        s_lay = QVBoxLayout(solver_page)
        s_lay.setContentsMargins(0, 0, 0, 0)
        s_lay.setSpacing(2)

        # 3D scene controls bar
        sc_bar = QHBoxLayout()
        sc_bar.setContentsMargins(4, 2, 4, 2)
        self.cmb_case = QComboBox()
        self.cmb_case.currentIndexChanged.connect(self._on_case_combo_changed)
        self.cmb_field = QComboBox()
        self.cmb_field.currentTextChanged.connect(self._on_field_changed)
        self.btn_wire = QPushButton(tr(self._lang, "btn_wireframe"))
        self.btn_wire.setCheckable(True)
        self.btn_wire.toggled.connect(self._toggle_wireframe)
        self.btn_clip = QPushButton(tr(self._lang, "btn_clip"))
        self.btn_clip.setCheckable(True)
        self.btn_clip.toggled.connect(self._update_clip_plane)
        self.cmb_clip_axis = QComboBox()
        self.cmb_clip_axis.addItems(["X", "Y", "Z"])
        self.cmb_clip_axis.currentIndexChanged.connect(self._update_clip_plane)
        self.sld_clip = QSlider(Qt.Horizontal)
        self.sld_clip.setRange(0, 100)
        self.sld_clip.setValue(50)
        self.sld_clip.setFixedWidth(100)
        self.sld_clip.valueChanged.connect(self._update_clip_plane)

        sc_bar.addWidget(self.cmb_case)
        sc_bar.addWidget(QLabel("Field:"))
        sc_bar.addWidget(self.cmb_field)
        for cam in ("iso", "x", "y", "z"):
            b = QPushButton(cam.upper() if cam != "iso" else "Iso")
            b.clicked.connect(lambda _=False, m=cam: self.gl_viewport.set_camera_preset(m))
            sc_bar.addWidget(b)
        sc_bar.addWidget(self.btn_wire)
        sc_bar.addWidget(self.btn_clip)
        sc_bar.addWidget(self.cmb_clip_axis)
        sc_bar.addWidget(self.sld_clip)
        sc_bar.addStretch(1)
        s_lay.addLayout(sc_bar)

        self.ws_tabs = QTabWidget()
        self.gl_viewport = GLCFDViewport()
        self.gl_viewport.partPicked.connect(self._on_part_picked)
        self.ws_tabs.addTab(self.gl_viewport, tr(self._lang, "tab_scene"))

        self.plot_residuals = _CurvePlotWidget()
        self.ws_tabs.addTab(self.plot_residuals, tr(self._lang, "tab_residuals"))

        self.plot_monitor = _CurvePlotWidget()
        self.ws_tabs.addTab(self.plot_monitor, tr(self._lang, "tab_monitor"))

        self.tbl_design = QTableWidget(0, 4)
        self.tbl_design.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.ws_tabs.addTab(self.tbl_design, tr(self._lang, "tab_design_table"))

        self.plot_dynamic = _CurvePlotWidget()
        self.ws_tabs.addTab(self.plot_dynamic, tr(self._lang, "tab_dynamic"))

        s_lay.addWidget(self.ws_tabs, 1)
        self.central_stack.addWidget(solver_page)

        self.post_studio = PostProcessingStudioWidget()
        self.post_studio.backRequested.connect(lambda: self.central_stack.setCurrentIndex(0))
        self.post_studio.detachRequested.connect(self.detach_post_studio)
        self.post_studio.runPostRequested.connect(self.run_postprocessing)
        self.post_studio.runDeltaRequested.connect(self.run_delta)
        self.post_studio.runCoastdownRequested.connect(self.run_coastdown)
        self.post_studio.runEnergyLtsRequested.connect(self.run_energy_lts)
        self.post_studio.overlayLiutexRequested.connect(self._overlay_liutex)
        self.central_stack.addWidget(self.post_studio)

        # Dock 1: Simulation Tree (Left top)
        self.dock_tree = QDockWidget(tr(self._lang, "dock_tree"), self)
        self.dock_tree.setObjectName("dock_sim_tree")
        tree_box = QWidget()
        t_lay = QVBoxLayout(tree_box)
        t_lay.setContentsMargins(2, 2, 2, 2)
        self.txt_filter = QLineEdit()
        self.txt_filter.setPlaceholderText("Filter tree...")
        self.txt_filter.textChanged.connect(self._filter_tree)
        self.sim_tree = SimulationTreeWidget()
        self.sim_tree.nodeSelected.connect(self._on_tree_node_selected)
        self.sim_tree.contextActionRequested.connect(self._on_tree_context_action)
        t_lay.addWidget(self.txt_filter)
        t_lay.addWidget(self.sim_tree, 1)
        self.dock_tree.setWidget(tree_box)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock_tree)

        # Dock 2: Properties Editor (Left bottom)
        self.dock_props = QDockWidget(tr(self._lang, "dock_props"), self)
        self.dock_props.setObjectName("dock_properties")
        self.prop_editor = PropertyEditorWidget()
        self.prop_editor.paramChanged.connect(self._on_param_edited)
        self.dock_props.setWidget(self.prop_editor)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock_props)
        self.splitDockWidget(self.dock_tree, self.dock_props, Qt.Vertical)

        # Dock 3: Output Console (Bottom-Right only; left Worktree owns BottomLeftCorner)
        self.dock_console = QDockWidget(tr(self._lang, "dock_console"), self)
        self.dock_console.setObjectName("dock_output_console")
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.dock_console.setWidget(self.console)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.dock_console)
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)
        self.resizeDocks([self.dock_console], [175], Qt.Vertical)

        # Status Bar
        sb = QStatusBar()
        self.lbl_backend = QLabel(f"Backend: {self.backend}")
        self.lbl_hw = QLabel("Scheduler: Blind-Test")
        self.lbl_status = QLabel(tr(self._lang, "status_ready"))
        sb.addWidget(self.lbl_backend)
        sb.addWidget(self.lbl_hw)
        sb.addPermanentWidget(self.lbl_status)
        self.setStatusBar(sb)

    def _build_menus_and_toolbar(self) -> None:
        mb = self.menuBar()
        self.m_file = mb.addMenu(tr(self._lang, "menu_file"))
        self.m_edit = mb.addMenu(tr(self._lang, "menu_edit"))
        self.m_view = mb.addMenu(tr(self._lang, "menu_view"))
        self.m_sol = mb.addMenu(tr(self._lang, "menu_solution"))
        self.m_tut = mb.addMenu(tr(self._lang, "menu_tutorials"))
        self.m_help = mb.addMenu(tr(self._lang, "menu_help"))

        self.act_new = QAction(tr(self._lang, "act_new"), self, triggered=lambda: self.select_case("live_pipeline"))
        self.act_import = QAction(tr(self._lang, "act_import"), self, triggered=self.prompt_import_cad)
        self.act_macro = QAction(tr(self._lang, "act_export_macro"), self, triggered=self.export_macro)
        self.act_report = QAction(tr(self._lang, "act_report"), self, triggered=lambda: self.run_stage("report"))
        self.act_reset = QAction(tr(self._lang, "act_reset"), self, triggered=self.reset_pipeline)
        self.m_file.addActions([self.act_new, self.act_import, self.act_macro, self.act_report])
        self.m_file.addSeparator()
        self.m_file.addAction(self.act_reset)

        self.m_edit.addAction("Expand All", self.sim_tree.expandAll)
        self.m_edit.addAction("Collapse All", self.sim_tree.collapseAll)

        self.m_view.addAction(self.dock_tree.toggleViewAction())
        self.m_view.addAction(self.dock_props.toggleViewAction())
        self.m_view.addAction(self.dock_console.toggleViewAction())
        self.m_view.addSeparator()
        self.act_theme = QAction(tr(self._lang, "act_theme"), self, triggered=self.toggle_theme)
        self.act_lang = QAction(tr(self._lang, "act_lang"), self, triggered=self.toggle_language)
        self.act_reset_layout = QAction(tr(self._lang, "act_reset_layout"), self, triggered=self.reset_dock_layout)
        self.m_view.addActions([self.act_theme, self.act_lang, self.act_reset_layout])

        self.act_clear = QAction(tr(self._lang, "act_clear"), self, triggered=self.clear_solution)
        self.act_init = QAction(tr(self._lang, "act_init"), self, triggered=self.init_solution)
        self.act_run = QAction(tr(self._lang, "act_run_all"), self, triggered=self.run_all)
        self.act_dyn = QAction(tr(self._lang, "act_dyn"), self, triggered=self.run_dynamic)
        self.act_post = QAction(tr(self._lang, "act_post_page"), self, triggered=lambda: self.central_stack.setCurrentIndex(1))
        self.act_detach = QAction(tr(self._lang, "act_detach_post"), self, triggered=self.detach_post_studio)
        self.m_sol.addActions([self.act_clear, self.act_init, self.act_run, self.act_dyn])
        self.m_sol.addSeparator()
        self.m_sol.addActions([self.act_post, self.act_detach])

        self._populate_tutorials()
        self.m_help.addAction("About IntellAero-FSAE Studio", lambda: QMessageBox.information(
            self, "IntellAero-FSAE Studio", "Qt 6 + OpenGL 3.3 Core CFD/FSI-AD Workstation"
        ))

        tb = QToolBar("Main Toolbar")
        tb.setObjectName("main_toolbar")
        self.addToolBar(tb)
        self.btn_tb_clear = QPushButton(tr(self._lang, "btn_clear"))
        self.btn_tb_clear.clicked.connect(self.clear_solution)
        self.btn_tb_init = QPushButton(tr(self._lang, "btn_init"))
        self.btn_tb_init.clicked.connect(self.init_solution)
        self.btn_tb_run = QPushButton(tr(self._lang, "btn_run"))
        self.btn_tb_run.clicked.connect(self.run_all)
        self.btn_tb_dyn = QPushButton(tr(self._lang, "btn_dynamic"))
        self.btn_tb_dyn.clicked.connect(self.run_dynamic)
        self.btn_tb_post = QPushButton(tr(self._lang, "btn_post_studio"))
        self.btn_tb_post.clicked.connect(lambda: self.central_stack.setCurrentIndex(1))
        self.btn_tb_lang = QPushButton("EN / 中文")
        self.btn_tb_lang.clicked.connect(self.toggle_language)
        self.btn_tb_theme = QPushButton("Theme")
        self.btn_tb_theme.clicked.connect(self.toggle_theme)
        for w in (
            self.btn_tb_clear, self.btn_tb_init, self.btn_tb_run,
            self.btn_tb_dyn, self.btn_tb_post, self.btn_tb_lang, self.btn_tb_theme
        ):
            tb.addWidget(w)

    def _populate_tutorials(self) -> None:
        self.tutorials = load_showcase_catalog(include_ci=False)
        self.m_tut.clear()
        self.cmb_case.blockSignals(True)
        self.cmb_case.clear()
        self.cmb_case.addItem("fsae_pipeline (Live Blank)", "live_pipeline")
        for c in self.tutorials:
            self.cmb_case.addItem(c["title"], c["id"])
            self.m_tut.addAction(c["title"], lambda _=False, cid=c["id"]: self.select_case(cid))
        self.cmb_case.setCurrentIndex(0)
        self.cmb_case.blockSignals(False)

    # ------------------------------------------------------------------
    # State Sync & Rendering
    # ------------------------------------------------------------------

    def refresh_all(self, snapshot: dict[str, Any]) -> None:
        self._snapshot = snapshot
        self.sim_tree.rebuild(snapshot)
        self.prop_editor.update_snapshot(snapshot)
        self.post_studio.update_snapshot(snapshot)

        logs = snapshot.get("logs") or []
        self.console.setPlainText("\n".join(str(x.get("message", "")) for x in logs))
        bh = snapshot.get("blind_hardware") or {}
        bw = f"{bh.get('gpu_triad_gb_s', 0)} GB/s GPU" if float(bh.get("gpu_triad_gb_s", 0) or 0) > 0 else f"{bh.get('cpu_triad_gb_s', 0)} GB/s CPU"
        self.lbl_hw.setText(f"{bh.get('scheduler_source', 'blind_test')}: {bh.get('device', 'CPU')} · {bw}")

        self._refresh_workspace_views()

    def _refresh_workspace_views(self) -> None:
        mesh = self._snapshot.get("mesh") if self._active_case_id == "live_pipeline" else (self._active_tutorial or {}).get("mesh")
        caption = "fsae_pipeline" if self._active_case_id == "live_pipeline" else (self._active_tutorial or {}).get("title", "")
        fields = list((mesh or {}).get("fields", {"Cp": []}).keys())
        self.cmb_field.blockSignals(True)
        cur = self.cmb_field.currentText()
        self.cmb_field.clear()
        self.cmb_field.addItems(fields)
        if cur in fields:
            self.cmb_field.setCurrentText(cur)
        self.cmb_field.blockSignals(False)
        self.gl_viewport.set_mesh_payload(mesh, field_name=self.cmb_field.currentText() or None, caption=caption)

        # Residuals
        hist = self._snapshot.get("residual_history") or []
        if hist:
            series_list = []
            for label, color_hex, key in (
                ("Continuity", "#3b82f6", "continuity"),
                ("X-Mom", "#ef4444", "x_mom"),
                ("Y-Mom", "#22c55e", "y_mom"),
                ("Z-Mom", "#f59e0b", "z_mom"),
            ):
                vals = [float(r[key]) for r in hist if r.get(key) is not None]
                if vals:
                    series_list.append((label, QColor(color_hex), vals))
            self.plot_residuals.set_lines("Residuals (Live Solver)", series_list, log_y=True)
        else:
            self.plot_residuals.set_empty("Run solver to populate live residual curves.")

        # Monitor / Tolerance Ranking
        tol = self._snapshot.get("tolerance")
        opt = self._snapshot.get("optimization")
        if self._active_case_id != "live_pipeline" and self._active_tutorial:
            plt_spec = self._active_tutorial.get("plot", {})
            if plt_spec.get("kind") == "bar":
                vals = plt_spec.get("series", [{}])[0].get("values", [])
                self.plot_monitor.set_bars(plt_spec.get("title", ""), list(zip(plt_spec.get("labels", []), vals)))
            elif plt_spec.get("series"):
                vals = plt_spec["series"][0].get("values", [])
                self.plot_monitor.set_lines(plt_spec.get("title", ""), [("Objective", QColor("#3b82f6"), [float(v) for v in vals])])
        elif tol and tol.get("tornado"):
            self.plot_monitor.set_bars(
                "公差敏感性排序 (1-sigma %)" if self._lang == "zh" else "Tolerance Sensitivity Ranking (1-sigma %)",
                [(r["name"], float(r["cla_1sigma_pct"])) for r in tol["tornado"]],
            )
        elif opt and opt.get("history"):
            self.plot_monitor.set_lines(
                "Optimization Objective (CL*A)",
                [("CL*A", QColor("#3b82f6"), [float(h["objective"]) for h in opt["history"]])],
            )
        else:
            self.plot_monitor.set_empty("Run solver/tolerance/optimization to view monitors.")

        # Design Table
        dt = self._snapshot.get("design_table") or []
        self.tbl_design.setRowCount(len(dt))
        self.tbl_design.setHorizontalHeaderLabels(["#", "Status", "Objective (CL*A)", "Feasible"])
        for i, r in enumerate(dt):
            self.tbl_design.setItem(i, 0, QTableWidgetItem(str(r["design"])))
            self.tbl_design.setItem(i, 1, QTableWidgetItem(str(r["status"])))
            self.tbl_design.setItem(i, 2, QTableWidgetItem(f"{r['objective']:.5f}"))
            self.tbl_design.setItem(i, 3, QTableWidgetItem(str(r["feasible"])))

        # Dynamic plot
        dyn = self._snapshot.get("dynamic")
        if dyn and dyn.get("maneuvers"):
            bk = dyn["maneuvers"].get("braking_dive") or next(iter(dyn["maneuvers"].values()))
            s = bk.get("series") or []
            if s:
                self.plot_dynamic.set_lines(
                    bk.get("name", "Dynamic"),
                    [
                        ("h_f (mm)", QColor("#3b82f6"), [float(r["h_f_mm"]) for r in s]),
                        ("CLA (m^2)", QColor("#ef4444"), [float(r["CLA"]) for r in s]),
                    ],
                )
        else:
            self.plot_dynamic.set_empty("Run Dynamic Maneuvers to view 7-DOF response.")

    # ------------------------------------------------------------------
    # Actions & Async Worker Dispatch
    # ------------------------------------------------------------------

    def _run_async(self, op_name: str, fn: Any) -> None:
        if self._is_busy():
            self.lbl_status.setText("Busy: waiting for active task to finish")
            return
        self._job_seq = getattr(self, "_job_seq", 0) + 1
        job_id = self._job_seq
        self._cancel_event = threading.Event()
        self.lbl_status.setText(f"Running {op_name}...")
        worker = PipelineWorker(op_name, fn, self)
        self._worker = worker
        worker.completed.connect(lambda op, snap, jid=job_id: self._on_worker_done(op, snap, jid))
        worker.failed.connect(lambda op, err, jid=job_id: self._on_worker_failed(op, err, jid))
        worker.finished.connect(lambda w=worker: self._on_worker_finished(w))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_worker_finished(self, worker: PipelineWorker) -> None:
        if self._worker is worker:
            self._worker = None

    def _is_busy(self) -> bool:
        w = self._worker
        if w is None:
            return False
        try:
            return bool(w.isRunning())
        except RuntimeError:
            self._worker = None
            return False

    def _on_worker_done(self, op_name: str, snap: dict[str, Any], job_id: int | None = None) -> None:
        if job_id is not None and job_id != getattr(self, "_job_seq", job_id):
            return
        self._active_case_id = "live_pipeline"
        self.cmb_case.blockSignals(True)
        self.cmb_case.setCurrentIndex(0)
        self.cmb_case.blockSignals(False)
        self.refresh_all(snap)
        self.lbl_status.setText(f"Done: {op_name}")
        self.operationCompleted.emit(op_name, snap)

    def _on_worker_failed(self, op_name: str, err: str, job_id: int | None = None) -> None:
        if job_id is not None and job_id != getattr(self, "_job_seq", job_id):
            return
        self.lbl_status.setText(f"Error ({op_name}): {err}")
        self.console.appendPlainText(f"[ERROR] {op_name}: {err}")
        if op_name in ("coastdown", "delta"):
            self.post_studio.show_panel_error(op_name, err)
        self.operationFailed.emit(op_name, err)

    def select_case(self, case_id: str) -> None:
        self._active_case_id = case_id
        idx = self.cmb_case.findData(case_id)
        if idx >= 0:
            self.cmb_case.blockSignals(True)
            self.cmb_case.setCurrentIndex(idx)
            self.cmb_case.blockSignals(False)
        if case_id == "live_pipeline":
            self._active_tutorial = None
        else:
            self._active_tutorial = load_showcase_case(case_id)
        self._refresh_workspace_views()

    def _on_case_combo_changed(self, idx: int) -> None:
        cid = self.cmb_case.itemData(idx)
        if cid:
            self.select_case(str(cid))

    def _on_field_changed(self, field_name: str) -> None:
        if field_name:
            self.gl_viewport.set_scalar_field(field_name)

    def _toggle_wireframe(self, checked: bool) -> None:
        self.gl_viewport.wireframe = checked
        self.gl_viewport.update()

    def _update_clip_plane(self, *_args: Any) -> None:
        self.gl_viewport.set_clip_plane(
            self.btn_clip.isChecked(),
            self.cmb_clip_axis.currentIndex(),
            self.sld_clip.value() / 100.0,
        )

    def _on_part_picked(self, tag: str) -> None:
        self.lbl_status.setText(f"Picked: {tag}")

    def _on_tree_node_selected(self, node_id: str, label: str, stage_id: str, tab: str) -> None:
        self.dock_props.setWindowTitle(f"{label.split('(')[0].strip()} - {tr(self._lang, 'dock_props')}")
        self.prop_editor.set_context(node_id, label, stage_id)
        tab_map = {"scene": 0, "residuals": 1, "monitor": 2, "design_table": 3, "dynamic": 4}
        if tab in tab_map:
            self.ws_tabs.setCurrentIndex(tab_map[tab])

    def _on_tree_context_action(self, action: str, stage_id: str, _tab: str) -> None:
        if action == "run_stage":
            self.run_stage(stage_id)
        elif action == "init":
            self.init_solution()
        elif action == "clear":
            self.clear_solution()
        elif action == "run_all":
            self.run_all()

    def _filter_tree(self, query: str) -> None:
        q = query.strip().lower()
        def _walk(item: Any) -> bool:
            hit = not q or q in item.text(0).lower()
            child_hit = False
            for i in range(item.childCount()):
                if _walk(item.child(i)):
                    child_hit = True
            vis = hit or child_hit
            item.setHidden(not vis)
            return vis
        for i in range(self.sim_tree.topLevelItemCount()):
            _walk(self.sim_tree.topLevelItem(i))

    def _on_param_edited(self, stage_id: str, key: str, value: Any) -> None:
        if self._is_busy():
            self.prop_editor.show_error_and_revert("Cannot edit parameters while solver task is running")
            return
        try:
            self.prop_editor.clear_error()
            snap = self.pipeline.update_param(stage_id, key, value)
            self.macro.record_param(stage_id, key, value)
            self.refresh_all(snap)
        except Exception as exc:  # noqa: BLE001
            self.prop_editor.show_error_and_revert(str(exc))
            self.lbl_status.setText(f"Error: {exc}")

    def prompt_import_cad(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(
            self, "Import External CAD", "", "CAD (*.CATPart *.cgr *.stl *.obj);;All (*)"
        )
        if fn:
            self.macro.record_cad_import(fn)
            self._run_async("import_cad", lambda: self.pipeline.load_cad(fn))

    def clear_solution(self) -> None:
        if self._is_busy():
            self.lbl_status.setText("Cannot clear solution while solver task is running")
            return
        self.macro.record_clear()
        self.refresh_all(self.pipeline.clear_solution())

    def reset_pipeline(self) -> None:
        if self._is_busy():
            self.lbl_status.setText("Cannot reset pipeline while solver task is running")
            return
        old_fr = getattr(self.pipeline, "_fr_solver", None)
        if old_fr is not None and hasattr(old_fr, "close"):
            old_fr.close()
        cfg = case_config(self.preset_path, "adjoint")
        self.pipeline = EngineeringPipeline(cfg, backend=self.backend, output_dir=self.output_dir)
        self.refresh_all(self.pipeline.snapshot())

    def init_solution(self) -> None:
        self.macro.record_init()
        self._run_async("init", self.pipeline.initialize_solution)

    def run_stage(self, stage_id: str) -> None:
        self.macro.record_run(stage_id, stage_id)
        self._run_async(stage_id, lambda: self.pipeline.run(from_stage=stage_id, to_stage=stage_id))

    def run_all(self) -> None:
        self.macro.record_run()
        self._run_async("run_all", self.pipeline.run)

    def run_dynamic(self) -> None:
        self.macro.record_dynamic("all")
        self.ws_tabs.setCurrentIndex(4)
        self._run_async("dynamic", lambda: self.pipeline.run_dynamic("all"))

    def run_postprocessing(self, vd_format: str = "all") -> None:
        self.macro.record_post(vd_format)
        self._run_async("post", lambda: self.pipeline.run_postprocessing(post_mode="all", vd_format=vd_format))

    def run_delta(self, scale: float, rad: float) -> None:
        self._run_async("delta", lambda: self.pipeline.run_delta_analysis(variant_scale=scale, sobolev_radius=rad))

    def run_coastdown(self, payload: dict[str, Any]) -> None:
        self._run_async("coastdown", lambda: self.pipeline.run_coastdown_validation(payload))

    def run_energy_lts(self, payload: dict[str, Any]) -> None:
        self._run_async("energy_lts", lambda: self.pipeline.run_energy_lts(payload))

    def _overlay_liutex(self, pts: list[list[float]]) -> None:
        self.gl_viewport.set_overlay_points(pts)
        self.central_stack.setCurrentIndex(0)
        self.ws_tabs.setCurrentIndex(0)

    def detach_post_studio(self) -> None:
        """Pop PostProcessingStudioWidget into an independent window for secondary monitors."""
        if self._detached_post_win is None:
            win = QMainWindow()
            win.setWindowTitle(tr(self._lang, "post_title"))
            win.resize(1100, 760)
            self._detached_post_win = win
        self.central_stack.removeWidget(self.post_studio)
        self._detached_post_win.setCentralWidget(self.post_studio)
        self._detached_post_win.show()

    def export_macro(self) -> None:
        fn, _ = QFileDialog.getSaveFileName(self, "Export Macro", "macro_run.py", "Python (*.py)")
        if fn:
            Path(fn).write_text(self.macro.to_python_script(), encoding="utf-8")
            self.lbl_status.setText(f"Saved macro: {fn}")

    def toggle_theme(self) -> None:
        self._dark = not self._dark
        self._apply_theme()

    def _apply_theme(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(get_stylesheet(self._dark))
        self.gl_viewport.dark_bg = self._dark
        self.gl_viewport.update()
        self.plot_residuals.set_dark(self._dark)
        self.plot_monitor.set_dark(self._dark)
        self.plot_dynamic.set_dark(self._dark)

    def toggle_language(self) -> None:
        self._lang = "en" if self._lang == "zh" else "zh"
        self._apply_language()
        self.refresh_all(self._snapshot)

    def _apply_language(self) -> None:
        self.setWindowTitle(tr(self._lang, "app_title"))
        self.sim_tree.set_language(self._lang)
        self.prop_editor.set_language(self._lang)
        self.post_studio.set_language(self._lang)
        self.dock_tree.setWindowTitle(tr(self._lang, "dock_tree"))
        self.dock_props.setWindowTitle(tr(self._lang, "dock_props"))
        self.dock_console.setWindowTitle(tr(self._lang, "dock_console"))
        self.gl_viewport.empty_message = tr(self._lang, "empty_gl")
        self.ws_tabs.setTabText(0, tr(self._lang, "tab_scene"))
        self.ws_tabs.setTabText(1, tr(self._lang, "tab_residuals"))
        self.ws_tabs.setTabText(2, tr(self._lang, "tab_monitor"))
        self.ws_tabs.setTabText(3, tr(self._lang, "tab_design_table"))
        self.ws_tabs.setTabText(4, tr(self._lang, "tab_dynamic"))
        self.btn_tb_clear.setText(tr(self._lang, "btn_clear"))
        self.btn_tb_init.setText(tr(self._lang, "btn_init"))
        self.btn_tb_run.setText(tr(self._lang, "btn_run"))
        self.btn_tb_dyn.setText(tr(self._lang, "btn_dynamic"))
        self.btn_tb_post.setText(tr(self._lang, "btn_post_studio"))
        self.btn_wire.setText(tr(self._lang, "btn_wireframe"))
        self.btn_clip.setText(tr(self._lang, "btn_clip"))

    def reset_dock_layout(self) -> None:
        if self._default_state is not None:
            self.restoreState(self._default_state)

    def _settings(self) -> QSettings:
        return QSettings("IntellAero", "IntellAeroFSAEStudio")

    def _restore_layout_settings(self) -> None:
        s = self._settings()
        geom = s.value("geometry")
        st = s.value("windowState_v2")
        if isinstance(geom, QByteArray) and not geom.isEmpty():
            self.restoreGeometry(geom)
        if isinstance(st, QByteArray) and not st.isEmpty():
            self.restoreState(st)
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        s = self._settings()
        s.setValue("geometry", self.saveGeometry())
        s.setValue("windowState_v2", self.saveState())
        cancel_ev = getattr(self, "_cancel_event", None)
        if cancel_ev is not None:
            cancel_ev.set()
        w = self._worker
        if w is not None:
            try:
                if w.isRunning():
                    w.wait(5000)
            except RuntimeError:
                pass
            self._worker = None
        old_fr = getattr(self.pipeline, "_fr_solver", None)
        if old_fr is not None and hasattr(old_fr, "close"):
            old_fr.close()
        self.gl_viewport.cleanup_gl()
        if self._detached_post_win is not None:
            self._detached_post_win.close()
        super().closeEvent(event)
