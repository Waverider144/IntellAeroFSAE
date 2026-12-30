"""Native Qt 6 Post-Processing Studio (switchable & detachable multi-monitor panel)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .i18n import tr


class PostProcessingStudioWidget(QWidget):
    """Dedicated Post-Processing Workstation supporting Phase 1-3 + R3/R4 + GL Liutex overlay."""

    backRequested = Signal()
    detachRequested = Signal()
    runPostRequested = Signal(str)  # vd_format
    runDeltaRequested = Signal(float, float)  # variant_scale, sobolev_radius
    runCoastdownRequested = Signal(dict)
    runEnergyLtsRequested = Signal(dict)
    overlayLiutexRequested = Signal(list)  # list of [x, y, z]

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._lang = "zh"
        self._snapshot: dict[str, Any] | None = None
        self._latest_liutex_pts: list[list[float]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Header bar
        hdr = QHBoxLayout()
        self.btn_back = QPushButton(tr(self._lang, "post_back"))
        self.btn_back.clicked.connect(self.backRequested.emit)
        self.lbl_title = QLabel(tr(self._lang, "post_title"))
        self.lbl_title.setStyleSheet("font-size: 14px; font-weight: 700;")
        self.btn_detach = QPushButton("独立窗口 / Detach ↗")
        self.btn_detach.clicked.connect(self.detachRequested.emit)
        self.cmb_vd_fmt = QComboBox()
        self.cmb_vd_fmt.addItems(["all", "carmaker", "vigrade", "adams", "mat"])
        self.btn_run_all = QPushButton(tr(self._lang, "post_run_all"))
        self.btn_run_all.clicked.connect(lambda: self.runPostRequested.emit(self.cmb_vd_fmt.currentText()))
        hdr.addWidget(self.btn_back)
        hdr.addWidget(self.lbl_title)
        hdr.addStretch(1)
        hdr.addWidget(self.btn_detach)
        hdr.addWidget(QLabel("VD:"))
        hdr.addWidget(self.cmb_vd_fmt)
        hdr.addWidget(self.btn_run_all)
        root.addLayout(hdr)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_overview_tab()
        self._build_vd_tab()
        self._build_trad_tab()
        self._build_advanced_tab()
        self._build_delta_tab()
        self._build_coastdown_tab()
        self._build_energy_tab()

    def set_language(self, lang: str) -> None:
        self._lang = lang
        zh = lang == "zh"
        self.btn_back.setText(tr(lang, "post_back"))
        self.lbl_title.setText(tr(lang, "post_title"))
        self.btn_run_all.setText(tr(lang, "post_run_all"))
        self.btn_overlay_liutex.setText(tr(lang, "post_show_liutex"))
        titles = (
            ["全部总览", "车辆动力学交接", "传统 CFD 诊断", "主机厂先进分析", "A/B 改型与 Sobolev", "赛道滑行对标", "续航与 FSAE 积分"]
            if zh
            else ["Overview", "VD Bridge", "Traditional CFD", "OEM Advanced", "A/B Delta & Sobolev", "Track Coastdown", "EV Range & FSAE LTS"]
        )
        for i, t in enumerate(titles):
            self.tabs.setTabText(i, t)

    def _build_overview_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.lbl_overview = QLabel("运行后处理或下方 R3/R4 工具后在此查看摘要。")
        self.lbl_overview.setWordWrap(True)
        lay.addWidget(self.lbl_overview)
        lay.addStretch(1)
        self.tabs.addTab(w, "全部总览")

    def _build_vd_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.lbl_vd_summary = QLabel("-")
        self.lbl_vd_summary.setWordWrap(True)
        self.tbl_vd_files = QTableWidget(0, 2)
        self.tbl_vd_files.setHorizontalHeaderLabels(["Target", "File Path"])
        self.tbl_vd_files.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        lay.addWidget(self.lbl_vd_summary)
        lay.addWidget(self.tbl_vd_files, 1)
        self.tabs.addTab(w, "车辆动力学交接")

    def _build_trad_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.lbl_trad_kpis = QLabel("-")
        lay.addWidget(self.lbl_trad_kpis)
        self.yp_bars: list[tuple[QLabel, QProgressBar]] = []
        for name in ("y+ < 1 (Viscous)", "1..30 (Buffer)", "30..300 (Log-law)", ">300 (Coarse)"):
            row = QHBoxLayout()
            lbl = QLabel(name)
            lbl.setFixedWidth(150)
            bar = QProgressBar()
            bar.setRange(0, 100)
            row.addWidget(lbl)
            row.addWidget(bar, 1)
            lay.addLayout(row)
            self.yp_bars.append((lbl, bar))
        self.tbl_trad_comp = QTableWidget(0, 5)
        self.tbl_trad_comp.setHorizontalHeaderLabels(["Part", "CD*A", "Pressure", "Viscous", "CL*A"])
        self.tbl_trad_comp.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        lay.addWidget(self.tbl_trad_comp, 1)
        self.tabs.addTab(w, "传统 CFD 诊断")

    def _build_advanced_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.lbl_adv_summary = QLabel("-")
        self.lbl_adv_summary.setWordWrap(True)
        self.btn_overlay_liutex = QPushButton(tr(self._lang, "post_show_liutex"))
        self.btn_overlay_liutex.clicked.connect(
            lambda: self.overlayLiutexRequested.emit(self._latest_liutex_pts)
        )
        top.addWidget(self.lbl_adv_summary, 1)
        top.addWidget(self.btn_overlay_liutex)
        lay.addLayout(top)
        self.tbl_liutex = QTableWidget(0, 4)
        self.tbl_liutex.setHorizontalHeaderLabels(["#", "XYZ (m)", "|R| (1/s)", "Omega_R"])
        self.tbl_liutex.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        lay.addWidget(self.tbl_liutex, 1)
        self.tabs.addTab(w, "主机厂先进分析")

    def _build_delta_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.lbl_delta_err = QLabel()
        self.lbl_delta_err.setStyleSheet("color:#dc2626;font-weight:600;")
        self.lbl_delta_err.hide()
        lay.addWidget(self.lbl_delta_err)
        row = QHBoxLayout()
        self.sp_delta_scale = QDoubleSpinBox()
        self.sp_delta_scale.setRange(0.5, 1.5)
        self.sp_delta_scale.setSingleStep(0.01)
        self.sp_delta_scale.setValue(0.94)
        self.sp_sobolev = QDoubleSpinBox()
        self.sp_sobolev.setRange(0.01, 1.0)
        self.sp_sobolev.setSingleStep(0.01)
        self.sp_sobolev.setValue(0.08)
        btn = QPushButton("Run A/B Delta & Sobolev")
        btn.clicked.connect(
            lambda: self.runDeltaRequested.emit(
                float(self.sp_delta_scale.value()), float(self.sp_sobolev.value())
            )
        )
        row.addWidget(QLabel("Scale:"))
        row.addWidget(self.sp_delta_scale)
        row.addWidget(QLabel("Sobolev L_s (m):"))
        row.addWidget(self.sp_sobolev)
        row.addWidget(btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.lbl_delta_kpis = QLabel("-")
        lay.addWidget(self.lbl_delta_kpis)
        self.tbl_delta = QTableWidget(0, 5)
        self.tbl_delta.setHorizontalHeaderLabels(["Part", "dCd_p", "dCd_f", "dCd", "counts"])
        self.tbl_delta.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        lay.addWidget(self.tbl_delta, 1)
        self.tabs.addTab(w, "A/B 改型与 Sobolev")

    def _build_coastdown_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.lbl_coast_err = QLabel()
        self.lbl_coast_err.setStyleSheet("color:#dc2626;font-weight:600;")
        self.lbl_coast_err.hide()
        lay.addWidget(self.lbl_coast_err)

        row = QHBoxLayout()
        self.cmb_coast_mode = QComboBox()
        self.cmb_coast_mode.addItems(["single", "pots"])
        self.cmb_coast_mode.currentTextChanged.connect(self._on_coast_mode_changed)
        self.sp_coast_mass = QDoubleSpinBox()
        self.sp_coast_mass.setRange(50, 5000)
        self.sp_coast_mass.setValue(270.0)
        self.sp_coast_aref = QDoubleSpinBox()
        self.sp_coast_aref.setRange(0.2, 10.0)
        self.sp_coast_aref.setValue(1.10)
        btn_load = QPushButton("Open CSV...")
        btn_load.clicked.connect(self._pick_coast_csv)
        btn_sample = QPushButton("Load Sample")
        btn_sample.clicked.connect(self._fill_coast_sample)
        btn_run = QPushButton("Run Validation")
        btn_run.clicked.connect(self._emit_coastdown)
        row.addWidget(QLabel("Mode:"))
        row.addWidget(self.cmb_coast_mode)
        row.addWidget(QLabel("Mass (kg):"))
        row.addWidget(self.sp_coast_mass)
        row.addWidget(QLabel("A_ref (m²):"))
        row.addWidget(self.sp_coast_aref)
        row.addWidget(btn_load)
        row.addWidget(btn_sample)
        row.addWidget(btn_run)
        lay.addLayout(row)

        self.grp_pots = QGroupBox("Linear Pot Suspension Parameters")
        g = QGridLayout(self.grp_pots)
        self.sp_ksf = QDoubleSpinBox(); self.sp_ksf.setRange(1e3, 1e6); self.sp_ksf.setValue(65000.0)
        self.sp_ksr = QDoubleSpinBox(); self.sp_ksr.setRange(1e3, 1e6); self.sp_ksr.setValue(70000.0)
        self.sp_mrf = QDoubleSpinBox(); self.sp_mrf.setRange(0.1, 3.0); self.sp_mrf.setValue(0.95)
        self.sp_mrr = QDoubleSpinBox(); self.sp_mrr.setRange(0.1, 3.0); self.sp_mrr.setValue(0.92)
        self.sp_ms = QDoubleSpinBox(); self.sp_ms.setRange(50, 3000); self.sp_ms.setValue(220.0)
        self.sp_wb = QDoubleSpinBox(); self.sp_wb.setRange(0.5, 5.0); self.sp_wb.setValue(1.55)
        g.addWidget(QLabel("k_s_f:"), 0, 0); g.addWidget(self.sp_ksf, 0, 1)
        g.addWidget(QLabel("k_s_r:"), 0, 2); g.addWidget(self.sp_ksr, 0, 3)
        g.addWidget(QLabel("MR_f:"), 0, 4); g.addWidget(self.sp_mrf, 0, 5)
        g.addWidget(QLabel("MR_r:"), 1, 0); g.addWidget(self.sp_mrr, 1, 1)
        g.addWidget(QLabel("m_sprung:"), 1, 2); g.addWidget(self.sp_ms, 1, 3)
        g.addWidget(QLabel("wheelbase:"), 1, 4); g.addWidget(self.sp_wb, 1, 5)
        self.grp_pots.hide()
        lay.addWidget(self.grp_pots)

        self.txt_coast_csv = QPlainTextEdit()
        self.txt_coast_csv.setMaximumHeight(130)
        self._fill_coast_sample()
        lay.addWidget(self.txt_coast_csv)

        self.lbl_coast_result = QLabel("-")
        self.lbl_coast_result.setWordWrap(True)
        lay.addWidget(self.lbl_coast_result, 1)
        self.tabs.addTab(w, "赛道滑行对标")

    def _build_energy_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.cmb_cycle = QComboBox()
        self.cmb_cycle.addItems(["wltc", "cltc", "120kmh"])
        self.sp_ev_cd = QDoubleSpinBox(); self.sp_ev_cd.setDecimals(3); self.sp_ev_cd.setRange(0.1, 2.0); self.sp_ev_cd.setValue(0.255)
        self.sp_ev_pack = QDoubleSpinBox(); self.sp_ev_pack.setRange(10, 300); self.sp_ev_pack.setValue(80.0)
        self.sp_fsae_cla = QDoubleSpinBox(); self.sp_fsae_cla.setRange(0.0, 10.0); self.sp_fsae_cla.setValue(3.30)
        self.sp_fsae_cda = QDoubleSpinBox(); self.sp_fsae_cda.setRange(0.1, 5.0); self.sp_fsae_cda.setValue(1.35)
        btn = QPushButton("Evaluate Range & Points")
        btn.clicked.connect(self._emit_energy)
        row.addWidget(QLabel("Cycle:")); row.addWidget(self.cmb_cycle)
        row.addWidget(QLabel("EV Cd:")); row.addWidget(self.sp_ev_cd)
        row.addWidget(QLabel("Pack kWh:")); row.addWidget(self.sp_ev_pack)
        row.addWidget(QLabel("FSAE CL*A:")); row.addWidget(self.sp_fsae_cla)
        row.addWidget(QLabel("FSAE CD*A:")); row.addWidget(self.sp_fsae_cda)
        row.addWidget(btn)
        lay.addLayout(row)
        self.lbl_energy_kpis = QLabel("-")
        self.lbl_energy_kpis.setWordWrap(True)
        lay.addWidget(self.lbl_energy_kpis)
        self.tbl_fsae_events = QTableWidget(0, 2)
        self.tbl_fsae_events.setHorizontalHeaderLabels(["Event", "Points"])
        self.tbl_fsae_events.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        lay.addWidget(self.tbl_fsae_events, 1)
        self.tabs.addTab(w, "续航与 FSAE 积分")

    def _on_coast_mode_changed(self, mode: str) -> None:
        self.grp_pots.setVisible(mode == "pots")
        self._fill_coast_sample()

    def _fill_coast_sample(self) -> None:
        if self.cmb_coast_mode.currentText() == "pots":
            self.txt_coast_csv.setPlainText(
                "v,dx_fl,dx_fr,dx_rl,dx_rr\n12,0.0037,0.0037,0.0040,0.0040\n16,0.0051,0.0051,0.0056,0.0056\n20,0.0068,0.0068,0.0076,0.0076\n24,0.0089,0.0089,0.0100,0.0100\n28,0.0114,0.0114,0.0129,0.0129\n32,0.0143,0.0143,0.0163,0.0163"
            )
        else:
            self.txt_coast_csv.setPlainText(
                "t,v,z\n0.0,32.0,0.0\n1.0,29.9,0.0\n2.0,28.1,0.0\n3.0,26.5,0.0\n4.0,25.0,0.0\n5.0,23.7,0.0\n6.0,22.5,0.0\n7.0,21.4,0.0\n8.0,20.4,0.0\n9.0,19.5,0.0"
            )

    def _pick_coast_csv(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Select Coastdown / Linear Pot CSV", "", "CSV (*.csv);;All (*)")
        if fn:
            self.txt_coast_csv.setPlainText(Path(fn).read_text(encoding="utf-8"))

    def _emit_coastdown(self) -> None:
        self.lbl_coast_err.hide()
        mode = self.cmb_coast_mode.currentText()
        payload: dict[str, Any] = {
            "mode": mode,
            "mass_kg": float(self.sp_coast_mass.value()),
            "a_ref": float(self.sp_coast_aref.value()),
            "csv_text": self.txt_coast_csv.toPlainText(),
        }
        if mode == "pots":
            payload.update(
                {
                    "k_s_f": float(self.sp_ksf.value()),
                    "k_s_r": float(self.sp_ksr.value()),
                    "mr_f": float(self.sp_mrf.value()),
                    "mr_r": float(self.sp_mrr.value()),
                    "mass_sprung": float(self.sp_ms.value()),
                    "wheelbase": float(self.sp_wb.value()),
                }
            )
        self.runCoastdownRequested.emit(payload)

    def _emit_energy(self) -> None:
        self.runEnergyLtsRequested.emit(
            {
                "cycle": self.cmb_cycle.currentText(),
                "cd": float(self.sp_ev_cd.value()),
                "e_pack_kwh": float(self.sp_ev_pack.value()),
                "cla": float(self.sp_fsae_cla.value()),
                "cda": float(self.sp_fsae_cda.value()),
            }
        )

    def show_panel_error(self, panel: str, message: str) -> None:
        if panel == "coastdown":
            self.lbl_coast_err.setText(message)
            self.lbl_coast_err.show()
            self.lbl_coast_result.setText("-")
        elif panel == "delta":
            self.lbl_delta_err.setText(message)
            self.lbl_delta_err.show()

    def update_snapshot(self, snap: dict[str, Any]) -> None:
        self._snapshot = snap
        p = snap.get("postprocessing")
        ov_parts: list[str] = []
        if p and p.get("vd_bridge"):
            vd = p["vd_bridge"]
            self.lbl_vd_summary.setText(
                f"CLA_f={vd['CLA_f']} m² | CLA_r={vd['CLA_r']} m² | dCLA/dh_f={vd['dCLA_dhf_per_mm']} m²/mm | Cn_beta={vd['Cn_beta_per_deg']} /deg | Cy_beta={vd['Cy_beta_per_deg']} /deg"
            )
            files = list((p.get("files") or {}).items())
            self.tbl_vd_files.setRowCount(len(files))
            for i, (k, v) in enumerate(files):
                self.tbl_vd_files.setItem(i, 0, QTableWidgetItem(str(k)))
                self.tbl_vd_files.setItem(i, 1, QTableWidgetItem(str(v)))
            ov_parts.append(f"[VD Bridge] CLA_f={vd['CLA_f']}, CLA_r={vd['CLA_r']}")

        if p and p.get("trad_post"):
            tp = p["trad_post"]
            yp = tp.get("yplus_qa") or {}
            wake_cpt = tp.get("wake_cpt") or {}
            sep_frac = float(tp.get("oilflow_separation_fraction", 0.0))
            self.lbl_trad_kpis.setText(
                f"y+ mean={yp.get('area_mean', 0.0):.1f}, max={yp.get('max', 0.0):.1f} | Wake Cpt_min={wake_cpt.get('cpt_min', 0.0):.3f} | Oil-flow separation={100*sep_frac:.1f}%"
            )
            vals = [
                yp.get("pct_viscous_sublayer_lt_1", 0.0),
                yp.get("pct_buffer_1_to_30", 0.0),
                yp.get("pct_log_law_30_to_300", 0.0),
                yp.get("pct_gt_300", 0.0),
            ]
            for (_, bar), v in zip(self.yp_bars, vals):
                bar.setValue(int(round(float(v))))
            comps = list((tp.get("component_breakdown") or {}).items())
            self.tbl_trad_comp.setRowCount(len(comps))
            for i, (tag, c) in enumerate(comps):
                self.tbl_trad_comp.setItem(i, 0, QTableWidgetItem(str(tag)))
                self.tbl_trad_comp.setItem(i, 1, QTableWidgetItem(f"{c['CDA_total']:.4f}"))
                self.tbl_trad_comp.setItem(i, 2, QTableWidgetItem(f"{c['CD_pressure_A']:.4f}"))
                self.tbl_trad_comp.setItem(i, 3, QTableWidgetItem(f"{c['CD_viscous_A']:.4f}"))
                self.tbl_trad_comp.setItem(i, 4, QTableWidgetItem(f"{c['CLA_downforce']:.4f}"))
            ov_parts.append(f"[Trad CFD] y+_mean={yp.get('area_mean', 0.0):.1f}, Cpt_min={wake_cpt.get('cpt_min', 0.0):.3f}")

        if p and p.get("advanced_vortex") and p.get("wake_drag_exergy") and p.get("modal_acoustics"):
            vx, wk, ma = p["advanced_vortex"], p["wake_drag_exergy"], p["modal_acoustics"]
            self.lbl_adv_summary.setText(
                f"Liutex cores={vx['core_cells']} (peak={vx['peak_liutex_1_s']:.2f} 1/s) | Onorato D_profile={wk['D_profile_N']} N, D_induced={wk['D_induced_N']} N | Exergy={wk['total_exergy_W']} W | Curle peak={ma['curle_peak_Lw_db']} dB"
            )
            cores = vx.get("top_cores", [])[:8]
            self._latest_liutex_pts = [list(c["xyz_m"]) for c in cores]
            self.tbl_liutex.setRowCount(len(cores))
            for i, pt in enumerate(cores):
                self.tbl_liutex.setItem(i, 0, QTableWidgetItem(f"#{i+1}"))
                self.tbl_liutex.setItem(i, 1, QTableWidgetItem(str([round(x, 3) for x in pt["xyz_m"]])))
                self.tbl_liutex.setItem(i, 2, QTableWidgetItem(f"{pt['liutex_1_s']:.2f}"))
                self.tbl_liutex.setItem(i, 3, QTableWidgetItem(f"{pt['omega_r']:.3f}"))
            ov_parts.append(f"[OEM Adv] Liutex cores={vx['core_cells']}, Exergy={wk['total_exergy_W']} W")

        dr = snap.get("delta_report")
        if dr:
            self.lbl_delta_err.hide()
            self.lbl_delta_kpis.setText(
                f"Baseline Cd={dr['Cd_A']:.5f} -> Variant Cd={dr['Cd_B']:.5f} | Delta={dr['delta_counts']:+.2f} cts | Sobolev Reduction={dr['sobolev']['roughness_reduction_pct']}%"
            )
            wf = dr.get("waterfall", [])
            self.tbl_delta.setRowCount(len(wf))
            for i, r in enumerate(wf):
                self.tbl_delta.setItem(i, 0, QTableWidgetItem(str(r["part"])))
                self.tbl_delta.setItem(i, 1, QTableWidgetItem(f"{r['delta_Cd_p']:+.5f}"))
                self.tbl_delta.setItem(i, 2, QTableWidgetItem(f"{r['delta_Cd_f']:+.5f}"))
                self.tbl_delta.setItem(i, 3, QTableWidgetItem(f"{r['delta_Cd']:+.5f}"))
                self.tbl_delta.setItem(i, 4, QTableWidgetItem(f"{r['delta_counts']:+.2f}"))
            ov_parts.append(f"[Delta] dCd={dr['delta_counts']:+.2f} cts")

        cd = snap.get("coastdown")
        if cd:
            self.lbl_coast_err.hide()
            m = cd.get("metrics", {})
            self.lbl_coast_result.setText(
                f"Mode={cd['mode']} | " + " · ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items())
            )
            ov_parts.append(f"[Coastdown:{cd['mode']}] " + ", ".join(list(m.keys())[:3]))

        elts = snap.get("energy_lts")
        if elts:
            ev, fs = elts["oem_ev"], elts["fsae_lts"]
            dcla = 0.1 * float(fs["dPts_dCLA"])
            dcda = -0.1 * float(fs["dPts_dCDA"])
            self.lbl_energy_kpis.setText(
                f"{ev['cycle'].upper()} Range={ev['range_km']:.1f} km ({ev['km_per_drag_count']:.3f} km/count) | FSAE Total={fs['total_points']:.2f} pts (+0.1 CLA: {dcla:+.2f}, -0.1 CDA: {dcda:+.2f})"
            )
            evs = list((fs.get("event_points") or {}).items())
            self.tbl_fsae_events.setRowCount(len(evs))
            for i, (ek, ev_pts) in enumerate(evs):
                self.tbl_fsae_events.setItem(i, 0, QTableWidgetItem(str(ek)))
                self.tbl_fsae_events.setItem(i, 1, QTableWidgetItem(f"{float(ev_pts):.2f} pts"))
            ov_parts.append(f"[Energy LTS] {ev['cycle'].upper()}={ev['range_km']:.1f} km | FSAE={fs['total_points']:.2f} pts")

        if ov_parts:
            self.lbl_overview.setText("\n".join(ov_parts))
