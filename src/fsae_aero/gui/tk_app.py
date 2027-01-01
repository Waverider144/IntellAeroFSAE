"""Pure-Python native desktop workstation powered by tkinter (zero browser/Qt)."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, ttk
from typing import Any

import numpy as np

from .server import StudioAppState
from ..workflows.showcase import load_showcase_case, load_showcase_catalog

PALETTE = {
    "bg": "#e2e5ea",
    "panel": "#ffffff",
    "elev": "#eef0f3",
    "input": "#ffffff",
    "border": "#c5cbd3",
    "text": "#1e293b",
    "sec": "#475569",
    "accent": "#2563eb",
    "ok": "#16a34a",
    "warn": "#d97706",
    "err": "#dc2626",
    "cyan": "#0284c7",
}

DARK_PALETTE = {
    "bg": "#1b2029",
    "panel": "#131720",
    "elev": "#232936",
    "input": "#1f2633",
    "border": "#323c4e",
    "text": "#e2e8f0",
    "sec": "#94a3b8",
    "accent": "#3b82f6",
    "ok": "#22c55e",
    "warn": "#f59e0b",
    "err": "#ef4444",
    "cyan": "#38bdf8",
}

SHORT_LABELS = {
    "import_cad": "1. CAD",
    "cutcell_mesh": "2. Cut-Cell",
    "physics_fsi": "3. Physics",
    "solve": "4. Solve",
    "aeromap_tolerance": "5. Tolerance",
    "fsi_ad_optimize": "6. FSI-AD",
    "report": "7. Report",
}


def lut_hex(t: float, field_name: str) -> str:
    """Map normalized scalar t in [0, 1] to a perceptual hex color."""
    u = max(0.0, min(1.0, float(t)))
    if field_name.startswith("Zone"):
        if u > 0.75:
            return "#d93829"
        if u > 0.25:
            return "#e6a817"
        return "#2a8f5c"
    if field_name.startswith(("Displacement", "Tolerance")):
        r = int(32 + 215 * (u**0.8))
        g = int(50 + 185 * math.sin(math.pi * u))
        b = int(210 * (1.0 - u) + 30)
        return f"#{r:02x}{g:02x}{b:02x}"
    if u < 0.5:
        s = u * 2.0
        r, g, b = int(23 + 215 * s), int(109 + 130 * s), int(164 + 80 * s)
    else:
        s = (u - 0.5) * 2.0
        r, g, b = int(238 - 24 * s), int(239 - 157 * s), int(244 - 208 * s)
    return f"#{r:02x}{g:02x}{b:02x}"


def project_vertices(
    vertices: np.ndarray, yaw: float, pitch: float
) -> np.ndarray:
    """Rotate (N, 3) vertices into view space [screen_x, depth_y, screen_z]."""
    v = np.asarray(vertices, dtype=float)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x1 = cy * v[:, 0] - sy * v[:, 1]
    y1 = sy * v[:, 0] + cy * v[:, 1]
    z1 = v[:, 2]
    y2 = cp * y1 - sp * z1
    z2 = sp * y1 + cp * z1
    return np.column_stack((x1, y2, z2))


class IntellAeroTkApp:
    """Standalone native desktop window for IntellAero-FSAE Studio."""

    def __init__(
        self,
        root: tk.Tk,
        app_state: StudioAppState,
    ) -> None:
        self.root = root
        self.state = app_state
        self.root.title("IntellAero-FSAE Studio")
        self.root.geometry("1380x880")
        self.root.configure(bg=PALETTE["bg"])

        self.catalog = load_showcase_catalog()
        self.case_by_title: dict[str, str] = {}
        self.active_case_id = "opt_3d_dirty_wing_fsiad"
        self.active_case: dict[str, Any] | None = None
        self.pipeline_snap = self.state.pipeline_snapshot()
        if self.pipeline_snap.get("mesh") is not None:
            self.active_case_id = "live_pipeline"
        self.selected_stage = "import_cad"
        self.active_field = "Cp"
        self.wireframe = False
        self.yaw = -0.62
        self.pitch = 0.42
        self.zoom = 1.0
        self.dark_mode = False
        self._drag_last: tuple[int, int] | None = None
        self._worker_busy = False

        self._configure_style()
        self._build_layout()
        self._populate_cases()
        self._select_case(self.active_case_id)
        self._refresh_pipeline_views()

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=PALETTE["panel"], foreground=PALETTE["text"])
        style.configure("TFrame", background=PALETTE["panel"])
        style.configure("Dark.TFrame", background=PALETTE["bg"])
        style.configure("Elev.TFrame", background=PALETTE["elev"])
        style.configure(
            "TLabel",
            background=PALETTE["panel"],
            foreground=PALETTE["text"],
            font=("Sans", 9),
        )
        style.configure(
            "Header.TLabel",
            background=PALETTE["elev"],
            foreground=PALETTE["sec"],
            font=("Sans", 8, "bold"),
        )
        style.configure(
            "TButton",
            background=PALETTE["elev"],
            foreground=PALETTE["text"],
            bordercolor=PALETTE["border"],
            padding=(7, 3),
            font=("Sans", 9),
        )
        style.map("TButton", background=[("active", PALETTE["accent"])])
        style.configure(
            "Treeview",
            background=PALETTE["panel"],
            fieldbackground=PALETTE["panel"],
            foreground=PALETTE["text"],
            rowheight=22,
        )
        style.configure(
            "Treeview.Heading",
            background=PALETTE["elev"],
            foreground=PALETTE["sec"],
        )
        style.configure("TNotebook", background=PALETTE["bg"], borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=PALETTE["elev"],
            foreground=PALETTE["sec"],
            padding=(10, 4),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", PALETTE["panel"])],
            foreground=[("selected", PALETTE["text"])],
        )

    def _build_layout(self) -> None:
        # Top command bar
        top = tk.Frame(self.root, bg=PALETTE["elev"], height=42, bd=0)
        top.pack(fill=tk.X, side=tk.TOP)
        tk.Label(
            top,
            text=" IA  IntellAero-FSAE Studio ",
            bg=PALETTE["accent"],
            fg="#ffffff",
            font=("Sans", 10, "bold"),
            padx=6,
            pady=3,
        ).pack(side=tk.LEFT, padx=8, pady=6)

        self.case_var = tk.StringVar()
        self.case_combo = ttk.Combobox(
            top, textvariable=self.case_var, state="readonly", width=38
        )
        self.case_combo.pack(side=tk.LEFT, padx=6, pady=6)
        self.case_combo.bind("<<ComboboxSelected>>", self._on_case_selected)

        self.stepper_frame = tk.Frame(top, bg=PALETTE["elev"])
        self.stepper_frame.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        self.step_buttons: dict[str, tk.Button] = {}
        for sid, short in SHORT_LABELS.items():
            btn = tk.Button(
                self.stepper_frame,
                text=f"● {short}",
                bg=PALETTE["panel"],
                fg=PALETTE["sec"],
                relief=tk.FLAT,
                bd=1,
                font=("Sans", 8),
                padx=5,
                pady=2,
                command=lambda s=sid: self._focus_stage(s),
            )
            btn.pack(side=tk.LEFT, padx=2)
            self.step_buttons[sid] = btn

        for text, cmd, bg in (
            ("Dark", self._toggle_theme, PALETTE["elev"]),
            ("Import CAD", self._on_import_cad, PALETTE["elev"]),
            ("Run Stage", self._on_run_stage, PALETTE["panel"]),
            ("Run All", self._on_run_all, PALETTE["accent"]),
            ("Reset", self._on_reset, PALETTE["elev"]),
        ):
            tk.Button(
                top,
                text=text,
                command=cmd,
                bg=bg,
                fg="#ffffff" if bg == PALETTE["accent"] else PALETTE["text"],
                relief=tk.FLAT,
                padx=9,
                pady=3,
                font=("Sans", 9, "bold" if bg == PALETTE["accent"] else "normal"),
            ).pack(side=tk.RIGHT, padx=4, pady=6)

        # Bottom status bar
        self.status_var = tk.StringVar(value="Ready · Local Native Desktop")
        status = tk.Frame(self.root, bg=PALETTE["elev"], height=24)
        status.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Label(
            status,
            textvariable=self.status_var,
            bg=PALETTE["elev"],
            fg=PALETTE["sec"],
            font=("Monospace", 9),
            anchor=tk.W,
            padx=8,
        ).pack(fill=tk.X)

        # Main horizontal paned split
        main_pane = tk.PanedWindow(
            self.root,
            orient=tk.HORIZONTAL,
            bg=PALETTE["border"],
            sashwidth=4,
            bd=0,
        )
        main_pane.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Left column: Simulation Tree + Properties Inspector
        left_pane = tk.PanedWindow(
            main_pane,
            orient=tk.VERTICAL,
            bg=PALETTE["border"],
            sashwidth=4,
            bd=0,
        )
        main_pane.add(left_pane, width=320, minsize=250)

        tree_frame = ttk.Frame(left_pane)
        ttk.Label(tree_frame, text=" SIMULATION TREE", style="Header.TLabel").pack(
            fill=tk.X, ipady=4
        )
        self.tree = ttk.Treeview(tree_frame, show="tree")
        self.tree.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        left_pane.add(tree_frame, height=440, minsize=200)

        insp_frame = ttk.Frame(left_pane)
        self.insp_header = tk.StringVar(value=" PROPERTIES INSPECTOR")
        ttk.Label(insp_frame, textvariable=self.insp_header, style="Header.TLabel").pack(
            fill=tk.X, ipady=4
        )
        self.insp_body = ttk.Frame(insp_frame)
        self.insp_body.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        left_pane.add(insp_frame, minsize=200)

        # Right column: Notebook (3D Scene / 2D Plot & KPIs / Diagnostics) + Console
        right_pane = tk.PanedWindow(
            main_pane,
            orient=tk.VERTICAL,
            bg=PALETTE["border"],
            sashwidth=4,
            bd=0,
        )
        main_pane.add(right_pane, minsize=500)

        notebook = ttk.Notebook(right_pane)
        right_pane.add(notebook, height=580, minsize=300)

        # Tab 1: 3D Scene
        tab_scene = ttk.Frame(notebook)
        notebook.add(tab_scene, text="3D Scene")
        scene_bar = tk.Frame(tab_scene, bg=PALETTE["elev"], height=30)
        scene_bar.pack(fill=tk.X)
        self.field_var = tk.StringVar(value="Cp")
        self.field_combo = ttk.Combobox(
            scene_bar, textvariable=self.field_var, state="readonly", width=22
        )
        self.field_combo.pack(side=tk.LEFT, padx=6, pady=3)
        self.field_combo.bind("<<ComboboxSelected>>", lambda _e: self._render_scene())
        for label, cam in (
            ("Iso", (-0.62, 0.42)),
            ("+X", (0.0, 0.0)),
            ("+Y", (math.pi / 2, 0.0)),
            ("+Z", (0.0, math.pi / 2)),
        ):
            ttk.Button(
                scene_bar,
                text=label,
                command=lambda y=cam[0], p=cam[1]: self._set_cam(y, p),
            ).pack(side=tk.LEFT, padx=2, pady=2)
        ttk.Button(scene_bar, text="Wire", command=self._toggle_wire).pack(
            side=tk.LEFT, padx=4, pady=2
        )

        self.scene_canvas = tk.Canvas(
            tab_scene, bg="#e4eef9", highlightthickness=0
        )
        self.scene_canvas.pack(fill=tk.BOTH, expand=True)
        self.scene_canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.scene_canvas.bind("<B1-Motion>", self._on_drag_move)
        self.scene_canvas.bind("<MouseWheel>", self._on_wheel)
        self.scene_canvas.bind("<Button-4>", lambda _e: self._zoom_step(1.1))
        self.scene_canvas.bind("<Button-5>", lambda _e: self._zoom_step(0.9))
        self.scene_canvas.bind("<Configure>", lambda _e: self._render_scene())

        # Tab 2: 2D Plot & KPIs
        tab_plot = ttk.Frame(notebook)
        notebook.add(tab_plot, text="2D Plot & KPIs")
        self.plot_canvas = tk.Canvas(
            tab_plot, bg=PALETTE["input"], height=300, highlightthickness=0
        )
        self.plot_canvas.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.plot_canvas.bind("<Configure>", lambda _e: self._render_plot())
        self.kpi_frame = ttk.Frame(tab_plot)
        self.kpi_frame.pack(fill=tk.X, padx=6, pady=(0, 6))

        # Tab 3: Pipeline Stage Summary
        tab_diag = ttk.Frame(notebook)
        notebook.add(tab_diag, text="Pipeline Summary")
        self.diag_tree = ttk.Treeview(
            tab_diag, columns=("status", "elapsed", "summary"), show="tree headings"
        )
        self.diag_tree.heading("#0", text="Stage")
        self.diag_tree.heading("status", text="Status")
        self.diag_tree.heading("elapsed", text="Elapsed")
        self.diag_tree.heading("summary", text="Summary")
        self.diag_tree.column("#0", width=190)
        self.diag_tree.column("status", width=110)
        self.diag_tree.column("elapsed", width=90)
        self.diag_tree.column("summary", width=500)
        self.diag_tree.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Output Console
        console_frame = ttk.Frame(right_pane)
        ttk.Label(console_frame, text=" OUTPUT CONSOLE", style="Header.TLabel").pack(
            fill=tk.X, ipady=4
        )
        self.console_text = tk.Text(
            console_frame,
            bg=PALETTE["input"],
            fg=PALETTE["text"],
            font=("Monospace", 9),
            relief=tk.FLAT,
            state=tk.DISABLED,
            height=8,
        )
        self.console_text.tag_configure("warn", foreground=PALETTE["warn"])
        self.console_text.tag_configure("error", foreground=PALETTE["err"])
        self.console_text.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        right_pane.add(console_frame, minsize=120)

    def _populate_cases(self) -> None:
        titles: list[str] = []
        self.case_by_title.clear()
        for c in self.catalog:
            tag = "Opt" if c["category"] == "optimization" else "CFD"
            label = f"[{tag}] {c['title']}"
            titles.append(label)
            self.case_by_title[label] = c["id"]
        live_label = "[Live] 7-Stage Engineering Pipeline (CPU)"
        titles.append(live_label)
        self.case_by_title[live_label] = "live_pipeline"
        self.case_combo["values"] = titles
        for label, cid in self.case_by_title.items():
            if cid == self.active_case_id:
                self.case_var.set(label)
                break

    def _on_case_selected(self, _event: Any = None) -> None:
        cid = self.case_by_title.get(self.case_var.get(), "live_pipeline")
        self._select_case(cid)

    def _select_case(self, case_id: str) -> None:
        self.active_case_id = case_id
        for label, cid in self.case_by_title.items():
            if cid == case_id:
                self.case_var.set(label)
                break
        if case_id == "live_pipeline":
            self.active_case = None
            self.status_var.set(
                f"Backend: {self.pipeline_snap['backend']} · Live 7-Stage Pipeline"
            )
        else:
            self.active_case = load_showcase_case(case_id)
            self.status_var.set(
                f"Showcase · {self.active_case['category'].upper()} · {self.active_case['hardware']}"
            )
        self._update_field_options()
        self._render_scene()
        self._render_plot()
        self._render_kpis()

    def _current_mesh(self) -> dict[str, Any] | None:
        if self.active_case_id == "live_pipeline":
            return self.pipeline_snap.get("mesh")
        return None if self.active_case is None else self.active_case.get("mesh")

    def _update_field_options(self) -> None:
        mesh = self._current_mesh()
        names = list((mesh or {}).get("fields", {"Cp": []}).keys())
        if self.active_field not in names:
            self.active_field = names[0] if names else "Cp"
        self.field_combo["values"] = names
        self.field_var.set(self.active_field)

    def _set_cam(self, yaw: float, pitch: float) -> None:
        self.yaw, self.pitch = yaw, pitch
        self._render_scene()

    def _toggle_wire(self) -> None:
        self.wireframe = not self.wireframe
        self._render_scene()

    def _on_drag_start(self, event: tk.Event) -> None:
        self._drag_last = (event.x, event.y)

    def _on_drag_move(self, event: tk.Event) -> None:
        if self._drag_last is None:
            return
        dx = event.x - self._drag_last[0]
        dy = event.y - self._drag_last[1]
        self.yaw += dx * 0.01
        self.pitch = max(-1.55, min(1.55, self.pitch + dy * 0.01))
        self._drag_last = (event.x, event.y)
        self._render_scene()

    def _on_wheel(self, event: tk.Event) -> None:
        self._zoom_step(1.1 if event.delta > 0 else 0.9)

    def _zoom_step(self, factor: float) -> None:
        self.zoom = max(0.35, min(4.0, self.zoom * factor))
        self._render_scene()

    def _render_scene(self) -> None:
        c = self.scene_canvas
        c.delete("all")
        W = max(c.winfo_width(), 400)
        H = max(c.winfo_height(), 280)
        # Classic sky-blue-to-white vertical gradient background
        bands = 16
        for b in range(bands):
            t = b / (bands - 1)
            r = int(175 + t * (255 - 175))
            g = int(198 + t * (255 - 198))
            bl = int(226 + t * (255 - 226))
            y0 = int(b * H / bands)
            y1 = int((b + 1) * H / bands) + 1
            c.create_rectangle(0, y0, W, y1, fill=f"#{r:02x}{g:02x}{bl:02x}", outline="")
        mesh = self._current_mesh()
        if not mesh or not mesh.get("triangles"):
            c.create_text(
                W / 2,
                H / 2,
                text="Click 'Run All' or select a Showcase case to display 3D geometry.",
                fill=PALETTE["sec"],
                font=("Sans", 10),
            )
            return

        verts = np.asarray(mesh["vertices"], dtype=float)
        tris = np.asarray(mesh["triangles"], dtype=int)
        field_name = self.field_var.get()
        fields = mesh.get("fields", {})
        if field_name not in fields:
            field_name = next(iter(fields), "Cp")
        scalar = np.asarray(
            fields.get(field_name, np.zeros(len(tris))), dtype=float
        )
        vmin, vmax = float(scalar.min()), float(scalar.max())
        if abs(vmax - vmin) < 1e-12:
            vmin -= 0.5
            vmax += 0.5

        centered = verts - verts.mean(axis=0)
        rot = project_vertices(centered, self.yaw, self.pitch)
        span = max(float(np.abs(rot[:, [0, 2]]).max()), 1e-6)
        scale = 0.38 * min(W, H) * self.zoom / span
        sx, sy = W * 0.5, H * 0.52

        depth = rot[tris, 1].mean(axis=1)
        order = np.argsort(depth)
        norms = (scalar - vmin) / (vmax - vmin)
        px = sx + scale * rot[:, 0]
        py = sy - scale * rot[:, 2]

        for idx in order.tolist():
            a, b, d = tris[idx]
            col = lut_hex(norms[idx], field_name)
            pts = (px[a], py[a], px[b], py[b], px[d], py[d])
            if self.wireframe:
                c.create_polygon(*pts, fill="", outline=col, width=1)
            else:
                c.create_polygon(*pts, fill=col, outline="#0f172a")

        title = (
            "Live 7-Stage Pipeline"
            if self.active_case_id == "live_pipeline"
            else self.active_case["title"]
        )
        c.create_text(
            14,
            16,
            anchor=tk.NW,
            text=f"{title}\n{field_name} [{vmin:.3f}, {vmax:.3f}] · {len(verts)} verts / {len(tris)} tris",
            fill=PALETTE["text"],
            font=("Monospace", 9),
        )
        # Classic horizontal bottom-right colorbar + bottom-left triad
        cb_w, cb_x0, cb_y0 = 210, W - 230, H - 30
        c.create_text(
            cb_x0 + cb_w / 2,
            cb_y0 - 20,
            text=field_name,
            fill="#0f172a",
            font=("Sans", 9, "bold"),
        )
        c.create_text(cb_x0, cb_y0 - 6, anchor=tk.SW, text=f"{vmin:.3g}", fill="#0f172a", font=("Monospace", 8))
        c.create_text(cb_x0 + cb_w / 2, cb_y0 - 6, anchor=tk.S, text=f"{(vmin+vmax)/2:.3g}", fill="#0f172a", font=("Monospace", 8))
        c.create_text(cb_x0 + cb_w, cb_y0 - 6, anchor=tk.SE, text=f"{vmax:.3g}", fill="#0f172a", font=("Monospace", 8))
        for s in range(28):
            sx0 = cb_x0 + s * cb_w / 28
            sx1 = cb_x0 + (s + 1) * cb_w / 28 + 1
            c.create_rectangle(sx0, cb_y0, sx1, cb_y0 + 12, fill=lut_hex(s / 27.0, field_name), outline="")
        c.create_rectangle(cb_x0, cb_y0, cb_x0 + cb_w, cb_y0 + 12, outline="#475569")

        tx, ty = 46, H - 46
        for vec, col, lbl in (
            ([1, 0, 0], "#dc2626", "X"),
            ([0, 1, 0], "#16a34a", "Y"),
            ([0, 0, 1], "#2563eb", "Z"),
        ):
            q = project_vertices(np.asarray([vec]), self.yaw, self.pitch)[0]
            ex, ey = tx + 22 * q[0], ty - 22 * q[2]
            c.create_line(tx, ty, ex, ey, fill=col, width=2)
            c.create_text(ex + 5, ey, text=lbl, fill="#0f172a", font=("Sans", 8, "bold"))

    def _render_plot(self) -> None:
        c = self.plot_canvas
        c.delete("all")
        W = max(c.winfo_width(), 420)
        H = max(c.winfo_height(), 220)
        plot = None
        if self.active_case_id == "live_pipeline":
            opt = self.pipeline_snap.get("optimization")
            tol = self.pipeline_snap.get("tolerance")
            if opt and opt.get("history"):
                plot = {
                    "title": "Live FSI-AD Optimization Convergence (CL*A)",
                    "kind": "line",
                    "series": [
                        {"values": [h["objective"] for h in opt["history"]]}
                    ],
                }
            elif tol and tol.get("tornado"):
                plot = {
                    "title": "Live Workshop Error Tornado (1-sigma %)",
                    "kind": "bar",
                    "labels": [r["name"] for r in tol["tornado"]],
                    "series": [
                        {"values": [r["cla_1sigma_pct"] for r in tol["tornado"]]}
                    ],
                }
        elif self.active_case is not None:
            plot = self.active_case.get("plot")

        if not plot:
            c.create_text(
                W / 2,
                H / 2,
                text="Run Solve / Tolerance / Optimize to render 2D plots.",
                fill=PALETTE["sec"],
            )
            return

        c.create_text(
            16, 12, anchor=tk.NW, text=plot["title"], fill=PALETTE["text"], font=("Sans", 10, "bold")
        )
        pad_l, pad_r, pad_t, pad_b = 64, 24, 38, 42
        iw, ih = max(W - pad_l - pad_r, 80), max(H - pad_t - pad_b, 60)
        c.create_line(pad_l, pad_t + ih, W - pad_r, pad_t + ih, fill=PALETTE["sec"])
        c.create_line(pad_l, pad_t, pad_l, pad_t + ih, fill=PALETTE["sec"])

        if plot["kind"] == "bar":
            labels = plot.get("labels", [])
            vals = [float(v) for v in plot["series"][0]["values"]]
            vmax = max([abs(v) for v in vals] + [1e-6])
            c.create_text(pad_l - 6, pad_t, anchor=tk.NE, text=f"{vmax:.3f}", fill=PALETTE["sec"], font=("Monospace", 8))
            c.create_text(pad_l - 6, pad_t + ih, anchor=tk.SE, text="0", fill=PALETTE["sec"], font=("Monospace", 8))
            gw = iw / max(len(labels), 1)
            for idx, (lbl, v) in enumerate(zip(labels, vals)):
                bh = (abs(v) / vmax) * ih
                x0 = pad_l + idx * gw + gw * 0.18
                x1 = x0 + gw * 0.64
                c.create_rectangle(x0, pad_t + ih - bh, x1, pad_t + ih, fill=PALETTE["accent"], outline="")
                short = lbl if len(lbl) <= 13 else lbl[:12] + "…"
                c.create_text((x0 + x1) / 2, pad_t + ih + 14, text=short, fill=PALETTE["sec"], font=("Sans", 8))
            return

        vals = [float(v) for v in plot["series"][0]["values"]]
        if not vals:
            return
        ymin, ymax = min(vals), max(vals)
        if abs(ymax - ymin) < 1e-12:
            ymin -= 0.1
            ymax += 0.1
        c.create_text(pad_l - 6, pad_t, anchor=tk.NE, text=f"{ymax:.4g}", fill=PALETTE["sec"], font=("Monospace", 8))
        c.create_text(pad_l - 6, pad_t + ih, anchor=tk.SE, text=f"{ymin:.4g}", fill=PALETTE["sec"], font=("Monospace", 8))
        pts: list[float] = []
        for i, v in enumerate(vals):
            x = pad_l + (iw / 2 if len(vals) == 1 else i * iw / (len(vals) - 1))
            y = pad_t + ih - ((v - ymin) / (ymax - ymin)) * ih
            pts.extend((x, y))
            c.create_oval(x - 3, y - 3, x + 3, y + 3, fill=PALETTE["cyan"], outline="")
        if len(pts) >= 4:
            c.create_line(*pts, fill=PALETTE["accent"], width=2)

    def _render_kpis(self) -> None:
        for child in self.kpi_frame.winfo_children():
            child.destroy()
        cards: list[dict[str, str]] = []
        if self.active_case_id == "live_pipeline":
            k = self.pipeline_snap.get("kpis")
            if k:
                front_val = k.get("%Front")
                cards = [
                    {"name": "CL*A", "value": f"{k['CL*A']:.4f}", "unit": "m²"},
                    {"name": "CD*A", "value": f"{k['CD*A']:.4f}", "unit": "m²"},
                    {"name": "L/D", "value": f"{k['L/D']:.3f}", "unit": "-"},
                    {
                        "name": "%Front",
                        "value": f"{float(front_val):.2f}" if front_val is not None else "N/A",
                        "unit": "%" if front_val is not None else "-",
                    },
                ]
        elif self.active_case is not None:
            cards = self.active_case.get("kpis", [])

        for idx, card in enumerate(cards):
            box = tk.Frame(
                self.kpi_frame,
                bg=PALETTE["elev"],
                highlightbackground=PALETTE["border"],
                highlightthickness=1,
                padx=8,
                pady=5,
            )
            box.grid(row=idx // 3, column=idx % 3, sticky="nsew", padx=3, pady=3)
            self.kpi_frame.grid_columnconfigure(idx % 3, weight=1)
            tk.Label(box, text=card["name"], bg=PALETTE["elev"], fg=PALETTE["sec"], font=("Sans", 8)).pack(anchor=tk.W)
            tk.Label(box, text=f"{card['value']} {card.get('unit', '')}", bg=PALETTE["elev"], fg=PALETTE["text"], font=("Monospace", 10, "bold")).pack(anchor=tk.W)

    def _refresh_pipeline_views(self) -> None:
        snap = self.pipeline_snap
        color_map = {
            "converged": PALETTE["ok"],
            "running": PALETTE["cyan"],
            "out_of_date": PALETTE["warn"],
            "error": PALETTE["err"],
        }
        for st in snap["stages"]:
            btn = self.step_buttons[st["stage_id"]]
            col = color_map.get(st["status"], PALETTE["sec"])
            btn.configure(
                fg=col if st["status"] != "idle" else PALETTE["sec"],
                relief=tk.SOLID if st["stage_id"] == self.selected_stage else tk.FLAT,
            )

        self.tree.delete(*self.tree.get_children())
        for branch in snap["tree"]:
            iid = self.tree.insert(
                "",
                tk.END,
                text=f"[{branch['status']}] {branch['label']}",
                values=(branch["stage_id"],),
                open=True,
            )
            for child in branch.get("children", []):
                self.tree.insert(
                    iid,
                    tk.END,
                    text=f"[{child['status']}] {child['label']}",
                    values=(child["stage_id"],),
                )

        self.diag_tree.delete(*self.diag_tree.get_children())
        for st in snap["stages"]:
            summary_str = ", ".join(
                f"{k}={v}"
                for k, v in st.get("summary", {}).items()
                if not isinstance(v, (dict, list))
            )
            self.diag_tree.insert(
                "",
                tk.END,
                text=st["label"],
                values=(
                    st["status"],
                    f"{st['elapsed_s']:.2f} s" if st["elapsed_s"] else "—",
                    summary_str or (st.get("error") or ""),
                ),
            )

        self.console_text.configure(state=tk.NORMAL)
        self.console_text.delete("1.0", tk.END)
        for entry in snap.get("logs", []):
            tag = entry["level"] if entry["level"] in ("warn", "error") else ""
            self.console_text.insert(
                tk.END, f"[{entry['level'].upper()}] {entry['message']}\n", tag
            )
        self.console_text.see(tk.END)
        self.console_text.configure(state=tk.DISABLED)

        self._render_inspector()
        if self.active_case_id == "live_pipeline":
            self._update_field_options()
            self._render_scene()
            self._render_plot()
            self._render_kpis()

    def _focus_stage(self, stage_id: str) -> None:
        self.selected_stage = stage_id
        self._refresh_pipeline_views()

    def _on_tree_select(self, _event: Any = None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        vals = self.tree.item(sel[0], "values")
        if vals:
            self.selected_stage = vals[0]
            self._render_inspector()

    def _render_inspector(self) -> None:
        for child in self.insp_body.winfo_children():
            child.destroy()
        sid = self.selected_stage
        st = next((s for s in self.pipeline_snap["stages"] if s["stage_id"] == sid), None)
        self.insp_header.set(f" {SHORT_LABELS.get(sid, sid).upper()} ({st['status'] if st else 'idle'})")
        props = self.pipeline_snap["properties"].get(sid, [])
        for row_idx, prop in enumerate(props):
            tk.Label(
                self.insp_body,
                text=f"{prop['label']} ({prop['unit']})",
                bg=PALETTE["panel"],
                fg=PALETTE["sec"],
                font=("Sans", 9),
            ).grid(row=row_idx, column=0, sticky=tk.W, pady=3)
            var = tk.StringVar(value=str(prop["value"]))
            if prop["type"] == "select":
                widget = ttk.Combobox(
                    self.insp_body,
                    textvariable=var,
                    values=prop["options"],
                    state="readonly",
                    width=12,
                )
                widget.bind(
                    "<<ComboboxSelected>>",
                    lambda _e, k=prop["key"], v=var: self._apply_param(sid, k, v.get()),
                )
            else:
                widget = tk.Entry(
                    self.insp_body,
                    textvariable=var,
                    bg=PALETTE["input"],
                    fg=PALETTE["text"],
                    insertbackground=PALETTE["text"],
                    font=("Monospace", 9),
                    width=14,
                )
                widget.bind(
                    "<Return>",
                    lambda _e, k=prop["key"], v=var, t=prop["type"]: self._apply_param(
                        sid, k, int(v.get()) if t == "int" else float(v.get())
                    ),
                )
                widget.bind(
                    "<FocusOut>",
                    lambda _e, k=prop["key"], v=var, t=prop["type"]: self._apply_param(
                        sid, k, int(v.get()) if t == "int" else float(v.get())
                    ),
                )
            widget.grid(row=row_idx, column=1, sticky=tk.E, padx=4, pady=3)
        self.insp_body.grid_columnconfigure(0, weight=1)

    def _apply_param(self, stage_id: str, key: str, value: Any) -> None:
        if self._worker_busy:
            return
        try:
            self.pipeline_snap = self.state.update_param(stage_id, key, value)
            self._refresh_pipeline_views()
        except Exception as exc:
            self.status_var.set(f"Invalid parameter: {exc}")

    def _run_async(self, from_stage: str | None, to_stage: str | None) -> None:
        if self._worker_busy:
            return
        self._worker_busy = True
        self.status_var.set("Running pipeline on CPU...")

        def worker() -> None:
            err: str | None = None
            try:
                snap = self.state.run_pipeline(from_stage=from_stage, to_stage=to_stage)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)
                snap = self.state.pipeline_snapshot()

            def finish() -> None:
                self._worker_busy = False
                self.pipeline_snap = snap
                self._select_case("live_pipeline")
                self._refresh_pipeline_views()
                self.status_var.set(
                    f"Pipeline error: {err}" if err else "Pipeline completed cleanly."
                )

            self.root.after(0, finish)

        threading.Thread(target=worker, daemon=True).start()

    def _toggle_theme(self) -> None:
        self.dark_mode = not self.dark_mode
        pal = DARK_PALETTE if self.dark_mode else PALETTE
        PALETTE.update(pal)
        self.root.configure(bg=pal["bg"])
        self.scene_canvas.configure(bg="#0f131a" if self.dark_mode else "#e4eef9")
        self._configure_style()
        self._render_scene()
        self.status_var.set("暗色主题 / Dark Mode" if self.dark_mode else "浅色主题 / Light Mode")

    def _on_import_cad(self) -> None:
        if self._worker_busy:
            return
        chosen = filedialog.askopenfilename(
            title="Import External CAD Geometry",
            filetypes=[
                ("CAD Surfaces", "*.CATPart *.catpart *.cgr *.stl *.obj"),
                ("CATIA V5", "*.CATPart *.catpart *.cgr"),
                ("STL / OBJ", "*.stl *.obj"),
                ("All Files", "*.*"),
            ],
        )
        if not chosen:
            return
        self._worker_busy = True
        self.status_var.set(f"Importing {Path(chosen).name}...")

        def worker() -> None:
            err: str | None = None
            try:
                snap = self.state.import_cad(chosen)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)
                snap = self.state.pipeline_snapshot()

            def finish() -> None:
                self._worker_busy = False
                self.pipeline_snap = snap
                self._select_case("live_pipeline")
                self._refresh_pipeline_views()
                self.status_var.set(
                    f"CAD import error: {err}"
                    if err
                    else f"Imported {Path(chosen).name}."
                )

            self.root.after(0, finish)

        threading.Thread(target=worker, daemon=True).start()

    def _on_run_stage(self) -> None:
        self._run_async(self.selected_stage, self.selected_stage)

    def _on_run_all(self) -> None:
        self._run_async(None, None)

    def _on_reset(self) -> None:
        if self._worker_busy:
            return
        self.pipeline_snap = self.state.reset_pipeline()
        self._refresh_pipeline_views()
        self.status_var.set("Pipeline reset.")


def launch_tk(
    *,
    preset_path: Path | str = "presets/fsae_pipeline.yaml",
    backend: str = "native_cpu",
    cad_path: Path | str | None = None,
) -> int:
    """Open the pure-Python tkinter desktop workstation."""
    app_state = StudioAppState(
        preset_path=preset_path, backend=backend, cad_path=cad_path
    )
    root = tk.Tk()
    IntellAeroTkApp(root, app_state)
    root.mainloop()
    return 0
