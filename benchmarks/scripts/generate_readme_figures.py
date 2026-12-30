#!/usr/bin/env python3
"""Generate publication-grade UTF-8 SVG figures from verified benchmark scorecards."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
SCORECARDS = ROOT / "benchmarks" / "scorecards"
FIG_DIR = ROOT / "docs" / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "svg.fonttype": "none",
    }
)


def _save_svg(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        format="svg",
        bbox_inches="tight",
        facecolor="white",
        metadata={"Creator": "IntellAero-FSAE", "Date": None},
    )
    plt.close(fig)


def _short_gpu_name(raw: str) -> str:
    return raw.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip()


def make_drivaer_figure() -> Path:
    data = json.loads((SCORECARDS / "drivaer_gpu_benchmark.json").read_text(encoding="utf-8"))
    bench = data["benchmark"]
    grid = bench["grid_independence"]
    amr = bench["adaptive_h_amr"]
    mg = bench["moving_vs_fixed_ground_L6"]
    mg7 = bench["moving_vs_fixed_ground_L7"]
    ml = bench["multilevel_feature_amr"]
    ml6 = ml["ML_L6_M8W8"]
    ml7 = ml["ML_L7_M8W8"]
    pt_amr = ml["progressive_pt_amr_3cycle"]
    sst_l6 = mg["sst_2003_moving_ground"]
    sst_l7 = mg7["sst_2003_moving_ground"]
    sst_ml6 = ml6["sst_2003_moving_ground"]
    exp_cd = float(bench["experimental_cd_ref"])
    gpu_short = _short_gpu_name(str(data.get("gpu", "RTX 4090")))

    levels = [f"L{r['level']}\n({r['cells']:,})" for r in grid] + [
        f"ML L6+M8W8\n({ml6['cells']:,})",
        f"ML L7+M8W8\n({ml7['cells']:,})",
    ]
    cds = [float(r["cd_mean"]) for r in grid]
    cd_stds = [float(r["cd_std"]) for r in grid]
    tputs = [float(r["cell_steps_per_sec"]) / 1e3 for r in grid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=140)
    fig.suptitle(
        f"TUM DrivAer Fastback (F_S_wM_wW, Non-Overlapping ~5.5k Tris, {gpu_short})",
        fontsize=12.4,
        fontweight="bold",
        color="#0f172a",
        y=1.02,
    )

    x_uni = np.arange(len(grid))
    x_ml = np.array([4, 5])
    ax1.axhspan(exp_cd - 0.012, exp_cd + 0.012, color="#bbf7d0", alpha=0.55, label="TUM Ref Band (0.243 ± 0.012)")
    ax1.axhline(exp_cd, color="#15803d", linestyle="--", linewidth=1.6, label=f"Wind-Tunnel Ref ({exp_cd:.3f})")
    ax1.errorbar(
        x_uni,
        cds,
        yerr=cd_stds,
        fmt="o-",
        color="#2563eb",
        linewidth=2.2,
        markersize=7,
        capsize=4,
        label="Uniform AC-FR (Moving Ground)",
    )
    ml_cds = [float(ml6["moving_ground"]["cd_mean"]), float(ml7["moving_ground"]["cd_mean"])]
    ml_stds = [float(ml6["moving_ground"]["cd_std"]), float(ml7["moving_ground"]["cd_std"])]
    ax1.errorbar(
        x_ml,
        ml_cds,
        yerr=ml_stds,
        fmt="P--",
        color="#0d9488",
        linewidth=1.8,
        markersize=8.5,
        capsize=4,
        zorder=6,
        label=f"Multi-Level M8W8 (dx=5cm): {ml_cds[0]:.4f} / {ml_cds[1]:.4f}",
    )
    ax1.scatter(
        [2.0, 3.0, 4.0],
        [sst_l6["cd_mean"], sst_l7["cd_mean"], sst_ml6["cd_mean"]],
        color="#7c3aed",
        marker="D",
        s=54,
        zorder=7,
        label=f"k-ω SST 2003 (L6:{sst_l6['cd_mean']:.4f}, L7:{sst_l7['cd_mean']:.4f}, ML:{sst_ml6['cd_mean']:.4f})",
    )
    ax1.scatter(
        [2.16, 3.16, 4.16, 5.16],
        [
            mg["fixed_ground"]["cd_mean"],
            mg7["fixed_ground"]["cd_mean"],
            ml6["fixed_ground"]["cd_mean"],
            ml7["fixed_ground"]["cd_mean"],
        ],
        color="#f97316",
        marker="s",
        s=46,
        zorder=5,
        label=f"Fixed Ground (L7:{mg7['fixed_ground']['cd_mean']:.4f}, ML7:{ml7['fixed_ground']['cd_mean']:.4f})",
    )
    offsets = [(0, -16), (0, -17), (-18, 12), (0, 14)]
    for xi, cdi, (ox, oy) in zip(x_uni, cds, offsets):
        ax1.annotate(
            f"{cdi:.4f}",
            (xi, cdi),
            textcoords="offset points",
            xytext=(ox, oy),
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#1e3a8a",
        )
    ax1.annotate(
        f"L7 SST: {sst_l7['cd_mean']:.4f}",
        (3.0, sst_l7["cd_mean"]),
        textcoords="offset points",
        xytext=(-14, -21),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color="#6d28d9",
    )
    ax1.annotate(
        f"{ml_cds[0]:.4f}",
        (4.0, ml_cds[0]),
        textcoords="offset points",
        xytext=(0, -18),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color="#0f766e",
    )
    ax1.annotate(
        f"{ml_cds[1]:.4f}",
        (5.0, ml_cds[1]),
        textcoords="offset points",
        xytext=(0, -18),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color="#0f766e",
    )
    ax1.set_xticks(np.arange(len(levels)))
    ax1.set_xticklabels(levels, fontsize=8.4)
    ax1.set_ylim(0.220, 0.382)
    ax1.set_ylabel("Drag Coefficient Cd")
    ax1.set_title("Mesh Independence (L4–L7) & Multi-Level Feature h-AMR (L8 Mirrors/Wheels)")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)

    # Right: Cell count & multi-level feature h-AMR compression
    pt_final = pt_amr["cycles"][-1]
    bars_x = np.arange(7)
    bar_labels = [f"L{r['level']}" for r in grid] + [
        "h/p AMR\n(P_T 3-cyc)",
        "ML L6+M8W8\n(dx=5cm)",
        "ML L7+M8W8\n(dx=5cm)",
    ]
    cell_counts = [r["cells"] for r in grid] + [
        pt_final["n_cells"],
        ml6["cells"],
        ml7["cells"],
    ]
    colors = ["#bfdbfe", "#93c5fd", "#3b82f6", "#1d4ed8", "#10b981", "#14b8a6", "#0f766e"]
    b = ax2.bar(bars_x, cell_counts, width=0.56, color=colors, edgecolor="#1e293b", linewidth=0.6)
    for rect, val in zip(b, cell_counts):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            val + 450,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
        )
    ax2.annotate(
        f"Progressive P_T-Laplacian AMR: {pt_amr['cycles'][0]['n_cells']:,} -> {pt_final['n_cells']:,}\n"
        f"({pt_amr['wall_s']:.1f}s wall, cons err {pt_amr['cycles'][1]['adapt']['conservation_rel_error']:.1e}, Cd={pt_final['CD']:.4f})\n"
        f"ML L6+M8W8 (20.2k) reaches L8 (dx=0.05m) on mirrors/wheels\n"
        f"near L7 cell budget; throughput {ml7['moving_ground']['cell_steps_per_sec']/1e6:.2f}M cell-steps/s",
        xy=(4, cell_counts[4] + 1750),
        xytext=(0.05, 25200),
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.3},
        fontsize=7.9,
        color="#065f46",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#ecfdf5", "ec": "#34d399"},
    )
    ax2.set_xticks(bars_x)
    ax2.set_xticklabels(bar_labels, fontsize=8.0)
    ax2.set_ylim(0, 36500)
    ax2.set_ylabel("Octree Leaf Cells")
    ax2.set_title(f"Multi-Level & Progressive h/p AMR (Uniform L7: {tputs[-1]/1e3:.2f}M cell-steps/s)")
    ax2.grid(True, axis="y")

    fig.tight_layout()
    out = FIG_DIR / "drivaer_vv_benchmark.svg"
    _save_svg(fig, out)
    return out


def make_front_wing_figure() -> Path:
    data = json.loads((SCORECARDS / "front_wing_gpu_opt_e2e.json").read_text(encoding="utf-8"))
    gs = data["baseline_grid_study"]
    opt = data["adjoint_optimization_L6"]
    ver = data["verification_sst_2003"]
    hist = opt["history"]
    gpu_short = _short_gpu_name(str(data.get("gpu", "RTX 4090")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=140)
    fig.suptitle(
        f"FSAE 3-Element Front Wing FSI-AD Optimization ({gpu_short}, k-ω SST, {opt['n_design']} FFD Vars)",
        fontsize=12.6,
        fontweight="bold",
        color="#0f172a",
        y=1.02,
    )

    iters = np.arange(len(hist))
    cla_mag = [abs(float(h["objective"])) for h in hist]
    ax1.plot(iters, cla_mag, "o-", color="#7c3aed", linewidth=2.2, markersize=6.5, label="|CL*A| Downforce Area (m^2)")
    ax1.fill_between(iters, min(cla_mag), cla_mag, color="#ddd6fe", alpha=0.35)
    for it in (0, 3, len(iters) - 1):
        val = cla_mag[it]
        ax1.annotate(
            f"{val:.3f}",
            (it, val),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#4c1d95",
        )
    ax1.annotate(
        f"+{opt['downforce_gain_pct']:.1f}% L6 Downforce\nL/D: {gs['L6']['L/D']:.2f} -> {opt['final']['L/D']:.2f}\n({opt['adjoint_iterations']} Adjoint Iters, Feasible)",
        xy=(iters[-1], cla_mag[-1]),
        xytext=(0.15, 0.242),
        arrowprops={"arrowstyle": "->", "color": "#5b21b6", "lw": 1.3},
        fontsize=8.4,
        color="#4c1d95",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f5f3ff", "ec": "#a78bfa"},
    )
    ax1.set_xticks(iters)
    ax1.set_xlabel("Outer Optimization Design Step (SLSQP)")
    ax1.set_ylabel("Downforce Area |CL*A| (m^2)")
    ax1.set_ylim(0.015, 0.305)
    ax1.set_title("L6 Coupled GMRES Adjoint Optimization Trajectory")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.3)

    # Right: Grid study (L5, L6, L7 sst_2003) vs Optimized (L6, L7 sst_2003)
    labels = [
        "Base L5\n(1.8k SST)",
        "Base L6\n(4.9k SST)",
        "Opt L6\n(5.2k SST)",
        "Base L7\n(16.7k SST)",
        "Opt L7\n(16.8k SST)",
    ]
    cla_bars = [
        abs(gs["L5"]["CL*A"]),
        abs(gs["L6"]["CL*A"]),
        abs(ver["L6"]["CL*A"]),
        abs(gs["L7"]["CL*A"]),
        abs(ver["L7"]["CL*A"]),
    ]
    cda_bars = [
        gs["L5"]["CD*A"],
        gs["L6"]["CD*A"],
        ver["L6"]["CD*A"],
        gs["L7"]["CD*A"],
        ver["L7"]["CD*A"],
    ]
    bx = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(bx - w / 2, cla_bars, width=w, color="#2563eb", label="|CL*A| Downforce (m^2)")
    b2 = ax2.bar(bx + w / 2, cda_bars, width=w, color="#f97316", label="CD*A Drag (m^2)")
    for rect in b1:
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.006,
            f"{rect.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#1e40af",
        )
    for rect in b2:
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.006,
            f"{rect.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#9a3412",
        )
    ax2.set_xticks(bx)
    ax2.set_xticklabels(labels, fontsize=8.4)
    ax2.set_ylim(0, 0.405)
    ax2.set_ylabel("Force Area (m^2)")
    ax2.set_title("Baseline vs. Optimized k-ω SST Grid Refinement (L5–L7)")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout()
    out = FIG_DIR / "front_wing_opt_e2e.svg"
    _save_svg(fig, out)
    return out


def make_gpu_scaling_figure() -> Path:
    v1 = json.loads((SCORECARDS / "mpi_gpu_4090d_scaling.json").read_text(encoding="utf-8"))
    v2 = json.loads((SCORECARDS / "mpi_gpu_4090d_v2_scaling.json").read_text(encoding="utf-8"))
    v3 = json.loads((SCORECARDS / "mpi_gpu_4090d_v3_fused.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=140)
    fig.suptitle(
        "Multi-GPU MPI + Fused CUDA Kernels & Zero-Hardcoding Blind Scheduler (8x RTX 4090 D)",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=1.02,
    )

    # Left: v1 -> v2 -> v3 L7 1-GPU & 8-GPU step time drop (log scale)
    v1_ibm_1 = 1000.0 * v1["strong_ibm"][0]["wall_s"] / v1["strong_ibm"][0]["n_steps"]
    v2_ibm_1 = v2["l7_ibm"][0]["step_ms"]
    v3_ibm_1 = v3["l7_ibm"][0]["step_ms"]
    v1_cc_1 = 1000.0 * v1["strong_cutcell"][0]["wall_s"] / v1["strong_cutcell"][0]["n_steps"]
    v2_cc_1 = v2["l7_cutcell"][0]["step_ms"]
    v3_cc_1 = v3["l7_cutcell"][0]["step_ms"]

    cats = ["v1 Baseline\n(Host Loop)", "v2 GPU-Resident\n(Unfused)", "v3 Blind + Fused\n(.cu Kernels)"]
    cx = np.arange(len(cats))
    w = 0.34
    ibm_ms = [v1_ibm_1, v2_ibm_1, v3_ibm_1]
    cc_ms = [v1_cc_1, v2_cc_1, v3_cc_1]
    r1 = ax1.bar(cx - w / 2, ibm_ms, width=w, color="#0ea5e9", label="WM-IBM (34.5k cells)")
    r2 = ax1.bar(cx + w / 2, cc_ms, width=w, color="#6366f1", label="Cut-Cell SRD (36.5k cells)")
    ax1.set_yscale("log")
    for rect in [*r1, *r2]:
        val = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, val * 1.15, f"{val:.2f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.annotate(
        f"65.6x Faster\n({v1_ibm_1:.1f} ms -> {v3_ibm_1:.2f} ms)",
        xy=(2 - w / 2, v3_ibm_1),
        xytext=(1.05, 11.5),
        arrowprops={"arrowstyle": "->", "color": "#0369a1", "lw": 1.3},
        fontsize=8.7,
        color="#0c4a6e",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#e0f2fe", "ec": "#38bdf8"},
    )
    ax1.set_xticks(cx)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0.2, 65.0)
    ax1.set_ylabel("Wall Time per Time Step (ms, log scale)")
    ax1.set_title("Kernel Fusion & Blind Scheduler Speedup (v1 -> v3)")
    ax1.grid(True, axis="y", which="both")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Right: v3 Throughput (M cells/s) vs GPU count across mesh sizes
    ranks = [r["ranks"] for r in v3["sat_ibm"]]
    rx = np.arange(len(ranks))
    sat_m = [r["cells_per_s"] / 1e6 for r in v3["sat_ibm"]]
    dense_ibm_m = [r["cells_per_s"] / 1e6 for r in v3["dense_ibm"]]
    dense_cc_m = [r["cells_per_s"] / 1e6 for r in v3["dense_cutcell"]]
    l7_ibm_m = [r["cells_per_s"] / 1e6 for r in v3["l7_ibm"]]

    ax2.plot(rx, sat_m, "o-", color="#16a34a", linewidth=2.3, markersize=7, label="Box WM-IBM (459k cells)")
    ax2.plot(rx, dense_ibm_m, "s-", color="#2563eb", linewidth=2.0, markersize=6, label="Wing WM-IBM (284k cells)")
    ax2.plot(rx, dense_cc_m, "^-", color="#9333ea", linewidth=2.0, markersize=6, label="Wing Cut-Cell (278k cells)")
    ax2.plot(rx, l7_ibm_m, "d--", color="#64748b", linewidth=1.6, markersize=5, label="Wing L7 WM-IBM (34k cells)")
    for xi, val in zip(rx, sat_m):
        ax2.annotate(f"{val:.0f}M", (xi, val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.6, fontweight="bold", color="#15803d")
    ax2.set_xticks(rx)
    ax2.set_xticklabels([f"{r} GPU{'s' if r > 1 else ''}" for r in ranks])
    ax2.set_ylim(25, 240)
    ax2.set_ylabel("Solver Throughput (Million cell-steps / s)")
    ax2.set_title("v3 Strong Scaling Across 1 to 8x RTX 4090 D")
    ax2.grid(True)
    ax2.legend(loc="lower left", fontsize=8.2)

    fig.tight_layout()
    out = FIG_DIR / "gpu_v3_scaling_speedup.svg"
    _save_svg(fig, out)
    return out


def make_fsae_2d_section_figure() -> Path:
    from matplotlib.lines import Line2D
    from matplotlib.path import Path as MplPath

    data = json.loads((SCORECARDS / "wing_2d_gpu_overset.json").read_text(encoding="utf-8"))
    ov = data["overset_opt_l7_sst"]
    kpis = ov["kpis"]
    init_cc = data["init_cutcell"]
    fin_cc = data["fin_cutcell"]
    gain_cc = 100.0 * (abs(fin_cc["CL*A"]) - abs(init_cc["CL*A"])) / max(abs(init_cc["CL*A"]), 1e-12)
    gpu_short = _short_gpu_name(str(data.get("gpu", "RTX 4090")))

    def _norm_pts(raw_pts: Any) -> list[np.ndarray]:
        arr = np.asarray(raw_pts, dtype=float)
        if arr.ndim == 3 and arr.shape[0] == 2 and arr.shape[2] != 2:
            arr = arr.transpose(1, 2, 0)
        return [arr[i] for i in range(len(arr))]

    opt_pts = _norm_pts(data["geometry"]["opt_pts_xz"])
    base_pts = _norm_pts(data["geometry"]["baseline_pts_xz"])

    fs = data["field_slice"]
    gx = np.asarray(fs["gx"], dtype=float)
    gz = np.asarray(fs["gz"], dtype=float)
    gx_m, gz_m = np.meshgrid(gx, gz)
    s_grid = np.asarray(fs["speed"], dtype=float)
    u_grid = np.asarray(fs["u"], dtype=float)
    w_grid = np.asarray(fs["w"], dtype=float)
    cp_grid = np.asarray(fs["cp"], dtype=float)

    mask = np.zeros(gx_m.shape, dtype=bool)
    flat_g = np.column_stack([gx_m.ravel(), gz_m.ravel()])
    for p in opt_pts:
        mask |= MplPath(p).contains_points(flat_g).reshape(gx_m.shape)

    s_masked = np.ma.array(s_grid, mask=mask)
    cp_masked = np.ma.array(cp_grid, mask=mask)
    cpt_masked = np.ma.array(cp_grid + s_grid * s_grid - 1.0, mask=mask)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.6, 4.45), dpi=140, gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]}
    )
    fig.suptitle(
        f"Unified-Envelope 3-Element CST Wing + 8-Layer Strand Hex-BL Overset ({ov['n_cells']:,} Cells, y+={ov['yplus_est']:.1f}, {gpu_short} k-ω SST)\n"
        f"Cut-Cell FSI-AD: {abs(init_cc['CL*A']):.4f} -> {abs(fin_cc['CL*A']):.4f} m^2 (+{gain_cc:.1f}%) · Overset L/D={kpis['L/D']:.2f} · 0 Orphans",
        fontsize=11.0,
        fontweight="bold",
        color="#0f172a",
        y=1.04,
    )

    # Panel 1: Velocity |U|/U_inf + streamlines
    vmax_s = max(1.45, float(np.nanpercentile(s_grid[~mask], 99)))
    cf1 = ax1.contourf(
        gx_m,
        gz_m,
        s_masked,
        levels=np.linspace(0.25, vmax_s, 18),
        cmap="turbo",
        extend="both",
    )
    gx_u = np.linspace(float(gx[0]), float(gx[-1]), len(gx))
    gz_u = np.linspace(float(gz[0]), float(gz[-1]), len(gz))
    ax1.streamplot(
        gx_u,
        gz_u,
        np.where(mask, 0.0, u_grid),
        np.where(mask, 0.0, w_grid),
        density=1.05,
        color=(1, 1, 1, 0.62),
        linewidth=0.72,
    )
    for bp in base_pts:
        ax1.plot(bp[:, 0], bp[:, 1], "--", color="#e2e8f0", linewidth=0.9, alpha=0.85, zorder=4)
    for op in opt_pts:
        ax1.fill(op[:, 0], op[:, 1], facecolor="#0f172a", edgecolor="#f8fafc", linewidth=1.0, zorder=5)
    ax1.axhline(0.0, color="#0f172a", linewidth=1.6)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-0.04, 0.44)
    ax1.set_ylim(0.0, 0.22)
    ax1.set_xlabel("Streamwise X (m)")
    ax1.set_ylabel("Height Above Ground Z (m)")
    ax1.set_title("4-Zone Overset |U|/U_inf (bg_level=7, k-ω SST)")
    cbar1 = fig.colorbar(
        cf1, ax=ax1, orientation="horizontal", fraction=0.06, pad=0.22, label="|U| / U_inf (Slot Jets)"
    )
    cbar1.set_ticks([0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5])
    cbar1.ax.tick_params(labelsize=7.8)

    # Panel 2: Static Pressure Cp + Zero-Pressure (Cp = 0) & Total-Pressure (Cp_t = 0) Iso-Lines
    cf2 = ax2.contourf(
        gx_m,
        gz_m,
        cp_masked,
        levels=np.linspace(-1.6, 1.1, 19),
        cmap="coolwarm",
        extend="both",
    )
    ax2.contour(gx_m, gz_m, cp_masked, levels=[0.0], colors=["#0f172a"], linewidths=1.8, linestyles="-", zorder=4)
    ax2.contour(gx_m, gz_m, cpt_masked, levels=[0.0], colors=["#0f766e"], linewidths=1.3, linestyles="--", zorder=4)
    for op in opt_pts:
        ax2.fill(op[:, 0], op[:, 1], facecolor="#e2e8f0", edgecolor="#0f172a", linewidth=1.0, zorder=5)
    ax2.axhline(0.0, color="#0f172a", linewidth=1.6)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-0.04, 0.44)
    ax2.set_ylim(0.0, 0.22)
    ax2.set_xlabel("Streamwise X (m)")
    ax2.set_title("Static Cp & Zero-Pressure Contours (Cp=0 / Cpt=0)")
    ax2.legend(
        handles=[
            Line2D([0], [0], color="#0f172a", lw=1.8, ls="-", label="Zero Static Cp = 0"),
            Line2D([0], [0], color="#0f766e", lw=1.3, ls="--", label="Zero Total Cpt = 0"),
        ],
        loc="upper left",
        fontsize=7.3,
        framealpha=0.88,
    )
    cbar2 = fig.colorbar(
        cf2, ax=ax2, orientation="horizontal", fraction=0.06, pad=0.22, label="Pressure Coefficient Cp"
    )
    cbar2.set_ticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
    cbar2.ax.tick_params(labelsize=7.8)

    # Panel 3: Katz Fig. 4-50 style body-fitted wall -Cp(x) across Mainplane, Flap 1, Flap 2 (chordwise binned)
    el_names = ["Mainplane", "Flap 1", "Flap 2"]
    cols_el = ["#1d4ed8", "#0d9488", "#d97706"]
    for i, prof in enumerate(ov["cp_profiles"]):
        x_p = np.asarray(prof["x"], dtype=float)
        cp_p = np.asarray(prof["cp"], dtype=float)
        nz_p = np.asarray(prof["nz"], dtype=float)
        suction = nz_p > 0.25
        press = nz_p < -0.25
        for mask_s, ls, lbl_sfx in ((suction, "-", "Suction"), (press, "--", "Pressure")):
            if np.any(mask_s):
                xs_m = x_p[mask_s]
                y_m = -cp_p[mask_s]
                edges = np.linspace(float(xs_m.min()), float(xs_m.max()) + 1e-9, 19)
                bx, by = [], []
                for b0, b1 in zip(edges[:-1], edges[1:]):
                    in_b = (xs_m >= b0) & (xs_m < b1)
                    if np.any(in_b):
                        bx.append(float(np.mean(xs_m[in_b])))
                        by.append(float(np.mean(y_m[in_b])))
                if bx:
                    ax3.plot(
                        bx,
                        by,
                        ls,
                        color=cols_el[i],
                        linewidth=1.9 if mask_s is suction else 1.25,
                        label=f"{el_names[i]} {lbl_sfx}",
                    )
    ax3.axhline(0.0, color="#64748b", linewidth=0.8, linestyle=":")
    ax3.set_xlabel("Streamwise X (m)")
    ax3.set_ylabel("-Cp (Upward = Suction Peak)")
    ax3.set_title("Body-Fitted Wall -Cp (8-Layer BL, Katz Fig. 4-50)")
    ax3.grid(True, alpha=0.45)
    ax3.legend(loc="upper left", fontsize=7.0, ncol=2)

    fig.tight_layout()
    out = FIG_DIR / "fsae_wing_2d_section.svg"
    _save_svg(fig, out)
    return out


def make_fsae_3d_highres_figure() -> Path:
    fw = json.loads((SCORECARDS / "front_wing_gpu_opt_e2e.json").read_text(encoding="utf-8"))
    opt = fw["adjoint_optimization_L6"]
    ver = fw["verification_sst_2003"]
    hist = opt["history"]
    gpu_short = _short_gpu_name(str(fw.get("gpu", "RTX 4090")))

    tris = np.asarray(ver["optimized_surface_triangles"], dtype=float)
    cp_val = np.asarray(ver["optimized_surface_L7_cp"], dtype=float)

    # Isometric orthographic projection matching Studio camera (yaw=-0.62, pitch=0.42)
    yaw, pitch = -0.62, 0.42
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp_cam, sp_cam = np.cos(pitch), np.sin(pitch)
    pts = tris.reshape(-1, 3)
    cx, cym, cz = pts.mean(axis=0)
    rel = pts - np.array([cx, cym, cz])
    x1 = cy * rel[:, 0] - sy * rel[:, 1]
    y1 = sy * rel[:, 0] + cy * rel[:, 1]
    z1 = rel[:, 2]
    px = x1
    depth = cp_cam * y1 - sp_cam * z1
    pz = sp_cam * y1 + cp_cam * z1
    proj = np.column_stack([px, pz]).reshape(-1, 3, 2)
    depths = depth.reshape(-1, 3).mean(axis=1)

    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    norms = np.cross(e1, e2)
    nlen = np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-12)
    nunit = norms / nlen
    light_dir = np.array([0.35, -0.55, 0.75])
    light_dir /= np.linalg.norm(light_dir)
    shade = 0.62 + 0.38 * np.abs(nunit @ light_dir)

    order = np.argsort(depths)
    polys = proj[order]
    cmap = plt.get_cmap("coolwarm")
    vmin, vmax = -1.35, 1.00
    t_norm = np.clip((cp_val[order] - vmin) / (vmax - vmin), 0.0, 1.0)
    rgba = cmap(t_norm)
    rgba[:, :3] *= shade[order, None]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.1), dpi=140, gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    fig.suptitle(
        f"3-Element Parametric FSAE Front Wing + Endplates ({len(tris):,} Tris · L6 Opt +{opt['downforce_gain_pct']:.1f}% · L7 k-ω SST)",
        fontsize=12.2,
        fontweight="bold",
        color="#0f172a",
        y=1.02,
    )

    coll = PolyCollection(
        polys,
        facecolors=rgba,
        edgecolors=(0.06, 0.09, 0.16, 0.18),
        linewidths=0.32,
    )
    ax1.add_collection(coll)
    margin = 0.06
    ax1.set_xlim(proj[:, :, 0].min() - margin, proj[:, :, 0].max() + margin)
    ax1.set_ylim(proj[:, :, 1].min() - margin, proj[:, :, 1].max() + margin)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("Optimized Surface Pressure Cp (Actual L7 k-ω SST CFD)")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, orientation="horizontal", fraction=0.055, pad=0.03)
    cbar.set_label("Surface Pressure Coefficient Cp (L7 k-ω SST)", fontsize=8.8)
    cbar.ax.tick_params(labelsize=8)

    iters = np.arange(len(hist))
    vals = [abs(float(h["objective"])) for h in hist]
    ax2.plot(iters, vals, "o-", color="#2563eb", linewidth=2.2, markersize=6.2, label="|CL*A| (m^2)")
    ax2.fill_between(iters, min(vals), vals, color="#bfdbfe", alpha=0.35)
    ax2.annotate(
        f"Start: {vals[0]:.4f}",
        (iters[0], vals[0]),
        xytext=(6, -15),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#1e3a8a",
    )
    ax2.annotate(
        f"Opt L6: {vals[-1]:.4f} (L/D={opt['final']['L/D']:.2f})\nL7 SST: {abs(ver['L7']['CL*A']):.4f} (L/D={ver['L7']['L/D']:.2f})",
        xy=(iters[-1], vals[-1]),
        xytext=(0.15, 0.228),
        textcoords="data",
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.2},
        fontsize=8.2,
        fontweight="bold",
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#eff6ff", "ec": "#93c5fd"},
    )
    ax2.set_xticks(iters)
    ax2.set_ylim(0.032, 0.278)
    ax2.set_xlabel("Adjoint Optimization Step (54 FFD Vars)")
    ax2.set_ylabel("Downforce Area |CL*A| (m^2)")
    ax2.set_title(f"3D Cut-Cell GMRES Adjoint ({gpu_short})")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    out = FIG_DIR / "fsae_wing_3d_highres.svg"
    _save_svg(fig, out)
    return out


def main() -> int:
    outs = [
        make_drivaer_figure(),
        make_front_wing_figure(),
        make_gpu_scaling_figure(),
        make_fsae_2d_section_figure(),
        make_fsae_3d_highres_figure(),
    ]
    for p in outs:
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
