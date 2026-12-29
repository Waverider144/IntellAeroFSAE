#!/usr/bin/env python3
"""Generate publication-grade UTF-8 SVG figures from verified benchmark scorecards."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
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


def make_drivaer_figure() -> Path:
    data = json.loads((SCORECARDS / "drivaer_t4_benchmark.json").read_text(encoding="utf-8"))
    bench = data["benchmark"]
    grid = bench["grid_independence"]
    amr = bench["adaptive_h_amr"]
    mg = bench["moving_vs_fixed_ground_L6"]
    exp_cd = float(bench["experimental_cd_ref"])

    levels = [f"L{r['level']}\n({r['cells']:,} cells)" for r in grid]
    cds = [float(r["cd_mean"]) for r in grid]
    cd_stds = [float(r["cd_std"]) for r in grid]
    tputs = [float(r["cell_steps_per_sec"]) / 1e3 for r in grid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=140)
    fig.suptitle(
        "DrivAer Fastback V&V on Tesla T4 (Mixed Precision, Zero Local-Mem Spills)",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=1.02,
    )

    x = np.arange(len(levels))
    ax1.axhspan(exp_cd - 0.012, exp_cd + 0.012, color="#bbf7d0", alpha=0.55, label="V&V Band (0.243 ± 0.012)")
    ax1.axhline(exp_cd, color="#15803d", linestyle="--", linewidth=1.6, label=f"Wind-Tunnel Ref ({exp_cd:.3f})")
    ax1.errorbar(
        x,
        cds,
        yerr=cd_stds,
        fmt="o-",
        color="#2563eb",
        linewidth=2.2,
        markersize=7,
        capsize=4,
        label="Cut-Cell AC-FR (Moving Ground)",
    )
    ax1.scatter([2.12], [mg["fixed_ground"]["cd_mean"]], color="#f97316", marker="s", s=55, zorder=5, label=f"L6 Fixed Ground ({mg['fixed_ground']['cd_mean']:.4f})")
    for xi, cdi in zip(x, cds):
        ax1.annotate(f"{cdi:.4f}", (xi, cdi), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, fontweight="bold", color="#1e3a8a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(levels)
    ax1.set_ylim(0.222, 0.270)
    ax1.set_ylabel("Drag Coefficient Cd")
    ax1.set_title("Mesh Independence & Moving-Ground Correlation")
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True)

    # Right: Cell count & solver throughput (AMR vs Uniform L6)
    bars_x = np.arange(len(levels) + 1)
    bar_labels = [f"L{r['level']}" for r in grid] + ["h/p AMR\n(2 cycles)"]
    cell_counts = [r["cells"] for r in grid] + [amr["cycles"][-1]["n_cells"]]
    colors = ["#93c5fd", "#60a5fa", "#2563eb", "#10b981"]
    b = ax2.bar(bars_x, cell_counts, width=0.52, color=colors, edgecolor="#1e293b", linewidth=0.6)
    for rect, val in zip(b, cell_counts):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 120, f"{val:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.annotate(
        f"AMR uses {100*amr['cell_ratio_vs_uniform_L6']:.1f}% of L6 cells\n({amr['wall_s']:.2f}s wall, cons err {amr['cycles'][0]['adapt']['conservation_rel_error']:.1e})",
        xy=(3, cell_counts[-1]),
        xytext=(1.05, 4550),
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.3},
        fontsize=8.5,
        color="#065f46",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#ecfdf5", "ec": "#34d399"},
    )
    ax2.set_xticks(bars_x)
    ax2.set_xticklabels(bar_labels)
    ax2.set_ylim(0, 6100)
    ax2.set_ylabel("Octree Leaf Cells")
    ax2.set_title(f"Adaptive h/p AMR Compression vs Uniform Grid (L6: {tputs[-1]:.0f}k cell-steps/s)")
    ax2.grid(True, axis="y")

    fig.tight_layout()
    out = FIG_DIR / "drivaer_vv_benchmark.svg"
    _save_svg(fig, out)
    return out


def make_front_wing_figure() -> Path:
    data = json.loads((SCORECARDS / "front_wing_t4_opt_e2e.json").read_text(encoding="utf-8"))
    gs = data["baseline_grid_study"]
    opt = data["adjoint_optimization_L6"]
    hist = opt["history"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=140)
    fig.suptitle(
        "FSAE 3-Element Front Wing High-Precision FSI-AD Optimization (Tesla T4, 54 FFD Vars)",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=1.02,
    )

    iters = np.arange(len(hist))
    cla_mag = [abs(float(h["objective"])) for h in hist]
    ax1.plot(iters, cla_mag, "o-", color="#7c3aed", linewidth=2.3, markersize=7, label="|CL*A| Downforce Area (m^2)")
    ax1.fill_between(iters, cla_mag[0], cla_mag, color="#ddd6fe", alpha=0.4)
    for it, val in zip(iters, cla_mag):
        ax1.annotate(f"{val:.3f}", (it, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.8, fontweight="bold", color="#4c1d95")
    ax1.annotate(
        f"+{opt['downforce_gain_pct']:.1f}% Downforce\nL/D: {gs['L6']['L/D']:.2f} -> {opt['final']['L/D']:.2f}\n(27 Adjoint Iters, Feasible)",
        xy=(iters[-1], cla_mag[-1]),
        xytext=(1.7, 0.14),
        arrowprops={"arrowstyle": "->", "color": "#5b21b6", "lw": 1.3},
        fontsize=8.8,
        color="#4c1d95",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f5f3ff", "ec": "#a78bfa"},
    )
    ax1.set_xticks(iters)
    ax1.set_xlabel("Outer Optimization Design Step")
    ax1.set_ylabel("Downforce Area |CL*A| (m^2)")
    ax1.set_ylim(0.05, 0.305)
    ax1.set_title("L6 Coupled Adjoint Optimization Trajectory (GMRES)")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Right: Grid study (L5, L6, L7) vs Optimized L6
    labels = ["Baseline L5\n(1.9k cells)", "Baseline L6\n(5.4k cells)", "Baseline L7\n(19.4k cells)", "Opt L6 FFD\n(5.4k cells)"]
    cla_bars = [abs(gs["L5"]["CL*A"]), abs(gs["L6"]["CL*A"]), abs(gs["L7"]["CL*A"]), abs(opt["final"]["CL*A"])]
    cda_bars = [gs["L5"]["CD*A"], gs["L6"]["CD*A"], gs["L7"]["CD*A"], opt["final"]["CD*A"]]
    bx = np.arange(len(labels))
    w = 0.35
    b1 = ax2.bar(bx - w / 2, cla_bars, width=w, color="#2563eb", label="|CL*A| Downforce (m^2)")
    b2 = ax2.bar(bx + w / 2, cda_bars, width=w, color="#f97316", label="CD*A Drag (m^2)")
    for rect in b1:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.005, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1e40af")
    for rect in b2:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.005, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#9a3412")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(0, 0.31)
    ax2.set_ylabel("Force Area (m^2)")
    ax2.set_title("Baseline Grid Refinement vs. Adjoint Optimized Wing")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=8.5)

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


def main() -> int:
    outs = [make_drivaer_figure(), make_front_wing_figure(), make_gpu_scaling_figure()]
    for p in outs:
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
