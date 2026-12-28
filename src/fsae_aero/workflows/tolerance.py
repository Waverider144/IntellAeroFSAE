"""3D manufacturing-tolerance sensitivity, workshop defect tornado, and zone maps."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .report import write_vtu


@dataclass(frozen=True)
class WorkshopDefectMode:
    """Linearized physical manufacturing or assembly deviation mode."""

    name: str
    label: str
    unit: str
    sigma: float
    dX_per_unit: np.ndarray
    d_stiff_per_unit: float = 0.0


def _vertex_normals_and_areas(
    vertices: np.ndarray, triangles: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute area-weighted unit vertex normals, lumped areas, and triangle areas."""
    v = np.asarray(vertices, dtype=float)
    tri = np.asarray(triangles, dtype=int)
    a, b, c = v[tri].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    tri_area = 0.5 * np.linalg.norm(cross, axis=1)
    v_normal = np.zeros_like(v)
    v_area = np.zeros(len(v), dtype=float)
    face_vec = 0.5 * cross
    for k in range(3):
        np.add.at(v_normal, tri[:, k], face_vec)
        np.add.at(v_area, tri[:, k], tri_area / 3.0)
    norms = np.linalg.norm(v_normal, axis=1, keepdims=True)
    unit_n = np.divide(
        v_normal, np.maximum(norms, 1e-30), out=np.zeros_like(v_normal), where=norms > 0
    )
    return unit_n, v_area, tri_area


def compute_surface_tolerance_map(
    vertices: np.ndarray,
    triangles: np.ndarray,
    dJ_dX: np.ndarray,
    baseline_value: float,
    *,
    perf_budget_pct: float = 1.0,
    patch_area_m2: float = 2.5e-3,
    red_mm: float = 0.5,
    yellow_mm: float = 2.0,
    cap_mm: float = 10.0,
) -> dict[str, Any]:
    """Convert nodal coupled sensitivity dJ/dX into allowable normal tolerance (mm)."""
    if perf_budget_pct <= 0 or patch_area_m2 <= 0 or not (0 < red_mm < yellow_mm <= cap_mm):
        raise ValueError("invalid tolerance thresholds or patch area")
    v = np.asarray(vertices, dtype=float)
    tri = np.asarray(triangles, dtype=int)
    grad = np.asarray(dJ_dX, dtype=float)
    if grad.shape != v.shape:
        raise ValueError("dJ_dX shape must match vertices")
    unit_n, v_area, tri_area = _vertex_normals_and_areas(v, tri)
    g_n = np.sum(grad * unit_n, axis=1)
    # Sensitivity density per unit surface area per mm of normal offset.
    s_n = 0.001 * g_n / np.maximum(v_area, 1e-12)
    delta_j_allow = (perf_budget_pct / 100.0) * max(abs(float(baseline_value)), 1e-12)
    allowable_mm = np.clip(
        delta_j_allow / np.maximum(np.abs(s_n) * patch_area_m2, 1e-30),
        0.05,
        cap_mm,
    )
    zone_code = np.where(
        allowable_mm < red_mm, 2, np.where(allowable_mm < yellow_mm, 1, 0)
    )
    cell_allowable_mm = allowable_mm[tri].min(axis=1)
    cell_zone_code = zone_code[tri].max(axis=1)
    total_area = float(np.maximum(tri_area.sum(), 1e-30))
    red_pct = float(100.0 * tri_area[cell_zone_code == 2].sum() / total_area)
    yellow_pct = float(100.0 * tri_area[cell_zone_code == 1].sum() / total_area)
    green_pct = float(100.0 * tri_area[cell_zone_code == 0].sum() / total_area)
    peak_idx = int(np.argmax(np.abs(s_n)))
    return {
        "perf_budget_pct": float(perf_budget_pct),
        "patch_area_m2": float(patch_area_m2),
        "red_mm": float(red_mm),
        "yellow_mm": float(yellow_mm),
        "cap_mm": float(cap_mm),
        "red_area_pct": red_pct,
        "yellow_area_pct": yellow_pct,
        "green_area_pct": green_pct,
        "min_allowable_mm": float(allowable_mm.min()),
        "p10_allowable_mm": float(np.percentile(allowable_mm, 10)),
        "median_allowable_mm": float(np.median(allowable_mm)),
        "peak_sensitivity_m2_per_mm_m2": float(np.abs(s_n[peak_idx])),
        "peak_location_m": v[peak_idx].tolist(),
        "normal_sensitivity_per_mm": s_n,
        "allowable_tolerance_mm": allowable_mm,
        "zone_code": zone_code,
        "cell_allowable_tolerance_mm": cell_allowable_mm,
        "cell_zone_code": cell_zone_code,
    }


def build_workshop_defects(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    stiffness_factor: float = 1.0,
) -> list[WorkshopDefectMode]:
    """Build standard FSAE hand-layup / workshop deviation modes."""
    v = np.asarray(vertices, dtype=float)
    tri = np.asarray(triangles, dtype=int)
    unit_n, _, _ = _vertex_normals_and_areas(v, tri)
    x_min, x_max = float(v[:, 0].min()), float(v[:, 0].max())
    chord = max(x_max - x_min, 1e-6)
    x_pivot = x_min + 0.25 * chord
    z_pivot = float(v[:, 2].mean())
    y_span = max(float(np.abs(v[:, 1]).max()), 1e-6)
    deg = np.pi / 180.0

    dx_pitch = np.zeros_like(v)
    dx_pitch[:, 0] = deg * (v[:, 2] - z_pivot)
    dx_pitch[:, 2] = -deg * (v[:, 0] - x_pivot)

    dx_height = np.zeros_like(v)
    dx_height[:, 2] = 0.001

    dx_thick = 0.001 * unit_n

    span_weight = np.abs(v[:, 1]) / y_span
    dx_twist = dx_pitch * span_weight[:, None]

    x_norm = (v[:, 0] - x_min) / chord
    edge_weight = np.exp(-((x_norm - 0.0) / 0.12) ** 2) + np.exp(
        -((x_norm - 1.0) / 0.12) ** 2
    )
    dx_edge = 0.001 * edge_weight[:, None] * unit_n

    return [
        WorkshopDefectMode(
            "pitch_rigging_deg",
            "Mounting pitch rigging error",
            "deg",
            1.0,
            dx_pitch,
        ),
        WorkshopDefectMode(
            "ride_height_mm",
            "Bracket vertical ride-height error",
            "mm",
            2.0,
            dx_height,
        ),
        WorkshopDefectMode(
            "surface_thickness_mm",
            "Hand-layup surface thickness offset",
            "mm",
            1.0,
            dx_thick,
        ),
        WorkshopDefectMode(
            "spanwise_twist_deg",
            "Cure warp spanwise twist",
            "deg",
            1.0,
            dx_twist,
        ),
        WorkshopDefectMode(
            "le_te_bluntness_mm",
            "LE/TE hand-sanding edge deviation",
            "mm",
            1.0,
            dx_edge,
        ),
        WorkshopDefectMode(
            "laminate_stiffness_pct",
            "Hand-layup CFRP stiffness scatter",
            "%",
            20.0,
            np.zeros_like(v),
            0.01 * float(stiffness_factor),
        ),
    ]


def evaluate_workshop_defects(
    model: Any,
    x: np.ndarray,
    defects: list[WorkshopDefectMode],
    *,
    responses: tuple[str, ...] = ("CL*A", "CD*A", "%Front"),
    verify_top_k: int = 2,
    verify_scale: float = 0.05,
) -> tuple[dict[str, float], list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Compute adjoint tornado sensitivities, 3-sigma envelopes, and spot checks."""
    baseline, _ = model(np.asarray(x, dtype=float), compute_grad=True)
    s_grads = model.last_surface_gradients
    k_grads = model.last_stiffness_gradients
    rows: list[dict[str, Any]] = []
    for mode in defects:
        sens = {}
        sigma1 = {}
        for resp in responses:
            val = float(
                np.vdot(s_grads[resp], mode.dX_per_unit)
                + k_grads[resp] * mode.d_stiff_per_unit
            )
            sens[resp] = val
            sigma1[resp] = abs(val) * mode.sigma
        base_cla = max(abs(float(baseline["CL*A"])), 1e-12)
        rows.append(
            {
                "name": mode.name,
                "label": mode.label,
                "unit": mode.unit,
                "sigma": mode.sigma,
                "sensitivity_per_unit": sens,
                "delta_1sigma": sigma1,
                "cla_1sigma_pct": float(100.0 * sigma1["CL*A"] / base_cla),
            }
        )
    rows.sort(key=lambda r: r["delta_1sigma"]["CL*A"], reverse=True)

    envelopes: dict[str, dict[str, float]] = {}
    for resp in responses:
        var = sum(r["delta_1sigma"][resp] ** 2 for r in rows)
        s1 = float(np.sqrt(var))
        base = float(baseline[resp])
        envelopes[resp] = {
            "baseline": base,
            "sigma_1": s1,
            "sigma_3": 3.0 * s1,
            "low_3sigma": base - 3.0 * s1,
            "high_3sigma": base + 3.0 * s1,
            "rel_3sigma_pct": float(100.0 * 3.0 * s1 / max(abs(base), 1e-12)),
        }

    if verify_top_k > 0 and verify_scale > 0:
        s = model.solver
        mode_by_name = {m.name: m for m in defects}
        base_ref = s.reference.copy()
        base_u_s = s.u_s.copy()
        base_rho = s.wing.rho_elem.copy()
        (base_stiff,) = model.param.eval_structure(np.asarray(x, dtype=float))
        try:
            for row in rows[:verify_top_k]:
                mode = mode_by_name[row["name"]]
                eps = float(verify_scale * mode.sigma)
                trial_ref = base_ref + eps * mode.dX_per_unit
                if trial_ref[:, 2].min() <= 1e-4:
                    eps = -eps
                    trial_ref = base_ref + eps * mode.dX_per_unit
                s.reference = trial_ref
                trial_stiff = max(base_stiff + eps * mode.d_stiff_per_unit, 0.05)
                s.wing.rho_elem[:] = model.density * trial_stiff ** (
                    1.0 / s.wing.solid.penal
                )
                s.u_s[:] = base_u_s
                s.rebuild(s.reference + s.mapper.map_displacement(s.u_s), s.fluid)
                pert = s.forward(None, model.remaining())
                actual = float(pert["kpis"]["CL*A"] - baseline["CL*A"])
                pred = float(eps * row["sensitivity_per_unit"]["CL*A"])
                row["nonlinear_check"] = {
                    "eps": eps,
                    "linear_pred_dCLA": pred,
                    "nonlinear_actual_dCLA": actual,
                    "rel_diff": float(
                        abs(actual - pred) / max(abs(actual), abs(pred), 1e-12)
                    ),
                }
        finally:
            s.reference = base_ref
            s.u_s[:] = base_u_s
            s.wing.rho_elem[:] = base_rho
            s.rebuild(s.reference + s.mapper.map_displacement(s.u_s), s.fluid)

    return baseline, rows, envelopes


def write_tolerance_report(
    folder: Path,
    vertices: np.ndarray,
    triangles: np.ndarray,
    surface_map: dict[str, Any],
    tornado: list[dict[str, Any]],
    envelopes: dict[str, dict[str, float]],
    *,
    title: str = "3D Manufacturing Tolerance & Workshop Sensitivity",
) -> dict[str, str]:
    """Export VTU tolerance zones, SVG tornado/zone charts, and Markdown report."""
    folder.mkdir(parents=True, exist_ok=True)
    vtu_path = write_vtu(
        folder / "tolerance.vtu",
        vertices,
        triangles,
        point_data={
            "allowable_tolerance_mm": surface_map["allowable_tolerance_mm"],
            "normal_sensitivity_per_mm": surface_map["normal_sensitivity_per_mm"],
            "zone_code": surface_map["zone_code"].astype(float),
        },
        cell_data={
            "cell_allowable_tolerance_mm": surface_map["cell_allowable_tolerance_mm"],
            "cell_zone_code": surface_map["cell_zone_code"].astype(float),
        },
    )

    x, y, z = vertices.T
    u = x + 0.42 * y
    v = z + 0.22 * y
    scale = min(660.0 / max(np.ptp(u), 1e-6), 215.0 / max(np.ptp(v), 1e-6))
    pts = np.column_stack((40.0 + scale * (u - u.min()), 295.0 - scale * (v - v.min())))
    palette = {2: "#d93829", 1: "#e6a817", 0: "#2a8f5c"}
    labels = {2: "RED (<0.5 mm)", 1: "YELLOW (0.5-2.0 mm)", 0: "GREEN (>=2.0 mm)"}
    cell_zone = surface_map["cell_zone_code"]
    cell_tol = surface_map["cell_allowable_tolerance_mm"]
    polygons = []
    for idx in y[triangles].mean(1).argsort()[::-1]:
        zc = int(cell_zone[idx])
        coords = " ".join(f"{a:.2f},{b:.2f}" for a, b in pts[triangles[idx]])
        polygons.append(
            f'<polygon points="{coords}" fill="{palette[zc]}" fill-opacity="0.88">'
            f"<title>{labels[zc]} · allow ±{cell_tol[idx]:.2f} mm</title></polygon>"
        )
    map_svg = folder / "tolerance_map.svg"
    map_svg.write_text(
        f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 355">
<rect width="760" height="355" fill="#f5f7fa"/>
<g font-family="sans-serif" fill="#17324c">
<text x="36" y="38" font-size="20" font-weight="bold">{escape(title)}</text>
<g stroke="#19334d" stroke-width="0.45">
{chr(10).join(polygons)}
</g>
<text x="36" y="334" font-size="14">
  <tspan fill="#d93829">■ Red {surface_map['red_area_pct']:.1f}%</tspan>   ·   
  <tspan fill="#b88008">■ Yellow {surface_map['yellow_area_pct']:.1f}%</tspan>   ·   
  <tspan fill="#2a8f5c">■ Green {surface_map['green_area_pct']:.1f}%</tspan>   ·   
  min ±{surface_map['min_allowable_mm']:.2f} mm
</text>
</g></svg>
"""
    )

    max_pct = max([r["cla_1sigma_pct"] for r in tornado] + [1e-6])
    bars = []
    for k, row in enumerate(tornado):
        y0 = 64 + k * 38
        w = 360.0 * row["cla_1sigma_pct"] / max_pct
        bars.append(
            f'<text x="24" y="{y0 + 18}" font-size="13" fill="#17324c">{escape(row["label"])} (±{row["sigma"]:g} {escape(row["unit"])})</text>'
            f'<rect x="330" y="{y0 + 4}" width="{max(w, 2.0):.1f}" height="20" rx="3" fill="#176da4"/>'
            f'<text x="{338 + max(w, 2.0):.1f}" y="{y0 + 18}" font-size="13" fill="#17324c">{row["cla_1sigma_pct"]:.2f}%</text>'
        )
    tornado_svg = folder / "tornado.svg"
    h_svg = 90 + 38 * len(tornado)
    tornado_svg.write_text(
        f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {h_svg}">
<rect width="760" height="{h_svg}" fill="#f5f7fa"/>
<text x="24" y="36" font-family="sans-serif" font-size="19" font-weight="bold" fill="#17324c">Workshop Error Tornado (1-sigma |ΔCL·A| %)</text>
<g font-family="sans-serif">{chr(10).join(bars)}</g>
</svg>
"""
    )

    md_lines = [
        f"# {title}",
        "",
        "## Surface Allowable Tolerance Zones",
        "",
        f"- Performance budget per local patch (`{surface_map['patch_area_m2']*1e4:.1f} cm²`): **±{surface_map['perf_budget_pct']:.2f}%**",
        f"- Red (`< {surface_map['red_mm']} mm`): **{surface_map['red_area_pct']:.1f}%** area",
        f"- Yellow (`{surface_map['red_mm']}–{surface_map['yellow_mm']} mm`): **{surface_map['yellow_area_pct']:.1f}%** area",
        f"- Green (`>= {surface_map['yellow_mm']} mm`): **{surface_map['green_area_pct']:.1f}%** area",
        f"- Minimum allowable tolerance: **±{surface_map['min_allowable_mm']:.3f} mm** (10th percentile **±{surface_map['p10_allowable_mm']:.3f} mm**)",
        "",
        "![Surface tolerance zone map](tolerance_map.svg)",
        "",
        "## Workshop Defect Tornado Ranking",
        "",
        "| Rank | Defect Mode | 1-sigma | |ΔCL·A| (m²) | |ΔCL·A| (%) | |ΔCD·A| (m²) | |Δ%Front| |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(tornado, 1):
        d1 = r["delta_1sigma"]
        md_lines.append(
            f"| {rank} | {r['label']} | ±{r['sigma']:g} {r['unit']} | {d1['CL*A']:.4e} | {r['cla_1sigma_pct']:.3f}% | {d1['CD*A']:.4e} | {d1['%Front']:.4f} |"
        )
    md_lines.extend(["", "![Workshop tornado chart](tornado.svg)", "", "## 3-Sigma Envelopes", ""])
    md_lines.append("| Response | Baseline | 3-sigma (±) | 3-sigma Rel (%) | Range |")
    md_lines.append("|---|---:|---:|---:|---|")
    for resp, env in envelopes.items():
        md_lines.append(
            f"| {resp} | {env['baseline']:.5g} | {env['sigma_3']:.4e} | {env['rel_3sigma_pct']:.2f}% | [{env['low_3sigma']:.5g}, {env['high_3sigma']:.5g}] |"
        )
    checked = [r for r in tornado if "nonlinear_check" in r]
    if checked:
        md_lines.extend(["", "## Top-K Nonlinear Spot Checks", "", "| Defect Mode | Step | Linear ΔCL·A | Nonlinear ΔCL·A | Rel Diff |", "|---|---:|---:|---:|---:|"])
        for r in checked:
            nc = r["nonlinear_check"]
            md_lines.append(
                f"| {r['label']} | {nc['eps']:g} {r['unit']} | {nc['linear_pred_dCLA']:.4e} | {nc['nonlinear_actual_dCLA']:.4e} | {100*nc['rel_diff']:.2f}% |"
            )
    md_lines.extend(["", "[Open 3D tolerance cloud in ParaView](tolerance.vtu)", ""])
    md_path = folder / "tolerance_report.md"
    md_path.write_text("\n".join(md_lines))
    return {
        "markdown": str(md_path),
        "map_svg": str(map_svg),
        "tornado_svg": str(tornado_svg),
        "vtu": str(vtu_path),
    }


def run_tolerance_analysis(
    cfg: dict[str, Any],
    plan: dict[str, Any],
    backend: str = "native_cpu",
    *,
    perf_budget_pct: float = 1.0,
    verify_top_k: int = 2,
    output: Path | str | None = None,
    max_wall_sec: float | None = None,
) -> dict[str, Any]:
    """Run coupled FSI-AD 3D manufacturing tolerance sensitivity analysis."""
    from . import optimization

    start = perf_counter()
    model, x, _ = optimization.problem(cfg, plan, backend, max_wall_sec)
    if max_wall_sec is not None:
        model.deadline = start + max_wall_sec
    if not model.grad_enabled():
        raise ValueError("tolerance sensitivity requires --diff adjoint")
    (stiff,) = model.param.eval_structure(x)
    s = model.solver
    defects = build_workshop_defects(s.reference, s.triangles, stiffness_factor=stiff)
    baseline, tornado, envelopes = evaluate_workshop_defects(
        model, x, defects, verify_top_k=verify_top_k
    )
    surface_map = compute_surface_tolerance_map(
        s.reference,
        s.triangles,
        model.last_surface_gradients["CL*A"],
        baseline["CL*A"],
        perf_budget_pct=perf_budget_pct,
    )
    summary = {
        "baseline": baseline,
        "surface_tolerance": {
            k: val
            for k, val in surface_map.items()
            if not isinstance(val, np.ndarray)
        },
        "tornado": tornado,
        "envelopes": envelopes,
        "adjoint_iterations": model.iterations,
        "adjoint_residuals": model.residuals,
        "evaluations": model.evaluations,
        "seconds": perf_counter() - start,
    }
    if output is not None:
        summary["files"] = write_tolerance_report(
            Path(output),
            s.reference,
            s.triangles,
            surface_map,
            tornado,
            envelopes,
        )
    return summary
