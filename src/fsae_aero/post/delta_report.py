"""Automated A/B Styling & Aero Delta Report generator (Markdown + JSON)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def generate_ab_delta_report(
    delta_data: dict[str, Any],
    out_dir: str | Path,
    *,
    title: str = "A/B 气动改型对比分析报告 (Aero Delta Report)",
    lang: str = "zh",
    tolerance_ranking: list[dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    """Write delta_report.md and delta_report.json covering KPIs, waterfall, Cd(x), wake, tolerances."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    payload = dict(delta_data)
    if tolerance_ranking is not None:
        payload["tolerance_ranking"] = tolerance_ranking

    json_path = out_path / "delta_report.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    zh = lang.lower().startswith("zh")
    sig = "YES (超越 2sigma 噪声带)" if payload.get("statistically_significant", True) else "NO (落入统计误差带)"
    if not zh:
        sig = "YES" if payload.get("statistically_significant", True) else "NO"

    lines = [
        f"# {title}",
        "",
        "## 1. 总览与置信度 (Executive Summary)" if zh else "## 1. Executive Summary",
        "",
        f"- **Baseline $C_d$**: `{payload['Cd_A']:.5f}` | **Variant $C_d$**: `{payload['Cd_B']:.5f}`",
        f"- **$\\Delta C_d$**: `{payload['delta_Cd']:+.5f}` (`{payload['delta_counts']:+.2f} counts`)",
        f"- **统计置信判断 ($2\\sigma={payload.get('combined_2sigma_Cd', 0.0):.5f}$)**: {sig}",
    ]
    if "wltp_r154_pass" in payload:
        lines.append(
            f"- **WLTP R154 偏差校核**: `|{payload['wltp_r154_delta_cda_err_m2']:.5f}| m^2 <= 0.015 m^2` -> "
            + ("PASS" if payload["wltp_r154_pass"] else "FAIL")
        )

    lines += [
        "",
        "## 2. 分部件阻力瀑布拆解 (Component Waterfall)" if zh else "## 2. Component Breakdown",
        "",
        "| 部件 Part | $\\Delta C_{d,p}$ | $\\Delta C_{d,f}$ | $\\Delta C_d$ | 贡献 (counts) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in payload.get("waterfall", []):
        lines.append(
            f"| `{row['part']}` | {row['delta_Cd_p']:+.5f} | {row['delta_Cd_f']:+.5f} | {row['delta_Cd']:+.5f} | {row['delta_counts']:+.2f} |"
        )

    cum_c = payload.get("delta_counts_cumulative", [])
    xs = payload.get("x_stations", [])
    if cum_c and xs:
        peak_idx = int(max(range(len(cum_c)), key=lambda idx: abs(cum_c[idx])))
        lines += [
            "",
            "## 3. 纵向累积变化 $\\Delta C_d(x)$ 关键截面" if zh else "## 3. Cumulative Delta Cd(x)",
            "",
            f"- 最大变化截面 `x = {xs[peak_idx]:.3f} m` (`{cum_c[peak_idx]:+.2f} counts`)，末端累积 `{cum_c[-1]:+.2f} counts`。",
        ]

    if "wake_delta" in payload:
        wd = payload["wake_delta"]
        lines += [
            "",
            "## 4. 远场尾迹微阻力 ($C_{dl}$ / Maskell 涡阻) 分解" if zh else "## 4. Far-Field Wake Delta",
            "",
            f"- $\\Delta C_{{d,\\text{{wake}}}} = {wd['delta_Cd_wake']:+.5f}$ ($\\Delta C_{{d,\\text{{pt-loss}}}} = {wd['delta_Cd_pt_loss']:+.5f}$, $\\Delta C_{{d,\\text{{vortex}}}} = {wd['delta_Cd_maskell_vortex']:+.5f}$)",
        ]

    if tolerance_ranking:
        lines += [
            "",
            "## 5. 公差敏感性排序 (Tolerance Sensitivity Ranking)" if zh else "## 5. Tolerance Sensitivity Ranking",
            "",
            "| 几何/装配公差项 Mode | 单位敏感度 $\\partial C_d/\\partial\\delta$ | 标准差 $\\sigma$ | $1\\sigma$ 影响 |",
            "|---|---:|---:|---:|",
        ]
        for item in tolerance_ranking:
            lines.append(
                f"| `{item['mode']}` | {item['sensitivity_per_unit']:+.4f} | {item['std_dev']:.4f} | {item['one_sigma_impact']:.5f} |"
            )

    md_path = out_path / "delta_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, json_path
