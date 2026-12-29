"""Four standard FSAE dynamic aero-vehicle simulation workflows & reporting."""

from __future__ import annotations

from html import escape
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..physics.dynamic_vehicle import (
    DynamicAeroMap,
    NewmarkWingFSI,
    SevenDOFVehicleSimulator,
    VehicleParams,
)

MANEUVERS = (
    "braking_dive",
    "skidpad_cornering",
    "drs_straight_braking",
    "curb_buffeting_fsi",
)


def _run_braking_dive(sim: SevenDOFVehicleSimulator) -> dict[str, Any]:
    """30 -> 0 m/s threshold braking at -1.5 g with ground-effect hysteresis."""
    v0 = 30.0
    decel = 1.5 * 9.81
    t_brake = 0.20
    t_stop = v0 / decel + t_brake

    def ctrl(t: float, _st: np.ndarray) -> dict[str, float]:
        if t < t_brake:
            # Ramp brake pressure smoothly over 0.2 s
            frac = 0.5 * (1.0 - math.cos(math.pi * t / t_brake))
            ax = -decel * frac
            speed = max(0.0, v0 - decel * (0.5 * t))
        else:
            ax = -decel
            speed = max(0.0, v0 - decel * (t - 0.5 * t_brake))
        return {"speed": speed, "ax": ax, "ay": 0.0, "yaw_rate": 0.0, "drs_cmd": 0.0}

    res = sim.simulate(duration_s=t_stop, dt=0.001, control_fn=ctrl, sample_stride=20)
    s = res["series"]
    dt_s = np.diff([r["t"] for r in s])
    v_mid = 0.5 * (np.array([r["speed"] for r in s[:-1]]) + np.array([r["speed"] for r in s[1:]]))
    distance_m = float(np.sum(v_mid * dt_s))
    hf_vals = [r["h_f_mm"] for r in s]
    hr_vals = [r["h_r_mm"] for r in s]
    bal_vals = [r["front_balance_pct"] for r in s]
    cla_vals = [r["CLA"] for r in s]
    # Hysteresis loop area in (h_f_mm, CLA) plane via shoelace formula
    x = np.asarray(hf_vals, dtype=float)
    y = np.asarray(cla_vals, dtype=float)
    hyst_area = 0.5 * float(abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])))
    min_hf = float(min(hf_vals))
    return {
        "name": "Braking Dive (30 -> 0 m/s, -1.5 g)",
        "kpis": {
            "braking_distance_m": round(distance_m, 3),
            "min_hf_mm": round(min_hf, 3),
            "max_hr_mm": round(float(max(hr_vals)), 3),
            "max_pitch_deg": round(float(max(r["pitch_deg"] for r in s)), 3),
            "max_balance_shift_pct": round(float(max(bal_vals) - bal_vals[0]), 3),
            "hysteresis_loop_area": round(hyst_area, 4),
            "porpoising_risk": bool(min_hf <= 1000.0 * sim.aero.h_stall_m * 1.1),
        },
        "series": s,
    }


def _run_skidpad_cornering(
    sim: SevenDOFVehicleSimulator,
    *,
    cfd_cornering_check: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """FSAE Skidpad (R_c = 9.125 m) transient turn-in + steady curved-flow limit."""
    veh = sim.v
    aero = sim.aero
    r_c = 9.125
    m_tot = veh.total_mass
    # Solve steady cornering limit iteratively: v = sqrt((mu*m*g + F_y) / (m/R - 0.5*mu*rho*CLA_corner))
    cla_corner = aero.cla0 * (1.0 - aero.cornering_loss_skidpad)
    v_skid = 12.0
    for _ in range(15):
        out = aero.evaluate_instant(
            speed=v_skid,
            h_f_m=veh.h_f0,
            h_r_m=veh.h_r0,
            pitch_rad=0.0,
            roll_rad=math.radians(1.2),
            yaw_rate=v_skid / r_c,
            x_sep=1.0,
            drs_eff=0.0,
            vehicle=veh,
        )
        cla_corner = out["CLA"]
        fy_aero = out["F_side_N"]
        denom = max(m_tot / r_c - 0.5 * veh.mu_tire * veh.rho * cla_corner, 1.0)
        v_skid = math.sqrt((veh.mu_tire * m_tot * 9.81 + fy_aero) / denom)
    skidpad_time_s = (2.0 * math.pi * r_c) / max(v_skid, 1.0)

    def ctrl(t: float, _st: np.ndarray) -> dict[str, float]:
        ramp = min(1.0, t / 0.35)
        v_cur = v_skid
        yaw_rate = ramp * v_cur / r_c
        ay = ramp * (v_cur**2) / r_c
        return {"speed": v_cur, "ax": 0.0, "ay": ay, "yaw_rate": yaw_rate, "drs_cmd": 0.0}

    res = sim.simulate(duration_s=2.0, dt=0.001, control_fn=ctrl, sample_stride=20)
    s = res["series"]
    retention = s[-1]["CLA"] / max(aero.cla0, 1e-6)
    kpis: dict[str, Any] = {
        "skidpad_radius_m": r_c,
        "v_max_mps": round(v_skid, 3),
        "skidpad_time_s": round(skidpad_time_s, 3),
        "lateral_g": round((v_skid**2 / r_c) / 9.81, 3),
        "cornering_retention_ratio": round(float(retention), 4),
        "roll_deg": round(float(max(abs(r["roll_deg"]) for r in s)), 3),
        "balance_shift_pct": round(float(s[-1]["front_balance_pct"] - s[0]["front_balance_pct"]), 3),
    }
    if cfd_cornering_check is not None:
        kpis["cfd_mrf_force_x_N"] = round(float(cfd_cornering_check["force_x_N"]), 4)
        kpis["cfd_mrf_force_y_N"] = round(float(cfd_cornering_check["force_y_N"]), 4)
        kpis["cfd_mrf_force_z_N"] = round(float(cfd_cornering_check["force_z_N"]), 4)
    return {
        "name": "Skidpad Curved-Flow Cornering (R = 9.125 m)",
        "kpis": kpis,
        "series": s,
    }


def _run_drs_straight_braking(sim: SevenDOFVehicleSimulator) -> dict[str, Any]:
    """Straight acceleration with DRS open -> closing 0.25 s before braking."""
    v = 18.0
    t_close = 1.60
    t_brake = 1.85
    duration = 3.20

    # First run baseline WITHOUT DRS to measure exact trap-speed & drag savings
    def ctrl_drs(t: float, _st: np.ndarray) -> dict[str, float]:
        if t < t_close:
            return {"speed": min(31.5, 18.0 + 7.5 * t), "ax": 7.5, "ay": 0.0, "yaw_rate": 0.0, "drs_cmd": 1.0}
        if t < t_brake:
            return {"speed": 30.0, "ax": 0.0, "ay": 0.0, "yaw_rate": 0.0, "drs_cmd": 0.0}
        dt_b = t - t_brake
        return {"speed": max(4.0, 30.0 - 14.7 * dt_b), "ax": -14.7, "ay": 0.0, "yaw_rate": 0.0, "drs_cmd": 0.0}

    res = sim.simulate(duration_s=duration, dt=0.001, control_fn=ctrl_drs, sample_stride=20)
    s = res["series"]
    drs_open_rows = [r for r in s if 0.4 <= r["t"] <= t_close]
    pre_brake_row = min(s, key=lambda r: abs(r["t"] - t_brake))
    min_cda = min(r["CDA"] for r in drs_open_rows)
    drag_red_pct = 100.0 * (sim.aero.cda0 - min_cda) / max(sim.aero.cda0, 1e-6)
    recovery_rows = [r for r in s if r["t"] >= t_close and r["drs_eff"] <= 0.15]
    recovery_lag_s = (recovery_rows[0]["t"] - t_close) if recovery_rows else sim.aero.tau_drs * 2.0
    # Speed gain estimate from reduced aero drag impulse over acceleration window
    avg_drag_save_n = 0.5 * sim.v.rho * (24.0**2) * (sim.aero.cda0 - min_cda)
    trap_gain_mps = avg_drag_save_n * t_close / sim.v.total_mass
    return {
        "name": "Transient DRS Actuation + Braking Recovery",
        "kpis": {
            "drag_reduction_pct": round(float(drag_red_pct), 2),
            "recovery_lag_s": round(float(recovery_lag_s), 3),
            "trap_speed_gain_mps": round(float(trap_gain_mps), 3),
            "downforce_at_brake_pct": round(
                float(100.0 * pre_brake_row["CLA"] / max(sim.aero.cla0, 1e-6)), 2
            ),
        },
        "series": s,
    }


def _run_curb_buffeting_fsi(
    sim: SevenDOFVehicleSimulator,
    *,
    static_200n_deflection_m: float = 0.005,
) -> dict[str, Any]:
    """25 mm curb strike at 20 m/s + St=0.20 vortex buffeting -> Newmark wing FSI."""
    v_curb = 20.0
    bump_h = 0.025
    bump_len = 0.45
    t_front = 0.30
    t_rear = t_front + sim.v.wheelbase / v_curb
    t_dur = bump_len / v_curb

    def half_sine(t: float, t0: float) -> tuple[float, float]:
        if t0 <= t <= t0 + t_dur:
            ph = math.pi * (t - t0) / t_dur
            return bump_h * math.sin(ph), (bump_h * math.pi / t_dur) * math.cos(ph)
        return 0.0, 0.0

    def ctrl(t: float, _st: np.ndarray) -> dict[str, float]:
        zf, vzf = half_sine(t, t_front)
        zr, vzr = half_sine(t, t_rear)
        return {
            "speed": v_curb,
            "ax": 0.0,
            "ay": 0.0,
            "yaw_rate": 0.0,
            "drs_cmd": 0.0,
            "z_road": (zf, zf, zr, zr),
            "vz_road": (vzf, vzf, vzr, vzr),
        }

    res = sim.simulate(duration_s=1.20, dt=0.001, control_fn=ctrl, sample_stride=5)
    s = res["series"]
    t_arr = np.array([r["t"] for r in s], dtype=float)
    f_down = np.array([r["F_downforce_N"] for r in s], dtype=float)
    # Front-wing modal force share (~32% of full car downforce) + Strouhal wake buffeting (f = 0.20 * V / D_char)
    f_shed_hz = 0.20 * v_curb / 0.18
    f_wing = 0.32 * f_down * (1.0 + 0.08 * np.sin(2.0 * math.pi * f_shed_hz * t_arr))
    newmark = NewmarkWingFSI(static_200n_deflection_m=static_200n_deflection_m)
    fsi = newmark.solve(t_arr, f_wing)
    min_clr_mm = min(r["h_f_mm"] for r in s) - fsi["peak_wing_droop_mm"] * 0.35
    return {
        "name": "Curb Strike + St=0.20 Buffeting Newmark FSI",
        "kpis": {
            "tlv_rms_pct": round(float(res["tlv_rms_pct"]), 3),
            "wing_freq_hz": round(float(fsi["natural_freq_hz"]), 2),
            "static_wing_droop_mm": round(float(fsi["static_wing_droop_mm"]), 3),
            "peak_wing_droop_mm": round(float(fsi["peak_wing_droop_mm"]), 3),
            "dynamic_amplification_factor": round(float(fsi["dynamic_amplification_factor"]), 3),
            "min_ground_clearance_mm": round(float(min_clr_mm), 3),
        },
        "series": s,
        "wing_deflection_mm": fsi["deflection_mm"],
    }


def run_dynamic_suite(
    baseline_kpis: dict[str, Any] | None = None,
    *,
    maneuver: str = "all",
    vehicle: VehicleParams | None = None,
    static_200n_deflection_m: float = 0.005,
    cfd_cornering_check: dict[str, Any] | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run requested FSAE dynamic maneuvers and optionally write reports."""
    if maneuver != "all" and maneuver not in MANEUVERS:
        raise ValueError(f"Unknown maneuver '{maneuver}'; expected 'all' or one of {MANEUVERS}")

    veh = vehicle or VehicleParams()
    aero = DynamicAeroMap.from_baseline_kpis(baseline_kpis)
    sim = SevenDOFVehicleSimulator(veh, aero)

    selected = MANEUVERS if maneuver == "all" else (maneuver,)
    results: dict[str, Any] = {}
    for m in selected:
        if m == "braking_dive":
            results[m] = _run_braking_dive(sim)
        elif m == "skidpad_cornering":
            results[m] = _run_skidpad_cornering(sim, cfd_cornering_check=cfd_cornering_check)
        elif m == "drs_straight_braking":
            results[m] = _run_drs_straight_braking(sim)
        elif m == "curb_buffeting_fsi":
            results[m] = _run_curb_buffeting_fsi(
                sim, static_200n_deflection_m=static_200n_deflection_m
            )

    payload: dict[str, Any] = {
        "calibrated_from": {
            "CLA0": aero.cla0,
            "CDA0": aero.cda0,
            "front_balance0_pct": aero.front_balance0,
        },
        "maneuvers": results,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "dynamic_results.json"
        md_path = out / "dynamic_report.md"
        html_path = out / "dynamic_report.html"
        json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        md_lines = ["# IntellAero-FSAE Dynamic Aerodynamics Report", ""]
        html_parts = [
            "<!doctype html><html lang='en'><meta charset='utf-8'>",
            "<title>IntellAero-FSAE Dynamic Aerodynamics Report</title>",
            "<style>body{max-width:68rem;margin:2rem auto;font:15px/1.5 system-ui,sans-serif;color:#1e293b}table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid #cbd5e1;padding:6px 10px;text-align:left}th{background:#173952;color:#fff}</style>",
            "<body><h1>IntellAero-FSAE Dynamic Aerodynamics Report</h1>",
        ]
        for key, item in results.items():
            md_lines.extend([f"## {item['name']} (`{key}`)", "", "| Metric | Value |", "|---|---|"])
            html_parts.append(f"<h2>{escape(item['name'])}</h2><table><tr><th>Metric</th><th>Value</th></tr>")
            for mk, mv in item["kpis"].items():
                md_lines.append(f"| {mk} | {mv} |")
                html_parts.append(f"<tr><td>{escape(str(mk))}</td><td>{escape(str(mv))}</td></tr>")
            md_lines.append("")
            html_parts.append("</table>")
        html_parts.append("</body></html>")
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        html_path.write_text("\n".join(html_parts) + "\n", encoding="utf-8")
        payload["files"] = {
            "json": str(json_path),
            "markdown": str(md_path),
            "html": str(html_path),
        }
    return payload
