"""Phase 1A: Fast Aero-to-Vehicle-Dynamics bridge and multi-solver AeroMap exporters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import savemat

from ..physics.dynamic_vehicle import DynamicAeroMap, VehicleParams


@dataclass
class AeroMapTable:
    """Canonical ISO 8855 4D AeroMap lookup tensor for Vehicle Dynamics handoff."""

    schema_version: str
    coord_system: str
    ref_length_L_m: float
    ref_area_A_m2: float
    ref_origin_m: list[float]
    axes: dict[str, list[float]]
    tensors: dict[str, np.ndarray]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "coord_system": self.coord_system,
            "ref_length_L_m": float(self.ref_length_L_m),
            "ref_area_A_m2": float(self.ref_area_A_m2),
            "ref_origin_m": [float(v) for v in self.ref_origin_m],
            "axes": {k: [float(x) for x in v] for k, v in self.axes.items()},
            "tensors": {k: np.asarray(v, dtype=float).round(6).tolist() for k, v in self.tensors.items()},
        }


def build_aeromap_table(
    baseline_kpis: dict[str, Any] | list[dict[str, Any]] | None = None,
    *,
    wheelbase: float = 1.55,
    ref_area: float = 1.10,
    speed: float = 25.0,
) -> AeroMapTable:
    """Build a regular 4D (h_f_mm, h_r_mm, yaw_deg, roll_deg) ISO 8855 AeroMapTable."""
    if isinstance(baseline_kpis, list) and baseline_kpis:
        kpis = baseline_kpis[0]
    elif isinstance(baseline_kpis, dict):
        kpis = baseline_kpis
    else:
        kpis = {"CL*A": -3.20, "CD*A": 1.25, "%Front": 47.0}

    aero = DynamicAeroMap.from_baseline_kpis(kpis)
    veh = VehicleParams(wheelbase=wheelbase, l_f=0.5 * wheelbase, l_r=0.5 * wheelbase)

    hf_ax = np.array([20.0, 30.0, 40.0], dtype=float)
    hr_ax = np.array([25.0, 35.0, 45.0], dtype=float)
    yaw_ax = np.array([0.0, 5.0, 10.0], dtype=float)
    roll_ax = np.array([0.0, 1.5, 3.0], dtype=float)
    shape = (len(hf_ax), len(hr_ax), len(yaw_ax), len(roll_ax))

    cla_f = np.zeros(shape, dtype=float)
    cla_r = np.zeros(shape, dtype=float)
    cda = np.zeros(shape, dtype=float)
    cya = np.zeros(shape, dtype=float)
    cmxa = np.zeros(shape, dtype=float)
    cmya = np.zeros(shape, dtype=float)
    cmza = np.zeros(shape, dtype=float)
    pct_front = np.zeros(shape, dtype=float)

    q = 0.5 * veh.rho * (speed**2)
    for i, hf_mm in enumerate(hf_ax):
        for j, hr_mm in enumerate(hr_ax):
            pitch_rad = math.atan2((hr_mm - hf_mm) * 0.001, wheelbase)
            for k, yaw_deg in enumerate(yaw_ax):
                yaw_rad = math.radians(yaw_deg)
                for l_idx, roll_deg in enumerate(roll_ax):
                    roll_rad = math.radians(roll_deg)
                    # Equivalent yaw_rate proxy from sideslip beta at reference speed
                    yaw_rate_proxy = (speed / 15.0) * math.sin(yaw_rad)
                    x_sep = aero.separation_equilibrium(hf_mm * 0.001)
                    out = aero.evaluate_instant(
                        speed=speed,
                        h_f_m=hf_mm * 0.001,
                        h_r_m=hr_mm * 0.001,
                        pitch_rad=pitch_rad,
                        roll_rad=roll_rad,
                        yaw_rate=yaw_rate_proxy,
                        x_sep=x_sep,
                        drs_eff=0.0,
                        vehicle=veh,
                    )
                    cla_tot = out["CLA"]
                    bal = out["front_balance_pct"]
                    f_split = cla_tot * (bal / 100.0)
                    r_split = cla_tot - f_split
                    side_area = out["F_side_N"] / q + 0.08 * yaw_deg * (np.pi / 180.0)
                    # Directional restoring yaw moment Cmz*A & roll moment Cmx*A
                    cla_f[i, j, k, l_idx] = f_split
                    cla_r[i, j, k, l_idx] = r_split
                    cda[i, j, k, l_idx] = out["CDA"]
                    cya[i, j, k, l_idx] = side_area
                    cmya[i, j, k, l_idx] = (out["M_y_aero_Nm"] / q) / max(wheelbase, 1e-6)
                    cmxa[i, j, k, l_idx] = -0.18 * side_area * veh.h_cg / max(wheelbase, 1e-6)
                    cmza[i, j, k, l_idx] = 0.065 * math.radians(yaw_deg)
                    pct_front[i, j, k, l_idx] = bal

    return AeroMapTable(
        schema_version="1.0",
        coord_system="ISO_8855",
        ref_length_L_m=float(wheelbase),
        ref_area_A_m2=float(ref_area),
        ref_origin_m=[0.5 * float(wheelbase), 0.0, 0.0],
        axes={
            "h_f_mm": hf_ax.tolist(),
            "h_r_mm": hr_ax.tolist(),
            "yaw_deg": yaw_ax.tolist(),
            "roll_deg": roll_ax.tolist(),
        },
        tensors={
            "CLA_f": cla_f,
            "CLA_r": cla_r,
            "CDA": cda,
            "CYA": cya,
            "CMxA": cmxa,
            "CMyA": cmya,
            "CMzA": cmza,
            "pct_front": pct_front,
        },
    )


def compute_vd_sensitivities(table: AeroMapTable) -> dict[str, float]:
    """Compute axle-split downforce, CoP, pitch/heave and yaw stability derivatives."""
    L = table.ref_length_L_m
    A = max(table.ref_area_A_m2, 1e-9)
    hf = np.asarray(table.axes["h_f_mm"], dtype=float)
    hr = np.asarray(table.axes["h_r_mm"], dtype=float)
    yaw = np.asarray(table.axes["yaw_deg"], dtype=float)

    cla_tot = table.tensors["CLA_f"] + table.tensors["CLA_r"]
    bal = table.tensors["pct_front"]
    i0 = min(1, len(hf) - 1)
    j0 = min(1, len(hr) - 1)

    cla_nom = float(cla_tot[i0, j0, 0, 0])
    cla_f_nom = float(table.tensors["CLA_f"][i0, j0, 0, 0])
    cla_r_nom = float(table.tensors["CLA_r"][i0, j0, 0, 0])
    cda_nom = float(table.tensors["CDA"][i0, j0, 0, 0])
    bal_nom = float(bal[i0, j0, 0, 0])
    x_cop = float(L * (1.0 - bal_nom / 100.0))

    # Central sensitivities on (h_f, h_r) grid in mm -> m or deg
    d_cla_dhf = float(np.gradient(cla_tot[:, j0, 0, 0], hf)[i0]) if len(hf) > 1 else 0.0
    d_cla_dhr = float(np.gradient(cla_tot[i0, :, 0, 0], hr)[j0]) if len(hr) > 1 else 0.0
    d_bal_dhf = float(np.gradient(bal[:, j0, 0, 0], hf)[i0]) if len(hf) > 1 else 0.0
    d_bal_dhr = float(np.gradient(bal[i0, :, 0, 0], hr)[j0]) if len(hr) > 1 else 0.0
    # 1 deg nose-down pitch corresponds to L*pi/180 * 1000 mm change across axles
    mm_per_deg = L * (math.pi / 180.0) * 1000.0
    s_bal_pitch = 0.5 * mm_per_deg * (d_bal_dhr - d_bal_dhf)

    if len(yaw) > 1:
        dyaw = max(float(yaw[1] - yaw[0]), 1e-6)
        cn_beta = float((table.tensors["CMzA"][i0, j0, 1, 0] - table.tensors["CMzA"][i0, j0, 0, 0]) / dyaw) / A
        cy_beta = float((table.tensors["CYA"][i0, j0, 1, 0] - table.tensors["CYA"][i0, j0, 0, 0]) / dyaw) / A
    else:
        cn_beta, cy_beta = 0.0, 0.0

    return {
        "CLA_total": round(cla_nom, 4),
        "CLA_f": round(cla_f_nom, 4),
        "CLA_r": round(cla_r_nom, 4),
        "CDA": round(cda_nom, 4),
        "pct_front": round(bal_nom, 2),
        "x_CoP_m": round(x_cop, 4),
        "dCLA_dhf_per_mm": round(d_cla_dhf, 5),
        "dCLA_dhr_per_mm": round(d_cla_dhr, 5),
        "d_pct_front_dpitch_deg": round(s_bal_pitch, 3),
        "Cn_beta_per_deg": round(cn_beta, 5),
        "Cy_beta_per_deg": round(cy_beta, 5),
    }


def compute_cooling_pareto(
    mdot_kg_s: float,
    cda_open: float,
    cda_blanked: float,
    *,
    v_face_normal: np.ndarray | None = None,
    area_rad_m2: float = 0.06,
    rho: float = 1.225,
    speed: float = 30.0,
) -> dict[str, float]:
    """Quantify radiator mass-flow vs cooling-drag Pareto & face uniformity gamma_u."""
    delta_cda = float(cda_open - cda_blanked)
    mass_flux_ratio = float(mdot_kg_s) / max(rho * speed * area_rad_m2, 1e-9)
    drag_ratio = delta_cda / max(area_rad_m2, 1e-9)
    eta_cool = mass_flux_ratio / max(abs(drag_ratio), 1e-6)
    if v_face_normal is not None and len(v_face_normal):
        vn = np.asarray(v_face_normal, dtype=float)
        v_mean = float(np.mean(vn))
        gamma_u = 1.0 - float(np.mean(np.abs(vn - v_mean))) / max(2.0 * abs(v_mean), 1e-9)
        gamma_u = min(max(gamma_u, 0.0), 1.0)
    else:
        gamma_u = 1.0
    return {
        "mdot_rad_kg_s": round(float(mdot_kg_s), 4),
        "delta_CDA_cool": round(delta_cda, 5),
        "cooling_efficiency_eta": round(float(eta_cool), 4),
        "uniformity_gamma_u": round(float(gamma_u), 4),
    }


def export_carmaker(table: AeroMapTable, path: Path | str) -> Path:
    """Export ISO 8855 IPG CarMaker Vehicle InfoFile (.car) Aero.Coeff block."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    A = max(table.ref_area_A_m2, 1e-9)
    hf = table.axes["h_f_mm"]
    hr = table.axes["h_r_mm"]
    yaw = table.axes["yaw_deg"]
    i0, j0 = min(1, len(hf) - 1), min(1, len(hr) - 1)
    cla = table.tensors["CLA_f"] + table.tensors["CLA_r"]
    lines = [
        "#INFOFILE1.1 - IntellAero-FSAE AeroMap for IPG CarMaker",
        f"Aero.Area = {table.ref_area_A_m2:.4f}",
        f"Aero.Length = {table.ref_length_L_m:.4f}",
        f"Aero.pos = {table.ref_origin_m[0]:.4f} {table.ref_origin_m[1]:.4f} {table.ref_origin_m[2]:.4f}",
        "Aero.Coeff:",
        "#   Yaw[deg]        Cx          Cy          Cz         Cmx         Cmy         Cmz",
    ]
    for k, y_deg in enumerate(yaw):
        cx = float(table.tensors["CDA"][i0, j0, k, 0]) / A
        cy = float(table.tensors["CYA"][i0, j0, k, 0]) / A
        cz = -float(cla[i0, j0, k, 0]) / A  # ISO 8855 downforce < 0
        cmx = float(table.tensors["CMxA"][i0, j0, k, 0]) / A
        cmy = float(table.tensors["CMyA"][i0, j0, k, 0]) / A
        cmz = float(table.tensors["CMzA"][i0, j0, k, 0]) / A
        lines.append(f"\t{y_deg:7.2f}\t{cx:10.5f}\t{cy:10.5f}\t{cz:10.5f}\t{cmx:10.5f}\t{cmy:10.5f}\t{cmz:10.5f}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _teimorbit_2d_block(name: str, x_vals: list[float], z_vals: list[float], data: np.ndarray) -> list[str]:
    lines = [f"[{name}]", "(XY_DATA)", f" {0.0:10.3f} " + " ".join(f"{z:10.4f}" for z in z_vals)]
    for i, x in enumerate(x_vals):
        lines.append(f" {x:10.4f} " + " ".join(f"{float(data[i, j]):10.5f}" for j in range(len(z_vals))))
    lines.append("")
    return lines


def export_vigrade_aer(table: AeroMapTable, path: Path | str) -> Path:
    """Export VI-Grade VI-CarRealTime TeimOrbit (.aer) motorsport axle-split blocks."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    hf = table.axes["h_f_mm"]
    hr = table.axes["h_r_mm"]
    yaw = table.axes["yaw_deg"]
    lines = [
        "$---------------------------------------------------------------------MDI_HEADER",
        "[MDI_HEADER]",
        " FILE_TYPE = 'aer'",
        " FILE_VERSION = 1.0",
        " FILE_FORMAT = 'ASCII'",
        "[UNITS]",
        " LENGTH = 'mm'",
        " ANGLE = 'deg'",
        " FORCE = 'N'",
        "",
    ]
    lines.extend(_teimorbit_2d_block("FRONT_DOWNFORCE", hf, hr, table.tensors["CLA_f"][:, :, 0, 0]))
    lines.extend(_teimorbit_2d_block("REAR_DOWNFORCE", hf, hr, table.tensors["CLA_r"][:, :, 0, 0]))
    lines.extend(_teimorbit_2d_block("DRAG", hf, hr, table.tensors["CDA"][:, :, 0, 0]))
    lines.extend(_teimorbit_2d_block("SIDE_FORCE", hf, hr, table.tensors["CYA"][:, :, 0, 0]))
    lines.extend(_teimorbit_2d_block("YAW_MOMENT", hf, hr, table.tensors["CMzA"][:, :, 0, 0]))
    lines.append("[YAW_CORRECTION]")
    lines.append("{ yaw_deg cla_scale cda_scale }")
    cla0 = max(float(table.tensors["CLA_f"][0, 0, 0, 0] + table.tensors["CLA_r"][0, 0, 0, 0]), 1e-6)
    cda0 = max(float(table.tensors["CDA"][0, 0, 0, 0]), 1e-6)
    for k, y_deg in enumerate(yaw):
        c_k = float(table.tensors["CLA_f"][0, 0, k, 0] + table.tensors["CLA_r"][0, 0, k, 0])
        d_k = float(table.tensors["CDA"][0, 0, k, 0])
        lines.append(f" {y_deg:8.2f} {c_k/cla0:10.5f} {d_k/cda0:10.5f}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_adams_aer(table: AeroMapTable, path: Path | str) -> Path:
    """Export Adams/Car TeimOrbit (.aer) AKISPL-ready spline blocks."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    hf = table.axes["h_f_mm"]
    hr = table.axes["h_r_mm"]
    A = max(table.ref_area_A_m2, 1e-9)
    cz = -(table.tensors["CLA_f"][:, :, 0, 0] + table.tensors["CLA_r"][:, :, 0, 0]) / A
    cx = table.tensors["CDA"][:, :, 0, 0] / A
    cmy = table.tensors["CMyA"][:, :, 0, 0] / A
    lines = [
        "[MDI_HEADER]",
        " FILE_TYPE = 'aer'",
        " FILE_VERSION = 2.0",
        " FILE_FORMAT = 'ASCII'",
        "[UNITS]",
        " LENGTH = 'mm'",
        " ANGLE = 'deg'",
        "",
    ]
    lines.extend(_teimorbit_2d_block("CX_MAP", hf, hr, cx))
    lines.extend(_teimorbit_2d_block("CZ_MAP", hf, hr, cz))
    lines.extend(_teimorbit_2d_block("CMY_MAP", hf, hr, cmy))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_simulink_mat(table: AeroMapTable, path: Path | str) -> Path:
    """Export MATLAB / Simulink 4D LookupTable (.mat) dictionary."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "coord_system": table.coord_system,
        "ref_length_L_m": table.ref_length_L_m,
        "ref_area_A_m2": table.ref_area_A_m2,
        "h_f_mm": np.asarray(table.axes["h_f_mm"], dtype=float),
        "h_r_mm": np.asarray(table.axes["h_r_mm"], dtype=float),
        "yaw_deg": np.asarray(table.axes["yaw_deg"], dtype=float),
        "roll_deg": np.asarray(table.axes["roll_deg"], dtype=float),
        **{k: np.asarray(v, dtype=float) for k, v in table.tensors.items()},
    }
    savemat(str(out), payload)
    return out


_VALID_VD_FORMATS = ("all", "carmaker", "vigrade", "adams", "mat")


def export_vd_bundle(
    table: AeroMapTable, output_dir: Path | str, fmt: str = "all"
) -> dict[str, str]:
    """Export ISO 8855 JSON plus selected CarMaker (.car), VI-Grade (.aer), Adams (.aer), and Simulink (.mat) files."""
    if fmt not in _VALID_VD_FORMATS:
        raise ValueError(f"Unsupported VD format {fmt!r}; expected one of {_VALID_VD_FORMATS}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "aeromap_iso8855.json"
    json_path.write_text(json.dumps(table.to_json_dict(), indent=2) + "\n", encoding="utf-8")
    exported: dict[str, str] = {"json": str(json_path)}
    if fmt in ("all", "carmaker"):
        exported["carmaker"] = str(export_carmaker(table, out / "carmaker_aero.car"))
    if fmt in ("all", "vigrade"):
        exported["vigrade"] = str(export_vigrade_aer(table, out / "vigrade_aero.aer"))
    if fmt in ("all", "adams"):
        exported["adams"] = str(export_adams_aer(table, out / "adams_car_aero.aer"))
    if fmt in ("all", "mat"):
        exported["simulink_mat"] = str(export_simulink_mat(table, out / "simulink_aeromap.mat"))
    return exported
