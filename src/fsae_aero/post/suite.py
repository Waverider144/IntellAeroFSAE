"""Unified Phase 1-3 CFD post-processing orchestrator & JSON/VTU/VD bundle writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..workflows.report import write_vtu
from . import adv_vortex, modal_aero, trad_post, vd_bridge, wake_drag


_VALID_POST_MODES = ("all", "vd", "trad", "vortex", "modal")


def run_postprocessing_suite(
    ac_solver: Any,
    *,
    kpis: dict[str, Any] | None = None,
    snapshot_states: np.ndarray | None = None,
    dt_sample: float | None = None,
    output_dir: Path | str | None = None,
    post_mode: str = "all",
    vd_format: str = "all",
) -> dict[str, Any]:
    """Run selected or full Phase 1-3 post-processing on a solved CutCellACSolver."""
    if post_mode not in _VALID_POST_MODES:
        raise ValueError(f"Unsupported post_mode {post_mode!r}; expected one of {_VALID_POST_MODES}")

    m = ac_solver.mesh
    state = np.asarray(ac_solver.state, dtype=float)
    rho = float(ac_solver.rho)
    mu = float(ac_solver.mu)
    speed = float(ac_solver.speed)
    q_inf = max(0.5 * rho * (speed**2), 1e-12)
    wb = float(ac_solver.cfg.get("wheelbase", 1.55))

    need_vd = post_mode in ("all", "vd")
    need_trad = post_mode in ("all", "trad")
    need_vortex = post_mode in ("all", "vortex")
    need_modal = post_mode in ("all", "modal")

    base_forces = None
    if need_vd or need_trad:
        base_forces = ac_solver.forces(state)
        if kpis is None:
            total_f = base_forces.sum(0)
            cda = float(total_f[0] / q_inf)
            cla = float(-total_f[2] / q_inf)
            kpis = {"CL*A": cla, "CD*A": cda, "%Front": 47.0}

    summary: dict[str, Any] = {
        "post_mode": post_mode,
        "vd_format": vd_format,
    }
    files: dict[str, str] = {}
    out = Path(output_dir) if output_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    # Phase 1A: VD Bridge
    if need_vd:
        vd_table = vd_bridge.build_aeromap_table(kpis, wheelbase=wb, ref_area=1.10, speed=speed)
        summary["vd_bridge"] = vd_bridge.compute_vd_sensitivities(vd_table)
        if out is not None:
            files.update(vd_bridge.export_vd_bundle(vd_table, out / "vd_exports", fmt=vd_format))

    # Wake plane shared by Trad Cpt & Onorato Wake Drag
    wake = None
    if need_trad or need_vortex:
        x_lo, x_hi = float(m.facet_center[:, 0].min()), float(m.facet_center[:, 0].max())
        x_wake = x_hi + 0.35 * max(x_hi - x_lo, 0.25)
        wake = trad_post.wake_slice_cpt(m, state, x_plane=x_wake, rho=rho, speed=speed, ny=20, nz=16)

    # Phase 1B: Traditional CFD
    if need_trad:
        assert base_forces is not None and wake is not None
        cum_x = trad_post.cumulative_force_development(m.facet_center, base_forces, q_inf=q_inf, n_bins=48)
        shear_vals = ac_solver.shear(state)
        fp = (rho * state[m.facet_cell, 0][:, None] * m.facet_normal) * m.facet_area[:, None]
        fv = -shear_vals * m.facet_area[:, None]
        comp_breakdown = trad_post.component_force_breakdown(m.facet_tag, fp, fv, q_inf=q_inf)
        u_tau = np.sqrt(np.linalg.norm(shear_vals, axis=1) / max(rho, 1e-9))
        yplus_est = u_tau * m.facet_distance / max(mu / rho, 1e-12)
        yplus_qa = trad_post.yplus_quality_report(yplus_est, m.facet_area)
        oilflow = trad_post.surface_oilflow_separation(
            m.facet_center, m.facet_normal, shear_vals, q_inf=q_inf
        )
        summary["trad_post"] = {
            "cumulative_x": cum_x,
            "component_breakdown": comp_breakdown,
            "yplus_qa": yplus_qa,
            "wake_cpt": {
                "x_plane_m": wake["x_plane_m"],
                "cpt_min": wake["cpt_min"],
                "wake_loss_area_fraction": wake["wake_loss_area_fraction"],
            },
            "oilflow_separation_fraction": round(float(np.mean(oilflow["div_tau"] < 0.0)), 4),
        }

    # Phase 2: Liutex vortex identification & Onorato/Exergy drag decomposition
    if need_vortex:
        assert wake is not None
        grad_u = adv_vortex.compute_velocity_gradient(m, state)
        vortex = adv_vortex.identify_vortices(grad_u)
        core_summary = adv_vortex.extract_liutex_core_points(
            m.centers, vortex["liutex_mag"], vortex["liutex_vec"], vortex["omega_r"]
        )
        wake_decomp = wake_drag.onorato_wake_decomposition(
            wake["y_grid_m"], wake["z_grid_m"], wake["u"], wake["v"], wake["w"], wake["p"],
            rho=rho, u_inf=speed,
        )
        exergy = wake_drag.volumetric_exergy_destruction(
            grad_u, m.volume, mu=mu, u_inf=speed, alpha=m.alpha
        )
        summary["advanced_vortex"] = core_summary
        summary["wake_drag_exergy"] = {
            "D_profile_N": wake_decomp["D_profile_N"],
            "D_induced_N": wake_decomp["D_induced_N"],
            "D_total_wake_N": wake_decomp["D_total_wake_N"],
            "CDA_profile_m2": wake_decomp["CDA_profile_m2"],
            "CDA_induced_m2": wake_decomp["CDA_induced_m2"],
            "profile_share_pct": wake_decomp["profile_share_pct"],
            "induced_share_pct": wake_decomp["induced_share_pct"],
            "viscous_exergy_W": exergy["viscous_exergy_W"],
            "turbulent_exergy_W": exergy["turbulent_exergy_W"],
            "total_exergy_W": exergy["total_exergy_W"],
            "equivalent_drag_N": exergy["equivalent_drag_N"],
            "peak_cell_dissipation_W_m3": exergy["peak_cell_dissipation_W_m3"],
        }
        if out is not None:
            fluid_ids = np.flatnonzero(m.alpha > 0.0)
            if len(fluid_ids):
                c_xyz = m.centers[fluid_ids]
                half = 0.5 * m.dx[fluid_ids][:, None]
                offsets = np.array(
                    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
                    dtype=float,
                )
                verts_hex = (c_xyz[:, None, :] + half[:, None, :] * offsets[None, :, :]).reshape(-1, 3)
                hex_conn = np.arange(8 * len(fluid_ids), dtype=int).reshape(-1, 8)
                cpt_all = trad_post.total_pressure_coefficient(state, rho=rho, speed=speed)
                vtu_path = write_vtu(
                    out / "post_vortex_cells.vtu",
                    verts_hex,
                    hex_conn,
                    hex_order="vtk",
                    cell_data={
                        "Cpt": cpt_all[fluid_ids],
                        "Q_criterion": vortex["Q"][fluid_ids],
                        "Lambda2": vortex["lambda2"][fluid_ids],
                        "Liutex": vortex["liutex_mag"][fluid_ids],
                        "Omega_R": vortex["omega_r"][fluid_ids],
                        "Exergy_Phi": exergy["phi_total"][fluid_ids],
                    },
                )
                files["vortex_vtu"] = str(vtu_path)

    # Phase 3: POD, Exact DMD, Welch PSD & Curle acoustics
    if need_modal:
        dt_s = float(dt_sample if dt_sample is not None else max(ac_solver.dt, 1e-4))
        if snapshot_states is None:
            st_cur = state.copy()
            snaps_p = []
            snaps_u = []
            for _ in range(16):
                st_cur = st_cur + ac_solver.increment(st_cur)
                snaps_p.append(rho * st_cur[m.facet_cell, 0])
                snaps_u.append(st_cur[:, 1])
            u_hist = np.column_stack(snaps_u)
            p_surf_hist = np.column_stack(snaps_p)
        else:
            arr = np.asarray(snapshot_states, dtype=float)
            u_hist = arr[:, :, 1].T if arr.ndim == 3 else arr
            p_surf_hist = (
                rho * arr[:, m.facet_cell, 0].T
                if arr.ndim == 3
                else np.tile(rho * state[m.facet_cell, 0][:, None], (1, u_hist.shape[1]))
            )

        pod = modal_aero.snapshot_pod(u_hist, weights=m.volume, n_modes=4)
        dmd = modal_aero.exact_dmd(u_hist, dt=dt_s, rank=4)
        p_std = np.std(p_surf_hist, axis=1)
        probe_idx = int(np.argmax(p_std)) if len(p_std) else 0
        psd = modal_aero.surface_pressure_psd(p_surf_hist[probe_idx], fs=1.0 / dt_s)
        curle = modal_aero.curle_acoustic_power(p_surf_hist, dt=dt_s, rho0=rho)
        summary["modal_acoustics"] = {
            "pod_energy_ratio": pod["energy_ratio"],
            "pod_cumulative_energy": pod["cumulative_energy"],
            "dmd_frequencies_hz": dmd["frequencies_hz"][:4],
            "dmd_growth_rates": dmd["growth_rates"][:4],
            "psd_peak_freq_hz": psd["peak_freq_hz"],
            "psd_oaspl_db": psd["oaspl_db"],
            "curle_peak_Lw_db": curle["peak_Lw_db"],
            "curle_mean_Lw_db": curle["mean_Lw_db"],
        }

    summary["files"] = files
    if out is not None:
        s_path = out / "post_summary.json"
        s_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        summary["files"]["summary_json"] = str(s_path)
    return summary
