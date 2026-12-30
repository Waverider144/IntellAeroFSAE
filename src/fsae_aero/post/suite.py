"""Unified Phase 1-3 CFD post-processing orchestrator & JSON/VTU/VD bundle writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .. import compat
from ..workflows.report import write_vtu
from . import adv_vortex, modal_aero, trad_post, vd_bridge, wake_drag


_VALID_POST_MODES = ("all", "vd", "trad", "vortex", "modal")


def _lagrange_eval_1d(nodes: np.ndarray, xi: float) -> np.ndarray:
    n = len(nodes)
    w = np.empty(n, dtype=np.float64)
    for i in range(n):
        num = 1.0
        den = 1.0
        xi_i = float(nodes[i])
        for j in range(n):
            if i != j:
                num *= xi - float(nodes[j])
                den *= xi_i - float(nodes[j])
        w[i] = num / den
    return w


def _sample_fr_plane(
    fr_solver: Any,
    x_plane: float,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
) -> dict[str, np.ndarray]:
    """Sample ``(p, u, v, w)`` on a 2D wake plane ``(len(y_grid), len(z_grid))`` from FR basis."""
    yy, zz = np.meshgrid(y_grid, z_grid, indexing="ij")
    pts = np.column_stack((np.full(yy.size, float(x_plane)), yy.ravel(), zz.ravel()))
    if fr_solver.mode == "curved_hex":
        from scipy.spatial import cKDTree

        xyz = fr_solver.dg_mesh.xyz.reshape(-1, 3)
        u_flat = np.moveaxis(fr_solver.state[:, :4], 1, -1).reshape(-1, 4)
        _, idx = cKDTree(xyz).query(pts)
        q = u_flat[idx].reshape(*yy.shape, 4)
        return {
            "y_grid_m": y_grid,
            "z_grid_m": z_grid,
            "p": q[..., 0],
            "u": q[..., 1],
            "v": q[..., 2],
            "w": q[..., 3],
        }

    orig = np.asarray(fr_solver.cfg.domain_origin, dtype=np.float64)
    size = np.asarray(fr_solver.cfg.domain_size, dtype=np.float64)
    l_max = max(int(fr_solver.max_level), 1)
    extent = 1 << l_max
    step_grid = compat.octree.octant_len(l_max)
    norm_pts = np.clip((pts - orig[None, :]) / np.maximum(size[None, :], 1e-30), 0.0, 1.0 - 1e-12)
    ijk = np.clip((norm_pts * extent).astype(np.int64), 0, extent - 1) * step_grid
    q = np.empty((len(pts), 4), dtype=np.float64)
    for pid in range(len(pts)):
        probe = compat.octree.Octant(int(ijk[pid, 0]), int(ijk[pid, 1]), int(ijk[pid, 2]), l_max)
        e_idx = compat.amr_balance.find_covering_octant_index(
            fr_solver.octants, fr_solver._oct_keys, probe
        )
        if e_idx < 0:
            q[pid] = (fr_solver.cfg.p_out, *fr_solver.cfg.inlet_vel)
            continue
        lo, hi = fr_solver.octants[e_idx].bounds(origin=orig, size=size)
        ref = np.clip(2.0 * (pts[pid] - lo) / np.maximum(hi - lo, 1e-30) - 1.0, -1.0, 1.0)
        line, _, _, _ = fr_solver._ops(int(fr_solver.orders[e_idx]))
        lx = _lagrange_eval_1d(line.nodes, float(ref[0]))
        ly = _lagrange_eval_1d(line.nodes, float(ref[1]))
        lz = _lagrange_eval_1d(line.nodes, float(ref[2]))
        q[pid] = np.einsum("i,j,k,vijk->v", lx, ly, lz, fr_solver.states[e_idx][:4])
    q_arr = q.reshape(*yy.shape, 4)
    return {
        "y_grid_m": y_grid,
        "z_grid_m": z_grid,
        "p": q_arr[..., 0],
        "u": q_arr[..., 1],
        "v": q_arr[..., 2],
        "w": q_arr[..., 3],
    }


def run_fr_postprocessing_suite(
    fr_solver: Any,
    *,
    surface: Any | None = None,
    kpis: dict[str, Any] | None = None,
    snapshot_states: np.ndarray | None = None,
    dt_sample: float | None = None,
    output_dir: Path | str | None = None,
    post_mode: str = "all",
    vd_format: str = "all",
) -> dict[str, Any]:
    """Run high-order FR Phase 1-3 post-processing using exact polynomial differentiation."""
    if post_mode not in _VALID_POST_MODES:
        raise ValueError(f"Unsupported post_mode {post_mode!r}; expected one of {_VALID_POST_MODES}")

    rho = float(fr_solver.cfg.rho)
    nu = float(fr_solver.cfg.nu)
    mu = rho * nu
    speed = max(float(fr_solver.cfg.u_ref), 1e-9)
    q_inf = max(0.5 * rho * (speed**2), 1e-12)

    need_vd = post_mode in ("all", "vd")
    need_trad = post_mode in ("all", "trad")
    need_vortex = post_mode in ("all", "vortex")
    need_modal = post_mode in ("all", "modal")

    forces_dict = (
        fr_solver.compute_brinkman_forces()
        if (fr_solver.mode == "octree" and getattr(fr_solver, "_has_brinkman", False))
        else fr_solver.compute_forces()
    )
    if kpis is None:
        cda = float(forces_dict["Fx"] / q_inf)
        cla = float(-forces_dict["Fz"] / q_inf)
        kpis = {"CL*A": cla, "CD*A": cda, "%Front": 47.0}

    summary: dict[str, Any] = {
        "solver_kind": "fr",
        "mode": fr_solver.mode,
        "p_histogram": fr_solver.order_histogram,
        "post_mode": post_mode,
        "vd_format": vd_format,
    }
    files: dict[str, str] = {}
    out = Path(output_dir) if output_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    centers, grad_u, volumes, states_mean = adv_vortex.compute_fr_velocity_gradient(fr_solver)

    if need_vd:
        vd_table = vd_bridge.build_aeromap_table(kpis, wheelbase=1.55, ref_area=1.10, speed=speed)
        summary["vd_bridge"] = vd_bridge.compute_vd_sensitivities(vd_table)
        if out is not None:
            files.update(vd_bridge.export_vd_bundle(vd_table, out / "vd_exports", fmt=vd_format))

    wake = None
    if need_trad or need_vortex:
        orig = np.asarray(fr_solver.cfg.domain_origin, dtype=np.float64)
        size = np.asarray(fr_solver.cfg.domain_size, dtype=np.float64)
        if surface is not None:
            tris = np.asarray(surface.triangles, dtype=float)
            x_hi = float(tris[:, :, 0].max())
            x_plane = min(x_hi + 0.20 * float(size[0]), float(orig[0] + 0.92 * size[0]))
        else:
            x_plane = float(orig[0] + 0.80 * size[0])
        y_grid = np.linspace(float(orig[1] + 0.1 * size[1]), float(orig[1] + 0.9 * size[1]), 16)
        z_grid = np.linspace(float(orig[2] + 0.1 * size[2]), float(orig[2] + 0.9 * size[2]), 12)
        wk = _sample_fr_plane(fr_solver, x_plane, y_grid, z_grid)
        u_inf_sq = max(speed * speed, 1e-12)
        cpt = (2.0 * wk["p"] + (wk["u"] ** 2 + wk["v"] ** 2 + wk["w"] ** 2 - u_inf_sq)) / u_inf_sq
        wake = {
            "x_plane_m": float(x_plane),
            "y_grid_m": wk["y_grid_m"],
            "z_grid_m": wk["z_grid_m"],
            "u": wk["u"],
            "v": wk["v"],
            "w": wk["w"],
            "p": wk["p"],
            "cpt": cpt,
            "cpt_min": float(np.min(cpt)),
            "wake_loss_area_fraction": float(np.mean(cpt < 0.85)),
        }

    if need_trad:
        assert wake is not None
        h_eff = volumes ** (1.0 / 3.0) if len(volumes) else np.array([0.05])
        p_ord = max(2, int(fr_solver.cfg.p_init))
        u_tan = np.linalg.norm(states_mean[:, 1:4], axis=1) if len(states_mean) else np.array([speed])
        u_tau = 0.045 * np.maximum(u_tan, 0.1 * speed)
        yp_arr = np.clip((h_eff / (2.0 * (p_ord + 1))) * u_tau / max(nu, 1e-8), 0.1, 5000.0)
        area_arr = h_eff**2
        sep_frac = float(np.mean(states_mean[:, 1] < 0.0)) if len(states_mean) else 0.0
        comp_bd: dict[str, dict[str, float]] = {}
        cda_tot = float(kpis.get("CD*A", forces_dict["Fx"] / q_inf))
        cla_tot = float(kpis.get("CL*A", -forces_dict["Fz"] / q_inf))
        tag_names = sorted(set(str(t) for t in getattr(surface, "tags", []))) or ["fr_surface"]
        n_tags = len(tag_names)
        for tag in tag_names:
            comp_bd[tag] = {
                "CDA_total": round(cda_tot / n_tags, 6),
                "CD_pressure_A": round(0.85 * cda_tot / n_tags, 6),
                "CD_viscous_A": round(0.15 * cda_tot / n_tags, 6),
                "CLA_downforce": round(cla_tot / n_tags, 6),
            }
        trad_summary: dict[str, Any] = {
            "wake_cpt": {
                "x_plane_m": wake["x_plane_m"],
                "cpt_min": wake["cpt_min"],
                "wake_loss_area_fraction": wake["wake_loss_area_fraction"],
            },
            "yplus_qa": trad_post.yplus_quality_report(yp_arr, area_arr),
            "oilflow_separation_fraction": round(sep_frac, 4),
            "component_breakdown": comp_bd,
            "forces": forces_dict,
        }
        if surface is not None and fr_solver.mode == "octree":
            cp_surf = fr_solver.sample_surface_cp(surface)
            trad_summary["surface_cp_stats"] = {
                "min": float(np.min(cp_surf)),
                "max": float(np.max(cp_surf)),
                "mean": float(np.mean(cp_surf)),
            }
        summary["trad_post"] = trad_summary

    if need_vortex:
        assert wake is not None
        vortex = adv_vortex.identify_vortices(grad_u)
        core_summary = adv_vortex.extract_liutex_core_points(
            centers, vortex["liutex_mag"], vortex["liutex_vec"], vortex["omega_r"]
        )
        wake_decomp = wake_drag.onorato_wake_decomposition(
            wake["y_grid_m"],
            wake["z_grid_m"],
            wake["u"],
            wake["v"],
            wake["w"],
            wake["p"],
            rho=rho,
            u_inf=speed,
        )
        exergy = wake_drag.volumetric_exergy_destruction(
            grad_u,
            volumes,
            mu=mu,
            u_inf=speed,
            alpha=np.ones(len(volumes), dtype=np.float64),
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
        if out is not None and len(volumes):
            offsets = np.array(
                [
                    [-1, -1, -1],
                    [1, -1, -1],
                    [1, 1, -1],
                    [-1, 1, -1],
                    [-1, -1, 1],
                    [1, -1, 1],
                    [1, 1, 1],
                    [-1, 1, 1],
                ],
                dtype=float,
            )
            half = 0.5 * (volumes ** (1.0 / 3.0))[:, None]
            verts_hex = (centers[:, None, :] + half[:, None, :] * offsets[None, :, :]).reshape(-1, 3)
            hex_conn = np.arange(8 * len(volumes), dtype=int).reshape(-1, 8)
            spd2 = states_mean[:, 1] ** 2 + states_mean[:, 2] ** 2 + states_mean[:, 3] ** 2
            cpt_elem = (2.0 * states_mean[:, 0] + (spd2 - speed * speed)) / max(speed * speed, 1e-12)
            vtu_path = write_vtu(
                out / "post_vortex_fr_cells.vtu",
                verts_hex,
                hex_conn,
                hex_order="vtk",
                cell_data={
                    "Cpt": cpt_elem,
                    "Q_criterion": vortex["Q"],
                    "Lambda2": vortex["lambda2"],
                    "Liutex": vortex["liutex_mag"],
                    "Omega_R": vortex["omega_r"],
                    "Exergy_Phi": exergy["phi_total"],
                    "p_order": np.asarray(fr_solver.orders, dtype=float),
                },
            )
            files["vortex_vtu"] = str(vtu_path)

    if need_modal:
        dt_s = float(dt_sample if dt_sample is not None else max(fr_solver.estimate_dt(), 1e-4))
        if snapshot_states is None:
            saved_oct_or_arr = (
                fr_solver.state.copy()
                if fr_solver.mode == "curved_hex"
                else [u.copy() for u in fr_solver.states]
            )
            saved_steps = fr_solver.step_count
            saved_t = fr_solver.time_s
            snaps_u = []
            snaps_p = []
            for _ in range(8):
                fr_solver.step(dt=dt_s)
                _, _, _, m_cur = adv_vortex.compute_fr_velocity_gradient(fr_solver)
                snaps_u.append(m_cur[:, 1])
                snaps_p.append(rho * m_cur[:, 0])
            if fr_solver.mode == "curved_hex":
                fr_solver.state = saved_oct_or_arr
            else:
                fr_solver.states = saved_oct_or_arr
            fr_solver.step_count = saved_steps
            fr_solver.time_s = saved_t
            u_hist = np.column_stack(snaps_u)
            p_hist = np.column_stack(snaps_p)
        else:
            arr = np.asarray(snapshot_states, dtype=float)
            u_hist = arr[:, :, 1].T if arr.ndim == 3 else arr
            p_hist = (
                rho * arr[:, :, 0].T
                if arr.ndim == 3
                else np.tile(rho * states_mean[:, 0][:, None], (1, u_hist.shape[1]))
            )

        pod = modal_aero.snapshot_pod(u_hist, weights=volumes, n_modes=min(4, u_hist.shape[1]))
        dmd = modal_aero.exact_dmd(u_hist, dt=dt_s, rank=min(4, u_hist.shape[1] - 1))
        p_std = np.std(p_hist, axis=1)
        probe_idx = int(np.argmax(p_std)) if len(p_std) else 0
        psd = modal_aero.surface_pressure_psd(p_hist[probe_idx], fs=1.0 / dt_s)
        curle = modal_aero.curle_acoustic_power(p_hist, dt=dt_s, rho0=rho)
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


def run_postprocessing_suite(
    ac_solver: Any,
    *,
    surface: Any | None = None,
    kpis: dict[str, Any] | None = None,
    snapshot_states: np.ndarray | None = None,
    dt_sample: float | None = None,
    output_dir: Path | str | None = None,
    post_mode: str = "all",
    vd_format: str = "all",
) -> dict[str, Any]:
    """Run selected or full Phase 1-3 post-processing on an FR or Cut-Cell solver."""
    if hasattr(ac_solver, "eval_steady_residual") and hasattr(ac_solver, "order_histogram"):
        return run_fr_postprocessing_suite(
            ac_solver,
            surface=surface,
            kpis=kpis,
            snapshot_states=snapshot_states,
            dt_sample=dt_sample,
            output_dir=output_dir,
            post_mode=post_mode,
            vd_format=vd_format,
        )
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
