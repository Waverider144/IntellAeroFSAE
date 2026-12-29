"""Phase R4 tests: noisy coastdown regression, linear-pot CoP inversion, EV range & FSAE points LTS, CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fsae_aero.cli import main as cli_main
from fsae_aero.validation import (
    CoastdownParams,
    fit_coastdown_ab_delta,
    fit_coastdown_integral,
    fit_coastdown_paired,
    invert_linear_pots_downforce,
)
from fsae_aero.workflows.vehicle_energy_lts import (
    evaluate_ev_range_sensitivity,
    evaluate_fsae_points_sensitivity,
    wind_averaged_drag,
)


def _simulate_coastdown(
    t: np.ndarray,
    v0: float,
    f0: float,
    f1: float,
    f2: float,
    m_eff: float,
    m_test: float,
    grade: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    v = np.zeros_like(t)
    z = np.zeros_like(t)
    v[0] = v0
    g = 9.80665
    for k in range(len(t) - 1):
        dt = float(t[k + 1] - t[k])
        def _rhs(vk: float) -> float:
            return -(f0 + f1 * vk + f2 * (vk ** 2) + m_test * g * grade) / m_eff
        k1 = _rhs(v[k])
        k2 = _rhs(max(0.5, v[k] + 0.5 * dt * k1))
        v[k + 1] = max(0.5, v[k] + dt * k2)
        z[k + 1] = z[k] + 0.5 * (v[k] + v[k + 1]) * dt * grade
    return v, z


def test_coastdown_integral_paired_and_ab_delta() -> None:
    rho = 1.225
    a_ref = 2.2
    cd_true = 0.28
    c_rr = 0.012
    cla_true = 3.2
    params = CoastdownParams(
        mass_kg=270.0, a_ref=a_ref, rotational_inertia_frac=0.03, rho_meas=rho, c_rr=c_rr, cla_est=cla_true
    )
    f0_true = 32.0
    f1_true = 0.15
    # Include aero-induced rolling resistance 0.5*rho*c_rr*cla_true in quadratic coefficient
    cda_apparent_true = cd_true * a_ref + c_rr * cla_true
    f2_true = 0.5 * rho * cda_apparent_true

    t = np.linspace(0.0, 14.0, 141)  # 10 Hz realistic coastdown trace (32 -> ~12 m/s)
    v_fwd, z_fwd = _simulate_coastdown(t, 32.0, f0_true, f1_true, f2_true, params.m_eff, params.mass_kg, grade=0.004)
    v_rev, z_rev = _simulate_coastdown(t, 32.0, f0_true, f1_true, f2_true, params.m_eff, params.mass_kg, grade=-0.004)

    rng = np.random.default_rng(123)
    v_fwd_noisy = v_fwd + rng.normal(0.0, 0.08, size=len(t))
    v_rev_noisy = v_rev + rng.normal(0.0, 0.08, size=len(t))

    res_single = fit_coastdown_integral(t, v_fwd_noisy, params=params, z=z_fwd, v_window_kmh=10.0, fix_f1_zero=True)
    assert abs(res_single["CDA_m2"] - cd_true * a_ref) / (cd_true * a_ref) < 0.03

    res_paired = fit_coastdown_paired(
        (t, v_fwd_noisy), (t, v_rev_noisy), params=params, v_window_kmh=10.0, fix_f1_zero=True
    )
    assert abs(res_paired["CDA_m2"] - cd_true * a_ref) / (cd_true * a_ref) < 0.03
    assert abs(res_paired["estimated_grade_pct"] - 0.4) < 0.05

    # A/B coastdown delta
    v_a, _ = _simulate_coastdown(t, 30.0, f0_true, 0.0, 0.5 * rho * (0.30 * a_ref), params.m_eff, params.mass_kg)
    v_b, _ = _simulate_coastdown(t, 30.0, f0_true, 0.0, 0.5 * rho * (0.26 * a_ref), params.m_eff, params.mass_kg)
    ab = fit_coastdown_ab_delta((t, v_a), (t, v_b), params=CoastdownParams(mass_kg=270.0, a_ref=a_ref, rho_meas=rho, c_rr=0.0))
    assert np.isclose(ab["delta_counts"], -40.0, atol=0.5)


def test_linear_pot_downforce_and_cop_inversion() -> None:
    rho = 1.225
    cla_true = 3.45
    front_pct_true = 46.5
    mass_sprung = 220.0
    h_cg = 0.27
    L = 1.55
    k_s_f, k_s_r = 45000.0, 52000.0
    mr_f, mr_r = 0.90, 0.95

    v = np.linspace(12.0, 32.0, 21)
    ax = np.full_like(v, -1.2)  # gentle coastdown deceleration
    drag_n = 0.5 * rho * 1.30 * (v**2)
    q = 0.5 * rho * (v**2)

    f_df_f = q * cla_true * (front_pct_true / 100.0)
    f_df_r = q * cla_true * (1.0 - front_pct_true / 100.0)
    dfz_lt = (mass_sprung * ax * h_cg + drag_n * 0.35) / L
    # Real measured axle force changes under deceleration include forward load transfer
    dfz_f = f_df_f - dfz_lt
    dfz_r = f_df_r + dfz_lt
    dx_fl = 0.5 * dfz_f / (k_s_f * mr_f)
    dx_fr = 0.5 * dfz_f / (k_s_f * mr_f)
    dx_rl = 0.5 * dfz_r / (k_s_r * mr_r)
    dx_rr = 0.5 * dfz_r / (k_s_r * mr_r)

    inv = invert_linear_pots_downforce(
        v, dx_fl, dx_fr, dx_rl, dx_rr,
        k_s_f=k_s_f, k_s_r=k_s_r, mr_f=mr_f, mr_r=mr_r,
        mass_sprung=mass_sprung, h_cg=h_cg, wheelbase=L, ax=ax, drag_n=drag_n, h_cop=0.35, rho=rho,
    )
    assert abs(inv["CLA_m2"] - cla_true) / cla_true < 1e-4
    assert abs(inv["front_balance_pct"] - front_pct_true) < 0.05


def test_ev_range_wltc_cltc_fsae_points_and_cli(tmp_path: Path, capsys) -> None:
    wltc = evaluate_ev_range_sensitivity(cd=0.24, a_ref=2.35, mass_kg=2050.0, e_pack_kwh=85.0, cycle="wltc")
    cltc = evaluate_ev_range_sensitivity(cd=0.24, a_ref=2.35, mass_kg=2050.0, e_pack_kwh=85.0, cycle="cltc")
    assert 0.25 <= wltc["km_per_drag_count"] <= 1.2
    assert 0.15 <= cltc["km_per_drag_count"] < wltc["km_per_drag_count"]
    assert wltc["kwh_per_10_counts"] > 0.3 and wltc["usd_per_10_counts"] > 30.0
    cd_wa = wind_averaged_drag({0.0: 0.24, 5.0: 0.255, 10.0: 0.28})
    assert cd_wa > 0.24

    fsae = evaluate_fsae_points_sensitivity(cla=3.35, cda=1.35, mass_kg=265.0, drs_cda_drop=0.32)
    assert fsae["dPts_dCLA"] > 5.0
    assert fsae["dPts_dCDA"] < -5.0
    assert fsae["dPts_dMass"] < -0.5
    assert fsae["drs_points_gain"] > 2.0
    assert len(fsae["trackside_setup_card"]) >= 4

    # CLI checks: energy-lts & coastdown JSON
    assert cli_main(["energy-lts", "--json"]) == 0
    out_el = json.loads(capsys.readouterr().out)
    assert out_el["ok"] is True and "oem_ev" in out_el["data"] and "fsae_lts" in out_el["data"]

    cd_json = tmp_path / "cd_log.json"
    t = np.linspace(0.0, 14.0, 71)
    v, _ = _simulate_coastdown(t, 28.0, 30.0, 0.0, 0.5 * 1.225 * 1.15, 270.0 * 1.03, 270.0)
    cd_json.write_text(
        json.dumps({"params": {"mass_kg": 270.0, "a_ref": 1.10, "rho_meas": 1.225, "c_rr": 0.0}, "t": t.tolist(), "v": v.tolist()}),
        encoding="utf-8",
    )
    assert cli_main(["coastdown", str(cd_json), "--json"]) == 0
    out_cd = json.loads(capsys.readouterr().out)
    assert out_cd["ok"] is True and abs(out_cd["data"]["CDA_m2"] - 1.15) < 0.015
