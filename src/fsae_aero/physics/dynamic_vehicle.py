"""FSAE 7-DOF vehicle dynamics, Goman-Khrabrov unsteady aero, and Newmark-beta FSI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable

import numpy as np


@dataclass
class VehicleParams:
    """Literature-grounded FSAE vehicle & suspension parameters (SI units)."""

    m_s: float = 228.0
    m_u_f: float = 5.25
    m_u_r: float = 5.5
    wheelbase: float = 1.55
    l_f: float = 0.775
    l_r: float = 0.775
    track_f: float = 1.18
    track_r: float = 1.16
    h_cg: float = 0.30
    z_pc: float = 0.045
    z_rc: float = 0.035
    I_xx: float = 30.0
    I_yy: float = 105.0
    k_w_f: float = 32000.0
    k_w_r: float = 36000.0
    c_w_f: float = 2200.0
    c_w_r: float = 2400.0
    k_arb_f: float = 12000.0
    k_arb_r: float = 10000.0
    k_t: float = 95000.0
    c_t: float = 150.0
    h_f0: float = 0.030
    h_r0: float = 0.035
    mu_tire: float = 1.65
    rho: float = 1.225

    @property
    def total_mass(self) -> float:
        return self.m_s + 2.0 * self.m_u_f + 2.0 * self.m_u_r


@dataclass
class DynamicAeroMap:
    """Unsteady FSAE aero map with ground-effect hysteresis and DRS lag.

    Implements Goman-Khrabrov state-space separation dynamics:
        tau_1 * dx_sep/dt + x_sep = x0(h_eff - tau_2 * dh_eff/dt)
    and curved-flow Skidpad degradation + DRS actuation lag.
    """

    cla0: float = 3.20
    cda0: float = 1.25
    front_balance0: float = 47.0
    cop_x_ref: float = 0.0
    dcla_dhf_per_m: float = -22.0
    dcla_dpitch_per_deg: float = 0.24
    h_stall_m: float = 0.014
    stall_sharpness_m: float = 0.0045
    stall_floor: float = 0.62
    cornering_loss_skidpad: float = 0.25
    cornering_balance_shift_pct: float = 12.0
    roll_loss_per_deg2: float = 0.015
    drs_cd_reduction: float = 0.38
    drs_cl_reduction: float = 0.26
    tau_1: float = 0.035
    tau_2: float = 0.025
    tau_drs: float = 0.080
    side_force_gain: float = 0.45

    @classmethod
    def from_baseline_kpis(cls, kpis: dict[str, Any] | None) -> "DynamicAeroMap":
        """Calibrate DynamicAeroMap from solver KPIs with safe FSAE fallbacks."""
        if not kpis:
            return cls()
        cla = abs(float(kpis.get("CL*A", 3.20)))
        cda = max(0.25, abs(float(kpis.get("CD*A", 1.25))))
        # Scale small wing-only baselines cleanly or preserve full-car magnitudes
        if cla < 0.25:
            cla = max(cla * 6.0, 2.2)
            cda = max(cda * 4.0, 1.05)
        bal = float(kpis.get("%Front", 47.0))
        bal = min(max(bal, 30.0), 65.0)
        return cls(cla0=cla, cda0=cda, front_balance0=bal)

    def separation_equilibrium(self, h_eff_m: float) -> float:
        """Smooth ground-effect separation curve dropping near h_stall_m."""
        s = 1.0 / (1.0 + math.exp(-(h_eff_m - self.h_stall_m) / max(self.stall_sharpness_m, 1e-4)))
        return self.stall_floor + (1.0 - self.stall_floor) * s

    def evaluate_instant(
        self,
        *,
        speed: float,
        h_f_m: float,
        h_r_m: float,
        pitch_rad: float,
        roll_rad: float,
        yaw_rate: float,
        x_sep: float,
        drs_eff: float,
        dh_f_dt: float = 0.0,
        vehicle: VehicleParams | None = None,
    ) -> dict[str, float]:
        veh = vehicle or VehicleParams()
        v = max(float(speed), 0.0)
        pitch_deg = math.degrees(pitch_rad)
        roll_deg = math.degrees(roll_rad)
        h_ref = veh.h_f0

        # Quasi-steady CLA adjustment from front ride height & pitch attitude
        dh_f = h_f_m - h_ref
        cla_qs = self.cla0 + self.dcla_dhf_per_m * dh_f + self.dcla_dpitch_per_deg * pitch_deg
        cla_qs = max(0.35 * self.cla0, min(1.55 * self.cla0, cla_qs))

        # Curved-flow cornering degradation scaled by normalized yaw rate L * psi_dot / V
        turn_ratio = abs(yaw_rate) * veh.wheelbase / max(v, 2.0)
        skidpad_ratio = veh.wheelbase / 9.125
        curve_norm = min(1.5, turn_ratio / max(skidpad_ratio, 1e-6))
        curve_factor = max(0.60, 1.0 - self.cornering_loss_skidpad * curve_norm)
        roll_factor = max(0.85, 1.0 - self.roll_loss_per_deg2 * (roll_deg**2))

        # Apply Goman-Khrabrov separation & DRS flap effectiveness
        sep_cl = max(self.stall_floor, min(1.05, float(x_sep)))
        drs_u = max(0.0, min(1.0, float(drs_eff)))
        cla_dyn = cla_qs * curve_factor * roll_factor * sep_cl * (1.0 - self.drs_cl_reduction * drs_u)
        cda_dyn = self.cda0 * (1.0 + 0.08 * curve_norm + 0.12 * (1.0 - sep_cl)) * (
            1.0 - self.drs_cd_reduction * drs_u
        )

        # Aero balance shifts forward on nose-down pitch/low h_f, rearward in tight cornering or DRS closed
        bal = (
            self.front_balance0
            + 4.5 * pitch_deg
            - 280.0 * dh_f
            - self.cornering_balance_shift_pct * curve_norm
            + 4.0 * drs_u
        )
        bal = min(max(bal, 25.0), 72.0)

        q = 0.5 * veh.rho * (v**2)
        f_down = q * cla_dyn
        f_drag = q * cda_dyn
        # Centripetal aero side force from endplates/sharkfin during yawed cornering
        f_side = q * self.side_force_gain * min(0.6, turn_ratio) * (1.0 if yaw_rate >= 0.0 else -1.0)
        # Pitching moment relative to CG (+ nose-down torque)
        bal_frac = bal / 100.0
        f_front = bal_frac * f_down
        f_rear = (1.0 - bal_frac) * f_down
        m_y_aero = f_front * veh.l_f - f_rear * veh.l_r
        m_x_aero = 0.0
        return {
            "CLA": cla_dyn,
            "CDA": cda_dyn,
            "front_balance_pct": bal,
            "F_downforce_N": f_down,
            "F_drag_N": f_drag,
            "F_side_N": f_side,
            "M_y_aero_Nm": m_y_aero,
            "M_x_aero_Nm": m_x_aero,
        }


class SevenDOFVehicleSimulator:
    """7-DOF heave-pitch-roll + 4-wheel-hop co-simulator with unsteady aerodynamics."""

    def __init__(
        self,
        vehicle: VehicleParams | None = None,
        aero: DynamicAeroMap | None = None,
    ) -> None:
        self.v = vehicle or VehicleParams()
        self.aero = aero or DynamicAeroMap()

    def simulate(
        self,
        *,
        duration_s: float,
        dt: float = 0.001,
        control_fn: Callable[[float, np.ndarray], dict[str, float]],
        sample_stride: int = 10,
    ) -> dict[str, Any]:
        """Integrate 7-DOF suspension + unsteady aero ODE with fixed-step RK4."""
        n_steps = max(1, int(round(duration_s / dt)))
        # State: [z_s, theta, phi, z_fl, z_fr, z_rl, z_rr,
        #         vz_s, vtheta, vphi, vz_fl, vz_fr, vz_rl, vz_rr, x_sep, drs_eff]
        y = np.zeros(16, dtype=float)
        y[14] = self.aero.separation_equilibrium(self.v.h_f0)
        y[15] = float(control_fn(0.0, y).get("drs_cmd", 0.0))

        veh = self.v
        i_xx_eff = veh.I_xx + veh.m_s * max(0.0, veh.h_cg - veh.z_rc) ** 2
        i_yy_eff = veh.I_yy + veh.m_s * max(0.0, veh.h_cg - veh.z_pc) ** 2
        m_static_corner = 0.25 * veh.m_s * 9.81
        m_u_arr = np.array([veh.m_u_f, veh.m_u_f, veh.m_u_r, veh.m_u_r])
        k_w = np.array([veh.k_w_f, veh.k_w_f, veh.k_w_r, veh.k_w_r])
        c_w = np.array([veh.c_w_f, veh.c_w_f, veh.c_w_r, veh.c_w_r])

        def rhs(t_cur: float, st: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
            ctrl = control_fn(t_cur, st)
            speed = float(ctrl.get("speed", 20.0))
            ax = float(ctrl.get("ax", 0.0))
            ay = float(ctrl.get("ay", 0.0))
            yaw_rate = float(ctrl.get("yaw_rate", 0.0))
            drs_cmd = float(ctrl.get("drs_cmd", 0.0))
            z_road = np.asarray(ctrl.get("z_road", (0.0, 0.0, 0.0, 0.0)), dtype=float)
            vz_road = np.asarray(ctrl.get("vz_road", (0.0, 0.0, 0.0, 0.0)), dtype=float)

            z_s, theta, phi = st[0], st[1], st[2]
            z_u = st[3:7]
            vz_s, vtheta, vphi = st[7], st[8], st[9]
            vz_u = st[10:14]
            x_sep, drs_eff = st[14], st[15]

            z_body = np.array(
                [
                    z_s - veh.l_f * theta + 0.5 * veh.track_f * phi,
                    z_s - veh.l_f * theta - 0.5 * veh.track_f * phi,
                    z_s + veh.l_r * theta + 0.5 * veh.track_r * phi,
                    z_s + veh.l_r * theta - 0.5 * veh.track_r * phi,
                ]
            )
            vz_body = np.array(
                [
                    vz_s - veh.l_f * vtheta + 0.5 * veh.track_f * vphi,
                    vz_s - veh.l_f * vtheta - 0.5 * veh.track_f * vphi,
                    vz_s + veh.l_r * vtheta + 0.5 * veh.track_r * vphi,
                    vz_s + veh.l_r * vtheta - 0.5 * veh.track_r * vphi,
                ]
            )
            # Corner spring forces pushing UP on sprung mass
            f_susp = k_w * (z_u - z_body) + c_w * (vz_u - vz_body)

            road_f = 0.5 * (z_road[0] + z_road[1])
            road_r = 0.5 * (z_road[2] + z_road[3])
            vroad_f = 0.5 * (vz_road[0] + vz_road[1])
            h_f = max(0.002, veh.h_f0 + (z_s - veh.l_f * theta) - road_f)
            h_r = max(0.002, veh.h_r0 + (z_s + veh.l_r * theta) - road_r)
            dh_f_dt = vz_s - veh.l_f * vtheta - vroad_f

            aero_out = self.aero.evaluate_instant(
                speed=speed,
                h_f_m=h_f,
                h_r_m=h_r,
                pitch_rad=theta,
                roll_rad=phi,
                yaw_rate=yaw_rate,
                x_sep=x_sep,
                drs_eff=drs_eff,
                dh_f_dt=dh_f_dt,
                vehicle=veh,
            )

            # Lagrange equations of motion
            az_s = (float(f_susp.sum()) - aero_out["F_downforce_N"]) / veh.m_s
            pitch_susp_torque = (
                -veh.l_f * (f_susp[0] + f_susp[1]) + veh.l_r * (f_susp[2] + f_susp[3])
            )
            # Braking ax < 0 induces positive nose-down pitch moment
            pitch_inertia_torque = -veh.m_s * ax * (veh.h_cg - veh.z_pc)
            atheta = (pitch_susp_torque + pitch_inertia_torque + aero_out["M_y_aero_Nm"]) / i_yy_eff

            roll_susp_torque = (
                0.5 * veh.track_f * (f_susp[0] - f_susp[1])
                + 0.5 * veh.track_r * (f_susp[2] - f_susp[3])
                - (veh.k_arb_f + veh.k_arb_r) * phi
            )
            roll_inertia_torque = veh.m_s * ay * (veh.h_cg - veh.z_rc)
            aphi = (roll_susp_torque + roll_inertia_torque + aero_out["M_x_aero_Nm"]) / i_xx_eff

            f_tire_dyn = veh.k_t * (z_road - z_u) + veh.c_t * (vz_road - vz_u)
            az_u = (f_tire_dyn - f_susp) / m_u_arr

            # Goman-Khrabrov separation state + DRS lag
            h_eff = h_f - self.aero.tau_2 * dh_f_dt
            x0_target = self.aero.separation_equilibrium(h_eff)
            dx_sep = (x0_target - x_sep) / max(self.aero.tau_1, 1e-3)
            ddrs = (drs_cmd - drs_eff) / max(self.aero.tau_drs, 1e-3)

            dy = np.empty_like(st)
            dy[0], dy[1], dy[2] = vz_s, vtheta, vphi
            dy[3:7] = vz_u
            dy[7], dy[8], dy[9] = az_s, atheta, aphi
            dy[10:14] = az_u
            dy[14], dy[15] = dx_sep, ddrs

            # Normal tire loads with Rouelle load transfer + dynamic deflection + aero
            df_long = -0.5 * veh.total_mass * ax * veh.h_cg / veh.wheelbase
            df_lat_f = 0.5 * (veh.total_mass * (veh.l_r / veh.wheelbase)) * ay * veh.h_cg / veh.track_f
            df_lat_r = 0.5 * (veh.total_mass * (veh.l_f / veh.wheelbase)) * ay * veh.h_cg / veh.track_r
            bal_f = aero_out["front_balance_pct"] / 100.0
            f_aero_f = 0.5 * bal_f * aero_out["F_downforce_N"]
            f_aero_r = 0.5 * (1.0 - bal_f) * aero_out["F_downforce_N"]
            f_z_tire = np.maximum(
                0.0,
                np.array(
                    [
                        m_static_corner + veh.m_u_f * 9.81 + 0.5 * df_long - df_lat_f + f_aero_f + f_tire_dyn[0],
                        m_static_corner + veh.m_u_f * 9.81 + 0.5 * df_long + df_lat_f + f_aero_f + f_tire_dyn[1],
                        m_static_corner + veh.m_u_r * 9.81 - 0.5 * df_long - df_lat_r + f_aero_r + f_tire_dyn[2],
                        m_static_corner + veh.m_u_r * 9.81 - 0.5 * df_long + df_lat_r + f_aero_r + f_tire_dyn[3],
                    ]
                ),
            )
            info = dict(
                aero_out,
                t=t_cur,
                speed=speed,
                h_f_mm=1000.0 * h_f,
                h_r_mm=1000.0 * h_r,
                pitch_deg=math.degrees(theta),
                roll_deg=math.degrees(phi),
                x_sep=float(x_sep),
                drs_eff=float(drs_eff),
                fz_mean_N=float(f_z_tire.mean()),
                fz_min_N=float(f_z_tire.min()),
                fz_total_N=float(f_z_tire.sum()),
            )
            return dy, info

        series: list[dict[str, float]] = []
        fz_all: list[float] = []
        for step in range(n_steps + 1):
            t_cur = step * dt
            k1, info = rhs(t_cur, y)
            fz_all.append(info["fz_mean_N"])
            if step % sample_stride == 0 or step == n_steps:
                series.append({k: round(float(val), 6) for k, val in info.items()})
            if step == n_steps:
                break
            k2, _ = rhs(t_cur + 0.5 * dt, y + 0.5 * dt * k1)
            k3, _ = rhs(t_cur + 0.5 * dt, y + 0.5 * dt * k2)
            k4, _ = rhs(t_cur + dt, y + dt * k3)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y[14] = float(np.clip(y[14], 0.2, 1.1))
            y[15] = float(np.clip(y[15], 0.0, 1.0))

        fz_arr = np.asarray(fz_all, dtype=float)
        tlv_pct = 100.0 * float(fz_arr.std() / max(fz_arr.mean(), 1e-6))
        return {"series": series, "tlv_rms_pct": tlv_pct}


class NewmarkWingFSI:
    """Modal Newmark-beta dynamic FSI wing response for curb strikes and buffeting."""

    def __init__(
        self,
        *,
        modal_mass_kg: float = 2.8,
        static_200n_deflection_m: float = 0.005,
        damping_ratio: float = 0.035,
    ) -> None:
        self.mass = max(float(modal_mass_kg), 0.2)
        d_m = max(float(static_200n_deflection_m), 1e-4)
        self.stiffness = 200.0 / d_m
        self.omega_n = math.sqrt(self.stiffness / self.mass)
        self.damping = 2.0 * float(damping_ratio) * self.mass * self.omega_n

    def solve(
        self,
        t: np.ndarray,
        f_aero_wing: np.ndarray,
        f_base_inertial: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Integrate M q'' + C q' + K q = F(t) with average-acceleration Newmark-beta."""
        t_arr = np.asarray(t, dtype=float)
        force = np.asarray(f_aero_wing, dtype=float).copy()
        if f_base_inertial is not None:
            force += np.asarray(f_base_inertial, dtype=float)
        n = len(t_arr)
        if n < 2:
            raise ValueError("Need at least two time steps for Newmark integration")
        dt = float(t_arr[1] - t_arr[0])
        gamma, beta = 0.5, 0.25
        m, c, k = self.mass, self.damping, self.stiffness
        a0 = 1.0 / (beta * dt * dt)
        a1 = gamma / (beta * dt)
        a2 = 1.0 / (beta * dt)
        a3 = 1.0 / (2.0 * beta) - 1.0
        a4 = gamma / beta - 1.0
        a5 = 0.5 * dt * (gamma / beta - 2.0)
        k_eff = k + a0 * m + a1 * c

        q = np.zeros(n, dtype=float)
        qd = np.zeros(n, dtype=float)
        qdd = np.zeros(n, dtype=float)
        q[0] = force[0] / k
        qdd[0] = (force[0] - c * qd[0] - k * q[0]) / m

        for i in range(n - 1):
            rhs_eff = (
                force[i + 1]
                + m * (a0 * q[i] + a2 * qd[i] + a3 * qdd[i])
                + c * (a1 * q[i] + a4 * qd[i] + a5 * qdd[i])
            )
            q[i + 1] = rhs_eff / k_eff
            qdd[i + 1] = a0 * (q[i + 1] - q[i]) - a2 * qd[i] - a3 * qdd[i]
            qd[i + 1] = qd[i] + dt * ((1.0 - gamma) * qdd[i] + gamma * qdd[i + 1])

        static_ref_mm = 1000.0 * float(np.max(np.abs(force)) / k)
        peak_mm = 1000.0 * float(np.max(np.abs(q)))
        mean_static_mm = 1000.0 * float(np.mean(np.abs(force)) / k)
        daf = peak_mm / max(static_ref_mm, 1e-6)
        return {
            "natural_freq_hz": float(self.omega_n / (2.0 * math.pi)),
            "static_wing_droop_mm": float(mean_static_mm),
            "peak_wing_droop_mm": float(peak_mm),
            "dynamic_amplification_factor": float(daf),
            "deflection_mm": (1000.0 * q).round(5).tolist(),
        }
