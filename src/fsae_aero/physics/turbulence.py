"""Unified 2D/3D FVM turbulence transport wrapper delegating closures to IntellFOAM."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import compat

TURB_MODELS: tuple[str, ...] = (
    "mixing_length",
    "none",
    "wale",
    "sa",
    "sst",
    "sst_2003",
    "sst_1994",
    "sst_wf",
    "sst_ddes",
    "sst_iddes",
)

_SST_MODELS = frozenset({"sst", "sst_2003", "sst_1994", "sst_wf", "sst_ddes", "sst_iddes"})


def normalize_turb_model(name: str | None) -> str:
    """Validate and normalize a turbulence model identifier."""
    m = str(name or "mixing_length").strip().lower()
    if m not in TURB_MODELS:
        raise ValueError(f"Unsupported turb_model={name!r}; expected one of {TURB_MODELS}")
    return m


class FVTurbulenceZone:
    """Per-zone turbulence state, FVM gradient reconstruction, and closure adapter."""

    def __init__(
        self,
        model: str,
        *,
        n_cells: int,
        faces_packed: np.ndarray,
        face_area: np.ndarray,
        face_dist: np.ndarray,
        volumes: np.ndarray,
        dx: np.ndarray,
        wall_distance: np.ndarray,
        rho: float,
        mu: float,
        speed: float,
        chord_ref: float = 0.25,
        turbulence_intensity: float = 0.01,
        viscosity_ratio: float = 1.0,
        alpha: np.ndarray | None = None,
    ) -> None:
        self.model = normalize_turb_model(model)
        self.n_cells = int(n_cells)
        self.faces_packed = np.asarray(faces_packed, dtype=np.int32)
        self.face_area = np.asarray(face_area, dtype=float)
        self.face_dist = np.maximum(np.asarray(face_dist, dtype=float), 1e-12)
        self.volumes = np.maximum(np.asarray(volumes, dtype=float), 1e-30)
        self.dx = np.maximum(np.asarray(dx, dtype=float), 1e-9)
        self.wall_dist = np.maximum(np.asarray(wall_distance, dtype=float), 1e-12)
        self.rho = float(rho)
        self.mu = float(mu)
        self.nu = float(mu) / max(float(rho), 1e-12)
        self.speed = max(float(speed), 1e-6)
        self.chord_ref = max(float(chord_ref), 1e-3)
        self.alpha = None if alpha is None else np.asarray(alpha, dtype=float)

        # Precompute weighted directional face-difference denominator per axis (N, 3)
        fi = self.faces_packed[:, 0]
        fj = self.faces_packed[:, 1]
        d_ax = self.faces_packed[:, 2]
        self._fi = fi
        self._fj = fj
        self._ax = np.abs(d_ax) - 1
        self._sgn = np.where(d_ax > 0, 1.0, -1.0)
        denom = np.zeros((self.n_cells, 3), dtype=float)
        ad = self.face_area * self.face_dist
        for k in range(3):
            mk = self._ax == k
            if np.any(mk):
                np.add.at(denom[:, k], fi[mk], ad[mk])
                np.add.at(denom[:, k], fj[mk], ad[mk])
        self._grad_denom = np.maximum(denom, 1e-30)

        # Freestream turbulence scales (defaults: TI = 1%, mu_t/mu = 1.0)
        ti = max(float(turbulence_intensity), 1e-6)
        vr = max(float(viscosity_ratio), 1e-6)
        self.k_inf = 1.5 * (ti * self.speed) ** 2
        self.nut_inf = vr * self.nu
        self.om_inf = max(self.k_inf / max(self.nut_inf, 1e-12), self.speed / self.chord_ref)
        self.omt_inf = float(np.log(self.om_inf))

        self.nu_t = np.zeros(self.n_cells, dtype=float)
        if self.model == "sa":
            self.n_vars = 1
            self.q = np.full((self.n_cells, 1), self.nut_inf, dtype=float)
        elif self.model in _SST_MODELS:
            self.n_vars = 2
            self.q = np.empty((self.n_cells, 2), dtype=float)
            self.q[:, 0] = self.k_inf
            self.q[:, 1] = self.omt_inf
        else:
            self.n_vars = 0
            self.q = np.empty((self.n_cells, 0), dtype=float)

        if self.model in ("sa", *_SST_MODELS):
            self.nu_t.fill(self.nut_inf)

    def _reconstruct_gradients(self, field: np.ndarray) -> np.ndarray:
        """Weighted face-difference gradient (N, K, 3), exact for linear & constant fields."""
        f = np.asarray(field, dtype=float)
        diff = f[self._fj] - f[self._fi]  # (F, K)
        num = np.zeros((self.n_cells, f.shape[1], 3), dtype=float)
        w_flux = (self._sgn * self.face_area)[:, None] * diff  # (F, K)
        for k in range(3):
            mk = self._ax == k
            if np.any(mk):
                np.add.at(num[:, :, k], self._fi[mk], w_flux[mk])
                np.add.at(num[:, :, k], self._fj[mk], w_flux[mk])
        return num / self._grad_denom[:, None, :]

    def momentum_diffusion_rhs(self, vel: np.ndarray) -> np.ndarray:
        """Conservative face turbulent eddy-viscosity diffusion integrated over faces -> (N, 3)."""
        rhs = np.zeros((self.n_cells, 3), dtype=float)
        if self.model in ("none", "mixing_length"):
            return rhs
        nu_i = self.nu_t[self._fi]
        nu_j = self.nu_t[self._fj]
        nu_f = (2.0 * nu_i * nu_j) / np.maximum(nu_i + nu_j, 1e-30)
        flux = (self.face_area * nu_f / self.face_dist)[:, None] * (vel[self._fj] - vel[self._fi])
        np.add.at(rhs, self._fi, flux)
        np.add.at(rhs, self._fj, -flux)
        return rhs

    def _eval_closures(
        self, vel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Delegate eddy viscosity, scalar diffusivity, and sources to IntellFOAM dg_turbulence."""
        n = self.n_cells
        if self.model in ("none", "mixing_length"):
            return np.zeros(n), np.zeros((n, 0)), np.zeros((n, 0))

        g_vel = self._reconstruct_gradients(vel)  # (N, 3, 3)
        rho_arr = np.full(n, self.rho, dtype=float)
        mu_arr = np.full(n, self.mu, dtype=float)

        if self.model == "wale":
            mu_sgs = compat.dg_turbulence.eval_wale_eddy_viscosity(rho_arr, g_vel, self.dx)
            nut = np.clip(mu_sgs / self.rho, 0.0, 2e4 * self.nu)
            return nut, np.zeros((n, 0)), np.zeros((n, 0))

        if self.model == "sa":
            g_q = self._reconstruct_gradients(self.q)  # (N, 1, 3)
            U = np.zeros((n, 6), dtype=float)
            U[:, 0] = self.rho
            U[:, 1:4] = self.rho * vel
            U[:, 5] = self.rho * np.maximum(self.q[:, 0], 0.0)
            grads = []
            for k in range(3):
                gk = np.zeros((n, 6), dtype=float)
                gk[:, 1:4] = self.rho * g_vel[:, :, k]
                gk[:, 5] = self.rho * g_q[:, 0, k]
                grads.append(gk)
            mu_t, diff_cons, src_cons = compat.dg_turbulence.sa_noft2(
                U, grads, self.wall_dist, mu_arr
            )
            nut = np.clip(mu_t / self.rho, 0.0, 5e4 * self.nu)
            diff_q = np.clip(diff_cons / self.rho, self.nu, 5e4 * self.nu)[:, None]
            src_q = (src_cons / self.rho)[:, None]
            return nut, diff_q, src_q

        # Menter k-omega SST / SST-1994 / SST-WF / DDES / IDDES
        g_q = self._reconstruct_gradients(self.q)  # (N, 2, 3)
        U = np.zeros((n, 7), dtype=float)
        U[:, 0] = self.rho
        U[:, 1:4] = self.rho * vel
        U[:, 5] = self.rho * np.maximum(self.q[:, 0], 1e-10)
        U[:, 6] = self.rho * np.clip(self.q[:, 1], -20.0, 22.0)
        grads = []
        for k in range(3):
            gk = np.zeros((n, 7), dtype=float)
            gk[:, 1:4] = self.rho * g_vel[:, :, k]
            gk[:, 5] = self.rho * g_q[:, 0, k]
            gk[:, 6] = self.rho * g_q[:, 1, k]
            grads.append(gk)
        mu_t_bar, sig_k, sig_w, src_k, src_ot, _, _ = (
            compat.dg_turbulence.eval_sst_fields_and_sources(
                U,
                grads[0],
                grads[1],
                grads[2],
                self.wall_dist,
                mu_arr,
                1.4,
                287.0,
                variant=self.model,
                delta=self.dx,
            )
        )
        nut = np.clip(mu_t_bar / self.rho, 0.0, 2500.0 * self.nu)
        if self.alpha is not None:
            nut = nut * np.clip(self.alpha / 0.5, 0.0, 1.0)
        diff_q = np.column_stack([self.nu + sig_k * nut, self.nu + sig_w * nut])
        src_q = np.column_stack([src_k / self.rho, src_ot / self.rho])
        return nut, diff_q, src_q

    def step(
        self,
        state_ac: np.ndarray,
        scales: np.ndarray,
        *,
        active_mask: np.ndarray | None = None,
        wall_faces: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Advance eddy viscosity & turbulence transport variables by one pseudo-time step."""
        vel = state_ac[:, 1:]
        nut, diff_q, src_q = self._eval_closures(vel)
        if self.n_vars == 0:
            self.nu_t = nut
            return

        fi, fj = self._fi, self._fj
        u_face = 0.5 * (
            vel[fi, self._ax] + vel[fj, self._ax]
        ) * self._sgn  # normal speed from fi -> fj
        upwind = np.where((u_face >= 0.0)[:, None], self.q[fi], self.q[fj])
        adv_flux = (self.face_area * u_face)[:, None] * upwind
        diff_f = 0.5 * (diff_q[fi] + diff_q[fj])
        diff_flux = (self.face_area / self.face_dist)[:, None] * diff_f * (self.q[fj] - self.q[fi])
        net_flux = diff_flux - adv_flux

        rhs = np.zeros_like(self.q)
        np.add.at(rhs, fi, net_flux)
        np.add.at(rhs, fj, -net_flux)
        rhs = rhs * scales[:, None]

        dt_cell = scales * self.volumes
        # Exact M-matrix face-flux diagonal + implicit negative sources keep scalar
        # transport unconditionally stable even on tiny cut cells while preserving steady state.
        diag = np.zeros_like(self.q)
        d_diff = (self.face_area / self.face_dist)[:, None] * diff_f
        d_adv_i = (self.face_area * np.maximum(u_face, 0.0))[:, None]
        d_adv_j = (self.face_area * np.maximum(-u_face, 0.0))[:, None]
        np.add.at(diag, fi, d_diff + d_adv_i)
        np.add.at(diag, fj, d_diff + d_adv_j)

        src_pos = np.maximum(src_q, 0.0)
        src_neg = np.maximum(-src_q, 0.0)
        q_scale = np.maximum(np.abs(self.q), 1e-8)
        imp = 1.0 + scales[:, None] * diag + dt_cell[:, None] * (src_neg / q_scale)

        cand = (self.q + rhs + scales[:, None] * diag * self.q + dt_cell[:, None] * src_pos) / imp
        if active_mask is None:
            self.q = cand
        else:
            self.q[active_mask] = cand[active_mask]

        # Enforce wall boundary conditions & physical realizability bounds
        if self.model == "sa":
            self.q[:, 0] = np.clip(self.q[:, 0], 0.0, 5e4 * self.nu)
        else:
            self.q[:, 0] = np.clip(self.q[:, 0], 1e-10, 0.5 * self.speed**2)
            self.q[:, 1] = np.clip(self.q[:, 1], -20.0, 22.0)
            if wall_faces is not None and len(wall_faces.get("cell", [])):
                wc = np.asarray(wall_faces["cell"], dtype=int)
                wd = np.maximum(np.asarray(wall_faces["distance"], dtype=float), 1e-12)
                if active_mask is not None:
                    keep = active_mask[wc]
                    wc, wd = wc[keep], wd[keep]
                if len(wc):
                    # Menter automatic wall treatment: smooth blend across viscous & log layers
                    omega_vis = 6.0 * self.nu / (0.075 * wd**2)
                    omega_log = np.sqrt(np.maximum(self.q[wc, 0], 1e-10)) / (
                        (0.09**0.25) * 0.41 * wd
                    )
                    om_w = np.sqrt(omega_vis**2 + omega_log**2)
                    if self.model == "sst_wf":
                        om_vis_dg = compat.dg_turbulence.compute_wall_omega(self.nu, wd, mode="menter")
                        om_w = np.maximum(om_w, np.sqrt(om_vis_dg * np.maximum(self.q[wc, 0], 1e-10) / (0.3 * self.nu)))
                    self.q[wc, 1] = np.clip(np.log(np.maximum(om_w, 1e-4)), -20.0, 22.0)
                    # Only apply low-Re k -> 0 damping when actually resolved inside viscous sublayer (y+ < ~15)
                    vis_sub = wd < 15.0 * self.nu / max(0.04 * self.speed, 1e-6)
                    if np.any(vis_sub):
                        self.q[wc[vis_sub], 0] = np.minimum(self.q[wc[vis_sub], 0], 0.25 * self.k_inf)

        # Refresh nu_t from updated scalars
        nut_new, _, _ = self._eval_closures(vel)
        self.nu_t = nut_new

    def summary(self) -> dict[str, Any]:
        """Return compact JSON-serializable turbulence diagnostics."""
        out: dict[str, Any] = {
            "model": self.model,
            "nu_t_max_ratio": float(np.max(self.nu_t) / max(self.nu, 1e-18)),
            "nu_t_mean_ratio": float(np.mean(self.nu_t) / max(self.nu, 1e-18)),
        }
        if self.model in _SST_MODELS and len(self.q):
            out["k_max"] = float(np.max(self.q[:, 0]))
            out["omega_max"] = float(np.exp(np.min([float(np.max(self.q[:, 1])), 22.0])))
        elif self.model == "sa" and len(self.q):
            out["nu_tilde_max_ratio"] = float(np.max(self.q[:, 0]) / max(self.nu, 1e-18))
        return out
