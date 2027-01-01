"""High-order VCJH/ESFR Artificial Compressibility solver with genuine h/p-AMR.

Provides two unified modes backed exclusively by upstream IntellFOAM via
``fsae_aero.compat`` (Approach 2A boundary):

1. ``mode="curved_hex"``: High-order curved hexahedral AC-FR
   (``compat.IncompressibleACHexFR``, ``p >= 2``, VCJH/ESFR corrections,
   ``n_var=4`` or ``6`` with WALE/SST turbulence, optional FAS p-Multigrid +
   RK3(2)4 LAPTS via ``compat.dual_time_pmg``) with Houston-Suli (2005)
   normalized modal decay + Sobolev regularity + Persson-Peraire indicators.

2. ``mode="octree"``: Non-conforming 2:1 face-balanced linear Morton octree
   ``h/p``-adaptive AC-FR (``p_e in [p_min, p_max]``, default ``p_min >= 2``)
   combining ``compat.octree``, ``compat.amr_balance``, ``compat.amr_buckets``,
   conservative ``h``/``p``-Mortar (``compat.amr_mortar``), conservative L2
   field transfer (``compat.amr_transfer``), and 3D Artificial Compressibility
   Bassi-exact / Rusanov fluxes (``compat.ac_riemann_flux``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from itertools import product
import math
import sys
import time
from typing import Any, Callable

import numpy as np

from .. import compat
from ..budget import BudgetExceededError
from . import aero_kpis, kernels


class RunStatus(str, Enum):
    CONVERGED = "converged"
    MAX_STEPS_REACHED = "max_steps_reached"
    TIME_HORIZON_REACHED = "time_horizon_reached"
    DIVERGED = "diverged"
    CANCELLED = "cancelled"
    FAILED = "failed"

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


def normalize_turb_model(name: str | None) -> str:
    """Validate and normalize a turbulence model identifier."""
    m = str(name or "mixing_length").strip().lower()
    if m not in TURB_MODELS:
        raise ValueError(f"Unsupported turb_model={name!r}; expected one of {TURB_MODELS}")
    return m


@dataclass(frozen=True)
class ZeroOverheadADSwitch:
    """Bypass adjoint overhead cleanly when differentiation is disabled."""

    config: compat.DifferentiationConfig

    def run(self, forward, adjoint, compute_grad=None):
        if (
            compute_grad is False
            or not self.config.enabled
            or self.config.mode == "none"
        ):
            return forward()
        torch = sys.modules.get("torch")
        if torch is not None and not torch.is_grad_enabled():
            return forward()
        if adjoint is None:
            raise NotImplementedError(
                "Pass an adjoint callback or use opt with a composite design"
            )
        return adjoint(forward)


@dataclass
class HPACFRConfig:
    """Configuration for high-order VCJH/ESFR and h/p-adaptive AC-FR solves."""

    p_init: int = 2
    p_min: int = 2
    p_max: int = 4
    vcjh_scheme: str = "dg"
    eta: float | None = None
    esfr_q: tuple[float, ...] | None = None
    node_type: str = "gauss"
    flux_type: str = "bassi_exact"
    viscous_flux: str = "br2"
    max_level: int = 3
    init_level: int = 1
    dorfler_theta: float = 0.5
    smoothness_threshold: float = 0.1
    use_sobolev: bool = True
    coarsen_frac: float = 0.1
    n_var: int = 4
    turb_model: str = "none"
    nu: float = 1e-2
    rho: float = 1.225
    zeta: float = 10.0
    u_ref: float = 1.0
    ref_area: float = 1.0
    bc_types: tuple[str, str, str, str, str, str] = ("periodic",) * 6
    inlet_vel: tuple[float, float, float] = (1.0, 0.0, 0.0)
    wall_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    p_out: float = 0.0
    pressure_gauge: str = "none"
    use_pmg: bool = False
    use_lapts: bool = True
    cfl: float = 0.2
    domain_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_size: tuple[float, float, float] = (1.0, 1.0, 1.0)
    backend: str = "native_cpu"
    lift_axis: int = 2
    ibm_eta: float = 1e-3
    ibm_eps: float | None = None
    ground_speed: float = 0.0
    wheels: tuple[dict[str, Any], ...] = ()
    radiators: tuple[dict[str, Any], ...] = ()
    cornering: dict[str, Any] | None = None
    local_timestep: bool = False

    def __post_init__(self) -> None:
        if self.p_min < 1 or self.p_max > 8 or self.p_min > self.p_max:
            raise ValueError(
                f"Invalid polynomial order bounds: p_min={self.p_min}, p_max={self.p_max}"
            )
        if not (self.p_min <= self.p_init <= self.p_max):
            raise ValueError(
                f"p_init={self.p_init} must lie in [p_min={self.p_min}, p_max={self.p_max}]"
            )
        if self.n_var not in (4, 6):
            raise ValueError(f"n_var must be 4 or 6, got {self.n_var}")
        if self.lift_axis not in (0, 1, 2):
            raise ValueError(f"lift_axis must be 0, 1, or 2, got {self.lift_axis}")
        if self.ibm_eta <= 0.0 or not math.isfinite(self.ibm_eta):
            raise ValueError(f"ibm_eta must be finite and positive, got {self.ibm_eta}")
        if str(self.flux_type).strip().lower() not in compat.AC_FLUX_NAME_TO_ID:
            raise ValueError(f"Unsupported flux_type={self.flux_type!r}")
        if self.zeta <= 0.0 or not math.isfinite(self.zeta):
            raise ValueError(f"zeta must be finite and positive, got {self.zeta}")
        if self.rho <= 0.0 or not math.isfinite(self.rho):
            raise ValueError(f"rho must be finite and positive, got {self.rho}")
        if self.nu < 0.0 or not math.isfinite(self.nu):
            raise ValueError(f"nu must be finite and non-negative, got {self.nu}")
        if self.eta is not None and (not math.isfinite(self.eta) or self.eta <= -1.0):
            raise ValueError(f"VCJH eta must be finite and > -1, got {self.eta}")
        if len(self.bc_types) != 6:
            raise ValueError(f"bc_types must have 6 entries, got {len(self.bc_types)}")
        for b in self.bc_types:
            if str(b).strip().lower() not in compat.AC_BC_NAME_TO_ID:
                raise ValueError(f"Unknown AC BC type {b!r}")
        nt = str(self.node_type).strip().lower()
        if nt in ("gl", "gauss", "gauss_legendre"):
            self.node_type = "gauss"
        elif nt in ("gll", "lobatto", "gauss_lobatto"):
            self.node_type = "lobatto"
        else:
            raise ValueError(f"Unsupported node_type={self.node_type!r}")
        for axis_idx, (a, b) in enumerate(((0, 1), (2, 3), (4, 5))):
            pa = str(self.bc_types[a]).strip().lower() == "periodic"
            pb = str(self.bc_types[b]).strip().lower() == "periodic"
            if pa != pb:
                raise ValueError(
                    f"Periodic BCs must come in opposite pairs along axis {axis_idx}: got {self.bc_types[a]!r} vs {self.bc_types[b]!r}"
                )


@dataclass(frozen=True)
class HPAdaptationReport:
    """Structured report returned by ``HPAdaptiveACFRSolver.adapt_hp()``."""

    n_h_refined: int
    n_p_enriched: int
    n_p_coarsened: int
    n_elem_before: int
    n_elem_after: int
    order_histogram: dict[int, int]
    max_level: int
    total_dofs: int
    conservation_error: float
    balanced_2to1: bool
    indicator_summary: dict[str, Any] = field(default_factory=dict)


def build_fr_operator_spec(
    order: int,
    *,
    node_type: str = "gauss",
    vcjh_scheme: str = "dg",
    eta: float | None = None,
    esfr_q: tuple[float, ...] | None = None,
) -> compat.VCJHOperatorSpec:
    """Build a VCJH or ESFR ``VCJHOperatorSpec`` for polynomial order ``order``."""
    p = int(order)
    nt = "gauss" if str(node_type).strip().lower() in ("gl", "gauss", "gauss_legendre") else "lobatto"
    scheme = str(vcjh_scheme).strip().lower()
    if esfr_q is not None or scheme == "esfr":
        q_params = tuple(esfr_q) if esfr_q is not None else (0.0,)
        if not compat.fr_esfr.esfr_is_stable(p, q_params):
            raise ValueError(f"Unstable ESFR parameters q={q_params} for p={p}")
        ref = compat.build_line_operators(p, node_type=nt)
        gL_d, gR_d, _, _, _ = compat.fr_esfr.esfr_correction(ref, q_params)
        return compat.VCJHOperatorSpec(
            order=p,
            node_type=nt,
            preset="esfr",
            eta=0.0,
            c=0.0,
            gL_deriv=np.ascontiguousarray(gL_d, dtype=np.float64),
            gR_deriv=np.ascontiguousarray(gR_d, dtype=np.float64),
            rL=ref.rL.copy(),
            rR=ref.rR.copy(),
        )
    if eta is not None:
        return compat.make_vcjh_spec(p, node_type=nt, eta=float(eta))
    return compat.make_vcjh_spec(p, node_type=nt, preset=scheme)


def _extract_face(u: np.ndarray, f: int) -> np.ndarray:
    if f == 0:
        return u[:, 0, :, :]
    if f == 1:
        return u[:, -1, :, :]
    if f == 2:
        return u[:, :, 0, :]
    if f == 3:
        return u[:, :, -1, :]
    if f == 4:
        return u[:, :, :, 0]
    return u[:, :, :, -1]


def _interp_face(u: np.ndarray, f: int, rL: np.ndarray, rR: np.ndarray) -> np.ndarray:
    r = rL if (f % 2 == 0) else rR
    if f in (0, 1):
        return np.einsum("i,vijk->vjk", r, u)
    if f in (2, 3):
        return np.einsum("j,vijk->vik", r, u)
    return np.einsum("k,vijk->vij", r, u)


def _add_face_lift(
    dst: np.ndarray,
    f: int,
    diff_face: np.ndarray,
    lift_w: np.ndarray,
    inv_J: float,
) -> None:
    """Subtract ``(1 / J) * lift_w * diff_face`` into ``dst[n_var, m, m, m]``."""
    lw = (-float(inv_J)) * lift_w
    if f in (0, 1):
        dst += lw[None, :, None, None] * diff_face[:, None, :, :]
    elif f in (2, 3):
        dst += lw[None, None, :, None] * diff_face[:, :, None, :]
    else:
        dst += lw[None, None, None, :] * diff_face[:, :, :, None]


def _wrap_periodic(octant: Any, face: int) -> Any:
    """Periodic same-level face neighbor on ``[0, GRID_EXTENT)^3``."""
    extent = compat.octree.GRID_EXTENT
    h = octant.length
    nx, ny, nz = octant.x, octant.y, octant.z
    if face == 0:
        nx = (nx - h) % extent
    elif face == 1:
        nx = (nx + h) % extent
    elif face == 2:
        ny = (ny - h) % extent
    elif face == 3:
        ny = (ny + h) % extent
    elif face == 4:
        nz = (nz - h) % extent
    else:
        nz = (nz + h) % extent
    return compat.octree.Octant(nx, ny, nz, octant.level)


def _ac_point_flux_sJ(
    ql: np.ndarray,
    qr: np.ndarray,
    n_sJ: np.ndarray,
    zeta: float,
    flux_type: str,
) -> np.ndarray:
    """Evaluate ``sJ * F_n*(ql, qr, n)`` for AC states ``ql, qr[n_var, ma, mb]``."""
    sJ = np.maximum(np.linalg.norm(n_sJ, axis=0), 1e-30)
    n_hat = np.moveaxis(n_sJ / sJ[None, :, :], 0, -1)  # (ma, mb, 3)
    um = np.moveaxis(ql, 0, -1)  # (ma, mb, n_var)
    up = np.moveaxis(qr, 0, -1)
    fn = compat.ac_riemann_flux(um, up, n_hat, zeta=zeta, flux_type=flux_type)
    return np.moveaxis(fn, -1, 0) * sJ[None, :, :]


def _ac_phys_flux_3d(u: np.ndarray, zeta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D AC inviscid fluxes ``(Fx, Fy, Fz)`` for ``u[n_var, m, m, m]``."""
    u_last = np.moveaxis(u, 0, -1)
    fx, fy, fz = compat.ac_inviscid_flux_xyz(u_last, zeta=zeta)
    return np.moveaxis(fx, -1, 0), np.moveaxis(fy, -1, 0), np.moveaxis(fz, -1, 0)


def _ac_phys_flux_3d_batch(
    u_b: np.ndarray, zeta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched 3D AC inviscid fluxes for ``u_b[n_b, n_var, m, m, m]``."""
    u_last = np.moveaxis(u_b, 1, -1)
    fx, fy, fz = compat.ac_inviscid_flux_xyz(u_last, zeta=zeta)
    return np.moveaxis(fx, -1, 1), np.moveaxis(fy, -1, 1), np.moveaxis(fz, -1, 1)


def _wale_eddy_viscosity_batch(
    ux_b: np.ndarray,
    uy_b: np.ndarray,
    uz_b: np.ndarray,
    delta_e: np.ndarray,
    *,
    c_w: float = 0.325,
    nu_mol: float = 1e-5,
) -> np.ndarray:
    """Compute Nicoud-Ducros (1999) WALE subgrid viscosity ``nu_t[n_b, m, m, m]``."""
    # g[:, i, j, ...] = du_i / dx_j (columns j = x, y, z)
    g = np.stack((ux_b, uy_b, uz_b), axis=2)  # (n_b, 3, 3, m, m, m)
    s_ij = 0.5 * (g + np.swapaxes(g, 1, 2))
    s_norm2 = np.sum(s_ij * s_ij, axis=(1, 2))
    g2 = np.einsum("nikabc,nkjabc->nijabc", g, g)
    tr_g2 = g2[:, 0, 0] + g2[:, 1, 1] + g2[:, 2, 2]
    sd = 0.5 * (g2 + np.swapaxes(g2, 1, 2))
    third_tr = tr_g2 / 3.0
    sd[:, 0, 0] -= third_tr
    sd[:, 1, 1] -= third_tr
    sd[:, 2, 2] -= third_tr
    sd_norm2 = np.sum(sd * sd, axis=(1, 2))

    # Avoid fractional powers on non-positive floats via safe squaring
    sd_32 = sd_norm2 * np.sqrt(np.maximum(sd_norm2, 0.0))
    s_52 = (s_norm2 * s_norm2) * np.sqrt(np.maximum(s_norm2, 0.0))
    sd_54 = sd_norm2 * np.sqrt(np.sqrt(np.maximum(sd_norm2, 0.0)))
    cw2_d2 = ((float(c_w) * delta_e) ** 2)[:, None, None, None]
    nu_t = cw2_d2 * sd_32 / np.maximum(s_52 + sd_54, 1e-30)
    if not np.all(np.isfinite(nu_t)):
        raise ValueError("Non-finite WALE subgrid eddy viscosity detected")
    cap = max(1e4 * float(nu_mol), 1.0)
    return np.clip(nu_t, 0.0, cap)


def _ac_point_flux_sJ_batch(
    ql: np.ndarray,
    qr: np.ndarray,
    n_sJ: np.ndarray,
    zeta: float,
    flux_type: str,
) -> np.ndarray:
    """Batched ``sJ * F_n*(ql, qr, n)`` for ``ql, qr[n_f, n_var, ma, mb]``, ``n_sJ[n_f, 3, ma, mb]``."""
    sJ = np.maximum(np.linalg.norm(n_sJ, axis=1), 1e-30)  # (n_f, ma, mb)
    n_hat = np.moveaxis(n_sJ / sJ[:, None, :, :], 1, -1)  # (n_f, ma, mb, 3)
    um = np.moveaxis(ql, 1, -1)
    up = np.moveaxis(qr, 1, -1)
    fn = compat.ac_riemann_flux(um, up, n_hat, zeta=zeta, flux_type=flux_type)
    return np.moveaxis(fn, -1, 1) * sJ[:, None, :, :]


def _extract_face_batch(u_b: np.ndarray, f: int) -> np.ndarray:
    if f == 0:
        return u_b[:, :, 0, :, :]
    if f == 1:
        return u_b[:, :, -1, :, :]
    if f == 2:
        return u_b[:, :, :, 0, :]
    if f == 3:
        return u_b[:, :, :, -1, :]
    if f == 4:
        return u_b[:, :, :, :, 0]
    return u_b[:, :, :, :, -1]


def _interp_face_batch(u_b: np.ndarray, f: int, rL: np.ndarray, rR: np.ndarray) -> np.ndarray:
    r = rL if (f % 2 == 0) else rR
    if f in (0, 1):
        return np.einsum("i,evijk->evjk", r, u_b)
    if f in (2, 3):
        return np.einsum("j,evijk->evik", r, u_b)
    return np.einsum("k,evijk->evij", r, u_b)


def _bc_ghost_state_batch(
    ql: np.ndarray,
    n_hat: np.ndarray,
    bc_id: int,
    *,
    inlet_vel: tuple[float, float, float],
    wall_vel: tuple[float, float, float],
    p_out: float,
) -> np.ndarray:
    """Construct exterior AC ghost state ``qr[n_f, n_var, m, m]`` for a batch of boundary faces."""
    qr = ql.copy()
    if bc_id == 1:  # slip / symmetry
        un = ql[:, 1] * n_hat[:, 0] + ql[:, 2] * n_hat[:, 1] + ql[:, 3] * n_hat[:, 2]
        qr[:, 1] = ql[:, 1] - 2.0 * un * n_hat[:, 0]
        qr[:, 2] = ql[:, 2] - 2.0 * un * n_hat[:, 1]
        qr[:, 3] = ql[:, 3] - 2.0 * un * n_hat[:, 2]
    elif bc_id == 2:  # no-slip wall
        qr[:, 1] = 2.0 * wall_vel[0] - ql[:, 1]
        qr[:, 2] = 2.0 * wall_vel[1] - ql[:, 2]
        qr[:, 3] = 2.0 * wall_vel[2] - ql[:, 3]
    elif bc_id == 3:  # velocity inlet
        qr[:, 1] = inlet_vel[0]
        qr[:, 2] = inlet_vel[1]
        qr[:, 3] = inlet_vel[2]
    elif bc_id == 4:  # pressure outlet
        qr[:, 0] = p_out
    elif bc_id == 5:  # farfield
        qr[:, 0] = p_out
        qr[:, 1] = inlet_vel[0]
        qr[:, 2] = inlet_vel[1]
        qr[:, 3] = inlet_vel[2]
    return qr


def _bc_ghost_state(
    ql: np.ndarray,
    n_hat: np.ndarray,
    bc_id: int,
    *,
    inlet_vel: tuple[float, float, float],
    wall_vel: tuple[float, float, float],
    p_out: float,
) -> np.ndarray:
    """Construct exterior AC ghost state ``qr[n_var, m, m]`` for boundary ``bc_id``."""
    qr = ql.copy()
    if bc_id == 1:  # slip / symmetry
        un = ql[1] * n_hat[0] + ql[2] * n_hat[1] + ql[3] * n_hat[2]
        qr[1] = ql[1] - 2.0 * un * n_hat[0]
        qr[2] = ql[2] - 2.0 * un * n_hat[1]
        qr[3] = ql[3] - 2.0 * un * n_hat[2]
    elif bc_id == 2:  # no-slip wall (Loppi 2018 Eq. 48)
        qr[1] = 2.0 * wall_vel[0] - ql[1]
        qr[2] = 2.0 * wall_vel[1] - ql[2]
        qr[3] = 2.0 * wall_vel[2] - ql[3]
    elif bc_id == 3:  # velocity inlet
        qr[1] = inlet_vel[0]
        qr[2] = inlet_vel[1]
        qr[3] = inlet_vel[2]
    elif bc_id == 4:  # pressure outlet
        qr[0] = p_out
    elif bc_id == 5:  # farfield
        qr[0] = p_out
        qr[1] = inlet_vel[0]
        qr[2] = inlet_vel[1]
        qr[3] = inlet_vel[2]
    return qr


def _combine_indicators(
    u_blocks: np.ndarray,
    *,
    node_type: str,
    indicator_field: str = "auto",
) -> compat.amr_indicators.IndicatorResult:
    """Compute Houston-Suli + Sobolev + Persson-Peraire indicators on ``u_blocks[ne, nv, m, m, m]``."""
    ne, nv, m, _, _ = u_blocks.shape
    key = str(indicator_field).strip().lower()
    if key == "p":
        return compat.amr_indicators.houston_suli_indicator_hex(u_blocks[:, 0], node_type=node_type)
    if key == "u":
        return compat.amr_indicators.houston_suli_indicator_hex(u_blocks[:, 1], node_type=node_type)
    if key == "v":
        return compat.amr_indicators.houston_suli_indicator_hex(u_blocks[:, 2], node_type=node_type)
    if key == "w":
        return compat.amr_indicators.houston_suli_indicator_hex(u_blocks[:, 3], node_type=node_type)
    if key == "speed":
        spd = np.sqrt(u_blocks[:, 1] ** 2 + u_blocks[:, 2] ** 2 + u_blocks[:, 3] ** 2)
        return compat.amr_indicators.houston_suli_indicator_hex(spd, node_type=node_type)
    if key == "ke":
        ke = 0.5 * (u_blocks[:, 1] ** 2 + u_blocks[:, 2] ** 2 + u_blocks[:, 3] ** 2)
        return compat.amr_indicators.houston_suli_indicator_hex(ke, node_type=node_type)

    # "auto": combine all active (non-constant) primary AC channels [p, u, v, w]
    active_results: list[compat.amr_indicators.IndicatorResult] = []
    for ch in range(min(4, nv)):
        fld = u_blocks[:, ch]
        if float(np.ptp(fld)) > 1e-14:
            active_results.append(
                compat.amr_indicators.houston_suli_indicator_hex(fld, node_type=node_type)
            )
    if not active_results:
        return compat.amr_indicators.houston_suli_indicator_hex(u_blocks[:, 0], node_type=node_type)
    if len(active_results) == 1:
        return active_results[0]

    theta_axes = np.max(np.stack([r.theta_axes for r in active_results], axis=0), axis=0)
    theta_hat = np.max(theta_axes, axis=1)
    sobolev_k = np.min(np.stack([r.sobolev_k for r in active_results], axis=0), axis=0)
    persson_s = np.max(np.stack([r.persson_s for r in active_results], axis=0), axis=0)
    error_est = np.sqrt(np.sum(np.stack([r.error_est ** 2 for r in active_results], axis=0), axis=0))
    return compat.amr_indicators.IndicatorResult(
        theta_hat=theta_hat,
        theta_axes=theta_axes,
        sobolev_k=sobolev_k,
        persson_s=persson_s,
        error_est=error_est,
    )


class HPAdaptiveACFRSolver:
    """High-order VCJH/ESFR + genuine h/p-adaptive Artificial Compressibility FR solver.

    Parameters
    ----------
    config:
        ``HPACFRConfig`` specifying polynomial order bounds, VCJH/ESFR scheme,
        AC flux, AMR marking parameters, and physical properties.
    mode:
        ``"octree"`` for non-conforming 2:1 balanced Morton octree ``h/p``-AMR,
        or ``"curved_hex"`` for conforming high-order ``IncompressibleACHexFR``.
        If ``dg_mesh`` or ``xs`` is supplied and ``mode`` is None, selects
        ``"curved_hex"`` automatically; otherwise defaults to ``"octree"``.
    dg_mesh:
        Optional pre-built ``compat.CurvedHexDGMesh`` (for ``curved_hex`` mode).
    xs, ys, zs:
        Optional 1D Cartesian grid coordinates (for ``curved_hex`` mode).
    octants, orders:
        Optional pre-built octree leaves and per-element polynomial orders
        (for ``octree`` mode).
    """

    def __init__(
        self,
        config: HPACFRConfig | None = None,
        *,
        mode: str | None = None,
        dg_mesh: Any | None = None,
        xs: np.ndarray | None = None,
        ys: np.ndarray | None = None,
        zs: np.ndarray | None = None,
        octants: list[Any] | None = None,
        orders: np.ndarray | None = None,
        balance_octants: bool = True,
        owned_count: int | None = None,
    ) -> None:
        self.cfg = config if config is not None else HPACFRConfig()
        if mode is None:
            self.mode = "curved_hex" if (dg_mesh is not None or xs is not None) else "octree"
        else:
            m_norm = str(mode).strip().lower()
            if m_norm not in ("curved_hex", "octree"):
                raise ValueError(f"mode must be 'curved_hex' or 'octree', got {mode!r}")
            self.mode = m_norm

        self._bc_ids = tuple(compat.AC_BC_NAME_TO_ID[str(b).strip().lower()] for b in self.cfg.bc_types)
        self._op_cache: dict[int, tuple[Any, np.ndarray, np.ndarray, compat.VCJHOperatorSpec]] = {}
        self._pm_cache: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._hm_cache: dict[tuple[int, int, int], tuple[Any, Any]] = {}

        self.step_count: int = 0
        self.time_s: float = 0.0
        self.last_residual: float = 0.0

        # Mode-specific state
        self.ac_solver: Any | None = None
        self.pmg_solvers: dict[int, Any] | None = None
        self.dg_mesh: Any | None = None
        self._xs = xs
        self._ys = ys
        self._zs = zs
        self.state: np.ndarray | None = None

        self.octants: list[Any] = []
        self.orders: np.ndarray = np.empty(0, dtype=np.int32)
        self.states: list[np.ndarray] = []
        self.buckets: dict[int, Any] = {}
        self._conforming_pairs: list[tuple[int, int, int, int]] = []
        self._mortar_pairs: list[tuple[int, int, int, int, int, int, bool]] = []
        self._boundary_faces: list[tuple[int, int, int]] = []
        self._oct_keys: list[int] = []
        self.sdf: Any | None = None
        self._ibm_eps_eff: float = 0.05
        self._elem_sigma: list[np.ndarray | None] = []
        self._elem_solid_vel: list[np.ndarray | None] = []
        self._elem_sdf_query: list[dict[str, np.ndarray] | None] = []
        self._elem_rad: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        self._elem_conforming: list[list[tuple[int, int, int, int]]] = []
        self._elem_mortar: list[list[tuple[int, int, int, int, int, int, bool]]] = []
        self._elem_boundary: list[list[tuple[int, int, int]]] = []
        self._elem_bounds: np.ndarray = np.empty((0, 2, 3), dtype=np.float64)
        self._elem_dxyz: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._elem_inv_J: np.ndarray = np.empty(0, dtype=np.float64)
        self._conf_groups: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._bnd_groups: dict[tuple[int, int, int], np.ndarray] = {}
        self._bucket_pos: np.ndarray = np.empty(0, dtype=np.int64)
        self._dof_offsets: np.ndarray = np.zeros(1, dtype=np.int64)
        self._owned_count: int | None = owned_count
        self._has_brinkman: bool = False
        self._cuda_handle: Any | None = None
        self._cuda_dt_key: Any | None = None
        self.topology_version: int = 0
        self._host_dirty: bool = False
        self._device_dirty: bool = False

        if self.mode == "curved_hex":
            self._init_curved_hex(dg_mesh=dg_mesh, xs=xs, ys=ys, zs=zs)
        else:
            if str(self.cfg.backend).lower() == "cuda" and (self.cfg.p_init < 3 or self.cfg.p_min < 3):
                raise ValueError(
                    "GPU octree FR strictly requires p >= 3 (p < 3 is disabled on GPU)"
                )
            self._init_octree(octants=octants, orders=orders, balance_octants=balance_octants)

    def mark_host_dirty(self) -> None:
        """Record that host ``self.states`` is newer than device VRAM."""
        self._host_dirty = True
        self._device_dirty = False

    def mark_device_dirty(self) -> None:
        """Record that device VRAM holds newer state than host ``self.states``."""
        self._device_dirty = True
        self._host_dirty = False

    def _invalidate_cuda(self) -> None:
        handle = getattr(self, "_cuda_handle", None)
        if handle is not None:
            handle.close()
            self._cuda_handle = None
            self._cuda_dt_key = None
        self._device_dirty = False

    def sync_cuda_to_host(self, *, force: bool = False) -> None:
        """Download resident VRAM state back into ``self.states`` only when device is newer."""
        if self._cuda_handle is not None and (force or self._device_dirty):
            self._cuda_handle.download_states()
            self._device_dirty = False
            self._host_dirty = False

    def sync_host_to_cuda(self, *, force: bool = False) -> None:
        """Upload host ``self.states`` to VRAM only when host is newer."""
        if self._cuda_handle is not None and (force or self._host_dirty):
            self._cuda_handle.upload_states()
            self._host_dirty = False
            self._device_dirty = False

    def _ensure_cuda_handle(self, dt: float | None = None) -> Any:
        from .octree_fr_cuda import OctreeFRCudaHandle

        dt_key = ("fixed", float(dt)) if dt is not None else ("auto", bool(self.cfg.local_timestep), float(self.cfg.cfl))
        if self._cuda_handle is not None and self._cuda_dt_key == dt_key:
            self.sync_host_to_cuda()
            return self._cuda_handle
        if self._cuda_handle is not None:
            self.sync_cuda_to_host()
            self._invalidate_cuda()
        dt_vec = (
            self._elem_dt_array()
            if (dt is None and self.cfg.local_timestep)
            else np.full(self.n_elem, self.estimate_dt() if dt is None else float(dt), dtype=np.float64)
        )
        self._cuda_handle = OctreeFRCudaHandle(self, dt_vec, owned_count=self._owned_count)
        self._cuda_dt_key = dt_key
        self._host_dirty = False
        self._device_dirty = False
        return self._cuda_handle

    def close(self) -> None:
        """Deterministically release native CUDA handle and drop cyclic references."""
        self._invalidate_cuda()

    def __enter__(self) -> "HPAdaptiveACFRSolver":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._invalidate_cuda()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Operator & mortar caches
    # ------------------------------------------------------------------
    def _ops(self, p: int) -> tuple[Any, np.ndarray, np.ndarray, compat.VCJHOperatorSpec]:
        if p not in self._op_cache:
            spec = build_fr_operator_spec(
                p,
                node_type=self.cfg.node_type,
                vcjh_scheme=self.cfg.vcjh_scheme,
                eta=self.cfg.eta,
                esfr_q=self.cfg.esfr_q,
            )
            line = compat.build_line_operators(p, node_type=self.cfg.node_type)
            self._op_cache[p] = (line, -spec.gL_deriv, spec.gR_deriv, spec)
        return self._op_cache[p]

    def _p_mortar(self, n_l: int, n_r: int) -> tuple[Any, Any]:
        key = (n_l, n_r)
        if key not in self._pm_cache:
            n_m = max(n_l, n_r)
            self._pm_cache[key] = (
                compat.amr_mortar.build_p_mortar_1d(n_l, n_m, node_type=self.cfg.node_type),
                compat.amr_mortar.build_p_mortar_1d(n_r, n_m, node_type=self.cfg.node_type),
            )
        return self._pm_cache[key]

    def _h_mortar(self, n_c: int, n_f: int, sub: int) -> tuple[Any, Any]:
        key = (n_c, n_f, sub)
        if key not in self._hm_cache:
            self._hm_cache[key] = compat.amr_mortar.build_h_mortar_1d(
                n_c, n_f, sub_idx=sub, node_type=self.cfg.node_type
            )
        return self._hm_cache[key]

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def _build_ac_hex_solver(
        self,
        order: int,
        *,
        dg_mesh: Any | None = None,
        xs: np.ndarray | None = None,
        ys: np.ndarray | None = None,
        zs: np.ndarray | None = None,
    ) -> Any:
        spec = build_fr_operator_spec(
            order,
            node_type=self.cfg.node_type,
            vcjh_scheme=self.cfg.vcjh_scheme,
            eta=self.cfg.eta,
            esfr_q=self.cfg.esfr_q,
        )
        tm_norm = str(self.cfg.turb_model).strip().lower()
        eff_backend = "numpy" if tm_norm in ("sst", "sst_2003", "sst_1994") else self.cfg.backend
        kwargs = dict(
            order=order,
            nu=self.cfg.nu,
            rho=self.cfg.rho,
            zeta=self.cfg.zeta,
            ac_flux=self.cfg.flux_type,
            viscous_flux=self.cfg.viscous_flux,
            bc_types=self.cfg.bc_types,
            wall_vel=self.cfg.wall_vel,
            inlet_vel=self.cfg.inlet_vel,
            p_out=self.cfg.p_out,
            pressure_gauge=self.cfg.pressure_gauge,
            node_type=self.cfg.node_type,
            vcjh=spec,
            turb_model=self.cfg.turb_model,
            backend=eff_backend,
            n_var=self.cfg.n_var,
        )
        if dg_mesh is not None:
            return compat.IncompressibleACHexFR(None, dg_mesh=dg_mesh, **kwargs)
        return compat.IncompressibleACHexFR(xs, ys, zs, **kwargs)

    def _init_curved_hex(
        self,
        *,
        dg_mesh: Any | None,
        xs: np.ndarray | None,
        ys: np.ndarray | None,
        zs: np.ndarray | None,
    ) -> None:
        if dg_mesh is None and xs is None:
            n = max(2, 1 << self.cfg.init_level)
            ox, oy, oz = self.cfg.domain_origin
            sx, sy, sz = self.cfg.domain_size
            xs = np.linspace(ox, ox + sx, n + 1)
            ys = np.linspace(oy, oy + sy, n + 1)
            zs = np.linspace(oz, oz + sz, n + 1)
        self._xs, self._ys, self._zs = xs, ys, zs
        p_eff = int(dg_mesh.order) if dg_mesh is not None else int(self.cfg.p_init)
        self.ac_solver = self._build_ac_hex_solver(p_eff, dg_mesh=dg_mesh, xs=xs, ys=ys, zs=zs)
        self.dg_mesh = self.ac_solver.dg_mesh
        self.orders = np.full(self.dg_mesh.n_elem, p_eff, dtype=np.int32)
        m = p_eff + 1
        self.state = np.zeros((self.dg_mesh.n_elem, self.cfg.n_var, m, m, m), dtype=np.float64)
        self.state[:, 0] = self.cfg.p_out
        self.state[:, 1] = self.cfg.inlet_vel[0]
        self.state[:, 2] = self.cfg.inlet_vel[1]
        self.state[:, 3] = self.cfg.inlet_vel[2]
        if self.cfg.n_var == 6:
            k0 = max(1e-6, 1.5 * (0.01 * max(self.cfg.u_ref, 1e-3)) ** 2)
            om_val = max(k0 / (10.0 * max(self.cfg.nu, 1e-8)), 1.0)
            self.state[:, 4] = k0
            self.state[:, 5] = math.log(om_val)

        if self.cfg.use_pmg and p_eff >= 2 and dg_mesh is None and xs is not None:
            self.pmg_solvers = {
                pl: (
                    self.ac_solver
                    if pl == p_eff
                    else self._build_ac_hex_solver(pl, xs=xs, ys=ys, zs=zs)
                )
                for pl in range(1, p_eff + 1)
            }
        else:
            self.pmg_solvers = None

        centroids = self.dg_mesh.xyz.mean(axis=(1, 2, 3))
        self.buckets = compat.amr_buckets.build_order_buckets(
            self.orders,
            centroids,
            self.dg_mesh.neighbors,
            face_bc_ids=self.dg_mesh.face_bc_ids,
        )
        sizes = self.cfg.n_var * ((self.orders.astype(np.int64) + 1) ** 3)
        self._dof_offsets = np.concatenate(([0], np.cumsum(sizes)))

    def _init_octree(
        self,
        *,
        octants: list[Any] | None,
        orders: np.ndarray | None,
        balance_octants: bool = True,
    ) -> None:
        if octants is None:
            self.octants = compat.octree.make_uniform_octree(self.cfg.init_level)
        elif balance_octants:
            self.octants = compat.amr_balance.balance_2to1_face(list(octants))
        else:
            self.octants = list(octants)
        if orders is None:
            self.orders = np.full(len(self.octants), int(self.cfg.p_init), dtype=np.int32)
        else:
            self.orders = np.asarray(orders, dtype=np.int32).copy()
            if self.orders.size != len(self.octants):
                raise ValueError("orders length must match octants length")
        self.states = []
        for p in self.orders.tolist():
            m = int(p) + 1
            u = np.zeros((self.cfg.n_var, m, m, m), dtype=np.float64)
            u[0] = self.cfg.p_out
            u[1] = self.cfg.inlet_vel[0]
            u[2] = self.cfg.inlet_vel[1]
            u[3] = self.cfg.inlet_vel[2]
            if self.cfg.n_var == 6:
                k0 = max(1e-6, 1.5 * (0.01 * max(self.cfg.u_ref, 1e-3)) ** 2)
                om_val = max(k0 / (10.0 * max(self.cfg.nu, 1e-8)), 1.0)
                u[4] = k0
                u[5] = math.log(om_val)
            self.states.append(u)
        self.rebuild_topology()

    def attach_sdf(self, sdf: Any, *, eps: float | None = None) -> None:
        """Attach a differentiable SignedDistanceField for Gauss-node Brinkman/WM-IBM."""
        self.sdf = sdf
        if eps is not None:
            self.cfg.ibm_eps = float(eps)
        self._rebuild_physics_caches()

    def refine_near_surface(
        self,
        sdf: Any,
        target_level: int,
        *,
        band_factor: float = 1.75,
        attach: bool = True,
        tag_levels: dict[str, int] | None = None,
    ) -> int:
        """Refine octree leaves near ``sdf`` surface up to ``target_level`` (plus per-tag overrides) with 2:1 balance."""
        if self.mode != "octree":
            raise ValueError("refine_near_surface requires mode='octree'")
        l_target = min(int(target_level), int(self.cfg.max_level))
        tag_trees: list[tuple[int, Any, float]] = []
        l_max_global = l_target
        if tag_levels:
            from scipy.spatial import cKDTree

            tags_arr = np.asarray(sdf.surface.tags, dtype=object)
            tris_arr = np.asarray(sdf.surface.triangles, dtype=np.float64)
            for tag_name, lvl_raw in tag_levels.items():
                lvl_t = min(int(lvl_raw), int(self.cfg.max_level))
                if lvl_t <= l_target:
                    continue
                mask_t = tags_arr == tag_name
                if not np.any(mask_t):
                    continue
                t_sub = tris_arr[mask_t]
                cent = t_sub.mean(axis=1)
                tri_rad = float(np.max(np.linalg.norm(t_sub - cent[:, None, :], axis=2)))
                pts_t = np.vstack((cent, t_sub.reshape(-1, 3)))
                tag_trees.append((lvl_t, cKDTree(pts_t), tri_rad))
                l_max_global = max(l_max_global, lvl_t)

        cur_octs = list(self.octants)
        cur_ords = list(self.orders.tolist())
        cur_st = list(self.states)
        n_refined_total = 0

        for _ in range(l_max_global + 1):
            cands: list[int] = []
            pts_list: list[np.ndarray] = []
            diags: list[float] = []
            lvls_c: list[int] = []
            for e, o in enumerate(cur_octs):
                if o.level >= l_max_global:
                    continue
                lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                cands.append(e)
                pts_list.append(0.5 * (lo + hi))
                diags.append(float(np.linalg.norm(hi - lo)))
                lvls_c.append(int(o.level))
            if not cands:
                break
            pts_mat = np.vstack(pts_list)
            phi_c = np.abs(np.asarray(sdf.query(pts_mat)["phi"], dtype=float))
            to_split = {
                e
                for idx, e in enumerate(cands)
                if lvls_c[idx] < l_target and float(phi_c[idx]) <= band_factor * diags[idx]
            }
            if tag_trees:
                diags_arr = np.asarray(diags, dtype=np.float64)
                lvls_arr = np.asarray(lvls_c, dtype=np.int32)
                for lvl_t, tree_t, tri_rad in tag_trees:
                    d_t, _ = tree_t.query(pts_mat)
                    hit = (lvls_arr < lvl_t) & (d_t <= band_factor * diags_arr + tri_rad)
                    for idx in np.flatnonzero(hit):
                        to_split.add(cands[int(idx)])
            if not to_split:
                break

            new_map: dict[Any, tuple[int, np.ndarray]] = {}
            for e, o in enumerate(cur_octs):
                pe, ue = int(cur_ords[e]), cur_st[e]
                if e in to_split:
                    n_refined_total += 1
                    kids = compat.octree.refine_octant_iso(o)
                    uk = compat.amr_transfer.transfer_parent_to_children_1to8(
                        ue, p_dst=pe, node_type=self.cfg.node_type
                    )
                    for cid, ko in enumerate(kids):
                        new_map[ko] = (pe, uk[cid])
                else:
                    new_map[o] = (pe, ue)

            balanced = compat.amr_balance.balance_2to1_face(list(new_map.keys()))

            def _res(target: Any) -> tuple[int, np.ndarray]:
                if target in new_map:
                    return new_map[target]
                par = target.parent
                pp, pu = _res(par)
                kids = compat.octree.refine_octant_iso(par)
                uk = compat.amr_transfer.transfer_parent_to_children_1to8(
                    pu, p_dst=pp, node_type=self.cfg.node_type
                )
                for cid, ko in enumerate(kids):
                    new_map[ko] = (pp, uk[cid])
                return new_map[target]

            cur_octs, cur_ords, cur_st = [], [], []
            for o in balanced:
                po, uo = _res(o)
                cur_octs.append(o)
                cur_ords.append(po)
                cur_st.append(uo)

        self.octants = cur_octs
        self.orders = np.asarray(cur_ords, dtype=np.int32)
        self.states = cur_st
        if attach:
            self.sdf = sdf
        self.rebuild_topology()
        return n_refined_total

    def _rebuild_physics_caches(self) -> None:
        """Cache Gauss-node Brinkman SDF masks, wheel surface velocities, and radiator zones."""
        self._invalidate_cuda()
        ne = self.n_elem
        self._elem_sigma = [None] * ne
        self._elem_solid_vel = [None] * ne
        self._elem_sdf_query = [None] * ne
        self._elem_rad = [[] for _ in range(ne)]
        self._has_brinkman = False
        if self.mode != "octree" or not ne:
            return

        if self.sdf is not None:
            if self.cfg.ibm_eps is not None:
                eps_eff = float(self.cfg.ibm_eps)
            else:
                h_min = min(
                    min(hi - lo)
                    for lo, hi in (
                        o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                        for o in self.octants
                    )
                )
                eps_eff = 0.65 * float(h_min) / float(max(int(self.cfg.p_init), 1) + 1)
            self._ibm_eps_eff = eps_eff
            t_surf = np.asarray(self.sdf.surface.triangles, dtype=float)
            s_lo = t_surf.min(axis=(0, 1)) - 4.0 * eps_eff
            s_hi = t_surf.max(axis=(0, 1)) + 4.0 * eps_eff

            cand_elems: list[int] = []
            cand_xyz: list[np.ndarray] = []
            cand_shapes: list[tuple[int, int, int]] = []
            for e, o in enumerate(self.octants):
                lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                if np.all(lo <= s_hi) and np.all(hi >= s_lo):
                    xyz_e = self.elem_xyz(e)
                    cand_elems.append(e)
                    cand_shapes.append(xyz_e.shape[:3])
                    cand_xyz.append(xyz_e.reshape(-1, 3))

            if cand_elems:
                pts_all = np.vstack(cand_xyz)
                q_parts: list[dict[str, np.ndarray]] = []
                batch = 25000
                for start in range(0, len(pts_all), batch):
                    q_parts.append(self.sdf.query(pts_all[start : start + batch]))
                phi_all = np.concatenate([qp["phi"] for qp in q_parts])
                normals_all = np.concatenate([qp["normals"] for qp in q_parts], axis=0)
                tri_ids_all = np.concatenate([qp["tri_ids"] for qp in q_parts])
                bary_all = np.concatenate([qp["bary"] for qp in q_parts], axis=0)
                chi_all = np.asarray(self.sdf.indicator(phi_all, eps_eff), dtype=np.float64)

                off = 0
                wheels = tuple(self.cfg.wheels)
                for idx_c, e in enumerate(cand_elems):
                    shp = cand_shapes[idx_c]
                    cnt = int(shp[0] * shp[1] * shp[2])
                    chi_e = chi_all[off : off + cnt]
                    pts_e = pts_all[off : off + cnt]
                    sl = slice(off, off + cnt)
                    off += cnt
                    if float(np.max(chi_e)) <= 1e-6:
                        continue
                    self._has_brinkman = True
                    sig_e = (chi_e / float(self.cfg.ibm_eta)).reshape(shp)
                    self._elem_sigma[e] = sig_e
                    self._elem_sdf_query[e] = {
                        "phi": phi_all[sl],
                        "normals": normals_all[sl],
                        "tri_ids": tri_ids_all[sl],
                        "bary": bary_all[sl],
                    }
                    sv_flat = np.zeros_like(pts_e, dtype=np.float64)
                    if wheels:
                        for wspec in wheels:
                            ax = np.asarray(wspec["origin"], dtype=np.float64)
                            rad = float(wspec.get("radius", 0.3185)) + 2.0 * eps_eff
                            hw = 0.5 * float(wspec.get("width", 0.226)) + 2.0 * eps_eff
                            om = wspec.get("omega", 0.0)
                            om_v = (
                                np.array([0.0, float(om), 0.0], dtype=np.float64)
                                if np.isscalar(om)
                                else np.asarray(om, dtype=np.float64)
                            )
                            rel = pts_e - ax[None, :]
                            in_w = (rel[:, 0] ** 2 + rel[:, 2] ** 2 <= rad * rad) & (
                                np.abs(rel[:, 1]) <= hw
                            )
                            if np.any(in_w):
                                sv_flat[in_w] = np.cross(om_v, rel[in_w])
                    self._elem_solid_vel[e] = np.moveaxis(sv_flat.reshape(*shp, 3), -1, 0)

        if self.cfg.radiators:
            for box in self.cfg.radiators:
                bmin = np.asarray(box["min"], dtype=np.float64)
                bmax = np.asarray(box["max"], dtype=np.float64)
                d_vec = np.broadcast_to(np.asarray(box["D"], dtype=np.float64), (3,)).copy()
                f_vec = np.broadcast_to(np.asarray(box["F"], dtype=np.float64), (3,)).copy()
                for e, o in enumerate(self.octants):
                    lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                    if np.all(lo <= bmax) and np.all(hi >= bmin):
                        xyz_e = self.elem_xyz(e)
                        mask = np.all((xyz_e >= bmin) & (xyz_e <= bmax), axis=-1)
                        if np.any(mask):
                            self._elem_rad[e].append((mask.astype(np.float64), d_vec, f_vec))

    # ------------------------------------------------------------------
    # Properties & coordinates
    # ------------------------------------------------------------------
    @property
    def n_elem(self) -> int:
        if self.mode == "curved_hex":
            return int(self.dg_mesh.n_elem)
        return len(self.octants)

    @property
    def total_dofs(self) -> int:
        return int(self.cfg.n_var * np.sum((self.orders.astype(np.int64) + 1) ** 3))

    @property
    def order_histogram(self) -> dict[int, int]:
        return {
            int(p): int(np.sum(self.orders == p))
            for p in sorted(int(v) for v in np.unique(self.orders))
        }

    @property
    def max_level(self) -> int:
        if self.mode == "curved_hex" or not self.octants:
            return 0
        return max(int(o.level) for o in self.octants)

    def elem_xyz(self, e: int) -> np.ndarray:
        """Return physical nodal coordinates ``(m, m, m, 3)`` for element ``e``."""
        if self.mode == "curved_hex":
            return self.dg_mesh.xyz[e]
        lo, hi = self.octants[e].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
        line, _, _, _ = self._ops(int(self.orders[e]))
        px = 0.5 * (lo[0] + hi[0]) + 0.5 * (hi[0] - lo[0]) * line.nodes
        py = 0.5 * (lo[1] + hi[1]) + 0.5 * (hi[1] - lo[1]) * line.nodes
        pz = 0.5 * (lo[2] + hi[2]) + 0.5 * (hi[2] - lo[2]) * line.nodes
        X, Y, Z = np.meshgrid(px, py, pz, indexing="ij")
        return np.stack((X, Y, Z), axis=-1)

    def set_initial_condition(
        self,
        fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    ) -> None:
        """Evaluate ``fn(X, Y, Z) -> (n_var, m, m, m)`` on all elements."""
        if self.mode == "curved_hex":
            xyz = self.dg_mesh.xyz  # (ne, m, m, m, 3)
            val = np.asarray(fn(xyz[..., 0], xyz[..., 1], xyz[..., 2]), dtype=np.float64)
            if val.shape == (self.cfg.n_var, *xyz.shape[:-1]):
                val = np.moveaxis(val, 0, 1)
            if val.shape != self.state.shape:
                raise ValueError(
                    f"Initial condition shape {val.shape} does not match state {self.state.shape}"
                )
            self.state = val.copy()
        else:
            for e in range(self.n_elem):
                xyz = self.elem_xyz(e)
                val = np.asarray(fn(xyz[..., 0], xyz[..., 1], xyz[..., 2]), dtype=np.float64)
                if val.shape != self.states[e].shape:
                    raise ValueError(
                        f"Element {e} IC shape {val.shape} does not match {self.states[e].shape}"
                    )
                self.states[e] = val.copy()
            self._invalidate_cuda()
            self.mark_host_dirty()

    def total_integral(self) -> np.ndarray:
        """Compute exact domain integral ``integral(U dV)`` of shape ``(n_var,)``."""
        if self.mode == "curved_hex":
            w = self.dg_mesh.vol_weights.reshape(self.n_elem, *self.state.shape[2:])
            return np.einsum("eijk,evijk->v", w, self.state)
        self.sync_cuda_to_host()
        tot = np.zeros(self.cfg.n_var, dtype=np.float64)
        for e, o in enumerate(self.octants):
            lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
            J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
            line, _, _, _ = self._ops(int(self.orders[e]))
            w3 = line.weights[:, None, None] * line.weights[None, :, None] * line.weights[None, None, :]
            tot += J_e * np.einsum("ijk,vijk->v", w3, self.states[e])
        return tot

    def bucket_stats(self) -> dict[int, dict[str, int]]:
        """Return per-order ``OrderBucket[p]`` statistics."""
        return {
            int(p): {
                "n_elem": int(b.n_elem),
                "n_dof": int(b.n_dof * self.cfg.n_var),
                "n_conforming_faces": int(b.conforming_faces.shape[0]),
                "n_mortar_faces": int(b.mortar_faces.shape[0]),
                "n_boundary_faces": int(b.boundary_faces.shape[0]),
            }
            for p, b in sorted(self.buckets.items())
        }

    # ------------------------------------------------------------------
    # Octree topology & mortar assembly
    # ------------------------------------------------------------------
    def rebuild_topology(self) -> None:
        """Rebuild 2:1 face neighbor tables, OrderBucket[p], and mortar pairs."""
        if self.mode != "octree":
            return
        self.sync_cuda_to_host()
        self._invalidate_cuda()
        self.topology_version += 1
        self._host_dirty = True
        keys = [o.morton_key for o in self.octants]
        self._oct_keys = keys
        ne = self.n_elem
        owned_lim = self._owned_count
        if ne > 1 and any(keys[i] > keys[i + 1] for i in range(ne - 1)):
            sort_perm = sorted(range(ne), key=lambda i: keys[i])
            sorted_octs = [self.octants[i] for i in sort_perm]
            sorted_keys = [keys[i] for i in sort_perm]
        else:
            sort_perm = None
            sorted_octs = self.octants
            sorted_keys = keys
        nbr_primary = np.full((ne, 6), -1, dtype=np.int32)
        face_bc = np.zeros((ne, 6), dtype=np.int32)
        centroids = np.array(
            [o.centroid(origin=self.cfg.domain_origin, size=self.cfg.domain_size) for o in self.octants],
            dtype=np.float64,
        )

        conf_pairs: list[tuple[int, int, int, int]] = []
        mort_pairs: list[tuple[int, int, int, int, int, int, bool]] = []
        bnd_faces: list[tuple[int, int, int]] = []
        mortar_face_ids: dict[tuple[int, int], int] = {}

        for e, o in enumerate(self.octants):
            pe = int(self.orders[e])
            for f in range(6):
                opp = f ^ 1
                nb_phys = o.face_neighbor(f)
                if nb_phys is None:
                    bc_id = self._bc_ids[f]
                    if bc_id != 0:
                        if owned_lim is None or e < owned_lim:
                            face_bc[e, f] = bc_id
                            bnd_faces.append((e, f, bc_id))
                        continue
                    nb_same = _wrap_periodic(o, f)
                else:
                    nb_same = nb_phys

                sidx = compat.amr_balance.find_covering_octant_index(sorted_octs, sorted_keys, nb_same)
                if sidx < 0:
                    continue
                idx = sort_perm[sidx] if sort_perm is not None else sidx
                if owned_lim is not None and e >= owned_lim and idx >= owned_lim:
                    continue
                no = self.octants[idx]
                if no.level == o.level:
                    nbr_primary[e, f] = idx
                    pnb = int(self.orders[idx])
                    if pnb == pe:
                        if (e, f) < (idx, opp):
                            conf_pairs.append((e, f, idx, opp))
                    else:
                        if (e, f) < (idx, opp):
                            mid = len(mort_pairs)
                            mort_pairs.append((e, f, idx, opp, -1, -1, False))
                            mortar_face_ids[(e, f)] = mid
                            mortar_face_ids[(idx, opp)] = mid
                elif no.level == o.level - 1:
                    nbr_primary[e, f] = idx
                    cid = o.child_id
                    if f in (0, 1):
                        sa = 1 if (cid & 2) else 0
                        sb = 1 if (cid & 4) else 0
                    elif f in (2, 3):
                        sa = 1 if (cid & 1) else 0
                        sb = 1 if (cid & 4) else 0
                    else:
                        sa = 1 if (cid & 1) else 0
                        sb = 1 if (cid & 2) else 0
                    mid = len(mort_pairs)
                    mort_pairs.append((idx, opp, e, f, sa, sb, True))
                    mortar_face_ids[(e, f)] = mid
                    mortar_face_ids[(idx, opp)] = mid

        self._conforming_pairs = conf_pairs
        self._mortar_pairs = mort_pairs
        self._boundary_faces = bnd_faces
        self._elem_conforming = [[] for _ in range(ne)]
        for pair in conf_pairs:
            self._elem_conforming[pair[0]].append(pair)
            self._elem_conforming[pair[2]].append(pair)
        self._elem_mortar = [[] for _ in range(ne)]
        for pair in mort_pairs:
            self._elem_mortar[pair[0]].append(pair)
            self._elem_mortar[pair[2]].append(pair)
        self._elem_boundary = [[] for _ in range(ne)]
        for bf in bnd_faces:
            self._elem_boundary[bf[0]].append(bf)
        sizes = self.cfg.n_var * ((self.orders.astype(np.int64) + 1) ** 3)
        self._dof_offsets = np.concatenate(([0], np.cumsum(sizes)))

        # Precompute per-element bounds, side lengths, inverse Jacobians, and batched face groups
        bounds_arr = np.empty((ne, 2, 3), dtype=np.float64)
        for e, o in enumerate(self.octants):
            lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
            bounds_arr[e, 0] = lo
            bounds_arr[e, 1] = hi
        self._elem_bounds = bounds_arr
        self._elem_dxyz = bounds_arr[:, 1] - bounds_arr[:, 0]
        self._elem_inv_J = 8.0 / np.maximum(
            self._elem_dxyz[:, 0] * self._elem_dxyz[:, 1] * self._elem_dxyz[:, 2], 1e-30
        )

        conf_tmp: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
        for el, fl, er, fr in conf_pairs:
            p = int(self.orders[el])
            conf_tmp.setdefault((p, fl, fr), []).append((el, er))
        self._conf_groups = {
            k: (
                np.asarray([x[0] for x in v], dtype=np.int64),
                np.asarray([x[1] for x in v], dtype=np.int64),
            )
            for k, v in conf_tmp.items()
        }

        bnd_tmp: dict[tuple[int, int, int], list[int]] = {}
        for e, f, bc_id in bnd_faces:
            p = int(self.orders[e])
            bnd_tmp.setdefault((p, f, bc_id), []).append(e)
        self._bnd_groups = {k: np.asarray(v, dtype=np.int64) for k, v in bnd_tmp.items()}

        self.buckets = compat.amr_buckets.build_order_buckets(
            self.orders,
            centroids,
            nbr_primary,
            face_bc_ids=face_bc,
            mortar_face_ids=mortar_face_ids,
        )
        bpos = np.empty(ne, dtype=np.int64)
        for bucket in self.buckets.values():
            bpos[bucket.elem_ids] = np.arange(len(bucket.elem_ids), dtype=np.int64)
        self._bucket_pos = bpos
        self._rebuild_physics_caches()

    def _face_n_sJ(self, e: int, f: int) -> np.ndarray:
        lo, hi = self.octants[e].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        m = int(self.orders[e]) + 1
        sgn = -1.0 if (f % 2 == 0) else 1.0
        n_sJ = np.zeros((3, m, m), dtype=np.float64)
        if f in (0, 1):
            n_sJ[0] = sgn * 0.25 * dy * dz
        elif f in (2, 3):
            n_sJ[1] = sgn * 0.25 * dx * dz
        else:
            n_sJ[2] = sgn * 0.25 * dx * dy
        return n_sJ

    # ------------------------------------------------------------------
    # Spatial RHS & steady residual evaluation
    # ------------------------------------------------------------------
    def pack_state(self, states: Any | None = None) -> np.ndarray:
        """Pack current or given solver state into a 1D ``float64`` vector."""
        if self.mode == "curved_hex":
            u = self.state if states is None else states
            return np.ascontiguousarray(u, dtype=np.float64).ravel()
        st = self.states if states is None else states
        if not st:
            return np.empty(0, dtype=np.float64)
        return np.concatenate([np.asarray(u, dtype=np.float64).ravel() for u in st])

    def unpack_state(self, vec: np.ndarray) -> Any:
        """Unpack a 1D state vector into ``state`` / ``states`` element layout."""
        flat = np.asarray(vec, dtype=np.float64).ravel()
        if self.mode == "curved_hex":
            return flat.reshape(self.state.shape).copy()
        out: list[np.ndarray] = []
        off = 0
        for p in self.orders.tolist():
            m = int(p) + 1
            cnt = self.cfg.n_var * m * m * m
            out.append(flat[off : off + cnt].reshape(self.cfg.n_var, m, m, m).copy())
            off += cnt
        return out

    def eval_rhs(self, states: Any | None = None) -> Any:
        """Evaluate spatial AC-FR RHS ``dU/dtau``."""
        if self.mode == "curved_hex":
            u = self.state if states is None else states
            return self.ac_solver.eval_rhs(u)
        return self._eval_rhs_octree(self.states if states is None else states)

    def eval_steady_residual(self, states: Any | None = None) -> Any:
        """Evaluate steady balance residual ``R(U) = dU/dtau_spatial - sigma * (U - V_s)``."""
        if self.mode == "curved_hex":
            return self.eval_rhs(states)
        st = self.states if states is None else states
        rhs = self._eval_rhs_octree(st)
        if self._has_brinkman:
            for e in range(self.n_elem):
                sig = self._elem_sigma[e]
                if sig is not None:
                    rhs[e][1:4] -= sig[None, ...] * (st[e][1:4] - self._elem_solid_vel[e])
        return rhs

    def _elem_grad(self, ge: int, u: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo, hi = self.octants[ge].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        ux = (2.0 / dx) * np.einsum("ia,vajk->vijk", D, u[1:4])
        uy = (2.0 / dy) * np.einsum("ja,viak->vijk", D, u[1:4])
        uz = (2.0 / dz) * np.einsum("ka,vija->vijk", D, u[1:4])
        return ux, uy, uz

    def _elem_vol_and_grad(
        self,
        ge: int,
        u: np.ndarray,
        D: np.ndarray,
        out_rhs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        lo, hi = self.octants[ge].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        zeta = self.cfg.zeta
        nu = self.cfg.nu
        Fx, Fy, Fz = _ac_phys_flux_3d(u, zeta)
        out_rhs -= (2.0 / dx) * np.einsum("ia,vajk->vijk", D, Fx)
        out_rhs -= (2.0 / dy) * np.einsum("ja,viak->vijk", D, Fy)
        out_rhs -= (2.0 / dz) * np.einsum("ka,vija->vijk", D, Fz)

        grad_e: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if nu > 0.0:
            ux, uy, uz = self._elem_grad(ge, u, D)
            grad_e = (ux, uy, uz)
            lap_x = (2.0 / dx) * np.einsum("ia,vajk->vijk", D, ux)
            lap_y = (2.0 / dy) * np.einsum("ja,viak->vijk", D, uy)
            lap_z = (2.0 / dz) * np.einsum("ka,vija->vijk", D, uz)
            out_rhs[1:4] += nu * (lap_x + lap_y + lap_z)

        if self._elem_rad[ge]:
            vel_e = u[1:4]
            spd_e = np.linalg.norm(vel_e, axis=0)
            for rmask, d_vec, f_vec in self._elem_rad[ge]:
                sink = rmask[None, ...] * (
                    nu * d_vec[:, None, None, None] * vel_e
                    + 0.5 * f_vec[:, None, None, None] * spd_e[None, ...] * vel_e
                )
                out_rhs[1:4] -= sink

        if self.cfg.cornering is not None:
            c_spec = self.cfg.cornering
            radius = float(c_spec["radius_m"])
            omega_z = float(c_spec.get("omega_z", self.cfg.u_ref / radius))
            origin_c = tuple(c_spec.get("origin", (0.0, radius, 0.0)))
            xyz_flat = self.elem_xyz(ge).reshape(-1, 3)
            vel_flat = np.moveaxis(u[1:4], 0, -1).reshape(-1, 3)
            mrf_acc = compat.mrf(xyz_flat, vel_flat, (0.0, 0.0, omega_z), origin=origin_c)
            out_rhs[1:4] += np.moveaxis(mrf_acc.reshape(*u.shape[1:], 3), -1, 0)
        return grad_e

    def _accum_conforming_pair(
        self,
        el: int,
        fl: int,
        er: int,
        fr: int,
        st: list[np.ndarray],
        grads: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None,
        rhs_map: Any,
    ) -> None:
        zeta = self.cfg.zeta
        flux_type = self.cfg.flux_type
        nu = self.cfg.nu
        is_gll = self.cfg.node_type == "lobatto"
        p = int(self.orders[el])
        line, lL, lR, _ = self._ops(p)
        ul, ur = st[el], st[er]
        ql = _extract_face(ul, fl) if is_gll else _interp_face(ul, fl, line.rL, line.rR)
        qr = _extract_face(ur, fr) if is_gll else _interp_face(ur, fr, line.rL, line.rR)
        n_sJ = self._face_n_sJ(el, fl)
        psi = _ac_point_flux_sJ(ql, qr, n_sJ, zeta, flux_type)

        Fxl, Fyl, Fzl = _ac_phys_flux_3d(ul, zeta)
        Fcl = Fxl if fl in (0, 1) else (Fyl if fl in (2, 3) else Fzl)
        fvol_l = _extract_face(Fcl, fl) if is_gll else _interp_face(Fcl, fl, line.rL, line.rR)
        ns_l_s = n_sJ[0] if fl in (0, 1) else (n_sJ[1] if fl in (2, 3) else n_sJ[2])
        fvol_l_sJ = fvol_l * ns_l_s[None, :, :]

        Fxr, Fyr, Fzr = _ac_phys_flux_3d(ur, zeta)
        Fcr = Fxr if fr in (0, 1) else (Fyr if fr in (2, 3) else Fzr)
        fvol_r = _extract_face(Fcr, fr) if is_gll else _interp_face(Fcr, fr, line.rL, line.rR)
        n_sJ_r = self._face_n_sJ(er, fr)
        ns_r_s = n_sJ_r[0] if fr in (0, 1) else (n_sJ_r[1] if fr in (2, 3) else n_sJ_r[2])
        fvol_r_sJ = fvol_r * ns_r_s[None, :, :]

        lol, hil = self.octants[el].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
        Jl = ((hil[0] - lol[0]) * (hil[1] - lol[1]) * (hil[2] - lol[2])) / 8.0
        lor, hir = self.octants[er].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
        Jr = ((hir[0] - lor[0]) * (hir[1] - lor[1]) * (hir[2] - lor[2])) / 8.0

        if nu > 0.0 and grads is not None:
            axis = fl // 2
            gl_f = (
                _extract_face(grads[el][axis], fl)
                if is_gll
                else _interp_face(grads[el][axis], fl, line.rL, line.rR)
            )
            gr_f = (
                _extract_face(grads[er][axis], fr)
                if is_gll
                else _interp_face(grads[er][axis], fr, line.rL, line.rR)
            )
            sJ = np.maximum(np.linalg.norm(n_sJ, axis=0), 1e-30)
            h_n = hil[axis] - lol[axis]
            tau_v = nu * float((p + 1) ** 2) / max(h_n, 1e-12)
            visc_star = -nu * 0.5 * (gl_f + gr_f) * ns_l_s[None, :, :] + tau_v * (ql[1:4] - qr[1:4]) * sJ[None, :, :]
            psi[1:4] += visc_star
            fvol_l_sJ[1:4] += -nu * gl_f * ns_l_s[None, :, :]
            fvol_r_sJ[1:4] += -nu * gr_f * ns_r_s[None, :, :]

        _add_face_lift(rhs_map[el], fl, psi - fvol_l_sJ, lL if (fl % 2 == 0) else lR, 1.0 / Jl)
        _add_face_lift(rhs_map[er], fr, (-psi) - fvol_r_sJ, lL if (fr % 2 == 0) else lR, 1.0 / Jr)

    def _accum_mortar_pair(
        self,
        ec: int,
        fc: int,
        ef: int,
        ff: int,
        sa: int,
        sb: int,
        is_h: bool,
        st: list[np.ndarray],
        grads: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None,
        rhs_map: Any,
        nu_elem: list[np.ndarray] | None = None,
    ) -> None:
        zeta = self.cfg.zeta
        flux_type = self.cfg.flux_type
        nu = self.cfg.nu
        use_visc = (nu > 0.0) or (nu_elem is not None)
        is_gll = self.cfg.node_type == "lobatto"
        pc = int(self.orders[ec])
        pf = int(self.orders[ef])
        lc, lLc, lRc, _ = self._ops(pc)
        lf, lLf, lRf, _ = self._ops(pf)
        if is_h:
            opa_c, opa_f = self._h_mortar(pc, pf, sa)
            opb_c, opb_f = self._h_mortar(pc, pf, sb)
        else:
            opa_c, opa_f = self._p_mortar(pc, pf)
            opb_c, opb_f = opa_c, opa_f

        uc, uf = st[ec], st[ef]
        ql = _extract_face(uc, fc) if is_gll else _interp_face(uc, fc, lc.rL, lc.rR)
        qr = _extract_face(uf, ff) if is_gll else _interp_face(uf, ff, lf.rL, lf.rR)
        ns_c = self._face_n_sJ(ec, fc)

        qm_l = compat.amr_mortar.apply_mortar_2d(opa_c.P_e2m, opb_c.P_e2m, ql)
        qm_r = compat.amr_mortar.apply_mortar_2d(opa_f.P_e2m, opb_f.P_e2m, qr)
        ns_m = compat.amr_mortar.apply_mortar_2d(opa_c.P_e2m, opb_c.P_e2m, ns_c)
        psi_m = _ac_point_flux_sJ(qm_l, qm_r, ns_m, zeta, flux_type)

        loc, hic = self.octants[ec].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
        Jc = ((hic[0] - loc[0]) * (hic[1] - loc[1]) * (hic[2] - loc[2])) / 8.0
        lof, hif = self.octants[ef].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
        Jf = ((hif[0] - lof[0]) * (hif[1] - lof[1]) * (hif[2] - lof[2])) / 8.0

        nu_c_f: np.ndarray | float = nu
        nu_f_f: np.ndarray | float = nu
        if use_visc and grads is not None:
            axis = fc // 2
            gc_raw = (
                _extract_face(grads[ec][axis], fc)
                if is_gll
                else _interp_face(grads[ec][axis], fc, lc.rL, lc.rR)
            )
            gf_raw = (
                _extract_face(grads[ef][axis], ff)
                if is_gll
                else _interp_face(grads[ef][axis], ff, lf.rL, lf.rR)
            )
            if nu_elem is not None:
                nu_c_f = _extract_face(nu_elem[ec][None], fc)[0] if is_gll else _interp_face(nu_elem[ec][None], fc, lc.rL, lc.rR)[0]
                nu_f_f = _extract_face(nu_elem[ef][None], ff)[0] if is_gll else _interp_face(nu_elem[ef][None], ff, lf.rL, lf.rR)[0]
                gc_f = nu_c_f[None, :, :] * gc_raw
                gf_f = nu_f_f[None, :, :] * gf_raw
            else:
                gc_f = nu * gc_raw
                gf_f = nu * gf_raw
            gc_m = compat.amr_mortar.apply_mortar_2d(opa_c.P_e2m, opb_c.P_e2m, gc_f)
            gf_m = compat.amr_mortar.apply_mortar_2d(opa_f.P_e2m, opb_f.P_e2m, gf_f)
            ns_m_s = ns_m[0] if fc in (0, 1) else (ns_m[1] if fc in (2, 3) else ns_m[2])
            sJ_m = np.maximum(np.linalg.norm(ns_m, axis=0), 1e-30)
            h_n = min(hic[axis] - loc[axis], hif[axis] - lof[axis])
            p_m = max(pc, pf)
            nu_m_eff = (
                0.5 * (float(np.mean(nu_c_f)) + float(np.mean(nu_f_f)))
                if nu_elem is not None
                else nu
            )
            tau_v = nu_m_eff * float((p_m + 1) ** 2) / max(h_n, 1e-12)
            psi_m[1:4] += (
                -0.5 * (gc_m + gf_m) * ns_m_s[None, :, :]
                + tau_v * (qm_l[1:4] - qm_r[1:4]) * sJ_m[None, :, :]
            )

        fl_proj = compat.amr_mortar.apply_mortar_2d(opa_c.P_m2e, opb_c.P_m2e, psi_m)
        fr_proj = compat.amr_mortar.apply_mortar_2d(opa_f.P_m2e, opb_f.P_m2e, psi_m)

        Fxc, Fyc, Fzc = _ac_phys_flux_3d(uc, zeta)
        Fcc = Fxc if fc in (0, 1) else (Fyc if fc in (2, 3) else Fzc)
        fvol_c = _extract_face(Fcc, fc) if is_gll else _interp_face(Fcc, fc, lc.rL, lc.rR)
        ns_c_s = ns_c[0] if fc in (0, 1) else (ns_c[1] if fc in (2, 3) else ns_c[2])
        fvol_c_flux = fvol_c * ns_c_s[None, :, :]
        if use_visc and grads is not None:
            axis = fc // 2
            gc_raw = (
                _extract_face(grads[ec][axis], fc)
                if is_gll
                else _interp_face(grads[ec][axis], fc, lc.rL, lc.rR)
            )
            gc_scaled = nu_c_f[None, :, :] * gc_raw if nu_elem is not None else nu * gc_raw
            fvol_c_flux[1:4] += -gc_scaled * ns_c_s[None, :, :]
        fvol_c_sub = compat.amr_mortar.apply_mortar_2d(
            opa_c.P_m2e,
            opb_c.P_m2e,
            compat.amr_mortar.apply_mortar_2d(opa_c.P_e2m, opb_c.P_e2m, fvol_c_flux),
        )

        Fxf, Fyf, Fzf = _ac_phys_flux_3d(uf, zeta)
        Fcf = Fxf if ff in (0, 1) else (Fyf if ff in (2, 3) else Fzf)
        fvol_f = _extract_face(Fcf, ff) if is_gll else _interp_face(Fcf, ff, lf.rL, lf.rR)
        ns_f = self._face_n_sJ(ef, ff)
        ns_f_s = ns_f[0] if ff in (0, 1) else (ns_f[1] if ff in (2, 3) else ns_f[2])
        fvol_f_sJ = fvol_f * ns_f_s[None, :, :]
        if use_visc and grads is not None:
            axis = ff // 2
            gf_raw = (
                _extract_face(grads[ef][axis], ff)
                if is_gll
                else _interp_face(grads[ef][axis], ff, lf.rL, lf.rR)
            )
            gf_scaled = nu_f_f[None, :, :] * gf_raw if nu_elem is not None else nu * gf_raw
            fvol_f_sJ[1:4] += -gf_scaled * ns_f_s[None, :, :]

        _add_face_lift(rhs_map[ec], fc, fl_proj - fvol_c_sub, lLc if (fc % 2 == 0) else lRc, 1.0 / Jc)
        _add_face_lift(rhs_map[ef], ff, (-fr_proj) - fvol_f_sJ, lLf if (ff % 2 == 0) else lRf, 1.0 / Jf)

    def _accum_boundary_face(
        self,
        e: int,
        f: int,
        bc_id: int,
        st: list[np.ndarray],
        grads: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None,
        rhs_map: Any,
    ) -> None:
        zeta = self.cfg.zeta
        flux_type = self.cfg.flux_type
        nu = self.cfg.nu
        is_gll = self.cfg.node_type == "lobatto"
        p = int(self.orders[e])
        line, lL, lR, _ = self._ops(p)
        u = st[e]
        ql = _extract_face(u, f) if is_gll else _interp_face(u, f, line.rL, line.rR)
        n_sJ = self._face_n_sJ(e, f)
        sJ = np.maximum(np.linalg.norm(n_sJ, axis=0), 1e-30)
        n_hat = n_sJ / sJ[None, :, :]
        wall_v_eff = (
            (float(self.cfg.ground_speed), 0.0, 0.0)
            if (f == 4 and bc_id == 2 and self.cfg.ground_speed != 0.0)
            else self.cfg.wall_vel
        )
        qr = _bc_ghost_state(
            ql,
            n_hat,
            bc_id,
            inlet_vel=self.cfg.inlet_vel,
            wall_vel=wall_v_eff,
            p_out=self.cfg.p_out,
        )
        psi = _ac_point_flux_sJ(ql, qr, n_sJ, zeta, flux_type)

        Fx, Fy, Fz = _ac_phys_flux_3d(u, zeta)
        Fc = Fx if f in (0, 1) else (Fy if f in (2, 3) else Fz)
        fvol = _extract_face(Fc, f) if is_gll else _interp_face(Fc, f, line.rL, line.rR)
        ns_s = n_sJ[0] if f in (0, 1) else (n_sJ[1] if f in (2, 3) else n_sJ[2])
        fvol_sJ = fvol * ns_s[None, :, :]

        lo, hi = self.octants[e].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
        J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
        if nu > 0.0 and grads is not None:
            axis = f // 2
            g_f = (
                _extract_face(grads[e][axis], f)
                if is_gll
                else _interp_face(grads[e][axis], f, line.rL, line.rR)
            )
            h_n = hi[axis] - lo[axis]
            tau_v = nu * float((p + 1) ** 2) / max(h_n, 1e-12)
            psi[1:4] += -nu * g_f * ns_s[None, :, :] + tau_v * (ql[1:4] - qr[1:4]) * sJ[None, :, :]
            fvol_sJ[1:4] += -nu * g_f * ns_s[None, :, :]

        _add_face_lift(rhs_map[e], f, psi - fvol_sJ, lL if (f % 2 == 0) else lR, 1.0 / J_e)

    def eval_local_steady_residual(self, st: list[np.ndarray], elem_id: int) -> dict[int, np.ndarray]:
        """Evaluate steady-residual terms depending on ``st[elem_id]`` over its face stencil."""
        if self.mode != "octree":
            raise ValueError("eval_local_steady_residual requires mode='octree'")
        out: dict[int, np.ndarray] = {elem_id: np.zeros_like(st[elem_id])}
        for el, _, er, _ in self._elem_conforming[elem_id]:
            if el not in out:
                out[el] = np.zeros_like(st[el])
            if er not in out:
                out[er] = np.zeros_like(st[er])
        for ec, _, ef, _, _, _, _ in self._elem_mortar[elem_id]:
            if ec not in out:
                out[ec] = np.zeros_like(st[ec])
            if ef not in out:
                out[ef] = np.zeros_like(st[ef])

        p_e = int(self.orders[elem_id])
        line_e, _, _, _ = self._ops(p_e)
        nu = self.cfg.nu
        grads: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
        if nu > 0.0:
            grads = {}
            for nb in out:
                if nb == elem_id:
                    continue
                ln_nb, _, _, _ = self._ops(int(self.orders[nb]))
                grads[nb] = self._elem_grad(nb, st[nb], ln_nb.D)
            grads[elem_id] = self._elem_vol_and_grad(elem_id, st[elem_id], line_e.D, out[elem_id])  # type: ignore[assignment]
        else:
            self._elem_vol_and_grad(elem_id, st[elem_id], line_e.D, out[elem_id])

        if self._has_brinkman:
            sig = self._elem_sigma[elem_id]
            if sig is not None:
                out[elem_id][1:4] -= sig[None, ...] * (st[elem_id][1:4] - self._elem_solid_vel[elem_id])

        for el, fl, er, fr in self._elem_conforming[elem_id]:
            self._accum_conforming_pair(el, fl, er, fr, st, grads, out)  # type: ignore[arg-type]
        for ec, fc, ef, ff, sa, sb, is_h in self._elem_mortar[elem_id]:
            self._accum_mortar_pair(ec, fc, ef, ff, sa, sb, is_h, st, grads, out)  # type: ignore[arg-type]
        for bf in self._elem_boundary[elem_id]:
            self._accum_boundary_face(bf[0], bf[1], bf[2], st, grads, out)  # type: ignore[arg-type]
        return out

    def _apply_element_volume_sources(
        self,
        ge: int,
        u_e: np.ndarray,
        rhs_e: np.ndarray,
        *,
        nu: float | None = None,
    ) -> None:
        """Apply shared radiator Darcy-Forchheimer & cornering MRF volume sources to ``rhs_e[1:4]``."""
        nu_val = self.cfg.nu if nu is None else float(nu)
        if self._elem_rad[ge]:
            vel_e = u_e[1:4]
            spd_e = np.linalg.norm(vel_e, axis=0)
            for rmask, d_vec, f_vec in self._elem_rad[ge]:
                sink = rmask[None, ...] * (
                    nu_val * d_vec[:, None, None, None] * vel_e
                    + 0.5 * f_vec[:, None, None, None] * spd_e[None, ...] * vel_e
                )
                rhs_e[1:4] -= sink
        if self.cfg.cornering is not None:
            c_spec = self.cfg.cornering
            radius = float(c_spec["radius_m"])
            omega_z = float(c_spec.get("omega_z", self.cfg.u_ref / radius))
            origin_c = tuple(c_spec.get("origin", (0.0, radius, 0.0)))
            xyz_flat = self.elem_xyz(ge).reshape(-1, 3)
            vel_flat = np.moveaxis(u_e[1:4], 0, -1).reshape(-1, 3)
            mrf_acc = compat.mrf(xyz_flat, vel_flat, (0.0, 0.0, omega_z), origin=origin_c)
            rhs_e[1:4] += np.moveaxis(mrf_acc.reshape(*u_e.shape[1:], 3), -1, 0)

    def _eval_rhs_octree(self, st: list[np.ndarray]) -> list[np.ndarray]:
        zeta = self.cfg.zeta
        flux_type = self.cfg.flux_type
        nu = self.cfg.nu
        turb_mode = str(self.cfg.turb_model).strip().lower()
        use_les = turb_mode in ("wale", "smagorinsky", "mixing_length")
        use_visc = (nu > 0.0) or use_les
        is_gll = self.cfg.node_type == "lobatto"
        inv_dxyz = 2.0 / np.maximum(self._elem_dxyz, 1e-30)
        bpos = self._bucket_pos

        # 1. Batched volume flux divergence per OrderBucket[p]
        u_bmap: dict[int, np.ndarray] = {}
        fx_bmap: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        rhs_bmap: dict[int, np.ndarray] = {}
        grad_bmap: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        vgrad_bmap: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        nu_bmap: dict[int, np.ndarray] = {}

        for p, bucket in self.buckets.items():
            ids = bucket.elem_ids
            line, _, _, _ = self._ops(p)
            D = line.D
            u_b = np.stack([st[int(e)] for e in ids], axis=0)
            Fx, Fy, Fz = _ac_phys_flux_3d_batch(u_b, zeta)
            dx_inv = inv_dxyz[ids]
            div_x = dx_inv[:, 0, None, None, None, None] * np.einsum("ia,evajk->evijk", D, Fx)
            div_y = dx_inv[:, 1, None, None, None, None] * np.einsum("ja,eviak->evijk", D, Fy)
            div_z = dx_inv[:, 2, None, None, None, None] * np.einsum("ka,evija->evijk", D, Fz)
            rhs_b = -(div_x + div_y + div_z)

            if use_visc:
                ux_b = dx_inv[:, 0, None, None, None, None] * np.einsum("ia,evajk->evijk", D, u_b[:, 1:4])
                uy_b = dx_inv[:, 1, None, None, None, None] * np.einsum("ja,eviak->evijk", D, u_b[:, 1:4])
                uz_b = dx_inv[:, 2, None, None, None, None] * np.einsum("ka,evija->evijk", D, u_b[:, 1:4])
                grad_bmap[p] = (ux_b, uy_b, uz_b)
                if use_les:
                    d_elem = self._elem_dxyz[ids]
                    delta_e = ((d_elem[:, 0] * d_elem[:, 1] * d_elem[:, 2]) ** (1.0 / 3.0)) / float(p + 1)
                    cw = 0.325 if turb_mode == "wale" else 0.17
                    nu_eff_b = nu + _wale_eddy_viscosity_batch(
                        ux_b, uy_b, uz_b, delta_e, c_w=cw, nu_mol=max(nu, 1e-6)
                    )
                    nu_bmap[p] = nu_eff_b
                    vx_b = nu_eff_b[:, None] * ux_b
                    vy_b = nu_eff_b[:, None] * uy_b
                    vz_b = nu_eff_b[:, None] * uz_b
                    vgrad_bmap[p] = (vx_b, vy_b, vz_b)
                else:
                    vx_b, vy_b, vz_b = nu * ux_b, nu * uy_b, nu * uz_b
                    vgrad_bmap[p] = (vx_b, vy_b, vz_b)
                lap = (
                    dx_inv[:, 0, None, None, None, None] * np.einsum("ia,evajk->evijk", D, vx_b)
                    + dx_inv[:, 1, None, None, None, None] * np.einsum("ja,eviak->evijk", D, vy_b)
                    + dx_inv[:, 2, None, None, None, None] * np.einsum("ka,evija->evijk", D, vz_b)
                )
                rhs_b[:, 1:4] += lap

            for local_idx, ge in enumerate(ids.tolist()):
                self._apply_element_volume_sources(ge, u_b[local_idx], rhs_b[local_idx], nu=nu)

            u_bmap[p] = u_b
            fx_bmap[p] = (Fx, Fy, Fz)
            rhs_bmap[p] = rhs_b

        # 2. Batched conforming same-level same-order interior faces
        for (p, fl, fr), (el_ids, er_ids) in self._conf_groups.items():
            line, lL, lR, _ = self._ops(p)
            m = p + 1
            pos_l = bpos[el_ids]
            pos_r = bpos[er_ids]
            u_b = u_bmap[p]
            ul_b = u_b[pos_l]
            ur_b = u_b[pos_r]
            ql = _extract_face_batch(ul_b, fl) if is_gll else _interp_face_batch(ul_b, fl, line.rL, line.rR)
            qr = _extract_face_batch(ur_b, fr) if is_gll else _interp_face_batch(ur_b, fr, line.rL, line.rR)

            axis = fl // 2
            t1, t2 = (1, 2) if axis == 0 else ((0, 2) if axis == 1 else (0, 1))
            d_l = self._elem_dxyz[el_ids]
            area_scale = 0.25 * d_l[:, t1] * d_l[:, t2]
            sgn_l = -1.0 if (fl % 2 == 0) else 1.0
            n_sJ = np.zeros((len(el_ids), 3, m, m), dtype=np.float64)
            n_sJ[:, axis] = (sgn_l * area_scale)[:, None, None]
            psi = _ac_point_flux_sJ_batch(ql, qr, n_sJ, zeta, flux_type)

            Fcl_b = fx_bmap[p][axis][pos_l]
            Fcr_b = fx_bmap[p][fr // 2][pos_r]
            fvol_l = _extract_face_batch(Fcl_b, fl) if is_gll else _interp_face_batch(Fcl_b, fl, line.rL, line.rR)
            fvol_r = _extract_face_batch(Fcr_b, fr) if is_gll else _interp_face_batch(Fcr_b, fr, line.rL, line.rR)
            ns_l_s = n_sJ[:, axis]  # (n_f, m, m)
            d_r = self._elem_dxyz[er_ids]
            sgn_r = -1.0 if (fr % 2 == 0) else 1.0
            rt1, rt2 = (1, 2) if (fr // 2) == 0 else ((0, 2) if (fr // 2) == 1 else (0, 1))
            ns_r_s = (sgn_r * 0.25 * d_r[:, rt1] * d_r[:, rt2])[:, None, None]
            fvol_l_sJ = fvol_l * ns_l_s[:, None, :, :]
            fvol_r_sJ = fvol_r * ns_r_s[:, None, :, :]

            if use_visc:
                vg_ax_l = vgrad_bmap[p][axis][pos_l]
                vg_ax_r = vgrad_bmap[p][axis][pos_r]
                gl_f = _extract_face_batch(vg_ax_l, fl) if is_gll else _interp_face_batch(vg_ax_l, fl, line.rL, line.rR)
                gr_f = _extract_face_batch(vg_ax_r, fr) if is_gll else _interp_face_batch(vg_ax_r, fr, line.rL, line.rR)
                sJ = np.maximum(np.abs(ns_l_s), 1e-30)
                if use_les:
                    nu_l = _extract_face_batch(nu_bmap[p][pos_l][:, None], fl) if is_gll else _interp_face_batch(nu_bmap[p][pos_l][:, None], fl, line.rL, line.rR)
                    nu_r = _extract_face_batch(nu_bmap[p][pos_r][:, None], fr) if is_gll else _interp_face_batch(nu_bmap[p][pos_r][:, None], fr, line.rL, line.rR)
                    nu_face = 0.5 * (nu_l[:, 0] + nu_r[:, 0])
                    tau_v = nu_face * float((p + 1) ** 2) / np.maximum(d_l[:, axis], 1e-12)[:, None, None]
                else:
                    tau_v = (nu * float((p + 1) ** 2) / np.maximum(d_l[:, axis], 1e-12))[:, None, None]
                visc_star = (
                    -0.5 * (gl_f + gr_f) * ns_l_s[:, None, :, :]
                    + tau_v[:, None, :, :] * (ql[:, 1:4] - qr[:, 1:4]) * sJ[:, None, :, :]
                )
                psi[:, 1:4] += visc_star
                fvol_l_sJ[:, 1:4] += -gl_f * ns_l_s[:, None, :, :]
                fvol_r_sJ[:, 1:4] += -gr_f * ns_r_s[:, None, :, :]

            diff_l = psi - fvol_l_sJ
            diff_r = (-psi) - fvol_r_sJ
            lw_l = (-self._elem_inv_J[el_ids])[:, None] * (lL if (fl % 2 == 0) else lR)[None, :]
            lw_r = (-self._elem_inv_J[er_ids])[:, None] * (lL if (fr % 2 == 0) else lR)[None, :]

            rhs_b = rhs_bmap[p]
            if fl in (0, 1):
                np.add.at(rhs_b, pos_l, lw_l[:, None, :, None, None] * diff_l[:, :, None, :, :])
            elif fl in (2, 3):
                np.add.at(rhs_b, pos_l, lw_l[:, None, None, :, None] * diff_l[:, :, :, None, :])
            else:
                np.add.at(rhs_b, pos_l, lw_l[:, None, None, None, :] * diff_l[:, :, :, :, None])

            if fr in (0, 1):
                np.add.at(rhs_b, pos_r, lw_r[:, None, :, None, None] * diff_r[:, :, None, :, :])
            elif fr in (2, 3):
                np.add.at(rhs_b, pos_r, lw_r[:, None, None, :, None] * diff_r[:, :, :, None, :])
            else:
                np.add.at(rhs_b, pos_r, lw_r[:, None, None, None, :] * diff_r[:, :, :, :, None])

        # 3. Non-periodic boundary faces (batched per (p, f, bc_id))
        for (p, f, bc_id), e_ids in self._bnd_groups.items():
            line, lL, lR, _ = self._ops(p)
            m = p + 1
            pos = bpos[e_ids]
            u_sub = u_bmap[p][pos]
            ql = _extract_face_batch(u_sub, f) if is_gll else _interp_face_batch(u_sub, f, line.rL, line.rR)

            axis = f // 2
            t1, t2 = (1, 2) if axis == 0 else ((0, 2) if axis == 1 else (0, 1))
            d_e = self._elem_dxyz[e_ids]
            sgn = -1.0 if (f % 2 == 0) else 1.0
            n_sJ = np.zeros((len(e_ids), 3, m, m), dtype=np.float64)
            n_sJ[:, axis] = (sgn * 0.25 * d_e[:, t1] * d_e[:, t2])[:, None, None]
            sJ = np.maximum(np.linalg.norm(n_sJ, axis=1), 1e-30)
            n_hat = n_sJ / sJ[:, None, :, :]
            wall_v_eff = (
                (float(self.cfg.ground_speed), 0.0, 0.0)
                if (f == 4 and bc_id == 2 and self.cfg.ground_speed != 0.0)
                else self.cfg.wall_vel
            )
            qr = _bc_ghost_state_batch(
                ql,
                n_hat,
                bc_id,
                inlet_vel=self.cfg.inlet_vel,
                wall_vel=wall_v_eff,
                p_out=self.cfg.p_out,
            )
            psi = _ac_point_flux_sJ_batch(ql, qr, n_sJ, zeta, flux_type)
            Fc_b = fx_bmap[p][axis][pos]
            fvol = _extract_face_batch(Fc_b, f) if is_gll else _interp_face_batch(Fc_b, f, line.rL, line.rR)
            ns_s = n_sJ[:, axis]
            fvol_sJ = fvol * ns_s[:, None, :, :]

            if use_visc:
                vg_ax = vgrad_bmap[p][axis][pos]
                g_f = _extract_face_batch(vg_ax, f) if is_gll else _interp_face_batch(vg_ax, f, line.rL, line.rR)
                if use_les:
                    nu_e = _extract_face_batch(nu_bmap[p][pos][:, None], f) if is_gll else _interp_face_batch(nu_bmap[p][pos][:, None], f, line.rL, line.rR)
                    tau_v = nu_e[:, 0] * float((p + 1) ** 2) / np.maximum(d_e[:, axis], 1e-12)[:, None, None]
                else:
                    tau_v = (nu * float((p + 1) ** 2) / np.maximum(d_e[:, axis], 1e-12))[:, None, None]
                psi[:, 1:4] += (
                    -g_f * ns_s[:, None, :, :]
                    + tau_v[:, None, :, :] * (ql[:, 1:4] - qr[:, 1:4]) * sJ[:, None, :, :]
                )
                fvol_sJ[:, 1:4] += -g_f * ns_s[:, None, :, :]

            diff_b = psi - fvol_sJ
            lw = (-self._elem_inv_J[e_ids])[:, None] * (lL if (f % 2 == 0) else lR)[None, :]
            rhs_b = rhs_bmap[p]
            if f in (0, 1):
                rhs_b[pos] += lw[:, None, :, None, None] * diff_b[:, :, None, :, :]
            elif f in (2, 3):
                rhs_b[pos] += lw[:, None, None, :, None] * diff_b[:, :, :, None, :]
            else:
                rhs_b[pos] += lw[:, None, None, None, :] * diff_b[:, :, :, :, None]

        # Scatter back to per-element list for mortar pass & return
        rhs = [np.empty_like(u) for u in st]
        for p, bucket in self.buckets.items():
            rhs_b = rhs_bmap[p]
            for local_idx, ge in enumerate(bucket.elem_ids.tolist()):
                rhs[ge] = rhs_b[local_idx]

        # 4. Non-conforming p-Mortar & 1->4 h-Mortar faces (Scheme A conservative + FSP)
        if self._mortar_pairs:
            grads_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
            nu_list: list[np.ndarray] | None = None
            if use_visc:
                grads_list = [
                    (
                        grad_bmap[int(self.orders[e])][0][bpos[e]],
                        grad_bmap[int(self.orders[e])][1][bpos[e]],
                        grad_bmap[int(self.orders[e])][2][bpos[e]],
                    )
                    for e in range(self.n_elem)
                ]
                if use_les:
                    nu_list = [nu_bmap[int(self.orders[e])][bpos[e]] for e in range(self.n_elem)]
            for ec, fc, ef, ff, sa, sb, is_h in self._mortar_pairs:
                self._accum_mortar_pair(ec, fc, ef, ff, sa, sb, is_h, st, grads_list, rhs, nu_elem=nu_list)

        return rhs

    # ------------------------------------------------------------------
    # Indicators & genuine h/p-adaptation
    # ------------------------------------------------------------------
    def compute_indicators(
        self,
        *,
        indicator_field: str = "auto",
    ) -> compat.amr_indicators.IndicatorResult:
        """Compute Houston-Suli (2005) modal decay, Sobolev regularity, and Persson-Peraire."""
        if self.mode == "curved_hex":
            return _combine_indicators(
                self.state, node_type=self.cfg.node_type, indicator_field=indicator_field
            )
        ne = self.n_elem
        theta_hat = np.zeros(ne, dtype=np.float64)
        theta_axes = np.zeros((ne, 3), dtype=np.float64)
        sobolev_k = np.full(ne, float("inf"), dtype=np.float64)
        persson_s = np.full(ne, -16.0, dtype=np.float64)
        error_est = np.zeros(ne, dtype=np.float64)
        for p, bucket in self.buckets.items():
            ids = bucket.elem_ids
            u_b = np.stack([self.states[int(e)] for e in ids], axis=0)
            ind = _combine_indicators(
                u_b, node_type=self.cfg.node_type, indicator_field=indicator_field
            )
            theta_hat[ids] = ind.theta_hat
            theta_axes[ids] = ind.theta_axes
            sobolev_k[ids] = ind.sobolev_k
            persson_s[ids] = ind.persson_s
            error_est[ids] = ind.error_est
        return compat.amr_indicators.IndicatorResult(
            theta_hat=theta_hat,
            theta_axes=theta_axes,
            sobolev_k=sobolev_k,
            persson_s=persson_s,
            error_est=error_est,
        )

    def adapt_hp(
        self,
        *,
        indicator_field: str = "auto",
        dorfler_theta: float | None = None,
        smoothness_threshold: float | None = None,
        p_min: int | None = None,
        p_max: int | None = None,
        max_level: int | None = None,
        use_sobolev: bool | None = None,
    ) -> HPAdaptationReport:
        """Execute Houston-Suli h/p-adaptation with 2:1 balance & conservative L2 transfer."""
        if self.mode == "octree":
            self.sync_cuda_to_host()
        theta_d = self.cfg.dorfler_theta if dorfler_theta is None else float(dorfler_theta)
        theta_hp = (
            self.cfg.smoothness_threshold
            if smoothness_threshold is None
            else float(smoothness_threshold)
        )
        p_lo = self.cfg.p_min if p_min is None else int(p_min)
        p_hi = self.cfg.p_max if p_max is None else int(p_max)
        l_max = self.cfg.max_level if max_level is None else int(max_level)
        use_sob = self.cfg.use_sobolev if use_sobolev is None else bool(use_sobolev)

        n_before = self.n_elem
        int_before = self.total_integral()
        ind = self.compute_indicators(indicator_field=indicator_field)
        decisions = compat.amr_indicators.classify_hp_decisions(
            ind,
            self.orders,
            marking="dorfler",
            theta_d=theta_d,
            theta_hp=theta_hp,
            coarsen_frac=self.cfg.coarsen_frac,
            p_min=p_lo,
            p_max=p_hi,
            use_sobolev=use_sob,
        )

        finite_sob = ind.sobolev_k[np.isfinite(ind.sobolev_k)]
        ind_summary = {
            "theta_hat_mean": float(np.mean(ind.theta_hat)) if n_before else 0.0,
            "theta_hat_max": float(np.max(ind.theta_hat)) if n_before else 0.0,
            "theta_hat_min": float(np.min(ind.theta_hat)) if n_before else 0.0,
            "sobolev_k_min": float(np.min(finite_sob)) if finite_sob.size else float("inf"),
            "persson_s_max": float(np.max(ind.persson_s)) if n_before else -16.0,
            "error_est_max": float(np.max(ind.error_est)) if n_before else 0.0,
            "decisions": {
                k: int(np.sum(decisions == k))
                for k in ("keep", "p_refine", "h_refine", "coarsen")
            },
        }

        if self.mode == "curved_hex":
            # Uniform p-elevation when conforming curved-hex mesh has p_refine recommendations
            p_cur = int(self.orders[0])
            n_p_enr = 0
            n_p_crs = 0
            if int(np.sum(decisions == "p_refine")) > 0 and p_cur < p_hi and self._xs is not None:
                p_new = p_cur + 1
                new_state = compat.amr_transfer.transfer_p_order_conservative(
                    self.state, p_dst=p_new, node_type=self.cfg.node_type
                )
                self.ac_solver = self._build_ac_hex_solver(
                    p_new, xs=self._xs, ys=self._ys, zs=self._zs
                )
                self.dg_mesh = self.ac_solver.dg_mesh
                self.state = new_state
                self.orders = np.full(self.dg_mesh.n_elem, p_new, dtype=np.int32)
                centroids = self.dg_mesh.xyz.mean(axis=(1, 2, 3))
                self.buckets = compat.amr_buckets.build_order_buckets(
                    self.orders,
                    centroids,
                    self.dg_mesh.neighbors,
                    face_bc_ids=self.dg_mesh.face_bc_ids,
                )
                n_p_enr = self.n_elem
            int_after = self.total_integral()
            denom = max(float(np.linalg.norm(int_before)), 1.0)
            cons_err = float(np.linalg.norm(int_after - int_before)) / denom
            return HPAdaptationReport(
                n_h_refined=0,
                n_p_enriched=n_p_enr,
                n_p_coarsened=n_p_crs,
                n_elem_before=n_before,
                n_elem_after=self.n_elem,
                order_histogram=self.order_histogram,
                max_level=0,
                total_dofs=self.total_dofs,
                conservation_error=cons_err,
                balanced_2to1=True,
                indicator_summary=ind_summary,
            )

        # Octree mode: genuine mixed h-refinement + p-enrichment + p-coarsening + 2:1 balance
        n_h_ref = 0
        n_p_enr = 0
        n_p_crs = 0
        new_oct_map: dict[Any, tuple[int, np.ndarray]] = {}
        for e, o in enumerate(self.octants):
            pe = int(self.orders[e])
            ue = self.states[e]
            dec = decisions[e]
            if dec == "h_refine" and o.level < l_max:
                n_h_ref += 1
                kids = compat.octree.refine_octant_iso(o)
                uk = compat.amr_transfer.transfer_parent_to_children_1to8(
                    ue, p_dst=pe, node_type=self.cfg.node_type
                )
                for cid, ko in enumerate(kids):
                    new_oct_map[ko] = (pe, uk[cid])
            elif dec == "p_refine" and pe < p_hi:
                n_p_enr += 1
                up = compat.amr_transfer.transfer_p_order_conservative(
                    ue, p_dst=pe + 1, node_type=self.cfg.node_type
                )
                new_oct_map[o] = (pe + 1, up)
            elif dec == "coarsen" and pe > p_lo:
                n_p_crs += 1
                uc = compat.amr_transfer.transfer_p_order_conservative(
                    ue, p_dst=pe - 1, node_type=self.cfg.node_type
                )
                new_oct_map[o] = (pe - 1, uc)
            else:
                new_oct_map[o] = (pe, ue)

        balanced = compat.amr_balance.balance_2to1_face(list(new_oct_map.keys()))
        is_bal = compat.amr_balance.is_2to1_face_balanced(balanced)

        cur_map = dict(new_oct_map)

        def _resolve_state(target: Any) -> tuple[int, np.ndarray]:
            if target in cur_map:
                return cur_map[target]
            par = target.parent
            par_p, par_u = _resolve_state(par)
            kids = compat.octree.refine_octant_iso(par)
            uk = compat.amr_transfer.transfer_parent_to_children_1to8(
                par_u, p_dst=par_p, node_type=self.cfg.node_type
            )
            for cid, ko in enumerate(kids):
                cur_map[ko] = (par_p, uk[cid])
            return cur_map[target]

        final_octs: list[Any] = []
        final_ords: list[int] = []
        final_states: list[np.ndarray] = []
        for o in balanced:
            po, uo = _resolve_state(o)
            final_octs.append(o)
            final_ords.append(po)
            final_states.append(uo)

        self.octants = final_octs
        self.orders = np.asarray(final_ords, dtype=np.int32)
        self.states = final_states
        self.rebuild_topology()

        int_after = self.total_integral()
        denom = max(float(np.linalg.norm(int_before)), 1.0)
        cons_err = float(np.linalg.norm(int_after - int_before)) / denom

        return HPAdaptationReport(
            n_h_refined=n_h_ref,
            n_p_enriched=n_p_enr,
            n_p_coarsened=n_p_crs,
            n_elem_before=n_before,
            n_elem_after=self.n_elem,
            order_histogram=self.order_histogram,
            max_level=self.max_level,
            total_dofs=self.total_dofs,
            conservation_error=cons_err,
            balanced_2to1=bool(is_bal),
            indicator_summary=ind_summary,
        )

    # ------------------------------------------------------------------
    # Time integration & aero force integration
    # ------------------------------------------------------------------
    def estimate_dt(self, cfl: float | None = None) -> float:
        """Compute CFL-safe pseudo-time step across all elements and orders."""
        cfl_eff = self.cfg.cfl if cfl is None else float(cfl)
        ws = math.sqrt(self.cfg.u_ref ** 2 + self.cfg.zeta) + abs(self.cfg.u_ref)
        if self.mode == "curved_hex":
            h_min = float(np.min(self.dg_mesh.h_min_elem))
            p = int(self.ac_solver.p)
            dt_adv = cfl_eff * h_min / (max(ws, 1e-12) * float((p + 1) ** 2))
            if self.cfg.nu > 0.0:
                dt_visc = 0.25 * cfl_eff * (h_min ** 2) / (self.cfg.nu * float((p + 1) ** 4))
                return min(dt_adv, dt_visc)
            return dt_adv
        plan = compat.amr_transfer.assign_lts_buckets(
            self.octants,
            self.orders,
            wave_speed=max(ws, 1e-12),
            cfl=cfl_eff,
            domain_size=min(self.cfg.domain_size),
        )
        dt_adv = float(plan.dt_min)
        if self.cfg.nu > 0.0 and self.n_elem > 0:
            h_min = min(
                min(hi - lo)
                for lo, hi in (
                    o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                    for o in self.octants
                )
            )
            p_max = int(np.max(self.orders))
            dt_visc = 0.25 * cfl_eff * (h_min ** 2) / (self.cfg.nu * float((p_max + 1) ** 4))
            return min(dt_adv, dt_visc)
        return dt_adv

    def _elem_dt_array(self, cfl: float | None = None, *, flow_aware: bool = False) -> np.ndarray:
        """Per-element CFL-safe pseudo-time step vector (used by local_timestep and LTS)."""
        cfl_eff = self.cfg.cfl if cfl is None else float(cfl)
        ws_ref = max(math.sqrt(self.cfg.u_ref ** 2 + self.cfg.zeta) + abs(self.cfg.u_ref), 1e-12)
        nu_base = float(self.cfg.nu)
        turb_mode = str(self.cfg.turb_model).strip().lower()
        use_flow = bool(flow_aware) and len(self.states) == self.n_elem
        use_les = use_flow and turb_mode in ("wale", "smagorinsky", "mixing_length")
        has_dxyz = len(self._elem_dxyz) == self.n_elem
        dts = np.empty(self.n_elem, dtype=np.float64)
        for e, o in enumerate(self.octants):
            if has_dxyz:
                dx, dy, dz = (float(v) for v in self._elem_dxyz[e])
                h_e = min(dx, dy, dz)
            else:
                lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                dxyz = hi - lo
                dx, dy, dz = float(dxyz[0]), float(dxyz[1]), float(dxyz[2])
                h_e = float(np.min(dxyz))
            p_e = int(self.orders[e])
            if use_flow:
                u = self.states[e]
                if not np.all(np.isfinite(u)):
                    raise ValueError(f"Non-finite state encountered on element {e} during flow-aware dt calculation")
                u_loc = float(np.max(np.sqrt(u[1] * u[1] + u[2] * u[2] + u[3] * u[3])))
                ws_e = max(math.sqrt(u_loc * u_loc + self.cfg.zeta) + u_loc, 1e-12)
                nu_eff = nu_base
                if use_les:
                    D = self._ops(p_e)[0].D
                    ux = (2.0 / max(dx, 1e-12)) * np.einsum("ia,vajk->vijk", D, u[1:4])
                    uy = (2.0 / max(dy, 1e-12)) * np.einsum("ja,viak->vijk", D, u[1:4])
                    uz = (2.0 / max(dz, 1e-12)) * np.einsum("ka,vija->vijk", D, u[1:4])
                    delta_e = np.array([((dx * dy * dz) ** (1.0 / 3.0)) / float(p_e + 1)], dtype=np.float64)
                    cw = 0.325 if turb_mode == "wale" else 0.17
                    nu_t = _wale_eddy_viscosity_batch(
                        ux[None], uy[None], uz[None], delta_e, c_w=cw, nu_mol=max(nu_base, 1e-6)
                    )[0]
                    nu_eff = nu_base + float(np.max(nu_t))
            else:
                ws_e = ws_ref
                nu_eff = nu_base
            dt_a = cfl_eff * h_e / (ws_e * float((p_e + 1) ** 2))
            if nu_eff > 0.0:
                dt_v = 0.25 * cfl_eff * (h_e ** 2) / (nu_eff * float((p_e + 1) ** 4))
                dts[e] = min(dt_a, dt_v)
            else:
                dts[e] = dt_a
            if not (math.isfinite(float(dts[e])) and dts[e] > 0.0):
                raise ValueError(f"Non-finite/non-positive dt computed on element {e}: {dts[e]!r}")
        return dts

    def _apply_point_implicit_brinkman(
        self, states: list[np.ndarray], dt_vec: np.ndarray
    ) -> list[np.ndarray]:
        """Unconditionally stable point-implicit Brinkman velocity relaxation on Gauss nodes."""
        if not self._has_brinkman:
            return states
        out: list[np.ndarray] = []
        for e, u in enumerate(states):
            sig = self._elem_sigma[e]
            if sig is None:
                out.append(u)
            else:
                u_c = u.copy()
                ds = float(dt_vec[e]) * sig
                denom = 1.0 + ds
                sv = self._elem_solid_vel[e]
                u_c[1:4] = (u_c[1:4] + ds[None, ...] * sv) / denom[None, ...]
                out.append(u_c)
        return out

    def step(self, dt: float | None = None) -> float:
        """Advance one RK3(2)4 (curved_hex) or point-implicit SSP-RK3 (octree) step."""
        dt_eff = self.estimate_dt() if dt is None else float(dt)
        if self.mode == "curved_hex":
            new_u, _ = compat.step_rk324_embedded(self.eval_rhs, self.state, dt_eff)
            new_u = self.ac_solver.apply_pressure_gauge(new_u)
            r_eval = self.eval_rhs(new_u)
            res = float(np.sqrt(np.mean(r_eval ** 2)))
            if not math.isfinite(res):
                raise ValueError("HPAdaptiveACFRSolver diverged in curved_hex mode")
            self.state = new_u
        elif str(self.cfg.backend).lower() == "cuda":
            res = self._ensure_cuda_handle(dt).step_n(1, sync_to_host=False)
            self.mark_device_dirty()
        else:
            dt_vec = (
                self._elem_dt_array()
                if (dt is None and self.cfg.local_timestep)
                else np.full(self.n_elem, dt_eff, dtype=np.float64)
            )
            u0 = self.states
            k1 = self._eval_rhs_octree(u0)
            u1 = self._apply_point_implicit_brinkman(
                [u + float(dt_vec[e]) * r1 for e, (u, r1) in enumerate(zip(u0, k1))],
                dt_vec,
            )
            k2 = self._eval_rhs_octree(u1)
            u2 = self._apply_point_implicit_brinkman(
                [
                    0.75 * u + 0.25 * (ua + float(dt_vec[e]) * r2)
                    for e, (u, ua, r2) in enumerate(zip(u0, u1, k2))
                ],
                dt_vec,
            )
            k3 = self._eval_rhs_octree(u2)
            u_new = self._apply_point_implicit_brinkman(
                [
                    (1.0 / 3.0) * u + (2.0 / 3.0) * (ub + float(dt_vec[e]) * r3)
                    for e, (u, ub, r3) in enumerate(zip(u0, u2, k3))
                ],
                dt_vec,
            )
            if self._has_brinkman:
                res_sq = sum(
                    float(np.sum(((un - u) / max(float(dt_vec[e]), 1e-30)) ** 2))
                    for e, (un, u) in enumerate(zip(u_new, u0))
                )
            else:
                res_sq = sum(float(np.sum(r3 ** 2)) for r3 in k3)
            res = math.sqrt(res_sq / max(self.total_dofs, 1))
            if not math.isfinite(res):
                raise ValueError("HPAdaptiveACFRSolver diverged in octree mode")
            self.states = u_new
            self.mark_host_dirty()

        self.step_count += 1
        self.time_s += dt_eff
        self.last_residual = res
        return res

    def step_n(self, n_steps: int = 1, *, dt: float | None = None) -> float:
        """Advance ``n_steps`` resident steps (single GPU call on CUDA backend)."""
        n_s = int(n_steps)
        if n_s <= 0:
            return self.last_residual
        if self.mode == "octree" and str(self.cfg.backend).lower() == "cuda":
            dt_eff = self.estimate_dt() if dt is None else float(dt)
            res = self._ensure_cuda_handle(dt).step_n(n_s, sync_to_host=False)
            self.mark_device_dirty()
            self.step_count += n_s
            self.time_s += n_s * dt_eff
            self.last_residual = res
            return res
        res = self.last_residual
        for _ in range(n_s):
            res = self.step(dt=dt)
        return res

    def step_lsrk_n(
        self,
        n_steps: int = 1,
        *,
        scheme: str = "rk324",
        rkc_stages: int = 6,
        dt: float | None = None,
    ) -> float:
        """Advance ``n_steps`` using low-storage RK3(2)4 or Chebyshev-stabilized RKC2(s)."""
        n_s = int(n_steps)
        if n_s <= 0:
            return self.last_residual
        if self.mode == "octree" and str(self.cfg.backend).lower() == "cuda":
            dt_eff = self.estimate_dt() if dt is None else float(dt)
            res = self._ensure_cuda_handle(dt).step_lsrk_n(
                n_s, scheme=scheme, rkc_stages=rkc_stages, sync_to_host=False
            )
            self.mark_device_dirty()
            self.step_count += n_s
            self.time_s += n_s * dt_eff
            self.last_residual = res
            return res
        from .octree_time_steppers import rkc2_step_octree, rk324_step_octree

        dt_vec = (
            self._elem_dt_array()
            if (self.mode == "octree" and dt is None and self.cfg.local_timestep)
            else np.full(max(self.n_elem, 1), self.estimate_dt() if dt is None else float(dt), dtype=np.float64)
        )
        norm = str(scheme).strip().lower()
        res = self.last_residual
        for _ in range(n_s):
            if norm in ("ssprk3", "rk3"):
                res = self.step(dt=dt)
            elif norm == "rk324":
                res = rk324_step_octree(self, dt_vec)
            elif norm in ("rkc2", "rkc"):
                res = rkc2_step_octree(self, dt_vec, s=rkc_stages)
            else:
                raise ValueError(f"Unknown LSRK scheme {scheme!r}")
        return res

    def compute_forces(self) -> dict[str, float]:
        """Integrate wall boundary & Brinkman SDF forces to return ``CD``, ``CL``, ``Fx..Fz``."""
        if self.mode == "octree":
            self.sync_cuda_to_host()
        force = np.zeros(3, dtype=np.float64)
        wall_id = compat.AC_BC_NAME_TO_ID["wall"]
        if self.mode == "curved_hex":
            g = self.dg_mesh
            w2 = g.w_1d[:, None] * g.w_1d[None, :]
            is_gll = self.cfg.node_type == "lobatto"
            for e in range(self.n_elem):
                for f in range(6):
                    if int(g.face_bc_ids[e, f]) != wall_id:
                        continue
                    p_face = (
                        _extract_face(self.state[e, 0:1], f)[0]
                        if is_gll
                        else _interp_face(self.state[e, 0:1], f, g.rL, g.rR)[0]
                    )
                    sJ = g.face_sJ[e, f]
                    n_hat = g.face_normals[e, f]  # (m, m, 3)
                    force += self.cfg.rho * np.einsum("ij,ij,ij,ijk->k", w2, sJ, p_face, n_hat)
        else:
            is_gll = self.cfg.node_type == "lobatto"
            for e, f, bc_id in self._boundary_faces:
                if bc_id != wall_id:
                    continue
                p_ord = int(self.orders[e])
                line, _, _, _ = self._ops(p_ord)
                w2 = line.weights[:, None] * line.weights[None, :]
                p_face = (
                    _extract_face(self.states[e][0:1], f)[0]
                    if is_gll
                    else _interp_face(self.states[e][0:1], f, line.rL, line.rR)[0]
                )
                n_sJ = self._face_n_sJ(e, f)  # (3, m, m)
                force += self.cfg.rho * np.einsum("ij,ij,kij->k", w2, p_face, n_sJ)

            if self._has_brinkman:
                for e, o in enumerate(self.octants):
                    sig = self._elem_sigma[e]
                    if sig is None:
                        continue
                    lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                    J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
                    p_ord = int(self.orders[e])
                    line, _, _, _ = self._ops(p_ord)
                    w3 = (
                        line.weights[:, None, None]
                        * line.weights[None, :, None]
                        * line.weights[None, None, :]
                    )
                    sv = self._elem_solid_vel[e]
                    diff_u = self.states[e][1:4] - sv
                    force += (
                        self.cfg.rho
                        * J_e
                        * np.einsum("ijk,ijk,vijk->v", w3, sig, diff_u)
                    )

        q_inf = max(0.5 * self.cfg.rho * (self.cfg.u_ref ** 2) * self.cfg.ref_area, 1e-30)
        return {
            "Fx": float(force[0]),
            "Fy": float(force[1]),
            "Fz": float(force[2]),
            "CD": float(force[0] / q_inf),
            "CL": float(force[self.cfg.lift_axis] / q_inf),
        }

    def compute_brinkman_forces(self) -> dict[str, float]:
        """Integrate Brinkman SDF reaction forces on the immersed geometry alone."""
        force = np.zeros(3, dtype=np.float64)
        if self.mode == "octree" and self._has_brinkman:
            if str(self.cfg.backend).lower() == "cuda" and self._cuda_handle is not None:
                fx, fy, fz = self._cuda_handle.compute_brinkman_forces()
                force[:] = (fx, fy, fz)
            else:
                for e, o in enumerate(self.octants):
                    sig = self._elem_sigma[e]
                    if sig is None:
                        continue
                    lo, hi = o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                    J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
                    p_ord = int(self.orders[e])
                    line, _, _, _ = self._ops(p_ord)
                    w3 = (
                        line.weights[:, None, None]
                        * line.weights[None, :, None]
                        * line.weights[None, None, :]
                    )
                    sv = self._elem_solid_vel[e]
                    diff_u = self.states[e][1:4] - sv
                    force += (
                        self.cfg.rho
                        * J_e
                        * np.einsum("ijk,ijk,vijk->v", w3, sig, diff_u)
                    )
        q_inf = max(0.5 * self.cfg.rho * (self.cfg.u_ref ** 2) * self.cfg.ref_area, 1e-30)
        return {
            "Fx": float(force[0]),
            "Fy": float(force[1]),
            "Fz": float(force[2]),
            "CD": float(force[0] / q_inf),
            "CL": float(force[self.cfg.lift_axis] / q_inf),
        }

    def sample_surface_cp(self, surface: Any, *, offset_factor: float = 1.5) -> np.ndarray:
        """Sample surface pressure coefficient ``Cp`` at offset exterior points via FR basis."""
        if self.mode != "octree":
            raise ValueError("sample_surface_cp requires mode='octree'")
        self.sync_cuda_to_host()
        tris = np.asarray(surface.triangles, dtype=np.float64)
        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        cr = np.cross(e1, e2)
        nrm = np.linalg.norm(cr, axis=1, keepdims=True)
        normals = np.divide(cr, np.maximum(nrm, 1e-30), out=np.zeros_like(cr))
        centers = tris.mean(axis=1)

        if self.octants:
            h_min = min(
                min(hi - lo)
                for lo, hi in (
                    o.bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
                    for o in self.octants
                )
            )
        else:
            h_min = 0.05
        pts = centers + float(offset_factor) * h_min * normals

        l_max = max(self.max_level, 1)
        extent = 1 << l_max
        step_grid = compat.octree.octant_len(l_max)
        orig = np.asarray(self.cfg.domain_origin, dtype=np.float64)
        size = np.asarray(self.cfg.domain_size, dtype=np.float64)
        norm_pts = np.clip((pts - orig[None, :]) / np.maximum(size[None, :], 1e-30), 0.0, 1.0 - 1e-12)
        ijk = np.clip((norm_pts * extent).astype(np.int64), 0, extent - 1) * step_grid

        def _lagrange_weights(nodes: np.ndarray, x_q: float) -> np.ndarray:
            n_pts = len(nodes)
            w = np.empty(n_pts, dtype=np.float64)
            for i in range(n_pts):
                num = 1.0
                den = 1.0
                xi = nodes[i]
                for j in range(n_pts):
                    if i != j:
                        num *= x_q - nodes[j]
                        den *= xi - nodes[j]
                w[i] = num / den
            return w

        p_vals = np.empty(len(pts), dtype=np.float64)
        for tid in range(len(pts)):
            probe_oct = compat.octree.Octant(int(ijk[tid, 0]), int(ijk[tid, 1]), int(ijk[tid, 2]), l_max)
            e_idx = compat.amr_balance.find_covering_octant_index(self.octants, self._oct_keys, probe_oct)
            if e_idx < 0:
                p_vals[tid] = self.cfg.p_out
                continue
            lo, hi = self.octants[e_idx].bounds(origin=self.cfg.domain_origin, size=self.cfg.domain_size)
            ref = np.clip(2.0 * (pts[tid] - lo) / np.maximum(hi - lo, 1e-30) - 1.0, -1.0, 1.0)
            line, _, _, _ = self._ops(int(self.orders[e_idx]))
            lx = _lagrange_weights(line.nodes, float(ref[0]))
            ly = _lagrange_weights(line.nodes, float(ref[1]))
            lz = _lagrange_weights(line.nodes, float(ref[2]))
            p_vals[tid] = float(np.einsum("i,j,k,ijk->", lx, ly, lz, self.states[e_idx][0]))

        q_dyn = max(0.5 * (self.cfg.u_ref ** 2), 1e-30)
        return (p_vals - float(self.cfg.p_out)) / q_dyn

    def compute_equation_residuals(
        self, rhs_list: list[np.ndarray] | None = None
    ) -> dict[str, dict[str, float]]:
        """Compute per-equation L2 (RMS) and Linf residuals without synthetic scaling."""
        var_names = ["continuity", "x_mom", "y_mom", "z_mom"]
        if self.cfg.n_var > 4:
            var_names.extend(f"scalar_{v - 4}" for v in range(4, self.cfg.n_var))
        if self.mode == "curved_hex":
            r_arr = self.eval_rhs(self.state)
            l2: dict[str, float] = {}
            linf: dict[str, float] = {}
            for vi, name in enumerate(var_names[: r_arr.shape[1]]):
                comp = r_arr[:, vi]
                l2[name] = float(np.sqrt(np.mean(comp * comp)))
                linf[name] = float(np.max(np.abs(comp)))
            return {"l2": l2, "linf": linf}

        if rhs_list is None:
            self.sync_cuda_to_host()
            rhs_eval = self._eval_rhs_octree(self.states)
        else:
            rhs_eval = rhs_list
        n_scalar = max(sum(int(self.orders[e] + 1) ** 3 for e in range(self.n_elem)), 1)
        sq_acc = np.zeros(self.cfg.n_var, dtype=np.float64)
        inf_acc = np.zeros(self.cfg.n_var, dtype=np.float64)
        for r_e in rhs_eval:
            for vi in range(min(self.cfg.n_var, r_e.shape[0])):
                comp = r_e[vi]
                sq_acc[vi] += float(np.sum(comp * comp))
                inf_acc[vi] = max(inf_acc[vi], float(np.max(np.abs(comp))))
        l2 = {name: float(math.sqrt(sq_acc[vi] / n_scalar)) for vi, name in enumerate(var_names)}
        linf = {name: float(inf_acc[vi]) for vi, name in enumerate(var_names)}
        return {"l2": l2, "linf": linf}

    def forward(
        self,
        n_steps: int = 10,
        *,
        dt: float | None = None,
        rtol: float | None = None,
        atol: float | None = None,
        time_scheme: str = "ssprk3",
        rkc_stages: int = 6,
    ) -> dict[str, Any]:
        """Run ``n_steps`` pseudo-time steps and return honest status, residuals, forces, and bucket stats."""
        t0 = time.perf_counter()
        residuals: list[float] = []
        converged = False
        steps_executed = 0
        scheme_norm = str(time_scheme or "ssprk3").strip().lower()
        if self.mode == "curved_hex" and self.cfg.use_pmg and self.pmg_solvers is not None:
            dt_eff = self.estimate_dt() if dt is None else float(dt)
            res_pmg = compat.dual_time_pmg.solve_ac_dual_time(
                self.pmg_solvers,
                self.state,
                dt=None,
                dtau_init=dt_eff,
                max_iters=int(n_steps),
                rtol=1e-6 if rtol is None else float(rtol),
                use_pmg=True,
                use_lapts=self.cfg.use_lapts,
            )
            self.state = res_pmg.U
            residuals = list(res_pmg.res_history)
            steps_executed = int(res_pmg.n_iters)
            self.step_count += steps_executed
            self.last_residual = res_pmg.final_res
            converged = bool(res_pmg.converged)
        else:
            use_lsrk = scheme_norm in ("rk324", "rkc2", "rkc")
            if use_lsrk and self.mode != "octree":
                raise ValueError(f"time_scheme={time_scheme!r} is supported in mode='octree', got mode={self.mode!r}")
            if str(self.cfg.backend).lower() == "cuda" and rtol is None:
                res_f = (
                    self.step_lsrk_n(int(n_steps), scheme=scheme_norm, rkc_stages=int(rkc_stages), dt=dt)
                    if use_lsrk
                    else self.step_n(int(n_steps), dt=dt)
                )
                steps_executed = int(n_steps)
                residuals.append(res_f)
                self.sync_cuda_to_host()
            else:
                r0: float | None = None
                for _ in range(int(n_steps)):
                    r = (
                        self.step_lsrk_n(1, scheme=scheme_norm, rkc_stages=int(rkc_stages), dt=dt)
                        if use_lsrk
                        else self.step(dt=dt)
                    )
                    steps_executed += 1
                    residuals.append(r)
                    if r0 is None:
                        r0 = max(r, 1e-30)
                    tol_rel_ok = rtol is not None and (r / r0 <= float(rtol))
                    tol_abs_ok = atol is not None and (r <= float(atol))
                    if tol_rel_ok or tol_abs_ok:
                        converged = True
                        break
                self.sync_cuda_to_host()

        forces = self.compute_forces()
        eq_res = self.compute_equation_residuals()
        div_l2 = (
            float(self.ac_solver.velocity_divergence_l2(self.state))
            if self.mode == "curved_hex"
            else float(eq_res["l2"].get("continuity", 0.0))
        )
        status = RunStatus.CONVERGED.value if converged else RunStatus.MAX_STEPS_REACHED.value
        return {
            "mode": self.mode,
            "status": status,
            "steps": steps_executed,
            "residual_samples": len(residuals),
            "residual": residuals[-1] if residuals else self.last_residual,
            "residuals": residuals,
            "converged": converged,
            "equation_residuals": eq_res,
            "backend_used": str(self.cfg.backend).lower(),
            "time_scheme": scheme_norm,
            "div_l2": div_l2,
            "CD": forces["CD"],
            "CL": forces["CL"],
            "forces": forces,
            "order_histogram": self.order_histogram,
            "bucket_stats": self.bucket_stats(),
            "total_dofs": self.total_dofs,
            "max_level": self.max_level,
            "vcjh_scheme": self.cfg.vcjh_scheme,
            "elapsed_s": time.perf_counter() - t0,
        }

    def solve(
        self,
        n_steps: int = 10,
        *,
        dt: float | None = None,
        rtol: float | None = None,
        adapt_cycles: int = 0,
        indicator_field: str = "auto",
        time_scheme: str = "ssprk3",
        rkc_stages: int = 6,
    ) -> dict[str, Any]:
        """Run forward solve with optional interleaved ``adapt_hp()`` cycles."""
        adapt_reports: list[HPAdaptationReport] = []
        result = self.forward(n_steps=n_steps, dt=dt, rtol=rtol, time_scheme=time_scheme, rkc_stages=rkc_stages)
        for _ in range(int(adapt_cycles)):
            rep = self.adapt_hp(indicator_field=indicator_field)
            adapt_reports.append(rep)
            result = self.forward(n_steps=n_steps, dt=dt, rtol=rtol, time_scheme=time_scheme, rkc_stages=rkc_stages)
        result["adapt_reports"] = adapt_reports
        return result


def section(p: int, level: int):
    """Gate 0 body-fitted multi-element wing + radiator + wheel section hex mesh."""
    s = 2**level
    nx, ny = 48 * s, 20 * s
    x, y, z = np.meshgrid(
        np.arange(nx + 1) / s, np.arange(ny + 1) / s, [0, 1], indexing="ij"
    )
    rise = np.interp(
        x, [0, 8, 18, 20, 27, 29, 34, 36, 48], [0, 0, 1.4, 1.4, 3, 3, 4.6, 0, 0]
    )
    y = y + rise * np.interp(y, [0, 4, 9, 20], [0, 1, 1, 0])
    vertices = np.column_stack([0.025 * x.ravel(), 0.025 * y.ravel(), z.ravel()])
    labels = np.zeros((nx, ny), int)
    for i, (a, b, j) in enumerate(((8, 18, 4), (20, 27, 5), (29, 34, 6)), 1):
        labels[a * s : b * s, j * s : (j + 1) * s] = i
    ix, iy = np.nonzero(labels == 0)
    cells = np.stack(
        [
            2 * ((ix + dx) * (ny + 1) + iy + dy) + dz
            for dx, dy, dz in product(range(2), repeat=3)
        ],
        axis=1,
    )
    mesh = compat.CurvedHexDGMesh.from_hex_mesh(
        vertices, cells, order=p, node_type="gauss"
    )
    if mesh.J.min() <= 0:
        raise ValueError("Nonpositive element Jacobian")
    mesh.face_bc_ids[ix == 0, 0] = 3
    mesh.face_bc_ids[ix == nx - 1, 1] = 4
    mesh.face_bc_ids[iy == 0, 2] = 2
    wall = np.zeros((len(ix), 4), int)
    for f, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        wall[:, f] = np.pad(labels, 1)[ix + dx + 1, iy + dy + 1]
    e, f = np.nonzero(wall)
    return mesh, e, f, wall[e, f]


class SectionSolver:
    """Gate 0 body-fitted AC-FR section solver."""

    def __init__(self, cfg, plan, backend):
        self.cfg = cfg
        self.rho = cfg["rho"]
        self.mu = cfg["mu"]
        self.opts = dict(cuda=backend == "cuda", precision=plan["extension_precision"])
        g, e, f, self.labels = section(plan["p"], plan["level"])
        self.g, self.e, self.f = g, e, f
        u = cfg["speed"]
        vcjh_opt = plan.get("vcjh", cfg.get("vcjh", None))
        ac_flux_opt = plan.get("ac_flux", cfg.get("ac_flux", "rusanov"))
        self.ac = compat.IncompressibleACHexFR(
            None,
            dg_mesh=g,
            nu=self.mu / self.rho,
            rho=self.rho,
            zeta=4 * u * u,
            ac_flux=ac_flux_opt,
            vcjh=vcjh_opt,
            wall_vel=(cfg["ground_speed"], 0, 0),
            inlet_vel=(u, 0, 0),
            backend=backend,
        )
        self.centers = g.xyz.mean((1, 2, 3))
        self.weights = g.vol_weights / g.vol_elem[:, None]
        self.normals = g.face_normals[e, f].mean((1, 2))
        self.area = np.einsum("fij,i,j->f", g.face_sJ[e, f], g.w_1d, g.w_1d)
        self.wall_xyz = self.trace(g.xyz)
        other = g.neighbors[e, f ^ 1]
        self.exchange = np.where(other < 0, e, other)
        self.distance = np.einsum(
            "ij,ij->i", self.wall_xyz - self.centers[self.exchange], self.normals
        )
        x, y, _ = self.centers.T
        self.box = np.flatnonzero((x > 0.9) & (x < 1.0) & (y > 0.125) & (y < 0.325))
        self.wheel = (x - 1.1) ** 2 + (y - 0.1) ** 2 < 0.09**2
        self.dt = 0.22 * g.h_min_elem.min() / ((2 * g.order + 1) * 4 * u)

    def trace(self, field):
        g = self.g
        out = np.empty((len(self.e), field.shape[-1]))
        for f in range(4):
            mask = self.f == f
            values = np.moveaxis(field[self.e[mask]], 1 + f // 2, 1)
            out[mask] = (
                np.einsum(
                    "eijkv,i,j,k->ev", values, g.rR if f % 2 else g.rL, g.w_1d, g.w_1d
                )
                / 4
            )
        return out

    def sources(self, U):
        velocity = np.einsum(
            "evn,en->ev", U[:, 1:].reshape(len(U), 3, -1), self.weights
        )
        v = velocity[self.exchange]
        normal = self.normals
        slip = v - (v * normal).sum(1)[:, None] * normal
        shear = kernels.evaluate(
            "wall",
            np.column_stack([slip, self.distance]),
            self.rho,
            self.mu,
            mode=int(self.cfg["wall_law"] == "reichardt"),
            **self.opts,
        )[:, :3]
        rad = self.cfg["radiator"]
        coeff = np.broadcast_to([rad["D"]] * 3 + [rad["F"]] * 3, (len(self.box), 6))
        sink = kernels.evaluate(
            "sink",
            np.column_stack([velocity[self.box], coeff]),
            self.rho,
            self.mu,
            **self.opts,
        )
        return velocity, shear, sink

    def rhs(self, U):
        rhs = self.ac.eval_rhs(U)
        velocity, shear, sink = self.sources(U)
        accel = np.zeros_like(velocity)
        np.add.at(
            accel,
            self.e,
            shear * (self.area / self.g.vol_elem[self.e])[:, None] / self.rho,
        )
        accel[self.box] += sink / self.rho
        omega = self.cfg["wheel_omega"]
        if omega:
            accel[self.wheel] += compat.mrf(
                self.centers[self.wheel],
                velocity[self.wheel],
                (0, 0, omega),
                origin=(1.1, 0.1, 0.5),
            )
        rhs[:, 1:] += accel[:, :, None, None, None]
        return rhs

    def kpis(self, U):
        v, shear, sink = self.sources(U)
        pressure = self.rho * self.trace(U[:, 0, ..., None])[:, 0]
        wing = dict(
            x=self.wall_xyz,
            area=self.area,
            n=self.normals,
            pressure=pressure,
            traction=shear,
            distance=self.distance,
            rho=np.full_like(pressure, self.rho),
            nu=np.full_like(pressure, self.mu / self.rho),
        )
        vol = self.g.vol_elem[self.box]
        rad = dict(
            velocity=v[self.box],
            area=vol / 0.1,
            n=np.broadcast_to([1.0, 0, 0], (len(vol), 3)),
            rho=np.full_like(vol, self.rho),
        )
        return aero_kpis.integrate(wing, self.labels, rad, -vol @ sink, self.cfg)

    def solve(self, *, compute_grad=None, adjoint=None, max_wall_sec=None):
        switch = ZeroOverheadADSwitch(
            compat.DifferentiationConfig(**self.cfg["differentiation"])
        )
        return switch.run(lambda: self.forward(max_wall_sec), adjoint, compute_grad)

    def forward(self, max_wall_sec):
        start = time.monotonic()
        state = np.zeros((self.g.n_elem, 4) + (self.ac.m,) * 3)
        state[:, 1] = self.cfg["speed"]
        stop = compat.ResidualEarlyStop()
        for step in range(1, self.cfg["steps"] + 1):
            new, _ = compat.step_rk324_embedded(self.rhs, state, self.dt)
            residual = float(np.max(abs(new - state)) / self.cfg["speed"] ** 2)
            if not np.isfinite(residual):
                raise ValueError("AC-FR diverged")
            state = new
            if max_wall_sec is not None and time.monotonic() - start > max_wall_sec:
                raise BudgetExceededError("solve exceeded --max-wall-sec")
            ctx = compat.FunctionObjectContext(
                step, step * self.dt, residual, {}, self.dt, None, None
            )
            if stop.on_step(ctx).get("stop"):
                break
        return dict(
            backend=self.ac.backend_used,
            steps=step,
            dt=float(self.dt),
            residual=residual,
            converged=stop.triggered,
            kpis=self.kpis(state),
        )
