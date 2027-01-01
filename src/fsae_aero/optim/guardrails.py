"""Differentiable optimization guardrails, preflight audits, KS constraints, and trust-region checks.

Implements industry anti-exploit protections:
1. Stabilized Kreisselmeier-Steinhauser (KS) smooth max/min aggregation with exact derivatives.
2. Differentiable thickness, leading-edge radius, slot-gap proximity, mean curvature, and
   keep-in/keep-out triangulated SDF envelope constraints.
3. Kenway & Martins (2017) differentiable surface separation / buffet-onset sensor.
4. Preflight formulation audit (recipes for OEM drag vs FSAE downforce, O(1) variable scaling,
   FFD LE/TE shear-twist degeneracy locks, and initial feasibility check).
5. Runtime trust-region actual-vs-predicted step agreement and displacement-cap guard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.ingest import Surface
from ..geometry.sdf_field import SignedDistanceField
from .sobolev_smoother import build_surface_laplacian


def ks_max(values: np.ndarray, rho: float = 50.0) -> tuple[float, np.ndarray]:
    """Shift-stabilized KS smooth maximum and exact gradient weights."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("ks_max requires a non-empty finite array")
    if not math.isfinite(rho) or rho <= 0.0:
        raise ValueError(f"rho must be finite and positive, got {rho}")
    g_max = float(np.max(arr))
    ex = np.exp(rho * (arr - g_max))
    s = float(np.sum(ex))
    val = g_max + math.log(max(s, 1e-300)) / float(rho)
    weights = ex / max(s, 1e-300)
    return val, weights


def ks_min(values: np.ndarray, rho: float = 50.0) -> tuple[float, np.ndarray]:
    """Shift-stabilized KS smooth minimum and exact gradient weights."""
    val_max, weights = ks_max(-np.asarray(values, dtype=np.float64).ravel(), rho=rho)
    return -val_max, weights


def _tri_circumradius_and_grad(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Circumcircle radius R = (|e1||e2||e3|)/(4*Area) and exact derivatives wrt (a, b, c)."""
    ab = b - a
    ac = c - a
    bc = c - b
    l_c = float(np.linalg.norm(ab))
    l_b = float(np.linalg.norm(ac))
    l_a = float(np.linalg.norm(bc))
    cr = np.cross(ab, ac)
    dbl_area = float(np.linalg.norm(cr))
    if min(l_a, l_b, l_c, dbl_area) <= 1e-18:
        z = np.zeros(3, dtype=np.float64)
        return 0.0, z, z.copy(), z.copy()

    r = (l_a * l_b * l_c) / (2.0 * dbl_area)
    # Gradient wrt side vectors: d(dbl_area)/d(ab) = cross(ac, cr)/dbl_area, etc.
    n_cr = cr / dbl_area
    da_dab = np.cross(ac, n_cr)
    da_dac = np.cross(n_cr, ab)

    # R = (l_a * l_b * l_c) / (2 * dbl_area)
    dl_a_db = -bc / l_a
    dl_a_dc = bc / l_a
    dl_b_da = -ac / l_b
    dl_b_dc = ac / l_b
    dl_c_da = -ab / l_c
    dl_c_db = ab / l_c

    da_da = -(da_dab + da_dac)
    da_db = da_dab
    da_dc = da_dac

    grad_a = r * (dl_b_da / l_b + dl_c_da / l_c - da_da / dbl_area)
    grad_b = r * (dl_a_db / l_a + dl_c_db / l_c - da_db / dbl_area)
    grad_c = r * (dl_a_dc / l_a + dl_b_dc / l_b - da_dc / dbl_area)
    return r, grad_a, grad_b, grad_c


def evaluate_thickness_and_le_radius(
    verts: np.ndarray,
    *,
    thickness_pairs: np.ndarray | Sequence[tuple[int, int]] = (),
    t_min: float = 0.002,
    le_triplets: np.ndarray | Sequence[tuple[int, int, int]] = (),
    r_le_min: float = 0.001,
    rho: float = 50.0,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Evaluate KS-aggregated minimum thickness and leading-edge radius margins + vertex gradients."""
    v = np.asarray(verts, dtype=np.float64)
    margins: dict[str, float] = {}
    grads: dict[str, np.ndarray] = {}

    pairs = np.asarray(thickness_pairs, dtype=int)
    if pairs.size > 0:
        pairs = pairs.reshape(-1, 2)
        diff = v[pairs[:, 0]] - v[pairs[:, 1]]
        dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-18)
        t_ks, w = ks_min(dist, rho=rho)
        scale_t = max(float(t_min), 1e-4)
        margins["min_thickness"] = float((t_ks - float(t_min)) / scale_t)
        gv = np.zeros_like(v)
        unit = diff / dist[:, None]
        np.add.at(gv, pairs[:, 0], (w[:, None] / scale_t) * unit)
        np.add.at(gv, pairs[:, 1], -(w[:, None] / scale_t) * unit)
        grads["min_thickness"] = gv

    trips = np.asarray(le_triplets, dtype=int)
    if trips.size > 0:
        trips = trips.reshape(-1, 3)
        radii = np.empty(len(trips), dtype=np.float64)
        r_grads = []
        for idx, (ia, ib, ic) in enumerate(trips):
            r_val, ga, gb, gc = _tri_circumradius_and_grad(v[ia], v[ib], v[ic])
            radii[idx] = r_val
            r_grads.append((ia, ib, ic, ga, gb, gc))
        r_ks, w_r = ks_min(radii, rho=rho)
        scale_r = max(float(r_le_min), 1e-4)
        margins["min_le_radius"] = float((r_ks - float(r_le_min)) / scale_r)
        gv_r = np.zeros_like(v)
        for idx, (ia, ib, ic, ga, gb, gc) in enumerate(r_grads):
            fac = float(w_r[idx]) / scale_r
            gv_r[ia] += fac * ga
            gv_r[ib] += fac * gb
            gv_r[ic] += fac * gc
        grads["min_le_radius"] = gv_r

    return margins, grads


def evaluate_slot_proximity(
    verts: np.ndarray,
    idx_a: np.ndarray | Sequence[int],
    idx_b: np.ndarray | Sequence[int],
    *,
    gap_min: float,
    gap_max: float | None = None,
    rho: float = 50.0,
    prefix: str = "slot_gap",
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """KS-aggregated minimum proximity between two element surfaces to prevent slot overlap/closure."""
    v = np.asarray(verts, dtype=np.float64)
    ia = np.asarray(idx_a, dtype=int).ravel()
    ib = np.asarray(idx_b, dtype=int).ravel()
    if ia.size == 0 or ib.size == 0:
        raise ValueError("idx_a and idx_b must be non-empty")

    va = v[ia]
    vb = v[ib]
    if len(ia) * len(ib) <= 50000:
        diff = va[:, None, :] - vb[None, :, :]
        dmat = np.maximum(np.linalg.norm(diff, axis=2), 1e-18)
        pa = np.repeat(ia, len(ib))
        pb = np.tile(ib, len(ia))
        dists = dmat.ravel()
        dvec = diff.reshape(-1, 3)
    else:
        tree_b = cKDTree(vb)
        k_nb = min(4, len(vb))
        dists_q, cols_q = tree_b.query(va, k=k_nb)
        if k_nb == 1:
            dists_q = dists_q[:, None]
            cols_q = cols_q[:, None]
        pa = np.repeat(ia, k_nb)
        pb = ib[cols_q.ravel()]
        dvec = v[pa] - v[pb]
        dists = np.maximum(np.linalg.norm(dvec, axis=1), 1e-18)

    d_ks, w = ks_min(dists, rho=rho)
    unit = dvec / dists[:, None]
    gv_raw = np.zeros_like(v)
    np.add.at(gv_raw, pa, w[:, None] * unit)
    np.add.at(gv_raw, pb, -w[:, None] * unit)

    scale = max(float(gap_min), 1e-4)
    margins: dict[str, float] = {f"{prefix}_min": float((d_ks - float(gap_min)) / scale)}
    grads: dict[str, np.ndarray] = {f"{prefix}_min": gv_raw / scale}

    if gap_max is not None:
        if float(gap_max) <= float(gap_min):
            raise ValueError(f"gap_max ({gap_max}) must exceed gap_min ({gap_min})")
        scale_mx = max(float(gap_max), 1e-4)
        margins[f"{prefix}_max"] = float((float(gap_max) - d_ks) / scale_mx)
        grads[f"{prefix}_max"] = -gv_raw / scale_mx
    return margins, grads


def evaluate_curvature_limit(
    verts: np.ndarray,
    triangles: np.ndarray,
    *,
    max_mean_curvature: float,
    rho: float = 50.0,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Evaluate KS-aggregated discrete mean curvature limit using cotangent Laplacian."""
    if float(max_mean_curvature) <= 0.0 or not math.isfinite(max_mean_curvature):
        raise ValueError(f"max_mean_curvature must be finite and positive, got {max_mean_curvature}")
    v = np.asarray(verts, dtype=np.float64)
    tri = np.asarray(triangles, dtype=int)
    M, K = build_surface_laplacian(v, tri)
    mass_diag = np.maximum(M.diagonal(), 1e-18)
    Kv = K @ v
    H_vec = Kv / (2.0 * mass_diag[:, None])
    # Mask open-mesh boundary vertices (Stokes integral over open boundary is non-zero even on flat patches)
    edges = np.sort(
        np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=0),
        axis=1,
    )
    uniq_e, cnt_e = np.unique(edges, axis=0, return_counts=True)
    bnd_verts = np.unique(uniq_e[cnt_e == 1].ravel())
    interior_mask = np.ones(len(v), dtype=np.float64)
    if bnd_verts.size > 0 and bnd_verts.size < len(v):
        interior_mask[bnd_verts] = 0.0
    H_vec = H_vec * interior_mask[:, None]
    H_mag = np.sqrt(np.sum(H_vec * H_vec, axis=1) + 1e-16) * interior_mask
    if np.any(interior_mask > 0.5):
        h_ks, w = ks_max(np.where(interior_mask > 0.5, H_mag, 0.0), rho=rho)
    else:
        h_ks, w = ks_max(H_mag, rho=rho)

    # Metric-frozen exact chain-rule through H_vec = (K v) / (2 m)
    adj_H = np.where((interior_mask > 0.5)[:, None] & (H_mag[:, None] > 1e-12), (w[:, None] / np.maximum(H_mag[:, None], 1e-16)) * H_vec, 0.0)
    adj_Kv = adj_H / (2.0 * mass_diag[:, None])
    gv = K.T @ adj_Kv
    scale = max(float(max_mean_curvature), 1.0)
    return (
        {"curvature_max": float((float(max_mean_curvature) - h_ks) / scale)},
        {"curvature_max": -gv / scale},
    )


class KeepOutEnvelopeConstraint:
    """Differentiable keep-out or keep-in STL packaging envelope constraint via SignedDistanceField."""

    def __init__(
        self,
        envelope_surface: Surface,
        *,
        clearance_m: float = 0.002,
        rho: float = 50.0,
        mode: str = "keep_out",
        name: str = "keepout",
    ) -> None:
        if mode not in ("keep_out", "keep_in"):
            raise ValueError(f"mode must be 'keep_out' or 'keep_in', got {mode!r}")
        if float(clearance_m) < 0.0 or not math.isfinite(clearance_m):
            raise ValueError(f"clearance_m must be finite and non-negative, got {clearance_m}")
        self.sdf = SignedDistanceField(envelope_surface)
        self.clearance_m = float(clearance_m)
        self.rho = float(rho)
        self.mode = mode
        self.name = str(name)

    def evaluate(
        self,
        verts: np.ndarray,
        *,
        vertex_mask: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Return dimensionless feasibility margin (>= 0 outside keep-out / inside keep-in) & vertex grad."""
        v = np.asarray(verts, dtype=np.float64)
        idx = np.arange(len(v)) if vertex_mask is None else np.flatnonzero(np.asarray(vertex_mask, dtype=bool))
        if idx.size == 0:
            raise ValueError("vertex_mask selected 0 vertices for KeepOutEnvelopeConstraint")
        q = self.sdf.query(v[idx])
        phi = q["phi"]
        normals = q["normals"]
        if self.mode == "keep_out":
            signed = phi - self.clearance_m
            sgn_mult = 1.0
        else:
            signed = -phi - self.clearance_m
            sgn_mult = -1.0
        ks_val, w = ks_min(signed, rho=self.rho)
        scale = max(self.clearance_m, 0.01)
        gv = np.zeros_like(v)
        gv[idx] = (sgn_mult / scale) * (w[:, None] * normals)
        return float(ks_val / scale), gv


def evaluate_separation_sensor(
    u_t: np.ndarray,
    u_inf: np.ndarray,
    dS: np.ndarray,
    s_ref: float,
    *,
    k: float = 10.0,
    alpha: float = 0.0,
    max_frac: float = 0.04,
) -> tuple[float, float, np.ndarray]:
    """Kenway & Martins (2017) differentiable separation/buffet-onset sensor + d(margin)/d(u_t).

    Returns ``(chi_fraction, margin_nonneg, grad_u_t)``.
    """
    ut = np.asarray(u_t, dtype=np.float64)
    if ut.ndim != 2 or ut.shape[1] != 3:
        raise ValueError(f"u_t must have shape (N, 3), got {ut.shape}")
    uinf = np.asarray(u_inf, dtype=np.float64).reshape(3)
    uinf_norm = float(np.linalg.norm(uinf))
    if uinf_norm <= 1e-18:
        raise ValueError("u_inf must be non-zero")
    uinf_hat = uinf / uinf_norm
    areas = np.asarray(dS, dtype=np.float64).ravel()
    if len(areas) != len(ut):
        raise ValueError("dS length must match u_t rows")
    sref = max(float(s_ref), 1e-12)

    mag = np.sqrt(np.sum(ut * ut, axis=1) + 1e-16)
    u_hat = ut / mag[:, None]
    dot = u_hat @ uinf_hat
    arg = np.clip(-2.0 * float(k) * (dot + float(alpha)), -60.0, 60.0)
    chi_pt = 1.0 / (1.0 + np.exp(-arg))
    chi = float(np.sum(chi_pt * areas) / sref)
    margin = float((float(max_frac) - chi) / max(float(max_frac), 1e-4))

    # d(chi)/d(dot) = -2*k * chi_pt * (1 - chi_pt) * dS / sref
    dchi_ddot = (-2.0 * float(k) * chi_pt * (1.0 - chi_pt)) * (areas / sref)
    # d(u_hat)/d(u_t) . uinf_hat = (uinf_hat - dot * u_hat) / mag
    ddot_dut = (uinf_hat[None, :] - dot[:, None] * u_hat) / mag[:, None]
    dchi_dut = dchi_ddot[:, None] * ddot_dut
    grad_margin = -dchi_dut / max(float(max_frac), 1e-4)
    return chi, margin, grad_margin


@dataclass
class GeometricGuardrailSet:
    """Unified geometric/envelope guardrail evaluator composable with adjoint surface VJPs."""

    triangles: np.ndarray | None = None
    max_mean_curvature: float | None = None
    thickness_pairs: np.ndarray | Sequence[tuple[int, int]] = ()
    t_min: float = 0.002
    le_triplets: np.ndarray | Sequence[tuple[int, int, int]] = ()
    r_le_min: float = 0.001
    slot_pairs: list[dict[str, Any]] = field(default_factory=list)
    keepout_constraints: list[KeepOutEnvelopeConstraint] = field(default_factory=list)
    keepout_mask: np.ndarray | None = None
    rho_ks: float = 50.0

    def constraint_names(self) -> list[str]:
        names: list[str] = []
        if np.asarray(self.thickness_pairs).size > 0:
            names.append("min_thickness")
        if np.asarray(self.le_triplets).size > 0:
            names.append("min_le_radius")
        for idx, sp in enumerate(self.slot_pairs):
            pref = sp.get("prefix", f"slot_gap_{idx}")
            names.append(f"{pref}_min")
            if sp.get("gap_max") is not None:
                names.append(f"{pref}_max")
        if self.max_mean_curvature is not None and self.triangles is not None:
            names.append("curvature_max")
        for ko in self.keepout_constraints:
            names.append(ko.name)
        return names

    def evaluate(
        self,
        verts: np.ndarray,
        *,
        param: Any = None,
        x: np.ndarray | None = None,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Evaluate all configured geometric margins and pullback design gradients (if ``param, x`` given)."""
        margins: dict[str, float] = {}
        v_grads: dict[str, np.ndarray] = {}

        if np.asarray(self.thickness_pairs).size > 0 or np.asarray(self.le_triplets).size > 0:
            m_t, g_t = evaluate_thickness_and_le_radius(
                verts,
                thickness_pairs=self.thickness_pairs,
                t_min=self.t_min,
                le_triplets=self.le_triplets,
                r_le_min=self.r_le_min,
                rho=self.rho_ks,
            )
            margins.update(m_t)
            v_grads.update(g_t)

        for idx, sp in enumerate(self.slot_pairs):
            m_s, g_s = evaluate_slot_proximity(
                verts,
                sp["idx_a"],
                sp["idx_b"],
                gap_min=float(sp["gap_min"]),
                gap_max=sp.get("gap_max"),
                rho=self.rho_ks,
                prefix=str(sp.get("prefix", f"slot_gap_{idx}")),
            )
            margins.update(m_s)
            v_grads.update(g_s)

        if self.max_mean_curvature is not None and self.triangles is not None:
            m_c, g_c = evaluate_curvature_limit(
                verts, self.triangles, max_mean_curvature=self.max_mean_curvature, rho=self.rho_ks
            )
            margins.update(m_c)
            v_grads.update(g_c)

        for ko in self.keepout_constraints:
            m_k, g_k = ko.evaluate(verts, vertex_mask=self.keepout_mask)
            margins[ko.name] = m_k
            v_grads[ko.name] = g_k

        if param is not None and x is not None:
            out_grads = {k: param.vjp(x, gv) for k, gv in v_grads.items()}
            return margins, out_grads
        return margins, v_grads


def add_le_te_twist_lock(ffd_cage: Any) -> dict[str, Any]:
    """Build pyGeo-style linear equality pairs locking FFD LE/TE z-pairs against shear twist.

    Returns a dict with ``pairs`` (index pairs in flattened FFD coordinates) and equality
    matrix ``A_eq`` such that ``A_eq @ dx = 0`` prevents z-translation emulation as twist.
    """
    shape = tuple(int(s) for s in ffd_cage.shape)
    nx, ny, nz = shape
    if nx < 2 or nz < 2:
        return {"pairs": [], "A_eq": np.zeros((0, int(ffd_cage.n_design)), dtype=np.float64)}
    n_tot = int(ffd_cage.n_design)
    rows: list[np.ndarray] = []
    pairs: list[tuple[int, int]] = []
    # For ix in {0 (LE), nx-1 (TE)}, tie z-displacement of bottom (iz=0) and top (iz=nz-1)
    for ix in (0, nx - 1):
        for iy in range(ny):
            flat_bot = ((ix * ny + iy) * nz + 0) * 3 + 2
            flat_top = ((ix * ny + iy) * nz + (nz - 1)) * 3 + 2
            row = np.zeros(n_tot, dtype=np.float64)
            row[flat_top] = 1.0
            row[flat_bot] = -1.0
            rows.append(row)
            pairs.append((flat_top, flat_bot))
    A_eq = np.vstack(rows) if rows else np.zeros((0, n_tot), dtype=np.float64)
    return {"pairs": pairs, "A_eq": A_eq}


@dataclass(frozen=True)
class PreflightAuditReport:
    """Structured pre-optimization sanity check result."""

    recipe: str
    passed: bool
    warnings: list[str]
    blocking_errors: list[str]
    variable_scales: list[float]
    initial_guardrail_margins: dict[str, float]
    le_te_lock_pairs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "passed": self.passed,
            "warnings": list(self.warnings),
            "blocking_errors": list(self.blocking_errors),
            "variable_scales": list(self.variable_scales),
            "initial_guardrail_margins": dict(self.initial_guardrail_margins),
            "le_te_lock_pairs": int(self.le_te_lock_pairs),
        }


def preflight_optimization_audit(
    x0: np.ndarray,
    bounds: Sequence[tuple[float | None, float | None]] | Any = None,
    *,
    recipe: str = "custom",
    constraints_present: Sequence[str] = (),
    guardrails: GeometricGuardrailSet | None = None,
    verts: np.ndarray | None = None,
    ffd_cage: Any = None,
    strict: bool = True,
) -> PreflightAuditReport:
    """Run automated formulation diagnostics before committing CFD/adjoint evaluations."""
    rec = str(recipe or "custom").strip().lower()
    if rec not in ("oem_drag", "fsae_downforce", "custom"):
        raise ValueError(f"Unsupported recipe {recipe!r}; expected oem_drag, fsae_downforce, or custom")

    x = np.asarray(x0, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("x0 must be a non-empty finite 1D vector")

    warnings: list[str] = []
    errors: list[str] = []
    present = {str(c).strip().lower() for c in constraints_present}
    if guardrails is not None:
        present |= {n.lower() for n in guardrails.constraint_names()}

    # 1. Recipe mandatory constraint checklist (anti-exploit policy)
    if rec == "oem_drag":
        has_lift_bal = any(k in present for k in ("cl_f", "cl_r", "front_min", "lift_balance", "axle_lift"))
        has_cooling = any(k in present for k in ("m_dot_rad", "cooling", "radiator_flow"))
        if not has_lift_bal:
            errors.append("oem_drag recipe requires front/rear axle lift balance constraint (cl_f/cl_r or lift_balance)")
        if not has_cooling:
            errors.append("oem_drag recipe requires cooling mass-flow constraint (m_dot_rad / cooling)")
    elif rec == "fsae_downforce":
        has_bal_or_drag = any(k in present for k in ("drag", "front_min", "balance", "cl_f", "cl_r"))
        has_geom = any(
            k in present for k in ("min_thickness", "curvature_max", "slot_gap_min", "keepout", "droop", "clearance")
        )
        if not has_bal_or_drag:
            errors.append("fsae_downforce recipe requires drag cap or %Front aero-balance constraint")
        if not has_geom:
            errors.append("fsae_downforce recipe requires geometric/clearance guardrail (thickness, slot gap, or keepout)")
    else:
        if not present:
            warnings.append("No aerodynamic or geometric constraints configured; optimizer may exploit unconstrained directions")

    # 2. Variable O(1) scale estimation & bound feasibility
    scale_vec = np.ones_like(x)
    if bounds is not None:
        if hasattr(bounds, "lb") and hasattr(bounds, "ub"):
            lb = np.asarray(bounds.lb, dtype=np.float64)
            ub = np.asarray(bounds.ub, dtype=np.float64)
        else:
            lb = np.asarray([(-np.inf if a is None else float(a)) for a, _ in bounds], dtype=np.float64)
            ub = np.asarray([(np.inf if b is None else float(b)) for _, b in bounds], dtype=np.float64)
        if np.any(x < lb - 1e-12) or np.any(x > ub + 1e-12):
            errors.append("Initial design x0 lies outside parameter bounds")
        spans = np.where(np.isfinite(lb) & np.isfinite(ub), ub - lb, np.maximum(np.abs(x), 1.0))
        degenerate = spans <= 1e-15
        if np.any(degenerate):
            warnings.append(f"{int(np.sum(degenerate))} design variables have zero bound span")
        scale_vec = np.where(spans > 1e-15, spans, 1.0)
        ratio = float(np.max(scale_vec) / max(float(np.min(scale_vec)), 1e-15))
        if ratio > 100.0:
            warnings.append(f"Parameter span ratio is {ratio:.1e}; enabling automatic O(1) variable scaling")

    # 3. Initial geometric feasibility
    init_margins: dict[str, float] = {}
    if guardrails is not None and verts is not None:
        init_margins, _ = guardrails.evaluate(verts)
        for k, mv in init_margins.items():
            if not math.isfinite(mv):
                errors.append(f"Guardrail {k!r} evaluated to non-finite margin")
            elif mv < -1e-6:
                errors.append(f"Initial geometry violates guardrail {k!r} (margin={mv:.4f})")

    # 4. FFD LE/TE twist lock hint
    le_te_pairs = 0
    if ffd_cage is not None:
        lock = add_le_te_twist_lock(ffd_cage)
        le_te_pairs = len(lock["pairs"])

    passed = len(errors) == 0
    report = PreflightAuditReport(
        recipe=rec,
        passed=passed,
        warnings=warnings,
        blocking_errors=errors,
        variable_scales=scale_vec.round(8).tolist(),
        initial_guardrail_margins=init_margins,
        le_te_lock_pairs=le_te_pairs,
    )
    if strict and not passed:
        raise ValueError("Preflight optimization audit failed: " + "; ".join(errors))
    return report


@dataclass(frozen=True)
class TrustRegionDecision:
    """Result of runtime actual-vs-predicted trust-region step agreement check."""

    accepted: bool
    ratio: float
    max_disp_m: float
    suggested_scale: float
    reason: str


class TrustRegionStepGuard:
    """Enforces per-iteration displacement caps, mesh quality gate, and adjoint step agreement."""

    def __init__(
        self,
        *,
        max_step_disp_m: float = 0.005,
        min_ratio: float = 0.10,
        cut_factor: float = 0.50,
    ) -> None:
        if max_step_disp_m <= 0.0 or not math.isfinite(max_step_disp_m):
            raise ValueError("max_step_disp_m must be finite and positive")
        self.max_step_disp_m = float(max_step_disp_m)
        self.min_ratio = float(min_ratio)
        self.cut_factor = float(cut_factor)

    def check_step(
        self,
        dx_or_disp: np.ndarray,
        pred_delta_obj: float,
        actual_delta_obj: float,
        *,
        mesh_min_jacobian: float | None = None,
        min_jacobian_allow: float = 1e-12,
    ) -> TrustRegionDecision:
        """Check whether candidate step is physically trustworthy or must be cut back."""
        arr = np.asarray(dx_or_disp, dtype=np.float64)
        max_d = float(np.max(np.abs(arr))) if arr.size else 0.0
        if not (math.isfinite(max_d) and math.isfinite(pred_delta_obj) and math.isfinite(actual_delta_obj)):
            return TrustRegionDecision(False, 0.0, max_d, self.cut_factor, "non_finite_step_or_objective")
        if mesh_min_jacobian is not None and (not math.isfinite(mesh_min_jacobian) or mesh_min_jacobian <= min_jacobian_allow):
            return TrustRegionDecision(False, 0.0, max_d, self.cut_factor, "inverted_or_degenerate_mesh_jacobian")
        if max_d > self.max_step_disp_m * (1.0 + 1e-9):
            scale = max(min(self.max_step_disp_m / max_d, self.cut_factor), 0.05)
            return TrustRegionDecision(False, 0.0, max_d, scale, "displacement_cap_exceeded")

        # Minimization: predicted improvement means pred_delta_obj < 0
        if pred_delta_obj >= -1e-14:
            return TrustRegionDecision(True, 1.0, max_d, 1.0, "stationary_or_zero_prediction")
        ratio = float(actual_delta_obj / pred_delta_obj)
        if actual_delta_obj >= 0.0 or ratio < self.min_ratio:
            return TrustRegionDecision(False, ratio, max_d, self.cut_factor, "poor_adjoint_primal_agreement")
        return TrustRegionDecision(True, ratio, max_d, 1.0, "accepted")
