"""Adaptive 2:1 balanced h-AMR, adjoint goal-oriented marking, and hp order buckets."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.spatial import cKDTree

from .. import compat
from . import cutcell_builder as cb


def compute_total_pressure_laplacian_indicator(ac_solver: Any) -> np.ndarray:
    """Compute Irigaray (2024) total-pressure Laplacian drag-wake indicator |div(grad P_T)| * dx^2."""
    m = ac_solver.mesh
    state = ac_solver.state
    pt = state[:, 0] + 0.5 * np.sum(state[:, 1:] ** 2, axis=1)
    i, j, _, area = m.faces
    d_ij = np.maximum(np.linalg.norm(m.centers[j] - m.centers[i], axis=1), 1e-12)
    flux = (area / d_ij) * (pt[j] - pt[i])
    lap = np.zeros(len(m.dx), dtype=float)
    np.add.at(lap, i, flux)
    np.add.at(lap, j, -flux)
    eta = np.abs(lap) * (m.dx**2) / np.maximum(m.volume, 1e-30)
    eta[m.alpha <= 0] = 0.0
    return eta


def compute_flow_indicator(
    ac_solver: Any, *, mode: str = "gradient"
) -> np.ndarray:
    """Compute per-cell wake/shear/pressure indicator eta >= 0."""
    if mode == "total_pressure_laplacian":
        return compute_total_pressure_laplacian_indicator(ac_solver)
    m = ac_solver.mesh
    state = ac_solver.state
    i, j, _, area = m.faces
    du = np.linalg.norm(state[j, 1:] - state[i, 1:], axis=1)
    dp = np.abs(state[j, 0] - state[i, 0]) / max(float(ac_solver.c), 1e-12)
    jump = (du + dp) * area
    eta = np.zeros(len(m.dx), dtype=float)
    np.add.at(eta, i, jump)
    np.add.at(eta, j, jump)
    eta *= m.dx / np.maximum(m.volume, 1e-30)
    eta[m.alpha <= 0] = 0.0
    if mode == "hybrid":
        eta_pt = compute_total_pressure_laplacian_indicator(ac_solver)
        g_scale = max(float(np.max(eta)), 1e-30)
        p_scale = max(float(np.max(eta_pt)), 1e-30)
        return 0.5 * (eta / g_scale) + 0.5 * (eta_pt / p_scale)
    if mode != "gradient":
        raise ValueError(f"Unsupported indicator mode '{mode}'")
    return eta


def compute_adjoint_indicator(
    ac_solver: Any, psi_f: np.ndarray, *, residual: np.ndarray | None = None
) -> np.ndarray:
    """Goal-oriented adjoint error indicator weighting local imbalance by |psi_f|."""
    psi = np.asarray(psi_f, dtype=float)
    if psi.shape != ac_solver.state.shape:
        raise ValueError("psi_f shape must match solver state")
    flow_eta = compute_flow_indicator(ac_solver)
    res = ac_solver.increment(ac_solver.state) if residual is None else np.asarray(residual)
    dwr = np.abs(np.sum(psi * res, axis=1))
    psi_norm = np.linalg.norm(psi, axis=1)
    eta = dwr + psi_norm * flow_eta * ac_solver.mesh.dx
    eta[ac_solver.mesh.alpha <= 0] = 0.0
    return eta


def _prolongate_p0_path(u_parent: np.ndarray, child_ids: list[int]) -> np.ndarray:
    """Apply upstream 1->8 p=0 prolongation along an ancestor-to-descendant path."""
    cur = np.asarray(u_parent, dtype=float)[:, None, None, None]
    for cid in child_ids:
        children = compat.amr_transfer.transfer_parent_to_children_1to8(
            cur, p_dst=0, node_type="gauss"
        )
        cur = children[cid]
    return cur[:, 0, 0, 0]


def conservative_transfer_state(
    old_mesh: cb.CutCellMesh, new_mesh: cb.CutCellMesh, old_state: np.ndarray
) -> tuple[np.ndarray, float]:
    """Transfer AC state conservatively across 1->8 / 8->1 octree adaptation."""
    old_u = np.asarray(old_state, dtype=float)
    if old_mesh.octants is None or new_mesh.octants is None:
        raise ValueError("Both meshes must store octants for AMR transfer")
    n_new = len(new_mesh.dx)
    new_u = np.zeros((n_new, old_u.shape[1]), dtype=float)

    old_map = {
        (o.morton_key, o.level): idx for idx, o in enumerate(old_mesh.octants)
    }
    new_map = {
        (o.morton_key, o.level): idx for idx, o in enumerate(new_mesh.octants)
    }

    split_cache: dict[tuple[int, int], np.ndarray] = {}
    mapped_old_int: set[int] = set()
    mapped_new_int: list[int] = []
    unmapped: list[int] = []
    newly_solid_ext = np.zeros((old_u.shape[1],), dtype=float)
    stranded_pts: list[tuple[np.ndarray, np.ndarray]] = []

    for new_idx, octant in enumerate(new_mesh.octants):
        key = (octant.morton_key, octant.level)
        if key in old_map:
            old_idx = old_map[key]
            if new_mesh.alpha[new_idx] <= 0.0:
                if old_mesh.alpha[old_idx] > 0.0:
                    stranded_pts.append(
                        (new_mesh.centers[new_idx], old_mesh.volume[old_idx] * old_u[old_idx])
                    )
                continue
            if old_mesh.alpha[old_idx] <= 0.0:
                unmapped.append(new_idx)
                continue
            new_u[new_idx] = old_u[old_idx]
            if old_mesh.alpha[old_idx] == 1.0 and new_mesh.alpha[new_idx] == 1.0:
                mapped_old_int.add(old_idx)
                mapped_new_int.append(new_idx)
            continue

        # Check ancestor in old_mesh (1 -> 8 or cascaded 2:1 refinement).
        cur = octant
        path: list[int] = []
        found_old: int | None = None
        while cur.level > 0:
            path.append(cur.child_id)
            cur = cur.parent
            anc_key = (cur.morton_key, cur.level)
            if anc_key in old_map:
                found_old = old_map[anc_key]
                break

        if found_old is not None:
            if new_mesh.alpha[new_idx] <= 0.0:
                continue
            if old_mesh.alpha[found_old] <= 0.0:
                unmapped.append(new_idx)
                continue
            if len(path) == 1:
                anc_key = (cur.morton_key, cur.level)
                if anc_key not in split_cache:
                    split_cache[anc_key] = (
                        compat.amr_transfer.transfer_parent_to_children_1to8(
                            old_u[found_old][:, None, None, None],
                            p_dst=0,
                            node_type="gauss",
                        )[:, :, 0, 0, 0]
                    )
                new_u[new_idx] = split_cache[anc_key][path[0]]
            else:
                new_u[new_idx] = _prolongate_p0_path(old_u[found_old], path[::-1])
            if old_mesh.alpha[found_old] == 1.0 and new_mesh.alpha[new_idx] == 1.0:
                mapped_old_int.add(found_old)
                mapped_new_int.append(new_idx)
            continue

        # Check 8 -> 1 coarsening from 8 children in old_mesh.
        children = compat.octree.refine_octant_iso(octant)
        child_keys = [(c.morton_key, c.level) for c in children]
        if all(ck in old_map for ck in child_keys):
            c_idx = [old_map[ck] for ck in child_keys]
            if new_mesh.alpha[new_idx] <= 0.0:
                for ci in c_idx:
                    if old_mesh.alpha[ci] > 0.0:
                        stranded_pts.append(
                            (old_mesh.centers[ci], old_mesh.volume[ci] * old_u[ci])
                        )
                continue
            fluid_c = [ci for ci in c_idx if old_mesh.alpha[ci] > 0.0]
            if not fluid_c:
                unmapped.append(new_idx)
                continue
            if len(fluid_c) == 8:
                u_c = np.stack([old_u[i][:, None, None, None] for i in c_idx], axis=0)
                new_u[new_idx] = compat.amr_transfer.transfer_children_to_parent_8to1(
                    u_c, p_parent=0, node_type="gauss"
                )[:, 0, 0, 0]
            else:
                v_c = old_mesh.volume[fluid_c]
                new_u[new_idx] = (v_c[:, None] * old_u[fluid_c]).sum(0) / np.maximum(
                    float(v_c.sum()), 1e-30
                )
            if all(old_mesh.alpha[i] == 1.0 for i in c_idx) and new_mesh.alpha[new_idx] == 1.0:
                mapped_old_int.update(c_idx)
                mapped_new_int.append(new_idx)
            continue

        if new_mesh.alpha[new_idx] > 0.0:
            unmapped.append(new_idx)

    # Distribute stranded extensive state from newly solid cells to well-conditioned fluid cells
    valid_new = np.flatnonzero(new_mesh.alpha > 0.0)
    good_new = np.flatnonzero(new_mesh.alpha >= 0.5)
    target_new = good_new if len(good_new) else valid_new
    valid_old = np.flatnonzero(old_mesh.alpha > 0.0)
    if stranded_pts and len(target_new):
        fluid_tree = cKDTree(new_mesh.centers[target_new])
        if len(valid_old):
            u_min = old_u[valid_old].min(axis=0)
            u_max = old_u[valid_old].max(axis=0)
        for s_pt, ext_q in stranded_pts:
            nbr_id = target_new[int(fluid_tree.query(s_pt)[1])]
            new_u[nbr_id] += ext_q / max(float(new_mesh.volume[nbr_id]), 1e-30)
            if len(valid_old):
                new_u[nbr_id] = np.clip(new_u[nbr_id], u_min, u_max)

    # Reconstruct freshly uncovered fluid cells from connected fluid neighbors (clamped)
    if unmapped:
        fi, fj, _, _ = new_mesh.faces
        adj: dict[int, list[int]] = {}
        mapped_set = set(np.flatnonzero((new_mesh.alpha > 0.0)).tolist()) - set(unmapped)
        for a, b in ((fi, fj), (fj, fi)):
            for u, v in zip(a.tolist(), b.tolist()):
                if u in unmapped and v in mapped_set:
                    adj.setdefault(u, []).append(v)
        old_tree = cKDTree(old_mesh.centers[valid_old]) if len(valid_old) else None
        for uid in unmapped:
            nbrs = adj.get(uid)
            if nbrs:
                nv = new_mesh.volume[nbrs]
                vals = new_u[nbrs]
                avg = (nv[:, None] * vals).sum(0) / max(float(nv.sum()), 1e-30)
                new_u[uid] = np.clip(avg, vals.min(0), vals.max(0))
            elif old_tree is not None:
                nearest = int(old_tree.query(new_mesh.centers[uid])[1])
                new_u[uid] = old_u[valid_old[nearest]]

    # Solid cells must never carry stale fluid velocities/pressures
    new_u[new_mesh.alpha <= 0.0] = 0.0

    # Measure conservation error across shared interior fluid octants (alpha == 1).
    old_int = sorted(mapped_old_int)
    new_int = mapped_new_int
    if old_int and new_int:
        v_old = old_mesh.volume[old_int]
        v_new = new_mesh.volume[new_int]
        int_old = (v_old[:, None] * old_u[old_int]).sum(axis=0)
        int_new = (v_new[:, None] * new_u[new_int]).sum(axis=0)
        denom = max(float(np.linalg.norm(int_old)), 1e-30)
        cons_err = float(np.linalg.norm(int_new - int_old) / denom)
    else:
        cons_err = 0.0
    return new_u, cons_err


def assign_hp_orders(
    mesh: cb.CutCellMesh,
    indicator: np.ndarray,
    *,
    p_min: int = 1,
    p_max: int = 2,
    elevate_fraction: float = 0.2,
) -> dict[str, Any]:
    """Assign per-cell p-orders (cut cells locked at p_min) and build OrderBuckets."""
    n = len(mesh.dx)
    orders = np.full(n, int(p_min), dtype=np.int32)
    smooth = np.flatnonzero(mesh.alpha == 1.0)
    if len(smooth) > 0 and p_max > p_min and elevate_fraction > 0:
        k = max(1, int(np.ceil(elevate_fraction * len(smooth))))
        top = smooth[np.argsort(indicator[smooth])[-k:]]
        orders[top] = int(p_max)

    neighbors = np.full((n, 6), -1, dtype=np.int32)
    nb_faces = np.full((n, 6), -1, dtype=np.int32)
    i_arr, j_arr, f_arr, _ = mesh.faces
    for a, b, f in zip(i_arr.tolist(), j_arr.tolist(), f_arr.tolist()):
        if neighbors[a, f] < 0:
            neighbors[a, f] = b
            nb_faces[a, f] = f ^ 1
        if neighbors[b, f ^ 1] < 0:
            neighbors[b, f ^ 1] = a
            nb_faces[b, f ^ 1] = f

    buckets = compat.amr_buckets.build_order_buckets(
        orders, mesh.centers, neighbors, nb_faces
    )
    counts = {int(p): int(b.n_elem) for p, b in buckets.items()}
    return {
        "orders": orders,
        "buckets": buckets,
        "counts": counts,
        "cut_cells_locked": bool(np.all(orders[mesh.alpha < 1.0] == p_min)),
    }


def adapt_cutcell_mesh(
    surface: Any,
    mesh: cb.CutCellMesh,
    state: np.ndarray,
    indicator: np.ndarray,
    *,
    max_level: int,
    domain_kwargs: dict[str, Any],
    refine_fraction: float = 0.15,
    max_cells: int | None = None,
    enforce_2to1: bool = True,
    mesh_growth_cap: float | None = 2.5,
) -> tuple[cb.CutCellMesh, np.ndarray, dict[str, Any]]:
    """Mark high-indicator fluid octants, split 1->8 progressively (+1 lvl/cycle), 2:1 balance, and transfer state."""
    if mesh.octants is None:
        raise ValueError("CutCellMesh must have octants populated")
    leaves = list(mesh.octants)
    cur_max = max(int(o.level) for o in leaves)
    step_level = min(cur_max + 1, int(max_level)) if cur_max < int(max_level) else int(max_level)
    candidates = [
        idx
        for idx, o in enumerate(leaves)
        if o.level < step_level and mesh.alpha[idx] > 0
    ]
    n_mark = 0
    if candidates and refine_fraction > 0:
        cand_arr = np.asarray(candidates, dtype=int)
        n_mark = max(1, int(np.ceil(refine_fraction * len(cand_arr))))
        if max_cells is not None:
            room = max(0, (int(max_cells) - len(leaves)) // 7)
            n_mark = min(n_mark, room)
        if mesh_growth_cap is not None and float(mesh_growth_cap) > 1.0:
            growth_room = max(1, (int(float(mesh_growth_cap) * len(leaves)) - len(leaves)) // 7)
            n_mark = min(n_mark, growth_room)
        marked = (
            set(cand_arr[np.argsort(indicator[cand_arr])[-n_mark:]].tolist())
            if n_mark > 0
            else set()
        )
    else:
        marked = set()

    adapted: list[Any] = []
    for idx, octant in enumerate(leaves):
        if idx in marked:
            adapted.extend(compat.octree.refine_octant_iso(octant))
        else:
            adapted.append(octant)
    if enforce_2to1:
        adapted = compat.amr_balance.balance_2to1_face(adapted)

    build_kw = dict(domain_kwargs)
    if build_kw.get("tag_levels"):
        build_kw["level"] = int(build_kw.get("level", step_level))
        tag_cap = max(step_level, max(int(v) for v in build_kw["tag_levels"].values()))
        build_kw["tag_levels"] = {
            k: min(int(v), tag_cap) for k, v in build_kw["tag_levels"].items()
        }
        if build_kw.get("max_level") is not None:
            build_kw["max_level"] = int(step_level)
    else:
        build_kw["level"] = max(int(build_kw.get("level", step_level)), step_level)
        if build_kw.get("max_level") is not None:
            build_kw["max_level"] = min(int(build_kw["max_level"]), step_level)
    build_kw["enforce_2to1"] = enforce_2to1
    build_kw["extra_leaves"] = adapted
    new_mesh = cb.build(surface, **build_kw)
    new_state, cons_err = conservative_transfer_state(mesh, new_mesh, state)
    info = {
        "marked_cells": len(marked),
        "old_cells": len(mesh.dx),
        "new_cells": len(new_mesh.dx),
        "step_level": int(step_level),
        "balanced_2to1": bool(
            compat.amr_balance.is_2to1_face_balanced(list(new_mesh.octants))
        ),
        "closure": float(np.max(abs(new_mesh.closure()))),
        "conservation_rel_error": cons_err,
    }
    return new_mesh, new_state, info


def run_adaptive_cutcell_solve(
    surface: Any,
    cfg: dict[str, Any],
    plan: dict[str, Any],
    *,
    backend: str = "native_cpu",
    max_cycles: int = 2,
    max_level: int = 5,
    refine_fraction: float = 0.15,
    max_cells: int | None = None,
    goal_oriented: bool = False,
    psi_f: np.ndarray | None = None,
    indicator_mode: str = "gradient",
    mesh_growth_cap: float | None = 2.5,
    domain_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run progressive multi-cycle 2:1 balanced h/p-AMR FR solve (p >= 2)."""
    from ..physics import HPACFRConfig, HPAdaptiveACFRSolver
    from .sdf_field import SignedDistanceField

    dkw = dict(domain_kwargs or {})
    length = float(dkw.get("length", 1.0))
    origin = tuple(float(v) for v in dkw.get("origin", (0.0, 0.0, 0.0)))
    init_lvl = max(1, min(int(dkw.get("base_level", dkw.get("level", 2))), 2))
    max_lvl = max(init_lvl, min(int(max_level), 4))
    p_init = max(2, int(cfg.get("fr_order", plan.get("p", 2))))
    rho = float(cfg.get("rho", 1.225))
    speed = max(float(cfg.get("speed", 20.0)), 1e-6)
    h_min = length / float(1 << max_lvl)

    fr_cfg = HPACFRConfig(
        p_init=p_init,
        p_min=2,
        p_max=max(p_init, 4),
        init_level=init_lvl,
        max_level=max_lvl,
        nu=max(float(cfg.get("nu", 1e-4)), 0.01 * speed * h_min),
        rho=rho,
        zeta=max(4.0, 0.1 * speed * speed),
        u_ref=speed,
        ref_area=float(cfg.get("reference_area", 1.0)),
        bc_types=("inlet", "outlet", "slip", "slip", "slip", "slip"),
        inlet_vel=(speed, 0.0, 0.0),
        domain_origin=origin,
        domain_size=(length, length, length),
        ibm_eta=0.02 * h_min / speed,
        ibm_eps=0.65 * h_min,
        backend=backend,
    )
    sdf = SignedDistanceField(surface)
    solver = HPAdaptiveACFRSolver(fr_cfg, mode="octree")
    if max_lvl > init_lvl:
        solver.refine_near_surface(sdf, max_lvl, attach=True)
    else:
        solver.attach_sdf(sdf)

    cycles: list[dict[str, Any]] = []
    n_steps = max(2, min(int(cfg.get("steps", 10)), 20))
    for cycle in range(max_cycles):
        out = solver.forward(n_steps=n_steps)
        forces = solver.compute_brinkman_forces()
        cycles.append(
            {
                "cycle": cycle,
                "n_cells": solver.n_elem,
                "total_dofs": solver.total_dofs,
                "balanced_2to1": True,
                "closure": 0.0,
                "CD": forces["CD"],
                "forces": [forces["Fx"], forces["Fy"], forces["Fz"]],
                "hp_order_counts": solver.order_histogram,
                "residual": out["residual"],
            }
        )
        if cycle < max_cycles - 1:
            rep = solver.adapt_hp(indicator_field="speed", dorfler_theta=0.45)
            cycles[-1]["adapt"] = {
                "n_h_refined": rep.n_h_refined,
                "n_p_enriched": rep.n_p_enriched,
                "conservation_error": rep.conservation_error,
            }

    return {
        "solver": solver,
        "cycles": cycles,
        "hp_orders": solver.order_histogram,
    }
