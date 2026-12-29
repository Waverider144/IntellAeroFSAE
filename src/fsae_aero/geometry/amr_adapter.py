"""Adaptive 2:1 balanced h-AMR, adjoint goal-oriented marking, and hp order buckets."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.spatial import cKDTree

from .. import compat
from . import cutcell_builder as cb


def compute_flow_indicator(ac_solver: Any) -> np.ndarray:
    """Compute per-cell wake/shear/pressure-jump error indicator eta >= 0."""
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

    for new_idx, octant in enumerate(new_mesh.octants):
        key = (octant.morton_key, octant.level)
        if key in old_map:
            old_idx = old_map[key]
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

        if found_old is not None and old_mesh.alpha[found_old] > 0:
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
            u_c = np.stack([old_u[i][:, None, None, None] for i in c_idx], axis=0)
            new_u[new_idx] = compat.amr_transfer.transfer_children_to_parent_8to1(
                u_c, p_parent=0, node_type="gauss"
            )[:, 0, 0, 0]
            if all(old_mesh.alpha[i] == 1.0 for i in c_idx) and new_mesh.alpha[new_idx] == 1.0:
                mapped_old_int.update(c_idx)
                mapped_new_int.append(new_idx)
            continue

        unmapped.append(new_idx)

    if unmapped:
        valid_old = np.flatnonzero(old_mesh.alpha > 0)
        nearest = cKDTree(old_mesh.centers[valid_old]).query(new_mesh.centers[unmapped])[1]
        new_u[unmapped] = old_u[valid_old[nearest]]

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
) -> tuple[cb.CutCellMesh, np.ndarray, dict[str, Any]]:
    """Mark high-indicator fluid octants, split 1->8, 2:1 balance, and transfer state."""
    if mesh.octants is None:
        raise ValueError("CutCellMesh must have octants populated")
    leaves = list(mesh.octants)
    candidates = [
        idx
        for idx, o in enumerate(leaves)
        if o.level < max_level and mesh.alpha[idx] > 0
    ]
    n_mark = 0
    if candidates and refine_fraction > 0:
        cand_arr = np.asarray(candidates, dtype=int)
        n_mark = max(1, int(np.ceil(refine_fraction * len(cand_arr))))
        if max_cells is not None:
            room = max(0, (int(max_cells) - len(leaves)) // 7)
            n_mark = min(n_mark, room)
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
    build_kw["level"] = max(int(build_kw.get("level", max_level)), max_level)
    build_kw["enforce_2to1"] = enforce_2to1
    build_kw["extra_leaves"] = adapted
    new_mesh = cb.build(surface, **build_kw)
    new_state, cons_err = conservative_transfer_state(mesh, new_mesh, state)
    info = {
        "marked_cells": len(marked),
        "old_cells": len(mesh.dx),
        "new_cells": len(new_mesh.dx),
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
    domain_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run multi-cycle 2:1 balanced h-AMR Cut-Cell AC solve with hp order bucketing."""
    from ..physics.cutcell_ac_solver import CutCellACSolver

    dkw = dict(domain_kwargs or {})
    dkw.setdefault("enforce_2to1", True)
    mesh = cb.build(surface, **dkw)
    solver = CutCellACSolver(mesh, cfg, plan, backend)
    cycles: list[dict[str, Any]] = []

    for cycle in range(max_cycles):
        out = solver.solve(compute_grad=False)
        eta = (
            compute_adjoint_indicator(solver, psi_f)
            if (goal_oriented and psi_f is not None and cycle == 0)
            else compute_flow_indicator(solver)
        )
        hp = assign_hp_orders(solver.mesh, eta)
        cycles.append(
            {
                "cycle": cycle,
                "n_cells": len(solver.mesh.dx),
                "balanced_2to1": bool(
                    compat.amr_balance.is_2to1_face_balanced(list(solver.mesh.octants))
                ),
                "closure": float(np.max(abs(solver.mesh.closure()))),
                "CD": out.get("CD"),
                "forces": out["forces"],
                "hp_order_counts": hp["counts"],
            }
        )
        if cycle == max_cycles - 1:
            break
        budget_cap = int(plan["cells"]) if max_cells is None else min(int(max_cells), int(plan["cells"]))
        new_mesh, new_state, adapt_info = adapt_cutcell_mesh(
            surface,
            solver.mesh,
            solver.state,
            eta,
            max_level=max_level,
            domain_kwargs=dkw,
            refine_fraction=refine_fraction,
            max_cells=budget_cap,
            enforce_2to1=True,
        )
        cycles[-1]["adapt"] = adapt_info
        solver = CutCellACSolver(new_mesh, cfg, plan, backend)
        solver.state[:] = new_state

    return {
        "solver": solver,
        "cycles": cycles,
        "hp_orders": hp,
    }
