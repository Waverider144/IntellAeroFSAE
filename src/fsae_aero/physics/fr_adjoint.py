"""Steady JFNK/Newton solver and smooth SDF discrete adjoint for HPAdaptiveACFRSolver."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable

import numpy as np
from scipy import sparse

from ..budget import BudgetExceededError
from .hp_ac_fr_solver import HPAdaptiveACFRSolver


def _normalized_residual_norm(solver: HPAdaptiveACFRSolver, r_vec: np.ndarray) -> float:
    """Compute dimensionless RMS-like infinity residual scaled by speed and zeta."""
    if r_vec.size == 0:
        return 0.0
    u_ref = max(float(solver.cfg.u_ref), 1e-12)
    zeta = max(float(solver.cfg.zeta), u_ref * u_ref, 1e-12)
    r_list = solver.unpack_state(r_vec)
    if solver.mode == "curved_hex":
        max_p = float(np.max(np.abs(r_list[:, 0]))) / zeta
        max_v = float(np.max(np.abs(r_list[:, 1:4]))) / u_ref
        return max(max_p, max_v)
    max_p = max(float(np.max(np.abs(r[0]))) for r in r_list) / zeta
    max_v = max(float(np.max(np.abs(r[1:4]))) for r in r_list) / u_ref
    return max(max_p, max_v)


class FRLinearization:
    """Sparse steady Jacobian ``J = dR/dU - ptc_inv_dtau * I`` for ``HPAdaptiveACFRSolver``."""

    def __init__(
        self,
        solver: HPAdaptiveACFRSolver,
        *,
        linear_solver: str = "auto",
        direct_limit: int = 8192,
        fd_eps: float = 1e-7,
        ptc_inv_dtau: float = 0.0,
    ) -> None:
        mode = str(linear_solver).strip().lower()
        if mode not in ("auto", "direct", "gmres", "bicgstab"):
            raise ValueError(f"unsupported linear_solver: {linear_solver!r}")

        self.solver = solver
        self.ptc_inv_dtau = float(ptc_inv_dtau)
        n_dof = solver.total_dofs
        offsets = solver._dof_offsets

        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []

        if solver.mode == "octree":
            st = [u.copy() for u in solver.states]
            base_all = solver.eval_steady_residual(st)
            adj: list[set[int]] = []
            for e in range(solver.n_elem):
                s_nb = {e}
                for el, _, er, _ in solver._elem_conforming[e]:
                    s_nb.add(el)
                    s_nb.add(er)
                for ec, _, ef, _, _, _, _ in solver._elem_mortar[e]:
                    s_nb.add(ec)
                    s_nb.add(ef)
                adj.append(s_nb)

            # Distance-2 greedy graph coloring over (color, p_order) so affected residual
            # blocks are strictly disjoint across simultaneously perturbed elements.
            color_of = [-1] * solver.n_elem
            groups: dict[tuple[int, int], list[int]] = {}
            for e in range(solver.n_elem):
                p_e = int(solver.orders[e])
                used = {
                    color_of[nb2]
                    for nb1 in adj[e]
                    for nb2 in adj[nb1]
                    if color_of[nb2] >= 0
                }
                c = 0
                while c in used:
                    c += 1
                color_of[e] = c
                groups.setdefault((c, p_e), []).append(e)

            for (_, p_e), elems in sorted(groups.items()):
                n_loc = st[elems[0]].size
                flats = [st[e].ravel() for e in elems]
                base_flats = {
                    nb: base_all[nb].ravel()
                    for e in elems
                    for nb in adj[e]
                }
                for k in range(n_loc):
                    saved: list[tuple[int, float, float]] = []
                    for idx_e, e in enumerate(elems):
                        old_v = float(flats[idx_e][k])
                        eps = fd_eps * max(1.0, abs(old_v))
                        flats[idx_e][k] = old_v + eps
                        saved.append((e, old_v, 1.0 / eps))
                    pert_all = solver.eval_steady_residual(st)
                    for idx_e, (e, old_v, inv_eps) in enumerate(saved):
                        flats[idx_e][k] = old_v
                        col_id = int(offsets[e]) + k
                        for nb in adj[e]:
                            diff = (pert_all[nb].ravel() - base_flats[nb]) * inv_eps
                            nz = np.flatnonzero(np.abs(diff) > 1e-14)
                            if nz.size:
                                rows_list.append(offsets[nb] + nz)
                                cols_list.append(np.full(nz.size, col_id, dtype=np.int64))
                                vals_list.append(diff[nz])
        else:
            st_arr = solver.state.copy()
            base_flat = np.asarray(solver.eval_rhs(st_arr), dtype=np.float64).ravel()
            u_flat = st_arr.ravel()
            for k in range(n_dof):
                old_v = float(u_flat[k])
                eps = fd_eps * max(1.0, abs(old_v))
                u_flat[k] = old_v + eps
                pert_flat = np.asarray(solver.eval_rhs(st_arr), dtype=np.float64).ravel()
                diff = (pert_flat - base_flat) / eps
                nz = np.flatnonzero(np.abs(diff) > 1e-14)
                if nz.size:
                    rows_list.append(nz.astype(np.int64))
                    cols_list.append(np.full(nz.size, k, dtype=np.int64))
                    vals_list.append(diff[nz])
                u_flat[k] = old_v

        if rows_list:
            rows = np.concatenate(rows_list)
            cols = np.concatenate(cols_list)
            vals = np.concatenate(vals_list)
            J = sparse.coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsc()
        else:
            J = sparse.csc_matrix((n_dof, n_dof), dtype=np.float64)

        if self.ptc_inv_dtau > 0.0:
            J = J - self.ptc_inv_dtau * sparse.eye(n_dof, format="csc", dtype=np.float64)
        J.eliminate_zeros()
        self.J = J

        self.solver_mode = (
            ("direct" if n_dof <= direct_limit else "gmres") if mode == "auto" else mode
        )
        self.lu: Any | None = None
        self._M: sparse.linalg.LinearOperator | None = None
        self._MT: sparse.linalg.LinearOperator | None = None

        if self.solver_mode == "direct":
            self.lu = sparse.linalg.splu(self.J)
        else:
            # Element-block-Jacobi preconditioner over high-order FR nodal blocks
            ne = solver.n_elem
            inv_blocks: list[np.ndarray] = []
            inv_blocks_t: list[np.ndarray] = []
            J_dense_coo = self.J.tocoo()
            elem_of = np.empty(n_dof, dtype=np.int64)
            for e in range(ne):
                elem_of[offsets[e] : offsets[e + 1]] = e
            same = elem_of[J_dense_coo.row] == elem_of[J_dense_coo.col]
            s_rows = J_dense_coo.row[same]
            s_cols = J_dense_coo.col[same]
            s_vals = J_dense_coo.data[same]
            s_elem = elem_of[s_rows]
            order_e = np.argsort(s_elem, kind="mergesort")
            s_elem = s_elem[order_e]
            s_rows = s_rows[order_e]
            s_cols = s_cols[order_e]
            s_vals = s_vals[order_e]
            bounds = np.searchsorted(s_elem, np.arange(ne + 1))
            for e in range(ne):
                o0 = int(offsets[e])
                sz = int(offsets[e + 1] - o0)
                blk = np.zeros((sz, sz), dtype=np.float64)
                b0, b1 = int(bounds[e]), int(bounds[e + 1])
                if b1 > b0:
                    np.add.at(blk, (s_rows[b0:b1] - o0, s_cols[b0:b1] - o0), s_vals[b0:b1])
                try:
                    inv_b = np.linalg.inv(blk)
                except np.linalg.LinAlgError:
                    inv_b = np.linalg.pinv(blk)
                inv_blocks.append(inv_b)
                inv_blocks_t.append(inv_b.T)

            def _apply_blocks(vec: np.ndarray, blocks: list[np.ndarray]) -> np.ndarray:
                out = np.empty_like(vec)
                for e_id, inv_b in enumerate(blocks):
                    o0, o1 = int(offsets[e_id]), int(offsets[e_id + 1])
                    out[o0:o1] = inv_b @ vec[o0:o1]
                return out

            self._M = sparse.linalg.LinearOperator(
                (n_dof, n_dof),
                matvec=lambda x: _apply_blocks(x, inv_blocks),
                dtype=np.float64,
            )
            self._MT = sparse.linalg.LinearOperator(
                (n_dof, n_dof),
                matvec=lambda x: _apply_blocks(x, inv_blocks_t),
                dtype=np.float64,
            )

    def solve(
        self,
        rhs: np.ndarray,
        *,
        transpose: bool = False,
        rtol: float = 1e-10,
        maxiter: int = 400,
    ) -> np.ndarray:
        """Solve ``J x = rhs`` or ``J^T x = rhs``."""
        b = np.asarray(rhs, dtype=np.float64).ravel()
        norm_b = float(np.linalg.norm(b))
        if norm_b == 0.0:
            return np.zeros_like(b)
        if self.lu is not None:
            return self.lu.solve(b, trans="T" if transpose else "N")
        A = (self.J.T if transpose else self.J).tocsr()
        M = self._MT if transpose else self._M
        method = sparse.linalg.gmres if self.solver_mode == "gmres" else sparse.linalg.bicgstab
        kw = {"restart": 60} if self.solver_mode == "gmres" else {}
        x, _ = method(A, b, M=M, rtol=rtol, atol=0.0, maxiter=maxiter, **kw)
        rel = float(np.linalg.norm(A @ x - b) / norm_b)
        if not np.isfinite(rel) or rel > max(1e-5, rtol * 1e3):
            raise RuntimeError(f"FR Krylov linear solve failed (rel={rel:.3e})")
        return x


def fr_steady_solve(
    solver: HPAdaptiveACFRSolver,
    max_wall_sec: float | None = None,
    *,
    tol: float = 1e-7,
    max_newton: int = 25,
    warmup_steps: int = 5,
    linear_solver: str = "auto",
    ptc_cfl_init: float = 4.0,
    cached_lin: FRLinearization | None = None,
) -> dict[str, Any]:
    """PTC + damped Newton steady solver for ``HPAdaptiveACFRSolver``."""
    start = perf_counter()
    for _ in range(int(warmup_steps)):
        if max_wall_sec is not None and perf_counter() - start > max_wall_sec:
            raise BudgetExceededError("FR steady solve exceeded time budget during warmup")
        solver.step()

    dt_est = max(float(solver.estimate_dt()), 1e-12)
    ptc_cfl = max(float(ptc_cfl_init), 0.25)

    cached_inv_dtau: float = float(cached_lin.ptc_inv_dtau) if cached_lin is not None else -1.0
    reuse_count: int = 0
    need_refresh: bool = cached_lin is None
    use_ptc: bool = False

    res_norm = float("inf")
    for it in range(1, int(max_newton) + 1):
        if max_wall_sec is not None and perf_counter() - start > max_wall_sec:
            raise BudgetExceededError("FR steady solve exceeded time budget")
        r_vec = solver.pack_state(solver.eval_steady_residual())
        res_norm = _normalized_residual_norm(solver, r_vec)
        if res_norm < tol:
            forces = (
                solver.compute_brinkman_forces()
                if (solver.mode == "octree" and solver._has_brinkman)
                else solver.compute_forces()
            )
            eq_res = solver.compute_equation_residuals(solver.unpack_state(r_vec))
            solver.last_residual = res_norm
            return {
                "converged": True,
                "steps": it - 1,
                "residual": res_norm,
                "equation_residuals": eq_res,
                "forces": forces,
                "elapsed_s": perf_counter() - start,
                "lin": cached_lin,
            }

        base_vec = solver.pack_state()
        r_l2 = float(np.linalg.norm(r_vec))
        inv_dtau = (1.0 / (ptc_cfl * dt_est)) if use_ptc else 0.0

        accepted = False
        best_trial: np.ndarray | None = None
        best_l2 = float("inf")

        for attempt in range(2):
            if (
                need_refresh
                or cached_lin is None
                or abs(inv_dtau - cached_inv_dtau) > 1e-12
                or reuse_count >= 6
            ):
                try:
                    cached_lin = FRLinearization(
                        solver, linear_solver=linear_solver, ptc_inv_dtau=inv_dtau
                    )
                except Exception:
                    use_ptc = True
                    inv_dtau = 1.0 / max(ptc_cfl * dt_est, 1e-12)
                    cached_lin = FRLinearization(
                        solver, linear_solver=linear_solver, ptc_inv_dtau=inv_dtau
                    )
                cached_inv_dtau = inv_dtau
                reuse_count = 0
                need_refresh = False
                used_fresh = True
            else:
                reuse_count += 1
                used_fresh = False

            try:
                step_vec = cached_lin.solve(-r_vec)
            except Exception:
                cached_lin = None
                need_refresh = True
                use_ptc = True
                inv_dtau = 1.0 / max(ptc_cfl * dt_est, 1e-12)
                if attempt == 0:
                    continue
                break

            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                trial_vec = base_vec + alpha * step_vec
                trial_st = solver.unpack_state(trial_vec)
                tr_vec = solver.pack_state(solver.eval_steady_residual(trial_st))
                tr_l2 = float(np.linalg.norm(tr_vec))
                if np.isfinite(tr_l2) and tr_l2 < best_l2:
                    best_l2 = tr_l2
                    best_trial = trial_vec
                if np.isfinite(tr_l2) and tr_l2 < r_l2 * (1.0 - 1e-4 * alpha):
                    accepted = True
                    if solver.mode == "curved_hex":
                        solver.state = trial_st
                    else:
                        solver.states = trial_st
                    if use_ptc and tr_l2 < 0.2 * r_l2:
                        use_ptc = False
                        need_refresh = True
                    elif tr_l2 > 0.5 * r_l2:
                        need_refresh = True
                    ptc_cfl = min(ptc_cfl * 2.5, 1e8)
                    break

            if accepted or used_fresh:
                break
            # Stale chord Jacobian failed backtracking: invalidate and recompute immediately
            cached_lin = None
            need_refresh = True

        if not accepted:
            need_refresh = True
            cached_lin = None
            use_ptc = True
            if best_trial is not None and best_l2 < r_l2 * 1.1:
                best_st = solver.unpack_state(best_trial)
                if solver.mode == "curved_hex":
                    solver.state = best_st
                else:
                    solver.states = best_st
                ptc_cfl = max(ptc_cfl * 0.5, 0.25)
            else:
                for _ in range(3):
                    solver.step()
                ptc_cfl = max(ptc_cfl * 0.5, 0.25)

    r_final = solver.pack_state(solver.eval_steady_residual())
    res_norm = _normalized_residual_norm(solver, r_final)
    solver.last_residual = res_norm
    if res_norm < tol:
        forces = (
            solver.compute_brinkman_forces()
            if (solver.mode == "octree" and solver._has_brinkman)
            else solver.compute_forces()
        )
        eq_res = solver.compute_equation_residuals(solver.unpack_state(r_final))
        return {
            "converged": True,
            "steps": int(max_newton),
            "residual": res_norm,
            "equation_residuals": eq_res,
            "forces": forces,
            "elapsed_s": perf_counter() - start,
            "lin": cached_lin,
        }
    raise RuntimeError(f"FR steady solve failed to converge (residual={res_norm:.3e})")


class FRDiscreteAdjoint:
    """Smooth differentiable SDF discrete adjoint for ``HPAdaptiveACFRSolver``."""

    def __init__(
        self,
        solver: HPAdaptiveACFRSolver,
        *,
        linear_solver: str = "auto",
        linearization: FRLinearization | None = None,
    ) -> None:
        if solver.mode != "octree" or solver.sdf is None:
            raise ValueError("FRDiscreteAdjoint requires mode='octree' with an attached SignedDistanceField")
        self.solver = solver
        self.linear_solver = linear_solver
        self.lin = (
            linearization
            if linearization is not None
            else FRLinearization(solver, linear_solver=linear_solver, ptc_inv_dtau=0.0)
        )

    def surface_gradient(
        self,
        force_weights: np.ndarray | list[float],
        *,
        spatial_weights_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        elem_weights: list[np.ndarray | None] | None = None,
        vertices: np.ndarray | None = None,
        triangles: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute ``dJ/d(phi)`` and ``dJ/dX`` for Brinkman force functionals.

        For a functional ``J = sum_e rho * J_e * sum_{ijk} w3 * sigma * dot(w_eff, u - sv)``,
        ``w_eff`` defaults to ``force_weights``, or is taken from ``elem_weights[e]``
        (shape ``(3, m, m, m)``) or ``spatial_weights_fn(xyz_e)`` (shape ``(m, m, m, 3)``).
        """
        s = self.solver
        assert s.sdf is not None
        w = np.asarray(force_weights, dtype=np.float64).reshape(3)
        rho = float(s.cfg.rho)
        inv_eta = 1.0 / float(s.cfg.ibm_eta)
        eps_eff = float(s._ibm_eps_eff)

        dJ_dU_list = [np.zeros_like(u) for u in s.states]
        w_eff_elems: list[np.ndarray | None] = [None] * s.n_elem
        w3_elems: list[np.ndarray | None] = [None] * s.n_elem
        J_elems = np.zeros(s.n_elem, dtype=np.float64)

        for e, o in enumerate(s.octants):
            sig = s._elem_sigma[e]
            if sig is None:
                continue
            lo, hi = o.bounds(origin=s.cfg.domain_origin, size=s.cfg.domain_size)
            J_e = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 8.0
            J_elems[e] = J_e
            line, _, _, _ = s._ops(int(s.orders[e]))
            w3 = (
                line.weights[:, None, None]
                * line.weights[None, :, None]
                * line.weights[None, None, :]
            )
            w3_elems[e] = w3
            if elem_weights is not None and elem_weights[e] is not None:
                w_eff = np.asarray(elem_weights[e], dtype=np.float64)
            elif spatial_weights_fn is not None:
                w_spatial = np.asarray(spatial_weights_fn(s.elem_xyz(e)), dtype=np.float64)
                w_eff = np.moveaxis(w_spatial, -1, 0)  # (3, m, m, m)
            else:
                w_eff = np.broadcast_to(w[:, None, None, None], (3, *sig.shape))
            w_eff_elems[e] = w_eff
            dJ_dU_list[e][1:4] = (rho * J_e) * (w3 * sig)[None, ...] * w_eff

        dJ_dU_vec = s.pack_state(dJ_dU_list)
        psi_vec = self.lin.solve(-dJ_dU_vec, transpose=True)
        psi_list = s.unpack_state(psi_vec)

        grad_nodes = np.zeros_like(s.sdf.nodes, dtype=np.float64)
        grad_vertices = (
            np.zeros_like(vertices, dtype=np.float64)
            if (vertices is not None and triangles is not None)
            else None
        )
        dJ_dphi_list: list[np.ndarray] = []

        for e in range(s.n_elem):
            sig = s._elem_sigma[e]
            q_e = s._elem_sdf_query[e]
            if sig is None or q_e is None:
                continue
            w3 = w3_elems[e]
            w_eff = w_eff_elems[e]
            assert w3 is not None and w_eff is not None
            diff_u = s.states[e][1:4] - s._elem_solid_vel[e]
            dJ_dsigma = (rho * J_elems[e]) * w3 * np.sum(w_eff * diff_u, axis=0)
            dR_dsigma_dot_psi = -np.sum(psi_list[e][1:4] * diff_u, axis=0)
            dchi_dphi = s.sdf.dindicator_dphi(q_e["phi"], eps_eff)
            dJ_dphi_e = ((dJ_dsigma + dR_dsigma_dot_psi).ravel()) * (dchi_dphi * inv_eta)
            dJ_dphi_list.append(dJ_dphi_e)

            grad_nodes += s.sdf.vjp_surface(dJ_dphi_e, q_e)
            if grad_vertices is not None and triangles is not None:
                dL_dq = -dJ_dphi_e[:, None] * q_e["normals"]
                tri_ids = q_e["tri_ids"]
                bary = q_e["bary"]
                for k in range(3):
                    np.add.at(grad_vertices, triangles[tri_ids, k], dL_dq * bary[:, k : k + 1])

        return {
            "grad_nodes": grad_nodes,
            "grad_vertices": grad_vertices if grad_vertices is not None else grad_nodes,
            "psi": psi_vec,
            "total_translation_grad": grad_nodes.sum(0),
            "dJ_dphi": dJ_dphi_list,
        }
