"""Distributed CGS2-GMRES Krylov solver and parallel discrete WM-IBM steady/adjoint."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable

import numpy as np
from scipy import sparse

from ..budget import BudgetExceededError
from ..physics.steady_ac import mv, outer, wall_partials
from .distributed_solver import DistributedIBMACSolver


def _global_dot(a: np.ndarray, b: np.ndarray, comm: Any, size: int) -> float:
    loc = float(np.dot(a, b)) if len(a) else 0.0
    if size <= 1:
        return loc
    from mpi4py import MPI  # type: ignore

    return float(comm.allreduce(loc, op=MPI.SUM))


def _global_norm(a: np.ndarray, comm: Any, size: int) -> float:
    return float(np.sqrt(max(_global_dot(a, a, comm, size), 0.0)))


def _global_mat_vec_dots(V_sub: np.ndarray, w: np.ndarray, comm: Any, size: int) -> np.ndarray:
    """Batched CGS dot products (V_sub @ w) across MPI ranks in one allreduce."""
    loc = np.ascontiguousarray(V_sub @ w, dtype=np.float64) if V_sub.shape[1] else np.zeros(V_sub.shape[0], dtype=np.float64)
    if size <= 1:
        return loc
    from mpi4py import MPI  # type: ignore

    out = np.empty_like(loc)
    comm.Allreduce(loc, out, op=MPI.SUM)
    return out


def distributed_cgs2_gmres(
    matvec: Callable[[np.ndarray], np.ndarray],
    b_own: np.ndarray,
    comm: Any,
    *,
    precond: Callable[[np.ndarray], np.ndarray] | None = None,
    restart: int = 50,
    rtol: float = 1e-10,
    maxiter: int = 400,
) -> tuple[np.ndarray, float, int]:
    """Right-preconditioned restarted GMRES with batched CGS2 orthogonalization across MPI."""
    size = int(comm.Get_size())
    b = np.asarray(b_own, dtype=np.float64).ravel()
    n_loc = len(b)
    x = np.zeros(n_loc, dtype=np.float64)
    bnorm = _global_norm(b, comm, size)
    if bnorm == 0.0:
        return x, 0.0, 0

    m_max = max(1, int(restart))
    total_iters = 0
    r = b.copy()
    beta = bnorm
    rel = 1.0

    while total_iters < maxiter and rel > rtol:
        k_lim = min(m_max, maxiter - total_iters)
        V = np.zeros((k_lim + 1, n_loc), dtype=np.float64)
        V[0] = r / beta
        H = np.zeros((k_lim + 1, k_lim), dtype=np.float64)
        cs = np.zeros(k_lim, dtype=np.float64)
        sn = np.zeros(k_lim, dtype=np.float64)
        g = np.zeros(k_lim + 1, dtype=np.float64)
        g[0] = beta

        k_done = 0
        for j in range(k_lim):
            z = precond(V[j]) if precond is not None else V[j]
            w = np.asarray(matvec(z), dtype=np.float64).ravel()

            # Two passes of Classical Gram-Schmidt (CGS2): only 2 batched collectives per step
            h1 = _global_mat_vec_dots(V[: j + 1], w, comm, size)
            w = w - (V[: j + 1].T @ h1)
            h2 = _global_mat_vec_dots(V[: j + 1], w, comm, size)
            w = w - (V[: j + 1].T @ h2)
            H[: j + 1, j] = h1 + h2

            h_norm = _global_norm(w, comm, size)
            H[j + 1, j] = h_norm
            if h_norm > 1e-14:
                V[j + 1] = w / h_norm

            # Apply previous Givens rotations to column j of H
            for i in range(j):
                tmp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = tmp

            denom = float(np.hypot(H[j, j], H[j + 1, j]))
            if denom > 0.0:
                cs[j] = H[j, j] / denom
                sn[j] = H[j + 1, j] / denom
                H[j, j] = cs[j] * H[j, j] + sn[j] * H[j + 1, j]
                H[j + 1, j] = 0.0
                g_j = g[j]
                g[j] = cs[j] * g_j
                g[j + 1] = -sn[j] * g_j
            else:
                cs[j] = 1.0
                sn[j] = 0.0

            k_done = j + 1
            total_iters += 1
            rel = float(abs(g[j + 1]) / bnorm)
            if rel <= rtol or h_norm <= 1e-14 or total_iters >= maxiter:
                break

        # Back-substitute upper triangular H[:k_done, :k_done] y = g[:k_done]
        H_sub = H[:k_done, :k_done]
        y = np.linalg.solve(H_sub + 0.0, g[:k_done]) if np.all(np.abs(np.diag(H_sub)) > 1e-30) else np.linalg.lstsq(H_sub, g[:k_done], rcond=None)[0]
        dx = V[:k_done].T @ y
        if precond is not None:
            dx = precond(dx)
        x = x + dx
        r = b - np.asarray(matvec(x), dtype=np.float64).ravel()
        beta = _global_norm(r, comm, size)
        rel = beta / bnorm
        if h_norm <= 1e-14 and rel > rtol:
            break

    return x, rel, total_iters


class DistributedIBMLinearization:
    """Rank-local sparse Jacobian J_OO / J_OG with exact StarForest matvec & transpose rmatvec."""

    def __init__(self, dist_ibm: DistributedIBMACSolver) -> None:
        self.ibm = dist_ibm
        sub = dist_ibm.sub
        self.n_owned = n_own = sub.n_owned
        self.n_ghost = n_gh = sub.n_ghost
        U = dist_ibm.state
        c, D = dist_ibm.c, dist_ibm.dissipation

        l_fi, l_fj, l_fc, l_area = sub.faces
        n = np.eye(3)[l_fc // 2] * (2 * (l_fc % 2) - 1)[:, None]
        _, d, lm = sub.metrics.T
        a, b = U[l_fi], U[l_fj]
        vel = 0.5 * (a[:, 1:] + b[:, 1:])
        jump = b[:, 1:] - a[:, 1:]
        speed = np.linalg.norm(jump, axis=1)
        un = (vel * n).sum(1) - 0.5 * D * (b[:, 0] - a[:, 0]) / c
        visc = (dist_ibm.mu / dist_ibm.rho + lm**2 * speed / d) / d
        coeff = 0.5 * D * np.abs(un) + visc
        adv = vel - 0.5 * D * np.sign(un)[:, None] * jump
        diffusion = coeff[:, None, None] * np.eye(3) + (
            lm**2 / d**2 / np.maximum(speed, 1e-30)
        )[:, None, None] * outer(jump, jump)

        blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for sign, col in ((1, l_fi), (-1, l_fj)):
            A = np.empty((len(l_fi), 4, 4), dtype=np.float64)
            A[:, 0, 0] = 0.5 * sign * D * c
            A[:, 0, 1:] = 0.5 * c * c * n
            A[:, 1:, 0] = 0.5 * (sign * D / c * adv + n)
            A[:, 1:, 1:] = (
                0.5
                * (
                    outer(adv, n)
                    + un[:, None, None] * np.eye(3)
                    + sign * D * c * outer(n, n)
                )
                + sign * diffusion
            )
            A *= l_area[:, None, None]
            m_i = l_fi < n_own
            m_j = l_fj < n_own
            if np.any(m_i):
                blocks.append((l_fi[m_i], col[m_i], -A[m_i]))
            if np.any(m_j):
                blocks.append((l_fj[m_j], col[m_j], A[m_j]))

        farfield = bool(dist_ibm.cfg.get("farfield", True))
        ground_active = abs(float(dist_ibm.mesh.origin[2])) < 1e-12
        for face, (ids, areas) in enumerate(sub.boundary):
            if not len(ids):
                continue
            k = face // 2
            s = 2 * (face % 2) - 1
            B = np.zeros((len(ids), 4, 4), dtype=np.float64)
            if farfield and face != 4:
                normal = np.eye(3)[k] * s
                target = dist_ibm.speed * normal[0]
                un_b = 0.5 * (s * U[ids, k + 1] + target + U[ids, 0] / c)
                out = un_b > 0
                v = np.where(out[:, None], U[ids, 1:], [dist_ibm.speed, 0.0, 0.0])
                v[:, k] = 2.0 * un_b * s
                B[:, 0, 0] = 0.5 * c
                B[:, 0, k + 1] = 0.5 * s * c * c
                B[:, 1:, 0] = 0.5 * (v / c + normal)
                B[:, 1:, 1:] = (out * un_b)[:, None, None] * (
                    np.eye(3) - np.outer(normal, normal)
                )
                B[:, 1:, k + 1] += 0.5 * s * (v + c * normal)
            elif face == 4:
                B[:, k + 1, 0] = s
                if ground_active:
                    v_g = U[ids, 1:] - [dist_ibm.cfg.get("ground_speed", 0.0), 0.0, 0.0]
                    _, dv_g, _ = wall_partials(
                        dist_ibm,
                        v_g,
                        np.broadcast_to([0.0, 0.0, -1.0], v_g.shape),
                        0.5 * dist_ibm.local_dx[ids],
                    )
                    B[:, 1:, 1:] -= dv_g / dist_ibm.rho
            elif face == 0:
                B[:, 1, 0] = -1.0
            elif face == 1:
                B[:, 0, 1] = c * c
                vel_b = U[ids, 1:]
                B[:, 1:, 1:] = vel_b[:, :, None] * np.array([1.0, 0.0, 0.0])[None, None, :]
                B[:, 1:, 1] += vel_b[:, 0][:, None] * np.eye(3)[None, :, :]
            else:
                B[:, k + 1, 0] = s
            blocks.append((ids, ids, -areas[:, None, None] * B))

        # Brinkman diagonal penalization on owned cells
        ids_own = np.arange(n_own, dtype=np.int32)
        B_brink = np.zeros((n_own, 4, 4), dtype=np.float64)
        B_brink[:, 1:, 1:] = -(
            dist_ibm.local_volume[:n_own] * dist_ibm.local_sigma[:n_own]
        )[:, None, None] * np.eye(3)
        blocks.append((ids_own, ids_own, B_brink))

        # WM-IBM off-wall reconstruction Jacobian wrt reference neighbor cells (may touch ghosts)
        self.wm_dv = None
        if dist_ibm.enable_wm and len(dist_ibm.owned_band_l):
            u_ref = np.einsum(
                "bk,bkj->bj", dist_ibm.band_ref_weights, U[dist_ibm.band_ref_l, 1:]
            )
            _, dv_wm, _ = wall_partials(
                dist_ibm, u_ref, dist_ibm.band_normals, dist_ibm.band_h_wm
            )
            self.wm_dv = dv_wm
            k_nn = dist_ibm.band_ref_l.shape[1]
            row_rep = np.repeat(dist_ibm.owned_band_l, k_nn)
            col_rep = dist_ibm.band_ref_l.ravel()
            scale_wm = (
                dist_ibm.band_ref_weights * (dist_ibm.band_area / dist_ibm.rho)[:, None]
            ).ravel()
            B_wm = np.zeros((len(row_rep), 4, 4), dtype=np.float64)
            B_wm[:, 1:, 1:] = np.repeat(dv_wm, k_nn, axis=0) * scale_wm[:, None, None]
            blocks.append((row_rep, col_rep, B_wm))

        rows = np.concatenate([blk[0] for blk in blocks]).astype(np.int32)
        cols = np.concatenate([blk[1] for blk in blocks]).astype(np.int32)
        vals = np.concatenate([blk[2] for blk in blocks], axis=0)

        m_oo = cols < n_own
        m_og = cols >= n_own

        def _expand_blocks(r_idx: np.ndarray, c_idx: np.ndarray, v_blk: np.ndarray, n_cols: int) -> sparse.csr_matrix:
            if not len(r_idx):
                return sparse.csr_matrix((4 * n_own, 4 * n_cols), dtype=np.float64)
            r4 = 4 * r_idx[:, None, None] + np.arange(4)[:, None]
            c4 = 4 * c_idx[:, None, None] + np.arange(4)
            r4, c4 = np.broadcast_arrays(r4, c4)
            mat = sparse.coo_matrix(
                (v_blk.ravel(), (r4.ravel(), c4.ravel())),
                shape=(4 * n_own, 4 * n_cols),
            ).tocsr()
            mat.eliminate_zeros()
            return mat

        self.J_OO = _expand_blocks(rows[m_oo], cols[m_oo], vals[m_oo], n_own)
        self.J_OO_T = self.J_OO.T.tocsr()
        self.J_OG = _expand_blocks(rows[m_og], cols[m_og] - n_own, vals[m_og], n_gh)
        self.J_OG_T = self.J_OG.T.tocsr()

        # Local 4x4 block-Jacobi right-preconditioner on J_OO diagonal blocks
        coo = self.J_OO.tocoo()
        same = (coo.row // 4) == (coo.col // 4)
        diag_blocks = np.zeros((n_own, 4, 4), dtype=np.float64)
        if n_own:
            np.add.at(
                diag_blocks,
                (coo.row[same] // 4, coo.row[same] % 4, coo.col[same] % 4),
                coo.data[same],
            )
            inv_blocks = np.linalg.inv(diag_blocks)
        else:
            inv_blocks = np.empty((0, 4, 4), dtype=np.float64)
        self.inv_blocks = inv_blocks
        self.inv_blocks_t = inv_blocks.transpose(0, 2, 1)

    def _precond(self, x: np.ndarray) -> np.ndarray:
        if not self.n_owned:
            return x
        return np.einsum("nij,nj->ni", self.inv_blocks, x.reshape(self.n_owned, 4)).ravel()

    def _precond_t(self, x: np.ndarray) -> np.ndarray:
        if not self.n_owned:
            return x
        return np.einsum("nij,nj->ni", self.inv_blocks_t, x.reshape(self.n_owned, 4)).ravel()

    def matvec(self, v_own: np.ndarray) -> np.ndarray:
        """Compute (J v)_owned via StarForest ghost halo broadcast."""
        sub = self.ibm.sub
        v_full = np.zeros((sub.n_total, 4), dtype=np.float64)
        if self.n_owned:
            v_full[: self.n_owned] = np.asarray(v_own, dtype=np.float64).reshape(self.n_owned, 4)
        v_full = sub.sf_comm.bcast(v_full)
        out = self.J_OO @ np.asarray(v_own, dtype=np.float64).ravel()
        if self.n_ghost:
            out = out + self.J_OG @ v_full[self.n_owned :].ravel()
        return out

    def rmatvec(self, psi_own: np.ndarray) -> np.ndarray:
        """Exact discrete transpose (J^T psi)_owned via StarForest reverse reduce_add."""
        sub = self.ibm.sub
        psi = np.asarray(psi_own, dtype=np.float64).ravel()
        out_own = (self.J_OO_T @ psi).reshape(self.n_owned, 4)
        if self.n_ghost:
            ghost_bar = (self.J_OG_T @ psi).reshape(self.n_ghost, 4)
        else:
            ghost_bar = np.zeros((0, 4), dtype=np.float64)
        reduced = sub.sf_comm.reduce_add(ghost_bar, out_own)
        return reduced.ravel()

    def solve(
        self,
        rhs_own: np.ndarray,
        *,
        transpose: bool = False,
        rtol: float = 1e-10,
        maxiter: int = 400,
    ) -> np.ndarray:
        op = self.rmatvec if transpose else self.matvec
        pre = self._precond_t if transpose else self._precond
        x, rel, _ = distributed_cgs2_gmres(
            op,
            np.asarray(rhs_own, dtype=np.float64).ravel(),
            self.ibm.comm,
            precond=pre,
            restart=50,
            rtol=rtol,
            maxiter=maxiter,
        )
        if not np.isfinite(rel) or rel > max(1e-5, rtol * 1e3):
            raise RuntimeError(f"Distributed IBM GMRES failed (rel={rel:.3e})")
        return x


def _balance_residual_owned(dist_ibm: DistributedIBMACSolver, state: np.ndarray) -> np.ndarray:
    n_own = dist_ibm.sub.n_owned
    bal = dist_ibm._explicit_rhs_local(state).copy()
    if n_own:
        bal[:, 1:] -= (dist_ibm.local_volume[:n_own] * dist_ibm.local_sigma[:n_own])[:, None] * (
            state[:n_own, 1:] - dist_ibm.local_body_vel[:n_own]
        )
    return bal


def _step_residual_global(dist_ibm: DistributedIBMACSolver, state: np.ndarray) -> float:
    from mpi4py import MPI  # type: ignore

    n_own = dist_ibm.sub.n_owned
    s1 = dist_ibm._implicit_stage_owned(state, state)
    delta_own = s1[:n_own] - state[:n_own]
    loc_res = (
        float(
            max(np.max(np.abs(delta_own[:, 0])) / dist_ibm.c, np.max(np.abs(delta_own[:, 1:])))
            / dist_ibm.speed
        )
        if n_own
        else 0.0
    )
    return (
        float(dist_ibm.comm.allreduce(loc_res, op=MPI.MAX))
        if dist_ibm.size > 1
        else loc_res
    )


def distributed_ibm_steady_solve(
    dist_ibm: DistributedIBMACSolver,
    max_wall_sec: float | None = None,
    *,
    rtol: float = 1e-10,
    max_steps: int = 40,
) -> dict[str, Any]:
    """Damped Newton steady solver matching serial ibm_steady_solve."""
    start = perf_counter()
    dist_ibm.state = dist_ibm.sub.sf_comm.bcast(dist_ibm.state)
    tol = float(dist_ibm.cfg.get("tolerance", 1e-6))
    n_own = dist_ibm.sub.n_owned
    residual = np.inf
    for step in range(1, max_steps + 1):
        if max_wall_sec is not None and perf_counter() - start > max_wall_sec:
            raise BudgetExceededError("Distributed IBM steady solve exceeded time budget")
        residual = _step_residual_global(dist_ibm, dist_ibm.state)
        if residual < tol:
            return dict(converged=True, steps=step, residual=residual)
        bal_own = _balance_residual_owned(dist_ibm, dist_ibm.state)
        lin = DistributedIBMLinearization(dist_ibm)
        step_own = lin.solve(bal_own.ravel(), rtol=rtol).reshape(n_own, 4)
        base = dist_ibm.state.copy()
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            trial = base.copy()
            if n_own:
                trial[:n_own] -= alpha * step_own
            trial = dist_ibm.sub.sf_comm.bcast(trial)
            tres = _step_residual_global(dist_ibm, trial)
            if np.isfinite(tres) and tres < residual:
                dist_ibm.state = trial
                accepted = True
                break
        if not accepted:
            trial = base.copy()
            if n_own:
                trial[:n_own] -= 0.25 * step_own
            dist_ibm.state = dist_ibm.sub.sf_comm.bcast(trial)
    raise RuntimeError(f"Distributed IBM steady solve failed to converge (residual={residual:.3e})")


class DistributedIBMAdjoint:
    """MPI-parallel smooth SDF discrete adjoint for force functionals on DistributedIBMACSolver."""

    def __init__(self, dist_ibm: DistributedIBMACSolver, *, rtol: float = 1e-10) -> None:
        self.ibm = dist_ibm
        self.rtol = float(rtol)

    def surface_gradient(self, force_weights: np.ndarray | list[float]) -> dict[str, Any]:
        """Compute dJ/d(phi)_owned and globally reduced dJ/d(X_surf) for J = w . forces(U)."""
        w = np.asarray(force_weights, dtype=np.float64).reshape(3)
        ibm = self.ibm
        sub = ibm.sub
        n_own = sub.n_owned
        U = ibm.state
        lin = DistributedIBMLinearization(ibm)

        # Partial dJ / dU over full local storage [owned + ghost], reduced back to owned
        dJ_dU_full = np.zeros((sub.n_total, 4), dtype=np.float64)
        if n_own:
            dJ_dU_full[:n_own, 1:] += (
                ibm.rho * ibm.local_volume[:n_own] * ibm.local_sigma[:n_own]
            )[:, None] * w[None, :]

        if ibm.enable_wm and len(ibm.owned_band_l) and lin.wm_dv is not None:
            t_wm = -(w[None, :] * ibm.band_area[:, None])
            dJ_du_ref = mv(lin.wm_dv.transpose(0, 2, 1), t_wm)
            k_nn = ibm.band_ref_l.shape[1]
            for j in range(k_nn):
                np.add.at(
                    dJ_dU_full[:, 1:],
                    ibm.band_ref_l[:, j],
                    dJ_du_ref * ibm.band_ref_weights[:, j : j + 1],
                )

        dJ_dU_own = sub.sf_comm.reduce_add(dJ_dU_full[n_own:], dJ_dU_full[:n_own])
        psi_own = lin.solve(-dJ_dU_own.ravel(), transpose=True, rtol=self.rtol).reshape(n_own, 4)

        owned_g = sub.local_global_ids[:n_own]
        phi_own = ibm.mesh.sdf_data["phi"][owned_g]
        dchi_dphi = ibm.sdf.dindicator_dphi(phi_own, ibm.eps)
        dsigma_dphi = dchi_dphi / ibm.eta
        u_rel = U[:n_own, 1:] - ibm.local_body_vel[:n_own]
        dJ_dsigma = (ibm.rho * ibm.local_volume[:n_own]) * (u_rel @ w)
        dR_dsigma_dot_psi = -(ibm.local_volume[:n_own] * (u_rel * psi_own[:, 1:]).sum(1))
        dJ_dphi_own = (dJ_dsigma + dR_dsigma_dot_psi) * dsigma_dphi

        own_sdf_data = {
            k: ibm.mesh.sdf_data[k][owned_g] for k in ("normals", "tri_ids", "bary")
        }
        grad_nodes_loc = ibm.sdf.vjp_surface(dJ_dphi_own, own_sdf_data)
        grad_nodes = np.asarray(sub.sf_comm.allreduce_sum(grad_nodes_loc), dtype=np.float64)
        return {
            "dJ_dphi_owned": dJ_dphi_own,
            "grad_nodes": grad_nodes,
            "psi_owned": psi_own,
            "total_translation_grad": grad_nodes.sum(0),
        }
