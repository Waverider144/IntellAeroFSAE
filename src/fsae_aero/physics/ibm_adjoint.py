"""Steady Newton & smooth SDF discrete adjoint for force-source-term WM-IBM."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse

from ..budget import BudgetExceededError
from .ibm_ac_solver import IBMACSolver
from .steady_ac import mv, outer, wall_partials


class IBMLinearization:
    """Exact steady Jacobian for IBMACSolver (AC flux + farfield + Brinkman + WM-IBM)."""

    def __init__(self, ibm: IBMACSolver, *, linear_solver: str = "auto", direct_limit: int = 4096) -> None:
        mode = linear_solver
        if mode not in ("auto", "direct", "gmres", "bicgstab"):
            raise ValueError(f"unsupported linear_solver: {mode}")
        self.ibm = ibm
        m = ibm.mesh
        U = ibm.state
        c, D = ibm.c, ibm.dissipation
        i, j, f, area = m.faces
        n = np.eye(3)[f // 2] * (2 * (f % 2) - 1)[:, None]
        _, d, lm = ibm.metrics.T
        a, b = U[i], U[j]
        vel = 0.5 * (a[:, 1:] + b[:, 1:])
        jump = b[:, 1:] - a[:, 1:]
        speed = np.linalg.norm(jump, axis=1)
        un = (vel * n).sum(1) - 0.5 * D * (b[:, 0] - a[:, 0]) / c
        visc = (ibm.mu / ibm.rho + lm**2 * speed / d) / d
        coeff = 0.5 * D * np.abs(un) + visc
        adv = vel - 0.5 * D * np.sign(un)[:, None] * jump
        diffusion = coeff[:, None, None] * np.eye(3) + (
            lm**2 / d**2 / np.maximum(speed, 1e-30)
        )[:, None, None] * outer(jump, jump)

        blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for sign, col in ((1, i), (-1, j)):
            A = np.empty((len(i), 4, 4), dtype=float)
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
            A *= area[:, None, None]
            blocks.extend([(i, col, -A), (j, col, A)])

        farfield = bool(ibm.cfg.get("farfield", True))
        for face, (ids, areas) in enumerate(m.boundary):
            if not len(ids):
                continue
            k = face // 2
            s = 2 * (face % 2) - 1
            B = np.zeros((len(ids), 4, 4), dtype=float)
            if farfield and face != 4:
                normal = np.eye(3)[k] * s
                target = ibm.speed * normal[0]
                un_b = 0.5 * (s * U[ids, k + 1] + target + U[ids, 0] / c)
                out = un_b > 0
                v = np.where(out[:, None], U[ids, 1:], [ibm.speed, 0.0, 0.0])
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
                if len(ibm.ground):
                    v_g = U[ids, 1:] - [ibm.cfg.get("ground_speed", 0.0), 0.0, 0.0]
                    _, dv_g, _ = wall_partials(
                        ibm,
                        v_g,
                        np.broadcast_to([0.0, 0.0, -1.0], v_g.shape),
                        0.5 * m.dx[ids],
                    )
                    B[:, 1:, 1:] -= dv_g / ibm.rho
            blocks.append((ids, ids, -areas[:, None, None] * B))

        # Brinkman diagonal penalization Jacobian: d/dU [ -V * sigma * (U_vel - V_b) ]
        ids_all = np.arange(len(U))
        B_brink = np.zeros((len(U), 4, 4), dtype=float)
        B_brink[:, 1:, 1:] = -(m.volume * ibm.sigma)[:, None, None] * np.eye(3)
        blocks.append((ids_all, ids_all, B_brink))

        # WM-IBM off-wall reconstruction Jacobian wrt reference neighbor cells
        self.wm_dv = None
        if ibm.enable_wm and len(ibm.band_ids):
            u_ref = np.einsum(
                "bk,bkj->bj", ibm.band_ref_weights, U[ibm.band_ref_cells, 1:]
            )
            _, dv_wm, _ = wall_partials(
                ibm, u_ref, ibm.band_normals, ibm.band_h_wm
            )
            self.wm_dv = dv_wm
            k_nn = ibm.band_ref_cells.shape[1]
            row_rep = np.repeat(ibm.band_ids, k_nn)
            col_rep = ibm.band_ref_cells.ravel()
            scale_wm = (ibm.band_ref_weights * (ibm.band_area / ibm.rho)[:, None]).ravel()
            B_wm = np.zeros((len(row_rep), 4, 4), dtype=float)
            B_wm[:, 1:, 1:] = np.repeat(dv_wm, k_nn, axis=0) * scale_wm[:, None, None]
            blocks.append((row_rep, col_rep, B_wm))

        rows, cols, values = map(np.concatenate, zip(*blocks))
        r = 4 * rows[:, None, None] + np.arange(4)[:, None]
        col = 4 * cols[:, None, None] + np.arange(4)
        r, col = np.broadcast_arrays(r, col)
        J = sparse.coo_matrix(
            (values.ravel(), (r.ravel(), col.ravel())), shape=(U.size, U.size)
        ).tocsc()
        J.eliminate_zeros()
        self.J = J
        self.solver_mode = (
            ("direct" if len(U) <= direct_limit else "gmres")
            if mode == "auto"
            else mode
        )
        self.lu = None
        self._M = None
        self._MT = None
        if self.solver_mode == "direct":
            self.lu = sparse.linalg.splu(self.J)
        else:
            coo = self.J.tocoo()
            same = (coo.row // 4) == (coo.col // 4)
            diag_blocks = np.zeros((len(U), 4, 4), dtype=float)
            np.add.at(
                diag_blocks,
                (coo.row[same] // 4, coo.row[same] % 4, coo.col[same] % 4),
                coo.data[same],
            )
            inv_blocks = np.linalg.inv(diag_blocks)
            inv_blocks_t = inv_blocks.transpose(0, 2, 1)
            n_dof = U.size
            self._M = sparse.linalg.LinearOperator(
                (n_dof, n_dof),
                matvec=lambda x: np.einsum("nij,nj->ni", inv_blocks, x.reshape(-1, 4)).ravel(),
                dtype=float,
            )
            self._MT = sparse.linalg.LinearOperator(
                (n_dof, n_dof),
                matvec=lambda x: np.einsum("nij,nj->ni", inv_blocks_t, x.reshape(-1, 4)).ravel(),
                dtype=float,
            )

    def solve(
        self, rhs: np.ndarray, *, transpose: bool = False, rtol: float = 1e-10, maxiter: int = 400
    ) -> np.ndarray:
        b = np.asarray(rhs, dtype=float).ravel()
        norm_b = float(np.linalg.norm(b))
        if norm_b == 0.0:
            return np.zeros_like(b)
        if self.lu is not None:
            return self.lu.solve(b, trans="T" if transpose else "N")
        A = (self.J.T if transpose else self.J).tocsr()
        M = self._MT if transpose else self._M
        method = sparse.linalg.gmres if self.solver_mode == "gmres" else sparse.linalg.bicgstab
        kw = {"restart": 50} if self.solver_mode == "gmres" else {}
        x, _ = method(A, b, M=M, rtol=rtol, atol=0.0, maxiter=maxiter, **kw)
        rel = float(np.linalg.norm(A @ x - b) / norm_b)
        if not np.isfinite(rel) or rel > max(1e-5, rtol * 1e3):
            raise RuntimeError(f"IBM Krylov linear solve failed (rel={rel:.3e})")
        return x


def ibm_steady_solve(
    ibm: IBMACSolver,
    max_wall_sec: float | None = None,
    *,
    linear_solver: str = "auto",
) -> dict[str, Any]:
    """Damped Newton solver for IBMACSolver using volume-integrated steady balance."""
    start = perf_counter()
    tol = float(ibm.cfg.get("tolerance", 1e-6))
    for step in range(1, int(ibm.cfg.get("steps", 40)) + 1):
        if max_wall_sec is not None and perf_counter() - start > max_wall_sec:
            raise BudgetExceededError("IBM steady solve exceeded time budget")
        delta = ibm.increment(ibm.state)
        residual = float(
            max(np.max(np.abs(delta[:, 0])) / ibm.c, np.max(np.abs(delta[:, 1:])))
            / ibm.speed
        )
        if residual < tol:
            return dict(converged=True, steps=step, residual=residual)
        bal = ibm.balance_residual(ibm.state)
        lin = IBMLinearization(ibm, linear_solver=linear_solver)
        step_vec = lin.solve(bal).reshape(-1, 4)
        base = ibm.state.copy()
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            trial = base - alpha * step_vec
            td = ibm.increment(trial)
            tres = float(
                max(np.max(np.abs(td[:, 0])) / ibm.c, np.max(np.abs(td[:, 1:])))
                / ibm.speed
            )
            if np.isfinite(tres) and tres < residual:
                ibm.state = trial
                accepted = True
                break
        if not accepted:
            ibm.state = base - 0.25 * step_vec
    raise RuntimeError(f"IBM steady solve failed to converge (residual={residual:.3e})")


class IBMAdjoint:
    """Smooth differentiable SDF adjoint for force functionals (no topological jumps)."""

    def __init__(self, ibm: IBMACSolver, *, linear_solver: str = "auto") -> None:
        self.ibm = ibm
        self.linear_solver = linear_solver

    def surface_gradient(self, force_weights: np.ndarray | list[float]) -> dict[str, Any]:
        """Compute dJ/d(phi) and dJ/d(X_surf) for J = dot(force_weights, ibm.forces(U))."""
        w = np.asarray(force_weights, dtype=float).reshape(3)
        ibm = self.ibm
        m = ibm.mesh
        U = ibm.state
        lin = IBMLinearization(ibm, linear_solver=self.linear_solver)

        # Partial dJ / dU
        dJ_dU = np.zeros_like(U)
        dJ_dU[:, 1:] += (ibm.rho * m.volume * ibm.sigma)[:, None] * w[None, :]
        if ibm.enable_wm and len(ibm.band_ids) and lin.wm_dv is not None:
            # Force WM contribution = -sum(shear * band_area) -> d(-shear_w)/dU_ref = -sum_k dv^T * w * area
            t_wm = -(w[None, :] * ibm.band_area[:, None])
            dJ_du_ref = mv(lin.wm_dv.transpose(0, 2, 1), t_wm)
            k_nn = ibm.band_ref_cells.shape[1]
            for j in range(k_nn):
                np.add.at(
                    dJ_dU[:, 1:],
                    ibm.band_ref_cells[:, j],
                    dJ_du_ref * ibm.band_ref_weights[:, j : j + 1],
                )

        # R_bal(U, phi) = 0 -> psi solves J_IBM^T psi = -(dJ/dU)^T
        psi = lin.solve(-dJ_dU, transpose=True).reshape(-1, 4)

        # Direct + adjoint sensitivity wrt Brinkman penalization rate sigma_i(phi)
        phi = m.sdf_data["phi"]
        dchi_dphi = ibm.sdf.dindicator_dphi(phi, ibm.eps)
        dsigma_dphi = dchi_dphi / ibm.eta
        u_rel = U[:, 1:] - ibm.body_velocity
        dJ_dsigma = (ibm.rho * m.volume) * (u_rel @ w)
        dR_dsigma_dot_psi = -(m.volume * (u_rel * psi[:, 1:]).sum(1))
        dJ_dphi = (dJ_dsigma + dR_dsigma_dot_psi) * dsigma_dphi

        grad_nodes = ibm.sdf.vjp_surface(dJ_dphi, m.sdf_data)
        return {
            "dJ_dphi": dJ_dphi,
            "grad_nodes": grad_nodes,
            "psi": psi,
            "total_translation_grad": grad_nodes.sum(0),
        }
