"""Sparse Newton and transposed Newton operators for the moving-ground wing."""

from __future__ import annotations

from time import perf_counter
from typing import Any
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from ..budget import BudgetExceededError
from . import kernels


def outer(a, b):
    return a[:, :, None] * b[:, None, :]


def mv(matrix, v):
    return np.einsum("nij,nj->ni", matrix, v)


def wall_partials(
    ac: Any, velocity: np.ndarray, n: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Implicit derivative of Re = u+ y+, including tangential projection."""
    nu = ac.mu / ac.rho
    shear = kernels.offwall_wall_model(
        velocity, n, d, ac.rho, ac.mu, law=ac.law, **ac.opts
    )
    un = (velocity * n).sum(1)
    slip = velocity - un[:, None] * n
    speed = np.maximum(np.linalg.norm(slip, axis=1), 1e-25)
    yp = shear[:, 3]
    ut = yp * nu / d
    up = speed / np.maximum(ut, 1e-25)
    k = 0.41
    if ac.law == "spalding":
        z = k * up
        dy = 1 + np.exp(-5.2 * k) * k * (np.expm1(z) - z - 0.5 * z * z)
        slope = dy / (yp + up * dy)
    else:
        g = np.exp(-yp / 3)
        du = 1 / (1 + k * yp) + 7.8 * (np.exp(-yp / 11) - g + yp * g / 3) / 11
        slope = 1 / (up + yp * du)
    unit = slip / speed[:, None]
    tangent = ut**2 / speed
    I = np.eye(3)
    ds = -ac.rho * (
        tangent[:, None, None] * I
        + (2 * ut * slope - tangent)[:, None, None] * outer(unit, unit)
    )
    ds[ut == 0] = -ac.mu / d[ut == 0, None, None] * I
    return (
        shear[:, :3],
        ds @ (I - outer(n, n)),
        -ds @ (un[:, None, None] * I + outer(n, velocity)),
    )


class Linearization:
    """Exact first-order AC flux, mixing length, off-wall and Delta-SRD blocks.

    With integrated imbalance F, the step is P F. At equilibrium dP F
    vanishes. Keep P in the state solve and return P.T psi to the metric
    pullback. The graph and discrete donor choices are locally constant.
    """

    def __init__(
        self,
        ac: Any,
        *,
        linear_solver: str | None = None,
        direct_limit: int = 4096,
    ) -> None:
        if (
            not ac.cfg.get("farfield")
            or ac.boxes
            or ac.cfg.get("fourth")
            or ac.cfg.get("dp_ds") is not None
            or ac.wheel_velocity.any()
        ):
            raise ValueError("steady linearization requires the wing farfield model")
        mode = linear_solver or ac.cfg.get("linear_solver", "auto")
        if mode not in ("auto", "direct", "gmres", "bicgstab"):
            raise ValueError(f"unsupported linear_solver: {mode}")
        self.ac = ac
        m = ac.mesh
        U = ac.state
        c, D = ac.c, ac.dissipation
        i, j, f, area = m.faces
        n = np.eye(3)[f // 2] * (2 * (f % 2) - 1)[:, None]
        _, d, lm = ac.metrics.T
        a, b = U[i], U[j]
        vel = 0.5 * (a[:, 1:] + b[:, 1:])
        jump = b[:, 1:] - a[:, 1:]
        speed = np.linalg.norm(jump, axis=1)
        un = (vel * n).sum(1) - 0.5 * D * (b[:, 0] - a[:, 0]) / c
        p = 0.5 * (a[:, 0] + b[:, 0] - D * c * (jump * n).sum(1))
        visc = (ac.mu / ac.rho + lm**2 * speed / d) / d
        coeff = 0.5 * D * abs(un) + visc
        self.flux = np.column_stack(
            (un * c * c, un[:, None] * vel - coeff[:, None] * jump + p[:, None] * n)
        )
        self.dlm = -2 * (area * lm * speed / d**2)[:, None] * jump
        adv = vel - 0.5 * D * np.sign(un)[:, None] * jump
        diffusion = coeff[:, None, None] * np.eye(3) + (
            lm**2 / d**2 / np.maximum(speed, 1e-30)
        )[:, None, None] * outer(jump, jump)
        blocks = []
        for sign, col in [(1, i), (-1, j)]:
            A = np.empty((len(i), 4, 4))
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
        for face, (ids, areas) in enumerate(ac.boundary):
            k = face // 2
            s = 2 * (face % 2) - 1
            B = np.zeros((len(ids), 4, 4))
            if face == 4:
                B[:, k + 1, 0] = s
                v = U[ids, 1:] - [ac.cfg.get("ground_speed", 0), 0, 0]
                _, dv, _ = wall_partials(
                    ac, v, np.broadcast_to([0.0, 0.0, -1.0], v.shape), 0.5 * m.dx[ids]
                )
                B[:, 1:, 1:] -= dv / ac.rho
            else:
                normal = np.eye(3)[k] * s
                target = ac.speed * normal[0]
                un = 0.5 * (s * U[ids, k + 1] + target + U[ids, 0] / c)
                out = un > 0
                v = np.where(out[:, None], U[ids, 1:], [ac.speed, 0, 0])
                v[:, k] = 2 * un * s
                B[:, 0, 0] = 0.5 * c
                B[:, 0, k + 1] = 0.5 * s * c * c
                B[:, 1:, 0] = 0.5 * (v / c + normal)
                B[:, 1:, 1:] = (out * un)[:, None, None] * (
                    np.eye(3) - np.outer(normal, normal)
                )
                B[:, 1:, k + 1] += 0.5 * s * (v + c * normal)
            blocks.append((ids, ids, -areas[:, None, None] * B))
        w = m.facet_cell
        self.shear, self.dv, self.dn = wall_partials(
            ac, U[ac.sampler, 1:], m.facet_normal, m.facet_distance
        )
        B = np.zeros((len(w), 4, 4))
        B[:, 1:, 1:] = self.dv * (m.facet_area / ac.rho)[:, None, None]
        blocks.append((w, ac.sampler, B))
        B = np.zeros((len(U), 4, 4))
        B[:, 1:, 0] = -m.A_wall[:, None] * m.n_wall
        B[m.alpha == 0] = np.eye(4)
        ids = np.arange(len(U))
        blocks.append((ids, ids, B))
        rows, cols, values = map(np.concatenate, zip(*blocks))
        r = 4 * rows[:, None, None] + np.arange(4)[:, None]
        col = 4 * cols[:, None, None] + np.arange(4)
        r, col = np.broadcast_arrays(r, col)
        J = sparse.coo_matrix(
            (values.ravel(), (r.ravel(), col.ravel())), shape=(U.size, U.size)
        ).tocsr()
        J.eliminate_zeros()
        g = m.graph
        L = g.M @ sparse.diags(1 / g.N)
        self.P = L.T @ sparse.diags(ac.dt / np.where(g.V_hat > 0, g.V_hat, ac.dt)) @ L
        self.J = sparse.kron(self.P, sparse.eye(4), format="csc") @ J
        self.solver_mode = (
            ("direct" if len(U) <= direct_limit else "gmres")
            if mode == "auto"
            else mode
        )
        self.lu = None
        self._M = None
        self._MT = None
        if self.solver_mode == "direct":
            self.lu = sparse.linalg.splu(self.J.tocsc())
        else:
            coo = self.J.tocoo()
            same_cell = (coo.row // 4) == (coo.col // 4)
            n_cells = len(U)
            diag_blocks = np.zeros((n_cells, 4, 4), dtype=float)
            np.add.at(
                diag_blocks,
                (coo.row[same_cell] // 4, coo.row[same_cell] % 4, coo.col[same_cell] % 4),
                coo.data[same_cell],
            )
            dets = np.linalg.det(diag_blocks)
            bad = ~np.isfinite(dets) | (np.abs(dets) < 1e-24)
            if np.any(bad):
                diag_blocks[bad] += 1e-12 * np.eye(4)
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
                matvec=lambda x: np.einsum("nji,nj->ni", inv_blocks, x.reshape(-1, 4)).ravel(),
                dtype=float,
            )

    def solve(
        self,
        rhs: np.ndarray,
        *,
        transpose: bool = False,
        rtol: float = 1e-10,
        maxiter: int = 400,
    ) -> np.ndarray:
        """Solve J x = rhs (or J^T x = rhs) using direct LU or preconditioned Krylov."""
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
        x, _info = method(A, b, M=M, rtol=rtol, atol=0.0, maxiter=maxiter, **kw)
        rel = float(np.linalg.norm(A @ x - b) / norm_b)
        tol_ok = max(1e-5, rtol * 1e3)
        if not np.isfinite(rel) or rel > tol_ok:
            if len(b) <= 60_000:
                ilu = sparse.linalg.spilu(A.tocsc(), drop_tol=1e-3, fill_factor=10)
                M_ilu = sparse.linalg.LinearOperator(A.shape, matvec=ilu.solve, dtype=float)
                x, _ = method(A, b, M=M_ilu, rtol=rtol, atol=0.0, maxiter=maxiter, **kw)
                rel = float(np.linalg.norm(A @ x - b) / norm_b)
            if not np.isfinite(rel) or rel > tol_ok:
                raise RuntimeError(f"Krylov linear solve failed (rel={rel:.3e})")
        return x

    def transpose(self, rhs: np.ndarray) -> np.ndarray:
        return self.P.T @ self.solve(rhs, transpose=True).reshape(-1, 4)

    def geometry(
        self, psi: np.ndarray, force_bar: np.ndarray, center_bar: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Pull back integrated imbalance and the individual facet forces."""
        ac = self.ac
        m = ac.mesh
        U = ac.state
        i, j, f, _ = m.faces
        diff = psi[j] - psi[i]
        beta = -U[:, 0, None] * psi[:, 1:] * (m.dx**2)[:, None]
        beta = np.stack([beta, -beta], axis=2).reshape(-1, 6)
        np.add.at(beta, (i, f), (diff * self.flux).sum(1) * m.dx[i] ** 2)
        dl = 0.5 * (diff[:, 1:] * self.dlm).sum(1)
        dl = np.bincount(i, dl, len(U)) + np.bincount(j, dl, len(U))
        d, l = cKDTree(m.facet_center).query(m.x_c)
        active = (d < m.x_c[:, 2]) & (d > 0)
        dl *= 0.41 * (
            0.41 * np.minimum(d, m.x_c[:, 2]) < ac.cfg.get("mixing_length", 0.01)
        )
        xc = (m.x_c - m.facet_center[l]) * (dl / np.maximum(d, 1e-30))[:, None]
        xc[~active] = 0
        np.add.at(center_bar, l, -xc)
        xc[~active, 2] = dl[~active]
        w = m.facet_cell
        q = ac.rho * U[w, 0, None]
        shear_bar = psi[w, 1:] / ac.rho - force_bar
        area = (force_bar * q * m.facet_normal + shear_bar * self.shear).sum(1)
        normal = (
            force_bar * q + mv(self.dn.transpose(0, 2, 1), shear_bar)
        ) * m.facet_area[:, None]
        return dict(
            beta=beta,
            x_c=xc,
            facet_area=area,
            facet_normal=normal,
            facet_center=center_bar,
        )

    def load_state(self, force_bar: np.ndarray) -> np.ndarray:
        ac = self.ac
        m = ac.mesh
        b = np.zeros_like(ac.state)
        t = force_bar * m.facet_area[:, None]
        np.add.at(b[:, 0], m.facet_cell, ac.rho * (t * m.facet_normal).sum(1))
        np.add.at(b[:, 1:], ac.sampler, -mv(self.dv.transpose(0, 2, 1), t))
        return b


def steady_solve(
    ac: Any,
    max_wall_sec: float | None,
    *,
    linear_solver: str | None = None,
) -> dict[str, Any]:
    start = perf_counter()
    for step in range(1, ac.cfg["steps"] + 1):
        if max_wall_sec is not None and perf_counter() - start > max_wall_sec:
            raise BudgetExceededError("steady solve exceeded time budget")
        delta = ac.increment(ac.state)
        residual = float(np.max(abs(delta) / [ac.c, 1, 1, 1]) / ac.speed)
        if residual < ac.cfg["tolerance"]:
            return dict(converged=True, steps=step, residual=residual)
        lin = Linearization(ac, linear_solver=linear_solver)
        step_vec = lin.solve(delta).reshape(-1, 4)
        base_state = ac.state.copy()
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            trial = base_state - alpha * step_vec
            trial_delta = ac.increment(trial)
            trial_res = float(np.max(abs(trial_delta) / [ac.c, 1, 1, 1]) / ac.speed)
            if np.isfinite(trial_res) and trial_res < residual:
                ac.state = trial
                accepted = True
                break
        if not accepted:
            ac.state = base_state - 0.25 * step_vec
    raise RuntimeError(f"steady AC Newton failed at residual {residual:g}")
