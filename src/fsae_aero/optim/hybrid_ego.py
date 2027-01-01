"""Hybrid Adjoint-Screened Variable Reduction & Constrained Matérn-5/2 Kriging EGO."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class ScreeningReport:
    """Result from single-shot adjoint sensitivity variable ranking and pruning."""

    active_indices: list[int]
    pruned_indices: list[int]
    relative_importances: list[float]
    cumulative_captured: float


class AdjointVariableScreener:
    """Prune low-impact parameters using one baseline adjoint sensitivity vector."""

    def __init__(
        self,
        *,
        min_rel_contribution: float = 0.01,
        max_active: int | None = None,
    ) -> None:
        if not 0.0 <= float(min_rel_contribution) < 1.0:
            raise ValueError("min_rel_contribution must lie in [0, 1)")
        self.min_rel_contribution = float(min_rel_contribution)
        self.max_active = None if max_active is None else max(1, int(max_active))

    def screen(
        self,
        grad: np.ndarray,
        bounds: Sequence[tuple[float, float]] | np.ndarray,
    ) -> ScreeningReport:
        """Rank design variables by ``|grad_i * (ub_i - lb_i)|`` and prune negligible modes."""
        g = np.asarray(grad, dtype=np.float64).ravel()
        b = np.asarray(bounds, dtype=np.float64).reshape(len(g), 2)
        spans = np.maximum(b[:, 1] - b[:, 0], 0.0)
        raw = np.abs(g) * spans
        tot = float(np.sum(raw))
        if tot <= 1e-30:
            rel = np.full(len(g), 1.0 / max(len(g), 1), dtype=np.float64)
            active = list(range(len(g) if self.max_active is None else min(len(g), self.max_active)))
            pruned = [i for i in range(len(g)) if i not in set(active)]
            return ScreeningReport(active, pruned, rel.tolist(), float(sum(rel[i] for i in active)))

        rel = raw / tot
        order = np.argsort(-rel, kind="stable")
        active = [int(i) for i in order if float(rel[i]) >= self.min_rel_contribution]
        if not active:
            active = [int(order[0])]
        if self.max_active is not None and len(active) > self.max_active:
            active = active[: self.max_active]
        act_set = set(active)
        pruned = [int(i) for i in range(len(g)) if i not in act_set]
        captured = float(sum(rel[i] for i in active))
        return ScreeningReport(
            active_indices=sorted(active),
            pruned_indices=pruned,
            relative_importances=rel.round(8).tolist(),
            cumulative_captured=captured,
        )


class _Matern52GP:
    """Scale-invariant ARD Matérn-5/2 Gaussian Process regressor with MLE fitting."""

    def __init__(self, bounds: np.ndarray, *, nugget: float = 1e-6) -> None:
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.lb = self.bounds[:, 0]
        self.span = np.maximum(self.bounds[:, 1] - self.lb, 1e-12)
        self.dim = int(self.bounds.shape[0])
        self.nugget = float(nugget)
        self.sf2 = 1.0
        self.ls = np.ones(self.dim, dtype=np.float64)
        self.mu = 0.0
        self.std = 1.0
        self.X_norm = np.empty((0, self.dim), dtype=np.float64)
        self.alpha = np.empty(0, dtype=np.float64)
        self.cho: tuple[np.ndarray, bool] | None = None

    def _norm(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(X) - self.lb[None, :]) / self.span[None, :]

    @staticmethod
    def _kernel(Xn1: np.ndarray, Xn2: np.ndarray, sf2: float, ls: np.ndarray) -> np.ndarray:
        diff = (Xn1[:, None, :] - Xn2[None, :, :]) / ls[None, None, :]
        r2 = np.sum(diff * diff, axis=2)
        r = np.sqrt(np.maximum(r2, 1e-18))
        s5r = math.sqrt(5.0) * r
        return sf2 * (1.0 + s5r + (5.0 / 3.0) * r2) * np.exp(-s5r)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        Xn = self._norm(X)
        yv = np.asarray(y, dtype=np.float64).ravel()
        self.X_norm = Xn
        self.mu = float(np.mean(yv))
        self.std = max(float(np.std(yv)), 1e-9)
        yz = (yv - self.mu) / self.std
        n = len(yz)

        def _neg_mll(theta: np.ndarray) -> float:
            sf2 = math.exp(2.0 * float(theta[0]))
            ls = np.exp(theta[1:])
            K = self._kernel(Xn, Xn, sf2, ls) + (self.nugget + 1e-8) * np.eye(n)
            try:
                c = cho_factor(K, lower=True, check_finite=False)
                alpha = cho_solve(c, yz, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12
            log_det = 2.0 * float(np.sum(np.log(np.maximum(np.diag(c[0]), 1e-30))))
            return 0.5 * float(np.dot(yz, alpha)) + 0.5 * log_det

        theta0 = np.zeros(1 + self.dim, dtype=np.float64)
        hp_bounds = [(-3.0, 3.0)] + [(-2.5, 2.5)] * self.dim
        res = minimize(_neg_mll, theta0, method="L-BFGS-B", bounds=hp_bounds, options={"maxiter": 40})
        self.sf2 = math.exp(2.0 * float(res.x[0]))
        self.ls = np.exp(res.x[1:])
        K = self._kernel(Xn, Xn, self.sf2, self.ls) + (self.nugget + 1e-8) * np.eye(n)
        self.cho = cho_factor(K, lower=True, check_finite=False)
        self.alpha = cho_solve(self.cho, yz, check_finite=False)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xn = self._norm(X)
        Ks = self._kernel(Xn, self.X_norm, self.sf2, self.ls)
        mean_z = Ks @ self.alpha
        assert self.cho is not None
        v = cho_solve(self.cho, Ks.T, check_finite=False)
        var_z = np.maximum(self.sf2 - np.sum(Ks * v.T, axis=1), 1e-16)
        return self.mu + self.std * mean_z, self.std * np.sqrt(var_z)


@dataclass
class EGOResult:
    """Constrained EGO optimization summary."""

    best_x: np.ndarray
    best_f: float
    feasible: bool
    n_evals: int
    best_constraints: dict[str, float]
    history: list[dict[str, Any]]


class ConstrainedKrigingEGO:
    """Constrained Efficient Global Optimization via ARD Matérn-5/2 GP & Feasibility-Weighted EI."""

    def __init__(
        self,
        bounds: Sequence[tuple[float, float]] | np.ndarray,
        *,
        n_init: int | None = None,
        nugget: float = 1e-6,
        jitter: float = 0.0,
        seed: int = 42,
    ) -> None:
        b = np.asarray(bounds, dtype=np.float64)
        if b.ndim != 2 or b.shape[1] != 2 or len(b) == 0:
            raise ValueError("bounds must have shape (D, 2)")
        if np.any(b[:, 1] <= b[:, 0]):
            raise ValueError("Each bound requires upper > lower")
        self.bounds = b
        self.dim = int(b.shape[0])
        self.n_init = n_init
        self.nugget = float(nugget)
        self.jitter = float(jitter)
        self.rng = np.random.default_rng(int(seed))

    def _latin_hypercube(self, n: int) -> np.ndarray:
        pts = np.empty((n, self.dim), dtype=np.float64)
        for d in range(self.dim):
            perm = self.rng.permutation(n)
            u = (perm + self.rng.uniform(0.0, 1.0, size=n)) / float(n)
            pts[:, d] = self.bounds[d, 0] + u * (self.bounds[d, 1] - self.bounds[d, 0])
        return pts

    @staticmethod
    def _unpack_eval(raw: Any) -> tuple[float, dict[str, float]]:
        if isinstance(raw, tuple) and len(raw) == 2:
            f_val = float(raw[0]["objective"] if isinstance(raw[0], Mapping) else raw[0])
            c_map = {str(k): float(v) for k, v in dict(raw[1]).items()}
            return f_val, c_map
        if isinstance(raw, Mapping):
            f_val = float(raw["objective"])
            c_raw = raw.get("constraints", raw.get("margins", {}))
            return f_val, {str(k): float(v) for k, v in dict(c_raw).items()}
        return float(raw), {}

    def optimize(
        self,
        eval_fn: Callable[[np.ndarray], Any],
        *,
        max_evals: int = 20,
        x0: np.ndarray | None = None,
    ) -> EGOResult:
        """Run initial LHS DoE + EIC sequential infill up to ``max_evals``."""
        budget = max(4, int(max_evals))
        n0 = (
            min(max(4, int(self.n_init)), max(budget - 1, 2))
            if self.n_init is not None
            else min(max(6, 2 * self.dim), max(budget - 1, 2))
        )
        X_init = self._latin_hypercube(n0)
        if x0 is not None:
            X_init[0] = np.clip(np.asarray(x0, dtype=np.float64), self.bounds[:, 0], self.bounds[:, 1])

        X_obs: list[np.ndarray] = []
        y_obs: list[float] = []
        c_obs: list[dict[str, float]] = []
        history: list[dict[str, Any]] = []

        def _record_eval(x_pt: np.ndarray) -> None:
            f_val, c_map = self._unpack_eval(eval_fn(x_pt))
            feas = (not c_map) or all(v >= 0.0 for v in c_map.values())
            X_obs.append(x_pt.copy())
            y_obs.append(f_val)
            c_obs.append(c_map)
            history.append({"x": x_pt.tolist(), "objective": f_val, "constraints": c_map, "feasible": feas})

        for row in X_init:
            _record_eval(row)

        c_names = sorted(c_obs[0].keys()) if c_obs and c_obs[0] else []
        n_cand = max(512, 128 * self.dim)

        while len(X_obs) < budget:
            X_mat = np.vstack(X_obs)
            y_arr = np.asarray(y_obs, dtype=np.float64)
            gp_obj = _Matern52GP(self.bounds, nugget=self.nugget)
            gp_obj.fit(X_mat, y_arr)

            gp_cons: dict[str, _Matern52GP] = {}
            for cname in c_names:
                gp_c = _Matern52GP(self.bounds, nugget=self.nugget)
                gp_c.fit(X_mat, np.asarray([c[cname] for c in c_obs], dtype=np.float64))
                gp_cons[cname] = gp_c

            feas_idx = [i for i, c in enumerate(c_obs) if (not c) or all(v >= 0.0 for v in c.values())]
            has_feas = len(feas_idx) > 0
            f_best = min(y_arr[i] for i in feas_idx) if has_feas else float(np.min(y_arr))

            # Candidate cloud + local best around observed incumbent
            C_lhs = self._latin_hypercube(n_cand)
            if feas_idx:
                best_i = min(feas_idx, key=lambda i: y_obs[i])
            else:
                best_i = int(np.argmin(y_arr))
            span = self.bounds[:, 1] - self.bounds[:, 0]
            C_loc = np.clip(
                X_mat[best_i][None, :] + 0.15 * span[None, :] * self.rng.standard_normal((n_cand // 4, self.dim)),
                self.bounds[:, 0],
                self.bounds[:, 1],
            )
            C = np.vstack([C_lhs, C_loc])

            def _eic_batch(pts: np.ndarray) -> np.ndarray:
                mu, s = gp_obj.predict(pts)
                pf = np.ones(len(pts), dtype=np.float64)
                for gp_c in gp_cons.values():
                    mc, sc = gp_c.predict(pts)
                    # Feasible iff margin >= 0
                    pf *= ndtr(mc / np.maximum(sc, 1e-12))
                if not has_feas and gp_cons:
                    return pf
                imp = f_best - mu - self.jitter
                z = imp / np.maximum(s, 1e-12)
                ei = np.where(s > 1e-12, imp * ndtr(z) + s * _norm_pdf(z), 0.0)
                return np.maximum(ei, 0.0) * pf

            acq = _eic_batch(C)
            top_seeds = C[np.argsort(-acq)[:4]]
            best_x_cand = C[int(np.argmax(acq))]
            best_acq = float(np.max(acq))
            # Local multi-start polish on EIC
            for seed_pt in top_seeds:
                res_loc = minimize(
                    lambda xx: -float(_eic_batch(xx[None, :])[0]),
                    seed_pt,
                    method="L-BFGS-B",
                    bounds=self.bounds.tolist(),
                    options={"maxiter": 25},
                )
                val_loc = -float(res_loc.fun)
                if val_loc > best_acq:
                    best_acq = val_loc
                    best_x_cand = res_loc.x

            # Avoid duplicate sampling
            if float(np.min(np.linalg.norm((X_mat - best_x_cand[None, :]) / span[None, :], axis=1))) < 1e-6:
                best_x_cand = C[int(self.rng.integers(0, len(C)))]
            _record_eval(np.asarray(best_x_cand, dtype=np.float64))

        feas_idx = [i for i, c in enumerate(c_obs) if (not c) or all(v >= 0.0 for v in c.values())]
        if feas_idx:
            best_i = min(feas_idx, key=lambda i: y_obs[i])
            feasible = True
        else:
            # Least infeasible fallback
            best_i = max(range(len(y_obs)), key=lambda i: min(c_obs[i].values()) if c_obs[i] else 0.0)
            feasible = False
        return EGOResult(
            best_x=X_obs[best_i],
            best_f=float(y_obs[best_i]),
            feasible=feasible,
            n_evals=len(X_obs),
            best_constraints=c_obs[best_i],
            history=history,
        )
