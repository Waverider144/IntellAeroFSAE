"""Phase T3: Matrix-free Weight-Adjusted FR (WAFR/WADG) operator & exact analytical VJP."""

from __future__ import annotations

import ctypes as ct
import math
import numpy as np

from .. import compat


def curved_brinkman_weights(
    J_q: np.ndarray,
    sigma_q: np.ndarray | float = 0.0,
    dt: float = 0.0,
) -> np.ndarray:
    """Compute positive WAFR weights ``w_q = J_q * (1 + dt * sigma_q)`` at quadrature points."""
    j = np.asarray(J_q, dtype=np.float64)
    if not np.all(np.isfinite(j)) or np.any(j <= 0.0):
        raise ValueError("Jacobian determinant J_q must be finite and strictly positive")
    sig = np.asarray(sigma_q, dtype=np.float64)
    if not np.all(np.isfinite(sig)) or np.any(sig < 0.0):
        raise ValueError("Brinkman penalty sigma_q must be finite and non-negative")
    dt_val = float(dt)
    if not (math.isfinite(dt_val) and dt_val >= 0.0):
        raise ValueError(f"dt must be finite and non-negative, got {dt!r}")
    w_q = j * (1.0 + dt_val * sig)
    if not np.all(np.isfinite(w_q)) or np.any(w_q <= 0.0):
        raise ValueError("WAFR weights must be finite and strictly positive")
    return w_q


def _contract_3d(M: np.ndarray, arr: np.ndarray, *, transpose: bool = False) -> np.ndarray:
    T = M.T if transpose else M
    return np.einsum("ai,bj,ck,eijk->eabc", T, T, T, arr)


class WAFRMassOperator:
    """Matrix-free 3D Weight-Adjusted FR mass inverse ``M_w^{-1} ~= P_q diag(1/w_q) V_q M_ref^{-1}``.

    Implements Chan, Hewett & Warburton (SISC 2017a/b) & Cicchino & Nadarajah (JCP 2025)
    with ``O((p+1)^3)`` per-element storage (`1/w_q`) instead of dense ``O((p+1)^6)`` inverses,
    plus an exact factorization-free analytical VJP wrt ``(r, w_q)``.
    """

    def __init__(
        self,
        order: int,
        *,
        node_type: str = "gauss",
        vcjh_scheme: str = "dg",
    ) -> None:
        self.order = int(order)
        if self.order < 1:
            raise ValueError(f"WAFRMassOperator requires order >= 1, got {self.order}")
        self.node_type = "gauss" if str(node_type).strip().lower() in ("gl", "gauss", "gauss_legendre") else "lobatto"
        self.vcjh_scheme = str(vcjh_scheme).strip().lower()
        self.m = self.order + 1

        line = compat.build_line_operators(self.order, node_type=self.node_type)
        self.nodes_1d = np.asarray(line.nodes, dtype=np.float64)
        self.w_1d = np.asarray(line.weights, dtype=np.float64)
        M_1d = np.asarray(line.M, dtype=np.float64)

        # Optionally include ESFR filter K_1d for c_+ energy-stable FR mass operator
        c_val = 0.0
        if self.vcjh_scheme not in ("dg", ""):
            spec = compat.make_vcjh_spec(self.order, node_type=self.node_type, preset=self.vcjh_scheme)
            c_val = float(spec.c)
        if c_val != 0.0:
            V = np.asarray(line.V, dtype=np.float64)
            # Highest-order orthogonal Legendre derivative contribution (Vincent 2011 c parameter)
            p = self.order
            dphi_top = np.asarray(line.D @ V[:, -1], dtype=np.float64)
            k_norm = math_factorial_ratio(p)
            K_1d = float(c_val) * k_norm * np.outer(dphi_top, dphi_top)
            M_eff = M_1d + K_1d
        else:
            M_eff = M_1d

        self.M_1d = M_eff
        self.Minv_1d = np.linalg.inv(M_eff)
        # Quadrature nodes = m Gauss-Legendre points exact to degree 2p+1
        q_line = compat.build_line_operators(self.order, node_type="gauss")
        self.q_nodes_1d = np.asarray(q_line.nodes, dtype=np.float64)
        self.q_w_1d = np.asarray(q_line.weights, dtype=np.float64)
        self.V_1d = np.asarray(line.interpolate(self.q_nodes_1d), dtype=np.float64)
        self.P_1d = self.Minv_1d @ self.V_1d.T @ np.diag(self.q_w_1d)

    def _check_shapes(self, r: np.ndarray, inv_w_q: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        r_arr = np.asarray(r, dtype=np.float64)
        iw_arr = np.asarray(inv_w_q, dtype=np.float64)
        m = self.m
        was_single = r_arr.ndim == 3
        if was_single:
            r_arr = r_arr[None, ...]
            iw_arr = iw_arr[None, ...] if iw_arr.ndim == 3 else iw_arr
        if r_arr.ndim != 4 or r_arr.shape[1:] != (m, m, m):
            raise ValueError(f"Expected r shape (n_elem, {m}, {m}, {m}), got {r_arr.shape}")
        if iw_arr.shape != r_arr.shape:
            raise ValueError(f"Expected inv_w_q shape {r_arr.shape}, got {iw_arr.shape}")
        if not np.all(np.isfinite(r_arr)):
            raise ValueError("r must contain only finite values")
        if not np.all(np.isfinite(iw_arr)) or np.any(iw_arr <= 0.0):
            raise ValueError("inv_w_q must contain finite strictly positive inverse weights")
        return r_arr, iw_arr, was_single

    def apply(
        self,
        r: np.ndarray,
        inv_w_q: np.ndarray,
        *,
        backend: str = "cpu",
    ) -> np.ndarray:
        """Apply ``y = M_w^{-1} r = P_q diag(1/w_q) V_q M^{-1} r`` without storing dense matrices."""
        r_arr, iw_arr, was_single = self._check_shapes(r, inv_w_q)
        if str(backend).lower() == "cuda":
            from .octree_fr_cuda import _configure_ext, validate_gpu_orders

            validate_gpu_orders(np.array([self.order], dtype=np.int32))
            ext = compat.extension()
            if not (ext.fsae_cuda_enabled() and ext.fsae_octree_fr_cuda_available()):
                raise RuntimeError("WAFR CUDA backend requested, but octree FR CUDA extension is not built")
            lib = _configure_ext(ext)
            n_elem = r_arr.shape[0]
            P32 = np.ascontiguousarray(self.P_1d, dtype=np.float32)
            V32 = np.ascontiguousarray(self.V_1d, dtype=np.float32)
            Minv32 = np.ascontiguousarray(self.Minv_1d, dtype=np.float32)
            iw32 = np.ascontiguousarray(iw_arr, dtype=np.float32)
            r32 = np.ascontiguousarray(r_arr, dtype=np.float32)
            y32 = np.empty_like(r32)
            p_f = lambda a: a.ctypes.data_as(ct.POINTER(ct.c_float))
            rc = lib.fsae_wafr_apply_f32(
                int(n_elem), int(self.order), p_f(P32), p_f(V32), p_f(Minv32), p_f(iw32), p_f(r32), p_f(y32)
            )
            if rc != 0:
                raise RuntimeError(f"fsae_wafr_apply_f32 failed with code {rc}")
            out = y32.astype(np.float64)
            return out[0] if was_single else out

        tmp = _contract_3d(self.Minv_1d, r_arr)
        a = _contract_3d(self.V_1d, tmp)
        qa = iw_arr * a
        out = _contract_3d(self.P_1d, qa)
        return out[0] if was_single else out

    def vjp(
        self,
        r: np.ndarray,
        inv_w_q: np.ndarray,
        y_bar: np.ndarray,
        *,
        backend: str = "cpu",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact factorization-free reverse-mode VJP returning ``(r_bar, w_bar)`` wrt ``w_q``."""
        r_arr, iw_arr, was_single = self._check_shapes(r, inv_w_q)
        yb_arr = np.asarray(y_bar, dtype=np.float64)
        if was_single and yb_arr.ndim == 3:
            yb_arr = yb_arr[None, ...]
        if yb_arr.shape != r_arr.shape:
            raise ValueError(f"Expected y_bar shape {r_arr.shape}, got {yb_arr.shape}")

        if str(backend).lower() == "cuda":
            from .octree_fr_cuda import _configure_ext, validate_gpu_orders

            validate_gpu_orders(np.array([self.order], dtype=np.int32))
            ext = compat.extension()
            if not (ext.fsae_cuda_enabled() and ext.fsae_octree_fr_cuda_available()):
                raise RuntimeError("WAFR CUDA backend requested, but octree FR CUDA extension is not built")
            lib = _configure_ext(ext)
            n_elem = r_arr.shape[0]
            P32 = np.ascontiguousarray(self.P_1d, dtype=np.float32)
            V32 = np.ascontiguousarray(self.V_1d, dtype=np.float32)
            Minv32 = np.ascontiguousarray(self.Minv_1d, dtype=np.float32)
            iw32 = np.ascontiguousarray(iw_arr, dtype=np.float32)
            r32 = np.ascontiguousarray(r_arr, dtype=np.float32)
            yb32 = np.ascontiguousarray(yb_arr, dtype=np.float32)
            rb32 = np.empty_like(r32)
            wb32 = np.empty_like(r32)
            p_f = lambda a: a.ctypes.data_as(ct.POINTER(ct.c_float))
            rc = lib.fsae_wafr_vjp_f32(
                int(n_elem), int(self.order),
                p_f(P32), p_f(V32), p_f(Minv32), p_f(iw32), p_f(r32), p_f(yb32),
                p_f(rb32), p_f(wb32),
            )
            if rc != 0:
                raise RuntimeError(f"fsae_wafr_vjp_f32 failed with code {rc}")
            rb = rb32.astype(np.float64)
            wb = wb32.astype(np.float64)
            return (rb[0], wb[0]) if was_single else (rb, wb)

        a = _contract_3d(self.V_1d, _contract_3d(self.Minv_1d, r_arr))
        b = _contract_3d(self.P_1d, yb_arr, transpose=True)
        w_bar = -(iw_arr * iw_arr) * (a * b)
        r_bar = _contract_3d(self.Minv_1d, _contract_3d(self.V_1d, iw_arr * b, transpose=True), transpose=True)
        return (r_bar[0], w_bar[0]) if was_single else (r_bar, w_bar)

    def vram_savings_ratio(self) -> float:
        """Dense ``(p+1)^6`` per-element mass inverse storage vs WAFR ``(p+1)^3`` weights."""
        return float(self.m ** 3)


def math_factorial_ratio(p: int) -> float:
    """Compute normalization ``((2p)! / (2^p (p!)^2))^2`` for top Legendre mode in ESFR."""
    import math

    # High-order Legendre P_p(1) = 1, P_p^{(p)} = (2p)! / (2^p p!) -> a_p in Vincent (2011)
    a_p = math.factorial(2 * p) / (float(1 << p) * float(math.factorial(p) ** 2))
    return 1.0 / max(a_p * a_p, 1e-30)
