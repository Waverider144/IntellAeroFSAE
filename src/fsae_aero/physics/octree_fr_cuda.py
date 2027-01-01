"""Resident-VRAM FP32 CUDA wrapper for high-order (p >= 3) octree h/p-FR."""

from __future__ import annotations

import ctypes as ct
import math
from typing import Any

import numpy as np

from .. import compat

_SIGS_CONFIGURED = False


def _configure_ext(lib: Any) -> Any:
    global _SIGS_CONFIGURED
    if _SIGS_CONFIGURED:
        return lib

    c_vp = ct.c_void_p
    c_i = ct.c_int
    c_f = ct.c_float
    c_d = ct.c_double
    c_ip = ct.POINTER(ct.c_int)
    c_fp = ct.POINTER(ct.c_float)
    c_dp = ct.POINTER(ct.c_double)
    c_sp = ct.POINTER(ct.c_size_t)

    lib.fsae_octree_fr_cuda_available.argtypes = []
    lib.fsae_octree_fr_cuda_available.restype = c_i

    if lib.fsae_octree_fr_cuda_available():
        lib.fsae_octree_fr_create.argtypes = [
            c_i, c_i, c_ip, c_ip, c_fp, c_fp, c_fp,
            c_i, c_i, c_i, c_f, c_f, c_f,
            c_fp, c_fp, c_f, c_f,
            c_fp, c_fp, c_fp, c_fp, c_fp, c_fp,
            c_fp, c_fp, c_fp, c_fp, c_fp, c_fp,
            c_i, c_ip, c_i, c_ip,
            c_i, c_ip, c_i, c_fp, c_fp,
            c_i, c_ip, c_ip, c_fp, c_fp,
            ct.POINTER(c_vp),
        ]
        lib.fsae_octree_fr_create.restype = c_i
        lib.fsae_octree_fr_destroy.argtypes = [c_vp]
        lib.fsae_octree_fr_destroy.restype = None
        lib.fsae_octree_fr_vram_bytes.argtypes = [c_vp, c_sp]
        lib.fsae_octree_fr_vram_bytes.restype = c_i
        lib.fsae_octree_fr_upload_state.argtypes = [c_vp, c_fp]
        lib.fsae_octree_fr_upload_state.restype = c_i
        lib.fsae_octree_fr_download_state.argtypes = [c_vp, c_fp]
        lib.fsae_octree_fr_download_state.restype = c_i
        lib.fsae_octree_fr_eval_rhs.argtypes = [c_vp, c_fp]
        lib.fsae_octree_fr_eval_rhs.restype = c_i
        lib.fsae_octree_fr_rk3_stage.argtypes = [c_vp, c_i, c_dp]
        lib.fsae_octree_fr_rk3_stage.restype = c_i
        lib.fsae_octree_fr_step_n.argtypes = [c_vp, c_i, c_dp]
        lib.fsae_octree_fr_step_n.restype = c_i
        lib.fsae_octree_fr_brinkman_forces.argtypes = [c_vp, c_dp]
        lib.fsae_octree_fr_brinkman_forces.restype = c_i
        lib.fsae_octree_fr_pack_halo.argtypes = [c_vp, c_i, c_ip, c_fp, c_i]
        lib.fsae_octree_fr_pack_halo.restype = c_i
        lib.fsae_octree_fr_unpack_halo.argtypes = [c_vp, c_i, c_ip, c_fp, c_i]
        lib.fsae_octree_fr_unpack_halo.restype = c_i
        lib.fsae_octree_fr_set_bdf_source.argtypes = [c_vp, c_f, c_fp]
        lib.fsae_octree_fr_set_bdf_source.restype = c_i
        lib.fsae_octree_fr_step_lsrk_n.argtypes = [c_vp, c_i, c_i, c_i, c_dp]
        lib.fsae_octree_fr_step_lsrk_n.restype = c_i
        lib.fsae_octree_fr_eval_rhs_subset.argtypes = [
            c_vp, c_i, c_i, c_ip, c_i, c_ip, c_i, c_ip, c_i, c_ip, c_fp
        ]
        lib.fsae_octree_fr_eval_rhs_subset.restype = c_i
        lib.fsae_wafr_apply_f32.argtypes = [c_i, c_i, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp]
        lib.fsae_wafr_apply_f32.restype = c_i
        lib.fsae_wafr_vjp_f32.argtypes = [c_i, c_i, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp]
        lib.fsae_wafr_vjp_f32.restype = c_i

    _SIGS_CONFIGURED = True
    return lib


def validate_gpu_orders(orders: np.ndarray) -> None:
    """Enforce GPU order policy: strictly 3 <= p <= 4 (p < 3 disabled on GPU)."""
    arr = np.asarray(orders, dtype=np.int32)
    if arr.size == 0:
        raise ValueError("GPU octree FR requires at least one element")
    if int(np.min(arr)) < 3 or int(np.max(arr)) > 4:
        raise ValueError(
            f"GPU octree FR strictly requires 3 <= p <= 4 (p < 3 is disabled on GPU); got orders={sorted(set(arr.tolist()))}"
        )


def _pad5x5(mat: np.ndarray) -> np.ndarray:
    out = np.zeros((5, 5), dtype=np.float32)
    r, c = mat.shape
    out[:r, :c] = mat.astype(np.float32)
    return out


class OctreeFRCudaHandle:
    """Resident-VRAM FP32 CUDA context for ``HPAdaptiveACFRSolver(mode='octree')``."""

    def __init__(
        self,
        solver: Any,
        dt_vec: np.ndarray,
        *,
        owned_count: int | None = None,
    ) -> None:
        cfg = solver.cfg
        if cfg.n_var != 4:
            raise ValueError(f"GPU octree FR supports n_var=4 AC formulation, got n_var={cfg.n_var}")
        if cfg.radiators or cfg.cornering is not None:
            raise NotImplementedError("Radiators/cornering source terms are not supported in octree CUDA kernels")
        validate_gpu_orders(solver.orders)

        lib = _configure_ext(compat.extension())
        if not lib.fsae_octree_fr_cuda_available():
            raise RuntimeError("Octree FR CUDA extension not compiled; rebuild fsae_ext with FSAE_CUDA=ON")

        self.lib = lib
        self.solver = solver
        self.ctx = ct.c_void_p(None)
        self.n_elem = int(solver.n_elem)
        self.owned_count = self.n_elem if owned_count is None else int(owned_count)

        orders = np.ascontiguousarray(solver.orders, dtype=np.int32)
        nodes_per_elem = (orders.astype(np.int64) + 1) ** 3
        total_nodes_64 = int(np.sum(nodes_per_elem))
        if 4 * total_nodes_64 > 2_147_483_647:
            raise OverflowError(f"Total GPU DOFs (4 * {total_nodes_64}) exceed int32 index capacity")
        self.node_offsets = np.ascontiguousarray(
            np.concatenate(([0], np.cumsum(nodes_per_elem))).astype(np.int32)
        )
        self.total_nodes = total_nodes_64
        self.owned_dofs = int(4 * self.node_offsets[self.owned_count])
        self.orders = orders

        dxyz = np.ascontiguousarray(solver._elem_dxyz, dtype=np.float32)
        inv_J = np.ascontiguousarray(solver._elem_inv_J, dtype=np.float32)
        dt_arr = np.ascontiguousarray(dt_vec, dtype=np.float32)

        node_type_id = 0 if cfg.node_type == "lobatto" else 1
        ft_norm = str(cfg.flux_type).strip().lower()
        if ft_norm in ("rusanov", "llf"):
            flux_type_id = 0
        elif ft_norm in ("bassi_exact", "bassi", "exact"):
            flux_type_id = 1
        else:
            raise ValueError(
                f"GPU octree FR supports flux_type in ('rusanov', 'llf', 'bassi_exact'), got {cfg.flux_type!r}"
            )

        tm_norm = str(cfg.turb_model).strip().lower()
        turb_id = 1 if tm_norm == "wale" else (2 if tm_norm in ("smagorinsky", "mixing_length") else 0)

        inlet_vel = np.ascontiguousarray(cfg.inlet_vel, dtype=np.float32)
        wall_vel = np.ascontiguousarray(cfg.wall_vel, dtype=np.float32)

        op_arrays: dict[int, tuple[np.ndarray, ...]] = {}
        for p_ord in (3, 4):
            line, lL, lR, _ = solver._ops(p_ord)
            op_arrays[p_ord] = (
                np.ascontiguousarray(line.D, dtype=np.float32),
                np.ascontiguousarray(line.rL, dtype=np.float32),
                np.ascontiguousarray(line.rR, dtype=np.float32),
                np.ascontiguousarray(lL, dtype=np.float32),
                np.ascontiguousarray(lR, dtype=np.float32),
                np.ascontiguousarray(line.weights, dtype=np.float32),
            )

        if solver._conforming_pairs:
            conf_arr = np.ascontiguousarray(solver._conforming_pairs, dtype=np.int32)
        else:
            conf_arr = np.zeros((0, 4), dtype=np.int32)
        if solver._boundary_faces:
            bnd_arr = np.ascontiguousarray(solver._boundary_faces, dtype=np.int32)
        else:
            bnd_arr = np.zeros((0, 3), dtype=np.int32)

        mat_cache: dict[tuple[bytes, bytes], int] = {}
        e2m_list: list[np.ndarray] = []
        m2e_list: list[np.ndarray] = []

        def _mat_id(op: Any) -> int:
            e2m = _pad5x5(np.asarray(op.P_e2m, dtype=np.float32))
            m2e = _pad5x5(np.asarray(op.P_m2e, dtype=np.float32))
            key = (e2m.tobytes(), m2e.tobytes())
            if key not in mat_cache:
                mat_cache[key] = len(e2m_list)
                e2m_list.append(e2m)
                m2e_list.append(m2e)
            return mat_cache[key]

        mortar_rows: list[tuple[int, int, int, int, int, int, int, int]] = []
        for ec, fc, ef, ff, sa, sb, is_h in solver._mortar_pairs:
            pc = int(orders[ec])
            pf = int(orders[ef])
            if is_h:
                opa_c, opa_f = solver._h_mortar(pc, pf, sa)
                opb_c, opb_f = solver._h_mortar(pc, pf, sb)
            else:
                opa_c, opa_f = solver._p_mortar(pc, pf)
                opb_c, opb_f = opa_c, opa_f
            mortar_rows.append(
                (ec, fc, ef, ff, _mat_id(opa_c), _mat_id(opb_c), _mat_id(opa_f), _mat_id(opb_f))
            )

        if mortar_rows:
            mortar_meta = np.ascontiguousarray(mortar_rows, dtype=np.int32)
            mortar_e2m = np.ascontiguousarray(np.stack(e2m_list, axis=0), dtype=np.float32)
            mortar_m2e = np.ascontiguousarray(np.stack(m2e_list, axis=0), dtype=np.float32)
        else:
            mortar_meta = np.zeros((0, 8), dtype=np.int32)
            mortar_e2m = np.zeros((0, 5, 5), dtype=np.float32)
            mortar_m2e = np.zeros((0, 5, 5), dtype=np.float32)

        ibm_elems_l: list[int] = []
        ibm_sig_l: list[np.ndarray] = []
        ibm_sv_l: list[np.ndarray] = []
        ibm_offs_l = [0]
        if solver._has_brinkman:
            for e in range(self.n_elem):
                sig = solver._elem_sigma[e]
                if sig is None:
                    continue
                sv = solver._elem_solid_vel[e]
                ibm_elems_l.append(e)
                s_flat = np.ascontiguousarray(sig.ravel(), dtype=np.float32)
                ibm_sig_l.append(s_flat)
                sv_flat = np.ascontiguousarray(np.moveaxis(sv, 0, -1).reshape(-1, 3), dtype=np.float32)
                ibm_sv_l.append(sv_flat)
                ibm_offs_l.append(ibm_offs_l[-1] + int(s_flat.size))

        n_ibm = len(ibm_elems_l)
        if n_ibm > 0:
            ibm_elems = np.ascontiguousarray(ibm_elems_l, dtype=np.int32)
            ibm_node_offs = np.ascontiguousarray(ibm_offs_l, dtype=np.int32)
            ibm_sigma = np.ascontiguousarray(np.concatenate(ibm_sig_l), dtype=np.float32)
            ibm_solid_vel = np.ascontiguousarray(np.vstack(ibm_sv_l), dtype=np.float32)
        else:
            ibm_elems = np.zeros(0, dtype=np.int32)
            ibm_node_offs = np.zeros(1, dtype=np.int32)
            ibm_sigma = np.zeros(0, dtype=np.float32)
            ibm_solid_vel = np.zeros(0, dtype=np.float32)

        def _p_i(a: np.ndarray):
            return a.ctypes.data_as(ct.POINTER(ct.c_int)) if a.size else ct.POINTER(ct.c_int)()

        def _p_f(a: np.ndarray):
            return a.ctypes.data_as(ct.POINTER(ct.c_float)) if a.size else ct.POINTER(ct.c_float)()

        D3, rL3, rR3, lL3, lR3, w3 = op_arrays[3]
        D4, rL4, rR4, lL4, lR4, w4 = op_arrays[4]

        rc = lib.fsae_octree_fr_create(
            self.n_elem,
            self.owned_count,
            _p_i(orders),
            _p_i(self.node_offsets),
            _p_f(dxyz),
            _p_f(inv_J),
            _p_f(dt_arr),
            node_type_id,
            flux_type_id,
            turb_id,
            ct.c_float(float(cfg.zeta)),
            ct.c_float(float(cfg.nu)),
            ct.c_float(float(cfg.rho)),
            _p_f(inlet_vel),
            _p_f(wall_vel),
            ct.c_float(float(cfg.ground_speed)),
            ct.c_float(float(cfg.p_out)),
            _p_f(D3), _p_f(rL3), _p_f(rR3), _p_f(lL3), _p_f(lR3), _p_f(w3),
            _p_f(D4), _p_f(rL4), _p_f(rR4), _p_f(lL4), _p_f(lR4), _p_f(w4),
            len(conf_arr), _p_i(conf_arr),
            len(bnd_arr), _p_i(bnd_arr),
            len(mortar_meta), _p_i(mortar_meta),
            len(mortar_e2m), _p_f(mortar_e2m), _p_f(mortar_m2e),
            n_ibm, _p_i(ibm_elems), _p_i(ibm_node_offs), _p_f(ibm_sigma), _p_f(ibm_solid_vel),
            ct.byref(self.ctx),
        )
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_create failed with code {rc}")

        self.upload_states()

    @property
    def vram_bytes(self) -> int:
        if not self.ctx:
            return 0
        out = ct.c_size_t(0)
        rc = self.lib.fsae_octree_fr_vram_bytes(self.ctx, ct.byref(out))
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_vram_bytes failed with code {rc}")
        return int(out.value)

    def _pack_element_states(self, states: list[np.ndarray], name: str = "states") -> np.ndarray:
        if len(states) != self.n_elem:
            raise ValueError(f"{name} length {len(states)} does not match n_elem={self.n_elem}")
        parts = []
        for e, s in enumerate(states):
            m = int(self.orders[e]) + 1
            expected = (4, m, m, m)
            if tuple(s.shape) != expected:
                raise ValueError(f"{name}[{e}] has shape {tuple(s.shape)}, expected {expected}")
            parts.append(np.ascontiguousarray(s, dtype=np.float32).ravel())
        flat = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32) if parts else np.empty(0, dtype=np.float32)
        if flat.size != 4 * self.total_nodes:
            raise ValueError(f"Packed {name} length {flat.size} != expected {4 * self.total_nodes}")
        return flat

    def upload_states(self) -> None:
        flat = self._pack_element_states(self.solver.states, "solver.states")
        rc = self.lib.fsae_octree_fr_upload_state(self.ctx, flat.ctypes.data_as(ct.POINTER(ct.c_float)))
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_upload_state failed with code {rc}")

    def download_states(self) -> None:
        flat = np.empty(4 * self.total_nodes, dtype=np.float32)
        rc = self.lib.fsae_octree_fr_download_state(self.ctx, flat.ctypes.data_as(ct.POINTER(ct.c_float)))
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_download_state failed with code {rc}")
        offs = self.node_offsets
        for e in range(self.n_elem):
            m = int(self.orders[e]) + 1
            a, b = 4 * int(offs[e]), 4 * int(offs[e + 1])
            self.solver.states[e] = flat[a:b].reshape(4, m, m, m).astype(np.float64, copy=True)

    def eval_rhs(self, *, return_host: bool = False) -> list[np.ndarray] | None:
        if return_host:
            flat = np.empty(4 * self.total_nodes, dtype=np.float32)
            rc = self.lib.fsae_octree_fr_eval_rhs(self.ctx, flat.ctypes.data_as(ct.POINTER(ct.c_float)))
            if rc != 0:
                raise RuntimeError(f"fsae_octree_fr_eval_rhs failed with code {rc}")
            offs = self.node_offsets
            out: list[np.ndarray] = []
            for e in range(self.n_elem):
                m = int(self.orders[e]) + 1
                a, b = 4 * int(offs[e]), 4 * int(offs[e + 1])
                out.append(flat[a:b].reshape(4, m, m, m).astype(np.float64, copy=True))
            return out
        rc = self.lib.fsae_octree_fr_eval_rhs(self.ctx, ct.POINTER(ct.c_float)())
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_eval_rhs failed with code {rc}")
        return None

    def rk3_stage(self, stage: int, *, want_res: bool = False) -> float:
        res_out = ct.c_double(0.0)
        ptr = ct.byref(res_out) if (stage == 2 and want_res) else ct.POINTER(ct.c_double)()
        rc = self.lib.fsae_octree_fr_rk3_stage(self.ctx, int(stage), ptr)
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_rk3_stage({stage}) failed with code {rc}")
        return float(res_out.value)

    def step_n(self, n_steps: int = 1, *, sync_to_host: bool = False) -> float:
        res = ct.c_double(0.0)
        rc = self.lib.fsae_octree_fr_step_n(self.ctx, int(n_steps), ct.byref(res))
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_step_n({n_steps}) failed with code {rc}")
        val = float(res.value)
        if not math.isfinite(val):
            raise ValueError("Octree FR CUDA solver diverged")
        if sync_to_host:
            self.download_states()
        return val

    def set_bdf_source(self, inv_dt_b0: float, src_states: list[np.ndarray] | None = None) -> None:
        if src_states is None:
            ptr = ct.POINTER(ct.c_float)()
        else:
            flat = self._pack_element_states(src_states, "src_states")
            ptr = flat.ctypes.data_as(ct.POINTER(ct.c_float))
        rc = self.lib.fsae_octree_fr_set_bdf_source(self.ctx, ct.c_float(float(inv_dt_b0)), ptr)
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_set_bdf_source failed with code {rc}")

    def step_lsrk_n(
        self,
        n_steps: int = 1,
        *,
        scheme: str = "rk324",
        rkc_stages: int = 6,
        sync_to_host: bool = False,
    ) -> float:
        norm = str(scheme).strip().lower()
        scheme_map = {"ssprk3": 0, "rk3": 0, "rk324": 1, "rkc2": 2, "rkc": 2}
        if norm not in scheme_map:
            raise ValueError(f"Unsupported LSRK scheme {scheme!r}; expected one of {tuple(scheme_map)}")
        res = ct.c_double(0.0)
        rc = self.lib.fsae_octree_fr_step_lsrk_n(
            self.ctx, int(n_steps), int(scheme_map[norm]), int(rkc_stages), ct.byref(res)
        )
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_step_lsrk_n({n_steps}, {scheme!r}) failed with code {rc}")
        val = float(res.value)
        if not math.isfinite(val):
            raise ValueError(f"Octree FR CUDA {norm} solver diverged")
        if sync_to_host:
            self.download_states()
        return val

    def compute_brinkman_forces(self) -> tuple[float, float, float]:
        f3 = (ct.c_double * 3)()
        rc = self.lib.fsae_octree_fr_brinkman_forces(self.ctx, f3)
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_brinkman_forces failed with code {rc}")
        return float(f3[0]), float(f3[1]), float(f3[2])

    def pack_halo(self, elem_ids: np.ndarray, buf_floats: int) -> np.ndarray:
        ids = np.ascontiguousarray(elem_ids, dtype=np.int32)
        if ids.size > 0 and (int(np.min(ids)) < 0 or int(np.max(ids)) >= self.n_elem):
            raise ValueError(f"pack_halo element id out of range [0, {self.n_elem})")
        if int(buf_floats) < 0:
            raise ValueError(f"pack_halo buf_floats must be >= 0, got {buf_floats}")
        buf = np.empty(int(buf_floats), dtype=np.float32)
        if ids.size == 0:
            return buf
        rc = self.lib.fsae_octree_fr_pack_halo(
            self.ctx,
            int(ids.size),
            ids.ctypes.data_as(ct.POINTER(ct.c_int)),
            buf.ctypes.data_as(ct.POINTER(ct.c_float)),
            int(buf_floats),
        )
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_pack_halo failed with code {rc}")
        return buf

    def unpack_halo(self, elem_ids: np.ndarray, buf: np.ndarray) -> None:
        ids = np.ascontiguousarray(elem_ids, dtype=np.int32)
        arr = np.ascontiguousarray(buf, dtype=np.float32)
        if ids.size == 0:
            return
        rc = self.lib.fsae_octree_fr_unpack_halo(
            self.ctx,
            int(ids.size),
            ids.ctypes.data_as(ct.POINTER(ct.c_int)),
            arr.ctypes.data_as(ct.POINTER(ct.c_float)),
            int(arr.size),
        )
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_unpack_halo failed with code {rc}")

    def eval_rhs_subset(
        self,
        elem_ids: np.ndarray,
        n_write_rhs: int,
        conf_ids: np.ndarray,
        bnd_ids: np.ndarray,
        mortar_ids: np.ndarray,
        *,
        return_host: bool = True,
    ) -> list[np.ndarray] | None:
        e_arr = np.ascontiguousarray(elem_ids, dtype=np.int32)
        c_arr = np.ascontiguousarray(conf_ids, dtype=np.int32)
        b_arr = np.ascontiguousarray(bnd_ids, dtype=np.int32)
        m_arr = np.ascontiguousarray(mortar_ids, dtype=np.int32)
        if not (0 <= int(n_write_rhs) <= int(e_arr.size)):
            raise ValueError(f"Invalid n_write_rhs={n_write_rhs} for elem_ids size={e_arr.size}")
        if e_arr.size > 0 and (int(np.min(e_arr)) < 0 or int(np.max(e_arr)) >= self.n_elem):
            raise ValueError(f"eval_rhs_subset elem_id out of range [0, {self.n_elem})")
        p_i = lambda a: a.ctypes.data_as(ct.POINTER(ct.c_int)) if a.size else ct.POINTER(ct.c_int)()
        flat = np.empty(4 * self.total_nodes, dtype=np.float32) if return_host else None
        p_out = flat.ctypes.data_as(ct.POINTER(ct.c_float)) if flat is not None else ct.POINTER(ct.c_float)()
        rc = self.lib.fsae_octree_fr_eval_rhs_subset(
            self.ctx,
            int(e_arr.size),
            int(n_write_rhs),
            p_i(e_arr),
            int(c_arr.size),
            p_i(c_arr),
            int(b_arr.size),
            p_i(b_arr),
            int(m_arr.size),
            p_i(m_arr),
            p_out,
        )
        if rc != 0:
            raise RuntimeError(f"fsae_octree_fr_eval_rhs_subset failed with code {rc}")
        if flat is None:
            return None
        offs = self.node_offsets
        out: list[np.ndarray] = []
        for e in range(self.n_elem):
            m = int(self.orders[e]) + 1
            a, b = 4 * int(offs[e]), 4 * int(offs[e + 1])
            out.append(flat[a:b].reshape(4, m, m, m).astype(np.float64, copy=True))
        return out

    def close(self) -> None:
        ctx = getattr(self, "ctx", None)
        if ctx:
            self.lib.fsae_octree_fr_destroy(ctx)
            self.ctx = ct.c_void_p(None)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
