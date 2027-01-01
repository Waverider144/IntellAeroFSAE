"""Phase T2: Power-of-2 bucketed flux-conservative Local Time-Stepping (LTS-RK2/RK3)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .. import compat
from .hp_ac_fr_solver import (
    HPAdaptiveACFRSolver,
    _ac_phys_flux_3d,
    _ac_point_flux_sJ,
    _add_face_lift,
    _bc_ghost_state_batch,
    _extract_face,
    _interp_face,
    _wale_eddy_viscosity_batch,
)


@dataclass
class LTSStats:
    macro_steps: int
    n_buckets: int
    bucket_counts: dict[int, int]
    dt_min: float
    dt_macro: float
    elem_rhs_evals: int
    equiv_global_evals: int
    algorithmic_speedup: float
    rebucket_count: int = 0
    last_rebucket_reason: str = "init"
    topology_rebuilds: int = 1
    backend_used: str = "cpu"
    subset_rhs_calls: int = 0
    host_device_bytes: int = 0


class BucketedOctreeLTS:
    """Flux-conservative power-of-2 bucketed multirate LTS-RK2/RK3 on 2:1 octrees.

    Assigns element classes ``b_e = floor(log2(dt_e / dt_min))`` with 1-level neighbor grading
    (``|b_e - b_nbr| <= 1``) and advances fine buckets by 2 substeps per coarse bucket step while
    accumulating exact cross-bucket numerical fluxes so discrete mass/momentum remain conserved.

    Supports lightweight synchronized ``rebucket()`` at macro-step boundaries using either a
    periodic interval (``rebucket_interval``) or flow-change CFL/drift thresholds with asymmetric
    hysteresis (``flow_aware=True``). Static face adjacency maps are reused when mesh topology is
    unchanged, and rebuilt automatically after ``h/p``-AMR changes.
    """

    def __init__(
        self,
        solver: HPAdaptiveACFRSolver,
        *,
        order: int = 2,
        max_buckets: int = 8,
        cfl: float | None = None,
        flow_aware: bool = False,
        auto_rebucket: bool | None = None,
        rebucket_interval: int | None = None,
        shrink_tol: float = 1.05,
        grow_tol: float = 1.20,
        bucket_change_frac: float = 0.05,
        hysteresis_up: float = 1.20,
    ) -> None:
        if solver.mode != "octree":
            raise ValueError("BucketedOctreeLTS requires mode='octree'")
        if solver.n_elem <= 0:
            raise ValueError("Empty octree mesh (n_elem == 0) cannot initialize BucketedOctreeLTS")
        if int(order) not in (2, 3):
            raise ValueError(f"BucketedOctreeLTS supports order 2 or 3, got {order}")
        self.solver = solver
        self.order = int(order)
        self.max_buckets = max(1, int(max_buckets))
        self.cfl = solver.cfg.cfl if cfl is None else float(cfl)
        self.flow_aware = bool(flow_aware)
        self.rebucket_interval = None if rebucket_interval is None else max(1, int(rebucket_interval))
        self.auto_rebucket = (
            (self.rebucket_interval is not None or self.flow_aware)
            if auto_rebucket is None
            else bool(auto_rebucket)
        )
        self.shrink_tol = max(1.0, float(shrink_tol))
        self.grow_tol = max(1.05, float(grow_tol))
        self.bucket_change_frac = max(0.0, float(bucket_change_frac))
        self.hysteresis_up = max(1.0, float(hysteresis_up))

        self.elem_rhs_evals = 0
        self.macro_steps = 0
        self._equiv_global_evals = 0
        self._rebucket_count = 0
        self._last_rebucket_reason = "init"
        self._last_rebucket_macro = 0
        self._topology_rebuilds = 0
        self._backend_used = "cpu"
        self._subset_rhs_calls = 0
        self._host_device_bytes = 0

        self._rebuild_topology_cache()
        dts = solver._elem_dt_array(self.cfl, flow_aware=self.flow_aware)
        dt0, b_arr = self._compute_buckets(dts, use_hysteresis=False)
        self._partition_from_buckets(dt0, b_arr)

    def _topology_signature(self) -> tuple[Any, ...]:
        slv = self.solver
        return (
            int(getattr(slv, "topology_version", 0)),
            int(slv.n_elem),
            len(slv._conforming_pairs),
            len(slv._mortar_pairs),
            len(slv._boundary_faces),
            id(slv._conforming_pairs),
            id(slv._mortar_pairs),
            slv.orders.tobytes(),
        )

    def _rebuild_topology_cache(self) -> None:
        slv = self.solver
        adj: list[list[int]] = [[] for _ in range(slv.n_elem)]
        for el, _, er, _ in slv._conforming_pairs:
            adj[el].append(er)
            adj[er].append(el)
        for ec, _, ef, _, _, _, _ in slv._mortar_pairs:
            adj[ec].append(ef)
            adj[ef].append(ec)
        self._adj = adj
        self._conf_idx_map = {pair: idx for idx, pair in enumerate(slv._conforming_pairs)}
        self._bnd_idx_map = {face: idx for idx, face in enumerate(slv._boundary_faces)}
        self._mort_idx_map = {pair: idx for idx, pair in enumerate(slv._mortar_pairs)}
        self._built_topology_version = int(getattr(slv, "topology_version", 0))
        self._topo_sig = self._topology_signature()
        self._topology_rebuilds += 1

    def _compute_buckets(self, dts: np.ndarray, *, use_hysteresis: bool) -> tuple[float, np.ndarray]:
        dt0 = max(float(np.min(dts)), 1e-12)
        raw_b = np.floor(np.log2(np.maximum(dts / dt0, 1.0))).astype(np.int32)
        raw_b = np.clip(raw_b, 0, self.max_buckets - 1)

        if (
            use_hysteresis
            and self.hysteresis_up > 1.0
            and hasattr(self, "elem_bucket")
            and len(self.elem_bucket) == len(raw_b)
        ):
            old_b = self.elem_bucket
            prom_b = np.floor(np.log2(np.maximum(dts / (self.hysteresis_up * dt0), 1.0))).astype(np.int32)
            prom_b = np.clip(prom_b, 0, self.max_buckets - 1)
            b_arr = np.where(raw_b <= old_b, raw_b, np.maximum(old_b, prom_b)).astype(np.int32)
        else:
            b_arr = raw_b.copy()

        # Enforce 1-level grading across all face neighbors (|b_u - b_v| <= 1)
        adj = self._adj
        changed = True
        while changed:
            changed = False
            for u in range(len(b_arr)):
                for v in adj[u]:
                    if b_arr[u] > b_arr[v] + 1:
                        b_arr[u] = b_arr[v] + 1
                        changed = True
        return dt0, b_arr

    def _partition_from_buckets(self, dt0: float, b_arr: np.ndarray) -> None:
        slv = self.solver
        self.dt_min = dt0
        self.elem_bucket = b_arr
        self.max_b = int(np.max(b_arr)) if len(b_arr) > 0 else 0
        self.n_buckets = self.max_b + 1
        self.dt_bucket = [dt0 * float(1 << b) for b in range(self.n_buckets)]
        self.dt_macro = self.dt_bucket[self.max_b]

        self.bucket_elems = [
            np.flatnonzero(b_arr == b).astype(np.int32) for b in range(self.n_buckets)
        ]
        self.bucket_set = [set(arr.tolist()) for arr in self.bucket_elems]

        self.intra_conf = [[] for _ in range(self.n_buckets)]
        self.cross_conf = [[] for _ in range(self.n_buckets)]
        self.cross_conf_coarse = [[] for _ in range(self.n_buckets)]
        for el, fl, er, fr in slv._conforming_pairs:
            bl, br = int(b_arr[el]), int(b_arr[er])
            if bl == br:
                self.intra_conf[bl].append((el, fl, er, fr))
            elif bl < br:
                self.cross_conf[bl].append((el, fl, er, fr, True))
                self.cross_conf_coarse[br].append((el, fl, er, fr, True))
            else:
                self.cross_conf[br].append((el, fl, er, fr, False))
                self.cross_conf_coarse[bl].append((el, fl, er, fr, False))

        self.intra_bnd = [[] for _ in range(self.n_buckets)]
        for e, f, bc_id in slv._boundary_faces:
            self.intra_bnd[int(b_arr[e])].append((e, f, bc_id))

        self.intra_mortar = [[] for _ in range(self.n_buckets)]
        self.cross_mortar = [[] for _ in range(self.n_buckets)]
        self.cross_mortar_coarse = [[] for _ in range(self.n_buckets)]
        for ec, fc, ef, ff, sa, sb, is_h in slv._mortar_pairs:
            bc, bf = int(b_arr[ec]), int(b_arr[ef])
            if bc == bf:
                self.intra_mortar[bc].append((ec, fc, ef, ff, sa, sb, is_h))
            elif bf < bc:
                self.cross_mortar[bf].append((ec, fc, ef, ff, sa, sb, is_h, False))
                self.cross_mortar_coarse[bc].append((ec, fc, ef, ff, sa, sb, is_h, False))
            else:
                self.cross_mortar[bc].append((ec, fc, ef, ff, sa, sb, is_h, True))
                self.cross_mortar_coarse[bf].append((ec, fc, ef, ff, sa, sb, is_h, True))

        conf_idx_map = self._conf_idx_map
        bnd_idx_map = self._bnd_idx_map
        mort_idx_map = self._mort_idx_map
        self.gpu_subset_meta = []
        self.gpu_intra_subset_meta = []
        for b in range(self.n_buckets):
            act = self.bucket_elems[b].tolist()
            act_s = set(act)
            nbr_s: set[int] = set()
            intra_c_ids = [conf_idx_map[p] for p in self.intra_conf[b]]
            c_ids = list(intra_c_ids)
            for el, fl, er, fr, is_el_fine in self.cross_conf[b]:
                c_ids.append(conf_idx_map[(el, fl, er, fr)])
                nbr_s.add(er if is_el_fine else el)
            b_ids = [bnd_idx_map[f] for f in self.intra_bnd[b]]
            intra_m_ids = [mort_idx_map[p] for p in self.intra_mortar[b]]
            m_ids = list(intra_m_ids)
            for ec, fc, ef, ff, sa, sb, is_h, is_ec_fine in self.cross_mortar[b]:
                m_ids.append(mort_idx_map[(ec, fc, ef, ff, sa, sb, is_h)])
                nbr_s.add(ef if is_ec_fine else ec)
            nbr_list = sorted(nbr_s - act_s)
            e_eval = np.asarray(act + nbr_list, dtype=np.int32)
            self.gpu_subset_meta.append(
                (
                    e_eval,
                    len(act),
                    np.asarray(c_ids, dtype=np.int32),
                    np.asarray(b_ids, dtype=np.int32),
                    np.asarray(m_ids, dtype=np.int32),
                )
            )
            self.gpu_intra_subset_meta.append(
                (
                    np.asarray(act, dtype=np.int32),
                    len(act),
                    np.asarray(intra_c_ids, dtype=np.int32),
                    np.asarray(b_ids, dtype=np.int32),
                    np.asarray(intra_m_ids, dtype=np.int32),
                )
            )

    def should_rebucket(self, *, flow_aware: bool | None = None) -> tuple[bool, str]:
        """Evaluate whether synchronized re-bucketing should trigger at the current macro boundary."""
        if (
            self._built_topology_version != int(getattr(self.solver, "topology_version", 0))
            or self._topology_signature() != self._topo_sig
        ):
            return True, "topology_changed"
        if (
            self.rebucket_interval is not None
            and self.rebucket_interval > 0
            and (self.macro_steps - self._last_rebucket_macro) >= self.rebucket_interval
        ):
            return True, "periodic"

        use_flow = self.flow_aware if flow_aware is None else bool(flow_aware)
        if not use_flow:
            return False, "none"

        self.solver.sync_cuda_to_host()
        dts_now = self.solver._elem_dt_array(self.cfl, flow_aware=True)
        if len(dts_now) == 0:
            return False, "none"
        dt0_now = max(float(np.min(dts_now)), 1e-12)
        dt_assigned = np.asarray([self.dt_bucket[int(b)] for b in self.elem_bucket], dtype=np.float64)
        max_cfl_ratio = float(np.max(dt_assigned / np.maximum(dts_now, 1e-30)))
        if max_cfl_ratio > self.shrink_tol or (dt0_now / max(self.dt_min, 1e-30)) < (1.0 / self.shrink_tol):
            return True, "cfl_shrink"
        if (dt0_now / max(self.dt_min, 1e-30)) > self.grow_tol:
            return True, "dt_grow"

        _, b_cand = self._compute_buckets(dts_now, use_hysteresis=True)
        frac_changed = float(np.mean(b_cand != self.elem_bucket)) if len(b_cand) > 0 else 0.0
        if frac_changed > self.bucket_change_frac:
            return True, "bucket_drift"
        return False, "none"

    def rebucket(
        self,
        *,
        force: bool = True,
        flow_aware: bool | None = None,
        reason: str = "manual",
    ) -> bool:
        """Re-partition power-of-2 LTS buckets at a synchronized macro-step boundary.

        Reuses prebuilt static face adjacency when mesh topology is unchanged and applies
        asymmetric hysteresis to avoid bucket thrashing near ``2^k * dt_min`` thresholds.
        """
        use_flow = self.flow_aware if flow_aware is None else bool(flow_aware)
        if not force:
            needed, auto_reason = self.should_rebucket(flow_aware=use_flow)
            if not needed:
                return False
            reason = auto_reason

        if use_flow:
            self.solver.sync_cuda_to_host()

        topo_changed = (
            self._built_topology_version != int(getattr(self.solver, "topology_version", 0))
            or self._topology_signature() != self._topo_sig
        )
        if topo_changed:
            self._rebuild_topology_cache()

        dts = self.solver._elem_dt_array(self.cfl, flow_aware=use_flow)
        dt0, b_arr = self._compute_buckets(dts, use_hysteresis=(not topo_changed))
        self._partition_from_buckets(dt0, b_arr)
        self._rebucket_count += 1
        self._last_rebucket_reason = str(reason)
        self._last_rebucket_macro = int(self.macro_steps)
        return True

    def _compute_elem_fields(
        self,
        e: int,
        u: np.ndarray,
        *,
        use_visc: bool,
        use_les: bool,
        turb_mode: str,
        nu: float,
        zeta: float,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray] | None, np.ndarray | None, np.ndarray | None]:
        slv = self.solver
        p = int(slv.orders[e])
        line, _, _, _ = slv._ops(p)
        D = line.D
        dx, dy, dz = (float(x) for x in slv._elem_dxyz[e])
        dx_inv, dy_inv, dz_inv = 2.0 / dx, 2.0 / dy, 2.0 / dz
        Fx, Fy, Fz = _ac_phys_flux_3d(u, zeta)
        div_x = dx_inv * np.einsum("ia,vajk->vijk", D, Fx)
        div_y = dy_inv * np.einsum("ja,viak->vijk", D, Fy)
        div_z = dz_inv * np.einsum("ka,vija->vijk", D, Fz)
        rhs = -(div_x + div_y + div_z)
        vgrads = None
        grads = None
        nu_eff = None
        if use_visc:
            ux = dx_inv * np.einsum("ia,vajk->vijk", D, u[1:4])
            uy = dy_inv * np.einsum("ja,viak->vijk", D, u[1:4])
            uz = dz_inv * np.einsum("ka,vija->vijk", D, u[1:4])
            grads = (ux, uy, uz)
            if use_les:
                delta_e = np.array([((dx * dy * dz) ** (1.0 / 3.0)) / float(p + 1)], dtype=np.float64)
                cw = 0.325 if turb_mode == "wale" else 0.17
                nu_eff = nu + _wale_eddy_viscosity_batch(ux[None], uy[None], uz[None], delta_e, c_w=cw, nu_mol=max(nu, 1e-6))[0]
                vx = nu_eff[None] * ux
                vy = nu_eff[None] * uy
                vz = nu_eff[None] * uz
            else:
                vx, vy, vz = nu * ux, nu * uy, nu * uz
            vgrads = (vx, vy, vz)
            rhs[1:4] += (
                dx_inv * np.einsum("ia,vajk->vijk", D, vx)
                + dy_inv * np.einsum("ja,viak->vijk", D, vy)
                + dz_inv * np.einsum("ka,vija->vijk", D, vz)
            )
        slv._apply_element_volume_sources(e, u, rhs, nu=nu)
        return rhs, (Fx, Fy, Fz), vgrads, (nu_eff if use_les else None), grads

    def _can_use_cuda_subset(self) -> bool:
        """Return True when octree LTS intra-bucket RHS can execute via resident GPU subset kernel."""
        slv = self.solver
        if str(slv.cfg.backend).lower() != "cuda":
            return False
        ext = compat.extension()
        if not (ext.fsae_cuda_enabled() and ext.fsae_octree_fr_cuda_available()):
            return False
        if len(slv.orders) == 0 or int(np.min(slv.orders)) < 3 or int(np.max(slv.orders)) > 4:
            return False
        if slv._elem_rad and any(slv._elem_rad):
            return False
        if getattr(slv.cfg, "cornering", None) is not None or bool(getattr(slv.cfg, "wheels", ())):
            return False
        return True

    def _eval_bucket_rhs(
        self,
        b: int,
        states: list[np.ndarray],
        phi_accum: dict[int, np.ndarray],
        stage_wt_dt: float,
    ) -> dict[int, np.ndarray]:
        """Evaluate RHS for bucket ``b``, separating cross-bucket Riemann flux for exact conservation."""
        slv = self.solver
        zeta = slv.cfg.zeta
        nu = slv.cfg.nu
        flux_type = slv.cfg.flux_type
        is_gll = slv.cfg.node_type == "lobatto"
        turb_mode = str(slv.cfg.turb_model).strip().lower()
        use_les = turb_mode in ("wale", "smagorinsky", "mixing_length")
        use_visc = (nu > 0.0) or use_les

        act = self.bucket_elems[b].tolist()
        self.elem_rhs_evals += len(act)
        if not act:
            return {}

        cross_needed: set[int] = set()
        for el, _, er, _, _ in self.cross_conf[b]:
            cross_needed.add(el)
            cross_needed.add(er)
        for ec, _, ef, _, _, _, _, _ in self.cross_mortar[b]:
            cross_needed.add(ec)
            cross_needed.add(ef)
        for el, _, er, _, is_el_fine in self.cross_conf_coarse[b]:
            cross_needed.add(er if is_el_fine else el)
        for ec, _, ef, _, _, _, _, is_ec_fine in self.cross_mortar_coarse[b]:
            cross_needed.add(ef if is_ec_fine else ec)

        use_cuda_sub = self._can_use_cuda_subset()
        rhs_map: dict[int, np.ndarray] = {}
        flux_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        vg_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {}
        nu_map: dict[int, np.ndarray | None] = {}

        if use_cuda_sub:
            handle = slv._ensure_cuda_handle()
            slv.states = states
            handle.upload_states()
            act_arr, n_wr, c_intra, b_intra, m_intra = self.gpu_intra_subset_meta[b]
            rhs_sub = handle.eval_rhs_subset(
                act_arr, n_wr, c_intra, b_intra, m_intra, return_host=True
            )
            self._subset_rhs_calls += 1
            # Upload full stage states + download RHS subset array
            self._host_device_bytes += 2 * 4 * int(handle.total_nodes) * 4
            self._backend_used = "cuda"
            for e in act:
                rhs_map[e] = rhs_sub[e]
            for e in cross_needed:
                _, fl_e, vg_e, nu_e, _ = self._compute_elem_fields(
                    e, states[e], use_visc=use_visc, use_les=use_les, turb_mode=turb_mode, nu=nu, zeta=zeta
                )
                flux_map[e] = fl_e
                vg_map[e] = vg_e
                nu_map[e] = nu_e
        else:
            self._backend_used = "cpu"
            needed: set[int] = set(act) | cross_needed
            for e in needed:
                r_e, fl_e, vg_e, nu_e, _ = self._compute_elem_fields(
                    e, states[e], use_visc=use_visc, use_les=use_les, turb_mode=turb_mode, nu=nu, zeta=zeta
                )
                flux_map[e] = fl_e
                vg_map[e] = vg_e
                nu_map[e] = nu_e
                if e in self.bucket_set[b]:
                    rhs_map[e] = r_e

            # 1. Intra-bucket conforming faces
            for el, fl, er, fr in self.intra_conf[b]:
                p = int(slv.orders[el])
                line, lL, lR, _ = slv._ops(p)
                ul, ur = states[el], states[er]
                ql = _extract_face(ul, fl) if is_gll else _interp_face(ul, fl, line.rL, line.rR)
                qr = _extract_face(ur, fr) if is_gll else _interp_face(ur, fr, line.rL, line.rR)
                n_sJ = slv._face_n_sJ(el, fl)
                psi = _ac_point_flux_sJ(ql, qr, n_sJ, zeta, flux_type)
                ax = fl // 2
                Fcl = flux_map[el][ax]
                Fcr = flux_map[er][fr // 2]
                fvol_l = _extract_face(Fcl, fl) if is_gll else _interp_face(Fcl, fl, line.rL, line.rR)
                fvol_r = _extract_face(Fcr, fr) if is_gll else _interp_face(Fcr, fr, line.rL, line.rR)
                ns_l = n_sJ[ax]
                ns_r = slv._face_n_sJ(er, fr)[fr // 2]
                fvol_l_sJ = fvol_l * ns_l[None]
                fvol_r_sJ = fvol_r * ns_r[None]
                if use_visc and vg_map[el] is not None and vg_map[er] is not None:
                    gl_f = _extract_face(vg_map[el][ax], fl) if is_gll else _interp_face(vg_map[el][ax], fl, line.rL, line.rR)
                    gr_f = _extract_face(vg_map[er][fr // 2], fr) if is_gll else _interp_face(vg_map[er][fr // 2], fr, line.rL, line.rR)
                    sJ = np.maximum(np.abs(ns_l), 1e-30)
                    if use_les and nu_map[el] is not None and nu_map[er] is not None:
                        nl_f = _extract_face(nu_map[el][None], fl)[0] if is_gll else _interp_face(nu_map[el][None], fl, line.rL, line.rR)[0]
                        nr_f = _extract_face(nu_map[er][None], fr)[0] if is_gll else _interp_face(nu_map[er][None], fr, line.rL, line.rR)[0]
                        nu_face = 0.5 * (nl_f + nr_f)
                    else:
                        nu_face = nu
                    tau_v = nu_face * float((p + 1) ** 2) / max(float(slv._elem_dxyz[el, ax]), 1e-12)
                    psi[1:4] += -0.5 * (gl_f + gr_f) * ns_l[None] + tau_v * (ql[1:4] - qr[1:4]) * sJ[None]
                    fvol_l_sJ[1:4] += -gl_f * ns_l[None]
                    fvol_r_sJ[1:4] += -gr_f * ns_r[None]
                _add_face_lift(rhs_map[el], fl, psi - fvol_l_sJ, lL if fl % 2 == 0 else lR, float(slv._elem_inv_J[el]))
                _add_face_lift(rhs_map[er], fr, (-psi) - fvol_r_sJ, lL if fr % 2 == 0 else lR, float(slv._elem_inv_J[er]))

            # 2. Boundary faces of bucket b
            for e, f, bc_id in self.intra_bnd[b]:
                p = int(slv.orders[e])
                line, lL, lR, _ = slv._ops(p)
                ql = _extract_face(states[e], f) if is_gll else _interp_face(states[e], f, line.rL, line.rR)
                n_sJ = slv._face_n_sJ(e, f)
                sJ = np.maximum(np.linalg.norm(n_sJ, axis=0), 1e-30)
                n_hat = n_sJ / sJ[None]
                wall_v_eff = (
                    (float(slv.cfg.ground_speed), 0.0, 0.0)
                    if (f == 4 and bc_id == 2 and slv.cfg.ground_speed != 0.0)
                    else slv.cfg.wall_vel
                )
                qr = _bc_ghost_state_batch(
                    ql[None],
                    n_hat[None],
                    bc_id,
                    inlet_vel=slv.cfg.inlet_vel,
                    wall_vel=wall_v_eff,
                    p_out=slv.cfg.p_out,
                )[0]
                psi = _ac_point_flux_sJ(ql, qr, n_sJ, zeta, flux_type)
                ax = f // 2
                Fc = flux_map[e][ax]
                fvol = _extract_face(Fc, f) if is_gll else _interp_face(Fc, f, line.rL, line.rR)
                ns = n_sJ[ax]
                fvol_sJ = fvol * ns[None]
                if use_visc and vg_map[e] is not None:
                    g_f = _extract_face(vg_map[e][ax], f) if is_gll else _interp_face(vg_map[e][ax], f, line.rL, line.rR)
                    if use_les and nu_map[e] is not None:
                        nu_f = _extract_face(nu_map[e][None], f)[0] if is_gll else _interp_face(nu_map[e][None], f, line.rL, line.rR)[0]
                    else:
                        nu_f = nu
                    tau_v = nu_f * float((p + 1) ** 2) / max(float(slv._elem_dxyz[e, ax]), 1e-12)
                    psi[1:4] += -g_f * ns[None] + tau_v * (ql[1:4] - qr[1:4]) * sJ[None]
                    fvol_sJ[1:4] += -g_f * ns[None]
                _add_face_lift(rhs_map[e], f, psi - fvol_sJ, lL if f % 2 == 0 else lR, float(slv._elem_inv_J[e]))

            # 3. Intra-bucket mortar faces
            for ec, fc, ef, ff, sa, sb, is_h in self.intra_mortar[b]:
                self._eval_mortar_pair(ec, fc, ef, ff, sa, sb, is_h, states, flux_map, vg_map, nu_map, rhs_map)

        # 4. Cross-bucket faces where b is the FINE side: update fine RHS & deposit Riemann flux into coarse phi_accum
        for el, fl, er, fr, is_el_fine in self.cross_conf[b]:
            p = int(slv.orders[el])
            line, lL, lR, _ = slv._ops(p)
            ul, ur = states[el], states[er]
            ql = _extract_face(ul, fl) if is_gll else _interp_face(ul, fl, line.rL, line.rR)
            qr = _extract_face(ur, fr) if is_gll else _interp_face(ur, fr, line.rL, line.rR)
            n_sJ = slv._face_n_sJ(el, fl)
            psi = _ac_point_flux_sJ(ql, qr, n_sJ, zeta, flux_type)
            ax = fl // 2
            ns_l = n_sJ[ax]
            if use_visc and vg_map[el] is not None and vg_map[er] is not None:
                gl_f = _extract_face(vg_map[el][ax], fl) if is_gll else _interp_face(vg_map[el][ax], fl, line.rL, line.rR)
                gr_f = _extract_face(vg_map[er][fr // 2], fr) if is_gll else _interp_face(vg_map[er][fr // 2], fr, line.rL, line.rR)
                sJ = np.maximum(np.abs(ns_l), 1e-30)
                if use_les and nu_map[el] is not None and nu_map[er] is not None:
                    nl_f = _extract_face(nu_map[el][None], fl)[0] if is_gll else _interp_face(nu_map[el][None], fl, line.rL, line.rR)[0]
                    nr_f = _extract_face(nu_map[er][None], fr)[0] if is_gll else _interp_face(nu_map[er][None], fr, line.rL, line.rR)[0]
                    nu_face = 0.5 * (nl_f + nr_f)
                else:
                    nu_face = nu
                tau_v = nu_face * float((p + 1) ** 2) / max(float(slv._elem_dxyz[el, ax]), 1e-12)
                psi[1:4] += -0.5 * (gl_f + gr_f) * ns_l[None] + tau_v * (ql[1:4] - qr[1:4]) * sJ[None]

            e_f, f_f, e_c, f_c = (el, fl, er, fr) if is_el_fine else (er, fr, el, fl)
            Fc_f = flux_map[e_f][f_f // 2]
            fvol_f = _extract_face(Fc_f, f_f) if is_gll else _interp_face(Fc_f, f_f, line.rL, line.rR)
            ns_f = slv._face_n_sJ(e_f, f_f)[f_f // 2]
            fvol_f_sJ = fvol_f * ns_f[None]
            if use_visc and vg_map[e_f] is not None:
                gf_v = _extract_face(vg_map[e_f][f_f // 2], f_f) if is_gll else _interp_face(vg_map[e_f][f_f // 2], f_f, line.rL, line.rR)
                fvol_f_sJ[1:4] += -gf_v * ns_f[None]
            psi_f = psi if is_el_fine else (-psi)
            psi_c = (-psi) if is_el_fine else psi
            _add_face_lift(rhs_map[e_f], f_f, psi_f - fvol_f_sJ, lL if f_f % 2 == 0 else lR, float(slv._elem_inv_J[e_f]))
            _add_face_lift(phi_accum[e_c], f_c, stage_wt_dt * psi_c, lL if f_c % 2 == 0 else lR, float(slv._elem_inv_J[e_c]))

        for ec, fc, ef, ff, sa, sb, is_h, is_ec_fine in self.cross_mortar[b]:
            self._eval_cross_mortar_pair(
                ec, fc, ef, ff, sa, sb, is_h, is_ec_fine,
                states, flux_map, vg_map, nu_map, rhs_map, phi_accum, stage_wt_dt
            )

        # 5. Cross-bucket faces where b is the COARSE side: subtract own volume flux so div cancels identically
        for el, fl, er, fr, is_el_fine in self.cross_conf_coarse[b]:
            e_c, f_c = (er, fr) if is_el_fine else (el, fl)
            p = int(slv.orders[e_c])
            line, lL, lR, _ = slv._ops(p)
            Fc_c = flux_map[e_c][f_c // 2]
            fvol_c = _extract_face(Fc_c, f_c) if is_gll else _interp_face(Fc_c, f_c, line.rL, line.rR)
            ns_c = slv._face_n_sJ(e_c, f_c)[f_c // 2]
            fvol_c_sJ = fvol_c * ns_c[None]
            if use_visc and vg_map[e_c] is not None:
                gc_v = _extract_face(vg_map[e_c][f_c // 2], f_c) if is_gll else _interp_face(vg_map[e_c][f_c // 2], f_c, line.rL, line.rR)
                fvol_c_sJ[1:4] += -gc_v * ns_c[None]
            _add_face_lift(rhs_map[e_c], f_c, -fvol_c_sJ, lL if f_c % 2 == 0 else lR, float(slv._elem_inv_J[e_c]))

        for ec, fc, ef, ff, sa, sb, is_h, is_ec_fine in self.cross_mortar_coarse[b]:
            e_c, f_c = (ef, ff) if is_ec_fine else (ec, fc)
            pc, pf = int(slv.orders[ec]), int(slv.orders[ef])
            lc, lLc, lRc, _ = slv._ops(pc)
            lf, lLf, lRf, _ = slv._ops(pf)
            opa_c, opa_f = slv._h_mortar(pc, pf, sa) if is_h else slv._p_mortar(pc, pf)
            opb_c, opb_f = slv._h_mortar(pc, pf, sb) if is_h else (opa_c, opa_f)
            if e_c == ec:
                l_c, lL_c, lR_c, opa, opb = lc, lLc, lRc, opa_c, opb_c
            else:
                l_c, lL_c, lR_c, opa, opb = lf, lLf, lRf, opa_f, opb_f
            Fc_c = flux_map[e_c][f_c // 2]
            fvol_c = _extract_face(Fc_c, f_c) if is_gll else _interp_face(Fc_c, f_c, l_c.rL, l_c.rR)
            ns_c = slv._face_n_sJ(e_c, f_c)[f_c // 2]
            fvol_c_sJ = fvol_c * ns_c[None]
            if use_visc and vg_map[e_c] is not None:
                gc_v = _extract_face(vg_map[e_c][f_c // 2], f_c) if is_gll else _interp_face(vg_map[e_c][f_c // 2], f_c, l_c.rL, l_c.rR)
                fvol_c_sJ[1:4] += -gc_v * ns_c[None]
            if is_ec_fine:
                fvol_c_sub = fvol_c_sJ
            else:
                fvol_c_sub = compat.amr_mortar.apply_mortar_2d(
                    opa.P_m2e, opb.P_m2e, compat.amr_mortar.apply_mortar_2d(opa.P_e2m, opb.P_e2m, fvol_c_sJ)
                )
            _add_face_lift(rhs_map[e_c], f_c, -fvol_c_sub, lL_c if f_c % 2 == 0 else lR_c, float(slv._elem_inv_J[e_c]))

        return rhs_map

    def _mortar_fluxes(
        self,
        ec: int, fc: int, ef: int, ff: int, sa: int, sb: int, is_h: bool,
        states: list[np.ndarray],
        flux_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
        vg_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray] | None],
        nu_map: dict[int, np.ndarray | None],
    ):
        slv = self.solver
        zeta, nu, flux_type = slv.cfg.zeta, slv.cfg.nu, slv.cfg.flux_type
        is_gll = slv.cfg.node_type == "lobatto"
        use_visc = (nu > 0.0) or (vg_map[ec] is not None)
        use_les = (nu_map[ec] is not None)
        pc, pf = int(slv.orders[ec]), int(slv.orders[ef])
        lc, lLc, lRc, _ = slv._ops(pc)
        lf, lLf, lRf, _ = slv._ops(pf)
        opa_c, opa_f = slv._h_mortar(pc, pf, sa) if is_h else slv._p_mortar(pc, pf)
        opb_c, opb_f = slv._h_mortar(pc, pf, sb) if is_h else (opa_c, opa_f)
        ql = _extract_face(states[ec], fc) if is_gll else _interp_face(states[ec], fc, lc.rL, lc.rR)
        qr = _extract_face(states[ef], ff) if is_gll else _interp_face(states[ef], ff, lf.rL, lf.rR)
        ns_c = slv._face_n_sJ(ec, fc)
        qm_l = compat.amr_mortar.apply_mortar_2d(opa_c.P_e2m, opb_c.P_e2m, ql)
        qm_r = compat.amr_mortar.apply_mortar_2d(opa_f.P_e2m, opb_f.P_e2m, qr)
        ns_m = compat.amr_mortar.apply_mortar_2d(opa_c.P_e2m, opb_c.P_e2m, ns_c)
        psi_m = _ac_point_flux_sJ(qm_l, qm_r, ns_m, zeta, flux_type)
        if use_visc and vg_map[ec] is not None and vg_map[ef] is not None:
            ax = fc // 2
            gc_f = _extract_face(vg_map[ec][ax], fc) if is_gll else _interp_face(vg_map[ec][ax], fc, lc.rL, lc.rR)
            gf_f = _extract_face(vg_map[ef][ff // 2], ff) if is_gll else _interp_face(vg_map[ef][ff // 2], ff, lf.rL, lf.rR)
            gc_m = compat.amr_mortar.apply_mortar_2d(opa_c.P_e2m, opb_c.P_e2m, gc_f)
            gf_m = compat.amr_mortar.apply_mortar_2d(opa_f.P_e2m, opb_f.P_e2m, gf_f)
            ns_m_s = ns_m[ax]
            sJ_m = np.maximum(np.abs(ns_m_s), 1e-30)
            h_n = min(float(slv._elem_dxyz[ec, ax]), float(slv._elem_dxyz[ef, ax]))
            if use_les and nu_map[ec] is not None and nu_map[ef] is not None:
                nc_f = _extract_face(nu_map[ec][None], fc)[0] if is_gll else _interp_face(nu_map[ec][None], fc, lc.rL, lc.rR)[0]
                nf_f = _extract_face(nu_map[ef][None], ff)[0] if is_gll else _interp_face(nu_map[ef][None], ff, lf.rL, lf.rR)[0]
                nu_m = 0.5 * (float(np.mean(nc_f)) + float(np.mean(nf_f)))
            else:
                nu_m = nu
            tau_v = nu_m * float((max(pc, pf) + 1) ** 2) / max(h_n, 1e-12)
            psi_m[1:4] += -0.5 * (gc_m + gf_m) * ns_m_s[None] + tau_v * (qm_l[1:4] - qm_r[1:4]) * sJ_m[None]

        fl_proj = compat.amr_mortar.apply_mortar_2d(opa_c.P_m2e, opb_c.P_m2e, psi_m)
        fr_proj = compat.amr_mortar.apply_mortar_2d(opa_f.P_m2e, opb_f.P_m2e, psi_m)
        return fl_proj, fr_proj, lc, lLc, lRc, lf, lLf, lRf, opa_c, opb_c, opa_f, opb_f

    def _eval_mortar_pair(self, ec, fc, ef, ff, sa, sb, is_h, states, flux_map, vg_map, nu_map, rhs_map) -> None:
        slv = self.solver
        is_gll = slv.cfg.node_type == "lobatto"
        fl_proj, fr_proj, lc, lLc, lRc, lf, lLf, lRf, opa_c, opb_c, opa_f, opb_f = self._mortar_fluxes(
            ec, fc, ef, ff, sa, sb, is_h, states, flux_map, vg_map, nu_map
        )
        for e, f, proj, line, lL, lR, opa, opb, sgn, use_sub in (
            (ec, fc, fl_proj, lc, lLc, lRc, opa_c, opb_c, 1.0, True),
            (ef, ff, -fr_proj, lf, lLf, lRf, opa_f, opb_f, 1.0, False),
        ):
            ax = f // 2
            fvol = _extract_face(flux_map[e][ax], f) if is_gll else _interp_face(flux_map[e][ax], f, line.rL, line.rR)
            ns = slv._face_n_sJ(e, f)[ax]
            fvol_sJ = fvol * ns[None]
            if vg_map[e] is not None:
                g_v = _extract_face(vg_map[e][ax], f) if is_gll else _interp_face(vg_map[e][ax], f, line.rL, line.rR)
                fvol_sJ[1:4] += -g_v * ns[None]
            fvol_out = (
                compat.amr_mortar.apply_mortar_2d(
                    opa.P_m2e, opb.P_m2e, compat.amr_mortar.apply_mortar_2d(opa.P_e2m, opb.P_e2m, fvol_sJ)
                )
                if use_sub
                else fvol_sJ
            )
            _add_face_lift(rhs_map[e], f, sgn * proj - fvol_out, lL if f % 2 == 0 else lR, float(slv._elem_inv_J[e]))

    def _eval_cross_mortar_pair(
        self, ec, fc, ef, ff, sa, sb, is_h, is_ec_fine,
        states, flux_map, vg_map, nu_map, rhs_map, phi_accum, stage_wt_dt
    ) -> None:
        slv = self.solver
        is_gll = slv.cfg.node_type == "lobatto"
        fl_proj, fr_proj, lc, lLc, lRc, lf, lLf, lRf, opa_c, opb_c, opa_f, opb_f = self._mortar_fluxes(
            ec, fc, ef, ff, sa, sb, is_h, states, flux_map, vg_map, nu_map
        )
        if is_ec_fine:
            e_f, f_f, proj_f, line_f, lL_f, lR_f, opa_fine, opb_fine = ec, fc, fl_proj, lc, lLc, lRc, opa_c, opb_c
            e_c, f_c, proj_c, lL_c, lR_c = ef, ff, -fr_proj, lLf, lRf
        else:
            e_f, f_f, proj_f, line_f, lL_f, lR_f, opa_fine, opb_fine = ef, ff, -fr_proj, lf, lLf, lRf, opa_f, opb_f
            e_c, f_c, proj_c, lL_c, lR_c = ec, fc, fl_proj, lLc, lRc

        ax = f_f // 2
        fvol = _extract_face(flux_map[e_f][ax], f_f) if is_gll else _interp_face(flux_map[e_f][ax], f_f, line_f.rL, line_f.rR)
        ns = slv._face_n_sJ(e_f, f_f)[ax]
        fvol_sJ = fvol * ns[None]
        if vg_map[e_f] is not None:
            g_v = _extract_face(vg_map[e_f][ax], f_f) if is_gll else _interp_face(vg_map[e_f][ax], f_f, line_f.rL, line_f.rR)
            fvol_sJ[1:4] += -g_v * ns[None]
        fvol_out = (
            compat.amr_mortar.apply_mortar_2d(
                opa_fine.P_m2e, opb_fine.P_m2e, compat.amr_mortar.apply_mortar_2d(opa_fine.P_e2m, opb_fine.P_e2m, fvol_sJ)
            )
            if is_ec_fine
            else fvol_sJ
        )
        _add_face_lift(rhs_map[e_f], f_f, proj_f - fvol_out, lL_f if f_f % 2 == 0 else lR_f, float(slv._elem_inv_J[e_f]))
        _add_face_lift(phi_accum[e_c], f_c, stage_wt_dt * proj_c, lL_c if f_c % 2 == 0 else lR_c, float(slv._elem_inv_J[e_c]))

    def _step_single_bucket(self, b: int, states: list[np.ndarray], phi_accum: dict[int, np.ndarray]) -> None:
        slv = self.solver
        dt_b = self.dt_bucket[b]
        act = self.bucket_elems[b].tolist()
        if not act:
            return

        # Incoming time-integrated Riemann flux from finer level (b-1), already integrated over dt_b
        phi_in = {e: phi_accum[e] / dt_b for e in act if e in phi_accum}
        u0 = {e: states[e].copy() for e in act}

        def _apply_brink(e: int, u_cand: np.ndarray) -> np.ndarray:
            if not slv._has_brinkman or slv._elem_sigma[e] is None:
                return u_cand
            sig = slv._elem_sigma[e]
            ds = dt_b * sig
            out = u_cand.copy()
            out[1:4] = (out[1:4] + ds[None] * slv._elem_solid_vel[e]) / (1.0 + ds[None])
            return out

        if self.order == 2:
            # Stage 1 (weight 0.5 * dt_b into coarser bucket)
            r1 = self._eval_bucket_rhs(b, states, phi_accum, 0.5 * dt_b)
            for e in act:
                rhs_tot = r1[e] + phi_in.get(e, 0.0)
                states[e] = _apply_brink(e, u0[e] + dt_b * rhs_tot)
            # Stage 2 (weight 0.5 * dt_b into coarser bucket)
            r2 = self._eval_bucket_rhs(b, states, phi_accum, 0.5 * dt_b)
            for e in act:
                rhs_tot = r2[e] + phi_in.get(e, 0.0)
                states[e] = _apply_brink(e, 0.5 * u0[e] + 0.5 * (states[e] + dt_b * rhs_tot))
        else:
            # SSP-RK3 weights: 1/6, 1/6, 2/3
            r1 = self._eval_bucket_rhs(b, states, phi_accum, (1.0 / 6.0) * dt_b)
            for e in act:
                states[e] = _apply_brink(e, u0[e] + dt_b * (r1[e] + phi_in.get(e, 0.0)))
            r2 = self._eval_bucket_rhs(b, states, phi_accum, (1.0 / 6.0) * dt_b)
            for e in act:
                states[e] = _apply_brink(e, 0.75 * u0[e] + 0.25 * (states[e] + dt_b * (r2[e] + phi_in.get(e, 0.0))))
            r3 = self._eval_bucket_rhs(b, states, phi_accum, (2.0 / 3.0) * dt_b)
            for e in act:
                states[e] = _apply_brink(
                    e, (1.0 / 3.0) * u0[e] + (2.0 / 3.0) * (states[e] + dt_b * (r3[e] + phi_in.get(e, 0.0)))
                )

        for e in act:
            if e in phi_accum:
                phi_accum[e].fill(0.0)

    def _advance_level(self, lvl: int, states: list[np.ndarray], phi_accum: dict[int, np.ndarray]) -> None:
        if lvl > 0:
            self._advance_level(lvl - 1, states, phi_accum)
            self._advance_level(lvl - 1, states, phi_accum)
        self._step_single_bucket(lvl, states, phi_accum)

    def _alloc_phi_accum(self) -> dict[int, np.ndarray]:
        slv = self.solver
        return {
            e: np.zeros_like(slv.states[e]) for e in range(slv.n_elem) if int(self.elem_bucket[e]) > 0
        }

    def step_macro(self, n_macro: int = 1) -> LTSStats:
        """Advance ``n_macro`` macro steps of size ``dt_macro = 2^(B_max) * dt_min``."""
        slv = self.solver
        slv.sync_cuda_to_host()
        if (
            self._built_topology_version != int(getattr(slv, "topology_version", 0))
            or self._topology_signature() != self._topo_sig
        ):
            self.rebucket(force=True, reason="topology_changed")
        stages = 2 if self.order == 2 else 3
        phi_accum = self._alloc_phi_accum()
        for _ in range(int(n_macro)):
            if (
                self._built_topology_version != int(getattr(slv, "topology_version", 0))
                or self._topology_signature() != self._topo_sig
            ):
                self.rebucket(force=True, reason="topology_changed")
                phi_accum = self._alloc_phi_accum()
            elif self.auto_rebucket and self.rebucket(force=False):
                phi_accum = self._alloc_phi_accum()
            self._advance_level(self.max_b, slv.states, phi_accum)
            slv.mark_host_dirty()
            self.macro_steps += 1
            slv.time_s += self.dt_macro
            slv.step_count += 1
            self._equiv_global_evals += (1 << self.max_b) * stages * int(slv.n_elem)
            if self.auto_rebucket and self.rebucket(force=False):
                phi_accum = self._alloc_phi_accum()
        if str(slv.cfg.backend).lower() == "cuda":
            slv._ensure_cuda_handle()
            slv.sync_host_to_cuda(force=True)
        return self.stats()

    def total_conserved(self) -> np.ndarray:
        """Compute exact discrete conserved integral ``sum_e J_e sum w_ijk U_e``."""
        slv = self.solver
        slv.sync_cuda_to_host()
        tot = np.zeros(slv.cfg.n_var, dtype=np.float64)
        for e in range(slv.n_elem):
            p = int(slv.orders[e])
            line, _, _, _ = slv._ops(p)
            w = line.weights
            w3 = w[:, None, None] * w[None, :, None] * w[None, None, :]
            J_e = 1.0 / max(float(slv._elem_inv_J[e]), 1e-30)
            tot += J_e * np.einsum("ijk,vijk->v", w3, slv.states[e])
        return tot

    def stats(self) -> LTSStats:
        return LTSStats(
            macro_steps=int(self.macro_steps),
            n_buckets=int(self.n_buckets),
            bucket_counts={b: int(len(arr)) for b, arr in enumerate(self.bucket_elems)},
            dt_min=float(self.dt_min),
            dt_macro=float(self.dt_macro),
            elem_rhs_evals=int(self.elem_rhs_evals),
            equiv_global_evals=int(self._equiv_global_evals),
            algorithmic_speedup=round(
                float(self._equiv_global_evals) / max(float(self.elem_rhs_evals), 1.0), 3
            ),
            rebucket_count=int(self._rebucket_count),
            last_rebucket_reason=str(self._last_rebucket_reason),
            topology_rebuilds=int(self._topology_rebuilds),
            backend_used=str(self._backend_used),
            subset_rhs_calls=int(self._subset_rhs_calls),
            host_device_bytes=int(self._host_device_bytes),
        )
