"""Batched host exchange with the CPU or CUDA extension."""

import ctypes as ct
import numpy as np
from ..compat import extension


def evaluate(kind, rows, rho, mu, *, mode=0, cuda=False, precision="f64"):
    name, width, outputs = {
        "geom": ("fsae_cutcell_geom_vjp", 18, 9),
        "sink": ("fsae_darcy_forchheimer_sink", 9, 3),
        "wall": ("fsae_wall_law_ac_fr_rhs", 4, 4),
        "offwall": ("fsae_offwall_wall_model", 8, 4),
    }[kind]
    data = np.ascontiguousarray(
        rows, dtype={"f64": np.float64, "f32": np.float32}[precision]
    )
    if (
        data.ndim != 2
        or data.shape[1] != width
        or len(data) > 2**31 - 1
        or mode not in range(4 if kind == "offwall" else 2)
    ):
        raise ValueError("invalid kernel input shape or mode")
    if kind in ("wall", "offwall") and np.any(data[:, 3 if kind == "wall" else 6] <= 0):
        raise ValueError("wall distance must be positive")
    lib = extension()
    if cuda and not lib.fsae_cuda_enabled():
        raise RuntimeError("Rebuild fsae_ext with FSAE_CUDA=ON")
    fn = getattr(
        lib, name + ("_cuda" if cuda else "") + ("_f32" if precision == "f32" else "")
    )
    fn.argtypes = [
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_void_p,
        ct.c_void_p,
    ]
    out = np.empty((len(data), outputs), dtype=data.dtype)
    rc = fn(len(data), mode, rho, mu, data.ctypes.data, out.ctypes.data)
    if rc:
        raise RuntimeError(f"{name} failed with code {rc}")
    return out


def offwall_wall_model(
    velocity,
    normal,
    distance,
    rho,
    mu,
    *,
    wall_velocity=0.0,
    law="spalding",
    dp_ds=None,
    **opts,
):
    """Return shear on the fluid and y+ for each off-wall sample."""
    slip = np.asarray(velocity) - wall_velocity
    n = len(slip)
    mode = {"spalding": 0, "reichardt": 1}[law]
    rows = np.column_stack(
        (
            slip,
            np.broadcast_to(normal, (n, 3)),
            np.broadcast_to(distance, n),
            np.broadcast_to(0.0 if dp_ds is None else dp_ds, n),
        )
    )
    return evaluate(
        "offwall", rows, rho, mu, mode=mode + 2 * (dp_ds is not None), **opts
    )


def _srd(
    kind, field, graph, *, precision="f64", cuda=False, gradients=None, centroids=None
):
    """Optional neighborhood gradients have shape (cells, variables, 3)."""
    data = np.ascontiguousarray(
        field, dtype={"f64": np.float64, "f32": np.float32}[precision]
    )
    n = graph.M.shape[0]
    if data.ndim not in (1, 2) or len(data) != n or not n or data.size >= 2**31:
        raise ValueError("invalid SRD field")
    lib = extension()
    if cuda and not lib.fsae_cuda_enabled():
        raise RuntimeError("Rebuild fsae_ext with FSAE_CUDA=ON")
    fn = getattr(
        lib,
        "fsae_"
        + kind
        + "_srd_step"
        + ("_cuda" if cuda else "")
        + ("_f32" if precision == "f32" else ""),
    )
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4
    out = np.empty_like(data)
    rc = fn(
        n,
        data.size // n,
        graph.M.nnz,
        graph.packed.ctypes.data,
        graph.weights.ctypes.data,
        data.ctypes.data,
        out.ctypes.data,
    )
    if rc:
        raise RuntimeError(f"{kind} SRD failed with code {rc}")
    if gradients is not None:
        xyz = np.asarray(centroids, float)
        grad = np.asarray(gradients, float)
        if xyz.shape != (n, 3) or grad.shape != (n, data.size // n, 3):
            raise ValueError("invalid reconstruction coordinates or gradients")
        # Expand about each merged volume centroid. The weighted first
        # moment vanishes, so this correction preserves the volume integral.
        rows, cols = graph.M.nonzero()
        use = (np.diff(graph.M.indptr)[rows] > 1) & (graph.V_hat[rows] > 0)
        i, j = rows[use], cols[use]
        center = (graph.M @ (xyz * graph.weights[:, None]))[i] / graph.V_hat[i, None]
        correction = np.einsum("ivk,ik->iv", grad[i], xyz[j] - center)
        np.add.at(out.reshape(n, -1), j, correction / graph.N[j, None])
    return out


def weighted_srd_step(state, graph, **opts):
    return _srd("weighted", state, graph, **opts)


def delta_srd_step(increment, graph, **opts):
    return _srd("delta", increment, graph, **opts)


def _ac_faces(faces, metrics, state, c, nu, dissipation, fourth=False):
    """Integrated interior flux residual. State columns are p/rho,u,v,w."""
    state = np.ascontiguousarray(state, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    metrics = np.ascontiguousarray(metrics, dtype=np.float64)
    if (
        state.ndim != 2
        or state.shape[1] != 4
        or faces.ndim != 2
        or faces.shape[1] != 3
        or metrics.shape != faces.shape
        or not (c > 0.0 and nu >= 0.0 and dissipation >= 0.0)
    ):
        raise ValueError("invalid AC arrays")
    if len(faces):
        if (
            np.any(faces[:, :2] < 0)
            or np.any(faces[:, :2] >= len(state))
            or np.any((np.abs(faces[:, 2]) < 1) | (np.abs(faces[:, 2]) > 3))
            or np.any(metrics[:, 1] <= 0)
        ):
            raise ValueError("invalid AC face indices, axis, or spacing")
    rhs = np.zeros_like(state)
    fn = extension().fsae_ac_faces
    fn.argtypes = [ct.c_int] + [ct.c_double] * 3 + [ct.c_void_p] * 5
    fn.restype = None
    work = np.zeros_like(state) if fourth else None
    fn(
        len(faces),
        c,
        nu,
        dissipation,
        faces.ctypes.data,
        metrics.ctypes.data,
        state.ctypes.data,
        rhs.ctypes.data,
        work.ctypes.data if fourth else None,
    )
    return rhs


def fsae_cutcell_geom_vjp(surface, mesh, *, cuda=False, precision="f64", **seeds):
    """Return per-triangle corner cotangents for a fixed Cartesian root."""
    from ..geometry.sensitivity import CutCellVJP

    return CutCellVJP(surface, mesh, cuda=cuda, precision=precision)(**seeds)


def offwall_wall_model_cuda_dev(
    d_rows, d_out, rho, mu, *, law="spalding", dp_ds=False, stream=0
):
    """Launch offwall64_kernel directly on CuPy device arrays with zero cudaMalloc/H2D."""
    n = int(len(d_rows))
    if not n:
        return
    lib = extension()
    if not lib.fsae_cuda_enabled():
        raise RuntimeError("Rebuild fsae_ext with FSAE_CUDA=ON")
    fn = lib.fsae_offwall_wall_model_cuda_dev
    fn.argtypes = [
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    mode = {"spalding": 0, "reichardt": 1}[law] + (2 if dp_ds else 0)
    rc = fn(n, mode, float(rho), float(mu), int(d_rows.data.ptr), int(d_out.data.ptr), int(stream))
    if rc:
        raise RuntimeError(f"fsae_offwall_wall_model_cuda_dev failed with code {rc}")


def ac_faces_cuda_dev(
    d_faces, d_metrics, d_state, d_rhs, c, nu, dissipation, d_filter=None, *, stream=0
):
    """Launch fsae_ac_faces_cuda_dev directly on CuPy device arrays with zero H2D/D2H."""
    nf = int(len(d_faces))
    if not nf:
        return
    lib = extension()
    if not lib.fsae_cuda_enabled():
        raise RuntimeError("Rebuild fsae_ext with FSAE_CUDA=ON")
    fn = lib.fsae_ac_faces_cuda_dev
    fn.argtypes = [
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    flt_ptr = int(d_filter.data.ptr) if d_filter is not None else 0
    rc = fn(
        nf,
        float(c),
        float(nu),
        float(dissipation),
        int(d_faces.data.ptr),
        int(d_metrics.data.ptr),
        int(d_state.data.ptr),
        int(d_rhs.data.ptr),
        flt_ptr,
        int(stream),
    )
    if rc:
        raise RuntimeError(f"fsae_ac_faces_cuda_dev failed with code {rc}")


def ac_boundary_cuda_dev(
    d_bnd_ids, d_bnd_area, d_bnd_fcode, d_state, d_rhs, farfield, speed, c, *, stream=0
):
    """Fused boundary flux kernel across all 6 faces on device pointers."""
    nb = int(len(d_bnd_ids))
    if not nb:
        return
    lib = extension()
    fn = lib.fsae_ac_boundary_cuda_dev
    fn.argtypes = [
        ct.c_int, ct.c_int, ct.c_double, ct.c_double,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ]
    fn.restype = ct.c_int
    rc = fn(
        nb, int(bool(farfield)), float(speed), float(c),
        int(d_bnd_ids.data.ptr), int(d_bnd_area.data.ptr), int(d_bnd_fcode.data.ptr),
        int(d_state.data.ptr), int(d_rhs.data.ptr), int(stream),
    )
    if rc:
        raise RuntimeError(f"fsae_ac_boundary_cuda_dev failed with code {rc}")


def wm_gather_cuda_dev(
    d_ref_cells, d_ref_weights, d_state, d_wm_in, *, k_nn=0, ground_speed=0.0, stream=0
):
    """Gather WM-IBM reference velocities or ground slip directly into d_wm_in[:, :3]."""
    n = int(len(d_wm_in))
    if not n:
        return
    lib = extension()
    fn = lib.fsae_wm_gather_cuda_dev
    fn.argtypes = [
        ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_void_p, ct.c_double, ct.c_void_p,
    ]
    fn.restype = ct.c_int
    rw_ptr = int(d_ref_weights.data.ptr) if d_ref_weights is not None else 0
    rc = fn(
        n, int(k_nn), int(d_ref_cells.data.ptr), rw_ptr,
        int(d_state.data.ptr), int(d_wm_in.data.ptr), float(ground_speed), int(stream),
    )
    if rc:
        raise RuntimeError(f"fsae_wm_gather_cuda_dev failed with code {rc}")


def wm_scatter_cuda_dev(d_cell_ids, d_scale, d_out, d_rhs, *, stream=0):
    """Scatter-add offwall shear * scale directly into d_rhs[cell_ids, 1:4]."""
    n = int(len(d_cell_ids))
    if not n:
        return
    lib = extension()
    fn = lib.fsae_wm_scatter_cuda_dev
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    rc = fn(
        n, int(d_cell_ids.data.ptr), int(d_scale.data.ptr),
        int(d_out.data.ptr), int(d_rhs.data.ptr), int(stream),
    )
    if rc:
        raise RuntimeError(f"fsae_wm_scatter_cuda_dev failed with code {rc}")


def ibm_rk3_stage_cuda_dev(
    n_own, d_base, d_rhs, d_scale, d_denom_inv, d_brink_target, d_out,
    *, d_blend_state=None, blend_alpha=1.0, stream=0,
):
    """Fused implicit Brinkman + RK3 stage update on owned cells."""
    if not n_own:
        return
    lib = extension()
    fn = lib.fsae_ibm_rk3_stage_cuda_dev
    fn.argtypes = [
        ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_void_p, ct.c_void_p, ct.c_double, ct.c_void_p, ct.c_void_p,
    ]
    fn.restype = ct.c_int
    b_ptr = int(d_blend_state.data.ptr) if d_blend_state is not None else 0
    rc = fn(
        int(n_own), int(d_base.data.ptr), int(d_rhs.data.ptr), int(d_scale.data.ptr),
        int(d_denom_inv.data.ptr), int(d_brink_target.data.ptr),
        b_ptr, float(blend_alpha), int(d_out.data.ptr), int(stream),
    )
    if rc:
        raise RuntimeError(f"fsae_ibm_rk3_stage_cuda_dev failed with code {rc}")


def cutcell_wall_scale_cuda_dev(
    d_state, d_wall, d_wall_an, d_scale, d_srd_w, d_rhs, d_weighted, *, stream=0
):
    """Fused CutCell wall add, wall-pressure force, scale, and SRD weight pre-multiply."""
    n_tot = int(len(d_state))
    if not n_tot:
        return
    lib = extension()
    fn = lib.fsae_cutcell_wall_scale_cuda_dev
    fn.argtypes = [ct.c_int] + [ct.c_void_p] * 8
    fn.restype = ct.c_int
    rc = fn(
        n_tot, int(d_state.data.ptr), int(d_wall.data.ptr), int(d_wall_an.data.ptr),
        int(d_scale.data.ptr), int(d_srd_w.data.ptr), int(d_rhs.data.ptr),
        int(d_weighted.data.ptr), int(stream),
    )
    if rc:
        raise RuntimeError(f"fsae_cutcell_wall_scale_cuda_dev failed with code {rc}")


def cutcell_srd_post_cuda_dev(d_vhat_inv, d_q_buf, *, stream=0):
    """In-place V_hat inverse scaling between M and M^T SRD passes (handles C or F layout)."""
    n_tot = int(len(d_q_buf))
    if not n_tot:
        return
    rs = int(d_q_buf.strides[0] // d_q_buf.itemsize)
    cs = int(d_q_buf.strides[1] // d_q_buf.itemsize)
    lib = extension()
    fn = lib.fsae_cutcell_srd_post_cuda_dev
    fn.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    rc = fn(n_tot, rs, cs, int(d_vhat_inv.data.ptr), int(d_q_buf.data.ptr), int(stream))
    if rc:
        raise RuntimeError(f"fsae_cutcell_srd_post_cuda_dev failed with code {rc}")


def cutcell_rk3_update_cuda_dev(
    n_own, d_state, d_s_prev, d_inc, d_n_inv, stage_mode, d_out, *, stream=0
):
    """Fused CutCell N_inv scaling + RK3 stage update on owned cells (handles C or F inc)."""
    if not n_own:
        return
    rs = int(d_inc.strides[0] // d_inc.itemsize)
    cs = int(d_inc.strides[1] // d_inc.itemsize)
    lib = extension()
    fn = lib.fsae_cutcell_rk3_update_cuda_dev
    fn.argtypes = [
        ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_int, ct.c_void_p, ct.c_void_p,
    ]
    fn.restype = ct.c_int
    s_ptr = int(d_state.data.ptr) if d_state is not None else 0
    sp_ptr = int(d_s_prev.data.ptr) if d_s_prev is not None else 0
    rc = fn(
        int(n_own), rs, cs, s_ptr, sp_ptr, int(d_inc.data.ptr), int(d_n_inv.data.ptr),
        int(stage_mode), int(d_out.data.ptr), int(stream),
    )
    if rc:
        raise RuntimeError(f"fsae_cutcell_rk3_update_cuda_dev failed with code {rc}")


def mrf_coriolis_cuda_dev(d_cell_ids, d_vol, d_omega, d_state, d_rhs, *, stream=0):
    """Apply conservative MRF Coriolis sink -vol * (omega x u) directly on d_rhs."""
    n_mrf = int(len(d_cell_ids))
    if not n_mrf:
        return
    lib = extension()
    fn = lib.fsae_mrf_coriolis_cuda_dev
    fn.argtypes = [
        ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p
    ]
    fn.restype = ct.c_int
    rc = fn(
        n_mrf, int(d_cell_ids.data.ptr), int(d_vol.data.ptr), int(d_omega.data.ptr),
        int(d_state.data.ptr), int(d_rhs.data.ptr), int(stream),
    )
    if rc:
        raise RuntimeError(f"fsae_mrf_coriolis_cuda_dev failed with code {rc}")


def porous_implicit_cuda_dev(
    d_cell_ids, d_chi, d_sigma, d_D, d_F, d_body_vel, d_state_prev, dt, nu, d_state_out, *, stream=0
):
    """Exact cell-wise 3x3 analytical block-implicit Darcy-Forchheimer solve on device."""
    n_por = int(len(d_cell_ids))
    if not n_por:
        return
    lib = extension()
    fn = lib.fsae_porous_implicit_cuda_dev
    fn.argtypes = [
        ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_void_p, ct.c_void_p, ct.c_double, ct.c_double, ct.c_void_p, ct.c_void_p,
    ]
    fn.restype = ct.c_int
    rc = fn(
        n_por, int(d_cell_ids.data.ptr), int(d_chi.data.ptr), int(d_sigma.data.ptr),
        int(d_D.data.ptr), int(d_F.data.ptr), int(d_body_vel.data.ptr),
        int(d_state_prev.data.ptr), float(dt), float(nu), int(d_state_out.data.ptr), int(stream),
    )
    if rc:
        raise RuntimeError(f"fsae_porous_implicit_cuda_dev failed with code {rc}")
