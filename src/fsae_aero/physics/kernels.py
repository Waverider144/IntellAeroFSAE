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
