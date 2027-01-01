"""Low-level native CPU/CUDA kernel dispatch helper for geometry and physics modules."""

from __future__ import annotations

import ctypes as ct
import numpy as np

from ..compat import extension


def evaluate(kind, rows, rho, mu, *, mode=0, cuda=False, precision="f64"):
    """Dispatch a batched native host/device evaluation kernel without importing upper layers."""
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
