"""Batched host exchange with the CPU or CUDA extension."""

import ctypes as ct
import numpy as np
from ..compat import extension


def evaluate(kind, rows, rho, mu, *, mode=0, cuda=False, precision="f64"):
    name, width, outputs = {
        "sink": ("fsae_darcy_forchheimer_sink", 9, 3),
        "wall": ("fsae_wall_law_ac_fr_rhs", 4, 4),
    }[kind]
    data = np.ascontiguousarray(
        rows, dtype={"f64": np.float64, "f32": np.float32}[precision]
    )
    if (
        data.ndim != 2
        or data.shape[1] != width
        or len(data) > 2**31 - 1
        or mode not in (0, 1)
    ):
        raise ValueError("invalid kernel input shape or mode")
    if kind == "wall" and np.any(data[:, 3] <= 0):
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
