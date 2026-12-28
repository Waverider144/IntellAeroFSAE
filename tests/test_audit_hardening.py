"""Regression tests for native boundary guards, ingest validation, and Zip-Slip checks."""

from __future__ import annotations

import ctypes as ct
from pathlib import Path

import numpy as np
import pytest

from fsae_aero import compat
from fsae_aero.colab.launch_t4 import build_job
from fsae_aero.geometry import ingest
from fsae_aero.physics import kernels


def test_geom_edge_vjp_parallel_edge_returns_zero():
    rows = np.zeros((2, 18), dtype=np.float64)
    rows[0, :7] = [0.0, 1.0, 2.0, 0.5, 0.0, 3.0, 4.0]
    rows[1, :7] = [2.0, 1.0, 0.0, 0.25, 0.0, 1.0, 0.5]
    for precision in ("f64", "f32"):
        out = kernels.evaluate("geom", rows, 1.0, 1.0, mode=1, precision=precision)
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out[0], 0.0, atol=0.0)


def test_native_srd_zero_cells_noop():
    lib = compat.extension()
    dummy_i = (ct.c_int * 2)(0, 0)
    dummy_d = (ct.c_double * 1)(0.0)
    for name in ("fsae_weighted_srd_step", "fsae_delta_srd_step"):
        fn = getattr(lib, name)
        fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4
        assert fn(0, 4, 0, dummy_i, dummy_d, dummy_d, dummy_d) == 0


def test_ac_faces_rejects_invalid_inputs():
    state = np.zeros((2, 4), dtype=np.float64)
    valid_faces = np.array([[0, 1, 1]], dtype=np.int32)
    valid_metrics = np.array([[0.1, 0.2, 0.01]], dtype=np.float64)
    with pytest.raises(ValueError, match="invalid AC"):
        kernels._ac_faces(valid_faces, valid_metrics, state, 0.0, 1.5e-5, 0.5)
    with pytest.raises(ValueError, match="invalid AC"):
        kernels._ac_faces(np.array([[0, 1, 0]], dtype=np.int32), valid_metrics, state, 2.0, 1.5e-5, 0.5)
    with pytest.raises(ValueError, match="invalid AC"):
        kernels._ac_faces(np.array([[0, 1, 4]], dtype=np.int32), valid_metrics, state, 2.0, 1.5e-5, 0.5)
    with pytest.raises(ValueError, match="invalid AC"):
        kernels._ac_faces(valid_faces, np.array([[0.1, 0.0, 0.01]], dtype=np.float64), state, 2.0, 1.5e-5, 0.5)
    with pytest.raises(ValueError, match="invalid AC"):
        kernels._ac_faces(np.array([[0, 2, 1]], dtype=np.int32), valid_metrics, state, 2.0, 1.5e-5, 0.5)


def test_ingest_rejects_truncated_stl_and_invalid_obj_indices(tmp_path):
    bad_stl = tmp_path / "truncated.stl"
    bad_stl.write_bytes(b"\x00" * 40)
    with pytest.raises(ValueError, match="no nondegenerate triangles"):
        ingest.load(bad_stl)

    bad_obj_zero = tmp_path / "zero_idx.obj"
    bad_obj_zero.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n")
    with pytest.raises(ValueError, match="invalid OBJ vertex index"):
        ingest.load(bad_obj_zero)

    bad_obj_oob = tmp_path / "oob_idx.obj"
    bad_obj_oob.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n")
    with pytest.raises(ValueError, match="invalid OBJ vertex index"):
        ingest.load(bad_obj_oob)


def test_launch_t4_emits_zip_slip_guard():
    runtime = Path(compat.intellfoam.__file__).resolve().parents[2]
    script = build_job(runtime, gate="gate0")
    assert "is_relative_to(root)" in script
    assert "Unsafe archive member" in script
