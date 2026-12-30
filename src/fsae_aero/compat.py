"""The only boundary to the upstream Python API and native probe."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import sys

try:
    import intellfoam
    from intellfoam.amr import (
        balance as amr_balance,
        buckets as amr_buckets,
        indicators as amr_indicators,
        mortar as amr_mortar,
        octree,
        solver as amr_solver,
        transfer as amr_transfer,
    )
    from intellfoam.autotune import blind_probe, colab_pack, cost_model, hw_probe, profiles
    from intellfoam.case.check import _estimate_submesh_dofs_vram
    from intellfoam.case import post
    from intellfoam.case.function_objects import (
        EngineeringObject,
        FunctionObjectContext,
        ResidualEarlyStop,
        surface_values,
    )
    from intellfoam.case.schema import DifferentiationConfig
    from intellfoam.expr import ad as expr_ad
    from intellfoam.fr import esfr as fr_esfr, vcjh as fr_vcjh
    from intellfoam.fr.vcjh import (
        VCJHOperatorSpec,
        build_line_operators,
        c_from_eta,
        c_minus,
        eta_from_c,
        make_vcjh_spec,
        vcjh_correction,
    )
    from intellfoam.physics.fluid import dg_turbulence, rotation
    from intellfoam.physics.fluid.slip_bc import wall_function
    from intellfoam.physics.fluid.incompressible_ac import (
        AC_BC_NAME_TO_ID,
        AC_FLUX_NAME_TO_ID,
        CurvedHexDGMesh,
        IncompressibleACHexFR,
        ac_inviscid_flux_xyz,
        ac_riemann_flux,
    )
    from intellfoam.parallel import halo as parallel_halo, partition as parallel_partition
    from intellfoam.solvers import native
    from intellfoam.spaces.mesh_topology import HexMesh
    from intellfoam.timeint import dual_time_pmg
    from intellfoam.timeint.dual_time_pmg import step_rk324_embedded
except ImportError as exc:
    raise RuntimeError(
        "Install the intellfoam>=2.4.0 wheel or add its Python package parent "
        f"to PYTHONPATH. Import failed with {exc}"
    ) from exc

mrf = rotation.mrf


def __getattr__(name):
    if name == "AdjointObjectiveModule":
        from intellfoam.ai.torch_bridge import AdjointObjectiveModule

        return AdjointObjectiveModule
    if name == "SolidSIMPAdjoint":
        from intellfoam.ai.adjoint import SolidSIMPAdjoint

        return SolidSIMPAdjoint
    if name == "dlpack":
        from intellfoam.ai import dlpack

        return dlpack
    if name == "torch_bridge":
        from intellfoam.ai import torch_bridge

        return torch_bridge
    if name == "ai":
        from intellfoam import ai

        return ai
    raise AttributeError(name)


def _default_extension_candidates(platform_name: str | None = None) -> list[Path]:
    """Return platform-ordered candidate paths for the fsae_ext shared library."""
    plat = platform_name or sys.platform
    if plat == "win32":
        return [
            Path("build-ci/Release/fsae_ext.dll"),
            Path("build-ci/fsae_ext.dll"),
            Path("build/Release/fsae_ext.dll"),
            Path("build/fsae_ext.dll"),
            Path("fsae_ext.dll"),
        ]
    if plat == "darwin":
        return [
            Path("build-ci/libfsae_ext.dylib"),
            Path("build/libfsae_ext.dylib"),
            Path("libfsae_ext.dylib"),
        ]
    return [
        Path("build-ci/libfsae_ext.so"),
        Path("build/libfsae_ext.so"),
        Path("libfsae_ext.so"),
    ]


@lru_cache
def extension():
    env_path = os.environ.get("FSAE_EXT")
    if env_path:
        target = Path(env_path).resolve()
    else:
        candidates = _default_extension_candidates()
        found = next((p.resolve() for p in candidates if p.is_file()), None)
        target = found if found is not None else candidates[0].resolve()
    try:
        if sys.platform == "win32" and hasattr(os, "add_dll_directory") and target.parent.is_dir():
            os.add_dll_directory(str(target.parent))
        return ct.CDLL(str(target))
    except OSError as exc:
        raise RuntimeError(
            f"Build fsae_ext or set FSAE_EXT to the shared library. {exc}"
        ) from exc


def linkage():
    report = dict(intellfoam_version=intellfoam.__version__, cuda_available=False)
    try:
        lib = native._load_lib()
        report["probe"] = dict(
            path=str(native._find_probe_lib()),
            loaded=True,
            ac_v3=hasattr(lib, "ir_hex_fr_ns_eval_rhs_v3_f64"),
            cuda_linked=hasattr(lib, "ir_gpu_hex_ac_fr_eval_rhs_v3_f64"),
        )
        report["cuda_available"] = native.cuda_available()
    except (RuntimeError, OSError, AttributeError) as exc:
        report["probe"] = dict(loaded=False, error=str(exc))
    try:
        ext = extension()
        report["fsae_ext"] = dict(
            path=ext._name,
            loaded=True,
            cuda=bool(ext.fsae_cuda_enabled()),
            synth=bool(ext.fsae_synth_linked()),
        )
    except (RuntimeError, AttributeError) as exc:
        report["fsae_ext"] = dict(loaded=False, error=str(exc))
    return report
