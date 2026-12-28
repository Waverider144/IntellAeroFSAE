"""Remote-only T4 gate. Paths below are members of the Colab pack archive."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


def run(*cmd):
    proc = subprocess.run(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if proc.stdout:
        print(proc.stdout, flush=True)
    proc.check_returncode()
    return proc.stdout.strip()


def build():
    nvcc = ["nvcc", "-std=c++17", "-arch=sm_75", "-Xcompiler=-fPIC"]
    run(
        "gcc",
        "-O3",
        "-fPIC",
        "-fopenmp",
        "-ffp-contract=off",
        "-DFSAE_CUDA",
        "-c",
        "app/native/fsae_ext.c",
        "-o",
        "host.o",
    )
    log = run(
        *nvcc,
        "--fmad=false",
        "-Xptxas=-v",
        "-DFSAE_CUDA",
        "-c",
        "app/native/fsae_ext.cu",
        "-o",
        "device.o",
    )
    run(*nvcc, "-shared", "host.o", "device.o", "-lgomp", "-o", "libfsae_ext.so")
    os.environ["FSAE_EXT"] = str(Path("libfsae_ext.so").resolve())
    stats = {}
    for block in log.split("Function properties for ")[1:]:
        match = re.search(r"(sink|wall)(32|64)_kernel", block)
        if match:
            numbers = re.search(
                r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                block,
            )
            assert numbers, block
            stats[match[0]] = dict(
                zip(
                    ("stack_frame", "spill_stores", "spill_loads"),
                    map(int, numbers.groups()),
                )
            )
    assert len(stats) == 4 and all(not any(v.values()) for v in stats.values()), log
    print("Building AC-FR v3 probe", flush=True)
    Path("build-ci").mkdir()
    gcc = ["gcc", "-O2", "-fPIC", "-fopenmp", "-Iinclude", "-c"]
    # Bindings initialize a common probe table, including other CPU physics.
    units = "thermal kinetic hypersonic lts solid em amr_mortar".split()
    run(*gcc, "generated/ir_runtime.c", *[f"src/ir_{unit}.c" for unit in units])
    for unit in ("fluid", "solvers"):
        run(*gcc, "-DIR_ENABLE_CUDA", f"src/ir_{unit}.c")
        run(
            *nvcc,
            "-Iinclude",
            "-DIR_ENABLE_CUDA",
            "-c",
            f"src/ir_{unit}.cu",
            "-o",
            unit + "_cuda.o",
        )
    run(
        *nvcc,
        "-shared",
        *map(str, Path().glob("ir_*.o")),
        "fluid_cuda.o",
        "solvers_cuda.o",
        "-lgomp",
        "-o",
        "build-ci/libintellfoam_probe.so",
    )
    return stats


def parity():
    from ..physics.kernels import evaluate

    rng = np.random.default_rng(29)
    u = rng.uniform(-12, 12, (1025, 3))
    u[0] = 0
    sink = np.column_stack([u, rng.uniform(0, 8, (len(u), 6))])
    wall = np.column_stack([u, rng.uniform(0.00001, 0.012, len(u))])
    errors = {}
    for precision, tol in (("f64", 1e-12), ("f32", 1e-6)):
        for kind, rows, mode in (
            ("sink", sink, 0),
            ("wall", wall, 0),
            ("wall", wall, 1),
        ):

            def call(cuda):
                return evaluate(
                    kind, rows, 1.2, 1.8e-5, cuda=cuda, precision=precision, mode=mode
                )

            error = float(np.max(abs(call(False) - call(True))))
            errors[f"{kind}_{mode}_{precision}"] = error
            assert error <= tol, errors
    return errors


def main():
    gpu = run("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
    assert "T4" in gpu
    stats = build()
    os.chdir("app")
    from .. import compat

    info = compat.linkage()
    assert info["cuda_available"] and info["probe"]["cuda_linked"], info
    local = compat.extension().fsae_local_bytes()
    assert local == 0, local
    errors = parity()
    run("git", "init", "-q")
    run(
        "git",
        "add",
        "src",
        "native",
        "tests",
        "presets",
        "pyproject.toml",
        "CMakeLists.txt",
    )
    tests = run(sys.executable, "-m", "pytest", "-q", "tests")
    result = json.loads(
        run(
            sys.executable,
            "-m",
            "fsae_aero.cli",
            "solve",
            "--backend",
            "cuda",
            "--json",
        )
    )
    data = result["data"]
    k = data["kpis"]
    assert result["ok"] and data["backend"] == "CUDA-FR-AC-v3"
    assert k["CL*A"] < 0 < k["CD*A"] and 0 < k["%Front"] < 100 and k["mdot_rad"] > 0
    card = dict(
        gpu=gpu,
        arch="sm_75",
        intellfoam_version=info["intellfoam_version"],
        ptxas=stats,
        local_bytes=local,
        lmem_zero=True,
        parity_max_abs=errors,
        pytest=tests.splitlines()[-1],
        solve=data,
        elapsed_ms=result["elapsed_ms"],
    )
    print("GATE0_RESULT=" + json.dumps(card, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
