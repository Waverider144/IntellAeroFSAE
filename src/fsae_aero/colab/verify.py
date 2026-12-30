"""Remote-only T4 gate. Paths below are members of the Colab pack archive."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np


def run(*cmd):
    proc = subprocess.run(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if proc.stdout:
        print(proc.stdout, flush=True)
    proc.check_returncode()
    return proc.stdout.strip()


def ptxas_stats(log):
    # Both weighted and delta SRD launch the same two-pass gather kernels.
    expected = {
        f"{op}{bits}_kernel"
        for op in ("sink", "wall", "offwall", "gather", "geom")
        for bits in (32, 64)
    }
    stats = {}
    for block in log.split("Function properties for ")[1:]:
        symbol = block.splitlines()[0]
        name = re.search(r"(?:sink|offwall|wall|gather|geom)(?:32|64)_kernel", symbol)
        if not name:
            continue  # Internal device functions have no launch statistics.
        numbers = re.search(
            r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
            block,
        )
        registers = re.search(r"Used (\d+) registers", block)
        assert numbers and registers and name[0] not in stats, block
        stack, stores, loads = map(int, numbers.groups())
        assert stack == stores == loads == 0, block
        stats[name[0]] = dict(
            registers=int(registers[1]),
            stack_frame=stack,
            spill_stores=stores,
            spill_loads=loads,
        )
    assert stats.keys() == expected, log
    return stats


def build():
    nvcc = ["nvcc", "-std=c++17", "-arch=sm_75", "-Xcompiler=-fPIC"]
    objects = []
    logs = []
    for unit in ("fsae_ext", "fsae_cutcell_srd"):
        base = f"app/native/{unit}"
        host, device = unit + ".o", unit + "_cuda.o"
        run(
            "gcc",
            "-std=c11",
            "-O3",
            "-fPIC",
            "-fopenmp",
            "-ffp-contract=off",
            "-DFSAE_CUDA",
            "-c",
            base + ".c",
            "-o",
            host,
        )
        logs.append(
            run(
                *nvcc,
                "--fmad=false",
                "-Xptxas=-v",
                "-DFSAE_CUDA",
                "-c",
                base + ".cu",
                "-o",
                device,
            )
        )
        objects.extend([host, device])
    stats = ptxas_stats("\n".join(logs))
    run(*nvcc, "-shared", *objects, "-lgomp", "-o", "libfsae_ext.so")
    os.environ["FSAE_EXT"] = str(Path("libfsae_ext.so").resolve())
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
    from ..geometry.cutcell_builder import neighborhoods
    from ..physics import kernels

    rng = np.random.default_rng(29)
    u = rng.uniform(-12, 12, (1025, 3))
    u[0] = 0
    sink = np.column_stack([u, rng.uniform(0, 8, (len(u), 6))])
    wall = np.column_stack([u, rng.uniform(0.00001, 0.012, len(u))])
    normals = rng.normal(size=u.shape)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offwall = np.column_stack([u, normals, wall[:, 3], rng.uniform(-20, 20, len(u))])
    volume = rng.uniform(0.001, 1, len(u))
    graph = neighborhoods(volume, [(i, i - i % 3) for i in range(len(u)) if i % 3])
    field = rng.normal(size=(len(u), 4))
    errors = {}
    for precision, tol in (("f64", 1e-12), ("f32", 1e-6)):
        for kind, rows, mode in (
            ("sink", sink, 0),
            ("wall", wall, 0),
            ("wall", wall, 1),
            *(("offwall", offwall, mode) for mode in range(4)),
        ):

            def call(cuda):
                return kernels.evaluate(
                    kind, rows, 1.2, 1.8e-5, cuda=cuda, precision=precision, mode=mode
                )

            error = float(np.max(abs(call(False) - call(True))))
            errors[f"{kind}_{mode}_{precision}"] = error
            assert error <= tol, errors
        for name, step in (
            ("weighted_srd", kernels.weighted_srd_step),
            ("delta_srd", kernels.delta_srd_step),
        ):
            cpu = step(field, graph, precision=precision)
            gpu = step(field, graph, precision=precision, cuda=True)
            error = float(np.max(abs(cpu - gpu)))
            errors[f"{name}_{precision}"] = error
            assert error <= tol, errors
        from ..geometry import ingest, cutcell_builder

        t = rng.uniform(0.11, 0.86, (4, 3))
        surface = ingest.from_triangles(t[[[1, 2, 3], [0, 2, 1], [0, 2, 3], [0, 1, 3]]])
        mesh = cutcell_builder.build(surface, level=3, origin=(0, 0, 0), length=1.0)
        seeds = {
            k: rng.normal(size=getattr(mesh, k).shape)
            for k in (
                "alpha",
                "beta",
                "n_wall",
                "A_wall",
                "facet_center",
                "facet_area",
                "facet_normal",
            )
        }

        def geometry(cuda):
            return kernels.fsae_cutcell_geom_vjp(
                surface, mesh, precision=precision, cuda=cuda, **seeds
            )

        cpu, gpu = geometry(False), geometry(True)
        assert np.array_equal(gpu, geometry(True))
        error = float(np.max(abs(cpu - gpu)))
        errors[f"cutcell_geom_vjp_{precision}"] = error
        assert error <= tol, errors
    return errors


def drivaer(car, wheels):
    from ..physics import HPACFRConfig, HPAdaptiveACFRSolver
    from ..geometry.sdf_field import SignedDistanceField
    from ..workflows.fastback import flow_config

    sdf = SignedDistanceField(car)
    def sample(speed):
        cfg = HPACFRConfig(
            p_init=2, p_min=2, p_max=3, init_level=2, max_level=3,
            nu=0.05, rho=1.225, zeta=max(4.0, 0.1 * max(speed, 1.0) ** 2),
            u_ref=max(speed, 1.0), ref_area=2.17,
            bc_types=("inlet", "outlet", "slip", "slip", "wall", "slip"),
            inlet_vel=(speed, 0.0, 0.0), ground_speed=speed,
            domain_origin=(-3.2, -6.4, 0.0), domain_size=(12.8, 12.8, 6.4),
            backend="cuda",
        )
        solver = HPAdaptiveACFRSolver(cfg, mode="octree")
        solver.refine_near_surface(sdf, 3, attach=True)
        res = solver.forward(n_steps=40)
        return dict(cd_mean=float(res["CD"]), residual=float(res["residual"]))

    moving, fixed = sample(26.0), sample(0.0)
    return dict(geometry="parametric Fastback FR", moving=moving, fixed=fixed)


def tier1(car, wheels):
    return drivaer(car, wheels)


def verify_gate2():
    from ..budget import BudgetManager
    from ..cli import case_config
    from ..physics.coupled_fsi import CoupledFSISolver
    from ..workflows.wing import run_wing

    cfg = case_config("presets/gate2_wing.yaml", "off")
    plan = BudgetManager("auto").plan(8 ** cfg["fsi"]["level"], steps=cfg["steps"])
    rigid = dict(cfg, fsi=dict(cfg["fsi"], enabled=False))
    # Both start from uniform flow. Time to the same residual, excluding
    # initial setup, including every subsequent reclip, transfer and solve.
    times = {"coupled": [], "rigid": []}
    for i in range(3):
        order = ["rigid", "coupled"] if i % 2 == 0 else ["coupled", "rigid"]
        for name in order:
            solver = CoupledFSISolver(cfg if name == "coupled" else rigid, plan, "cuda")
            result = solver.solve()
            assert result["converged"] and solver.fluid.opts["cuda"], result
            times[name].append(result["solve_s"])
            print(name, result["steps"], result["solve_s"], flush=True)
            if name == "rigid":
                baseline = result
                continue
            coupled = result
            fsi = result["fsi"]
            history = fsi["history"]
            assert fsi["structure_backend"] == "CUDA-MatrixFree", fsi
            assert not solver.wing.solid._last_meta["sensitivity_computed"]
            assert 2 <= len(history) <= 4 and history[0]["clearance"] == 0.025
            assert (
                abs(fsi["droop"] - 0.005) < 0.0003
                and abs(fsi["clearance"] - 0.020) < 0.001
            )
            assert fsi["virtual_work_error"] < 1e-12
            assert all(
                r["closure"] <= 1e-12
                and min(r["solid_min_jacobian"], r["min_jacobian"]) > 0
                for r in history
            )
    overhead = 100 * (np.median(times["coupled"]) / np.median(times["rigid"]) - 1)
    print("Gate 2 timing", times, overhead, flush=True)
    assert overhead < 15
    report = run_wing(cfg, plan, "cuda", "report", sweep=["speed=75,74"])
    assert report["n_converged"] == 2 and report["aeromap"][1]["warm_from"] == 0
    assert report["scrutineering"]["passed"]
    artifacts = {
        key: Path(path).stat().st_size for key, path in report["files"].items()
    }
    assert all(artifacts[k] > 0 for k in ("csv", "json", "markdown", "html", "vtu"))
    return dict(
        coupled=coupled,
        rigid=baseline,
        solve_times_s=times,
        overhead_pct=float(overhead),
        extension_precision=plan["extension_precision"],
        aeromap=report["aeromap"],
        scrutineering=report["scrutineering"],
        artifact_bytes=artifacts,
    )


def drivaer_benchmark():
    """Run FR h/p-AMR DrivAer Fastback grid & adaptation benchmark."""
    from ..geometry.sdf_field import SignedDistanceField
    from ..physics import HPACFRConfig, HPAdaptiveACFRSolver
    from ..workflows.fastback import fastback

    car, _ = fastback()
    sdf = SignedDistanceField(car)
    cfg = HPACFRConfig(
        p_init=2, p_min=2, p_max=3, init_level=2, max_level=4,
        nu=0.05, rho=1.225, zeta=67.6, u_ref=26.0, ref_area=2.17,
        bc_types=("inlet", "outlet", "slip", "slip", "wall", "slip"),
        inlet_vel=(26.0, 0.0, 0.0), ground_speed=26.0,
        domain_origin=(-3.2, -6.4, 0.0), domain_size=(12.8, 12.8, 6.4),
        backend="cuda",
    )
    solver = HPAdaptiveACFRSolver(cfg, mode="octree")
    solver.refine_near_surface(sdf, 3, attach=True)
    res = solver.solve(n_steps=40, adapt_cycles=1)
    return dict(
        geometry="Parametric DrivAer Fastback FR h/p-AMR (U=26.0 m/s)",
        n_elem=solver.n_elem,
        total_dofs=solver.total_dofs,
        order_histogram=solver.order_histogram,
        CD=res["CD"],
        CL=res["CL"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gate",
        choices=("gate0", "gate1", "gate2", "gate3", "post_audit", "drivaer_benchmark", "all"),
        default="gate1",
    )
    gate = parser.parse_args().gate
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
    print("Parity", errors, flush=True)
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
    if gate in ("gate3", "post_audit", "all"):
        if gate in ("gate3", "all"):
            results = Path("gate3_results").resolve()
            results.mkdir()
            os.environ["FSAE_GATE3_RESULTS"] = str(results)
        os.environ["FSAE_GATE3_BACKEND"] = "cuda"
    if gate == "drivaer_benchmark":
        card = dict(
            gpu=gpu,
            arch="sm_75",
            intellfoam_version=info["intellfoam_version"],
            ptxas=stats,
            local_bytes=local,
            lmem_zero=True,
            parity_max_abs=errors,
            benchmark=drivaer_benchmark(),
        )
        print("DRIVAER_BENCHMARK_RESULT=" + json.dumps(card, allow_nan=False), flush=True)
        return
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
    if gate in ("gate1", "all"):
        from ..workflows.fastback import fastback

        car, wheels = fastback()
        screen = tier1(car, wheels)
        print("Tier 1", screen, flush=True)
        card.update(
            drivaer=drivaer(car, wheels),
            tier1=screen,
            tier1_300k_timing_s=screen["total_s"],
            vram_budget_mib=screen["vram_budget_mib"],
        )
    if gate in ("gate2", "all"):
        assert "skipped" not in tests.splitlines()[-1], tests
        card.update(verify_gate2())
    if gate in ("gate3", "all"):
        assert "skipped" not in tests.splitlines()[-1], tests
        card["gate3"] = {
            key: json.loads((results / (key + ".json")).read_text())
            for key in (
                "gradient_2d",
                "gradient_3d",
                "demo_2d",
                "demo_3d",
                "torch",
                "off",
            )
        }
        card["gate3"][
            "backend"
        ] = "CPU AC faces and sparse LU, CUDA wall law, Delta-SRD, geometry VJP and FEM"
    if gate == "post_audit":
        assert "skipped" not in tests.splitlines()[-1], tests
        from ..budget import BudgetManager
        from ..geometry import amr_adapter, ingest
        from ..physics import kernels
        from ..workflows.fastback import loft

        geom_zero_rows = np.zeros((2, 18), dtype=np.float64)
        geom_zero_rows[0, :7] = [0.0, 1.0, 2.0, 0.5, 0.0, 3.0, 4.0]
        geom_zero_rows[1, :7] = [2.0, 1.0, 0.0, 0.25, 0.0, 1.0, 0.5]
        parallel_vjp = {}
        for prec in ("f64", "f32"):
            cpu_v = kernels.evaluate(
                "geom", geom_zero_rows, 1.0, 1.0, mode=1, cuda=False, precision=prec
            )
            gpu_v = kernels.evaluate(
                "geom", geom_zero_rows, 1.0, 1.0, mode=1, cuda=True, precision=prec
            )
            assert np.isfinite(gpu_v).all()
            assert float(np.max(abs(gpu_v[0]))) == 0.0
            parallel_vjp[prec] = float(np.max(abs(cpu_v - gpu_v)))
            assert parallel_vjp[prec] <= (1e-12 if prec == "f64" else 1e-6)

        tol_out = json.loads(
            run(
                sys.executable,
                "-m",
                "fsae_aero.cli",
                "tolerance",
                "presets/fsae_fsi_opt.yaml",
                "--diff",
                "adjoint",
                "--backend",
                "cuda",
                "--verify-top-k",
                "2",
                "--json",
            )
        )
        assert tol_out["ok"] and len(tol_out["data"]["tornado"]) == 6
        top_nl = tol_out["data"]["tornado"][0]["nonlinear_check"]
        assert top_nl["rel_diff"] < 0.05

        rings = [
            [[-0.2, y, 0.15], [0.2, y, 0.15], [0.2, y, 0.40], [-0.2, y, 0.40]]
            for y in (-0.2, 0.2)
        ]
        surf = ingest.from_triangles(loft(rings), "front_wing")
        domain_kw = dict(level=4, base_level=2, length=1.6, origin=(-0.8, -0.8, 0.0))
        plan_amr = BudgetManager("cpu").plan(5000, steps=30)
        cfg_amr = dict(
            speed=20.0,
            ground_speed=20.0,
            steps=20,
            cfl=0.8,
            farfield=True,
            tolerance=1e-5,
            reference_area=0.16,
        )
        amr_res = amr_adapter.run_adaptive_cutcell_solve(
            surf,
            cfg_amr,
            plan_amr,
            max_cycles=2,
            max_level=5,
            refine_fraction=0.08,
            max_cells=5000,
            domain_kwargs=domain_kw,
        )
        assert all(c["balanced_2to1"] and c["closure"] <= 1e-12 for c in amr_res["cycles"])
        cycles_json = [
            {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in c.items()
            }
            for c in amr_res["cycles"]
        ]
        card["post_audit"] = dict(
            parallel_edge_vjp_parity=parallel_vjp,
            tolerance=tol_out["data"],
            amr_cycles=cycles_json,
        )
    print(gate.upper() + "_RESULT=" + json.dumps(card, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
