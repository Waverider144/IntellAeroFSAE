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
    from ..budget import BudgetManager
    from ..geometry.cutcell_builder import build
    from ..physics.cutcell_ac_solver import CutCellACSolver
    from ..workflows.fastback import flow_config

    mesh = build(car, level=6, length=12.8, origin=(-3.2, -6.4, 0))
    plan = BudgetManager("t4").plan(len(mesh.dx), steps=6000)

    def sample(speed):
        solver = CutCellACSolver(mesh, flow_config(wheels, speed), plan, backend="cuda")
        history = [solver.solve() for _ in range(60)]
        tail = history[30:]
        drag = [r["CD"] for r in tail]
        residual = max(r["residual"] for r in tail)
        assert residual < 0.005 and sum(r["steps"] for r in history) == 6000
        result = dict(
            cd_mean=float(np.mean(drag)),
            cd_std=float(np.std(drag)),
            max_tail_residual=residual,
        )
        print("Fastback", speed, result, flush=True)
        return result

    moving, fixed = sample(26.0), sample(0.0)
    error = abs(moving["cd_mean"] - 0.243)
    reduction = fixed["cd_mean"] - moving["cd_mean"]
    assert error <= 0.012 and reduction > 0, (moving, fixed)
    return dict(
        geometry="parametric Fastback",
        cells=len(mesh.dx),
        extension_precision=plan["extension_precision"],
        steps_per_case=6000,
        tail_samples=30,
        sample_interval=100,
        moving=moving,
        fixed=fixed,
        reference_cd=0.243,
        abs_delta_cd=error,
        drag_reduction=reduction,
    )


def tier1(car, wheels):
    from ..budget import BudgetManager
    from ..geometry.cutcell_builder import build
    from ..physics import kernels
    from ..physics.cutcell_ac_solver import CutCellACSolver
    from ..workflows.fastback import flow_config

    # Reserve capacity for 300k leaves on an 8 GiB board, even on the larger T4.
    cfg = flow_config(wheels, 26.0)
    plan = BudgetManager("t4", total_vram_mib=8192).plan(300000, steps=cfg["steps"])
    assert plan["extension_precision"] == "f32"
    with subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            "--loop-ms=100",
        ],
        stdout=subprocess.PIPE,
        text=True,
    ) as monitor:
        try:
            start = time.monotonic()
            mesh = build(
                car, level=7, base_level=6, halo=3, length=12.8, origin=(-3.2, -6.4, 0)
            )
            assert 150000 <= len(mesh.dx) <= 300000 and mesh.graph.N.max() > 1
            solver = CutCellACSolver(mesh, cfg, plan, backend="cuda")
            ready = time.monotonic()
            result = solver.solve(max_wall_sec=300)
            end = time.monotonic()
            # Check all four volume integrals on a full-sized AC increment.
            raw = solver.raw_increment(solver.state)
            redistributed = kernels.delta_srd_step(raw, mesh.graph, **solver.opts)
            conservation = float(np.max(abs(mesh.volume @ (redistributed - raw))))
        finally:
            monitor.terminate()
            samples = monitor.communicate()[0].splitlines()
    peak = max(map(int, samples))
    assert max(peak, plan["estimated_vram_mib"]) <= plan["vram_budget_mib"]
    closure = float(np.max(abs(mesh.closure())))
    assert closure <= 1e-12 and conservation <= 1e-6, (closure, conservation)
    assert end - start < 300 and result["steps"] == cfg["steps"]
    assert np.isfinite([result["CD"], result["residual"], *result["forces"]]).all()
    result["forces"] = result["forces"].tolist()
    return dict(
        cells=len(mesh.dx),
        cut_cells=int(np.sum((mesh.alpha > 0) & (mesh.alpha < 1))),
        planned_cells=plan["cells"],
        backend="CPU AC faces + CUDA Delta-SRD and offwall",
        extension_precision=plan["extension_precision"],
        setup_s=ready - start,
        solve_s=end - ready,
        total_s=end - start,
        closure_max_abs=closure,
        delta_srd_integral_max_abs=conservation,
        vram_budget_mib=plan["vram_budget_mib"],
        estimated_vram_mib=plan["estimated_vram_mib"],
        sampled_peak_vram_mib=peak,
        **result,
    )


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
    """Run publishable DrivAer Fastback grid independence, T4 efficiency, and h-AMR suite."""
    from ..budget import BudgetManager
    from ..geometry import amr_adapter
    from ..geometry.cutcell_builder import build
    from ..physics.cutcell_ac_solver import CutCellACSolver
    from ..workflows.fastback import fastback, flow_config

    car, wheels = fastback()
    grid_study = []
    fixed_l6 = None
    moving_l6 = None

    for lvl, n_blocks in ((4, 30), (5, 30), (6, 60)):
        t_b0 = time.monotonic()
        mesh = build(car, level=lvl, length=12.8, origin=(-3.2, -6.4, 0), enforce_2to1=True)
        build_s = float(time.monotonic() - t_b0)
        closure = float(np.max(abs(mesh.closure())))
        balanced = bool(amr_adapter.compat.amr_balance.is_2to1_face_balanced(list(mesh.octants)))
        total_steps = n_blocks * 100
        plan = BudgetManager("t4").plan(len(mesh.dx), steps=total_steps)

        def _eval_speed(spd):
            t_s0 = time.monotonic()
            solver = CutCellACSolver(mesh, flow_config(wheels, spd), plan, backend="cuda")
            hist = [solver.solve() for _ in range(n_blocks)]
            solve_s = float(time.monotonic() - t_s0)
            tail = hist[len(hist) // 2 :]
            cds = [float(r["CD"]) for r in tail]
            q_area = 0.5 * 1.2 * (26.0**2) * 2.17
            cls = [float(-r["forces"][2] / q_area) for r in tail]
            res_max = float(max(r["residual"] for r in tail))
            return dict(
                cd_mean=float(np.mean(cds)),
                cd_std=float(np.std(cds)),
                cl_mean=float(np.mean(cls)),
                max_tail_residual=res_max,
                steps=int(sum(r["steps"] for r in hist)),
                solve_s=solve_s,
                cell_steps_per_sec=float(len(mesh.dx) * total_steps / max(solve_s, 1e-9)),
            )

        mv = _eval_speed(26.0)
        row = dict(
            level=lvl,
            cells=int(len(mesh.dx)),
            cut_cells=int(np.sum((mesh.alpha > 0) & (mesh.alpha < 1))),
            wetted_facets=int(len(mesh.facet_cell)),
            dx_min_m=float(mesh.dx.min()),
            closure_max_abs=closure,
            balanced_2to1=balanced,
            extension_precision=plan["extension_precision"],
            vram_budget_mib=plan["vram_budget_mib"],
            build_s=build_s,
            **mv,
        )
        grid_study.append(row)
        print(f"DrivAer L{lvl}", row, flush=True)
        if lvl == 6:
            moving_l6 = mv
            fixed_l6 = _eval_speed(0.0)

    # 2:1 balanced h-AMR + h/p order bucketing (level 4 -> level 6, 2 cycles)
    t_amr0 = time.monotonic()
    amr_domain = dict(level=4, base_level=2, length=12.8, origin=(-3.2, -6.4, 0), enforce_2to1=True)
    amr_plan = BudgetManager("t4").plan(262144, steps=1200)
    amr_cfg = dict(flow_config(wheels, 26.0), steps=600)
    amr_res = amr_adapter.run_adaptive_cutcell_solve(
        car,
        amr_cfg,
        amr_plan,
        backend="cuda",
        max_cycles=2,
        max_level=6,
        refine_fraction=0.18,
        max_cells=262144,
        domain_kwargs=amr_domain,
    )
    amr_s = float(time.monotonic() - t_amr0)
    amr_cycles = [
        {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()}
        for c in amr_res["cycles"]
    ]
    n_l6 = grid_study[-1]["cells"]
    n_amr = amr_cycles[-1]["n_cells"]

    gpu_mem = run("nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader")
    return dict(
        geometry="Parametric DrivAer Fastback (reference_area=2.17 m^2, U=26.0 m/s)",
        experimental_cd_ref=0.243,
        gpu_telemetry=gpu_mem,
        grid_independence=grid_study,
        moving_vs_fixed_ground_L6=dict(
            moving_ground=moving_l6,
            fixed_ground=fixed_l6,
            drag_reduction_moving_ground=float(fixed_l6["cd_mean"] - moving_l6["cd_mean"]),
            cd_abs_error_vs_ref=float(abs(moving_l6["cd_mean"] - 0.243)),
        ),
        adaptive_h_amr=dict(
            wall_s=amr_s,
            cycles=amr_cycles,
            cell_ratio_vs_uniform_L6=float(n_amr / max(n_l6, 1)),
        ),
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
