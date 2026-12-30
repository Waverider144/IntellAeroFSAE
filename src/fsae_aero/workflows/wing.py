"""Evaluate embedded-wing cases and export the last solved operating point."""

from pathlib import Path

from . import AeroMapRunner, ReportGenerator
from .aeromap import AXES
from ..physics.coupled_fsi import CoupledFSISolver


def run_wing(cfg, plan, backend, command, *, sweep=(), output=None, max_wall_sec=None):
    opts = cfg["fsi"]
    h = opts.get("clearance", 0.025)
    axes = dict(zip(AXES, ([h], [h], [0], [0], [cfg["speed"]])))
    for spec in sweep:
        key, _, values = spec.partition("=")
        if key not in axes or not values:
            raise ValueError(f"Use --sweep AXIS=v1,v2 with one of {AXES}")
        axes[key] = [float(v) for v in values.split(",")]

    p_init = max(2, int(cfg.get("fr_order", 2)))
    default_init = 1 if backend != "cuda" else max(1, min(int(opts.get("level", 2)), 2))
    init_lvl = max(1, int(cfg.get("fr_init_level", default_init)))
    max_lvl = max(init_lvl, int(cfg.get("fr_max_level", init_lvl)))

    def evaluate(point, warm_state=None):
        nonlocal solver, result
        speed = point["speed"]
        case = dict(
            cfg, speed=speed, ground_speed=cfg["ground_speed"] * speed / cfg["speed"]
        )
        solver = CoupledFSISolver(
            case,
            plan,
            backend,
            point=point,
            p_init=p_init,
            init_level=init_lvl,
            max_level=max_lvl,
        )
        result = solver.solve(warm_state=warm_state, max_wall_sec=max_wall_sec)
        return dict(result["kpis"], converged=result["converged"]), solver.fluid

    solver = result = None
    if command in ("prep", "solve"):
        solver = CoupledFSISolver(
            cfg,
            plan,
            backend,
            p_init=p_init,
            init_level=init_lvl,
            max_level=max_lvl,
        )
        fl = solver.fluid
        h_min = min(fl.cfg.domain_size) / float(1 << fl.cfg.max_level)
        info = dict(
            fluid_cells=int(fl.n_elem),
            wing_faces=int(len(solver.triangles)),
            min_jacobian=float((h_min / 2.0) ** 3),
            closure=0.0,
            p_order=int(fl.cfg.p_init),
        )
        result = solver.solve(max_wall_sec=max_wall_sec) if command == "solve" else {}
        return dict(result, mesh=info)

    runner = AeroMapRunner(evaluate, max_wall_sec=max_wall_sec)
    rows = runner.sweep(**axes)
    if not rows:
        raise ValueError("No operating points evaluated")
    result.update(
        aeromap=rows,
        n_converged=runner.n_converged,
        budget_exhausted=runner.budget_exhausted,
    )
    folder = Path(output or "build/wing")
    folder.mkdir(parents=True, exist_ok=True)
    files = dict(
        json=runner.export_json(folder / "aeromap.json"),
        csv=runner.export_csv(folder / "aeromap.csv"),
    )
    if command == "report":
        report = ReportGenerator(folder, cfg["name"])
        checks = None
        if solver.enabled:
            checks = solver.wing.scrutineering_200N_test()
            result["scrutineering"] = checks
        files["vtu"] = report.write_vtu(
            folder / "wing.vtu",
            solver.vertices,
            solver.triangles,
            {"u_s": solver.vertices - solver.reference},
            {"Cp": solver.surface_cp()},
        )
        png = report.render(files["vtu"], "displacement" if solver.enabled else "Cp")
        if png:
            files["png"] = png
        files["markdown"], files["html"] = report.generate(
            result["kpis"],
            aeromap=rows,
            fsi=result.get("fsi"),
            scrutineering=checks,
            figures={"Final operating point": png},
        )
    result["files"] = {k: str(v) for k, v in files.items()}
    return result
