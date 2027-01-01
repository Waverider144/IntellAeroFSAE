# AGENTS.md — IntellAero-FSAE Agent Onboarding & Architecture Contract

Welcome, Agent. **Start by reading [`docs/repo_dag.json`](docs/repo_dag.json)** instead of scanning all 99 source files: it contains the exact module inventory, architectural layers (`L0_boundary` -> `L7_colab`), directed dependency edges (`0` Tarjan import cycles), exported C/CUDA symbols (`native/*.h`), CLI commands, HTTP endpoints, and test mappings.

## 1. Hard Repository Invariants (Never Violate)

1. **Approach 2A Binary Boundary** (`tests/test_repo_hygiene_2a.py`):
   - **Only [`src/fsae_aero/compat.py`](src/fsae_aero/compat.py)** may `import intellfoam` or `from intellfoam ...`.
   - `pyproject.toml` must require `"intellfoam>=2.4.0"` without `file:` paths; `CMakeLists.txt` must link via `find_package(IntellFOAM REQUIRED)` and `target_link_libraries(fsae_ext PRIVATE IntellFOAM::synth)` (never `add_subdirectory` or `FetchContent`).
   - Do **not** embed personal home paths, usernames, sibling repo relative paths, PDFs, or solver secrets in any tracked file.
2. **GUI Layout & Terminology Contract** (`tests/test_pipeline_gui_showcase.py`, `tests/test_cli_gui_r1_r4_parity.py`):
   - `#solverPage` handles solver configuration, CAD/mesh/physics setup, and live solver monitoring **only**.
   - `#postStudioPage` hosts post-processing pillars (VD Bridge, Traditional CFD, Liutex/Onorato/Exergy/Modal, A/B Delta & Sobolev, Track Coastdown, EV Range & FSAE 5-Event LTS).
   - Never add `data-open-tab="post"` to `index.html` or `id: "post"` to `app.js`.
   - Always use **"公差敏感性排序"** in Chinese UI/reports (never `"龙卷风"`).
3. **Zero-Hardcoding Scheduling**:
   - Do not add device-name lookup tables for GPU/CPU decisions; route hardware capability checks through `BudgetManager("auto")` / `compat.blind_probe`.
4. **DAG Freshness**:
   - Whenever you add/rename modules, CLI commands, HTTP routes, or `FSAE_API` functions, re-run `python3 scripts/generate_repo_dag.py` (`tests/test_repo_dag_and_security.py` fails on drift).

## 2. Architecture Layers & Known Watchlist

- **Layers**: `L0_boundary` (`compat`, `budget`, `config_schema`) -> `L1_geometry` -> `L2_physics` (`kernel_eval`, `fr_factory`, `octree_time_steppers`, ...) -> `L3_parallel_overset` -> `L4_optim_post_validation` -> `L5_workflows` (`pipeline_state`, `hybrid_solver`, `pipeline`, ...) -> `L6_cli_gui` -> `L7_colab`.
- **Import Cycles (`cycle_count == 0`, enforced by `tests/test_repo_dag_and_security.py`)**:
  - Single-source `src/fsae_aero/config_schema.py` eliminates `cli <-> gui` coupling.
  - `src/fsae_aero/physics/kernel_eval.py` eliminates `geometry.sensitivity <-> physics.kernels` cycle.
  - `src/fsae_aero/physics/octree_time_steppers.py` eliminates `physics.hp_ac_fr_solver <-> physics.octree_pmg` cycle.
- **T1–T4 Product Controls**: `--time-scheme {ssprk3,rk324,rkc2}`, `--rkc-stages`, `--pmg`, `--dual-time-dt` (strict `on_nonconvergence="reject"` + 0.5x `dt_phys` retry by default), `--lts-order {2,3}`, `--lts-rebucket-interval`, `--lts-flow-aware` (with GPU subset RHS support for `3 <= p <= 4`), `--wafr`, `--adjoint-mode {discrete,ift,revolve}`, `--ground-bc {moving_wall,stationary_wall,slip}`.
- **P0–P3 Optimization Guardrails & OEM Sign-Off**: `optim/guardrails.py` (KS thickness/LE-radius/curvature/slot-gap constraints, SDF keep-out, Kenway-Martins separation sensor, preflight recipes, `TrustRegionStepGuard`), `optim/oem_objectives.py` (SAE J1252 / OEM 3-pt WAD, axle lift split `CL_f/CL_r/AB_f`, cooling-protected `OEMConstraintSet`), `optim/adjoint_time.py` (`TimeAveragedLESAdjoint`), `optim/hybrid_ego.py` (`AdjointVariableScreener`, `ConstrainedKrigingEGO`, Class-A $G^1$ Sobolev sensitivity delivery via `--opt-strategy sensitivity_map_only`), and `optim/post_audit.py` (`PostOptAuditReport` embedded into Engineering Reports).
- **Large Files (>600 lines — read targeted line ranges, never dump whole file)**:
  - `src/fsae_aero/workflows/pipeline.py`
  - `src/fsae_aero/gui/static/app.js`
  - `src/fsae_aero/parallel/distributed_solver.py`
  - `src/fsae_aero/gui/tk_app.py`
  - `src/fsae_aero/cli.py`, `src/fsae_aero/colab/verify.py`, `src/fsae_aero/overset/coupled_solver.py`, `src/fsae_aero/gui/static/style.css`

## 3. Essential Commands

- Refresh repo DAG: `python3 scripts/generate_repo_dag.py`
- Run 2A hygiene + DAG + GUI/CLI/Windows fast regression:
  ```bash
  PYTHONPATH=<path-to-intellfoam>/python:src pytest \
    tests/test_repo_hygiene_2a.py \
    tests/test_repo_dag_and_security.py \
    tests/test_pipeline_gui_showcase.py \
    tests/test_cli_gui_r1_r4_parity.py \
    tests/test_windows_compat.py -q
  ```
- Audit details & open refactoring backlog: see [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).
