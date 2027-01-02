# IntellAero-FSAE

**Language**: **English** | [简体中文](README.zh-CN.md)

**High-order Flux Reconstruction (FR, `p >= 2`, VCJH/ESFR) CFD, adaptive octree / overset meshing, coupled aero-structural adjoint optimization, and vehicle aerodynamics post-processing for Formula SAE teams and automotive OEM engineers.**

![IntellAero-FSAE Desktop Studio Workstation (Qt 6 + OpenGL 3.3 Core)](docs/figures/studio_desktop_gui.svg)
*Native Qt 6 + OpenGL 3.3 Core Desktop Workstation (`fsae-aero desktop` / `scripts\intellaero-studio.bat`): left Simulation Tree & Property Editor, live 3D surface `Cp` viewport with cross-section slicing, bottom-right Output Console, and one-click Post-Processing Studio—designed so aero engineers can run CAD setup, optimization, and post-processing interactively without memorizing CLI commands.*

> [!NOTE]
> **Engineering Scope & Preview Defaults**: External CAD runs via CLI/Pipeline enable `preview_mode = true` by default (`L4` octree cap, `20` steps for adaptive octree or `10` steps for overset, `turb_model = "none"` unless specified). Preview runs validate geometry, cut topology, and boundary conditions only—never freeze an aerodynamic design from a preview run or from CLI `ok = true` alone. Always inspect `converged`, `residual`, `steps`, `backend_used`, and `fallback_reason`.

---

## Choose Your Workflow

| If you are an **FSAE Aero Team Lead** | If you are an **Automotive OEM Aero Engineer** |
|---|---|
| 1. [Launch on Windows / WSL2 or Linux](#2-installation--first-successful-run) | 1. [Inspect V&V Evidence & Known Limits](#5-verification--validation) |
| 2. [Check Units, Sign Conventions & Preview Modes](#3-coordinates-units-sign-conventions--solver-modes) | 2. [Check Turbulence, Ground & Wheel Models](#turbulence-wall-treatment--backend-compatibility) |
| 3. [Import Dirty CAD -> Downforce & Balance](#41-fsae-team-workflow) | 3. [Run WAD, Axle Lift, Cooling & Class-A Sensitivity](#42-automotive-oem-workflow) |
| 4. [Run 200 N Scrutineering Deflection & Wing Opt](#41-fsae-team-workflow) | 4. [Check Hardware & Multi-GPU Scaling Reality](#6-hardware-memory--scaling) |
| 5. [Correlate Coastdown / Pots & 5-Event Points](#41-fsae-team-workflow) | 5. [Review Optimization Guardrails & Data Maturity](#optimization-constraints--data-source-maturity) |

```mermaid
flowchart LR
  CAD["CAD / Surface Mesh<br/>(.CATPart / .cgr / .stl / .obj)"] --> Mesh["2:1 Octree / FR (p>=2)<br/>+ h/p-AMR or Overset"]
  Mesh --> Physics["Boundary & Vehicle Physics<br/>(Moving Ground · Rotating Wheels · Radiator / AGS / Fan)"]
  Physics --> Solver["Automatic Hardware Profiling<br/>(CPU / OpenMP / CUDA / MPI)"]
  Solver --> Opt["Aero-Structural & Adjoint Opt<br/>(FFD / Rigid Rig / Geometry & Trust-Region Guardrails)"]
  Solver --> Post["Engineering Post-Processing & Studio<br/>(Vortex / Wake Drag / Coastdown / Energy & Vehicle Dynamics)"]
```

---

## 2. Installation & First Successful Run

### Runtime Prerequisites

`pyproject.toml` requires Python `>= 3.10`, `numpy >= 1.26`, `scipy >= 1.11`, `pyyaml >= 6.0`, and the core **`intellfoam >= 2.4.0`** runtime wheel (distributed separately through your team or maintainer release channel—precompiled binary wheels are not published directly inside this git repository).

Optional feature extras in `pyproject.toml`:
- `geom` (`trimesh >= 4.0`): external `.stl` / `.obj` loading and mesh inspection
- `torch` (`torch >= 2.2`): coupled aero-structural optimization & PyTorch sensitivity ops
- `desktop` (`pywebview >= 5.0`) / `qt` (`PySide6 >= 6.7`, `PyOpenGL >= 3.1.7`): native desktop workstation without browser tabs
- `viz` (`matplotlib >= 3.8`) and `test` / `qt-test` (developer test dependencies, omit for team runtime installs)

### Three Setup Routes

1. **Windows Desktop & WSL2 (Recommended for FSAE Teams)**:
   - See [`docs/WINDOWS_GUIDE.md`](docs/WINDOWS_GUIDE.md) for Windows Edge WebView2 (`scripts\intellaero-studio.bat`), **WSL2 + CUDA** one-click launch (`scripts\intellaero-studio-wsl.bat`), and standalone `.exe` packaging instructions.
   - Or install Python extras and launch the workstation directly:
     ```powershell
     pip install "<path-to-intellfoam-wheel.whl>" ".[geom,desktop]"
     fsae-aero desktop --window auto
     ```
2. **Linux / WSL2 Workstation (Optional CUDA Extension)**:
   ```sh
   python -m pip install "<path-to-intellfoam-wheel.whl>" ".[geom,torch,desktop]"
   cmake -S . -B build-ci -DCMAKE_BUILD_TYPE=Release          # add -DFSAE_CUDA=ON for GPU kernels
   cmake --build build-ci
   export FSAE_EXT="$PWD/build-ci/libfsae_ext.so"
   ```
   *(Do **not** set `CUDA_VISIBLE_DEVICES=""` unless intentionally forcing CPU-only execution.)*
3. **Source Contributors / Local Developers**:
   ```sh
   cp .env.local.example .env.local && cp CMakeUserPresets.json.example CMakeUserPresets.json
   . ./.env.local && python -m pip install -e ".[geom,torch,desktop,test]" --no-deps
   ```

### First Run & Verification Criteria

```sh
# 1. Verify runtime linkage & native extension loaded (expect ok=true, probe.ac_v3, fsae_ext.loaded)
fsae-aero doctor --json
fsae-aero blind-probe --json

# 2. Automatic hardware profiling & time-budget preflight check
fsae-aero check presets/fsae_screen.yaml --profile auto --json
fsae-aero prep presets/fsae_baseline.yaml --max-wall-sec 30 --auto-downgrade --json

# 3. Baseline section preview solve (--diff off avoids all adjoint overhead)
fsae-aero solve presets/fsae_screen.yaml --diff off --json

# 4. Launch desktop GUI (two dedicated workspaces: Solver Workspace & Post-Processing Studio)
./scripts/intellaero-studio.sh   # or: fsae-aero desktop --window auto
```

A successful first setup returns `"ok": true` from `doctor`, confirms `probe.ac_v3` and `fsae_ext.loaded` (or Python fallback status), and completes `solve presets/fsae_screen.yaml --diff off --json` with finite force areas.

---

## 3. Coordinates, Units, Sign Conventions & Solver Modes

All solver and CLI inputs/outputs use **SI units** (`m`, `m/s`, `kg`, `N`, `m²`, `s`, `Pa`):
- **Coordinate System**: Freestream flows along `+X`; vertical axis is `+Z` (3D external CAD / full car) or `+Y` (2D airfoil section); spanwise is `Y`; wheelbase is measured along `+X` from front axle (`x = 0`) to rear axle (`x = wheelbase`).
- **Sign Conventions Across Execution Paths** *(important—read before post-processing)*:

| Path | `CL*A` Formula & Sign | `%Front` (`AB_f`) Interpretation |
|---|---|---|
| External CAD solver (`solve --cad` / `pipeline`) | `CL*A = -Fz / q` (`+` = positive downforce) | Meaningful only with full-car axle context or fixed rear axle balance |
| Adjoint optimizer (`opt` / coupled wing) | Minimizes signed `CL*A = Fz / q` (`-` = downforce); reports `D_down / q` positive | Uses fixed baseline rear axle contribution when optimizing an isolated front wing |
| 5-Event Points & Potentiometer Inversion | Evaluates magnitude `abs(CL*A)` / positive `CLA_m2` | Front-wheel load share across front/rear suspension potentiometers |

### Solver Execution Tiers

| Tier | Trigger | Mesh / Step Limits | Turbulence Default | Intended Use |
|---|---|---|---|---|
| **Quick Preview** | Default CLI `--cad` / `pipeline` | `fr_hp <= L4` (20 steps); `fr_overset` (10 steps) | `none` | Geometry ingest check, cut topology, BC sanity only |
| **Engineering Screening** | Config `preview_mode: false` | Standard `fr_hp` currently caps at `L6`; configurable steps | User-selected `--turb-model` | Converged comparison (`residual`, `steps` verified) |
| **High-Resolution V&V** | Dedicated benchmark runners | Octree up to `L9` (`p=3/4` on CUDA) | `wale` (GPU `p>=3`) or `sst_2003` (CPU/Cut-Cell) | Public benchmark validation & grid studies |

---

## 4. Engineering Workflows

### 4.1 FSAE Team Workflow

#### Step 1: Import Dirty CAD & Run Baseline Sanity Check
Import behavior automatically infers `m` vs `mm` units, translates lowest `Z` to `ride_height`, enforces a CLI `20,000`-triangle decimation cap (`cli.py`), and warns if a large assembly simplifies tags:
```sh
# Stage 1: Inspect bounding box, units, triangle count, watertightness & ride height
fsae-aero pipeline presets/fsae_pipeline.yaml --cad <your_car.stl> --to-stage import_cad --json

# Stage 2: Quick geometry & flow preview (check residual & bounds, not final downforce)
fsae-aero solve presets/fsae_pipeline.yaml --cad <your_car.stl> --mesh-mode fr_hp --diff off --json
```

#### Step 2: Coupled Aero-Structural Scrutineering Check (200 N / 50 N)
The built-in coupled finite-element wing model evaluates regulatory-style deflection checks (`150 x 150 mm` pad under `200 N` vertical load with `<= 10 mm` limit, plus optional `50 N` point load with `<= 5 mm` limit) alongside `Workshop Tolerance Sensitivity Ranking` (`公差敏感性排序` in Chinese UI):
```sh
fsae-aero pipeline presets/fsae_pipeline.yaml --diff adjoint --output build/pipeline --json
fsae-aero tolerance presets/fsae_fsi_opt.yaml --diff adjoint --json
```
In the synthetic dirty-STL coupled wing showcase ([`benchmarks/reports/gate3_showcase.md`](benchmarks/reports/gate3_showcase.md)), simultaneous aero-structural optimization increased downforce area `+3.66%` (`0.1198 -> 0.1241 m²`) while reducing `200 N` pad deflection from `8.8687 mm` to `5.6132 mm`. *Note: Built-in FSI/scrutineering uses a simplified effective-solid structural model; arbitrary uploaded full-car STLs run fluid-only CFD unless coupled structural definitions are supplied, and teams must verify compliance against current season rules.*

#### Step 3: Multi-Element Wing Shape & Attitude Optimization
Target a sub-assembly (`--region front_wing`, `rear_wing`, `diffuser`, `sidepod`, or `all`) using either FFD box control points (`--opt-mode ffd`) or rigid element pitch/attitude (`--opt-mode rigid_rig`, operating on the first two matched components), bounded by keep-out geometry and per-iteration step limits:
```sh
fsae-aero opt presets/fsae_fsi_opt.yaml \
  --cad <your_wing.stl> --region front_wing --opt-mode rigid_rig \
  --max-step-mm 3.5 --keepout-stl <keepout_box.stl> --diff adjoint --json
```
Outputs `optimized_surface.stl`, `optimized_surface.vtu`, and `cad_opt_summary.json`. Always inspect slot gaps and re-evaluate exported `.stl` on a refined mesh (see [Cross-Grid Verification](#2-three-element-fsae-front-wing-optimization--cross-grid-verification)).

#### Step 4: Track Coastdown, Suspension Potentiometers & 5-Event Points
`fsae-aero coastdown` supports CSV one-way coastdown (`t,v[,z]`), JSON `--paired` forward/reverse runs, JSON `--ab` deltas, and JSON `--pots` 4-corner suspension potentiometer inversion (`v`, wheel displacements `dx`, spring rates, motion ratios, `mass_sprung`, `h_cg`, `wheelbase` -> `CDA_m2`, `CLA_m2`, `front_balance_pct`, `x_cop_m`). Account for track wind, grade, rolling resistance, and sensor zeroing when comparing against CFD:
```sh
# Track coastdown / suspension pot regression (user supplies telemetry file)
fsae-aero coastdown <your_telemetry.csv> --mass-kg 270 --a-ref 1.10 --json

# FSAE 5-event points sensitivity (create fsae_case.json with mode="fsae", cla, cda, fsae_mass_kg, drs_cda_drop)
# Note: running without a file uses built-in defaults (cla=3.30, cda=1.35, 265 kg, DRS=0.30) rather than prior CFD output.
fsae-aero energy-lts <your_fsae_case.json> --json
```
Inspect `dPts_dCLA`, `dPts_dCDA`, and `dPts_dMass` to weigh Acceleration, Skidpad, Autocross, Endurance, and Efficiency trade-offs across downforce vs drag changes.

---

### 4.2 Automotive OEM Workflow

1. **Boundary Conditions, Rotating Wheels & Cooling**:
   - Configure ground motion (`--ground-bc moving_wall|stationary_wall|slip`), rotating wheels (`--wheel-model off|rwbc|mrf|wm_ibm|rotor_disk`), active grille shutter (`--ags-opening 0..1`), fan speed (`--fan-rpm`), and anisotropic Darcy-Forchheimer radiator resistance (`--radiator-D`, `--radiator-F`).
2. **Turbulence, Wall Treatment & Backend Compatibility**:

| Solver Backend & Mode | Polynomial Order | Supported Turbulence Models | Wall Treatment / `y+` Source |
|---|---:|---|---|
| **CUDA Adaptive Octree FR** | `p >= 3` strictly (`p < 3` rejected) | `none`, `wale`, `mixing_length` (`n_var = 4`) | SDF Brinkman / wall slip; `y+` estimated from cell scale |
| **CPU Octree FR** | `2 <= p <= 4` | `none`, `wale`, `mixing_length` | SDF / Brinkman penalization |
| **Cut-Cell / Wall-Law Path** | Finite-volume + SRD | Includes `sst_2003`, `sst_1994`, `sst_wf`, `sst_ddes`, `sst_iddes` (`n_var = 6`) | Analytical wall law & resolved `sst_2003` benchmarks |

3. **Wind-Averaged Drag (WAD), Axle Lift Split & Class-A Sensitivity Handoff**:
   - Export smoothed surface sensitivity vectors without moving CAD vertices (`--opt-strategy sensitivity_map_only` + `--frozen-tags` writes `Sobolev Sensitivity (Class-A)` and `displacement_m` into `optimized_surface.vtu` as styling guidance—this is mesh-level guidance, not production NURBS Class-A surfacing).
   ```sh
   fsae-aero opt presets/fsae_fsi_opt.yaml --cad <car.stl> --opt-strategy sensitivity_map_only \
     --frozen-tags greenhouse,a_pillar --opt-recipe oem_drag --wad-mode sae_j1252_6pt --diff adjoint --json
   ```
   - Export Vehicle Dynamics bridges (`.car`, `.aer`, `.mat`), 7-DOF dynamic maneuvers (`fsae-aero dynamic`), and A/B wake-drag reports (`fsae-aero delta-report <ab_case.json>`).

#### Optimization Constraints & Data-Source Maturity

*To prevent misinterpreting prototype modules or illustrative demos as active default sign-off gates, the exact integration state in the current codebase is disclosed below:*

| Capability | Current Execution Status | Notes & Data Source Disclosure |
|---|---|---|
| `--opt-strategy {adjoint_sqp,adjoint_ego,sensitivity_map_only}` | **Active in CLI / CAD Opt** | Runs FFD/rigid optimization, adjoint-screened EGO, or $G^1$ VTU sensitivity output |
| Trust-region step clamping (`--max-step-mm`) & `--keepout-stl` SDF | **Active in CAD Opt** | Clamps design excursions; `--frozen-tags` masks surface sensitivity on frozen styling regions |
| `--opt-recipe`, `--wad-mode`, `--max-step-mm` flags | **Parsed & Logged in CLI/Schema** | Standard CAD SQP optimizes single-point aerodynamic load (`constraints=None`); full multi-yaw WAD, axle lift split (`CL_f/CL_r/AB_f`), cooling flow protection, and KS thickness/LE-radius/slot-gap constraints (`WindAveragedDragEvaluator`, `OEMConstraintSet`, `TimeAveragedLESAdjoint`, `GeometricGuardrailSet`) are verified via Python API |
| Post-Optimization Audit Gate (`run_post_opt_audit`) | **Python API + Report Embedding** | `ReportGenerator.generate(..., audit_gate=...)` embeds Markdown/HTML sign-off tables when supplied; not yet invoked automatically by default CLI `pipeline` |
| Studio A/B Delta, Cooling Card & FR Drag Split / `y+` | **Illustrative / Estimated** | Studio `run_delta_analysis` scales by `variant_scale` with sinusoidal demo gradient unless supplied real delta CFD; cooling card uses a 16-point correlation; FR breakdown splits components evenly (85% pressure / 15% friction) and estimates `y+`; `wake_drag` marks differences significant when `sigma_a = sigma_b = 0`—always supply real run scatter `sigma` for OEM A/B sign-off |

---

## 5. Verification & Validation

All published benchmarks, machine-readable scorecards, and timing profiles live under [`benchmarks/`](benchmarks/). Statistics below report time-series **`cd_std`** (`±` standard deviation over the post-transient sampling window, not multi-run repeatability).

### 1. TUM DrivAer Fastback — High-Order CUDA FR (`p >= 3`, WALE LES, 51.2 m Open-Road Domain, BR = 0.0824%, Re = 4.90e6)

![TUM DrivAer Fastback FR WALE V&V](docs/figures/drivaer_fr_hp_vv.svg)

| Case | Setup (Resident FP32 CUDA) | Elements / Orders | Total DOFs | Steps | $C_D$ Mean $\pm$ `cd_std` | $C_L$ Mean | Error vs TUM Ref |
|---|---|---|---:|---:|---:|---:|---:|
| `F_S_L8_p3_MGRW` | Smooth underbody, $h_{\min}=0.20\text{ m}$, MGRW | 5,636 (`p=3`) | 1.44M | 6,000 | $0.32712 \pm 0.07771$ | +0.44438 | +34.62% (+84.1 counts) |
| `F_S_L9_p3_MGRW` | Smooth underbody, $h_{\min}=0.10\text{ m}$, MGRW | 19,986 (`p=3`) | 5.12M | 16,000 | $0.25950 \pm 0.01449$ | +0.07969 | +6.79% (+16.50 counts) |
| `F_S_L9_hpAMR_MGRW` | Smooth-gated `h/p`-AMR, MGRW | 24,389 (`p=3/4`: 506 `p=4`) | 6.37M | 8,000 | **$0.25290 \pm 0.00402$** | +0.21289 | **+4.07% (+9.90 counts)** |
| `F_S_L9_p3_SGSW` | Smooth underbody, $h_{\min}=0.10\text{ m}$, Fixed Ground (SGSW) | 19,986 (`p=3`) | 5.12M | 6,400 | $0.24773 \pm 0.01025$ | +0.25694 | — |
| `F_D_L9_p3_MGRW` | Detailed underbody, $h_{\min}=0.10\text{ m}$, MGRW | 19,986 (`p=3`) | 5.12M | 10,000 | $0.25241 \pm 0.01068$ | +0.10770 | -8.21% (-22.59 counts) |

*TUM reference (Heft et al., 2012): `F_S` $C_D = 0.243$, `F_D` $C_D = 0.275$, $\Delta C_D(F_D - F_S) = +0.032$ (`+32.00 counts`).*
- **Moving Ground Effect**: Comparing uniform `L9 p=3` moving-ground/rotating-wheel (`MGRW`) vs stationary floor (`SGSW`) captures underbody suction relief ($\Delta C_L = -0.17725$).
- **Critical Underbody Delta Limitation**: At uniform $h_{\min} = 0.10\text{ m}$, 40–80 mm detailed underbody exhaust/sump cavities remain under-resolved, yielding $\Delta C_D(F_D - F_S) = -7.09\text{ counts}$ (opposite sign vs TUM `+32.00 counts`, within unsteady shedding uncertainty). **This benchmark demonstrates solver trend capability, not multi-count OEM styling sign-off precision.** See [`benchmarks/reports/drivaer_fr_hp_vv.md`](benchmarks/reports/drivaer_fr_hp_vv.md) & [`benchmarks/scorecards/drivaer_fr_hp_vv.json`](benchmarks/scorecards/drivaer_fr_hp_vv.json).

### 2. Three-Element FSAE Front Wing Optimization & Cross-Grid Verification

| Benchmark Study | Baseline `L6` | Optimizer `L6` Output | Independent `L6` Re-Eval | Independent `L7` Fine-Mesh Verification |
|---|---|---|---|---|
| **A. Parametric 3-Element Wing** ([scorecard](benchmarks/scorecards/front_wing_gpu_opt_e2e.json), RTX 4090, fixed bounds) | `22.27 N`, `L/D 0.854` | `+325.84%` downforce, `L/D 2.549` (`feasible=true, success=false`) | `22.27 -> 62.22 N` (`+179.40%`, `L/D 2.061`) | **`130.00 -> 127.36 N` (`-2.03%`, 4,000 steps, `res=3.08e-4`, `L/D 2.247 -> 2.211`)** — L6 gain did not hold on L7 |
| **B. External 7,424-tri STL Wing** ([report](benchmarks/reports/front_wing_t4_opt_e2e.md), Tesla T4, ride height `30->5 mm`) | `31.21 N`, `L/D 0.823` | `+223.78%` (`101.06 N`, `L/D 2.200`, `feasible=true`) | `31.21 -> 101.06 N` (`+223.79%`) | **`71.95 -> 188.93 N` (`+162.59%`, `L/D 1.718 -> 3.436`)** — gain retained across refinement |

![FSAE Front Wing Optimization E2E & Cross-Grid Verification](docs/figures/front_wing_opt_e2e.svg)

| Dual-Zone Camber CST + 8-Layer Strand Hex-BL Overset (`k-ω SST`) | 3D Parametric Front Wing (`L7 k-ω SST` Computed Surface `Cp`) |
| :---: | :---: |
| ![Camber CST + Strand Hex-BL Overset](docs/figures/fsae_wing_2d_section.svg) | ![3D Front Wing L7 SST Surface Cp](docs/figures/fsae_wing_3d_highres.svg) |

---

## 6. Hardware, Memory & Scaling

- **Single-GPU FR Residency vs Historical CPU MPI**: Resident FP32 CUDA `L8 p=3` (`1.44M` DOFs, `49.0 MB` resident solver state VRAM) steps in **`0.605 ms/step`** on RTX 4090 and **`0.520 ms/step`** on RTX PRO 6000 Blackwell, compared to `252.65 ms/step` on an earlier 96-core CPU MPI `L8 p=2` run (`608,688` DOFs)—note these compare different polynomial orders, DOF counts, and numerical precision. `L9 p=3` (`5.12M` DOFs) fits in `177.3 MB` solver-state VRAM (`2.409 ms/step` RTX 4090 / `1.736 ms/step` RTX PRO 6000 Blackwell); CAD ingest, octree construction, post-processing, and adjoint runs require additional host/device memory.
- **Multi-GPU Scaling Guidance (When NOT to Use Multi-GPU)**:

![Multi-GPU Scaling Study (8x RTX 4090 D)](docs/figures/gpu_v3_scaling_speedup.svg)

Do **not** split small or medium meshes across multiple GPUs—PCIe/MPI halo exchange overhead dominates:
- `L7` 3D front wing (`~35k` cells): 8×RTX 4090 D runs **slower** than 1 GPU (`0.52x` WM-IBM, `0.45x` Cut-Cell).
- `L9 p=3` DrivAer (`5.01M` DOFs, `173.8 MB` VRAM on RTX PRO 6000): 1 GPU runs **`1.414 ms/step`** vs **`37.104 ms/step`** on 2 GPUs with host-staged MPI (`26x` slower).
- Positive multi-GPU speedup appears only once per-GPU work approaches saturation (e.g., `459,460` cells -> `1.16x` on 2 GPUs; multi-GB meshes exceeding single-card VRAM). See [`benchmarks/reports/mpi_gpu_4090d_v3_fused.md`](benchmarks/reports/mpi_gpu_4090d_v3_fused.md).

---

## 7. CLI Reference & Documentation Index

| Task | Command |
|---|---|
| CAD Inspect / Preview / Solve | `fsae-aero pipeline presets/fsae_pipeline.yaml --cad <car.stl> --to-stage import_cad --json` |
| 7-Stage Coupled Pipeline & Tolerance | `fsae-aero pipeline presets/fsae_pipeline.yaml --diff adjoint --output build/pipeline --json` / `fsae-aero tolerance presets/fsae_fsi_opt.yaml --diff adjoint --json` |
| Shape / Attitude Optimization | `fsae-aero opt presets/fsae_fsi_opt.yaml --cad <wing.stl> --region front_wing --opt-mode ffd --linear-solver auto --diff adjoint --json` |
| Dynamic Maneuvers / Coastdown / Points | `fsae-aero dynamic presets/fsae_pipeline.yaml --maneuver all --json` · `fsae-aero coastdown <file.csv> --json` · `fsae-aero energy-lts <case.json> --json` |
| Solver Controls (`solve`) | `--mesh-mode {fr_hp,fr_overset}`, `--fr-order {2,3,4}`, `--turb-model {none,wale,mixing_length,sa,sst_2003,sst_wf,sst_ddes,sst_iddes}`, `--ground-bc {moving_wall,stationary_wall,slip}`, `--time-scheme {ssprk3,rk324,rkc2}`, `--pmg`, `--dual-time-dt`, `--lts-order {2,3}`, `--wafr`, `--adjoint-mode {discrete,ift,revolve}` |

### Glossary & Further Documentation

- **Acronyms**: **FR** (Flux Reconstruction), **VCJH/ESFR** (Vincent-Castonguay-Jameson-Huynh energy-stable FR), **WALE LES** (Wall-Adapting Local Eddy-Viscosity subgrid LES), **WM-IBM** (Wall-Modeled Immersed Boundary Method), **SRD** (State Redistribution for small cut cells), **WAD** (Wind-Averaged Drag, SAE J1252 / 3-pt OEM yaw), **LTS (Solver)** (Local Time Stepping) vs **LTS (Vehicle)** (Lap Time Simulation).
- **Platform & Benchmark Docs**: [`docs/WINDOWS_GUIDE.md`](docs/WINDOWS_GUIDE.md) · [`benchmarks/reports/drivaer_fr_hp_vv.md`](benchmarks/reports/drivaer_fr_hp_vv.md) · [`benchmarks/reports/drivaer_t4_benchmark.md`](benchmarks/reports/drivaer_t4_benchmark.md) · [`benchmarks/reports/front_wing_t4_opt_e2e.md`](benchmarks/reports/front_wing_t4_opt_e2e.md) · [`benchmarks/reports/hybrid_overset_ibm_t4_scaling.md`](benchmarks/reports/hybrid_overset_ibm_t4_scaling.md) · [`benchmarks/reports/mpi_gpu_4090d_v3_fused.md`](benchmarks/reports/mpi_gpu_4090d_v3_fused.md) · [`benchmarks/reports/nsys_mpi_gpu_profile.md`](benchmarks/reports/nsys_mpi_gpu_profile.md) · [`benchmarks/reports/gate3_showcase.md`](benchmarks/reports/gate3_showcase.md)
- **Developer Documentation & Architecture**: [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) · [`AGENTS.md`](AGENTS.md) · [`docs/repo_dag.json`](docs/repo_dag.json)
