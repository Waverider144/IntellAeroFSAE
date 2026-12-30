# IntellAero-FSAE

**Language**: **English** | [简体中文](README.zh-CN.md)

**Differentiable Cut-Cell / WM-IBM / Overset FSAE & Automotive CFD, FSI-AD Optimization, and OEM Post-Processing Workstation.**

```mermaid
flowchart LR
  CAD["CAD / Dirty STL<br/>(.CATPart / .cgr / .stl / .obj)"] --> Mesh["2:1 Octree + Cut-Cell / WM-IBM<br/>+ Strand Hex-BL / Overset"]
  Mesh --> Physics["Physics & R1-R2<br/>(Rotating Wheel / MRF · Radiator / AGS / Fan)"]
  Physics --> Solver["Blind-Test CUDA / MPI Solver<br/>(65.6x Fused .cu Kernels)"]
  Solver --> Opt["FSI-AD & Sobolev H1<br/>Shape + Tolerance Opt"]
  Solver --> Post["Studio GUI & R3-R4<br/>(Liutex / Onorato / Coastdown / WLTC-FSAE)"]
```

## Visual Benchmark Highlights

### 1. TUM DrivAer Fastback V&V (`F_S_wM_wW` `5.5k` Tris, `L4–L7`, Multi-Level Feature `h`-AMR `L8` Mirrors/Wheels, `k-ω SST 2003` & `P_T`-Laplacian AMR on RTX 4090)
![DrivAer Fastback V&V Benchmark](docs/figures/drivaer_vv_benchmark.svg)
- **Multi-Level Feature `h`-AMR (`L8` Mirrors & Wheels, `dx_min = 0.05 m`)**: `ML_L6_M8W8` (`20,238` cells — near uniform `L7` budget, `4.5x+` fewer cells than uniform `L8`, `closure <= 1.11e-16`) yields `Cd = 0.3102` (moving ground) / `0.3138` (fixed ground) / `0.3234` (`k-ω SST 2003`); `ML_L7_M8W8` (`30,598` cells, `1.63M cell-steps/s`) yields `Cd = 0.3187` / `0.3208`; 3-cycle progressive `|∇²P_T|·dx²` AMR refines `7,666 -> 13,707` cells in `36.6 s` (`cons err <= 1.87e-15`).

### 2. High-Precision FSAE Front Wing Adjoint Optimization (+325.8% L6 Downforce, L/D 0.85 -> 2.55, L7 `k-ω SST` Verification)
![FSAE Front Wing Adjoint Optimization E2E](docs/figures/front_wing_opt_e2e.svg)

| Unified-Envelope CST + 8-Layer Strand Hex-BL Overset (`y+=18.9`, `k-ω SST`) | 3D High-Res Parametric Front Wing + Endplates (Actual L7 `k-ω SST` Surface `Cp`) |
| :---: | :---: |
| ![Unified-Envelope Camber CST + 8-Layer Strand Hex-BL Overset](docs/figures/fsae_wing_2d_section.svg) | ![3D High-Res 3-Element Front Wing Optimization](docs/figures/fsae_wing_3d_highres.svg) |

### 3. Multi-GPU MPI + Fused CUDA Kernels & Zero-Hardcoding Blind Scheduler (8×RTX 4090 D)
![8x RTX 4090 D Fused CUDA Scaling](docs/figures/gpu_v3_scaling_speedup.svg)

---

## Install with Approach 2A

Supports Python 3.10+, Linux / Windows (native + WSL2), CMake 3.21+, C11/C++17, and OpenMP. Only [`src/fsae_aero/compat.py`](src/fsae_aero/compat.py) imports the upstream `intellfoam` runtime, and native extensions optionally link `IntellFOAM::synth`.

### Binary Wheel Install (Recommended for Teams)

```sh
export CUDA_VISIBLE_DEVICES="" IR_BUILD=build-ci OMP_NUM_THREADS=2
python -m pip install "$INTELLFOAM_WHEEL" '.[test]'
cmake -S . -B build-ci -DCMAKE_BUILD_TYPE=Release
cmake --build build-ci
export FSAE_EXT="$PWD/build-ci/libfsae_ext.so"
fsae-aero doctor --json
```

### Local Development

```sh
cp .env.local.example .env.local
cp CMakeUserPresets.json.example CMakeUserPresets.json
. ./.env.local
python -m pip install -e . --no-deps
CC=clang cmake --preset cpu
cmake --build build-ci
python -m pytest -q
```

- For native Windows builds (MSVC + `.dll` + Edge WebView2) and one-click **WSL2 + CUDA** launch, see [`docs/WINDOWS_GUIDE.md`](docs/WINDOWS_GUIDE.md).

---

## CLI Quickstart

```sh
# Hardware linkage & empirical blind-test scheduler diagnostics
fsae-aero doctor --json
fsae-aero blind-probe --json

# Preflight budget check & section solve
fsae-aero check presets/fsae_screen.yaml --profile 'RTX 4060' --json
fsae-aero prep presets/fsae_baseline.yaml --max-wall-sec 30 --auto-downgrade --json
fsae-aero solve presets/fsae_screen.yaml --diff off --json
```

- **Zero-Overhead AD Switch**: `--diff off` (or `torch.no_grad()`) bypasses adjoint allocations and reverse solves completely; `--diff adjoint` enables coupled FSI-AD sensitivities.
- **Discretization & Parallelism**: supports `--mesh-mode {cutcell,ibm,overset_hybrid}`, `--mpi` multi-GPU/CPU domain decomposition, and `--residual-interval auto` (selecting residual check cadence within a `<=5%` `MPI_Allreduce` overhead budget).

---

## Studio Desktop Client & Engineering Workflows

### Launch Local Desktop Workstation (Zero Browser Tabs)

```sh
# Linux
./scripts/intellaero-studio.sh
# Windows Native (prefers Edge WebView2)
scripts\intellaero-studio.bat
# Windows + WSL2 (full Linux CUDA / MPI)
scripts\intellaero-studio-wsl.bat
# Or via CLI:
fsae-aero desktop --window auto
```

The Studio UI separates **Solver Setup & Live Monitoring (`#solverPage`)** from the dedicated **Post-Processing Workstation (`#postStudioPage`)**, with bilingual EN/ZH support, dark mode, 3D surface scenes, and:
- **7-Stage Pipeline**: CAD import (`.CATPart/.cgr/.stl/.obj`) → 2:1 Cut-Cell/IBM/Overset mesh → Physics, Rotating Wheels & Radiator/AGS/Fan → Steady/MPI solve → Workshop Tolerance Sensitivity Ranking → FSI-AD Optimization → Automated Reports (Markdown / HTML / VTU).
- **Post-Processing Studio**:
  - **Vehicle Dynamics Bridge**: CarMaker `.car`, VI-Grade / Adams `.aer`, and Simulink `.mat` exports;
  - **Traditional & OEM Advanced CFD**: cumulative drag `CD*A(x)`, area-weighted `y+` QA, Liutex vortex cores, Onorato/Cogotti wake drag, Maskell FFT vortex drag, volumetric exergy loss, POD/DMD & Curle acoustics;
  - **Track Validation & Range/Points Calculators**: SAE J2263 / WLTP integral coastdown, linear-potentiometer CoP inversion, WLTC / CLTC-P EV range sensitivity, and FSAE 5-event points LTS.

### Non-Interactive CLI Workflows

```sh
# 7-stage engineering pipeline & workshop tolerance sensitivity
fsae-aero pipeline presets/fsae_pipeline.yaml --diff adjoint --output build/pipeline --json
fsae-aero tolerance presets/fsae_fsi_opt.yaml --diff adjoint --json

# Local FFD or rigid-rig optimization on external full-car CAD
fsae-aero opt presets/fsae_fsi_opt.yaml --cad model.CATPart --region front_wing --opt-mode ffd --linear-solver auto --diff adjoint --json

# 7-DOF dynamic maneuvers (braking dive / skidpad / DRS lag / curb buffeting FSI)
fsae-aero dynamic presets/fsae_pipeline.yaml --maneuver all --json

# Track coastdown correlation, EV/FSAE energy LTS, and A/B styling delta report
fsae-aero coastdown telemetry.csv --mass-kg 270 --a-ref 1.10 --json
fsae-aero energy-lts --json
fsae-aero delta-report ab_case.json --output build/delta_report --json
```

---

## V&V Benchmarks & Scorecards

All verification reports, GPU scorecards, scaling studies, and Nsight Systems profiles live under `benchmarks/`:

- **DrivAer Fastback V&V** (mesh independence, h/p AMR, wind-tunnel correlation): [DrivAer T4 Benchmark Report](benchmarks/reports/drivaer_t4_benchmark.md) & [Scorecard JSON](benchmarks/scorecards/drivaer_t4_benchmark.json)
- **High-Precision FSAE Front Wing Adjoint Optimization E2E**: [Front Wing T4 Optimization Report](benchmarks/reports/front_wing_t4_opt_e2e.md) & [Scorecard JSON](benchmarks/scorecards/front_wing_t4_opt_e2e.json)
- **Gate 0–3 FSI-AD Showcase & Scorecards**: [Gate 3 Showcase](benchmarks/reports/gate3_showcase.md), [Showcase Gallery](benchmarks/reports/showcase_gallery.md), and [Gate 0](benchmarks/scorecards/gate0_t4.json) / [Gate 1](benchmarks/scorecards/gate1_t4.json) / [Gate 2](benchmarks/scorecards/gate2_t4.json) / [Gate 3](benchmarks/scorecards/gate3_t4.json)
- **Overset / WM-IBM / Cut-Cell T4 & 8×RTX 4090 D Fused CUDA Scaling**: [Hybrid Overset-IBM T4 Scaling](benchmarks/reports/hybrid_overset_ibm_t4_scaling.md), [8×RTX 4090 D Fused v3 Validation](benchmarks/reports/mpi_gpu_4090d_v3_fused.md), [Nsight Systems Profiling](benchmarks/reports/nsys_mpi_gpu_profile.md), and [Blind-Test v3 Scorecard](benchmarks/scorecards/mpi_gpu_4090d_v3_fused.json)

## Automotive & FSAE Modules (Phase R1–R4)

- **Rotating Wheel & Wheelhouse**: RWBC, Rim MRF Coriolis, Moving WM-IBM, Rotor-Disk, and contact-patch plinth slicing (`fsae_aero.physics.rotating_wheel`)
- **Porous Cooling, AGS & Fan Disk**: Anisotropic Darcy-Forchheimer core fitting (NNLS), AGS shutter modulation, 3D actuator-disk fan, Weltens uniformity $\gamma$, $\varepsilon$-NTU heat rejection, and exact Rank-1 adjoint VJP (`fsae_aero.physics.porous_cooling`)
- **A/B Styling Delta & Sobolev $H^1$ Sensitivity**: Near-field $C_d(x)$ buildup, Cogotti micro-drag $C_{dl}$, Maskell FFT vortex drag, WLTP R154 checks, and surface Laplace-Beltrami gradient smoothing (`fsae_aero.post.wake_drag`, `fsae_aero.post.delta_report`, `fsae_aero.optim.sobolev_smoother`)
- **Track Correlation & Energy/LTS**: SAE J2263 / WLTP integral coastdown, suspension linear-potentiometer downforce/CoP inversion, WLTC/CLTC-P EV range sensitivity, and FSAE 5-event points LTS (`fsae_aero.validation.coastdown`, `fsae_aero.workflows.vehicle_energy_lts`)

## Cross-Platform Usage, Security Audit & Agent Onboarding

- **Windows & WSL2 Guide**: [`docs/WINDOWS_GUIDE.md`](docs/WINDOWS_GUIDE.md)
- **Security & Maintainability Audit**: [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md)
- **Agent Onboarding & Machine-Readable DAG**: [`AGENTS.md`](AGENTS.md) & [`docs/repo_dag.json`](docs/repo_dag.json)
