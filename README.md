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

### 1. DrivAer Fastback V&V (Mesh Independence, Moving Ground & h/p AMR)
![DrivAer Fastback V&V Benchmark](docs/figures/drivaer_vv_benchmark.svg)

### 2. High-Precision FSAE Front Wing Adjoint Optimization (+223.8% Downforce, L/D 0.82 -> 2.20)
![FSAE Front Wing Adjoint Optimization E2E](docs/figures/front_wing_opt_e2e.svg)

| Gate 3 2D Three-Element CST FSI-AD | Gate 3 3D Embedded Wing FSI-AD |
| :---: | :---: |
| ![Gate 3 2D Optimization](benchmarks/reports/gate3_2d.svg) | ![Gate 3 3D Optimization](benchmarks/reports/gate3_3d.svg) |

### 3. Multi-GPU MPI + Fused CUDA Kernels & Zero-Hardcoding Blind Scheduler (8×RTX 4090 D)
![8x RTX 4090 D Fused CUDA Scaling](docs/figures/gpu_v3_scaling_speedup.svg)

---

Gate 0 exercises an artificial-compressibility flux reconstruction (AC-FR)
solver on a two-dimensional, unit-span wing section. The three inclined
elements have explicit solid boundaries on a body-fitted hex mesh. The case
includes a moving floor, a porous radiator and an optional wheel MRF source.
Short preset runs check signs, finiteness and integration. Treat the loads as
startup transients until convergence and mesh independence have been established.

## Install with Approach 2A

Use Python 3.10+, Linux, CMake 3.21+, C11/C++17 and OpenMP. Run the examples
from the project root. The Python package depends on the published IntellFOAM
API. The native extension optionally links the installed CMake package.
Only the adapter in `compat.py` imports upstream modules.

For a binary installation, set `INTELLFOAM_WHEEL` to the distribution file.
Supply the matching directory containing `libintellfoam_probe.so` as
`IR_BUILD` if the wheel does not discover it automatically.

```sh
export CUDA_VISIBLE_DEVICES="" IR_BUILD=build-ci OMP_NUM_THREADS=2
python -m pip install "$INTELLFOAM_WHEEL" '.[test]'
cmake -S . -B build-ci -DCMAKE_BUILD_TYPE=Release
cmake --build build-ci
export FSAE_EXT="$PWD/build-ci/libfsae_ext.so"
fsae-aero doctor --json
```

For local development, set `INTELLFOAM_PYTHON` to the directory containing
the Python package and `INTELLFOAM_PREFIX` to the installed SDK prefix.
The example assumes an existing upstream CPU probe in its build-ci directory.
Use a Python environment with NumPy, SciPy, PyYAML and pytest installed.
Install the torch extra to exercise the real no-grad context.

```sh
cp .env.local.example .env.local
cp CMakeUserPresets.json.example CMakeUserPresets.json
. ./.env.local
python -m pip install -e . --no-deps
CC=clang cmake --preset cpu
cmake --build build-ci
python -m pytest -q
```

Set `OMP_ROOT` if the SDK needs a custom LLVM libomp prefix. The CPU preset
requires `IntellFOAM::synth`. A plain configure also supports a standalone
extension. Enable `FSAE_CUDA` or `IR_CUDA` only on the remote GPU host.

## Run

```sh
fsae-aero doctor --profile t4 --json
fsae-aero check presets/fsae_screen.yaml --profile 'RTX 4060' --json
fsae-aero prep presets/fsae_baseline.yaml --max-wall-sec 30 --auto-downgrade --json
fsae-aero solve presets/fsae_screen.yaml --diff off --json
```

The default preset is `fsae_screen.yaml` (p=1, 12 steps). The baseline uses
p=2 and 24 steps. `prep` constructs and checks the mesh in
memory and returns counts and the minimum Jacobian. `solve` does the same
preparation, then advances with RK3(2)4. Output includes convergence status.
The CLI returns exit code 2 with structured errors on invalid input.

* The 48 by 20 background grid doubles along each section axis per
  `mesh.level`. The optional `mesh.n_cells` and `mesh.dofs` reserve larger
  planning floors. Actual geometry is determined by level. The budget API
  also models octree refinement with `dimension=3`.
* Strict `check` rejects estimates over 80% of total VRAM, available RAM
  allowance or the requested wall time. Use `--ram-budget-mib` to lower the
  host allowance. Automatic downgrading reduces p first, then refinement.
  Wall time is a planning heuristic (four RHS evaluations per step at
  3 million DOF updates/s plus 0.1 s). The integration loop checks elapsed
  time after each step. This excludes mesh preparation.
* The default backend is native CPU. `--profile` selects a budget model.
  On the T4, `--backend cuda` rechecks physical capacity. Low-FP64 profiles
  select mixed precision with f32 extension arrays and an f64 AC v3 state.
  Wall friction uses double Newton iterations. The host exchanges samples
  and distributes the traction and porous loads at each FR stage.
* Use SI units. The inlet points along +x. Lift is positive along +y and
  L/D uses downforce divided by drag. `%Front` uses the vertical load
  centroid and axles at x=0 and x=wheelbase. `mdot_rad` averages mass flow
  through the 0.1 m core. D and F are isotropic inverse permeability and
  inertial resistance in m⁻² and m⁻¹. The native ABI accepts diagonal
  tensors. Choose `spalding` or `reichardt`. Set `wheel_omega` in rad/s
  about +z for the wheel zone centered at (1.1, 0.1) m.
* The AD switch dispatches directly to forward evaluation when disabled,
  under `torch.no_grad()`, or with `compute_grad=False`. An explicit
  `--diff adjoint` overrides YAML. Python callers can supply an adjoint
  callback. Use `opt` for the coupled design workflow.

## Gate 2 embedded front wing

```sh
fsae-aero solve presets/gate2_wing.yaml --diff off --json
fsae-aero aeromap presets/gate2_wing.yaml --sweep speed=75,74 --output build/map --json
fsae-aero report presets/gate2_wing.yaml --sweep speed=75,74 --output build/report --json
```

The gate preset is a synthetic flexibility test. A 1.4 m span, 0.3 m chord
box wing at 12° starts 25 mm above the road. Its effective modulus of 95 MPa
and 75 m/s inlet exercise large motion. These screening values and the coarse
octree are for coupling regression only. The surface can cut a cell inside
the gap, so the test checks geometry survival and discrete closure without
establishing mesh-independent ground-effect loads.

* Add an `fsi` mapping with `enabled: true` to use the 3D solver with
  `solve`. Presets without this block retain the Gate 0 section solve.
  Maps and reports use the 3D wing, rigid by default. The wing uses +z up,
  independent of the section axes. `fsi.level` sets octree depth in a
  1.76 m cube. `fsi.structure` accepts wing dimensions, element counts
  and material parameters from `WingStructFEMSolver`. Python callers can
  supply a triangulated `ingest.Surface` in the wing's material frame.
* Sweep any of `ride_height_front`, `ride_height_rear`, `pitch_deg`,
  `yaw_deg` and `speed` by repeating `--sweep` for different axes.
  Front height sets the minimum initial gap. Height difference adds rake
  over the wheelbase. Ground speed scales with inlet speed. Only converged
  points seed later solves. Both commands export CSV and JSON. Reports
  include the full sweep and the last point's KPIs, VTU, Markdown and
  HTML, plus an offscreen screenshot when pvpython succeeds.
* Each inexact Gauss–Seidel sweep integrates clipped pressures and shear
  against triangle shape functions, transfers nodal loads with the
  transpose of the displacement map and solves static equilibrium.
  The default four sweeps cap early fluid advances at 140, 180 and 220
  steps. Every advance is capped by `steps`. Aitken relaxation starts at
  `fsi.relaxation` (0.85). Updated vertices are always relative to the
  reference wing. Rebuilt leaves sample the previous fluid state.
  Success requires both `fluid_tol` and the maximum absolute unrelaxed
  displacement residual `displacement_tol` (m) on the evaluated geometry.
  Short runs can return `converged: false`. The independent pad load uses
  a 150 mm square and the 10 mm limit.
* `coupling_overhead_pct` compares non-fluid work against the sum of timed
  fluid calls. The T4 scorecard's `overhead_pct` compares median coupled
  and independent rigid forward times over three pairs with identical
  initial flow and stopping tolerance. Both exclude initial setup. All
  geometry rebuilds and warm starts between sweeps are timed.

## Gate 3 steady design demos

```sh
fsae-aero opt presets/fsae_fsi_opt_2d.yaml --diff adjoint --max-wall-sec 300 --output build/section --json
fsae-aero opt presets/fsae_fsi_opt.yaml --diff adjoint --max-wall-sec 900 --output build/wing --json
fsae-aero opt --diff off --json
```

The default optimization case is the 3D wing. Both presets default to a
single forward evaluation. With AD enabled, SLSQP minimizes signed CL A
at 30 m/s. Set `optimization.method` to `L-BFGS-B` for the augmented
Lagrangian driver. The CLI reports optimizer termination separately from
feasibility and re-evaluates the best feasible iterate. The optional output
directory receives Markdown, an SVG pressure projection and a VTU with
deformed triangles, Cp and displacement.

* The 2D problem solves one interior x-z layer of an extruded three-element
  CST section. The section force scales with span and the interface uses
  a constant spanwise displacement mode. Controls are the upper and lower
  CST weights, incidence and height of each element. Horizontal positions
  and trailing-edge thicknesses stay fixed.
* The 3D problem generates a millimetre front-wing STL with duplicates,
  inconsistent winding and a collapsed triangle, reads it through ingest
  and sets 27 mm initial clearance. A symmetric Bernstein cage adjusts
  height at three chordwise stations. Both demos vary one common SIMP
  density, with a cubic stiffness law and fixed transfer weights.
* The pad is 150 mm square at the outboard trailing corner. Limits are
  10 mm pad motion, 8 mm aerodynamic droop, 5 mm remaining clearance,
  42–48% front balance and a stress safety factor of two. Balance includes
  a fixed rear downforce area at the rear axle (`optimization.rear_area`
  in m²). These small grids and effective isotropic solids are regression
  examples. The stress allowable is illustrative. Real design decisions
  require mesh refinement and independent material and load validation.

The optimizer uses an f64 steady Newton solve. On a T4, CUDA handles
Delta-SRD, off-wall samples, local clipping derivatives and structural
solves. Host code handles the octree, integrated AC face fluxes, sparse
LU, its transpose and ordered accumulation. Sparse factorization targets
small design problems. The discrete derivative holds connectivity,
exchange donors and active branches fixed. It can jump when a vertex
crosses a grid plane, the donor changes or competing extrema switch.
The linearization covers the wing farfield, moving floor, mixing length
and equilibrium wall laws. It excludes wheel rotation, porous zones,
pressure-gradient corrections and fourth-difference filtering.

Python callers can use `workflows.optimization.problem` to obtain the
model, design and bounds. With AD active, `model(x)` returns values and
gradient dictionaries. Use `model(x, compute_grad=False)` for values only.
`model.as_torch_module()` returns a scalar objective. The upstream bridge
receives host design values and uses DLPack for the CUDA gradient.
The off-path test times dispatch around the same forward call and checks
Python allocation peaks and that no reverse work runs.

## Remote verification

The launcher takes the runtime root understood by
`collect_runtime_bundle`. Use an authorized Colab account. The generated
job contains private runtime sources. Keep it outside the repository and
remove it after use. Check usage and confirm the session list is empty
before and after each serial run, including on failure.

```sh
work=$(mktemp -d)
python -m fsae_aero.colab.launch_t4 "$INTELLFOAM_RUNTIME" "$work/gate.py"
colab usage
colab sessions
colab run --gpu T4 --session "fsae-gate1-t4-$(date +%Y%m%d-%H%M%S)" --timeout 600 "$work/gate.py"
colab sessions
rm "$work/gate.py"
rmdir "$work"
```

The job verifies its archive digest, builds the probe and ten extension
kernels for sm_75, records register counts and requires zero stack, spills
and CUDA local memory. Weighted SRD and Delta-SRD use the same gather
kernel in each precision. Both entry points are checked independently
against the CPU with absolute tolerances of 1e-12 (f64) and 1e-6 (f32).
The job also runs the full test suite and the Gate 0 CUDA section.

Gate 1 uses a parametric Fastback with wheels for two separate checks.
AC face fluxes run on the CPU with CUDA off-wall shear and Delta-SRD.

* The Tier 1 timing includes mesh construction, solver setup and 100
  transient steps. The plan reserves 300,000 cells under an 80% cap on
  8 GiB. The scorecard records actual leaves, sampled device memory,
  mesh closure and the change in volume integrals across redistribution.
* The drag regression uses the smaller level-6 mesh and 6,000 steps per
  ground condition. It averages the last 30 samples spaced 100 steps
  apart. The moving-ground case includes wheel rotation. This checks the
  screening model against a target of 0.243 with tolerance 0.012.

The JSON following `GATE1_RESULT=` supplies
`benchmarks/scorecards/gate1_t4.json`.

For Gate 2 pass `--gate gate2` to the launcher and use a fresh
`fsae-gate2-t4-` session with the same timestamp convention. The job
runs the complete tests, Gate 0 CUDA check, CUDA structural solves,
hybrid cut-cell solves, a two-speed map and report checks. Save the JSON
after `GATE2_RESULT=` in `benchmarks/scorecards/gate2_t4.json`.
The launcher defaults to Gate 1 and also accepts `--gate gate0`.

For Gate 3 pass `--gate gate3` and use a fresh `fsae-gate3-t4-` session.
The full suite runs both CLI demos, the central differences and the Torch
backward test on the CUDA backend. The JSON after `GATE3_RESULT=` supplies
`benchmarks/scorecards/gate3_t4.json`. Use `--gate all` for the combined
gate run.

## Local Desktop Client & 7-Stage Pipeline

Launch the standalone local desktop workstation directly (no browser tab
needed):

```sh
./scripts/intellaero-studio.sh
# Or via CLI entrypoints:
fsae-aero desktop --window auto
intellaero-studio --window tk
```

`--window auto` selects the first available native window host (`webview` ->
`qt` -> standalone chromeless `--app` window -> pure-Python `tk` workstation).
Install a Linux application launcher shortcut with `fsae-aero desktop --install-shortcut`.
Run the full 7-stage engineering pipeline non-interactively via:

```sh
fsae-aero pipeline presets/fsae_pipeline.yaml --diff adjoint --output build/pipeline --json
```

## V&V Benchmarks & High-Precision Optimization Results

All public verification reports, GPU scorecards, scaling studies, and high-precision adjoint optimization benchmarks are archived under `benchmarks/`:

- **DrivAer Fastback V&V** (mesh independence, h/p AMR, wind-tunnel correlation): [DrivAer T4 Benchmark Report](benchmarks/reports/drivaer_t4_benchmark.md) & [Scorecard JSON](benchmarks/scorecards/drivaer_t4_benchmark.json)
- **High-Precision FSAE Front Wing Adjoint Optimization E2E**: [Front Wing T4 Optimization Report](benchmarks/reports/front_wing_t4_opt_e2e.md) & [Scorecard JSON](benchmarks/scorecards/front_wing_t4_opt_e2e.json)
- **Gate 0–3 FSI-AD Showcase & Scorecards**: [Gate 3 Showcase](benchmarks/reports/gate3_showcase.md), [Showcase Gallery](benchmarks/reports/showcase_gallery.md), and [Gate 0](benchmarks/scorecards/gate0_t4.json) / [Gate 1](benchmarks/scorecards/gate1_t4.json) / [Gate 2](benchmarks/scorecards/gate2_t4.json) / [Gate 3](benchmarks/scorecards/gate3_t4.json)
- **Overset / WM-IBM / Cut-Cell T4 & 8×RTX 4090 D Fused CUDA Scaling**: [Hybrid Overset-IBM T4 Scaling](benchmarks/reports/hybrid_overset_ibm_t4_scaling.md), [8×RTX 4090 D Fused v3 Validation](benchmarks/reports/mpi_gpu_4090d_v3_fused.md), [Nsight Systems Profiling](benchmarks/reports/nsys_mpi_gpu_profile.md), and [Blind-Test v3 Scorecard](benchmarks/scorecards/mpi_gpu_4090d_v3_fused.json)

## Automotive & FSAE Engineering Modules (Phase R1–R4)

- **Rotating Wheel & Wheelhouse**: RWBC, Rim MRF Coriolis, Moving WM-IBM, Rotor-Disk, and contact-patch plinth slicing (`fsae_aero.physics.rotating_wheel`)
- **Porous Cooling, AGS & Fan Disk**: Anisotropic Darcy-Forchheimer core fitting (NNLS), AGS shutter modulation, 3D actuator-disk fan, Weltens uniformity $\gamma$, $\varepsilon$-NTU heat rejection, and exact Rank-1 adjoint VJP (`fsae_aero.physics.porous_cooling`)
- **A/B Styling Delta & Sobolev $H^1$ Sensitivity**: Near-field $C_d(x)$ buildup, Cogotti micro-drag $C_{dl}$, Maskell FFT vortex drag, WLTP R154 checks, and surface Laplace-Beltrami gradient smoothing (`fsae_aero.post.wake_drag`, `fsae_aero.post.delta_report`, `fsae_aero.optim.sobolev_smoother`)
- **Track Correlation & Energy/LTS**: SAE J2263 / WLTP integral coastdown, suspension linear-potentiometer downforce/CoP inversion, WLTC/CLTC-P EV range sensitivity, and FSAE 5-event points LTS (`fsae_aero.validation.coastdown`, `fsae_aero.workflows.vehicle_energy_lts`)

## Cross-Platform Usage, Security Audit & Agent Onboarding

- **Windows & WSL2 Guide**: [`docs/WINDOWS_GUIDE.md`](docs/WINDOWS_GUIDE.md) (`scripts/intellaero-studio.bat`, `scripts/intellaero-studio-wsl.bat`)
- **Security & Maintainability Audit**: [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md)
- **Agent Onboarding & Machine-Readable DAG**: [`AGENTS.md`](AGENTS.md) & [`docs/repo_dag.json`](docs/repo_dag.json)

