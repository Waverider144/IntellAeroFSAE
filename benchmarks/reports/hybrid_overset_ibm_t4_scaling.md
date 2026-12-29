# GPU Regression & Hybrid WM-IBM / Strand Hex-BL Overset Scaling Report (Tesla T4)

> **Target Architecture**: NVIDIA Tesla T4 (`sm_75`, 15,360 MiB VRAM, 80% hard budget cap = 12,288 MiB)  
> **Runtime Stack**: `intellfoam 2.4.0` + `fsae-aero` (WM-IBM, Overset IHC/MLS, Multi-Strand Hex-BL)  
> **Source Scorecard**: [`benchmarks/scorecards/hybrid_overset_ibm_t4_scaling.json`](../scorecards/hybrid_overset_ibm_t4_scaling.json)

---

## 1. Colab Tesla T4 GPU `pytest` Regression

Executed with `CUDA` enabled (`cuda_available = true`, `probe_cuda_linked = true`, `fsae_ext.cuda = true`; `ptxas` 0 stack/spill bytes):

- **Suites**: `test_gate0_foundation.py`, `test_gate1_cutcell_srd.py`, `test_gate2_fsi_units.py`, `test_ibm_wm_adjoint.py`, `test_overset_core.py`, `test_hex_bl_strand.py`, `test_hybrid_e2e.py`
- **Result**: **56 passed, 0 failed, 0 skipped** in **89.13 s** (`85.09 s` pytest runtime).
- **Environment Note**: Available free host RAM on the standard Colab T4 VM (`host_memory_mib = 6,080.7 MiB`) excluded the two synthetic 300k-cell RAM budget cases (`test_tier1[300000-*]`, deselected `2`), which expect `5,126.95 MiB` inside the conservative RAM planner cap. All CUDA kernel parity, Cut-Cell SRD, FSI adjoint, WM-IBM, Overset, Strand Hex-BL, and Hybrid E2E tests passed.

---

## 2. Part A — Force-Source-Term WM-IBM Scaling (`L4 -> L7`, $\eta = 10^{-10}$)

Geometry: 3-element motorsport front wing `frontwing_3element_flap2_10.stl` (7,424 tris, $h_{\text{front}} = 30.0\text{ mm}$, $U_\infty = 25.0\text{ m/s}$, pointwise-implicit Brinkman $\eta = 10^{-10}$ + wall-modeled shear):

| Level | Cells | Band Cells | $\Delta x_{\min}$ (m) | Steps | Residual | Build / Solve (s) | Throughput (cell-steps/s) | VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **L4** | 708 | 250 | 0.2200 | 959 | $9.90\times 10^{-9}$ | 0.233 / 4.586 | 148,047 | 105.0 |
| **L5** | 1,884 | 720 | 0.1100 | 1,500 | $3.97\times 10^{-8}$ | 0.801 / 9.948 | 284,068 | 105.0 |
| **L6** | 5,356 | 2,510 | 0.0550 | 1,500 | $2.92\times 10^{-6}$ | 4.652 / 15.882 | 505,857 | 105.0 |
| **L7** | 19,020 | 9,466 | 0.0275 | 1,000 | $9.57\times 10^{-5}$ | 30.613 / 27.152 | **700,503** | 105.0 |

- **Stability & Scaling**: Pointwise-implicit Brinkman penalization at $\eta = 10^{-10}$ exhibits zero small-cell CFL instability across all grid levels, scaling T4 throughput **4.73×** from `148.0k` to `700.5k cell-steps/s` at a flat `105 MiB` GPU footprint.
- **Physical Comparison Note**: Isotropic Brinkman smearing ($\varepsilon = 0.75\,\Delta x$) over thin wing sections smears the pressure jump across cut boundaries (`CD*A` drops `33.58 -> 1.62` as $\Delta x$ refines `0.22 -> 0.0275 m`), confirming why isotropic WM-IBM best serves complex chassis/suspension hardware while thin high-lift wings benefit from body-fitted Strand Hex-BL + Overset.

---

## 3. Part B — Multi-Strand Hex-BL + Overset Scaling (`4, 6, 8` Layers on T4)

Foreground body-fitted Strand Hex-BL (430 working surface facets, automatic slot collision clipping) coupled to `L5` background octree (`1,884` cells), 400 steps on Tesla T4 CUDA (downforce-positive convention $-F_z / q_\infty$):

| BL Layers | BL Cells | Total Cells | Min Jacobian | Clipped Fraction | Orphans | Mean $y^+$ | BL Gen / Assembly / Solve (s) | Throughput (cell-steps/s) | Downforce $C_L A$ ($\text{m}^2$) | Drag $C_D A$ ($\text{m}^2$) | $L/D$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4** | 1,658 | 3,542 | $7.2\times 10^{-7}$ | 5.81% | **0** | 83.82 | 0.85 / 0.62 / 5.08 | 279,193 | 0.3315 | 0.3781 | 0.8768 |
| **6** | 2,452 | 4,336 | $6.9\times 10^{-7}$ | 8.60% | **0** | 84.41 | 1.17 / 0.91 / 6.54 | 265,224 | 0.3644 | 0.3444 | 1.0580 |
| **8** | 3,276 | 5,160 | $4.1\times 10^{-7}$ | 8.60% | **0** | **54.72** | 1.54 / 0.84 / 7.12 | **289,830** | **0.4143** | **0.3296** | **1.2571** |

- Tightening near-wall normal clustering across `4 -> 6 -> 8` layers reduces $y^+$ (`83.8 -> 54.7`) and improves both downforce (**+25.0%**) and $L/D$ (**+43.4%**) with strictly positive Jacobians and zero orphan cells.

---

## 4. Part C — 5-Pose Remesh-Free Overset Pitch Sweep on T4 CUDA

Running `run_overset_rigid_sweep` (`pitch_deg in {-4, -2, 0, +2, +4}`, 5-layer foreground Strand Hex-BL + `L5` background octree):

- **Mesh Rebuilds**: `background_rebuilds = 1`, `bl_rebuilds = 1` (**zero mesh regeneration across all 5 poses**)
- **Total Wall Time**: **5.402 s** (**1.080 s / pose** on T4)

| Pitch (deg, nose-down negative) | Orphans | Downforce $-F_z/q_\infty$ ($\text{m}^2$) | Drag $C_D A$ ($\text{m}^2$) | $L/D$ |
|---:|---:|---:|---:|---:|
| **-4.0** (nose-down) | 0 | **0.87475** | 0.60832 | **1.4380** |
| **-2.0** | 0 | 0.66594 | 0.55679 | 1.1960 |
| **0.0** (baseline) | 0 | 0.45595 | 0.52032 | 0.8763 |
| **+2.0** | 0 | 0.24176 | 0.49434 | 0.4890 |
| **+4.0** (nose-up) | 0 | 0.02732 | 0.48314 | 0.0565 |
