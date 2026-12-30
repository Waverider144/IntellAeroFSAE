# TUM DrivAer Fastback Resident FP32 CUDA FR (`p >= 3`) + 2:1 `h/p`-AMR + WALE LES V&V Report

> **Compute Hardware**: `GK_SLURM_PUB` `g49` (`NVIDIA GeForce RTX 4090`, full 6-case V&V suite in `173.36 s` total wall time) & `g60` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `0.520 ms/step` at `L8 p=3`, `1.736 ms/step` at `L9 p=3`)  
> **Solver Stack**: Resident-VRAM FP32 CUDA High-Order Flux Reconstruction (`p >= 3` strictly enforced on GPU; `p < 3` disabled on GPU) + WALE Subgrid LES + SDF Brinkman Penalization + Smooth-Gated 2:1 Octree `h/p`-AMR (`p=3/4`)  
> **Flow Conditions (Strict TUM / AutoCFD1 Open-Road)**: $U_\infty = 16.0\text{ m/s}$, $\rho = 1.204\text{ kg/m}^3$, $\nu = 1.5058\times 10^{-5}\text{ m}^2/\text{s}$, $Re_L = 4.90\times 10^6$, $A_{\text{ref}} = 2.16\text{ m}^2$, Domain $[-16.0, 35.2]\times[-25.6, 25.6]\times[0, 51.2]\text{ m}$ (**0.0824% blockage**), $\zeta = 512.0$ ($Ma_{\text{ac}} = 0.707$).  
> **Source Scorecard**: [`benchmarks/scorecards/drivaer_fr_hp_vv.json`](../scorecards/drivaer_fr_hp_vv.json)

![TUM DrivAer Fastback Resident GPU FR h/p-AMR WALE V&V](../../docs/figures/drivaer_fr_hp_vv.svg)

---

## 1. Quantitative Results Summary (`NVIDIA GeForce RTX 4090`, Resident FP32 CUDA)

| Case | Description | Elements | Total DOFs | Orders | VRAM (MB) | Steps | Wall Time (s) | `ms/step` | $C_D$ Mean $\pm$ Std | $C_L$ Mean | Error vs TUM |
|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `F_S_L7_p3_MGRW` | Smooth underbody, $h_{\min}=0.40\text{ m}$, `MGRW` | 2,192 | 561,152 | `p=3: 2192` | 18.77 | 4,000 | 1.146 | 0.286 | $0.26019 \pm 0.14123$ | +0.41203 | — |
| `F_S_L8_p3_MGRW` | Smooth underbody, $h_{\min}=0.20\text{ m}$, `MGRW` (`cfl=0.16`) | 5,636 | 1,442,816 | `p=3: 5636` | 49.04 | 6,000 | 3.630 | **0.605** | $0.32712 \pm 0.07771$ | +0.44438 | +34.62% |
| `F_S_L9_p3_MGRW` | Smooth underbody, $h_{\min}=0.10\text{ m}$ ($<0.15\text{ m}$ clearance), `MGRW` | 19,986 | 5,116,416 | `p=3: 19986` | 177.33 | 16,000 | 38.549 | **2.409** | **$0.25950 \pm 0.01449$** | +0.07969 | **+6.79%** |
| `F_S_L9_hpAMR_MGRW` | Smooth-gated Houston-Suli `h/p`-AMR ($\theta_d=0.999, \theta_{hp}=0.30$, `p=3/4`) | 24,389 | 6,367,048 | `p=3: 23883, p=4: 506` | **218.34** | 8,000 | 25.007 | **3.126** | **$0.25290 \pm 0.00402$** | +0.21289 | **+4.07%** |
| `F_S_L9_p3_SGSW` | Smooth underbody, $h_{\min}=0.10\text{ m}$, Fixed Ground (`SGSW`) | 19,986 | 5,116,416 | `p=3: 19986` | 177.33 | 6,400 | 15.416 | 2.409 | $0.24773 \pm 0.01025$ | **+0.25694** | — |
| `F_D_L9_p3_MGRW` | Detailed underbody, $h_{\min}=0.10\text{ m}$, `MGRW` (`cfl=0.12`) | 19,986 | 5,116,416 | `p=3: 19986` | 177.29 | 10,000 | 24.120 | 2.412 | $0.25241 \pm 0.01068$ | +0.10770 | **-8.21%** |

*TUM / Heft et al. (2012) reference values: $C_D(F\_S\_wM\_wW) = 0.243$, $C_D(F\_D\_wM\_wW) = 0.275$, $\Delta C_D(F\_D - F\_S) = +0.032$.*

---

## 2. Speedup vs 96-Core CPU MPI, Multi-GPU Scaling & Physical Findings

- **418×–486× Step Speedup vs 96-Core CPU MPI**:
  - Previously on 96 EPYC 9654 MPI ranks, `L8 p=2` (`608,688` DOFs) took **`252.65 ms/step`**.
  - On resident FP32 CUDA with **`p = 3`** (`1,442,816` DOFs — **2.37× more DOFs**), `F_S_L8_p3_MGRW` runs **`0.605 ms/step`** on RTX 4090 (**418× faster**) and **`0.520 ms/step`** on RTX PRO 6000 Blackwell (**486× faster**, `49.04 MB` VRAM).
  - Sub-clearance **`L9 p=3`** (`5,116,416` DOFs) fits in just **`177.33 MB` VRAM** at **`2.409 ms/step`** (RTX 4090) / **`1.736 ms/step`** (RTX PRO 6000 Blackwell); **`L9 h/p-AMR (p=3/4)`** (`6,367,048` DOFs) uses **`218.34 MB` VRAM** at **`3.126 ms/step`** (`2.308 ms/step` on RTX PRO 6000).
- **Sub-Clearance `L9` + `p=3/4` `h/p`-AMR Accuracy (+4.07% vs TUM `0.243`)**:
  - Uniform `L9 p=3` (`h_min = 0.10 m < 0.15 m` ground clearance, 16,000 steps) reaches **`CD = 0.25950 ± 0.01449`** (**+6.79%** vs TUM `0.243`).
  - Smooth-gated `L9 h/p-AMR` ($\theta_d=0.999, \theta_{hp}=0.300$) performs `590` 1:8 $h$-refinements and `450` $p=3 \to p=4$ enrichments (`24,389` elements, `506` `p=4` elements, conservation transfer error **`4.34e-16`**), lowering `CD` error to **`0.25290 ± 0.00402`** (**+4.07% vs TUM `0.243`**).
- **Moving Ground & Wheel Rotation (`MGRW` vs `SGSW`)**:
  - Switching from fixed floor (`SGSW`, `CL = +0.25694`) to moving ground + rotating wheels (`MGRW`, `CL = +0.07969`) produces strong underbody suction lift relief (**$\Delta C_L(\text{MGRW}-\text{SGSW}) = -0.17725$**). Smooth-floor drag remains within shedding uncertainty (`0.25950` vs `0.24773`, $\Delta C_D = +0.01177$, while `SGSW` hit its convergence check at step `6,400`).
- **Detailed Underbody (`F_D` vs `F_S`) Note**:
  - `F_D_L9_p3_MGRW` averages `0.25241 ± 0.01068` (`-8.21%` vs TUM `0.275`, rising to `0.27866` by step `10,000`). At uniform `L9` (`h_min = 0.10 m`), fine `0.04–0.08 m` `underbody_detailed` exhaust/sump cavities at `z = 0.146–0.298 m` remain sub-grid, placing mean `ΔCD(F_D - F_S_L9) = -0.00709` inside the `±0.015` unsteady shedding band; local `tag_levels={"underbody_detailed": 10}` expands the mesh to `82,167` elements (`21.03M` DOFs) for cavity-resolved studies.
- **Wake Plane ($x = 5.5\text{ m}$) Onorato & Liutex Diagnostics (`F_S_L9_hpAMR_MGRW`)**:
  - `wake_x5p5`: $C_{pt,\min} = -1.2420$
  - **Onorato Wake Drag**: $D_{\text{profile}} = 124.63\text{ N}$ (**80.39%**, $C_DA_{\text{profile}} = 0.809\text{ m}^2$), $D_{\text{induced}} = 30.41\text{ N}$ (**19.61%**, $C_DA_{\text{induced}} = 0.197\text{ m}^2$), $D_{\text{total,wake}} = 155.05\text{ N}$.
  - **Liutex Vortex Cores ($\Omega_R \ge 0.52$)**: **6,022** core cells identified (vs `1,867` on `L8 p=2/3` CPU), peak $|\mathbf{R}| = 210.29\text{ s}^{-1}$, mean $|\mathbf{R}| = 29.17\text{ s}^{-1}$.
- **Single- vs 2-GPU Strong Scaling (`g60`, `L9 p=3`, `19,566` elements, `5,008,896` DOFs, 200 steps)**:
  - **1 GPU** (resident `step_n`): `0.2828 s` (**`1.414 ms/step`**), `173.81 MB` VRAM, `residual = 3462.9987`.
  - **2 GPUs** (host-staged MPI halo exchange, 600 stage syncs): `7.4207 s` (**`37.104 ms/step`**), `190.56 MB` total VRAM, `residual = 3462.9990` (matches 1 GPU to **`1e-7`**). Because `L9 p=3` requires under `200 MB` VRAM, single-GPU residency eliminates 3×/step PCIe/MPI host stalls and is `26×` faster than 2-GPU host-staged MPI; multi-GPU targets multi-GB meshes exceeding single-card VRAM.
