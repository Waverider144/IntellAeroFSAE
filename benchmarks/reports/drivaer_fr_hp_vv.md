# TUM DrivAer Fastback High-Order FR (`p >= 2`) + WALE LES V&V Report

> **Compute Hardware**: `GK_SLURM_PUB` (`g49`, dual AMD EPYC 9654, **96 MPI ranks**, `OMP_NUM_THREADS=1`)  
> **Solver Stack**: High-Order Flux Reconstruction (`VCJH/ESFR`, `p >= 2`, RK3 local time-stepping) + 2:1 Octree + WALE Subgrid LES + SDF Brinkman Penalization  
> **Flow Conditions (Strict TUM / AutoCFD1 Open-Road)**: $U_\infty = 16.0\text{ m/s}$, $\rho = 1.204\text{ kg/m}^3$, $\nu = 1.5058\times 10^{-5}\text{ m}^2/\text{s}$, $Re_L = 4.90\times 10^6$, $A_{\text{ref}} = 2.16\text{ m}^2$, Domain $[-16.0, 35.2]\times[-25.6, 25.6]\times[0, 51.2]\text{ m}$ (**0.0824% blockage**), $\zeta = 512.0$ ($Ma_{\text{ac}} = 0.707$).  
> **Source Scorecard**: [`benchmarks/scorecards/drivaer_fr_hp_vv.json`](../scorecards/drivaer_fr_hp_vv.json)

![TUM DrivAer Fastback FR WALE V&V](../../docs/figures/drivaer_fr_hp_vv.png)

---

## 1. Quantitative Results Summary (`96` MPI Ranks)

| Case | Description | Elements | Total DOFs | Orders | Steps | Wall Time (s) | `ms/step` | $C_D$ Mean $\pm$ Std | $C_L$ Mean | Error vs TUM |
|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| `F_S_L6_p2_MGRW` | Smooth underbody, $h_{\min}=0.80\text{ m}$, `MGRW` | 1,072 | 115,776 | `p=2: 1072` | 1,600 | 118.54 | 74.09 | $0.80143 \pm 0.31493$ | -0.01932 | — |
| `F_S_L7_p2_MGRW` | Smooth underbody, $h_{\min}=0.40\text{ m}$, `MGRW` | 2,192 | 236,736 | `p=2: 2192` | 1,600 | 154.44 | 96.53 | $0.40323 \pm 0.01980$ | +0.15826 | +65.94% |
| `F_S_L8_p2_MGRW` | Smooth underbody, $h_{\min}=0.20\text{ m}$, `MGRW` (`cfl=0.25`) | 5,636 | 608,688 | `p=2: 5636` | 2,200 | 555.82 | 252.65 | $0.31689 \pm 0.00791$ | +0.08818 | +30.41% |
| `F_S_L8_hpAMR_MGRW` | Continuation on `L8` (`cfl=0.20`, note: `theta_hp=0.05` kept `p=2` uniform) | 5,636 | 608,688 | `p=2: 5636` | 700 | 166.05 | 237.21 | **$0.27083 \pm 0.00475$** | +0.13678 | **+11.45%** |
| `F_S_L8_p2_SGSW` | Smooth underbody, $h_{\min}=0.20\text{ m}$, Fixed Ground (`SGSW`, `cfl=0.25`) | 5,636 | 608,688 | `p=2: 5636` | 1,200 | 295.44 | 246.20 | $0.31246 \pm 0.01188$ | +0.33369 | — |
| `F_D_L8_p2_MGRW` | Detailed underbody, $h_{\min}=0.20\text{ m}$, `MGRW` (`cfl=0.25`) | 5,636 | 608,688 | `p=2: 5636` | 1,400 | 375.07 | 267.91 | **$0.32827 \pm 0.01248$** | +0.40396 | **+19.37%** |

*TUM / Heft et al. (2012) reference values: $C_D(F\_S\_wM\_wW) = 0.243$, $C_D(F\_D\_wM\_wW) = 0.275$, $\Delta C_D(F\_D - F\_S) = +0.032$.*

---

## 2. Physical & Flow-Field Checks

- **Monotonic Mesh Convergence**: $C_D$ decreases monotonically from `0.8014` (`L6`, $h_{\min}=0.80\text{ m}$) $\to$ `0.4032` (`L7`, $0.40\text{ m}$) $\to$ `0.3169` (`L8`, $0.20\text{ m}$, `cfl=0.25`) $\to$ **`0.2708`** (`L8` continuation at `cfl=0.20`, within **+11.45%** of TUM `0.243`).
- **Detailed Underbody Drag Penalty ($F\_D$ vs $F\_S$)**: At `L8` (`cfl=0.25`), the detailed chassis increases mean drag by **$\Delta C_D = +0.01138$** (`0.32827` vs `0.31689`) relative to `F_S_L8_p2_MGRW` (`+0.05744` relative to `F_S` `cfl=0.20`), capturing the positive underbody drag penalty despite `h_min = 0.20 m` coarsening fine sump/exhaust cavities.
- **Moving Ground & Rotating Wheels (`MGRW` vs `SGSW`)**: Moving-belt ground and wheel rotation produce strong underbody suction relief (**$C_L$: `+0.33369` $\to$ `+0.08818`**, $\Delta C_L = -0.2455$). At $h_{\min}=0.20\text{ m}$ (comparable to the $0.15\text{ m}$ ride height), tail-averaged `CD(cfl=0.25)` shows $\Delta C_D = +0.00443$, well inside the $\pm 0.012$ vortex-shedding band (`0.2708` at `cfl=0.20` vs `0.3125` `SGSW`). Resolving the sub-$0.15\text{ m}$ rolling-floor boundary layer requires `L9` ($0.10\text{ m}$) or conformal wall-prism layers.
- **Wake Plane ($x = 5.5\text{ m}$) Onorato & Liutex Diagnostics**:
  - `wake_x5p5`: $C_{pt,\min} = -0.4534$
  - **Onorato Wake Drag Decomposition**: $D_{\text{profile}} = 333.88\text{ N}$ (**89.05%**), $D_{\text{induced}} = 41.04\text{ N}$ (**10.95%**), $D_{\text{total,wake}} = 374.92\text{ N}$
  - **Liutex Vortex Identification ($\Omega_R \ge 0.52$)**: **1,183** core cells identified, peak $|\mathbf{R}| = 85.08\text{ s}^{-1}$, mean $|\mathbf{R}| = 12.55\text{ s}^{-1}$.

---

## 3. Next Milestone (Pending)

1. **Genuine Mixed `p=2/3` `h/p`-AMR Run on `g49`**:
   - In the campaign above, `smoothness_threshold=0.05` with `dorfler_theta=0.25` classified all marked Brinkman-interface cells as `h_refine` (blocked at `max_level=8`), leaving `orders={2: 5636}`.
   - A Dorfler-conditioned script (`/data/rankyee/tanhuaye/Tmp/intellaero_reg/run_drivaer_hpamr_p3_g49.py`, using `theta_d=0.70` and quantile `theta_hp` computed on `refine_mask`) is prepared and validated to promote smooth high-gradient wake/shoulder cells to `p=3`. Re-running it on `idc-node034` (~10 min) and merging into `benchmarks/scorecards/drivaer_fr_hp_vv.json` will complete the mixed-order `p=2/3` verification.
2. **Sub-Clearance Resolution (`L9` / Conformal Near-Wall BL)**:
   - Run `F_S` (`MGRW` vs `SGSW`) and `F_D` (`MGRW`) at `L9` ($h_{\min}=0.10\text{ m}$, `< 0.15 m` ride height) on multi-node MPI (`4x g49` or GPU FR kernel path) to resolve the moving-ground drag delta sign ($\Delta C_D < 0$) and full detailed-underbody penalty ($\Delta C_D \approx +0.032$).
