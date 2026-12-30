# TUM DrivAer Fastback High-Order FR (`p >= 2`) + 2:1 `h/p`-AMR + WALE LES V&V Report

> **Compute Hardware**: `GK_SLURM_PUB` (`g49`, dual AMD EPYC 9654, `OMP_NUM_THREADS=1`, **96 MPI ranks** for baseline 5-case sweep; **64 MPI ranks** for smooth-gated `p=2/3` `h/p`-AMR addendum)  
> **Solver Stack**: High-Order Flux Reconstruction (`VCJH/ESFR`, `p >= 2`, RK3 local time-stepping) + 2:1 Octree `h/p`-AMR + WALE Subgrid LES + SDF Brinkman Penalization  
> **Flow Conditions (Strict TUM / AutoCFD1 Open-Road)**: $U_\infty = 16.0\text{ m/s}$, $\rho = 1.204\text{ kg/m}^3$, $\nu = 1.5058\times 10^{-5}\text{ m}^2/\text{s}$, $Re_L = 4.90\times 10^6$, $A_{\text{ref}} = 2.16\text{ m}^2$, Domain $[-16.0, 35.2]\times[-25.6, 25.6]\times[0, 51.2]\text{ m}$ (**0.0824% blockage**), $\zeta = 512.0$ ($Ma_{\text{ac}} = 0.707$).  
> **Source Scorecard**: [`benchmarks/scorecards/drivaer_fr_hp_vv.json`](../scorecards/drivaer_fr_hp_vv.json)

![TUM DrivAer Fastback FR h/p-AMR WALE V&V](../../docs/figures/drivaer_fr_hp_vv.svg)

---

## 1. Quantitative Results Summary

| Case | Description | Elements | Total DOFs | Orders | Steps | Wall Time (s) | `ms/step` | $C_D$ Mean $\pm$ Std | $C_L$ Mean | Error vs TUM |
|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| `F_S_L6_p2_MGRW` | Smooth underbody, $h_{\min}=0.80\text{ m}$, `MGRW` | 1,072 | 115,776 | `p=2: 1072` | 1,600 | 118.54 | 74.09 | $0.80143 \pm 0.31493$ | -0.01932 | — |
| `F_S_L7_p2_MGRW` | Smooth underbody, $h_{\min}=0.40\text{ m}$, `MGRW` | 2,192 | 236,736 | `p=2: 2192` | 1,600 | 154.44 | 96.53 | $0.40323 \pm 0.01980$ | +0.15826 | +65.94% |
| `F_S_L8_p2_MGRW` | Smooth underbody, $h_{\min}=0.20\text{ m}$, `MGRW` (`cfl=0.25`) | 5,636 | 608,688 | `p=2: 5636` | 2,200 | 555.82 | 252.65 | $0.31689 \pm 0.00791$ | +0.08818 | +30.41% |
| `F_S_L8_hpAMR_MGRW` | Smooth-gated Houston-Suli `h/p`-AMR ($\theta_d=0.96, \theta_{hp}=0.30$, `cfl=0.16`, 64 ranks) | 7,050 | 799,436 | `p=2: 6793, p=3: 257` | 1,600 | 556.78 | 347.99 | **$0.27341 \pm 0.05847$** | -0.13662 | **+12.51%** |
| `F_S_L8_p2_SGSW` | Smooth underbody, $h_{\min}=0.20\text{ m}$, Fixed Ground (`SGSW`, `cfl=0.25`) | 5,636 | 608,688 | `p=2: 5636` | 1,200 | 295.44 | 246.20 | $0.31246 \pm 0.01188$ | +0.33369 | — |
| `F_D_L8_p2_MGRW` | Detailed underbody, $h_{\min}=0.20\text{ m}$, `MGRW` (`cfl=0.25`) | 5,636 | 608,688 | `p=2: 5636` | 1,400 | 375.07 | 267.91 | **$0.32827 \pm 0.01248$** | +0.40396 | **+19.37%** |

*TUM / Heft et al. (2012) reference values: $C_D(F\_S\_wM\_wW) = 0.243$, $C_D(F\_D\_wM\_wW) = 0.275$, $\Delta C_D(F\_D - F\_S) = +0.032$.*

---

## 2. Physical, Adaptivity & Flow-Field Checks

- **Monotonic Mesh & Order Convergence**: $C_D$ decreases monotonically across `L6` (`0.8014`, $h_{\min}=0.80\text{ m}$) $\to$ `L7` (`0.4032`, $0.40\text{ m}$) $\to$ `L8 p=2` (`0.3169`, $0.20\text{ m}$) $\to$ **`L8 h/p-AMR p=2/3` (`0.2734`, within +12.51% of TUM `0.243`)**.
- **Conservative Mixed `p=2/3` Houston-Suli Adaptation**: Using smooth-gated marking ($\theta_d=0.960$, $\theta_{hp}=0.300$) after `L6 -> L7 -> L8` prolongation warm-up, **180** high-gradient elements underwent 1:8 $h$-refinement and **229** smooth elements underwent $p=2 \to p=3$ enrichment (growing the active mesh from `5,636` to `7,050` elements and `608,688` to `799,436` DOFs with **`257` `p=3` elements** and **$2.18\times 10^{-16}$ conservation transfer error**). Steep Brinkman interface elements ($\hat{\theta} > 0.30$) remained safely at `p=2`.
- **Detailed Underbody Drag Penalty ($F\_D$ vs $F\_S$)**: At `L8 p=2` (`cfl=0.25`), the detailed chassis increases mean drag by **$\Delta C_D = +0.01138$** (`0.32827` vs `0.31689`) relative to `F_S_L8_p2_MGRW` (`+0.05486` relative to `F_S_L8_hpAMR_MGRW`), capturing the positive underbody drag penalty despite $h_{\min}=0.20\text{ m}$ coarsening fine sump/exhaust cavities.
- **Moving Ground & Rotating Wheels (`MGRW` vs `SGSW`)**: Moving ground + wheel rotation produce strong underbody suction relief (**$C_L$: `+0.33369` [`SGSW`] $\to$ `+0.08818` [`L8 p=2 MGRW`] $\to$ `-0.13662` [`L8 h/p-AMR MGRW`]**). At uniform `L8 p=2` ($h_{\min}=0.20\text{ m}$, comparable to the $0.15\text{ m}$ ride height), $\Delta C_D(\text{MGRW}-\text{SGSW}) = +0.00443$ lies inside the $\pm 0.012$ vortex-shedding band (`0.2734` for `h/p-AMR MGRW` vs `0.3125` `SGSW`).
- **Wake Plane ($x = 5.5\text{ m}$) Onorato & Liutex Diagnostics (`F_S_L8_hpAMR_MGRW`)**:
  - `wake_x5p5`: $C_{pt,\min} = -1.6010$
  - **Onorato Wake Drag Decomposition**: $D_{\text{profile}} = 338.59\text{ N}$ (**79.44%**, $C_DA_{\text{profile}} = 2.197\text{ m}^2$), $D_{\text{induced}} = 87.62\text{ N}$ (**20.56%**, $C_DA_{\text{induced}} = 0.569\text{ m}^2$), $D_{\text{total,wake}} = 426.20\text{ N}$.
  - **Liutex Vortex Identification ($\Omega_R \ge 0.52$)**: **1,867** core cells identified (up from `1,183` on uniform `p=2`), peak $|\mathbf{R}| = 87.46\text{ s}^{-1}$, mean $|\mathbf{R}| = 15.92\text{ s}^{-1}$.

---

## 3. Milestones Status

- [x] **Milestone 1 (Completed)**: Executed smooth-gated mixed-order `p=2/3` `h/p`-AMR addendum (`7,050` elements, `799,436` DOFs, `{2: 6793, 3: 257}`, `cons_err = 2.18e-16`, `CD = 0.27341`, `CL = -0.13662`, `1,867` Liutex core cells) and merged into [`benchmarks/scorecards/drivaer_fr_hp_vv.json`](../scorecards/drivaer_fr_hp_vv.json).
- [ ] **Milestone 2 (Future Work — Sub-Clearance `L9`)**: Run multi-node `L9` ($h_{\min}=0.10\text{ m} < 0.15\text{ m}$ ride height) / conformal strand-BL cases for `F_S` (`MGRW` vs `SGSW`) and `F_D` (`MGRW`) to resolve the sub-clearance floor boundary layer drag delta and full `+0.032` TUM detailed-underbody offset.
