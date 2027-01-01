# Phase T1–T4: GPU-Native & AD-Compatible Time Integration, Bucketed LTS, and Weight-Adjusted FR Benchmark Report

Measured on **GK_SLURM_PUB** (`NVIDIA GeForce RTX 4090`, CUDA `sm_89`, **0 bytes spill stores/loads** across all T1–T3 kernels).
Machine-readable scorecard: [`benchmarks/scorecards/lts_wafr_ad_benchmark.json`](../scorecards/lts_wafr_ad_benchmark.json).

---

## Executive Summary

| Track | Capability | Key Verified Metric |
|---|---|---|
| **T1 — LSRK / RKC2 / FAS $p$-MG / BDF2** | `rk324`, `rkc2(s)`, `OctreePMGSolver`, `DualTimeBDF2Solver` | L8 DrivAer (`5,636` elems, `1.44M` DOFs): `0.688 ms/step` (`rk324`, `54.54 MB`), `0.740 ms/step` (`rkc2_s4`, `60.04 MB`), `0.312 s` for `3` BDF2 steps (`60` inner iters) |
| **T2 — Bucketed Explicit LTS** | `BucketedOctreeLTS` (orders 2 & 3) + CUDA subset RHS (`fsae_octree_fr_eval_rhs_subset`) | L7 DrivAer (`1,814` elems, `6` buckets, `dt_ratio = 32x`): `1.428x` algorithmic speedup, discrete conservation error `3.67e-18` |
| **T3 — Matrix-Free WAFR Mass** | `WAFRMassOperator` (`P_q diag(1/w_q) V_q M_hat^{-1}`) + CUDA shared-mem kernels & exact VJP | `8,000` elements: **64x** VRAM reduction at `p=3` (`125.0 -> 1.95 MB`, apply `1.76 ms`, VJP `2.924 ms`); **125x** at `p=4` (`476.84 -> 3.81 MB`, apply `2.782 ms`, VJP `6.792 ms`) |
| **T4 — AD-Compatible Adjoint** | `IFTAdjointSolver` (FP64 restarted GMRES) + `RevolveCheckpointer` (Griewank–Walther) | Steady IFT: **`0` stored trajectory states**; Unsteady Revolve (`N_t=200, c=6`): peak `5` checkpoints (**40.0x** tape VRAM reduction, `4.74x` recomputation) |

---

## 1. Phase T1: Low-Storage Runge–Kutta, Chebyshev RKC2, FAS $p$-Multigrid, and Dual-Time BDF2

L8 DrivAer Fastback (`p=3`, WALE LES, moving ground + rotating wheels, `5,636` octree elements, `1,442,816` DOFs) on RTX 4090:

| Scheme | Measured Steps | Wall Time (s) | ms / Step | Device VRAM (MB) |
|---|---:|---:|---:|---:|
| `ssprk3` (3-reg baseline) | 200 | 0.1053 | 0.527 | 49.04 |
| `rk324` (`RK3(2)4[2R+]`, 2-reg) | 200 | 0.1376 | 0.688 | 54.54 |
| `rkc2_s4` (4-stage Chebyshev) | 150 | 0.1109 | 0.740 | 60.04 |

- **Dual-Time BDF2 (`DualTimeBDF2Solver`)** with `rk324` pseudo-time smoother on the L8 DrivAer case completed `3` physical time steps (`60` inner iterations total) in `0.312 s`.
- **Matrix-Free FAS $p$-Multigrid (`OctreePMGSolver`, `p=3 -> 2 -> 1`)** on L6 DrivAer (`918` elements) reduced the steady residual to `0.5576x` in `4` V-cycles.
- **Viscous Stability Unit Verification (`test_t1_rkc2_viscous_stability_and_bdf2_pmg`)**: At `nu=0.35` and `dt = 12x` the explicit SSP-RK3 blow-up limit, SSP-RK3 diverged while `RKC2(s=6)` remained bounded and stable.

---

## 2. Phase T2: Power-of-2 Bucketed Flux-Conservative Explicit LTS

- `BucketedOctreeLTS` assigns elements into power-of-2 buckets constrained by 1-level neighbor grading and accumulates exact time-integrated Riemann fluxes across coarse-fine bucket interfaces, supporting both CPU heterogeneous $hp$-octrees and CUDA active-subset RHS evaluation (`fsae_octree_fr_eval_rhs_subset`).
- **L7 DrivAer LTS Benchmark (`1,814` elements, `nu=1e-4`, `dt_macro / dt_min = 32.0`)**:
  - Bucket population `{0: 1072, 1: 250, 2: 192, 3: 130, 4: 124, 5: 46}` (`6` active buckets).
  - Element RHS evaluations reduced from `116,096` (global stepping equivalent) to `81,308` (**`1.428x`** algorithmic speedup; `56.507 s` CPU wall time).
  - **Discrete conservation relative error**: **`3.6658e-18`** across multi-bucket subcycling.

---

## 3. Phase T3: Matrix-Free Weight-Adjusted FR (`WAFRMassOperator`)

Following Chan et al. (*SISC* 2017) and Cicchino & Nadarajah (*JCP* 2025), the curved-element inverse mass operator is factored as
$$M_e^{-1} \approx P_q \operatorname{diag}(1 / \mathbf{w}_{q,e}) V_q \hat{M}^{-1},$$
requiring only $O((p+1)^3)$ per-element quadrature weights instead of dense $(p+1)^6$ elemental matrices, with an exact analytical VJP ($\bar{\mathbf{w}}_q = -\mathbf{w}_q^{-2} \odot (\mathbf{a} \odot \mathbf{b})$) avoiding any matrix factorization inside AD tapes.

GPU shared-memory kernel measurements (`8,000` elements on RTX 4090, `3 <= p <= 4` enforced):

| Order $p$ | DOFs (`8,000` elems) | Apply Kernel (ms) | VJP Kernel (ms) | Dense $M_e^{-1}$ VRAM (MB) | WAFR Weights VRAM (MB) | VRAM Reduction |
|---:|---:|---:|---:|---:|---:|---:|
| `p=3` | 512,000 | 1.760 | 2.924 | 125.00 | 1.95 | **64.0x** |
| `p=4` | 1,000,000 | 2.782 | 6.792 | 476.84 | 3.81 | **125.0x** |

- Verified SPD preservation under $10^4\times$ Brinkman contrast, high-order curved polynomial accuracy (`< 2e-3` rel error), and VJP parity against finite differences (`< 1e-8`) and CUDA FP32 (`test_t3_wafr_accuracy_spd_vjp_and_cuda`).

---

## 4. Phase T4: Zero-Trajectory-VRAM Steady IFT & Revolve Binomial Checkpointing

- **`IFTAdjointSolver`**: Solves $\left(\frac{\partial \mathbf{R}}{\partial \mathbf{U}}\right)^T \boldsymbol{\psi} = \mathbf{g}_U$ via matrix-free restarted MGS GMRES in FP64 on the converged steady state, requiring **`0` stored trajectory states** (`stored_trajectory_states=0`) and verified against finite-difference parameter sensitivities to `< 1e-6`.
- **`RevolveCheckpointer`**: Implements Griewank–Walther binomial checkpoint scheduling under a hard checkpoint slot budget $c$. For `N_t = 200` unsteady steps with `c = 6` slots:
  - Peak stored states: **`5`** (**`40.0x`** tape memory reduction) with a **`4.74x`** forward recomputation factor and exact gradient match (`< 1e-12` vs full tape in unit tests).

---

## 5. Verification Summary

- **`GK_SLURM_PUB` CUDA Build (`idc-node031`, `sm_89`)**: Clean compilation with **`0` bytes stack frame / `0` bytes spill stores / `0` bytes spill loads** on all new T1–T3 kernels (`octree_wafr_apply_kernel`, `octree_wafr_vjp_kernel`, `octree_fr_rk324_stage_kernel`, `octree_fr_rkc2_stage_kernel`, `octree_fr_bdf_adjust_rhs_kernel`).
- **`GK_SLURM_PUB` GPU Test Suite**: `pytest -v tests/test_time_integrators_t1_t4.py tests/test_hp_ac_fr_solver.py` passed **`17/17`** (`0 failed, 0 skipped`).

---

## Method References

- **`RK3(2)4[2R+]`** low-storage explicit Runge–Kutta smoother and **`RKC2(s)`** Chebyshev stabilized explicit smoother (`fsae_aero.physics.octree_pmg`).
- **Matrix-free FAS $p$-Multigrid & Dual-Time BDF1/BDF2** (`OctreePMGSolver`, `DualTimeBDF2Solver`).
- **Power-of-2 Bucketed Flux-Conservative Explicit LTS** (`BucketedOctreeLTS`, `fsae_octree_fr_eval_rhs_subset`).
- **Weight-Adjusted FR (`WAFRMassOperator`)**: Chan et al. (*SISC* 2017), Chan & Wilcox (*JCP* 2019), and Cicchino & Nadarajah (*JCP* 2025).
- **Zero-trajectory-VRAM Steady IFT & Griewank–Walther Binomial Checkpointing (`RevolveCheckpointer`)** (`fsae_aero.optim.adjoint_time`).
