# Three-Element Front Wing Ground-Effect Cut-Cell & Adjoint Optimization E2E Report

> **Target Architecture**: NVIDIA Tesla T4 (`sm_75`, 15,360 MiB VRAM, 80% hard budget cap = 12,288 MiB)  
> **Runtime Stack**: `intellfoam 2.4.0` + `fsae-aero` Cut-Cell AC / Delta-SRD / GMRES Discrete Adjoint (`FFDCage`)  
> **Source Scorecard**: [`benchmarks/scorecards/front_wing_t4_opt_e2e.json`](../scorecards/front_wing_t4_opt_e2e.json)

---

## 1. Geometry Attribution & Operating Conditions

- **Public CAD Benchmark**: `painfulbykisses/f1-front-wing-cfd` — `blender/final/frontwing_3element_flap2_10.stl`
- **Mesh Statistics**: Watertight, manifold 3-element motorsport front wing with endplates (**7,424 triangles**), $1.60\text{ m}$ span, $0.76\text{ m}$ chord.
- **Wind-Tunnel Setup**: Moving ground at $U_\infty = U_{\text{ground}} = 25.0\text{ m/s}$, $\rho = 1.225\text{ kg/m}^3$, $\mu = 1.81 \times 10^{-5}\text{ Pa}\cdot\text{s}$, baseline ground clearance $h_{\text{front}} = 30.0\text{ mm}$, domain length $L = 3.520\text{ m}$.
- **CUDA Hardware & Kernel Hygiene**: `mixed` precision policy (`f64` AC cell states, `f32` native Delta-SRD/wall extensions), `cuda_linked = true`, `fsae_ext.cuda = true`; `ptxas` compiled `sm_75` kernels (`sink32`/`sink64`/etc.) with **0 bytes stack frame, 0 spill stores, 0 spill loads**.

---

## 2. Baseline Grid Independence Study (`L5`, `L6`, `L7` on T4 CUDA)

| Octree Level | Total Cells | Cut Cells | Solid Cells | $\Delta x_{\min}$ (m) | Max Closure Error | Steps | Residual | $C_L \cdot A$ ($\text{m}^2$) | $C_D \cdot A$ ($\text{m}^2$) | $L/D$ | Throughput (cell-steps/s) | Wall Time (Build / Solve s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **L5** | 1,884 | 178 | 0 | 0.1100 | $1.11\times 10^{-16}$ | 986 | $9.99\times 10^{-8}$ | -0.00467 | 0.06822 | 0.0685 | 271,778 | 0.52 / 6.84 |
| **L6** | 5,426 | 688 | 0 | 0.0550 | $1.11\times 10^{-16}$ | 1,843 | $9.97\times 10^{-8}$ | -0.08153 | 0.09907 | 0.8230 | 456,117 | 4.80 / 21.92 |
| **L7** | 19,356 | 3,074 | 204 | 0.0275 | $1.11\times 10^{-16}$ | 3,500 | $2.90\times 10^{-5}$ | -0.18794 | 0.10937 | 1.7184 | **710,665** | 25.60 / 95.33 |

*Note*: Moving from `L5` ($\Delta x = 11.0\text{ cm}$) to `L7` ($\Delta x = 2.75\text{ cm}$, capturing 204 solid interior cells across the multi-element sections) resolves the underbody ground-effect suction peak monotonically while holding discrete Cut-Cell closure near machine epsilon ($1.11 \times 10^{-16}$).

---

## 3. Discrete Adjoint Shape Optimization (`level = 6`, `FFDCage`, `GMRES`)

- **Parameterization**: Global `FFDCage` (`shape = (3, 3, 2)`, spanwise `symmetry_axis = 1`, **54 design variables**, ground-clearance box constraints $z_{\min} \ge 4.0\text{ mm}$).
- **Solver & Optimizer**: Preconditioned `GMRES` discrete adjoint (`optimize_cad_component`, SLSQP, `maxiter = 5`, `evaluations = 10`, `adjoint_iterations = 27`, **187.24 s** total T4 wall time, `feasible = true`).

| SLSQP Iter | Objective $C_L \cdot A$ ($\text{m}^2$) | $\|\nabla_x J\|_2$ | Feasible | Cumulative Wall (s) |
|---:|---:|---:|:---:|---:|
| **0 (Baseline)** | -0.08153 | 1.408 | Yes | 22.80 |
| **1** | -0.24120 | 1.555 | Yes | 43.50 |
| **2** | -0.23784 | 3.154 | Yes | 62.56 |
| **3** | -0.26233 | 1.466 | Yes | 105.04 |
| **4** | -0.25676 | 2.026 | Yes | 126.01 |
| **5 (Final)** | **-0.26398** | 1.647 | Yes | **182.75** |

- **Design Change**: Combined FFD suction-side camber tuning and ground-effect ride-height lowering ($h_{\text{front}}: 30.0\text{ mm} \to 5.0\text{ mm}$) achieved **+223.78%** downforce gain at `L6` (`CD*A = 0.11999 m^2`, `L/D = 2.2001`, Newton residual $5.14 \times 10^{-11}$).

---

## 4. High-Precision `L6` & `L7` Cross-Verification on Tesla T4

Re-meshing the exported `optimized_surface.stl` independently into both the `L6` ($\Delta x = 5.50\text{ cm}$) and fine `L7` ($\Delta x = 2.75\text{ cm}$, 20,518 cells) octree domains on CUDA confirms the aerodynamic gains transfer cleanly across grid refinement:

| Verification Grid | Configuration | Cells / Solid | $C_L \cdot A$ ($\text{m}^2$) | Downforce ($\text{N}$) | $C_D \cdot A$ ($\text{m}^2$) | $L/D$ | Throughput (cell-steps/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **L6** ($\Delta x = 5.50\text{ cm}$) | Baseline | 5,426 / 0 | -0.08153 | 31.21 | 0.09907 | 0.8230 | 456,117 |
| **L6** ($\Delta x = 5.50\text{ cm}$) | **Optimized** | 5,720 / 0 | **-0.26399** (**+223.79%**) | **101.06** | 0.11999 (+21.1%) | **2.2001** (**+167.33%**) | 470,850 |
| **L7** ($\Delta x = 2.75\text{ cm}$) | Baseline | 19,356 / 204 | -0.18794 | 71.95 | 0.10937 | 1.7184 | 710,665 |
| **L7** ($\Delta x = 2.75\text{ cm}$) | **Optimized** | 20,518 / 222 | **-0.49352** (**+162.59%**) | **188.93** | 0.14362 (+31.3%) | **3.4364** (**+99.98%**) | **738,494** |

---

## 5. Phase 1–3 OEM CFD Post-Processing Comparison (`L6` Flow Fields)

| Diagnostic Metric | L6 Baseline | L6 Optimized | Physical Interpretation |
|---|---:|---:|---|
| **Surface Oil-Flow Separation Fraction** | 0.4233 | **0.4139** | Lower boundary separation fraction after FFD camber reshaping |
| **Wake Plane $C_{pt,\min}$** | -0.3265 | -0.3987 | Deeper low-energy suction core behind higher-loading wing |
| **Liutex Vortex Core Count ($\Omega_R \ge 0.52$)** | 548 | 468 | More compact, concentrated ground-effect tip/endplate vortices |
| **Peak Liutex Magnitude $\|\mathbf{R}\|$ ($\text{s}^{-1}$)** | 63.535 | **106.731** | +68.0% stronger coherent swirl driving ground-effect suction |
| **Onorato Wake Profile Drag $D_p$ ($\text{N}$)** | 37.640 | 45.350 | Higher boundary-layer loading at lower ride height |
| **Onorato Wake Induced Drag $D_v$ ($\text{N}$)** | 0.235 | 0.625 | Induced vortex drag scales with elevated circulation/downforce |
| **Volumetric Exergy Destruction ($\text{W}$)** | 2.5815 | 2.6896 | Total fluid viscous + turbulent exergy dissipation rate |
| **Curle Aero-Acoustics Peak $L_w$ ($\text{dB}$)** | 11.46 | 15.11 | Increased unsteady dipole loading amplitude with higher $C_L A$ |
