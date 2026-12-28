# IntellAero-FSAE Showcase Gallery: Pure CFD & FSI-AD Optimization

Verified across local CPU (`build-ci`) and Colab Tesla T4 (`sm_75`, 10/10 CUDA kernels `lmem_zero = True`).

## Part I — Pure CFD, Cut-Cell, FSI & Manufacturing Tolerance Cases

| Case | Key Highlights | Hardware & Time |
|---|---|---|
| **2D Three-Element Wing + Radiator (CUDA-FR-AC-v3)** | CL*A: -0.3677 m², CD*A: 0.3525 m², L/D: 1.0432 -, %Front: 63.71 % | Tesla T4 · mixed |
| **3D DrivAer Fastback + Tier 1 Screening (Cut-Cell + Delta-SRD)** | Moving-Ground CD: 0.2497 -, Fixed-Ground CD: 0.2531 -, |ΔCD| vs Wind Tunnel: 0.0067 (≤0.012), Tier-1 Cut-Cells: 293,609 cells | Tesla T4 · 293,609 cells · 40.3s |
| **3D Front Wing Two-Way Steady FSI (h = 25 mm)** | Initial Clearance: 25.00 mm, Max Elastic Droop: 5.054 mm, Final Clearance: 20.45 mm, Virtual Work Error: 5.11e-16 - | Tesla T4 · FSI overhead 5.67% |
| **3D Workshop Tolerance Tornado + 2:1 Balanced h/p AMR** | Top Workshop Error: 7.04% 1σ |ΔCL·A|, Top-1 Nonlinear Diff: 0.042% -, Min Allow Tolerance: 5.82 mm, AMR Cell Growth: 1184→2199 cells | Tesla T4 · Tolerance 3.57s · 98/98 passed |

## Part II — Coupled FSI-AD Optimization Cases

| Case | Key Improvements & Constraints | Hardware & Time |
|---|---|---|
| **2D Three-Element Wing FSI-AD Optimization** | Downforce Gain: +12.87% (-0.1557→-0.1757), L/D Efficiency: 1.882 (from 1.851), 200N Deflection: 1.480 mm (≤10), 30m/s Droop: 0.381 mm (≤8) | Tesla T4 · 21.04s (<5 min gate) |
| **3D Dirty-STL Front Wing FSI-AD Optimization** | Downforce Gain: +3.66% (-0.1198→-0.1241), L/D Efficiency: 2.176 (from 2.138), 200N Deflection: 5.613 mm (≤10), 30m/s Droop: 0.259 mm (≤8) | Tesla T4 · 11.88s (<30 min gate) |

## Launch Interactive Studio GUI

```bash
fsae-aero gui --host 127.0.0.1 --port 8765
```

## Visual Artifacts

- [Gate 3 Showcase Report](gate3_showcase.md)
- [2D Optimized Three-Element Wing](gate3_2d.svg)
- [3D Optimized Dirty-STL Front Wing](gate3_3d.svg)
