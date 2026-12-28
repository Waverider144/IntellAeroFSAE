# Gate 3 · Coupled wing optimization

The [Tesla T4 run](../scorecards/gate3_t4.json) used the CUDA wall law, Delta-SRD, local geometry derivatives and structural solver. AC face integration and sparse direct solves ran on the host. Timings include setup and report generation.

Both cases minimize signed CL A at 30 m/s. Positive downforce area is shown below. Aero balance includes fixed rear-axle downforce. The pressure projections come from local CPU runs of the same presets.

## Three-element CST section

Downforce area increased **12.87%** in **21.04 s** with 256 fluid cells. The rear axle contribution was 0.158 m².

![Pressure on the deformed surface](gate3_2d.svg)

| Response | Initial | Final | Limit |
|---|---:|---:|---:|
| Downforce area (m²) | 0.15565 | 0.17569 | — |
| Drag area (m²) | 0.084111 | 0.093337 | — |
| Front balance (%) | 44.454 | 47.054 | 42–48 |
| 200 N on 225 cm² (mm) | 2.2172 | 1.4797 | ≤ 10 |
| Aerodynamic droop (mm) | 0.48052 | 0.38077 | ≤ 8 |
| Peak equivalent stress (Pa) | 25352 | 30512 | — |
| Stress safety factor | 1.972e+04 | 1.639e+04 | ≥ 2 |

Central differences over all active controls gave a relative CL A gradient error of 4.48e-07. The largest relative error across responses was 3.43e-05.

## Dirty STL front wing

Downforce area increased **3.66%** in **11.88 s** with 288 fluid cells. The rear axle contribution was 0.123 m².

![Pressure on the deformed surface](gate3_3d.svg)

| Response | Initial | Final | Limit |
|---|---:|---:|---:|
| Downforce area (m²) | 0.11976 | 0.12414 | — |
| Drag area (m²) | 0.056005 | 0.057055 | — |
| Front balance (%) | 44.099 | 45.063 | 42–48 |
| 200 N on 225 cm² (mm) | 8.8687 | 5.6132 | ≤ 10 |
| Aerodynamic droop (mm) | 0.42057 | 0.25853 | ≤ 8 |
| Peak equivalent stress (Pa) | 2587.7 | 2642.9 | — |
| Stress safety factor | 1.932e+05 | 1.892e+05 | ≥ 2 |

Central differences over all active controls gave a relative CL A gradient error of 1.92e-05. The largest relative error across responses was 2.15e-05.

## Interpretation

These are coarse regression models with synthetic geometry, a fixed transfer map and one global density variable. The large safety factors reflect the effective solid, nominal 500 MPa allowable and small demonstration loads. They do not establish real laminate strength. Derivatives apply within a fixed cut topology and donor selection.

See the [demo commands](../../README.md#gate-3-steady-design-demos) to regenerate the reports and ParaView files.
