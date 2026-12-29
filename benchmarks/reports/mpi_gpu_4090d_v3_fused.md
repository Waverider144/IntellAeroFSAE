# GPU-Resident Fused Multi-GPU MPI Scaling Report v3 — 8x NVIDIA GeForce RTX 4090 D

- **Node / Toolchain**: `idc-node026`, CUDA `sm_89`, `backend='cuda'` (Blind Test zero-hardcoding scheduler + 7 fused native `.cu` kernels eliminating ~614 micro-launches/step).
- **Live Blind Hardware Probe (`use_cache=False`, `mpirun -np 8`)**: `NVIDIA GeForce RTX 4090`, DRAM Triad `3640.9 GB/s`, FP64 `1154.8 GFLOP/s` vs FP32 `37449.1 GFLOP/s` (`R_fma=0.0308`), launch latency `119.99 us`, PCIe H2D `26.76 GB/s`, MPI `alpha=2.08 us` (`3.06 GB/s`), total calibration wall `2.006 s` -> `BudgetManager('auto')` selected `precision='mixed'`, `extension_precision='f32'`, `scheduler_source='blind_test'`.
- **Parity (`devices=[0, 1, 2, 3]`)**: GPU vs CPU `ibm=1.71e-13`, `cc=1.14e-13`; 1-GPU vs 4-GPU `ibm_force=6.97e-16` (`state=0.00e+00`) / `cc_force=4.14e-16` (`state=0.00e+00`).

## L7 Strong Scaling (Apples-to-Apples vs v1 & v2) — 3D Front Wing WM-IBM (20 steps)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Step (ms) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34,455 | 34,455/34,455 | 0 | 1.000 | 0.0086 | 0.429 | 80,230,173 | 1.00x | 100.0% |
| 2 | 34,455 | 16,945/17,510 | 2,414 | 1.000 | 0.0138 | 0.691 | 49,868,440 | 0.62x | 31.1% |
| 4 | 34,455 | 8,025/9,485 | 6,833 | 1.000 | 0.0148 | 0.740 | 46,538,148 | 0.58x | 14.5% |
| 8 | 34,455 | 3,895/5,115 | 10,949 | 1.000 | 0.0166 | 0.832 | 41,396,174 | 0.52x | 6.5% |

## L7 Strong Scaling (Apples-to-Apples vs v1 & v2) — 3D Front Wing Cut-Cell (20 steps)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Step (ms) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36,548 | 36,548/36,548 | 0 | 1.000 | 0.0120 | 0.600 | 60,897,632 | 1.00x | 100.0% |
| 2 | 36,548 | 18,099/18,449 | 2,199 | 1.000 | 0.0210 | 1.050 | 34,795,454 | 0.57x | 28.6% |
| 4 | 36,548 | 7,858/10,591 | 6,619 | 1.000 | 0.0250 | 1.249 | 29,268,142 | 0.48x | 12.0% |
| 8 | 36,548 | 3,816/5,700 | 10,335 | 1.000 | 0.0265 | 1.326 | 27,566,006 | 0.45x | 5.7% |

## Dense Strong Scaling — 3D Front Wing WM-IBM ~284k Cells (40 steps)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Step (ms) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 284,369 | 284,369/284,369 | 0 | 1.000 | 0.0752 | 1.881 | 151,187,924 | 1.00x | 100.0% |
| 2 | 284,369 | 138,610/145,759 | 9,967 | 1.000 | 0.0738 | 1.845 | 154,105,029 | 1.02x | 51.0% |
| 4 | 284,369 | 69,304/72,880 | 23,548 | 1.000 | 0.0786 | 1.966 | 144,676,936 | 0.96x | 23.9% |
| 8 | 284,369 | 32,951/36,441 | 39,567 | 1.000 | 0.0873 | 2.184 | 130,229,937 | 0.86x | 10.8% |

## Dense Strong Scaling — 3D Front Wing Cut-Cell ~278k Cells (40 steps)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Step (ms) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 277,572 | 277,572/277,572 | 0 | 1.000 | 0.0795 | 1.987 | 139,699,333 | 1.00x | 100.0% |
| 2 | 277,572 | 134,264/143,308 | 10,036 | 1.000 | 0.0887 | 2.218 | 125,173,387 | 0.90x | 44.8% |
| 4 | 277,572 | 67,132/71,654 | 22,895 | 1.000 | 0.0942 | 2.354 | 117,894,166 | 0.84x | 21.1% |
| 8 | 277,572 | 31,305/35,828 | 38,421 | 1.000 | 0.1139 | 2.848 | 97,474,179 | 0.70x | 8.7% |

## GPU-Saturating Strong Scaling — 459,460-Cell Box WM-IBM (40 steps)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Step (ms) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 459,460 | 459,460/459,460 | 0 | 1.000 | 0.1024 | 2.560 | 179,461,865 | 1.00x | 100.0% |
| 2 | 459,460 | 222,054/237,406 | 10,839 | 1.000 | 0.0885 | 2.213 | 207,647,390 | 1.16x | 57.9% |
| 4 | 459,460 | 110,289/124,912 | 24,372 | 1.000 | 0.0890 | 2.225 | 206,528,948 | 1.15x | 28.8% |
| 8 | 459,460 | 55,061/62,457 | 41,970 | 1.000 | 0.0906 | 2.265 | 202,871,314 | 1.13x | 14.1% |

## Weak Scaling — Multi-Body WM-IBM (40 steps)

| GPUs | Total Cells | Avg Cells/GPU | Ghost Cells | Load Imbal. | Wall Time (s) | Step (ms) | Throughput (cells/s) | Weak Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16,388 | 16,388 | 0 | 1.000 | 0.0462 | 1.154 | 14,197,839 | 100.0% |
| 2 | 28,680 | 14,340 | 1,622 | 1.000 | 0.0599 | 1.497 | 19,154,240 | 77.1% |
| 4 | 52,760 | 13,190 | 4,816 | 1.000 | 0.0675 | 1.687 | 31,266,885 | 68.4% |
| 8 | 106,912 | 13,364 | 18,900 | 1.000 | 0.0828 | 2.071 | 51,632,023 | 55.7% |
