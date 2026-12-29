# GPU-Resident Multi-GPU MPI Scaling Report v2 — 8x NVIDIA GeForce RTX 4090 D

- **Node / Toolchain**: `idc-node026`, CUDA `sm_89`, `backend='cuda'` (GPU-resident `fsae_ac_faces_cuda_dev` + persistent device buffer pool + dual-stream halo overlap).
- **Parity (`devices=[0, 1, 2, 3]`)**: GPU vs CPU `ibm=1.71e-13`, `cc=1.14e-13`; 1-GPU vs 4-GPU `ibm_force=4.18e-16` / `cc_force=5.17e-17`.

## L7 Strong Scaling (Apples-to-Apples vs v1) — 3D Front Wing WM-IBM (20 steps)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34,455 | 34,455/34,455 | 0 | 1.000 | 0.1032 | 6,680,452 | 1.00x | 100.0% |
| 2 | 34,455 | 16,945/17,510 | 2,414 | 1.000 | 0.1106 | 6,232,067 | 0.93x | 46.6% |
| 4 | 34,455 | 8,025/9,485 | 6,833 | 1.000 | 0.1102 | 6,252,711 | 0.94x | 23.4% |
| 8 | 34,455 | 3,895/5,115 | 10,949 | 1.000 | 0.1114 | 6,185,205 | 0.93x | 11.6% |

## L7 Strong Scaling (Apples-to-Apples vs v1) — 3D Front Wing Cut-Cell (20 steps)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36,548 | 36,548/36,548 | 0 | 1.000 | 0.0502 | 14,562,158 | 1.00x | 100.0% |
| 2 | 36,548 | 18,099/18,449 | 2,199 | 1.000 | 0.0567 | 12,901,144 | 0.89x | 44.3% |
| 4 | 36,548 | 7,858/10,591 | 6,619 | 1.000 | 0.0579 | 12,614,615 | 0.87x | 21.7% |
| 8 | 36,548 | 3,816/5,700 | 10,335 | 1.000 | 0.0552 | 13,253,688 | 0.91x | 11.4% |

## GPU-Saturating Strong Scaling — Dense 3D Front Wing WM-IBM (40 steps)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 284,369 | 284,369/284,369 | 0 | 1.000 | 0.1994 | 57,056,770 | 1.00x | 100.0% |
| 2 | 284,369 | 138,610/145,759 | 9,967 | 1.000 | 0.1854 | 61,336,317 | 1.07x | 53.8% |
| 4 | 284,369 | 69,304/72,880 | 23,548 | 1.000 | 0.1858 | 61,234,658 | 1.07x | 26.8% |
| 8 | 284,369 | 32,951/36,441 | 39,567 | 1.000 | 0.1919 | 59,284,034 | 1.04x | 13.0% |

## GPU-Saturating Strong Scaling — Dense 3D Front Wing Cut-Cell (40 steps)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 277,572 | 277,572/277,572 | 0 | 1.000 | 0.0959 | 115,809,583 | 1.00x | 100.0% |
| 2 | 277,572 | 134,264/143,308 | 10,036 | 1.000 | 0.1153 | 96,262,873 | 0.83x | 41.6% |
| 4 | 277,572 | 67,132/71,654 | 22,895 | 1.000 | 0.1114 | 99,671,753 | 0.86x | 21.5% |
| 8 | 277,572 | 31,305/35,828 | 38,421 | 1.000 | 0.1076 | 103,170,525 | 0.89x | 11.1% |

## GPU-Saturating Weak Scaling — Multi-Body Dense WM-IBM (40 steps)

| GPUs | Total Cells | Avg Cells/GPU | Ghost Cells | Load Imbal. | Wall Time (s) | Throughput (cells/s) | Weak Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16,388 | 16,388 | 0 | 1.000 | 0.1985 | 3,302,338 | 100.0% |
| 2 | 28,680 | 14,340 | 1,622 | 1.000 | 0.2089 | 5,490,625 | 95.0% |
| 4 | 52,760 | 13,190 | 4,816 | 1.000 | 0.2179 | 9,686,621 | 91.1% |
| 8 | 106,912 | 13,364 | 18,900 | 1.000 | 0.2234 | 19,145,196 | 88.9% |
