# Multi-GPU MPI Scaling Report — 8x NVIDIA GeForce RTX 4090 D (GK_SLURM_PUB g49)

- **Node / Toolchain**: `idc-node026`, CUDA `12.9` (`sm_89`), `20` timed steps after 3-step warmup, `backend='cuda'`, `OMP_NUM_THREADS=1`.
- **1-GPU vs 4-GPU Parity (`devices=[0, 1, 2, 3]`)**: WM-IBM force rel diff `6.97e-16` / state `0.00e+00`, Cut-Cell force rel diff `2.07e-16` / state `0.00e+00`.

## Strong Scaling — 3D Front Wing (L7 WM-IBM, CUDA)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34,455 | 34,455/34,455 | 0 | 1.000 | 0.5631 | 1,223,779 | 1.00x | 100.0% |
| 2 | 34,455 | 16,945/17,510 | 2,414 | 1.000 | 0.3379 | 2,039,626 | 1.67x | 83.3% |
| 4 | 34,455 | 8,025/9,485 | 6,833 | 1.000 | 0.2505 | 2,751,217 | 2.25x | 56.2% |
| 8 | 34,455 | 3,895/5,115 | 10,949 | 1.000 | 0.2130 | 3,235,232 | 2.64x | 33.1% |

## Strong Scaling — 3D Front Wing (L7 Cut-Cell + 2-Layer Delta-SRD, CUDA)

| GPUs | Total Cells | Min/Max Owned | Ghost Cells | Load Imbal. | Wall Time (s) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36,548 | 36,548/36,548 | 0 | 1.000 | 0.4841 | 1,510,078 | 1.00x | 100.0% |
| 2 | 36,548 | 18,099/18,449 | 2,199 | 1.000 | 0.2655 | 2,752,954 | 1.82x | 91.1% |
| 4 | 36,548 | 7,858/10,591 | 6,619 | 1.000 | 0.1788 | 4,088,773 | 2.71x | 67.7% |
| 8 | 36,548 | 3,816/5,700 | 10,335 | 1.000 | 0.1358 | 5,380,805 | 3.56x | 44.5% |

## Weak Scaling — Scaled Multi-Body L7 WM-IBM (CUDA)

| GPUs | Total Cells | Avg Cells/GPU | Ghost Cells | Load Imbal. | Wall Time (s) | Throughput (cells/s) | Weak Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,905 | 8,905 | 0 | 1.000 | 0.1748 | 1,019,040 | 100.0% |
| 2 | 17,088 | 8,544 | 542 | 1.000 | 0.1839 | 1,858,124 | 95.0% |
| 4 | 31,354 | 7,838 | 3,763 | 1.000 | 0.2249 | 2,788,544 | 77.7% |
| 8 | 63,274 | 7,909 | 14,115 | 1.000 | 0.2702 | 4,684,354 | 64.7% |
