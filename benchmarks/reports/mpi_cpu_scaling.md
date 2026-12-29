# Local Multi-Rank MPI CPU Scaling Report (M5)

- **Environment**: pure local CPU (`mpirun -np 1,2,4,8`, `OMP_NUM_THREADS=1`, `20` timed steps after 3-step warmup).

## Strong Scaling — 3D Front Wing (L7 WM-IBM)

| Ranks | Total Cells | Min/Max Owned | Ghost Cells | Load Imbalance | Wall Time (s) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34,455 | 34,455/34,455 | 0 | 1.000 | 0.9478 | 727,034 | 1.00x | 100.0% |
| 2 | 34,455 | 16,945/17,510 | 2,414 | 1.000 | 0.5871 | 1,173,815 | 1.61x | 80.7% |
| 4 | 34,455 | 8,025/9,485 | 6,833 | 1.000 | 0.4151 | 1,660,041 | 2.28x | 57.1% |
| 8 | 34,455 | 3,895/5,115 | 10,949 | 1.000 | 0.4079 | 1,689,242 | 2.32x | 29.0% |

## Strong Scaling — 3D Front Wing (L7 Cut-Cell + 2-Layer Delta-SRD)

| Ranks | Total Cells | Min/Max Owned | Ghost Cells | Load Imbalance | Wall Time (s) | Throughput (cells/s) | Speedup | Parallel Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36,548 | 36,548/36,548 | 0 | 1.000 | 0.4599 | 1,589,283 | 1.00x | 100.0% |
| 2 | 36,548 | 18,099/18,449 | 2,199 | 1.000 | 0.2915 | 2,507,919 | 1.58x | 78.9% |
| 4 | 36,548 | 7,858/10,591 | 6,619 | 1.000 | 0.4191 | 1,744,176 | 1.10x | 27.4% |
| 8 | 36,548 | 3,816/5,700 | 10,335 | 1.000 | 0.3308 | 2,209,794 | 1.39x | 17.4% |

## Weak Scaling — Scaled Multi-Body L7 WM-IBM (~Fixed Owned Cells/Rank)

| Ranks | Total Cells | Avg Cells/Rank | Ghost Cells | Load Imbalance | Wall Time (s) | Throughput (cells/s) | Weak Eff. |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,905 | 8,905 | 0 | 1.000 | 0.1827 | 975,016 | 100.0% |
| 2 | 17,088 | 8,544 | 542 | 1.000 | 0.2102 | 1,625,603 | 86.9% |
| 4 | 31,354 | 7,838 | 3,763 | 1.000 | 0.3133 | 2,001,411 | 58.3% |
| 8 | 63,274 | 7,909 | 14,115 | 1.000 | 0.5535 | 2,286,238 | 33.0% |
