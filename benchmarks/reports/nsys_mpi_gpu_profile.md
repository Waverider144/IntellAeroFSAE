# Nsight Systems (`nsys`) Multi-GPU Profiling Diagnosis — 8×RTX 4090 D

- **Cluster / Node**: `GK_SLURM_PUB` (`g49`, `idc-node026`), `8 × NVIDIA GeForce RTX 4090 D` (CUDA 12.9, Nsight Systems `2024.5.1.113`).
- **Command**: `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none` (no PMU/NCU hardware counters needed), `20` timed steps after 3-step warmup, `OMP_NUM_THREADS=1`.
- **Cases**: L7 3D front wing WM-IBM (`34,455` cells) and L7 Cut-Cell + 2-layer Delta-SRD (`36,548` cells) at `np=1` and `np=8`.

---

## 1. Per-Phase Wall-Clock Breakdown (Rank 0 & Cross-Rank Max)

### L7 WM-IBM (`34,455` cells): `1 GPU (563.4 ms)` vs `8 GPUs (223.1 ms, 2.53x)`

| Phase | 1-GPU Rank 0 (ms) | 1-GPU Share | 8-GPU Rank 0 (ms) | 8-GPU Max (ms) | 8-GPU Rank 0 Share | Speedup (1→8) | Execution Target |
|---|---:|---:|---:|---:|---:|---:|---|
| `ac_faces` | 368.39 | 65.4% | 57.86 | 61.14 | 25.9% | 6.03x | **CPU only** (`fsae_ac_faces`) |
| `rk_stage_update` | 136.94 | 24.3% | 29.70 | 32.59 | 13.3% | 4.20x | **CPU only** (NumPy `einsum`/`where`) |
| `boundary_and_wm_cuda` | 46.81 | 8.3% | **99.35** | **99.97** | **44.5%** | **0.47x (2.14x SLOWER)** | CPU alloc + GPU `offwall64` |
| `mpi_halo_bcast` | 0.18 | 0.0% | 28.75 | 53.65 | 12.9% (24.0% max) | — | MPI host `Isend/Irecv` (`101` calls) |
| `mpi_residual_allreduce` | — | — | 4.60 | 5.86 | 2.1% | — | MPI `allreduce(MAX)` (`20` calls) |
| `forward_total_loop` | 11.07 | 2.0% | 2.77 | 3.10 | 1.2% | 3.57x | Python loop overhead |

### L7 Cut-Cell + 2-Layer Delta-SRD (`36,548` cells): `1 GPU (493.1 ms)` vs `8 GPUs (136.8 ms, 3.60x)`

| Phase | 1-GPU Rank 0 (ms) | 1-GPU Share | 8-GPU Rank 0 (ms) | 8-GPU Max (ms) | 8-GPU Rank 0 Share | Speedup (1→8) | Execution Target |
|---|---:|---:|---:|---:|---:|---:|---|
| `ac_faces` | 357.70 | 72.5% | 53.03 | 65.04 | 38.8% | 5.50x | **CPU only** (`fsae_ac_faces`) |
| `srd_redistribution` | 59.26 | 12.0% | 11.35 | 13.04 | 8.3% | 4.54x | **CPU only** (SciPy CSR `@`) |
| `boundary_and_wm_cuda` | 35.09 | 7.1% | **41.02** | **42.01** | **30.0%** | **0.84x (1.20x SLOWER)** | CPU alloc + GPU `offwall64` |
| `rk_stage_update` | 25.86 | 5.2% | 5.80 | 6.94 | 4.2% | 3.73x | **CPU only** (NumPy arrays) |
| `mpi_halo_bcast` | 0.09 | 0.0% | 14.50 | 26.78 | 10.6% (19.6% max) | — | MPI host `Isend/Irecv` (`61` calls) |
| `mpi_residual_allreduce` | — | — | 7.56 | 15.24 | 5.5% (11.1% max) | — | MPI `allreduce(MAX)` (`20` calls) |
| `forward_total_loop` | 15.12 | 3.1% | 3.57 | 4.98 | 2.6% | 3.04x | Python loop overhead |

---

## 2. Nsight Systems CUDA API & Kernel Evidence (`cuda_api_sum` / `cuda_gpu_kern_sum`)

| Metric | IBM `np=1` | IBM `np=8` (all 8 ranks sum) | Cut-Cell `np=1` | Cut-Cell `np=8` (all 8 ranks sum) |
|---|---:|---:|---:|---:|
| GPU Kernel (`offwall64_kernel`) total time | **2.34 ms** (`0.42%` of wall) | **17.77 ms** (~`2.22 ms`/rank) | **0.80 ms** (`0.16%` of wall) | **5.60 ms** (~`0.70 ms`/rank) |
| GPU Kernel avg duration | `16.7 us` (`140` launches) | `15.9 us` (`1,120` launches) | `16.6 us` (`48` launches) | `15.6 us` (`359` launches) |
| `cudaMalloc` calls / total / avg | `140` / `14.35 ms` / `102.5 us` | `1,120` / **`397.55 ms`** / **`355.0 us`** | `48` / `9.15 ms` / `190.7 us` | `359` / **`164.72 ms`** / **`458.8 us`** |
| `cudaFree` calls / total / avg | `140` / `11.03 ms` / `78.8 us` | `1,120` / **`373.88 ms`** / **`333.8 us`** | `48` / `7.22 ms` / `150.4 us` | `359` / **`141.24 ms`** / **`393.4 us`** |
| `cudaMemcpy` calls / total API time | `280` / `9.57 ms` | `2,240` / `44.16 ms` | `96` / `3.88 ms` | `718` / `14.77 ms` |

---

## 3. Root-Cause Diagnosis (Ranked by Impact)

1. **99.5%+ of the Solver Is Still Running on CPU (`backend="cuda"` only offloads `offwall_wall_model`)**:
   - `fsae_ac_faces` (**65.4%–72.5%** of 1-GPU runtime), NumPy RK3 stage updates (**5.2%–24.3%**), and Cut-Cell `srd_M_local`/`srd_MT_local` SciPy CSR SpMV (**12.0%**) execute entirely on the host CPU.
   - Only `offwall64_kernel` executes on the RTX 4090 D, taking just **0.80 ms** (Cut-Cell) to **2.34 ms** (IBM) over 20 steps (**<0.5% GPU duty cycle**). The observed `2.5x–3.6x` scaling is actually multi-process CPU scaling bottlenecked by CUDA allocs and MPI barriers.
2. **Per-Call `cudaMalloc`/`cudaFree` Thrashing Causes Negative Multi-GPU Scaling (`0.47x` in `boundary_and_wm_cuda`)**:
   - In `native/fsae_ext.cu`, every `offwall_wall_model(..., cuda=True)` call allocates fresh device memory (`cudaMalloc`), copies H2D, launches a `16 us` kernel, copies D2H, and frees memory (`cudaFree`).
   - On 1 rank, `cudaMalloc + cudaFree` averages `181 us` per call (`140` calls = `25.4 ms`). On 8 ranks, CUDA runtime/driver contention pushes `cudaMalloc + cudaFree` to **`689–852 us` per call** (`1,120` calls = **`771 ms` aggregate** in IBM, slowing `boundary_and_wm_cuda` from **`46.8 ms` to `100.0 ms`** — 44.5% of total 8-GPU time!).
3. **Synchronous Host-Staged MPI Halo Broadcasts (`19.6%–24.0%` Max Rank Time)**:
   - `StarForestComm.bcast` runs 5 times per RK3 step in IBM (`101` calls/20 steps) and 3 times in Cut-Cell (`61` calls/20 steps) using blocking `Waitall` without overlapping interior face flux evaluation (`interior_local_idx`) and ghost halo exchange (`boundary_local_idx`).
   - Ghost replication at `L7` (`34.5k–36.5k` owned total) reaches `10,335–10,949` ghost cells across 8 ranks (~30% ghost-to-owned overhead).
4. **Insufficient Cell Count per GPU (`~4,300–4,900` cells/GPU at L7)**:
   - Even once kernels are GPU-resident, `4,500` cells per RTX 4090 D (128 SMs) under-saturates SMs and remains launch-latency-bound (~`15 us` kernel vs `~10–30 us` MPI/launch overhead).

---

## 4. Concrete Optimization Roadmap (to Unlock GPU Speedup & >6x Multi-GPU Scaling)

1. **P0 — Eliminate Per-Call `cudaMalloc`/`cudaFree` + H2D/D2H Roundtrips**:
   - Use persistent pre-allocated device buffers (or `cudaMallocAsync` / workspace pool cached by capacity) in `native/fsae_ext.cu` & `native/fsae_cutcell_srd.cu`, keeping `state`, `rhs`, `faces`, `metrics`, and WM reference indices **GPU-resident** (`DeviceArray` / CuPy pointer) across all steps. (Immediately reclaims the **`~97 ms`** out of `223 ms` wasted in `boundary_and_wm_cuda`!)
2. **P1 — Port `fsae_ac_faces`, RK3 Stage Update, & Delta-SRD SpMV to CUDA**:
   - Move the `65%–73%` `fsae_ac_faces` kernel and RK3 stage updates onto CUDA (`state` stays in VRAM), eliminating 100% of host-side NumPy `einsum`/`bincount`/SciPy CSR work per step.
3. **P2 — Overlap `interior_local_idx` Compute with Non-Blocking Halo Exchange & Fuse Stage Syncs**:
   - Start `Isend`/`Irecv` on `boundary_local_idx` while launching the `interior_local_idx` CUDA kernel on a separate stream; reduce IBM `sf_comm.bcast` count from 5 to 3 per RK3 step (no extra `bcast` on intermediate explicit residual check) and check residual every 5–10 steps instead of every step.
4. **P3 — Benchmark Multi-GPU Scaling at GPU-Saturating Grid (`500k–2M` cells, ~`60k–250k` cells/GPU)**:
   - At `~100k+` cells/GPU, compute dominates `~150–300 us` halo exchange latency and `nsys` will show true multi-GPU overlap & bandwidth scaling.
