# IntellAero-FSAE

**语言 / Language**：[English](README.md) | **简体中文**

**面向 FSAE 赛车与乘用车的高阶通量重构（FR, `p >= 2`, VCJH/ESFR）+ 2:1 `h/p`-AMR / Overset 可微流体求解器、流固伴随优化（FSI-AD）及主机厂级后处理工作站。**

```mermaid
flowchart LR
  CAD["CAD / 脏 STL<br/>(.CATPart / .cgr / .stl / .obj)"] --> Mesh["2:1 八叉树 + FR (p>=2)<br/>+ h/p-AMR / Overset"]
  Mesh --> Physics["物理模型与 R1-R2<br/>(WALE LES · 旋转车轮 / MRF · 散热器 / AGS)"]
  Physics --> Solver["零硬编码盲测 CUDA / MPI 求解器<br/>(分布式 Halo 通信与融合核函数)"]
  Solver --> Opt["FSI-AD 与 Sobolev H1<br/>外形 + 刚度 + 加工公差优化"]
  Solver --> Post["Studio 桌面端与 R3-R4<br/>(Liutex / Onorato / 滑行对标 / WLTC-FSAE)"]
```

## 核心可视化成果一览

### 1. TUM DrivAer Fastback 常驻显存 FP32 CUDA 高阶 FR（`p >= 3`, WALE LES）+ `L9` `h/p`-AMR V&V 严格对标（`51.2 m` 域、`BR=0.082%`、`Re=4.90×10⁶`）
![DrivAer Fastback FR WALE V&V](docs/figures/drivaer_fr_hp_vv.svg)
- **严格 TUM/AutoCFD1 自由空气 BC（`51.2 m` 域、`BR=0.0824%`、`U=16 m/s`、WALE 亚格子模型、GPU 常驻 FP32 严格启用 `p>=3`）**：`L8 p=3`（`144 万` DOFs、仅占 **`49.0 MB`** 显存）在 RTX 4090 上实测 **`0.605 ms/step`**、在 RTX PRO 6000 Blackwell 上 **`0.520 ms/step`**（相比 96 核 CPU MPI `L8 p=2` 提速 **418×–486×**，同时自由度高 **2.37×**）。亚离地间隙 **`L9 p=3`**（`19,986` 单元、`512 万` DOFs、仅占 **`177.3 MB`** 显存、`2.409 ms/step` / `g60 1.736 ms/step`）取得 **`CD = 0.2595 ± 0.0145`**（距 TUM `0.243` 仅 **+6.79%**）；经光滑门控 **`L9 h/p-AMR`（`p=3/4`）** 自适应后（`24,389` 单元、`637 万` DOFs、含 `506` 个 `p=4` 单元、`218.3 MB` 显存、`4.34e-16` 守恒传输误差），误差进一步收窄至 **`CD = 0.2529 ± 0.0040`**（距 TUM `0.243` 仅 **+4.07%**，Liutex 涡核增至 **6,022** 个），移动地面卸载 **`ΔCL = -0.1773`**，详细底盘 `F_D_L9` 测得 **`CD = 0.2524 ± 0.0107`**（末步 `0.2787`，距 TUM `0.275` 偏差 **-8.21%**）。详见 [DrivAer FR V&V 报告](benchmarks/reports/drivaer_fr_hp_vv.md) 与 [Scorecard JSON](benchmarks/scorecards/drivaer_fr_hp_vv.json)。
- **历史 Cut-Cell 对标参考（`51.2 m` 域、`dx_min=0.05 m`）**：参见 [T4 对标报告](benchmarks/reports/drivaer_t4_benchmark.md) 与 [图件](docs/figures/drivaer_vv_benchmark.svg)。

### 2. 三片式 FSAE 前翼高精度伴随优化（L6 下压力 +325.8%，L/D 从 0.85 升至 2.55，L7 `k-ω SST` 复核）
![FSAE Front Wing Adjoint Optimization E2E](docs/figures/front_wing_opt_e2e.svg)

| 连续包络弯度 CST + 8 层 Strand Hex-BL Overset（`y+=18.9`、`k-ω SST`） | 三维高解析度三片式带端板前翼（实测 L7 `k-ω SST` 表面 `Cp`） |
| :---: | :---: |
| ![连续包络弯度 CST 三片翼与 8 层 Overset 流场](docs/figures/fsae_wing_2d_section.svg) | ![3D High-Res 3-Element Front Wing Optimization](docs/figures/fsae_wing_3d_highres.svg) |

### 3. 多卡 MPI + 融合 CUDA 核函数与零硬编码盲测调度（8×RTX 4090 D）
![8x RTX 4090 D Fused CUDA Scaling](docs/figures/gpu_v3_scaling_speedup.svg)

---

## 基于 Approach 2A 边界安装与构建

支持 Python 3.10+、Linux / Windows（含 WSL2 一键启动）、CMake 3.21+、C11/C++17 与 OpenMP。上层 Python 仅通过 [`src/fsae_aero/compat.py`](src/fsae_aero/compat.py) 单点隔离适配底层 `intellfoam` API，原生扩展通过 `IntellFOAM::synth` 链接。

### 二进制发布包安装（推荐外部车队/用户）

设置 `INTELLFOAM_WHEEL` 指向底层发行 wheel，并在需要时通过 `IR_BUILD` 指定 `libintellfoam_probe.so` 所在目录：

```sh
export CUDA_VISIBLE_DEVICES="" IR_BUILD=build-ci OMP_NUM_THREADS=2
python -m pip install "$INTELLFOAM_WHEEL" '.[test]'
cmake -S . -B build-ci -DCMAKE_BUILD_TYPE=Release
cmake --build build-ci
export FSAE_EXT="$PWD/build-ci/libfsae_ext.so"
fsae-aero doctor --json
```

### 本地源码联合开发

```sh
cp .env.local.example .env.local
cp CMakeUserPresets.json.example CMakeUserPresets.json
. ./.env.local
python -m pip install -e . --no-deps
CC=clang cmake --preset cpu
cmake --build build-ci
python -m pytest -q
```

- CPU 预设默认链接 `IntellFOAM::synth`，如需独立编译亦可直接配置。
- Windows 原生构建（MSVC + `.dll` + Edge WebView2）与 **WSL2 + GPU 一键启动** 请直接参考 [`docs/WINDOWS_GUIDE.md`](docs/WINDOWS_GUIDE.md)。

---

## 命令行快速上手（CLI）

```sh
# 硬件连接与盲测调度诊断
fsae-aero doctor --json
fsae-aero blind-probe --json

# 预算预检与 Gate 0 翼型/汽车断面求解
fsae-aero check presets/fsae_screen.yaml --profile 'RTX 4060' --json
fsae-aero prep presets/fsae_baseline.yaml --max-wall-sec 30 --auto-downgrade --json
fsae-aero solve presets/fsae_screen.yaml --diff off --json
```

- 默认单位制为国际单位制（SI）：入口来流为 `+X`，汽车断面升力 `L` 沿 `+Y`（或三维工况下压力 `CL*A` 沿 `-Z`），`%Front` 为前后轴载荷分配占比（`x=0` 至 `x=wheelbase`）。
- `--diff off` 遵守 **零开销开关契约**：在关闭伴随或 `torch.no_grad()` 下完全跳过反向图分配与伴随计算；传入 `--diff adjoint` 开启耦合流固敏感性与伴随优化。
- 支持 `--mesh-mode {fr_hp,fr_overset}`、`--fr-order {2,3,4}`（CUDA 严格要求 `p >= 3`）、`--mpi` 多进程并行及 `--residual-interval auto`（按盲测 `MPI_Allreduce` 耗时自动选取通信预算 `<=5%` 的同步步长）。
- **先进时间推进与伴随开关（T1–T4 全栈直连 CLI / Studio）**：支持 `--time-scheme {ssprk3,rk324,rkc2}`（及 `--rkc-stages`）、`--pmg`（FAS *p*-多重网格）、`--dual-time-dt`（BDF2 双时间格式，默认严格事务性拒绝 + `0.5×` 减半步长重试）、`--lts-order {2,3}` 与 `--lts-rebucket-interval` / `--lts-flow-aware`（GPU 端支持 `3 <= p <= 4` 子集核函数加速）、`--wafr` 无矩阵质量算子、`--adjoint-mode {discrete,ift,revolve}` 以及 `--ground-bc {moving_wall,stationary_wall,slip}`。

---

## 工程管线、CAD 伴随优化与桌面客户端（Studio GUI）

### 一键启动本地桌面工作站（无需手开浏览器）

```sh
# Linux
./scripts/intellaero-studio.sh
# Windows 原生（自动优先调用 Edge WebView2）
scripts\intellaero-studio.bat
# Windows + WSL2（保留完整 Linux CUDA / MPI）
scripts\intellaero-studio-wsl.bat
# 或通过 CLI 启动器：
fsae-aero desktop --window auto
```

界面采用 **计算配置与监控主页（`#solverPage`）+ 独立高级后处理工作台（`#postStudioPage`）** 双页架构，内置中英文切换、暗色模式以及：
- **7 阶段工程管线**：CAD 导入（`.CATPart/.cgr/.stl/.obj`）→ 2:1 切割体/IBM/混合网格 → 物理与 FSI / 旋转轮 / 散热器配置 → 稳态与多卡求解 → 加工公差敏感性排序 → FSI-AD 优化 → 自动报告导出（Markdown / HTML / VTU）。
- **独立后处理工作台**：
  - **车辆动力学交接（VD Bridge）**：CarMaker `.car`、VI-Grade / Adams `.aer`、Simulink `.mat` 导出；
  - **传统与先进 CFD 诊断**：沿程累积阻力 `CD*A(x)`、`y+` 面积分布校核、Liutex 涡核识别、Onorato / Cogotti 尾流微阻力、Maskell FFT 涡阻、体积㶲损、POD/DMD 与 Curle 模态声学；
  - **赛道对标与车企/车队决策工具**：SAE J2263 / WLTP 滑行积分回归、Linear Pot 悬架位移计下压力与压心反算、WLTC / CLTC-P 电动车续航敏感度、FSAE 五项动态积分 LTS。

### 非交互式 CLI 执行示例

```sh
# 7 阶段全流程 + 加工公差敏感性排序
fsae-aero pipeline presets/fsae_pipeline.yaml --diff adjoint --output build/pipeline --json
fsae-aero tolerance presets/fsae_fsi_opt.yaml --diff adjoint --json

# 外部整车 CAD 局部框选（前翼/尾翼/扩散器/侧箱）FFD 或刚体攻角优化
fsae-aero opt presets/fsae_fsi_opt.yaml --cad model.CATPart --region front_wing --opt-mode ffd --linear-solver auto --diff adjoint --json

# 7 自由度动态工况（制动点头 / Skidpad 绕圆 / DRS 滞后 / 路肩流固抖振）
fsae-aero dynamic presets/fsae_pipeline.yaml --maneuver all --json

# 赛道滑行对标、EV 续航与 FSAE 积分、A/B 改型 Delta 报告
fsae-aero coastdown telemetry.csv --mass-kg 270 --a-ref 1.10 --json
fsae-aero energy-lts --json
fsae-aero delta-report ab_case.json --output build/delta_report --json
```

---

## V&V 对标与高精度优化归档清单

所有公开发表的对标报告、GPU 成绩单与 Nsight Profiling 原始数据均归档于 `benchmarks/` 目录：

- **DrivAer Fastback 整车高阶 FR 对标**：[FR V&V 评估报告](benchmarks/reports/drivaer_fr_hp_vv.md) ｜ [FR Scorecard JSON](benchmarks/scorecards/drivaer_fr_hp_vv.json) ｜ [历史 T4 归档](benchmarks/reports/drivaer_t4_benchmark.md)
- **FSAE 三片式前翼高精度伴随优化 E2E**：[优化报告](benchmarks/reports/front_wing_t4_opt_e2e.md) ｜ [Scorecard JSON](benchmarks/scorecards/front_wing_t4_opt_e2e.json)
- **Gate 0–3 流固耦合与优化展示**：[Gate 3 展示报告](benchmarks/reports/gate3_showcase.md) ｜ [算例画廊](benchmarks/reports/showcase_gallery.md) ｜ Scorecards（[Gate 0](benchmarks/scorecards/gate0_t4.json) / [Gate 1](benchmarks/scorecards/gate1_t4.json) / [Gate 2](benchmarks/scorecards/gate2_t4.json) / [Gate 3](benchmarks/scorecards/gate3_t4.json)）
- **Overset / WM-IBM / Cut-Cell 扩展性与 8×RTX 4090 D 融合 CUDA 验证**：
  - [T4 混合网格扩展性报告](benchmarks/reports/hybrid_overset_ibm_t4_scaling.md)
  - [8×RTX 4090 D v3 融合核函数与盲测调度报告](benchmarks/reports/mpi_gpu_4090d_v3_fused.md) ｜ [Scorecard JSON](benchmarks/scorecards/mpi_gpu_4090d_v3_fused.json)
  - [Nsight Systems Launch 剖析报告](benchmarks/reports/nsys_mpi_gpu_profile.md)

- **A/B 改型 Delta 与主机厂抗投机优化防线（P0–P3）**：
  - **可微几何防线与置信域护栏**：KS 最小厚度 / 前缘半径 / 开放边界曲率 / 多片翼缝隙保护、SDF 禁止干涉包络、`<=5 mm/iter` 步长置信域守护及分离传感器（`fsae_aero.optim.guardrails`）；
  - **主机厂标定目标与时间平均伴随**：OEM 3 点 / SAE J1252 风均阻力（WAD）、前后轴升力分配（`CL_f, CL_r, AB_f`）、散热流量保护约束与滑动窗时间平均 LES 伴随（`fsae_aero.optim.oem_objectives`, `fsae_aero.optim.adjoint_time`）；
  - **伴随筛选混合 EGO 与 Class-A 光滑敏感性交付**：基于伴随贡献率筛选变量的约束 Matérn-5/2 EGO 与 `--opt-strategy sensitivity_map_only` A 级曲面 $G^1$ 边界融合敏感度 VTU 输出（`fsae_aero.optim.hybrid_ego`）；
  - **优化后抗投机审计门禁**：自动执行跨保真度增益留存率、离设计点极曲线退化与加工公差 $1\sigma$ 悬崖比审计并嵌入 Markdown/HTML 工程报告（`fsae_aero.optim.post_audit`, `fsae_aero.workflows.report`）。

## 文档与 Agent 快速接手

- **Windows 与 WSL2 使用指南**：[`docs/WINDOWS_GUIDE.md`](docs/WINDOWS_GUIDE.md)
- **安全与可维护性审计报告**：[`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md)
- **Agent 接手契约与机器可读仓库 DAG**：[`AGENTS.md`](AGENTS.md) ｜ [`docs/repo_dag.json`](docs/repo_dag.json)（可通过 `python3 scripts/generate_repo_dag.py` 刷新）
