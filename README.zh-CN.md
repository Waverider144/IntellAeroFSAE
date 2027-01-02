# IntellAero-FSAE

**语言 / Language**：[English](README.md) | **简体中文**

**面向 FSAE 赛车车队与乘用车主机厂（OEM）气动工程师的高阶通量重构（FR, `p >= 2`, VCJH/ESFR）CFD 求解器、自适应八叉树/重叠网格框架、流固伴随优化与车辆动力学后处理工作站。**

![IntellAero-FSAE 原生 Qt 6 + OpenGL 桌面工程工作站](docs/figures/studio_desktop_gui_zh.svg)
*原生 Qt 6 + OpenGL 3.3 Core 桌面工作站（支持一键双击 `scripts\intellaero-studio.bat` 或 `fsae-aero desktop` 启动）：左侧配备商业 CFD 风格的仿真树（Simulation Tree）与节点属性面板，中央提供三维表面压力 `Cp` 实时渲染与剖面切面，右下角集中展示求解日志与输出控制台，可一键切换至高级气动后处理工作台——日常气动仿真、优化与报告导出无需手敲 CLI。*

> [!NOTE]
> **工程适用范围与默认预览限制提示**：通过 CLI 或工程管线直接传入外部 CAD 时，求解器默认处于 `preview_mode = true`（`fr_hp` 八叉树网格上限通常为 `L4`、最多迭代 `20` 步，`fr_overset` 最多 `10` 步，未指定 `--turb-model` 时默认 `none`）。预览模式仅用于检查几何尺度、切割拓扑与边界条件，**不可作为设计冻结或制造依据**；执行完毕后请务必核对返回 JSON 中的 `converged`、`residual`、`steps`、`backend_used` 与 `fallback_reason`，而非仅看 `ok = true`。

---

## 按工程角色选择工作流

| 我是 **FSAE 车队气动部长** | 我是 **乘用车主机厂（OEM）气动工程师** |
|---|---|
| 1. [Windows / WSL2 或 Linux 安装与首次验证](#2-安装配置与首次成功运行) | 1. [审查 V&V 标定证据与已知精度边界](#5-对标验证与精度边界vv) |
| 2. [核对 SI 坐标、下压力符号与预览模式限制](#3-坐标系单位符号约定与求解模式) | 2. [核对湍流模型、壁面处理与 GPU 后端兼容矩阵](#湍流模型壁面处理与后端兼容矩阵) |
| 3. [导入脏 CAD → 预览气动力与平衡](#41-fsae-车队工程工作流) | 3. [配置 WAD、轴荷升力、冷却保护与造型敏感度交付](#42-乘用车主机厂oem工程工作流) |
| 4. [200 N 车检挠度与多片翼优化](#41-fsae-车队工程工作流) | 4. [查看真实单卡加速比与多卡扩展性限制](#6-硬件配置显存开销与多卡扩展实测) |
| 5. [赛道滑行 / 悬架位移对标与五项积分敏感性](#41-fsae-车队工程工作流) | 5. [核对优化约束与数据来源成熟度表](#优化约束接入与数据来源成熟度披露) |

```mermaid
flowchart LR
  CAD["CAD / 表面网格<br/>(.CATPart / .cgr / .stl / .obj)"] --> Mesh["2:1 八叉树 / FR (p>=2)<br/>+ h/p-AMR 或 Overset"]
  Mesh --> Physics["车体物理与边界条件<br/>(移动地面 · 旋转车轮 · 散热器 / AGS / 风扇)"]
  Physics --> Solver["自动硬件剖析与调度<br/>(CPU / OpenMP / CUDA / MPI)"]
  Solver --> Opt["流固耦合与伴随优化<br/>(FFD / 刚体攻角 / 几何与步长防线)"]
  Solver --> Post["工程后处理与 Studio 桌面端<br/>(涡核 / 尾流阻力 / 赛道对标 / 车动接口)"]
```

---

## 2. 安装配置与首次成功运行

### 核心运行时前置条件

[`pyproject.toml`](pyproject.toml) 声明项目依赖 Python `>= 3.10`、`numpy >= 1.26`、`scipy >= 1.11`、`pyyaml >= 6.0` 以及核心运行时 **`intellfoam >= 2.4.0`**（需通过车队/维护方提供的二进制发行 `.whl` 安装，本源码仓库不直接托管预编译二进制核心包）。

可选扩展依赖分组：
- `geom`（`trimesh >= 4.0`）：外部 `.stl` / `.obj` 导入与拓扑检查
- `torch`（`torch >= 2.2`）：耦合流固伴随优化
- `desktop`（`pywebview >= 5.0`）/ `qt`（`PySide6 >= 6.7`, `PyOpenGL >= 3.1.7`）：本地原生桌面工作站（无需手开浏览器标签）
- `viz`（`matplotlib >= 3.8`）及 `test` / `qt-test`（仅开发测试使用，车队日常使用无需安装）

### 三条安装路线

1. **Windows 桌面版与 WSL2（推荐 FSAE 车队）**：
   - 请直接查阅 [`docs/WINDOWS_GUIDE.md`](docs/WINDOWS_GUIDE.md)，支持 Windows 原生 Edge WebView2（`scripts\intellaero-studio.bat`）、**WSL2 + CUDA** 一键桌面窗口（`scripts\intellaero-studio-wsl.bat`）以及独立 `.exe` 安装包构建流水线。
   - 若在 Windows Python 中安装核心 wheel 后直接启动工作站：
     ```powershell
     pip install "<path-to-intellfoam-wheel.whl>" ".[geom,desktop]"
     fsae-aero desktop --window auto
     ```
2. **Linux / WSL2 工作站（含可选 CUDA 扩展）**：
   ```sh
   python -m pip install "<path-to-intellfoam-wheel.whl>" ".[geom,torch,desktop]"
   cmake -S . -B build-ci -DCMAKE_BUILD_TYPE=Release          # 若需 CUDA 核函数加速请追加 -DFSAE_CUDA=ON
   cmake --build build-ci
   export FSAE_EXT="$PWD/build-ci/libfsae_ext.so"
   ```
   *（仅在故意强制纯 CPU 调试时才设置 `CUDA_VISIBLE_DEVICES=""`；GPU 用户请勿关闭该环境变量。）*
3. **源码开发者环境**：
   ```sh
   cp .env.local.example .env.local && cp CMakeUserPresets.json.example CMakeUserPresets.json
   . ./.env.local && python -m pip install -e ".[geom,torch,desktop,test]" --no-deps
   ```

### 首次运行与成功判据

```sh
# 1. 验证运行时与原生扩展连接（确认返回 ok=true，且 probe.ac_v3 / fsae_ext.loaded 就绪）
fsae-aero doctor --json
fsae-aero blind-probe --json

# 2. 基于自动硬件剖析的算力预检
fsae-aero check presets/fsae_screen.yaml --profile auto --json
fsae-aero prep presets/fsae_baseline.yaml --max-wall-sec 30 --auto-downgrade --json

# 3. 断面基线预览求解（--diff off 遵循零开销开关，跳过伴随分配）
fsae-aero solve presets/fsae_screen.yaml --diff off --json

# 4. 启动本地桌面工作站（含「求解配置与监控」及独立「高级后处理工作台」双工作区）
./scripts/intellaero-studio.sh   # Windows 下运行 scripts\intellaero-studio.bat 或 fsae-aero desktop --window auto
```

首次成功安装判据：`doctor --json` 返回 `"ok": true`、确认核心求解模块加载成功，且 `solve presets/fsae_screen.yaml --diff off --json` 输出有限的气动力面积 KPI。

---

## 3. 坐标系、单位、符号约定与求解模式

全系统统一采用 **国际单位制（SI）**：来流方向为 `+X`；三维整车模型升力沿 `+Z`（二维断面沿 `+Y`）；翼展方向为 `Y`；轴距沿 `+X` 从前轴原点 `x = 0` 计至 `x = wheelbase`。

- **跨计算路径符号与气动平衡约定（使用前请务必核对）**：

| 执行路径 | `CL*A` 计算公式与符号 | `%Front`（`AB_f`）物理含义 |
|---|---|---|
| 外部 CAD 混合求解（`solve --cad` / `pipeline`） | `CL*A = -Fz / q`（**正值**表示向下压力） | 仅在完整整车或给定后轴贡献时表示整车气动平衡 |
| 伴随优化路径（`opt` / 耦合预设） | 最小化带符号 `CL*A = Fz / q`（**负值**表示下压力）；图表按正下压力面积 `-Fz/q` 展示 | 优化独立前翼时依赖预设的固定后轴基准下压力，**不等同**于无尾翼整车实测平衡 |
| 五项积分与悬架位移计反算 | 内部均按正下压力面积 `abs(CL*A)` / `CLA_m2` 计算 | 四轮悬架位移反算所得的前轴载荷比例与压心 `x_cop_m` |

### 三级计算精度与运行模式

| 计算模式 | 触发方式 | 网格与步数上限 | 默认湍流闭合 | 工程定位 |
|---|---|---|---|---|
| **快速预览（Quick Preview）** | CLI/管线外部 CAD 默认开启 `preview_mode: true` | `fr_hp <= L4`（20 步）；`fr_overset`（10 步） | `none` | 仅限 CAD 尺度、加密区与边界条件检查 |
| **工程筛选（Screening）** | 配置显式设置 `preview_mode: false` | 当前标准 `fr_hp` 路径最高 `L6`，步数可调 | 用户通过 `--turb-model` 指定 | 需核对残差收敛后的方案排序对比 |
| **高分辨率 V&V Benchmark** | 独立验证脚本与算例配置 | 八叉树可达 `L9`（CUDA 上 `p=3/4`） | `wale`（GPU `p>=3`）或 `sst_2003`（CPU/Cut-Cell） | 公开基准对标与网格收敛性研究 |

---

## 4. 工程工作流指南

### 4.1 FSAE 车队工程工作流

#### 第一步：脏 CAD 导入检查与基线预览
导入器支持 `.CATPart`、`.cgr`、`.stl` 与 `.obj`：自动识别 `m` / `mm` 单位并按 `ride_height` 平移最低点至设定离地间隙；CLI 外部 CAD 路径会按 20,000 三角面片预算抽稀，大型多组件装配体在简化时请核对部件标签与狭缝间隙是否完整：
```sh
# 仅导入 CAD 并检查包围盒、单位推断、三角面数与标签完整性
fsae-aero pipeline presets/fsae_pipeline.yaml --cad <your_car.stl> --to-stage import_cad --json

# 基线流场快速预览（仅核对流场/边界，切勿直接用于定型）
fsae-aero solve presets/fsae_pipeline.yaml --cad <your_car.stl> --mesh-mode fr_hp --diff off --json
```

#### 第二步：耦合流固与规则车检挠度评估（200 N / 50 N）
内置耦合有限元翼片模型提供 `150 × 150 mm` 加载垫 `200 N` 向下载荷（`<= 10 mm`）及可选 `50 N` 点载荷（`<= 5 mm`）挠度校核，并联动 **加工公差敏感性排序**：
```sh
fsae-aero pipeline presets/fsae_pipeline.yaml --diff adjoint --output build/pipeline --json
fsae-aero tolerance presets/fsae_fsi_opt.yaml --diff adjoint --json
```
在内置合成 STL 前翼耦合案例（[`benchmarks/reports/gate3_showcase.md`](benchmarks/reports/gate3_showcase.md)）中，流固耦合优化在将下压力面积提升 `+3.66%`（`0.1198 -> 0.1241 m²`）的同时，将 `200 N` 挠度从 `8.8687 mm` 压低至 `5.6132 mm`。*说明：该内置算例采用简化有效实体本构；外部上传整车 STL 默认走纯气动分支，且实际参赛仍需结合车队碳纤维铺层试片与当赛季规则独立复核。*

#### 第三步：多片翼（主翼/襟翼）外形与安装角优化
通过 `--region front_wing`（或 `rear_wing` / `diffuser` / `sidepod`）选择局部组件，搭配 `--opt-mode ffd`（自由变形控制网）或 `--opt-mode rigid_rig`（基于匹配前两个部件的刚体攻角联动）、禁止干涉包络 `--keepout-stl` 与单步最大位移 `--max-step-mm`：
```sh
fsae-aero opt presets/fsae_fsi_opt.yaml \
  --cad <your_wing.stl> --region front_wing --opt-mode rigid_rig \
  --max-step-mm 3.5 --keepout-stl <keepout_box.stl> --diff adjoint --json
```
运行结束后输出 `optimized_surface.stl`、`optimized_surface.vtu` 与 `cad_opt_summary.json`。设计定型前请务必人工复查翼片缝道（slot gap）并对导出 STL 重新划分高一层级网格进行独立复算（详见 [前翼跨网格复算结果](#2-三片式-fsae-前翼伴随优化与跨网格收益验证)）。

#### 第四步：赛道滑行 / 悬架位移计对标与五项积分敏感性
`fsae-aero coastdown` 支持单向 CSV（`t,v[,z]`）、双向配对 `--paired`（JSON）、A/B 对比 `--ab` 以及四轮悬架位移计反算 `--pots`（输入车速 `v`、四轮 `dx`、弹簧刚度、运动比、簧载质量、质心高度与轴距，输出 `CDA_m2`、`CLA_m2`、`front_balance_pct`、`x_cop_m`）；与 CFD 对标时需自行剔除风速、坡度、滚阻及传感器零点偏移影响：
```sh
# 赛道滑行 / 悬架位移对标（需用户提供实测遥测文件）
fsae-aero coastdown <your_telemetry.csv> --mass-kg 270 --a-ref 1.10 --json

# FSAE 五项积分敏感性评估（新建 JSON 指定 mode="fsae", cla, cda, fsae_mass_kg, drs_cda_drop）
# 说明：不传参数直接运行将使用内置默认值（cla=3.30, cda=1.35, 265 kg, DRS=0.30），不会自动读取前一步 CFD 结果。
fsae-aero energy-lts <your_fsae_case.json> --json
```
重点查看 `dPts_dCLA`、`dPts_dCDA` 与 `dPts_dMass` 敏感性导数，定量权衡直线加速、Skidpad 绕圆、Autocross、耐久与效率五项总分增益（用于方案敏感性估算，非正式比赛成绩预测）。

---

### 4.2 乘用车主机厂（OEM）工程工作流

1. **物理模型配置**：支持移动/固定/滑移地面（`--ground-bc`）、旋转车轮与轮罩模型（`--wheel-model off|rwbc|mrf|wm_ibm|rotor_disk`）、多孔散热芯体与主动进气格栅（`--ags-opening`、`--fan-rpm`、`--radiator-D/F`，输出 Weltens 均匀度 $\gamma$ 与 $\varepsilon$-NTU 散热量）。
2. **湍流模型、壁面处理与后端兼容矩阵**：

| 求解后端与网格模式 | 多项式阶数 | 支持的湍流闭合 | 壁面处理与 `y+` 来源 |
|---|---:|---|---|
| **CUDA 自适应八叉树 FR** | 严格要求 `p >= 3`（GPU 上禁用 `p < 3`） | `none`、`wale`、`mixing_length`（4 变量） | SDF Brinkman / 滑移壁面；`y+` 由有效单元尺度估算 |
| **CPU 八叉树 FR** | `2 <= p <= 4` | `none`、`wale`、`mixing_length` | SDF / Brinkman 惩罚 |
| **切割体（Cut-Cell）/ 壁面律路径** | 有限体积 + SRD | 含 `sst_2003`、`sst_1994`、`sst_wf`、`sst_ddes`、`sst_iddes`（6 变量） | 解析壁面函数及 `sst_2003` 对标验证路径 |

3. **风均阻力（WAD）、轴荷升力与造型敏感度交接**：
   - 使用 `--opt-strategy sensitivity_map_only` 配合 `--frozen-tags` 冻结造型硬点区域，在不移动顶点坐标的前提下向 `optimized_surface.vtu` 导出光滑表面敏感度场 `Sobolev Sensitivity (Class-A)`（属于网格面造型修改参考指导，并非直接生成生产级 NURBS Class-A 曲面）：
   ```sh
   fsae-aero opt presets/fsae_fsi_opt.yaml --cad <car.stl> --opt-strategy sensitivity_map_only \
     --frozen-tags greenhouse,a_pillar --opt-recipe oem_drag --wad-mode sae_j1252_6pt --diff adjoint --json
   ```
   - 同时提供 CarMaker `.car`、VI-Grade/Adams `.aer`、Simulink `.mat` 导出，7 自由度动态工况（`fsae-aero dynamic`）与 A/B 改型尾流分析（`fsae-aero delta-report <ab_case.json>`）。

#### 优化约束接入与数据来源成熟度披露

*为避免将实验性模块或界面演示数据误当作默认工程签审依据，当前仓库各能力实际接线状态如下：*

| 能力模块 | 当前接入状态 | 说明与数据来源披露 |
|---|---|---|
| `--opt-strategy {adjoint_sqp,adjoint_ego,sensitivity_map_only}` | **CLI 与 CAD 优化默认可用** | 可直接执行 FFD/刚体伴随优化、伴随筛选 EGO 或光滑表面敏感度 VTU 交付 |
| 步长置信域（`--max-step-mm`）与 `--keepout-stl` / `--frozen-tags` | **CAD 优化默认生效** | 控制单步变幅、禁止包络干涉并屏蔽冻结面敏感度 |
| `--opt-recipe`、`--wad-mode` 与完整 OEM/几何约束集 | **CLI 仅记录选项，完整约束通过 Python API 调用** | 标准 CLI CAD SQP 当前默认以单点气动载荷为目标（`constraints=None`）；完整 3/6 点 WAD（`WindAveragedDragEvaluator`）、轴荷/散热约束（`OEMConstraintSet`）、KS 厚度/前缘半径/缝隙保护（`GeometricGuardrailSet`）与时间平均 LES 伴随（`TimeAveragedLESAdjoint`）均已提供并经 Python API 测试 |
| 优化后抗投机审计门禁（`run_post_opt_audit`） | **Python API + 报告支持嵌入** | `ReportGenerator.generate(..., audit_gate=...)` 收到审计结果时会生成签名表；当前标准 CLI 管线尚未自动触发完整跨保真度/离设计点复算 |
| Studio A/B 改型对比、冷却卡片与 FR 部件阻力/`y+` | **界面演示 / 经验估算** | `pipeline.run_delta_analysis` 默认基于 `variant_scale` 与正弦函数构造示范敏感度；冷却概要基于 16 点经验关联式估算；FR 部件阻力按面标签均分（固定 85% 压差 / 15% 摩擦），`y+` 由有效网格尺度估算；`wake_drag` 在未传入 `sigma_a/sigma_b` 时会默认 `sigma=0` 并标记显著——**OEM A/B 评审时请务必传入真实重复性波动 `sigma`** |

---

## 5. 对标验证与精度边界（V&V）

所有公开对标报告、JSON 成绩单与 Nsight 剖析档案均位于 [`benchmarks/`](benchmarks/) 目录。下文所有 `±` 波动数值均代表稳态统计窗口后的时序标准差（**`cd_std`**），并非多次独立运行的重复性误差。

### 1. TUM DrivAer Fastback — 高阶 FP32 CUDA FR（`p >= 3`，WALE LES，51.2 m 开放域，BR = 0.0824%，Re = 4.90×10⁶）

![TUM DrivAer Fastback FR WALE V&V](docs/figures/drivaer_fr_hp_vv.svg)

| 算例标识 | 工况设置（常驻显存 FP32 CUDA） | 单元与阶数 | 总自由度 | 步数 | $C_D$ 均值 $\pm$ `cd_std` | $C_L$ 均值 | 相对 TUM 偏差 |
|---|---|---|---:|---:|---:|---:|---:|
| `F_S_L8_p3_MGRW` | 光滑底盘，$h_{\min}=0.20\text{ m}$，移动地面+转轮 | 5,636 (`p=3`) | 144 万 | 6,000 | $0.32712 \pm 0.07771$ | +0.44438 | +34.62% (+84.1 counts) |
| `F_S_L9_p3_MGRW` | 光滑底盘，$h_{\min}=0.10\text{ m}$，移动地面+转轮 | 19,986 (`p=3`) | 512 万 | 16,000 | $0.25950 \pm 0.01449$ | +0.07969 | +6.79% (+16.50 counts) |
| `F_S_L9_hpAMR_MGRW` | 光滑底盘，`h/p`-AMR，移动地面+转轮 | 24,389 (`p=3/4`，含 506 个 `p=4`) | 637 万 | 8,000 | **$0.25290 \pm 0.00402$** | +0.21289 | **+4.07% (+9.90 counts)** |
| `F_S_L9_p3_SGSW` | 光滑底盘，$h_{\min}=0.10\text{ m}$，固定地面+静止轮 | 19,986 (`p=3`) | 512 万 | 6,400 | $0.24773 \pm 0.01025$ | +0.25694 | — |
| `F_D_L9_p3_MGRW` | 详细底盘，$h_{\min}=0.10\text{ m}$，移动地面+转轮 | 19,986 (`p=3`) | 512 万 | 10,000 | $0.25241 \pm 0.01068$ | +0.10770 | -8.21% (-22.59 counts) |

*TUM 对标参考值（Heft et al., 2012）：`F_S` $C_D = 0.243$、`F_D` $C_D = 0.275$、详细与光滑底盘差值 $\Delta C_D = +0.032$（`+32.00 counts`）。*
- **移动地面卸载效应**：对比同等 `L9 p=3` 网格的 `MGRW` 与 `SGSW`，正确捕捉到底盘抽吸卸载（$\Delta C_L = -0.17725$）。
- **底盘差值（Delta）预测局限性（重要）**：在均匀 $h_{\min} = 0.10\text{ m}$ 网格下，详细底盘 40–80 mm 级排气/油底壳凹腔仍处于亚网格尺度，导致 `F_D_L9_p3` 相对 `F_S_L9_p3` 的阻力差值为 **`-7.09 counts`**，与试验 **`+32.00 counts`** 方向相反（且落入非定常脱落波动带内）。**因此当前对标属于公开基准上的方法与趋势验证，尚不能作为数个 drag counts 级别造型改型的签审依据。** 详见 [`benchmarks/reports/drivaer_fr_hp_vv.md`](benchmarks/reports/drivaer_fr_hp_vv.md) 与 [`benchmarks/scorecards/drivaer_fr_hp_vv.json`](benchmarks/scorecards/drivaer_fr_hp_vv.json)。

### 2. 三片式 FSAE 前翼伴随优化与跨网格收益验证

| 对标研究 | `L6` 基线 | 优化器 `L6` 输出 | `L6` 同级网格独立复算 | `L7` 细网格独立复算 |
|---|---|---|---|---|
| **A. 参数化三片前翼**（[成绩单](benchmarks/scorecards/front_wing_gpu_opt_e2e.json)，RTX 4090，固定边界包络） | `22.27 N`, `L/D 0.854` | 下压力 `+325.84%`, `L/D 2.549`（`feasible=true, success=false`） | `22.27 -> 62.22 N`（`+179.40%`, `L/D 2.061`） | **`130.00 -> 127.36 N`（`-2.03%`, 4,000 步, `res=3.08e-4`, `L/D 2.247 -> 2.211`）** —— `L6` 收益未在 `L7` 上保持 |
| **B. 外部 7,424 面片 STL 前翼**（[优化报告](benchmarks/reports/front_wing_t4_opt_e2e.md)，Tesla T4，离地高度 `30->5 mm`） | `31.21 N`, `L/D 0.823` | `+223.78%`（`101.06 N`, `L/D 2.200`, `feasible=true`） | `31.21 -> 101.06 N`（`+223.79%`） | **`71.95 -> 188.93 N`（`+162.59%`, `L/D 1.718 -> 3.436`）** —— 细网格复算保留明显收益 |

![FSAE 前翼伴随优化与跨网格复算结果](docs/figures/front_wing_opt_e2e.svg)

| 连续包络弯度 CST + 8 层 Strand Hex-BL Overset（`k-ω SST` 计算） | 三维参数化三片式带端板前翼（`L7 k-ω SST` 数值计算表面 `Cp`） |
| :---: | :---: |
| ![连续包络弯度 CST + Overset](docs/figures/fsae_wing_2d_section.svg) | ![3D 前翼 L7 SST 数值计算表面 Cp](docs/figures/fsae_wing_3d_highres.svg) |

---

## 6. 硬件配置、显存开销与多卡扩展实测

- **单卡 GPU FR 常驻加速与口径说明**：在 RTX 4090 上，`L8 p=3`（`144 万` DOFs，求解状态显存占 `49.0 MB`）单步耗时 **`0.605 ms/step`**、在 RTX PRO 6000 Blackwell 上 **`0.520 ms/step`**，相对早先 96 核 CPU MPI `L8 p=2`（`60.87 万` DOFs，`252.65 ms/step`）单步跨阶数/跨精度比值为 `418×–486×`。`L9 p=3`（`512 万` DOFs）仅占用 `177.3 MB` 求解器状态显存（`2.409 ms/step` / `1.736 ms/step`），但请注意真实整车工程流程的 CAD 解析、八叉树构建、后处理与伴随求解仍需要额外主机内存与显存余量。
- **多卡并行适用边界（小中规模算例严禁盲目多卡）**：

![8×RTX 4090 D 融合 CUDA 扩展性测试](docs/figures/gpu_v3_scaling_speedup.svg)

当网格体量未达到单卡计算饱和度时，跨卡 Halo 通信开销会显著**降低**求解速度：
- `L7` 前翼小算例（约 `3.5 万` 单元）：8×RTX 4090 D 反而比单卡更慢（WM-IBM `0.52×`，Cut-Cell `0.45×`）；
- `L9 p=3` DrivAer（`501 万` DOFs，`173.8 MB` 显存，RTX PRO 6000）：单卡耗时 **`1.414 ms/step`**，而经主机中转 MPI 的双卡耗时 **`37.104 ms/step`**（慢 26 倍）；
- 仅在算例接近显存瓶颈或单卡饱和尺度（如 `459,460` 单元实测双卡加速 `1.16×`，或超单卡显存容量的大规模网格）时启用多卡 MPI 才具备正向扩展收益。详见 [`benchmarks/reports/mpi_gpu_4090d_v3_fused.md`](benchmarks/reports/mpi_gpu_4090d_v3_fused.md)。

---

## 7. CLI 命令速查与扩展文档索引

| 工程任务 | CLI 示例命令 |
|---|---|
| 外部 CAD 导入检查 / 预览 | `fsae-aero pipeline presets/fsae_pipeline.yaml --cad <car.stl> --to-stage import_cad --json` |
| 7 阶段管线与公差敏感性 | `fsae-aero pipeline presets/fsae_pipeline.yaml --diff adjoint --output build/pipeline --json` · `fsae-aero tolerance presets/fsae_fsi_opt.yaml --diff adjoint --json` |
| 局部组件形状/攻角优化 | `fsae-aero opt presets/fsae_fsi_opt.yaml --cad <wing.stl> --region front_wing --opt-mode ffd --linear-solver auto --diff adjoint --json` |
| 动态工况 / 赛道滑行 / 积分 | `fsae-aero dynamic presets/fsae_pipeline.yaml --maneuver all --json` · `fsae-aero coastdown <file.csv> --json` · `fsae-aero energy-lts <case.json> --json` |
| 高阶时间推进与物理参数 | `--mesh-mode {fr_hp,fr_overset}` · `--fr-order {2,3,4}` · `--turb-model {none,wale,mixing_length,sa,sst_2003,sst_wf,sst_ddes,sst_iddes}` · `--ground-bc {moving_wall,stationary_wall,slip}` · `--time-scheme {ssprk3,rk324,rkc2}` · `--pmg` · `--dual-time-dt` · `--lts-order {2,3}` · `--wafr` · `--adjoint-mode {discrete,ift,revolve}` |

### 术语表与文档清单

- **常用缩写**：**FR**（通量重构，Flux Reconstruction）、**VCJH/ESFR**（能量稳定高阶通量重构）、**WALE LES**（壁面自适应局部涡粘大涡模拟）、**WM-IBM**（壁面模型浸入边界法）、**SRD**（小切割单元状态重分布）、**WAD**（SAE J1252 / 3 点偏航风均阻力）、**LTS**（分别指求解器局部时间步进 Local Time Stepping 与整车圈速积分仿真 Lap Time Simulation）。
- **平台部署与对标档案**：[`docs/WINDOWS_GUIDE.md`](docs/WINDOWS_GUIDE.md) · [`benchmarks/reports/drivaer_fr_hp_vv.md`](benchmarks/reports/drivaer_fr_hp_vv.md) · [`benchmarks/reports/drivaer_t4_benchmark.md`](benchmarks/reports/drivaer_t4_benchmark.md) · [`benchmarks/reports/front_wing_t4_opt_e2e.md`](benchmarks/reports/front_wing_t4_opt_e2e.md) · [`benchmarks/reports/hybrid_overset_ibm_t4_scaling.md`](benchmarks/reports/hybrid_overset_ibm_t4_scaling.md) · [`benchmarks/reports/mpi_gpu_4090d_v3_fused.md`](benchmarks/reports/mpi_gpu_4090d_v3_fused.md) · [`benchmarks/reports/nsys_mpi_gpu_profile.md`](benchmarks/reports/nsys_mpi_gpu_profile.md) · [`benchmarks/reports/gate3_showcase.md`](benchmarks/reports/gate3_showcase.md)
- **开发者与架构契约文档**：[`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) · [`AGENTS.md`](AGENTS.md) · [`docs/repo_dag.json`](docs/repo_dag.json)
