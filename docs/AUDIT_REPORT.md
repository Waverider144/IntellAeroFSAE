# IntellAero-FSAE 安全、可读性与可维护性审计报告

**审计范围**：`src/fsae_aero/`（95 个 Python 模块，**0 处导入环**）、`native/`（9 个 C/CUDA 头文件与实现）、`src/fsae_aero/gui/static/`、`scripts/`、`CMakeLists.txt`。

---

## 一、安全性审计 (Security Audit)

### 已验证无高危模式
- 无 `eval()`、`exec()`、`pickle` 反序列化、无 `yaml.load()` 非安全加载（全部使用 `yaml.safe_load`）。
- 无 `shell=True` 或 `os.system()` 命令注入；`subprocess` 均使用参数列表调用。
- Approach 2A 隔离边界完整：仅 `src/fsae_aero/compat.py` 允许导入 `intellfoam`，由 `tests/test_repo_hygiene_2a.py` 强制门禁。
- Studio HTTP 服务默认绑定 `127.0.0.1`，请求体大小上限校验 `1 MiB`，静态资源使用 `.resolve().is_relative_to(STATIC_DIR)` 防路径穿越。

### 发现并已修复的风险项
1. **[P1 已修复] 本地 Studio HTTP 服务的 DNS-Rebinding / CSRF 防护**
   - **现状风险**：`StudioHandler` 在 `do_GET` / `do_POST` 中仅绑定 `127.0.0.1`，未校验 `Host` 与跨站 `Origin` 请求头，存在浏览器访问恶意网页向本地 `http://127.0.0.1:8765/api/pipeline/run` 或 `import` 发起 CSRF 请求的风险。
   - **修复**（[`src/fsae_aero/gui/server.py`](../src/fsae_aero/gui/server.py)）：增加 `_is_loopback_host()` 与 `_is_allowed_origin()`，非回环 `Host` 或跨站 `Origin` 直接返回 `403 Forbidden`。
2. **[P1 已修复] Studio Web 前端 DOM XSS 转义**
   - **现状风险**：[`src/fsae_aero/gui/static/app.js`](../src/fsae_aero/gui/static/app.js) 使用模板字符串拼接 `innerHTML` 渲染算例名、文件名、部件名、属性摘要，若导入包含 `<`/`>` 字符的文件名或外部 JSON，存在 DOM XSS 风险。
   - **修复**（[`src/fsae_aero/gui/static/app.js`](../src/fsae_aero/gui/static/app.js)）：引入 `escapeHtml()` 并对所有动态插入 HTML 节点和属性的值做转义处理。
3. **[P2 已修复] WSL2 启动脚本去除 `bash -lc` 拼接执行**
   - **修复**（[`scripts/intellaero-studio-wsl.bat`](../scripts/intellaero-studio-wsl.bat)）：改为 `wsl --cd "%WIN_ROOT%" -- env "PYTHONPATH=src" python3 -m fsae_aero.cli gui ... %*`，消除二次 shell 字符串展开。
4. **遗留注意事项（Low / 已知设计边界）**
   - `/api/pipeline/import` 与 CLI 允许按用户提供的本地路径加载 `.CATPart/.cgr/.stl/.obj` 或 `.json/.csv`（桌面工程工具本意，前提是仅限本地回环用户访问）。
   - 若未来增加“远端集群提交”模式（路线 C），必须使用 SSH key 认证与显式主机指纹校验，禁止在 HTTP 接口开放任意命令执行参数。

---

## 二、人工可读性与可维护性审计 (Human Maintainability)

### 优势
- 架构按几何 (`geometry`)、物理 (`physics`)、并行 (`parallel`)、重叠网格 (`overset`)、优化 (`optim`)、后处理 (`post`)、验证 (`validation`)、工程管线 (`workflows`)、入口 (`cli`/`gui`) 分层清晰。
- 所有 72 个 Python 模块均具备模块级 docstring（补齐了 `geometry/__init__.py` 与 `workflows/__init__.py`）。
- CUDA 热路径与原生 C 扩展通过 `ctypes` + `FSAE_API` + `--fmad=false`/`/fp:precise` 跨平台封装隔离。

### 已完成治理项 (Phase A–D Architecture & Safety Remediation)
1. **消除全部循环导入（`cycle_count: 3 -> 0`）**：
   - 将配置校验、能力矩阵与 UI 属性 Schema 抽离至 [`src/fsae_aero/config_schema.py`](../src/fsae_aero/config_schema.py)，消除 `cli <-> gui` 双向环。
   - 将底层 ctypes 核调度抽离至 [`src/fsae_aero/physics/kernel_eval.py`](../src/fsae_aero/physics/kernel_eval.py)，消除 `geometry.sensitivity <-> physics.kernels` 环。
   - 将无状态八叉树时间步进 (`rk324_step_octree` / `rkc2_step_octree`) 抽离至 [`src/fsae_aero/physics/octree_time_steppers.py`](../src/fsae_aero/physics/octree_time_steppers.py)，消除 `physics.hp_ac_fr_solver <-> physics.octree_pmg` 环。
2. **原生 ABI 与 DAG 全量校验**：
   - [`scripts/generate_repo_dag.py`](../scripts/generate_repo_dag.py) 自动扫描 `native/*.h`（含 `native/fsae_octree_fr.h`），并在 [`tests/test_repo_dag_and_security.py`](../tests/test_repo_dag_and_security.py) 中强制校验 Python `ctypes` 绑定符号与零循环导入。
3. **数值可信与并发硬化**：
   - 统一 FR 配置工厂 [`src/fsae_aero/physics/fr_factory.py`](../src/fsae_aero/physics/fr_factory.py)、真实分方程残差、DualView 主从同步状态机、BDF2 严格事务性拒绝 + `0.5× dt_phys` 回退、以及 Qt 异步作业序号围栏与生命周期清理。
4. **遗留大型文件（持续渐进拆分观察表）**：
   - `src/fsae_aero/workflows/pipeline.py`（已将状态与网格载荷抽离至 `pipeline_state.py`）、`src/fsae_aero/gui/static/app.js`、`src/fsae_aero/physics/hp_ac_fr_solver.py`、`src/fsae_aero/parallel/distributed_solver.py`、`src/fsae_aero/gui/tk_app.py`。

---

## 三、机器 (Agent) 可读性与快速接手审计 (Machine Onboarding)

- **现状缺口（已补齐）**：原先 Agent 接手需遍历 70+ 个文件才能理解模块依赖、CLI/HTTP 接口清单和 C/CUDA 导出符号。
- **落地措施**：
  1. 根目录入口 [`AGENTS.md`](../AGENTS.md)：列出硬边界（2A、GUI 分区、术语规范、Zero-Hardcoding 调度）、大文件阅读清单、循环依赖与常用命令。
  2. 机器可读仓库全量 DAG [`docs/repo_dag.json`](repo_dag.json)（由 [`scripts/generate_repo_dag.py`](../scripts/generate_repo_dag.py) 基于 Python AST、C 头文件正则与 HTTP/CLI 路由自动确定性生成）：涵盖模块层级、有向依赖边、反向被依赖列表、测试映射、Tarjan 环路、原生导出符号、CLI 命令与 HTTP API。
  3. 漂移门禁 [`tests/test_repo_dag_and_security.py`](../tests/test_repo_dag_and_security.py)：确保模块增删后 DAG 始终保持 100% 覆盖与同步。
