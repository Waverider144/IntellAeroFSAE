# Windows 使用与部署指南 (Windows Usage Guide)

`IntellAero-FSAE` 同时支持 **WSL2 + CUDA 一键桌面启动（推荐车队/GPU）** 与 **Windows 原生运行时 / 桌面客户端（推荐外部车队分发与教学）**。

---

## 路线 A：WSL2 + CUDA 直通 + Windows 一键窗口（最快开箱 + 完整 GPU/MPI）

适合本机有 NVIDIA 显卡、希望完整保留 Linux 多卡 MPI + CUDA 加速，同时直接从 Windows 双击打开独立桌面窗口的用户。

1. 在 Windows 安装并启用 **WSL2 (Ubuntu)**，在 WSL2 内配置好 `IntellFOAM` wheel 或 `PYTHONPATH`（以及 `build-ci/libfsae_ext.so`）。
2. 在 Windows 资源管理器中进入仓库目录，直接双击运行：
   - [`scripts/intellaero-studio-wsl.bat`](../scripts/intellaero-studio-wsl.bat)
3. 脚本会自动拉起 WSL2 后台服务，并调用 Windows 自带的 **Microsoft Edge**（或 Chrome）以独立应用窗口（无浏览器标签栏）打开 Studio 工作台。

---

## 路线 B：Windows 原生桌面客户端（`.dll` + Edge WebView2）

适合纯 Windows 环境、无需 WSL2，或将闭源 `IntellFOAM` 编译为预编译 Windows `.whl` 分发给外部车队/主机厂用户的场景。

### 1. Python 依赖与桌面窗口后端
```powershell
pip install numpy scipy pyyaml pywebview
# 可选: 外部 STL/OBJ 导入与 FSI-AD 优化
pip install trimesh torch
```
`fsae_aero.gui.desktop` 会按顺序自动选择本地桌面窗口后端：
1. `pywebview`（自动复用 Windows 10/11 系统自带的 Edge WebView2，推荐，零重型依赖）
2. `PySide6` / `PyQt6` WebEngine
3. `msedge.exe` / `chrome.exe` 独立 `--app` 窗口
4. Python 内置 `tkinter` 兜底窗口

### 2. 原生编译 `fsae_ext.dll` (CMake + MSVC + Optional CUDA)
在 *x64 Native Tools Command Prompt for VS* 中执行：
```powershell
cmake -S . -B build-ci -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DIntellFOAM_DIR="<path-to-intellfoam-cmake>"
cmake --build build-ci --config Release
```
如本机已安装 CUDA Toolkit，可追加 `-DFSAE_CUDA=ON`。
编译完成后，`fsae_aero.compat.extension()` 会自动检索 `build-ci/Release/fsae_ext.dll` 或 `build-ci/fsae_ext.dll`（也可通过环境变量 `FSAE_EXT` 显式指定）。

### 3. 启动与创建桌面快捷方式
在命令行或双击脚本启动：
```powershell
scripts\intellaero-studio.bat
```
生成 Windows 桌面一键启动快捷方式：
```powershell
python -m fsae_aero.cli desktop --install-shortcut
```
将在用户 `Desktop\IntellAero-FSAE-Studio.bat` 创建可直接双击打开的启动器。
