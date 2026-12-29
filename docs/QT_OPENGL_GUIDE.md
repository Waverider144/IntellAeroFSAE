# IntellAero-FSAE Native Qt 6 + OpenGL 3.3 Core Studio Guide

`IntellAero-FSAE` ships a native desktop CAE workstation built on **PySide6 (Qt 6)** and **OpenGL 3.3 Core Profile**, following the STAR-CCM+ dockable multi-pane workflow (`Simulation Tree` -> `Properties` -> `3D OpenGL Scene` -> `Output Console` -> `Post Studio`).

## 1. Installation

Install the optional Qt + OpenGL desktop dependencies:

```bash
pip install -e ".[qt]"
```

For headless OpenGL automated tests (`pytest-qt` + Mesa `llvmpipe`):

```bash
pip install -e ".[qt,qt-test]"
```

## 2. Launching the Native Studio

```bash
fsae-aero desktop --window qt_gl
```

Optional arguments:
- `--case presets/fsae_pipeline.yaml` — pipeline YAML preset
- `--cad path/to/model.stl` — pre-load CAD geometry
- `--backend native_cpu` — solver execution backend

`fsae-aero desktop` auto-detects Qt + OpenGL (`qt_gl`) first when `PySide6` and `PyOpenGL` are installed, falling back to `PySide6` QtWebEngine or system browser mode.

## 3. Clean Startup & Tutorials

- **Blank Startup**: Studio opens cleanly on `fsae_pipeline (Live Blank)` without auto-loading demo meshes. Use **File -> Import CAD...**, toolbar **Initialize / Run**, or the **Tutorials** menu to load a curated case.
- **CI Isolation**: Internal CI validation benchmarks (`visibility: "ci"`) are excluded from the **Tutorials** menu (`load_showcase_catalog(include_ci=False)`).

## 4. 3D OpenGL 3.3 Core Viewport Controls

- **Orbit**: Left-drag
- **Pan**: Middle-drag or Right-drag
- **Zoom**: Mouse wheel
- **Part Pick**: Left-click on mesh surface emits `partPicked` and displays the component tag in the status bar
- **Camera Presets**: Scene toolbar buttons `Iso`, `X`, `Y`, `Z`
- **Field & Display**:
  - `Field` selector (`Cp`, `Displacement (mm)`, `Tolerance (mm)`, `Zone (0=G,1=Y,2=R)`)
  - **Wireframe**: Anti-aliased fragment shader overlay via barycentric derivatives (`fwidth(vBary)`)
  - **Slice Plane**: Real-time `gl_ClipDistance[0]` cross-section along X / Y / Z axes via toolbar toggle and slider
  - **Liutex 3D Overlay**: Rendered directly inside the 3D scene as point-sprite markers

## 5. Multi-Monitor Docking, Theme, i18n, and Macro Export

- **Dockable Panels**: Drag or float **Simulation**, **Properties**, and **Output** (`QDockWidget` state persists via `QSettings`). Use **View -> Reset Dock Layout** to restore defaults.
- **Node-Scoped Properties & Guardrails**: Clicking a simulation tree node filters `Properties` to that node's parameters; invalid inputs display an inline red banner and revert cleanly.
- **ZH / EN & Light / Dark**: Toggle instantly via toolbar buttons (`EN / 中文`, `Theme`) or the **View** menu.
- **Multi-Monitor Post Studio**: Click **Post Studio** to switch pages, or **独立窗口 / Detach** (**Solution -> Detach Post Studio Window**) to pop the 7-tab Post-Processing Studio onto a second monitor.
- **Python Macro Recording**: All interactive parameter edits, solution runs, and post-processing steps are recorded by `MacroRecorder` and can be exported as a standalone reproducible script via **File -> Export Macro (.py)...**.

## 6. Headless Mesa `llvmpipe` Verification (CI)

Because Qt 6's `offscreen` QPA plugin does not provide a `QOpenGLWidget` OpenGL context on Linux, headless verification runs against an X server (`DISPLAY` or `xvfb-run -a`) using Mesa's software `llvmpipe` rasterizer:

```bash
xvfb-run -a -s "-screen 0 1280x800x24" \
  env QT_QPA_PLATFORM=xcb LIBGL_ALWAYS_SOFTWARE=true GALLIUM_DRIVER=llvmpipe \
  pytest tests/test_qt_gl_viewport.py tests/test_qt_mainwindow.py tests/test_qt_e2e_pipeline.py -v
```
