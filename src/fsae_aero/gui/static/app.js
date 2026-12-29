(() => {
  const I18N = {
    zh: {
      menu_file: "文件(File)", menu_edit: "编辑(Edit)", menu_mesh: "网格(Mesh)",
      menu_solution: "求解(Solution)", menu_tools: "工具(Tools)", menu_window: "窗口(Window)", menu_help: "帮助(Help)",
      act_new: "新建实时仿真", act_import: "导入外部 CAD (CATPart / STL / OBJ)...", lbl_showcase: "加载典型算例 (Showcase)",
      act_report: "导出工程报告 (Markdown/HTML/VTU)", act_find: "在仿真树中查找...", act_expand: "展开全部节点",
      act_collapse: "折叠全部节点", act_reset: "重置仿真状态", act_mesh: "生成切割体网格 (Cut-Cell 2:1)",
      act_prep: "执行几何 + 网格 + 流固前处理", act_clear: "清除解场 (Clear)", act_init: "初始化流场 (Initialize)",
      act_step: "单步执行当前节点", act_run_all: "运行全流程 (Run Pipeline)", act_tol: "运行加工公差敏感性分析",
      act_opt: "运行气动/FSI 伴随优化", act_dyn: "运行 FSAE 动态工况 (制动/绕圆/DRS/路肩)",
      act_open_res: "打开残差曲线 (Residuals)", act_open_mon: "打开监视器 / 龙卷风图",
      act_open_tbl: "打开设计研究表 (Design Table)", act_post: "运行高级后处理套件 (VD/Liutex/尾流/声学)",
      act_single: "单视图工作区", act_tile: "左右平铺 (场景 + 图表)",
      act_theme: "切换浅色 / 暗色主题", act_cam_reset: "重置三维视角", act_about: "关于 IntellAero-FSAE Studio",
      tb_import: "导入CAD", tb_run: "运行", tb_dynamic: "动态工况", tb_post: "高级后处理", tb_iso: "等轴测", tb_wire: "线框",
      bg_sky: "天蓝渐变", bg_white: "纯白背景", bg_dark: "深岩灰",
      tb_scene: "场景", tb_res: "残差", tb_plot: "图表", tb_table: "设计表", tb_dynamic_tab: "动态图", tb_post_tab: "后处理", tb_tile: "平铺",
      exp_sim: "仿真树", exp_sp: "场景/图表", prop_title: "属性", th_prop: "属性", th_val: "数值",
      help_title: "仿真节点", help_desc: "点击左侧仿真树节点查看/编辑属性，右键节点可快速执行各阶段。",
      lbl_field: "标量场", out_engine: "引擎日志", btn_clear_log: "清空",
      tab_scene: "标量场景 1", tab_res: "残差曲线", tab_mon: "监视器 / 龙卷风", tab_tbl: "设计研究表", tab_dyn: "动态工况", tab_post: "高级后处理",
      post_empty: "点击工具栏“高级后处理”运行 VD 多格式导出 (CarMaker/VI-Grade/Adams/Simulink)、沿程阻力累积曲线、Liutex 涡识别、Onorato 尾流分解、体积㶲损与 POD/DMD/Curle 模态声学分析。",
      t_geo: "几何模型", t_parts: "部件", t_ops: "操作 (自动化切割体网格)", t_cont: "连续体",
      t_pf: "物理场 1 (不可压人工压缩 + 壁面函数)", t_ps: "物理场 2 (CFRP 翼面有限元)",
      t_reg: "区域与边界", t_rf: "流体域 (入口/出口/移动地面/壁面)", t_rfsi: "接口 (Wendland C2 流固耦合)",
      t_sol: "求解器 (AC-FR + Delta-SRD + 伴随)", t_stop: "停止准则 (最大步数 / 残差容限)",
      t_rep: "报告 (CL*A, CD*A, 气动平衡, 200N 车检)", t_mon: "监视器 (连续性, 动量, FSI 位移残差)",
      t_plt: "图表", t_pres: "残差曲线", t_pmon: "监视器 / 加工公差龙卷风",
      t_sc: "场景", t_sc1: "标量场景 1 (表面云图 + 网格轮廓)",
      t_ds: "设计研究与优化", t_ds1: "设计研究 1 (气动/FSI 伴随参数化)", t_dsrep: "自动化工程报告",
      ctx_run: "执行 / 运行当前阶段", ctx_init: "初始化流场", ctx_clear: "清除解场", ctx_open: "打开视图标签", ctx_all: "运行全流程",
      btn_lang: "EN / 中文", btn_dark: "浅色", btn_light: "暗色",
      prop_suffix: "属性", res_title: "残差曲线", live_solver: "实时求解", preview_curve: "预览曲线", iter: "迭代步数",
      dyn_empty: "点击工具栏“动态工况”按钮运行 7 自由度制动点头、Skidpad 绕圆、DRS 恢复滞后与路肩流固抖振。",
      opt_group: "FSI-AD 气动-结构优化算例", pure_group: "纯流体 / FSI / 公差典型算例", live_group: "实时仿真管线",
      live_label: "fsae_pipeline (本地实时)", empty_scene: "点击工具栏“初始化”/“运行”，或从文件菜单导入 CAD / 加载算例。",
    },
    en: {
      menu_file: "File", menu_edit: "Edit", menu_mesh: "Mesh",
      menu_solution: "Solution", menu_tools: "Tools", menu_window: "Window", menu_help: "Help",
      act_new: "New Live Simulation", act_import: "Import CAD (CATPart / STL / OBJ)...", lbl_showcase: "Load Showcase Case",
      act_report: "Export Engineering Report", act_find: "Find in Tree...", act_expand: "Expand All Tree Nodes",
      act_collapse: "Collapse Tree Nodes", act_reset: "Reset Simulation", act_mesh: "Generate Cut-Cell Mesh (2:1)",
      act_prep: "Execute CAD + Mesh + FSI Prep", act_clear: "Clear Solution", act_init: "Initialize Solution",
      act_step: "Step Active Stage", act_run_all: "Run Full Pipeline", act_tol: "Run Adjoint / Workshop Tolerance",
      act_opt: "Run FSI-AD Design Study", act_dyn: "Run Dynamic Maneuvers (Braking / Skidpad / DRS / Curb)",
      act_open_res: "Open Residuals Plot", act_open_mon: "Open Monitor / Tornado Plot",
      act_open_tbl: "Open Design Table", act_post: "Run Advanced Post-Processing Suite",
      act_single: "Single Tab Workspace", act_tile: "Tile Scene + Plot Side-by-Side",
      act_theme: "Toggle Light / Dark Chrome", act_cam_reset: "Reset 3D Camera", act_about: "About IntellAero-FSAE Studio",
      tb_import: "Import CAD", tb_run: "Run", tb_dynamic: "Dynamic", tb_post: "Post-Proc", tb_iso: "Iso", tb_wire: "Mesh",
      bg_sky: "Sky Gradient", bg_white: "White", bg_dark: "Dark Slate",
      tb_scene: "Scene", tb_res: "Residuals", tb_plot: "Plot", tb_table: "Table", tb_dynamic_tab: "Dynamic", tb_post_tab: "Post", tb_tile: "Tile",
      exp_sim: "Simulation", exp_sp: "Scene/Plot", prop_title: "Properties", th_prop: "Property", th_val: "Value",
      help_title: "Simulation Node", help_desc: "Select any node in the Simulation Tree to inspect or edit properties. Right-click nodes for workflow actions.",
      lbl_field: "Scalar Field", out_engine: "Engine", btn_clear_log: "Clear",
      tab_scene: "Scalar Scene 1", tab_res: "Residuals", tab_mon: "Monitor / Tornado", tab_tbl: "Design Table", tab_dyn: "Dynamic", tab_post: "Post-Processing",
      post_empty: "Click <strong>Post-Proc</strong> on the toolbar to run VD exports (.car/.aer/.mat), Cumulative CD*A(x), Liutex vortices, Onorato wake drag, Exergy & POD/DMD/Curle aero-acoustics.",
      t_geo: "Geometry", t_parts: "Parts", t_ops: "Operations (Automated Cut-Cell)", t_cont: "Continua",
      t_pf: "Physics 1 (Incompressible AC + WallLaw)", t_ps: "Physics 2 (CFRP Wing FEM)",
      t_reg: "Regions", t_rf: "Fluid (Inlet, Outlet, MovingGround, WingWall)", t_rfsi: "Interfaces (Wendland C2 FSI Wetted)",
      t_sol: "Solvers (AC-FR + Delta-SRD + Adjoint)", t_stop: "Stopping Criteria (Max Steps / Tol)",
      t_rep: "Reports (CL*A, CD*A, %Front, 200N Pad)", t_mon: "Monitors (Continuity, Momentum, FSI_du)",
      t_plt: "Plots", t_pres: "Residuals", t_pmon: "Monitor / Tolerance Tornado",
      t_sc: "Scenes", t_sc1: "Scalar Scene 1 (Scalar + Outline)",
      t_ds: "Design Studies", t_ds1: "Design Study 1 (FSI-AD Shape + Stiffness)", t_dsrep: "Automated Engineering Report",
      ctx_run: "Execute / Run Stage", ctx_init: "Initialize Solution", ctx_clear: "Clear Solution", ctx_open: "Open Tab", ctx_all: "Run Full Pipeline",
      btn_lang: "中文 / EN", btn_dark: "Light", btn_light: "Dark",
      prop_suffix: "Properties", res_title: "Residuals", live_solver: "Live Solver", preview_curve: "Preview Curve", iter: "Iteration",
      dyn_empty: "Click <strong>Dynamic</strong> on the toolbar (or Solution &rarr; Run Dynamic Maneuvers) to run 7-DOF Braking Dive, Skidpad Cornering, DRS Recovery Lag, and Curb Buffeting FSI.",
      opt_group: "FSI-AD Optimization Showcases", pure_group: "Pure CFD / FSI / Tolerance Showcases", live_group: "Live Simulation",
      live_label: "fsae_pipeline (Live CPU)", empty_scene: "Click Initialize or Run on the toolbar, or select a Showcase Case from File.",
    },
  };

  const PROP_LABELS_ZH = {
    clearance: "前翼离地间隙", level: "八叉树加密层级", speed: "来流与移动地面速度",
    E0: "等效碳纤维弹性模量", diff_mode: "自动微分开关", maxiter: "最大优化迭代次数",
    cad_region: "CAD 目标区域", cad_opt_mode: "CAD 参数化模式", linear_solver: "伴随线性求解器",
  };

  const state = {
    catalog: [],
    pipeline: null,
    activeCaseId: "opt_3d_dirty_wing_fsiad",
    activeCase: null,
    selectedNodeId: "root",
    selectedStageId: "import_cad",
    collapsed: new Set(),
    explorerTab: "simulation",
    activeTab: "scene",
    tiled: false,
    outTab: "solver",
    activeField: "Cp",
    wireframe: false,
    lang: localStorage.getItem("ia_lang") || "zh",
    dark: localStorage.getItem("ia_theme") === "dark",
    sceneBg: localStorage.getItem("ia_theme") === "dark" ? "dark" : "sky",
    showScalar: true,
    showOutline: true,
    cam: { yaw: -0.62, pitch: 0.42, zoom: 1.0 },
    dragging: false,
    lastMouse: { x: 0, y: 0 },
  };

  function tr(key) {
    return (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
  }

  function themeColors() {
    if (state.dark || document.body.classList.contains("chrome-dark")) {
      return { text: "#e2e8f0", sub: "#94a3b8", grid: "#2a3242", axis: "#64748b" };
    }
    return { text: "#0f172a", sub: "#475569", grid: "#e2e8f0", axis: "#64748b" };
  }

  const els = {
    caseSelector: document.getElementById("caseSelector"),
    menuShowcaseList: document.getElementById("menuShowcaseList"),
    explorerSim: document.getElementById("explorerSim"),
    explorerScenePlot: document.getElementById("explorerScenePlot"),
    treeFilter: document.getElementById("treeFilter"),
    propHeader: document.getElementById("propHeader"),
    propStatusBadge: document.getElementById("propStatusBadge"),
    propBody: document.getElementById("propBody"),
    propHelpTitle: document.getElementById("propHelpTitle"),
    propHelpDesc: document.getElementById("propHelpDesc"),
    wsTabs: document.getElementById("wsTabs"),
    wsSplit: document.getElementById("wsSplit"),
    paneScene: document.getElementById("paneScene"),
    panePlot: document.getElementById("panePlot"),
    plotCanvasHost: document.getElementById("plotCanvasHost"),
    sceneStage: document.getElementById("sceneStage"),
    sceneCanvas: document.getElementById("sceneCanvas"),
    triadCanvas: document.getElementById("triadCanvas"),
    sceneTimeLabel: document.getElementById("sceneTimeLabel"),
    fieldSelector: document.getElementById("fieldSelector"),
    cbBar: document.getElementById("cbBar"),
    cbTitle: document.getElementById("cbTitle"),
    cbMin: document.getElementById("cbMin"),
    cbMid: document.getElementById("cbMid"),
    cbMax: document.getElementById("cbMax"),
    outputConsole: document.getElementById("outputConsole"),
    outTabName: document.getElementById("outTabName"),
    ctxMenu: document.getElementById("ctxMenu"),
    statusBackend: document.getElementById("statusBackend"),
    statusMesh: document.getElementById("statusMesh"),
    statusMsg: document.getElementById("statusMsg"),
    btnLangToggle: document.getElementById("btnLangToggle"),
    btnThemeToggle: document.getElementById("btnThemeToggle"),
    bgSelector: document.getElementById("bgSelector"),
  };

  function applyTheme(isDark) {
    state.dark = Boolean(isDark);
    localStorage.setItem("ia_theme", state.dark ? "dark" : "light");
    document.body.classList.toggle("chrome-dark", state.dark);
    state.sceneBg = state.dark ? "dark" : "sky";
    if (els.bgSelector) els.bgSelector.value = state.sceneBg;
    els.sceneStage.className = `scene-stage bg-${state.sceneBg}`;
    if (els.btnThemeToggle) {
      els.btnThemeToggle.textContent = state.dark ? tr("btn_dark") : tr("btn_light");
      els.btnThemeToggle.classList.toggle("active", state.dark);
    }
    renderWorkspace();
  }

  function applyLanguage() {
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.dataset.i18n;
      if (k) el.textContent = tr(k);
    });
    els.treeFilter.placeholder = state.lang === "zh" ? "查找..." : "Find...";
    if (els.btnLangToggle) els.btnLangToggle.textContent = tr("btn_lang");
    if (els.btnThemeToggle) els.btnThemeToggle.textContent = state.dark ? tr("btn_dark") : tr("btn_light");
    if (state.pipeline) {
      populateCaseSelector();
      refreshAll();
      renderWorkspace();
    }
  }

  async function api(url, method = "GET", body = null) {
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "API error");
    return data;
  }

  function logEngine(msg) {
    if (!state.pipeline) return;
    state.pipeline.logs.push({ level: "info", message: msg, stream: "engine" });
    renderOutput();
  }

  function classicLut(t, fieldName) {
    const u = Math.max(0, Math.min(1, t));
    if (fieldName.startsWith("Zone")) {
      if (u > 0.75) return [217, 56, 41];
      if (u > 0.25) return [230, 168, 23];
      return [42, 143, 92];
    }
    if (fieldName === "Cp") {
      // Classic diverging Blue -> White -> Red
      if (u < 0.5) {
        const s = u * 2;
        return [Math.round(30 + 215 * s), Math.round(90 + 155 * s), Math.round(215 + 35 * s)];
      }
      const s = (u - 0.5) * 2;
      return [Math.round(245 - 20 * s), Math.round(245 - 175 * s), Math.round(250 - 205 * s)];
    }
    // Classic 5-stop engineering rainbow: Blue -> Cyan -> Green -> Yellow -> Red
    const stops = [
      [25, 65, 200],
      [15, 185, 225],
      [35, 195, 75],
      [245, 210, 30],
      [220, 40, 35],
    ];
    const p = u * 4;
    const i = Math.min(3, Math.floor(p));
    const f = p - i;
    return [
      Math.round(stops[i][0] + f * (stops[i + 1][0] - stops[i][0])),
      Math.round(stops[i][1] + f * (stops[i + 1][1] - stops[i][1])),
      Math.round(stops[i][2] + f * (stops[i + 1][2] - stops[i][2])),
    ];
  }

  function updateColorbar(minV, maxV, fieldName) {
    els.cbTitle.textContent = fieldName;
    els.cbMin.textContent = minV.toPrecision(4);
    els.cbMid.textContent = ((minV + maxV) / 2).toPrecision(4);
    els.cbMax.textContent = maxV.toPrecision(4);
    if (fieldName.startsWith("Zone")) {
      els.cbBar.style.background = "linear-gradient(90deg, #2a8f5c 0%, #e6a817 50%, #d93829 100%)";
    } else if (fieldName === "Cp") {
      els.cbBar.style.background = "linear-gradient(90deg, #1e5ad7 0%, #f5f5fa 50%, #e1462d 100%)";
    } else {
      els.cbBar.style.background = "linear-gradient(90deg, #1941c8 0%, #0fb9e1 25%, #23c34b 50%, #f5d21e 75%, #dc2823 100%)";
    }
  }

  function rotPoint(p, yaw, pitch) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = cy * p[0] - sy * p[1];
    const y1 = sy * p[0] + cy * p[1];
    const z1 = p[2];
    return [x1, cp * y1 - sp * z1, sp * y1 + cp * z1];
  }

  function renderTriad() {
    const ctx = els.triadCanvas.getContext("2d");
    const w = els.triadCanvas.width, h = els.triadCanvas.height;
    ctx.clearRect(0, 0, w, h);
    const cx = 30, cy = h - 26, r = 22;
    const labelColor = state.sceneBg === "dark" ? "#e2e8f0" : "#0f172a";
    [
      { v: [1, 0, 0], c: "#dc2626", l: "X" },
      { v: [0, 1, 0], c: "#16a34a", l: "Y" },
      { v: [0, 0, 1], c: "#2563eb", l: "Z" },
    ].forEach((a) => {
      const q = rotPoint(a.v, state.cam.yaw, state.cam.pitch);
      const px = cx + r * q[0], py = cy - r * q[2];
      ctx.strokeStyle = a.c;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(px, py);
      ctx.stroke();
      ctx.fillStyle = labelColor;
      ctx.font = "bold 10px sans-serif";
      ctx.fillText(a.l, px + 3, py + 3);
    });
  }

  function currentMesh() {
    return state.activeCaseId === "live_pipeline" ? (state.pipeline?.mesh || null) : (state.activeCase?.mesh || null);
  }

  function renderScene() {
    renderTriad();
    const canvas = els.sceneCanvas;
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(200, Math.floor(rect.width * dpr));
    canvas.height = Math.max(160, Math.floor(rect.height * dpr));
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const W = rect.width, H = rect.height;
    ctx.clearRect(0, 0, W, H);

    const mesh = currentMesh();
    if (!mesh || !mesh.vertices || !mesh.triangles.length) {
      ctx.fillStyle = state.sceneBg === "dark" ? "#94a3b8" : "#334155";
      ctx.font = "12px sans-serif";
      ctx.fillText(tr("empty_scene"), 24, 52);
      return;
    }

    const verts = mesh.vertices, tris = mesh.triangles;
    const fieldNames = Object.keys(mesh.fields || {});
    if (!fieldNames.includes(state.activeField)) state.activeField = fieldNames[0] || "Cp";
    const scalar = (mesh.fields && mesh.fields[state.activeField]) || new Array(tris.length).fill(0);
    let minV = Infinity, maxV = -Infinity;
    for (let i = 0; i < scalar.length; i++) {
      if (scalar[i] < minV) minV = scalar[i];
      if (scalar[i] > maxV) maxV = scalar[i];
    }
    if (!isFinite(minV)) { minV = -1; maxV = 1; }
    if (Math.abs(maxV - minV) < 1e-12) { minV -= 0.5; maxV += 0.5; }
    updateColorbar(minV, maxV, state.activeField);

    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < verts.length; i++) { cx += verts[i][0]; cy += verts[i][1]; cz += verts[i][2]; }
    cx /= verts.length; cy /= verts.length; cz /= verts.length;

    let maxSpan = 1e-6;
    const rotVerts = new Array(verts.length);
    for (let i = 0; i < verts.length; i++) {
      const q = rotPoint([verts[i][0] - cx, verts[i][1] - cy, verts[i][2] - cz], state.cam.yaw, state.cam.pitch);
      rotVerts[i] = q;
      const m = Math.max(Math.abs(q[0]), Math.abs(q[2]));
      if (m > maxSpan) maxSpan = m;
    }
    const scale = 0.37 * Math.min(W, H) * state.cam.zoom / maxSpan;
    const sx = W * 0.5, sy = H * 0.48;

    const sorted = [];
    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      const a = rotVerts[t[0]], b = rotVerts[t[1]], c = rotVerts[t[2]];
      const depth = (a[1] + b[1] + c[1]) / 3;
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      const shade = 0.62 + 0.38 * Math.abs((0.35 * nx - 0.65 * ny + 0.67 * nz) / nl);
      sorted.push({ i, depth, shade });
    }
    sorted.sort((p, q) => p.depth - q.depth);

    for (let k = 0; k < sorted.length; k++) {
      const item = sorted[k];
      const t = tris[item.i];
      const a = rotVerts[t[0]], b = rotVerts[t[1]], c = rotVerts[t[2]];
      const rgb = classicLut((scalar[item.i] - minV) / (maxV - minV), state.activeField);
      ctx.beginPath();
      ctx.moveTo(sx + scale * a[0], sy - scale * a[2]);
      ctx.lineTo(sx + scale * b[0], sy - scale * b[2]);
      ctx.lineTo(sx + scale * c[0], sy - scale * c[2]);
      ctx.closePath();
      if (state.showScalar && !state.wireframe) {
        ctx.fillStyle = `rgb(${Math.round(rgb[0] * item.shade)},${Math.round(rgb[1] * item.shade)},${Math.round(rgb[2] * item.shade)})`;
        ctx.fill();
      }
      if (state.wireframe || state.showOutline) {
        ctx.strokeStyle = state.wireframe ? "#1e293b" : "rgba(15,23,42,0.28)";
        ctx.lineWidth = state.wireframe ? 0.9 : 0.4;
        ctx.stroke();
      }
    }
    els.statusMesh.textContent = `Mesh: ${mesh.n_vertices} verts / ${mesh.n_triangles} tris`;
    els.sceneTimeLabel.textContent = state.activeCaseId === "live_pipeline" ? "Solution Time (Steady FSI)" : state.activeCase.title;
  }

  function renderResidualsTab() {
    const hist = state.pipeline?.residual_history || [];
    const rows = hist.length
      ? hist
      : [
          { iter: 1, continuity: 1.0, x_mom: 0.85, y_mom: 0.62, z_mom: 0.74 },
          { iter: 2, continuity: 1.8e-1, x_mom: 1.2e-1, y_mom: 9.5e-2, z_mom: 1.1e-1 },
          { iter: 3, continuity: 2.1e-2, x_mom: 1.6e-2, y_mom: 1.1e-2, z_mom: 1.4e-2 },
          { iter: 4, continuity: 1.4e-3, x_mom: 9.8e-4, y_mom: 7.1e-4, z_mom: 8.5e-4 },
          { iter: 5, continuity: 6.2e-5, x_mom: 4.9e-5, y_mom: 3.1e-5, z_mom: 4.0e-5 },
          { iter: 6, continuity: 3.4e-6, x_mom: 2.2e-6, y_mom: 1.7e-6, z_mom: 1.9e-6 },
        ];
    const tc = themeColors();
    const W = 680, H = 340, pL = 66, pR = 130, pT = 36, pB = 46;
    const iW = W - pL - pR, iH = H - pT - pB;
    const keys = [
      { k: "continuity", label: state.lang === "zh" ? "连续性残差" : "Continuity", color: "#3b82f6" },
      { k: "x_mom", label: state.lang === "zh" ? "X 动量" : "X-momentum", color: "#ef4444" },
      { k: "y_mom", label: state.lang === "zh" ? "Y 动量" : "Y-momentum", color: "#22c55e" },
      { k: "z_mom", label: state.lang === "zh" ? "Z 动量" : "Z-momentum", color: "#f59e0b" },
    ];
    let grid = "";
    for (let e = -6; e <= 0; e++) {
      const y = pT + ((0 - e) / 6) * iH;
      grid += `<line x1="${pL}" y1="${y}" x2="${W - pR}" y2="${y}" stroke="${tc.grid}" stroke-dasharray="3,3"/>`;
      grid += `<text x="${pL - 6}" y="${y + 4}" font-size="10" fill="${tc.sub}" text-anchor="end">1e${e}</text>`;
    }
    const curves = keys.map((item, idx) => {
      const pts = rows.map((r, i) => {
        const x = pL + (rows.length === 1 ? iW / 2 : (i / (rows.length - 1)) * iW);
        const lv = Math.max(-6, Math.min(0, Math.log10(Math.max(r[item.k], 1e-12))));
        const y = pT + ((0 - lv) / 6) * iH;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(" ");
      const ly = pT + 14 + idx * 18;
      return `<polyline fill="none" stroke="${item.color}" stroke-width="1.8" points="${pts}"/>
        <line x1="${W - pR + 14}" y1="${ly}" x2="${W - pR + 30}" y2="${ly}" stroke="${item.color}" stroke-width="2"/>
        <text x="${W - pR + 35}" y="${ly + 3}" font-size="10.5" fill="${tc.text}">${item.label}</text>`;
    }).join("");
    els.plotCanvasHost.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%">
      <text x="${pL}" y="20" font-size="13" font-weight="bold" fill="${tc.text}">${tr("res_title")} (${hist.length ? tr("live_solver") : tr("preview_curve")})</text>
      ${grid}
      <rect x="${pL}" y="${pT}" width="${iW}" height="${iH}" fill="none" stroke="${tc.axis}"/>
      ${curves}
      <text x="${pL + iW / 2}" y="${H - 12}" font-size="11" fill="${tc.sub}" text-anchor="middle">${tr("iter")}</text>
    </svg>`;
  }

  function renderMonitorTab() {
    const tc = themeColors();
    let plot = null;
    if (state.activeCaseId === "live_pipeline") {
      const opt = state.pipeline?.optimization, tol = state.pipeline?.tolerance;
      if (opt && opt.history && opt.history.length) {
        plot = { title: state.lang === "zh" ? "伴随优化目标监视 (CL*A)" : "FSI-AD Optimization Monitor (CL*A)", kind: "line", series: [{ values: opt.history.map((h) => h.objective) }] };
      } else if (tol && tol.tornado) {
        plot = { title: state.lang === "zh" ? "加工制造误差敏感性龙卷风图 (1-sigma %)" : "Workshop Error Tornado (1-sigma %)", kind: "bar", labels: tol.tornado.map((r) => r.name), series: [{ values: tol.tornado.map((r) => r.cla_1sigma_pct) }] };
      }
    } else if (state.activeCase) {
      plot = state.activeCase.plot;
    }
    if (!plot) {
      els.plotCanvasHost.innerHTML = `<div style="padding:16px;color:${tc.sub}">${state.lang === "zh" ? "运行求解或选择典型算例后可查看监视器 / 龙卷风曲线。" : "Run Solution or select a Showcase Case to display Monitor / Tornado plots."}</div>`;
      return;
    }
    const W = 680, H = 340, pL = 70, pR = 30, pT = 40, pB = 54, iW = W - pL - pR, iH = H - pT - pB;
    if (plot.kind === "bar") {
      const labels = plot.labels || [], series = plot.series || [];
      let maxV = 1e-6;
      series.forEach((s) => s.values.forEach((v) => { if (Math.abs(v) > maxV) maxV = Math.abs(v); }));
      const gw = iW / Math.max(labels.length, 1), bw = Math.max(10, (gw * 0.7) / Math.max(series.length, 1));
      const colors = ["#3b82f6", "#22c55e"];
      let bars = "";
      labels.forEach((lbl, idx) => {
        const gx = pL + idx * gw + gw * 0.15;
        series.forEach((s, si) => {
          const v = Number(s.values[idx] || 0);
          const bh = (Math.abs(v) / maxV) * iH;
          bars += `<rect x="${(gx + si * bw).toFixed(1)}" y="${(pT + iH - bh).toFixed(1)}" width="${(bw - 2).toFixed(1)}" height="${Math.max(bh, 2).toFixed(1)}" fill="${colors[si % 2]}"><title>${lbl}: ${v}</title></rect>`;
        });
        const short = lbl.length > 14 ? lbl.slice(0, 13) + "…" : lbl;
        bars += `<text x="${(gx + gw * 0.35).toFixed(1)}" y="${H - 18}" font-size="9.5" fill="${tc.sub}" text-anchor="middle">${short}</text>`;
      });
      els.plotCanvasHost.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%">
        <text x="${pL}" y="22" font-size="13" font-weight="bold" fill="${tc.text}">${plot.title}</text>
        <rect x="${pL}" y="${pT}" width="${iW}" height="${iH}" fill="none" stroke="${tc.axis}"/>
        <text x="${pL - 6}" y="${pT + 8}" font-size="10" fill="${tc.sub}" text-anchor="end">${maxV.toFixed(3)}</text>
        <text x="${pL - 6}" y="${pT + iH}" font-size="10" fill="${tc.sub}" text-anchor="end">0</text>
        ${bars}</svg>`;
      return;
    }
    const vals = (plot.series[0]?.values || []).map(Number);
    let minY = Math.min(...vals), maxY = Math.max(...vals);
    if (Math.abs(maxY - minY) < 1e-12) { minY -= 0.1; maxY += 0.1; }
    const pts = vals.map((v, i) => `${(pL + (vals.length === 1 ? iW / 2 : (i / (vals.length - 1)) * iW)).toFixed(1)},${(pT + iH - ((v - minY) / (maxY - minY)) * iH).toFixed(1)}`).join(" ");
    els.plotCanvasHost.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%">
      <text x="${pL}" y="22" font-size="13" font-weight="bold" fill="${tc.text}">${plot.title}</text>
      <rect x="${pL}" y="${pT}" width="${iW}" height="${iH}" fill="none" stroke="${tc.axis}"/>
      <text x="${pL - 6}" y="${pT + 8}" font-size="10" fill="${tc.sub}" text-anchor="end">${maxY.toPrecision(4)}</text>
      <text x="${pL - 6}" y="${pT + iH}" font-size="10" fill="${tc.sub}" text-anchor="end">${minY.toPrecision(4)}</text>
      <polyline fill="none" stroke="#3b82f6" stroke-width="2" points="${pts}"/>
      <text x="${pL + iW / 2}" y="${H - 14}" font-size="11" fill="${tc.sub}" text-anchor="middle">${plot.x_label || tr("iter")}</text></svg>`;
  }

  function renderDesignTableTab() {
    const tc = themeColors();
    const dt = state.pipeline?.design_table || [];
    const liveKpis = state.activeCaseId === "live_pipeline" && state.pipeline?.kpis
      ? Object.entries(state.pipeline.kpis).map(([k, v]) => ({
          name: k,
          value: typeof v === "number" ? Number(v.toPrecision(5)) : v,
          unit: k.includes("*") ? "m²" : k.endsWith("_N") ? "N" : k.endsWith("_mm") ? "mm" : "-",
        }))
      : null;
    const kpis = liveKpis || (state.activeCaseId === "live_pipeline" ? [] : state.activeCase?.kpis || []);
    const kpiTitle = liveKpis ? (state.lang === "zh" ? "实时仿真气动指标" : "Live Simulation Metrics") : (state.activeCase?.title || "Active Metrics");
    const kpiHtml = kpis.length
      ? `<h4>${kpiTitle}</h4><table class="data-table"><thead><tr><th>${state.lang === "zh" ? "指标" : "Metric"}</th><th>${tr("th_val")}</th><th>${state.lang === "zh" ? "单位" : "Unit"}</th></tr></thead><tbody>${kpis.map((k) => `<tr><td>${k.name}</td><td>${k.value}</td><td>${k.unit || "-"}</td></tr>`).join("")}</tbody></table>`
      : "";
    const dtHtml = dt.length
      ? `<h4>${state.lang === "zh" ? "设计研究优化迭代表" : "Design Study Table"}</h4><table class="data-table"><thead><tr><th>#</th><th>${state.lang === "zh" ? "状态" : "Status"}</th><th>${state.lang === "zh" ? "目标函数 (CL*A)" : "Objective (CL*A)"}</th><th>|Grad|</th><th>${state.lang === "zh" ? "满足约束" : "Feasible"}</th><th>${state.lang === "zh" ? "耗时(s)" : "Time (s)"}</th></tr></thead><tbody>${dt.map((r, i) => `<tr class="${r.feasible ? (i === dt.length - 1 ? "row-best" : "row-feasible") : "row-infeasible"}"><td>${r.design}</td><td>${r.status}</td><td>${r.objective.toFixed(5)}</td><td>${r.grad_norm.toExponential(2)}</td><td>${r.feasible}</td><td>${r.wall_time.toFixed(2)}</td></tr>`).join("")}</tbody></table>`
      : `<p style="color:${tc.sub}">${state.lang === "zh" ? "运行优化阶段后可查看设计点迭代明细。" : "Run FSI-AD Design Study (Stage 6) to populate Design Table iterations."}</p>`;
    els.plotCanvasHost.innerHTML = `${kpiHtml}<div style="margin-top:12px">${dtHtml}</div>`;
  }

  function renderDynamicTab() {
    const tc = themeColors();
    const dyn = state.pipeline?.dynamic;
    if (!dyn || !dyn.maneuvers) {
      els.plotCanvasHost.innerHTML = `<div style="padding:16px;color:${tc.sub}">${tr("dyn_empty")}</div>`;
      return;
    }
    const maneuvers = dyn.maneuvers;
    const rowsHtml = Object.entries(maneuvers).map(([k, item]) => {
      const kpis = Object.entries(item.kpis || {}).map(([mk, mv]) => `${mk}: <strong>${mv}</strong>`).join(" &middot; ");
      return `<tr><td><strong>${item.name}</strong></td><td>${kpis}</td></tr>`;
    }).join("");
    const bk = maneuvers.braking_dive || Object.values(maneuvers)[0];
    let svgHtml = "";
    if (bk && bk.series && bk.series.length > 1) {
      const s = bk.series;
      const W = 680, H = 260, pL = 56, pR = 135, pT = 30, pB = 38, iW = W - pL - pR, iH = H - pT - pB;
      const tMax = Math.max(s[s.length - 1].t, 1e-3);
      const makeCurve = (key, color, label, idx) => {
        const vals = s.map((r) => Number(r[key] || 0));
        let lo = Math.min(...vals), hi = Math.max(...vals);
        if (Math.abs(hi - lo) < 1e-9) { lo -= 0.5; hi += 0.5; }
        const pts = s.map((r, i) => `${(pL + (r.t / tMax) * iW).toFixed(1)},${(pT + iH - ((vals[i] - lo) / (hi - lo)) * iH).toFixed(1)}`).join(" ");
        const ly = pT + 14 + idx * 18;
        return `<polyline fill="none" stroke="${color}" stroke-width="1.8" points="${pts}"/>
          <line x1="${W - pR + 10}" y1="${ly}" x2="${W - pR + 26}" y2="${ly}" stroke="${color}" stroke-width="2"/>
          <text x="${W - pR + 30}" y="${ly + 3}" font-size="10" fill="${tc.text}">${label}</text>`;
      };
      svgHtml = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:250px">
        <text x="${pL}" y="18" font-size="12.5" font-weight="bold" fill="${tc.text}">${bk.name}</text>
        <rect x="${pL}" y="${pT}" width="${iW}" height="${iH}" fill="none" stroke="${tc.axis}"/>
        ${makeCurve("h_f_mm", "#3b82f6", state.lang === "zh" ? "前离地间隙 (mm)" : "h_front (mm)", 0)}
        ${makeCurve("CLA", "#ef4444", "CL*A (m^2)", 1)}
        ${makeCurve("front_balance_pct", "#22c55e", state.lang === "zh" ? "气动平衡 (%Front)" : "%Front", 2)}
        <text x="${pL + iW / 2}" y="${H - 10}" font-size="10.5" fill="${tc.sub}" text-anchor="middle">${state.lang === "zh" ? "时间 (s)" : "Time (s)"} (0 .. ${tMax.toFixed(2)}s)</text>
      </svg>`;
    }
    els.plotCanvasHost.innerHTML = `${svgHtml}
      <h4>${state.lang === "zh" ? "FSAE 7 自由度动态工况汇总" : "Dynamic Aero-Vehicle Suite Summary"} (CLA0=${dyn.calibrated_from.CLA0.toFixed(2)} m^2)</h4>
      <table class="data-table"><thead><tr><th>${state.lang === "zh" ? "动态工况" : "Maneuver"}</th><th>KPIs</th></tr></thead><tbody>${rowsHtml}</tbody></table>`;
  }

  function renderPostTab() {
    const tc = themeColors();
    const p = state.pipeline?.postprocessing;
    if (!p) {
      els.plotCanvasHost.innerHTML = `<div style="padding:16px;color:${tc.sub}">${tr("post_empty")}</div>`;
      return;
    }
    const cx = p.trad_post.cumulative_x;
    const xs = cx.x_m || [], cda = cx.CDA_x || [], cla = cx.CLA_x || [];
    let svgHtml = "";
    if (xs.length > 1) {
      const W = 680, H = 240, pL = 56, pR = 135, pT = 28, pB = 36, iW = W - pL - pR, iH = H - pT - pB;
      const x0 = xs[0], xSpan = Math.max(xs[xs.length - 1] - x0, 1e-6);
      const curve = (vals, color, label, idx) => {
        let lo = Math.min(...vals), hi = Math.max(...vals);
        if (Math.abs(hi - lo) < 1e-9) { lo -= 0.1; hi += 0.1; }
        const pts = vals.map((v, i) => `${(pL + ((xs[i] - x0) / xSpan) * iW).toFixed(1)},${(pT + iH - ((v - lo) / (hi - lo)) * iH).toFixed(1)}`).join(" ");
        const ly = pT + 14 + idx * 18;
        return `<polyline fill="none" stroke="${color}" stroke-width="1.8" points="${pts}"/>
          <line x1="${W - pR + 10}" y1="${ly}" x2="${W - pR + 26}" y2="${ly}" stroke="${color}" stroke-width="2"/>
          <text x="${W - pR + 30}" y="${ly + 3}" font-size="10" fill="${tc.text}">${label}</text>`;
      };
      svgHtml = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:230px">
        <text x="${pL}" y="18" font-size="12.5" font-weight="bold" fill="${tc.text}">${state.lang === "zh" ? "沿车身 X 轴气动力累积发展曲线 CD*A(x) / CL*A(x)" : "Cumulative Longitudinal Force Development CD*A(x) / CL*A(x)"}</text>
        <rect x="${pL}" y="${pT}" width="${iW}" height="${iH}" fill="none" stroke="${tc.axis}"/>
        ${curve(cda, "#ef4444", "CD*A(x)", 0)}
        ${curve(cla, "#3b82f6", "CL*A(x)", 1)}
        <text x="${pL + iW / 2}" y="${H - 8}" font-size="10.5" fill="${tc.sub}" text-anchor="middle">X (m)</text>
      </svg>`;
    }
    const vd = p.vd_bridge, vx = p.advanced_vortex, wk = p.wake_drag_exergy, ma = p.modal_acoustics, tp = p.trad_post;
    els.plotCanvasHost.innerHTML = `${svgHtml}
      <h4>${state.lang === "zh" ? "汽车主机厂 / 赛车高级后处理总览" : "OEM & Motorsport CFD Post-Processing Summary"}</h4>
      <table class="data-table"><thead><tr><th>${state.lang === "zh" ? "后处理模块" : "Module"}</th><th>${state.lang === "zh" ? "核心指标" : "Key Metrics"}</th></tr></thead><tbody>
        <tr><td><strong>${state.lang === "zh" ? "车辆动力学桥 (VD Bridge)" : "VD Bridge"}</strong></td><td>CLA_f=${vd.CLA_f}, CLA_r=${vd.CLA_r}, d(%F)/dtheta=${vd.d_pct_front_dpitch_deg}%/deg, Cn_beta=${vd.Cn_beta_per_deg}/deg</td></tr>
        <tr><td><strong>${state.lang === "zh" ? "传统气动诊断 (Trad CFD)" : "Traditional CFD"}</strong></td><td>CD*A=${tp.cumulative_x.total_CDA.toFixed(4)}, Cpt_min=${tp.wake_cpt.cpt_min.toFixed(3)}, y+_mean=${tp.yplus_qa.area_mean.toFixed(1)}, OilSep=${(100*tp.oilflow_separation_fraction).toFixed(1)}%</td></tr>
        <tr><td><strong>${state.lang === "zh" ? "Liutex 涡识别 (Omega_R>=0.52)" : "Liutex Vortex Core"}</strong></td><td>Core cells=${vx.core_cells}, Peak R=${vx.peak_liutex_1_s.toFixed(2)} 1/s, Mean R=${vx.mean_liutex_1_s.toFixed(2)} 1/s</td></tr>
        <tr><td><strong>${state.lang === "zh" ? "Onorato 尾流分解 & 㶲损" : "Onorato Wake & Exergy"}</strong></td><td>D_profile=${wk.D_profile_N} N (${wk.profile_share_pct}%), D_induced=${wk.D_induced_N} N (${wk.induced_share_pct}%), Exergy=${wk.total_exergy_W} W</td></tr>
        <tr><td><strong>${state.lang === "zh" ? "POD / DMD / Curle 风噪" : "Modal & Acoustics"}</strong></td><td>POD E1=${(100*(ma.pod_energy_ratio[0]||0)).toFixed(1)}%, DMD f1=${ma.dmd_frequencies_hz[0]||0} Hz, PSD peak=${ma.psd_peak_freq_hz} Hz, Curle=${ma.curle_peak_Lw_db} dB</td></tr>
      </tbody></table>`;
  }

  function renderWorkspace() {
    const tabs = [
      { id: "scene", label: tr("tab_scene") },
      { id: "residuals", label: tr("tab_res") },
      { id: "monitor", label: tr("tab_mon") },
      { id: "design_table", label: tr("tab_tbl") },
      { id: "dynamic", label: tr("tab_dyn") },
      { id: "post", label: tr("tab_post") },
    ];
    els.wsTabs.innerHTML = tabs.map((t) => `<button class="ws-tab ${state.activeTab === t.id ? "active" : ""}" data-tab="${t.id}">${t.label}</button>`).join("");
    els.wsTabs.querySelectorAll(".ws-tab").forEach((b) => {
      b.addEventListener("click", () => { state.activeTab = b.dataset.tab; renderWorkspace(); });
    });

    if (state.tiled) {
      els.wsSplit.className = "ws-split tiled";
      els.paneScene.classList.remove("hidden");
      els.panePlot.classList.remove("hidden");
      renderScene();
      if (state.activeTab === "residuals" || state.activeTab === "scene") renderResidualsTab();
      else if (state.activeTab === "monitor") renderMonitorTab();
      else if (state.activeTab === "dynamic") renderDynamicTab();
      else if (state.activeTab === "post") renderPostTab();
      else renderDesignTableTab();
    } else {
      els.wsSplit.className = "ws-split single";
      if (state.activeTab === "scene") {
        els.paneScene.classList.remove("hidden");
        els.panePlot.classList.add("hidden");
        renderScene();
      } else {
        els.paneScene.classList.add("hidden");
        els.panePlot.classList.remove("hidden");
        if (state.activeTab === "residuals") renderResidualsTab();
        else if (state.activeTab === "monitor") renderMonitorTab();
        else if (state.activeTab === "dynamic") renderDynamicTab();
        else if (state.activeTab === "post") renderPostTab();
        else renderDesignTableTab();
      }
    }
  }

  function classicHierarchy() {
    const st = {};
    (state.pipeline?.stages || []).forEach((s) => { st[s.stage_id] = s.status; });
    return [
      {
        id: "root", label: "fsae_pipeline", ico: "ico-geo", stage: "solve", status: st.solve,
        children: [
          {
            id: "geometry", label: tr("t_geo"), ico: "ico-geo", stage: "import_cad", status: st.import_cad,
            children: [
              { id: "parts", label: `${tr("t_parts")} (${state.pipeline?.tree?.[0]?.children?.[0]?.label || "CAD"})`, ico: "ico-geo", stage: "import_cad", status: st.import_cad },
              { id: "ops", label: tr("t_ops"), ico: "ico-mesh", stage: "cutcell_mesh", status: st.cutcell_mesh },
            ],
          },
          {
            id: "continua", label: tr("t_cont"), ico: "ico-phys", stage: "physics_fsi", status: st.physics_fsi,
            children: [
              { id: "phys_fluid", label: tr("t_pf"), ico: "ico-phys", stage: "physics_fsi", status: st.physics_fsi },
              { id: "phys_solid", label: tr("t_ps"), ico: "ico-phys", stage: "physics_fsi", status: st.physics_fsi },
            ],
          },
          {
            id: "regions", label: tr("t_reg"), ico: "ico-reg", stage: "physics_fsi", status: st.physics_fsi,
            children: [
              { id: "reg_fluid", label: tr("t_rf"), ico: "ico-reg", stage: "physics_fsi", status: st.physics_fsi },
              { id: "reg_fsi", label: tr("t_rfsi"), ico: "ico-reg", stage: "physics_fsi", status: st.physics_fsi },
            ],
          },
          { id: "solvers", label: tr("t_sol"), ico: "ico-sol", stage: "solve", status: st.solve },
          { id: "stopping", label: tr("t_stop"), ico: "ico-sol", stage: "solve", status: st.solve },
          { id: "reports", label: tr("t_rep"), ico: "ico-rep", stage: "aeromap_tolerance", status: st.aeromap_tolerance },
          { id: "monitors", label: tr("t_mon"), ico: "ico-rep", stage: "solve", status: st.solve },
          {
            id: "plots", label: tr("t_plt"), ico: "ico-plt", stage: "solve", status: st.solve,
            children: [
              { id: "plt_res", label: tr("t_pres"), ico: "ico-plt", stage: "solve", tab: "residuals", status: st.solve },
              { id: "plt_mon", label: tr("t_pmon"), ico: "ico-plt", stage: "aeromap_tolerance", tab: "monitor", status: st.aeromap_tolerance },
            ],
          },
          {
            id: "scenes", label: tr("t_sc"), ico: "ico-plt", stage: "solve", status: st.solve,
            children: [
              { id: "sc_scalar", label: tr("t_sc1"), ico: "ico-plt", stage: "solve", tab: "scene", status: st.solve },
            ],
          },
          {
            id: "design_studies", label: tr("t_ds"), ico: "ico-opt", stage: "fsi_ad_optimize", status: st.fsi_ad_optimize,
            children: [
              { id: "ds_1", label: tr("t_ds1"), ico: "ico-opt", stage: "fsi_ad_optimize", tab: "design_table", status: st.fsi_ad_optimize },
              { id: "ds_rep", label: tr("t_dsrep"), ico: "ico-rep", stage: "report", status: st.report },
            ],
          },
        ],
      },
    ];
  }

  function renderTreeNodes(nodes, query) {
    return nodes.map((n) => {
      const kids = n.children || [];
      const match = !query || n.label.toLowerCase().includes(query);
      const kidsHtml = kids.length ? renderTreeNodes(kids, query) : "";
      if (query && !match && !kidsHtml) return "";
      const isCol = state.collapsed.has(n.id) && !query;
      const sel = state.selectedNodeId === n.id ? "selected" : "";
      return `<div class="tree-node">
        <div class="tree-row ${sel}" data-node="${n.id}" data-label="${n.label}" data-stage="${n.stage}" data-tab="${n.tab || ""}">
          <span class="tree-toggle ${kids.length ? "" : "leaf"}" data-tog="${n.id}">${isCol ? "+" : "−"}</span>
          <span class="node-ico ${n.ico}"></span>
          <span>${n.label}</span>
          <span class="status-dot ${n.status || "idle"}"></span>
        </div>
        ${kids.length && !isCol ? `<div class="tree-children">${kidsHtml}</div>` : ""}
      </div>`;
    }).join("");
  }

  function renderExplorer() {
    const q = els.treeFilter.value.trim().toLowerCase();
    els.explorerSim.innerHTML = renderTreeNodes(classicHierarchy(), q);
    els.explorerSim.querySelectorAll("[data-tog]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        const id = el.dataset.tog;
        if (state.collapsed.has(id)) state.collapsed.delete(id);
        else state.collapsed.add(id);
        renderExplorer();
      });
    });
    els.explorerSim.querySelectorAll(".tree-row").forEach((row) => {
      row.addEventListener("click", () => {
        state.selectedNodeId = row.dataset.node;
        state.selectedStageId = row.dataset.stage;
        if (row.dataset.tab) { state.activeTab = row.dataset.tab; renderWorkspace(); }
        renderExplorer();
        renderProperties(row.dataset.label);
      });
      row.addEventListener("contextmenu", (e) => {
        e.preventDefault();
        state.selectedNodeId = row.dataset.node;
        state.selectedStageId = row.dataset.stage;
        renderExplorer();
        renderProperties(row.dataset.label);
        showContextMenu(e.clientX, e.clientY, row.dataset.stage, row.dataset.tab);
      });
    });

    // Scene/Plot quick displayer tree
    els.explorerScenePlot.innerHTML = `
      <div class="tree-node"><div class="tree-row"><strong>Scalar Scene 1</strong></div>
        <div class="tree-children">
          <label class="tree-row"><input type="checkbox" ${state.showScalar ? "checked" : ""} id="chkScalar"/> Scalar 1 (${state.activeField})</label>
          <label class="tree-row"><input type="checkbox" ${state.showOutline ? "checked" : ""} id="chkOutline"/> Outline / Mesh Overlay</label>
          <label class="tree-row"><input type="checkbox" ${state.wireframe ? "checked" : ""} id="chkWire"/> Wireframe Only</label>
        </div>
      </div>`;
    const s1 = document.getElementById("chkScalar"), o1 = document.getElementById("chkOutline"), w1 = document.getElementById("chkWire");
    if (s1) s1.addEventListener("change", () => { state.showScalar = s1.checked; renderScene(); });
    if (o1) o1.addEventListener("change", () => { state.showOutline = o1.checked; renderScene(); });
    if (w1) w1.addEventListener("change", () => { state.wireframe = w1.checked; renderScene(); });
  }

  const PROP_DOCS = {
    clearance: ["前翼离地间隙 / Front Ride Height", "前翼最低点至移动地面的 Z 向最小间隙 (m)。修改将自动标记切割体网格及下游阶段过期。"],
    level: ["八叉树加密层级 / Octree Level", "贴体加密的 Morton 2:1 平衡八叉树深度 (最小网格尺寸 h = L / 2^level)。"],
    speed: ["来流与移动地面速度 / Speed", "风洞入口来流速度与移动地面带速度 (+X 方向, m/s)。"],
    E0: ["等效碳纤维模量 / CFRP Modulus", "SolidSIMPAdjoint 结构有限元使用的碳纤维层合板等效弹性模量 (Pa)。"],
    diff_mode: ["自动微分开关 / AD Switch", "零开销契约：off 完全跳过伴随求解，adjoint 开启耦合流固敏感性/伴随优化。"],
    maxiter: ["最大优化迭代次数 / Max Iter", "SLSQP / L-BFGS-B 优化器最大允许迭代步数。"],
    cad_region: ["CAD 目标区域 / Target Region", "对外部整车 CAD 框选局部优化区域 (前翼/尾翼/扩散器/侧箱)。"],
    cad_opt_mode: ["CAD 参数化模式 / Param Mode", "ffd 为 3D 自由变形控制笼，rigid_rig 为连通壳体刚体攻角与缝道调节。"],
    linear_solver: ["伴随线性求解器 / Linear Solver", "auto 在大网格 (>4096 单元) 自动切换至 4x4 块 Jacobi 预条件 GMRES 迭代求解。"],
  };

  function renderProperties(nodeLabel = null) {
    const sid = state.selectedStageId;
    const st = (state.pipeline?.stages || []).find((s) => s.stage_id === sid);
    const props = (state.pipeline?.properties || {})[sid] || [];
    els.propHeader.textContent = `${(nodeLabel || sid).split("(")[0].trim()} - ${tr("prop_suffix")}`;
    const status = st ? st.status : "idle";
    els.propStatusBadge.textContent = status;
    els.propStatusBadge.className = `status-pill ${status}`;

    const rows = props.map((p) => {
      const lbl = state.lang === "zh" && PROP_LABELS_ZH[p.key] ? PROP_LABELS_ZH[p.key] : p.label;
      const ctrl = p.type === "select"
        ? `<select id="prop-${sid}-${p.key}" name="${p.key}" class="prop-input" data-key="${p.key}">${p.options.map((o) => `<option value="${o}" ${o === p.value ? "selected" : ""}>${o}</option>`).join("")}</select>`
        : `<input id="prop-${sid}-${p.key}" name="${p.key}" class="prop-input" type="number" step="${p.step || "any"}" data-key="${p.key}" value="${p.value}" />`;
      return `<tr data-prop="${p.key}"><td>${lbl} (${p.unit})</td><td>${ctrl}</td></tr>`;
    }).join("");
    const extra = st && st.summary ? Object.entries(st.summary).filter(([, v]) => typeof v !== "object").map(([k, v]) => `<tr><td>${k}</td><td class="tabular-nums">${v}</td></tr>`).join("") : "";
    els.propBody.innerHTML = rows + extra;
    els.propBody.querySelectorAll("tr[data-prop]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const doc = PROP_DOCS[tr.dataset.prop];
        if (doc) { els.propHelpTitle.textContent = doc[0]; els.propHelpDesc.textContent = doc[1]; }
      });
    });
    els.propBody.querySelectorAll(".prop-input").forEach((inp) => {
      inp.addEventListener("change", async () => {
        try {
          const val = inp.tagName === "SELECT" ? inp.value : Number(inp.value);
          const data = await api("/api/pipeline/param", "POST", { stage_id: sid, key: inp.dataset.key, value: val });
          state.pipeline = data.pipeline;
          refreshAll();
        } catch (err) {
          logEngine(`[ERROR] ${err.message}`);
        }
      });
    });
  }

  function renderOutput() {
    const logs = state.pipeline?.logs || [];
    const shown = state.outTab === "engine" ? logs.filter((l) => l.stream === "engine") : logs.filter((l) => l.stream !== "engine");
    els.outputConsole.textContent = shown.map((l) => l.message).join("\n");
    els.outputConsole.scrollTop = els.outputConsole.scrollHeight;
  }

  function showContextMenu(x, y, stageId, tab) {
    els.ctxMenu.innerHTML = `
      <button data-ctx="run_stage">${tr("ctx_run")}</button>
      <button data-ctx="init">${tr("ctx_init")}</button>
      <button data-ctx="clear">${tr("ctx_clear")}</button>
      ${tab ? `<button data-ctx="open_tab">${tr("ctx_open")}</button>` : ""}
      <button data-ctx="run_all">${tr("ctx_all")}</button>`;
    els.ctxMenu.style.left = `${x}px`;
    els.ctxMenu.style.top = `${y}px`;
    els.ctxMenu.classList.remove("hidden");
    els.ctxMenu.querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        els.ctxMenu.classList.add("hidden");
        const act = b.dataset.ctx;
        if (act === "run_stage") dispatchAction("run_stage");
        else if (act === "init") dispatchAction("init_solution");
        else if (act === "clear") dispatchAction("clear_solution");
        else if (act === "run_all") dispatchAction("run_all");
        else if (act === "open_tab" && tab) { state.activeTab = tab; renderWorkspace(); }
      });
    });
  }

  function updateFieldOptions() {
    const mesh = currentMesh();
    const names = Object.keys((mesh && mesh.fields) || { Cp: [] });
    if (!names.includes(state.activeField)) state.activeField = names[0];
    els.fieldSelector.innerHTML = names.map((n) => `<option value="${n}" ${n === state.activeField ? "selected" : ""}>${n}</option>`).join("");
  }

  function refreshAll() {
    renderExplorer();
    renderProperties();
    renderOutput();
    if (state.activeCaseId === "live_pipeline") {
      updateFieldOptions();
      renderWorkspace();
    }
  }

  async function selectCase(caseId) {
    state.activeCaseId = caseId;
    els.caseSelector.value = caseId;
    if (caseId === "live_pipeline") {
      els.outTabName.textContent = "fsae_pipeline";
      els.statusMsg.textContent = "Live 7-Stage Pipeline";
      refreshAll();
      return;
    }
    const data = await api(`/api/case/${encodeURIComponent(caseId)}`);
    state.activeCase = data.case;
    els.outTabName.textContent = caseId;
    els.statusMsg.textContent = `${data.case.category.toUpperCase()} · ${data.case.hardware}`;
    updateFieldOptions();
    renderWorkspace();
  }

  async function dispatchAction(action) {
    try {
      if (action === "new_pipeline") { await selectCase("live_pipeline"); }
      else if (action === "import_cad") {
        const cadPath = window.prompt("Enter path to CAD file (.CATPart, .cgr, .stl, .obj):", "");
        if (!cadPath || !cadPath.trim()) return;
        els.statusMsg.textContent = `Importing ${cadPath.trim()}...`;
        state.pipeline = (await api("/api/pipeline/import", "POST", { path: cadPath.trim() })).pipeline;
        await selectCase("live_pipeline");
      }
      else if (action === "reset_pipeline") {
        state.pipeline = (await api("/api/pipeline/reset", "POST", {})).pipeline;
        refreshAll();
      } else if (action === "clear_solution") {
        state.pipeline = (await api("/api/pipeline/clear", "POST", {})).pipeline;
        await selectCase("live_pipeline");
      } else if (action === "init_solution" || action === "run_init") {
        els.statusMsg.textContent = "Initializing CAD + Cut-Cell + FSI...";
        state.pipeline = (await api("/api/pipeline/init", "POST", {})).pipeline;
        await selectCase("live_pipeline");
      } else if (action === "run_mesh") {
        state.pipeline = (await api("/api/pipeline/run", "POST", { from_stage: "import_cad", to_stage: "cutcell_mesh" })).pipeline;
        await selectCase("live_pipeline");
      } else if (action === "run_stage") {
        els.statusMsg.textContent = `Running ${state.selectedStageId}...`;
        state.pipeline = (await api("/api/pipeline/run", "POST", { from_stage: state.selectedStageId, to_stage: state.selectedStageId })).pipeline;
        await selectCase("live_pipeline");
      } else if (action === "run_all") {
        els.statusMsg.textContent = "Running full simulation pipeline...";
        state.pipeline = (await api("/api/pipeline/run", "POST", {})).pipeline;
        await selectCase("live_pipeline");
      } else if (action === "run_tolerance") {
        state.pipeline = (await api("/api/pipeline/run", "POST", { from_stage: "aeromap_tolerance", to_stage: "aeromap_tolerance" })).pipeline;
        state.activeTab = "monitor";
        await selectCase("live_pipeline");
      } else if (action === "run_optimize") {
        state.pipeline = (await api("/api/pipeline/run", "POST", { from_stage: "fsi_ad_optimize", to_stage: "fsi_ad_optimize" })).pipeline;
        state.activeTab = "design_table";
        await selectCase("live_pipeline");
      } else if (action === "run_dynamic") {
        els.statusMsg.textContent = state.lang === "zh" ? "正在运行 7 自由度动态工况..." : "Running 7-DOF Dynamic Maneuvers...";
        state.pipeline = (await api("/api/pipeline/dynamic", "POST", { maneuver: "all" })).pipeline;
        state.activeTab = "dynamic";
        await selectCase("live_pipeline");
      } else if (action === "run_post") {
        els.statusMsg.textContent = state.lang === "zh" ? "正在运行主机厂级后处理分析..." : "Running Advanced Post-Processing Suite...";
        state.pipeline = (await api("/api/pipeline/post", "POST", {})).pipeline;
        state.activeTab = "post";
        await selectCase("live_pipeline");
      } else if (action === "run_report") {
        state.pipeline = (await api("/api/pipeline/run", "POST", { from_stage: "report", to_stage: "report" })).pipeline;
        await selectCase("live_pipeline");
      } else if (action === "open_residuals") { state.activeTab = "residuals"; renderWorkspace(); }
      else if (action === "open_monitor") { state.activeTab = "monitor"; renderWorkspace(); }
      else if (action === "open_design_table") { state.activeTab = "design_table"; renderWorkspace(); }
      else if (action === "layout_single") { state.tiled = false; renderWorkspace(); }
      else if (action === "layout_tile") { state.tiled = true; renderWorkspace(); }
      else if (action === "toggle_chrome") { applyTheme(!state.dark); }
      else if (action === "reset_view") { state.cam = { yaw: -0.62, pitch: 0.42, zoom: 1.0 }; renderScene(); }
      else if (action === "expand_all") { state.collapsed.clear(); renderExplorer(); }
      else if (action === "collapse_all") { ["geometry", "continua", "regions", "plots", "scenes", "design_studies"].forEach((k) => state.collapsed.add(k)); renderExplorer(); }
      else if (action === "focus_filter") { els.treeFilter.focus(); }
      else if (action === "about") { logEngine("IntellAero-FSAE Studio — Cut-Cell + FSI-AD Workstation"); }
    } catch (err) {
      logEngine(`[ERROR] ${err.message}`);
      els.statusMsg.textContent = `Error: ${err.message}`;
    }
  }

  function populateCaseSelector() {
    const pure = state.catalog.filter((c) => c.category === "pure_cfd");
    const opt = state.catalog.filter((c) => c.category === "optimization");
    els.caseSelector.innerHTML = `
      <optgroup label="${tr("opt_group")}">${opt.map((c) => `<option value="${c.id}">${c.title}</option>`).join("")}</optgroup>
      <optgroup label="${tr("pure_group")}">${pure.map((c) => `<option value="${c.id}">${c.title}</option>`).join("")}</optgroup>
      <optgroup label="${tr("live_group")}"><option value="live_pipeline">${tr("live_label")}</option></optgroup>`;
    els.caseSelector.value = state.activeCaseId;
  }

  async function init() {
    const data = await api("/api/catalog");
    state.catalog = data.cases;
    state.pipeline = data.pipeline;
    populateCaseSelector();
    els.menuShowcaseList.innerHTML = state.catalog.map((c) => `<button data-load-case="${c.id}">${c.title}</button>`).join("");
    els.menuShowcaseList.querySelectorAll("[data-load-case]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".menu-item").forEach((m) => m.classList.remove("open"));
        selectCase(btn.dataset.loadCase);
      });
    });
    els.statusBackend.textContent = `${state.lang === "zh" ? "后端" : "Backend"}: ${state.pipeline.backend}`;
    if (state.pipeline && state.pipeline.mesh) {
      state.activeCaseId = "live_pipeline";
    }
    applyTheme(state.dark);
    applyLanguage();
    await selectCase(state.activeCaseId);
  }

  if (els.btnLangToggle) {
    els.btnLangToggle.addEventListener("click", () => {
      state.lang = state.lang === "zh" ? "en" : "zh";
      localStorage.setItem("ia_lang", state.lang);
      applyLanguage();
    });
  }
  if (els.btnThemeToggle) {
    els.btnThemeToggle.addEventListener("click", () => applyTheme(!state.dark));
  }

  // Menus & toolbar wiring
  document.querySelectorAll(".menu-item").forEach((item) => {
    item.addEventListener("click", (e) => {
      e.stopPropagation();
      const wasOpen = item.classList.contains("open");
      document.querySelectorAll(".menu-item").forEach((m) => m.classList.remove("open"));
      if (!wasOpen) item.classList.add("open");
    });
  });
  window.addEventListener("click", () => {
    document.querySelectorAll(".menu-item").forEach((m) => m.classList.remove("open"));
    els.ctxMenu.classList.add("hidden");
  });
  document.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      document.querySelectorAll(".menu-item").forEach((m) => m.classList.remove("open"));
      dispatchAction(btn.dataset.action);
    });
  });
  document.querySelectorAll("[data-open-tab]").forEach((btn) => {
    btn.addEventListener("click", () => { state.activeTab = btn.dataset.openTab; renderWorkspace(); });
  });
  document.getElementById("btnTile").addEventListener("click", (e) => {
    state.tiled = !state.tiled;
    e.currentTarget.classList.toggle("active", state.tiled);
    renderWorkspace();
  });
  document.getElementById("btnWireframe").addEventListener("click", (e) => {
    state.wireframe = !state.wireframe;
    e.currentTarget.classList.toggle("active", state.wireframe);
    renderScene();
  });
  document.getElementById("bgSelector").addEventListener("change", (e) => {
    state.sceneBg = e.target.value;
    els.sceneStage.className = `scene-stage bg-${state.sceneBg}`;
    renderScene();
  });
  document.querySelectorAll("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = btn.dataset.cam;
      if (m === "iso") state.cam = { yaw: -0.62, pitch: 0.42, zoom: 1.0 };
      if (m === "x") state.cam = { yaw: 0.0, pitch: 0.0, zoom: 1.0 };
      if (m === "y") state.cam = { yaw: Math.PI / 2, pitch: 0.0, zoom: 1.0 };
      if (m === "z") state.cam = { yaw: 0.0, pitch: Math.PI / 2, zoom: 1.0 };
      renderScene();
    });
  });
  document.querySelectorAll("[data-explorer]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-explorer]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.explorerTab = btn.dataset.explorer;
      els.explorerSim.classList.toggle("hidden", state.explorerTab !== "simulation");
      els.explorerScenePlot.classList.toggle("hidden", state.explorerTab !== "scene_plot");
    });
  });
  document.querySelectorAll("[data-outtab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-outtab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.outTab = btn.dataset.outtab;
      renderOutput();
    });
  });
  document.getElementById("btnClearLog").addEventListener("click", () => {
    if (state.pipeline) state.pipeline.logs = [];
    renderOutput();
  });
  els.caseSelector.addEventListener("change", () => selectCase(els.caseSelector.value));
  els.fieldSelector.addEventListener("change", () => { state.activeField = els.fieldSelector.value; renderScene(); });
  els.treeFilter.addEventListener("input", renderExplorer);
  els.sceneCanvas.addEventListener("mousedown", (e) => { state.dragging = true; state.lastMouse = { x: e.clientX, y: e.clientY }; });
  window.addEventListener("mouseup", () => { state.dragging = false; });
  window.addEventListener("mousemove", (e) => {
    if (!state.dragging) return;
    state.cam.yaw += (e.clientX - state.lastMouse.x) * 0.01;
    state.cam.pitch = Math.max(-1.55, Math.min(1.55, state.cam.pitch + (e.clientY - state.lastMouse.y) * 0.01));
    state.lastMouse = { x: e.clientX, y: e.clientY };
    renderScene();
  });
  els.sceneCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    state.cam.zoom = Math.max(0.35, Math.min(4.0, state.cam.zoom * (e.deltaY > 0 ? 0.9 : 1.1)));
    renderScene();
  }, { passive: false });
  window.addEventListener("resize", renderWorkspace);

  init().catch((err) => logEngine(`[ERROR] ${err.message}`));
})();
