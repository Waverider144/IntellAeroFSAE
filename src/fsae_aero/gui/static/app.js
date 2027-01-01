(() => {
  const I18N = {
    zh: {
      menu_file: "文件(File)", menu_edit: "编辑(Edit)", menu_mesh: "网格(Mesh)",
      menu_solution: "求解(Solution)", menu_tools: "工具(Tools)", menu_window: "窗口(Window)", menu_tutorials: "教程(Tutorials)", menu_help: "帮助(Help)",
      act_new: "新建实时仿真", act_import: "导入外部 CAD (CATPart / STL / OBJ)...", lbl_showcase: "内置教程算例 (Tutorials)",
      act_report: "导出工程报告 (Markdown/HTML/VTU)", act_find: "在仿真树中查找...", act_expand: "展开全部节点",
      act_collapse: "折叠全部节点", act_reset: "重置仿真状态", act_mesh: "生成切割体网格 (Cut-Cell 2:1)",
      act_prep: "执行几何 + 网格 + 流固前处理", act_clear: "清除解场 (Clear)", act_init: "初始化流场 (Initialize)",
      act_step: "单步执行当前节点", act_run_all: "运行全流程 (Run Pipeline)", act_tol: "运行加工公差敏感性分析",
      act_opt: "运行气动/FSI 伴随优化", act_dyn: "运行 FSAE 动态工况 (制动/绕圆/DRS/路肩)",
      act_open_res: "打开残差曲线 (Residuals)", act_open_mon: "打开监视器 / 公差敏感性排序",
      act_open_tbl: "打开设计研究表 (Design Table)", act_post: "运行高级后处理套件 (VD/Liutex/尾流/声学)",
      act_post_page: "进入后处理工作台 (Post-Processing Studio)",
      act_single: "单视图工作区", act_tile: "左右平铺 (场景 + 图表)",
      act_theme: "切换浅色 / 暗色主题", act_cam_reset: "重置三维视角", act_about: "关于 IntellAero-FSAE Studio",
      tb_import: "导入CAD", tb_run: "运行", tb_dynamic: "动态工况", tb_post: "高级后处理", tb_post_studio: "后处理工作台 ↗", tb_iso: "等轴测", tb_wire: "线框",
      bg_sky: "天蓝渐变", bg_white: "纯白背景", bg_dark: "深岩灰",
      tb_scene: "场景", tb_res: "残差", tb_plot: "图表", tb_table: "设计表", tb_dynamic_tab: "动态图", tb_tile: "平铺",
      exp_sim: "仿真树", exp_sp: "场景/图表", prop_title: "属性", th_prop: "属性", th_val: "数值",
      help_title: "仿真节点", help_desc: "点击左侧仿真树节点查看/编辑属性，右键节点可快速执行各阶段。",
      lbl_field: "标量场", out_engine: "引擎日志", btn_clear_log: "清空",
      tab_scene: "标量场景 1", tab_res: "残差曲线", tab_mon: "监视器 / 公差敏感性排序", tab_tbl: "设计研究表", tab_dyn: "动态工况",
      post_back: "← 返回求解监控", post_studio_title: "高级气动后处理工作台",
      post_studio_sub: "车辆动力学交接 (VD Bridge) · 传统 CFD 诊断 · 主机厂先进涡/尾流/模态声学分析",
      post_sec_all: "全部总览", post_sec_vd: "车辆动力学交接", post_sec_trad: "传统 CFD 诊断", post_sec_adv: "主机厂先进分析",
      post_sec_delta: "A/B 改型与 Sobolev", post_sec_coast: "赛道滑行对标", post_sec_energy: "续航与 FSAE 积分",
      post_lbl_vd_fmt: "VD 导出格式", post_fmt_all: "全部 (.car/.aer/.mat/.json)",
      post_run_all: "运行全套后处理 (Phase 1–3)", post_nav_title: "后处理分析导航", post_exports_title: "输出交付物 (Artifacts)",
      post_empty: "当前尚未运行高级后处理。点击上方“运行全套后处理 (Phase 1–3)”生成 VD 车辆动力学 AeroMap 导出 (.car/.aer/.mat)、沿程累积阻力 CD*A(x)、Liutex 涡核识别、Onorato 尾流分解、体积㶲损与 POD/DMD/Curle 模态声学结果。",
      t_geo: "几何模型", t_parts: "部件", t_ops: "操作 (自动化切割体网格)", t_cont: "连续体",
      t_pf: "物理场 1 (不可压人工压缩 + 壁面函数)", t_ps: "物理场 2 (CFRP 翼面有限元)",
      t_pw: "旋转车轮与轮罩 (RWBC / MRF / WM-IBM)", t_pc: "散热器多孔介质与 AGS / 风扇",
      t_reg: "区域与边界", t_rf: "流体域 (入口/出口/移动地面/壁面)", t_rfsi: "接口 (Wendland C2 流固耦合)",
      t_sol: "求解器 (AC-FR + Delta-SRD + 伴随)", t_sol_hw: "硬件盲测与并行调度 (Blind-Test + MPI)", t_stop: "停止准则 (最大步数 / 残差容限)",
      t_rep: "报告 (CL*A, CD*A, 气动平衡, 200N 车检)", t_mon: "监视器 (连续性, 动量, FSI 位移残差)",
      t_plt: "图表", t_pres: "残差曲线", t_pmon: "监视器 / 公差敏感性排序",
      t_sc: "场景", t_sc1: "标量场景 1 (表面云图 + 网格轮廓)",
      t_ds: "设计研究与优化", t_ds1: "设计研究 1 (气动/FSI 伴随参数化)", t_dsrep: "自动化工程报告",
      ctx_run: "执行 / 运行当前阶段", ctx_init: "初始化流场", ctx_clear: "清除解场", ctx_open: "打开视图标签", ctx_all: "运行全流程",
      btn_lang: "EN / 中文", btn_dark: "浅色", btn_light: "暗色",
      prop_suffix: "属性", res_title: "残差曲线", live_solver: "实时求解", preview_curve: "预览曲线", iter: "迭代步数",
      dyn_empty: "点击工具栏“动态工况”按钮运行 7 自由度制动点头、Skidpad 绕圆、DRS 恢复滞后与路肩流固抖振。",
      opt_group: "优化教程算例 (Optimization Tutorials)", pure_group: "流固与公差教程 (CFD / AMR Tutorials)", live_group: "当前仿真工作区",
      live_label: "fsae_pipeline (本地实时)", empty_scene: "空白仿真工作区就绪：点击工具栏“导入CAD”加载模型、“初始化/运行”启动实时仿真，或从“教程(Tutorials)”打开示例。",
    },
    en: {
      menu_file: "File", menu_edit: "Edit", menu_mesh: "Mesh",
      menu_solution: "Solution", menu_tools: "Tools", menu_window: "Window", menu_tutorials: "Tutorials", menu_help: "Help",
      act_new: "New Live Simulation", act_import: "Import CAD (CATPart / STL / OBJ)...", lbl_showcase: "Built-in Tutorials",
      act_report: "Export Engineering Report", act_find: "Find in Tree...", act_expand: "Expand All Tree Nodes",
      act_collapse: "Collapse Tree Nodes", act_reset: "Reset Simulation", act_mesh: "Generate Cut-Cell Mesh (2:1)",
      act_prep: "Execute CAD + Mesh + FSI Prep", act_clear: "Clear Solution", act_init: "Initialize Solution",
      act_step: "Step Active Stage", act_run_all: "Run Full Pipeline", act_tol: "Run Adjoint / Workshop Tolerance",
      act_opt: "Run FSI-AD Design Study", act_dyn: "Run Dynamic Maneuvers (Braking / Skidpad / DRS / Curb)",
      act_open_res: "Open Residuals Plot", act_open_mon: "Open Monitor / Tornado Plot",
      act_open_tbl: "Open Design Table", act_post: "Run Advanced Post-Processing Suite",
      act_post_page: "Open Post-Processing Studio",
      act_single: "Single Tab Workspace", act_tile: "Tile Scene + Plot Side-by-Side",
      act_theme: "Toggle Light / Dark Chrome", act_cam_reset: "Reset 3D Camera", act_about: "About IntellAero-FSAE Studio",
      tb_import: "Import CAD", tb_run: "Run", tb_dynamic: "Dynamic", tb_post: "Post-Proc", tb_post_studio: "Post Studio ↗", tb_iso: "Iso", tb_wire: "Mesh",
      bg_sky: "Sky Gradient", bg_white: "White", bg_dark: "Dark Slate",
      tb_scene: "Scene", tb_res: "Residuals", tb_plot: "Plot", tb_table: "Table", tb_dynamic_tab: "Dynamic", tb_tile: "Tile",
      exp_sim: "Simulation", exp_sp: "Scene/Plot", prop_title: "Properties", th_prop: "Property", th_val: "Value",
      help_title: "Simulation Node", help_desc: "Select any node in the Simulation Tree to inspect or edit properties. Right-click nodes for workflow actions.",
      lbl_field: "Scalar Field", out_engine: "Engine", btn_clear_log: "Clear",
      tab_scene: "Scalar Scene 1", tab_res: "Residuals", tab_mon: "Monitor / Tornado", tab_tbl: "Design Table", tab_dyn: "Dynamic",
      post_back: "← Back to Solver Monitor", post_studio_title: "OEM & FSAE Post-Processing Studio",
      post_studio_sub: "Vehicle Dynamics Handoff (VD Bridge) · Traditional CFD · Liutex / Onorato / Modal Aero-Acoustics",
      post_sec_all: "Overview", post_sec_vd: "VD Bridge", post_sec_trad: "Traditional CFD", post_sec_adv: "OEM Advanced CFD",
      post_sec_delta: "A/B Delta & Sobolev", post_sec_coast: "Track Coastdown", post_sec_energy: "EV Range & FSAE LTS",
      post_lbl_vd_fmt: "VD Format", post_fmt_all: "All (.car/.aer/.mat/.json)",
      post_run_all: "Run Post-Processing Suite (Phase 1–3)", post_nav_title: "Analysis Pillars", post_exports_title: "Exported Artifacts",
      post_empty: "No post-processing results yet. Click <strong>Run Post-Processing Suite (Phase 1–3)</strong> above to generate VD AeroMaps (.car/.aer/.mat), Cumulative CD*A(x), Liutex cores, Onorato wake drag, Exergy & POD/DMD/Curle acoustics.",
      t_geo: "Geometry", t_parts: "Parts", t_ops: "Operations (Automated Cut-Cell)", t_cont: "Continua",
      t_pf: "Physics 1 (Incompressible AC + WallLaw)", t_ps: "Physics 2 (CFRP Wing FEM)",
      t_pw: "Rotating Wheels & Wheelhouse (RWBC / MRF / WM-IBM)", t_pc: "Porous Radiator, AGS & Fan",
      t_reg: "Regions", t_rf: "Fluid (Inlet, Outlet, MovingGround, WingWall)", t_rfsi: "Interfaces (Wendland C2 FSI Wetted)",
      t_sol: "Solvers (AC-FR + Delta-SRD + Adjoint)", t_sol_hw: "Blind-Test Hardware & MPI Scheduler", t_stop: "Stopping Criteria (Max Steps / Tol)",
      t_rep: "Reports (CL*A, CD*A, %Front, 200N Pad)", t_mon: "Monitors (Continuity, Momentum, FSI_du)",
      t_plt: "Plots", t_pres: "Residuals", t_pmon: "Monitor / Tolerance Tornado",
      t_sc: "Scenes", t_sc1: "Scalar Scene 1 (Scalar + Outline)",
      t_ds: "Design Studies", t_ds1: "Design Study 1 (FSI-AD Shape + Stiffness)", t_dsrep: "Automated Engineering Report",
      ctx_run: "Execute / Run Stage", ctx_init: "Initialize Solution", ctx_clear: "Clear Solution", ctx_open: "Open Tab", ctx_all: "Run Full Pipeline",
      btn_lang: "中文 / EN", btn_dark: "Light", btn_light: "Dark",
      prop_suffix: "Properties", res_title: "Residuals", live_solver: "Live Solver", preview_curve: "Preview Curve", iter: "Iteration",
      dyn_empty: "Click <strong>Dynamic</strong> on the toolbar (or Solution &rarr; Run Dynamic Maneuvers) to run 7-DOF Braking Dive, Skidpad Cornering, DRS Recovery Lag, and Curb Buffeting FSI.",
      opt_group: "Optimization Tutorials", pure_group: "CFD & Tolerance Tutorials", live_group: "Active Simulation",
      live_label: "fsae_pipeline (Live CPU)", empty_scene: "Blank workspace ready: Import CAD, click Initialize/Run to start a live simulation, or load a case from Tutorials.",
    },
  };

  const PROP_LABELS_ZH = {
    clearance: "前翼离地间隙", level: "八叉树加密层级", mesh_mode: "离散求解模式", fr_order: "FR 多项式阶数",
    speed: "来流与移动地面速度", ground_bc: "地面边界条件", turb_model: "湍流模型",
    time_scheme: "时间推进格式", rkc_stages: "RKC2 Chebyshev 阶数", pmg_enabled: "FAS p-多重网格",
    dual_time_dt: "BDF2 双时间物理步长", lts_enabled: "分桶自适应局部时间步 (LTS)", lts_order: "LTS RK 阶数",
    lts_rebucket_interval: "LTS 动态重分桶周期", lts_flow_aware: "LTS 流场自适应重分桶",
    wafr_enabled: "WAFR 无矩阵权重质量算子", adjoint_mode: "伴随求解模式", revolve_slots: "Revolve 检查点槽位数",
    E0: "等效碳纤维弹性模量", diff_mode: "自动微分开关", maxiter: "最大优化迭代次数",
    cad_region: "CAD 目标区域", cad_opt_mode: "CAD 参数化模式", linear_solver: "伴随线性求解器",
    opt_recipe: "优化配方护栏 (Recipe)", opt_strategy: "优化策略 (SQP/EGO/A面云图)",
    wad_mode: "横风加权阻力模式 (WAD)", max_step_mm: "信任域单步最大位移",
    wheel_model: "旋转车轮模型", wheel_radius: "车轮外半径", wheel_width: "轮胎断面宽度",
    ags_opening: "主动进气格栅开度", fan_rpm: "电子扇转速", radiator_D: "散热器粘性阻力系数 D",
    radiator_F: "散热器惯性阻力系数 F", residual_interval: "残差检查步长", max_steps: "最大求解步数",
  };

  const NODE_PROP_KEYS = {
    geometry: ["clearance"],
    parts: ["clearance"],
    ops: ["mesh_mode", "fr_order", "level"],
    phys_fluid: ["speed", "ground_bc", "turb_model"],
    phys_solid: ["E0"],
    phys_wheel: ["wheel_model", "wheel_radius", "wheel_width"],
    phys_cooling: ["ags_opening", "fan_rpm", "radiator_D", "radiator_F"],
    solvers: [
      "diff_mode",
      "time_scheme",
      "rkc_stages",
      "pmg_enabled",
      "dual_time_dt",
      "lts_enabled",
      "lts_order",
      "lts_rebucket_interval",
      "lts_flow_aware",
      "wafr_enabled",
      "max_steps",
      "residual_interval",
    ],
    sol_hw: ["residual_interval"],
    stopping: ["max_steps", "residual_interval"],
  };

  const COOL_BLIND_LABELS = {
    name: { zh: "核心名称", en: "Core Name" },
    m_dot_air_kg_s: { zh: "冷却空气质量流量 (kg/s)", en: "Air Mass Flow (kg/s)" },
    v_mean_m_s: { zh: "平均迎面风速 (m/s)", en: "Mean Face Velocity (m/s)" },
    uniformity_gamma: { zh: "Weltens 均匀度 gamma", en: "Weltens Uniformity gamma" },
    Q_kW: { zh: "散热量 Q (kW)", en: "Heat Rejection Q (kW)" },
    SD_W_per_K: { zh: "比散热量 SD (W/K)", en: "Specific Dissipation SD (W/K)" },
    T_c_out_C: { zh: "冷却液出口温度 (°C)", en: "Coolant Outlet Temp (°C)" },
    n_core_cells: { zh: "核心网格单元数", en: "Core Cell Count" },
    ags_open_fraction: { zh: "AGS 格栅开度", en: "AGS Opening" },
    fan_rpm: { zh: "电子扇转速 (rpm)", en: "Fan Speed (rpm)" },
    radiator_D: { zh: "Darcy D (1/m²)", en: "Darcy D (1/m²)" },
    radiator_F: { zh: "Forchheimer F (1/m)", en: "Forchheimer F (1/m)" },
    cooling_drag_cda_est: { zh: "冷却阻力估算 CD*A (m²)", en: "Est. Cooling Drag CD*A (m²)" },
    device: { zh: "盲测计算设备", en: "Probed Device" },
    scheduler_source: { zh: "调度策略来源", en: "Scheduler Source" },
    precision: { zh: "求解混合精度", en: "Solver Precision" },
    extension_precision: { zh: "扩展算子精度", en: "Ext Kernel Precision" },
    fp64_to_fp32_ratio: { zh: "实测 FP64/FP32 比值", en: "Measured FP64/FP32 Ratio" },
    cpu_triad_gb_s: { zh: "CPU Triad 带宽 (GB/s)", en: "CPU Triad BW (GB/s)" },
    gpu_triad_gb_s: { zh: "GPU 显存带宽 (GB/s)", en: "GPU Triad BW (GB/s)" },
    gpu_vram_mib: { zh: "GPU 显存容量", en: "GPU VRAM" },
    mpi_size: { zh: "MPI 进程数", en: "MPI Ranks" },
    recommended_residual_interval: { zh: "推荐残差同步步长", en: "Recommended Res Interval" },
    cache_hit: { zh: "盲测缓存命中", en: "Blind Cache Hit" },
  };

  const state = {
    catalog: [],
    pipeline: null,
    activeCaseId: "live_pipeline",
    activeCase: null,
    selectedNodeId: "root",
    selectedNodeLabel: null,
    selectedStageId: "import_cad",
    collapsed: new Set(),
    explorerTab: "simulation",
    page: "solver",
    postSection: "all",
    activeTab: "scene",
    tiled: false,
    outTab: "solver",
    activeField: "Cp",
    wireframe: false,
    wireframeOnly: false,
    lang: localStorage.getItem("ia_lang") || "zh",
    dark: localStorage.getItem("ia_theme") === "dark",
    sceneBg: localStorage.getItem("ia_theme") === "dark" ? "dark" : "sky",
    showScalar: true,
    showOutline: true,
    cam: { yaw: -0.62, pitch: 0.42, zoom: 1.0 },
    dragging: false,
    lastMouse: { x: 0, y: 0 },
    postError: {},
    _deltaScale: 0.94,
    _sobolevRad: 0.08,
    _coastMode: "single",
    _coastMass: 270,
    _coastAref: 1.10,
    _evCycle: "wltc",
    _evCd: 0.255,
    _evPack: 80,
    _fsaeCla: 3.30,
    _fsaeCda: 1.35,
  };

  function tr(key) {
    return (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
  }

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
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
    propError: document.getElementById("propError"),
    propBody: document.getElementById("propBody"),
    toastBox: document.getElementById("toastBox"),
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
    statusKernel: document.getElementById("statusKernel"),
    statusMsg: document.getElementById("statusMsg"),
    btnLangToggle: document.getElementById("btnLangToggle"),
    btnThemeToggle: document.getElementById("btnThemeToggle"),
    bgSelector: document.getElementById("bgSelector"),
    solverPage: document.getElementById("solverPage"),
    postStudioPage: document.getElementById("postStudioPage"),
    btnOpenPostPage: document.getElementById("btnOpenPostPage"),
    postNav: document.getElementById("postNav"),
    postExportsList: document.getElementById("postExportsList"),
    postMainCanvas: document.getElementById("postMainCanvas"),
    postVdFormat: document.getElementById("postVdFormat"),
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
    if (state.page === "post") renderPostStudioPage();
    else renderWorkspace();
  }

  let _toastTimer = null;
  function showToast(msg, isError = false) {
    if (!els.toastBox) return;
    els.toastBox.textContent = msg;
    els.toastBox.className = `toast-box ${isError ? "" : "info"}`.trim();
    clearTimeout(_toastTimer);
    _toastTimer = setTimeout(() => {
      if (els.toastBox) els.toastBox.classList.add("hidden");
    }, isError ? 5500 : 3000);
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
    if (els.statusBackend && state.pipeline) {
      els.statusBackend.textContent = `${state.lang === "zh" ? "后端" : "Backend"}: ${state.pipeline.backend}`;
    }
    if (state.pipeline) {
      state.selectedNodeLabel = null;
      populateCaseSelector();
      refreshAll();
      if (state.page === "post") renderPostStudioPage();
      else renderWorkspace();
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
      els.statusMesh.textContent = "Mesh: —";
      els.sceneTimeLabel.textContent = state.activeCaseId === "live_pipeline" ? tr("live_label") : (state.activeCase?.title || "Scene");
      updateColorbar(-1, 1, "Cp");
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
    if (state.activeField.startsWith("Zone")) {
      minV = 0;
      maxV = 2;
    } else {
      if (!isFinite(minV)) { minV = -1; maxV = 1; }
      if (Math.abs(maxV - minV) < 1e-12) { minV -= 0.5; maxV += 0.5; }
    }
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
      if (state.showScalar && !state.wireframeOnly) {
        ctx.fillStyle = `rgb(${Math.round(rgb[0] * item.shade)},${Math.round(rgb[1] * item.shade)},${Math.round(rgb[2] * item.shade)})`;
        ctx.fill();
      }
      if (state.wireframe || state.wireframeOnly || state.showOutline) {
        ctx.strokeStyle = (state.wireframe || state.wireframeOnly)
          ? (state.sceneBg === "dark" ? "rgba(226,232,240,0.55)" : "rgba(15,23,42,0.68)")
          : "rgba(15,23,42,0.25)";
        ctx.lineWidth = (state.wireframe || state.wireframeOnly) ? 0.85 : 0.4;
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
    let minRes = 1e-6;
    rows.forEach((r) => {
      keys.forEach((item) => {
        const v = Number(r[item.k]);
        if (isFinite(v) && v > 0 && v < minRes) minRes = v;
      });
    });
    const minExp = Math.max(-16, Math.min(-6, Math.floor(Math.log10(minRes)) - 1));
    const spanExp = Math.max(6, -minExp);
    let grid = "";
    const stepExp = spanExp > 10 ? 2 : 1;
    for (let e = minExp; e <= 0; e += stepExp) {
      const y = pT + ((0 - e) / spanExp) * iH;
      grid += `<line x1="${pL}" y1="${y}" x2="${W - pR}" y2="${y}" stroke="${tc.grid}" stroke-dasharray="3,3"/>`;
      grid += `<text x="${pL - 6}" y="${y + 4}" font-size="10" fill="${tc.sub}" text-anchor="end">1e${e}</text>`;
    }
    const curves = keys.map((item, idx) => {
      const validPts = rows
        .map((r, i) => ({ raw: r[item.k], i }))
        .filter((p) => p.raw !== null && p.raw !== undefined && isFinite(Number(p.raw)));
      const pts = validPts.map(({ raw, i }) => {
        const x = pL + (rows.length === 1 ? iW / 2 : (i / (rows.length - 1)) * iW);
        const lv = Math.max(minExp, Math.min(0, Math.log10(Math.max(Number(raw), Math.pow(10, minExp)))));
        const y = pT + ((0 - lv) / spanExp) * iH;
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
    const plots = [];
    if (state.activeCaseId === "live_pipeline") {
      const opt = state.pipeline?.optimization, tol = state.pipeline?.tolerance;
      if (opt && opt.history && opt.history.length) {
        plots.push({ title: state.lang === "zh" ? "伴随优化目标监视 (CL*A)" : "FSI-AD Optimization Monitor (CL*A)", kind: "line", series: [{ values: opt.history.map((h) => h.objective) }] });
      }
      if (tol && tol.tornado && tol.tornado.length) {
        plots.push({ title: state.lang === "zh" ? "公差敏感性排序 (1-sigma %)" : "Tolerance Sensitivity Ranking (1-sigma %)", kind: "bar", labels: tol.tornado.map((r) => r.name), series: [{ values: tol.tornado.map((r) => r.cla_1sigma_pct) }] });
      }
    } else if (state.activeCase && state.activeCase.plot) {
      plots.push(state.activeCase.plot);
    }
    if (!plots.length) {
      els.plotCanvasHost.innerHTML = `<div style="padding:16px;color:${tc.sub}">${state.lang === "zh" ? "运行求解或选择典型算例后可查看监视器 / 公差敏感性排序。" : "Run Solution or select a Showcase Case to display Monitor / Tolerance Ranking plots."}</div>`;
      return;
    }
    const W = 680, H = plots.length > 1 ? 235 : 340, pL = 70, pR = 30, pT = 36, pB = 48, iW = W - pL - pR, iH = H - pT - pB;
    els.plotCanvasHost.innerHTML = plots.map((plot) => {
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
            bars += `<rect x="${(gx + si * bw).toFixed(1)}" y="${(pT + iH - bh).toFixed(1)}" width="${(bw - 2).toFixed(1)}" height="${Math.max(bh, 2).toFixed(1)}" fill="${colors[si % 2]}"><title>${escapeHtml(lbl)}: ${v}</title></rect>`;
          });
          const short = lbl.length > 14 ? lbl.slice(0, 13) + "…" : lbl;
          bars += `<text x="${(gx + gw * 0.35).toFixed(1)}" y="${H - 16}" font-size="9.5" fill="${tc.sub}" text-anchor="middle">${escapeHtml(short)}</text>`;
        });
        return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:${H}px">
          <text x="${pL}" y="20" font-size="13" font-weight="bold" fill="${tc.text}">${escapeHtml(plot.title)}</text>
          <rect x="${pL}" y="${pT}" width="${iW}" height="${iH}" fill="none" stroke="${tc.axis}"/>
          <text x="${pL - 6}" y="${pT + 8}" font-size="10" fill="${tc.sub}" text-anchor="end">${maxV.toFixed(3)}</text>
          <text x="${pL - 6}" y="${pT + iH}" font-size="10" fill="${tc.sub}" text-anchor="end">0</text>
          ${bars}</svg>`;
      }
      const vals = (plot.series[0]?.values || []).map(Number);
      let minY = Math.min(...vals), maxY = Math.max(...vals);
      if (Math.abs(maxY - minY) < 1e-12) { minY -= 0.1; maxY += 0.1; }
      const pts = vals.map((v, i) => `${(pL + (vals.length === 1 ? iW / 2 : (i / (vals.length - 1)) * iW)).toFixed(1)},${(pT + iH - ((v - minY) / (maxY - minY)) * iH).toFixed(1)}`).join(" ");
      return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:${H}px">
        <text x="${pL}" y="20" font-size="13" font-weight="bold" fill="${tc.text}">${escapeHtml(plot.title)}</text>
        <rect x="${pL}" y="${pT}" width="${iW}" height="${iH}" fill="none" stroke="${tc.axis}"/>
        <text x="${pL - 6}" y="${pT + 8}" font-size="10" fill="${tc.sub}" text-anchor="end">${maxY.toPrecision(4)}</text>
        <text x="${pL - 6}" y="${pT + iH}" font-size="10" fill="${tc.sub}" text-anchor="end">${minY.toPrecision(4)}</text>
        <polyline fill="none" stroke="#3b82f6" stroke-width="2" points="${pts}"/>
        <text x="${pL + iW / 2}" y="${H - 12}" font-size="11" fill="${tc.sub}" text-anchor="middle">${escapeHtml(plot.x_label || tr("iter"))}</text></svg>`;
    }).join("");
  }

  function renderDesignTableTab() {
    const tc = themeColors();
    const dt = state.pipeline?.design_table || [];
    const liveKpis = state.activeCaseId === "live_pipeline" && state.pipeline?.kpis
      ? Object.entries(state.pipeline.kpis)
          .filter(([, v]) => v !== null && typeof v !== "object")
          .map(([k, v]) => ({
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
      const W = 680, H = 260, pL = 56, pR = 195, pT = 30, pB = 38, iW = W - pL - pR, iH = H - pT - pB;
      const tMax = Math.max(s[s.length - 1].t, 1e-3);
      const makeCurve = (key, color, label, idx) => {
        const vals = s.map((r) => Number(r[key] || 0));
        const rawLo = Math.min(...vals), rawHi = Math.max(...vals);
        let lo = rawLo, hi = rawHi;
        if (Math.abs(hi - lo) < 1e-9) { lo -= 0.5; hi += 0.5; }
        const pts = s.map((r, i) => `${(pL + (r.t / tMax) * iW).toFixed(1)},${(pT + iH - ((vals[i] - lo) / (hi - lo)) * iH).toFixed(1)}`).join(" ");
        const ly = pT + 14 + idx * 20;
        return `<polyline fill="none" stroke="${color}" stroke-width="1.8" points="${pts}"/>
          <line x1="${W - pR + 10}" y1="${ly}" x2="${W - pR + 24}" y2="${ly}" stroke="${color}" stroke-width="2"/>
          <text x="${W - pR + 28}" y="${ly + 3}" font-size="9.5" fill="${tc.text}">${label} [${rawLo.toFixed(1)}..${rawHi.toFixed(1)}]</text>`;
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

  function switchPage(page) {
    state.page = page === "post" ? "post" : "solver";
    const isPost = state.page === "post";
    if (els.solverPage) els.solverPage.classList.toggle("hidden", isPost);
    if (els.postStudioPage) els.postStudioPage.classList.toggle("hidden", !isPost);
    if (els.btnOpenPostPage) els.btnOpenPostPage.classList.toggle("active", isPost);
    if (isPost) renderPostStudioPage();
    else renderWorkspace();
  }

  function renderPostSidebar(p) {
    const zh = state.lang === "zh";
    const navItems = [
      { id: "all", title: tr("post_sec_all"), sub: zh ? "完整三支柱结果面板" : "Full 3-pillar dashboard" },
      { id: "vd", title: tr("post_sec_vd"), sub: zh ? "ISO 8855 轴荷 · 敏感度 · 多格式导出" : "ISO 8855 axle split & exports" },
      { id: "trad", title: tr("post_sec_trad"), sub: zh ? "沿程阻力 · y+ 校核 · Cpt · 分离油流" : "CD*A(x) · y+ · Cpt · Oil-flow" },
      { id: "advanced", title: tr("post_sec_adv"), sub: zh ? "Liutex 涡核 · Onorato · 㶲损 · POD/DMD/Curle" : "Liutex · Onorato · Exergy · Modal" },
      { id: "delta", title: tr("post_sec_delta"), sub: zh ? "A/B 瀑布拆解 · ΔCd(x) · Sobolev 光滑梯度" : "A/B Waterfall · ΔCd(x) · Sobolev H1" },
      { id: "coastdown", title: tr("post_sec_coast"), sub: zh ? "SAE J2263 滑行积分 · Linear Pot 悬架反算" : "J2263 Coastdown · Linear Pot CoP" },
      { id: "energy", title: tr("post_sec_energy"), sub: zh ? "WLTC/CLTC EV续航 · FSAE 5项积分 LTS" : "WLTC/CLTC EV Range · FSAE 5-Event LTS" },
    ];
    if (els.postNav) {
      els.postNav.innerHTML = navItems.map((it) => `
        <button class="post-nav-item ${state.postSection === it.id ? "active" : ""}" data-post-nav="${it.id}">
          ${it.title}<span class="post-nav-sub">${it.sub}</span>
        </button>`).join("");
      els.postNav.querySelectorAll("[data-post-nav]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.postSection = btn.dataset.postNav;
          renderPostStudioPage();
        });
      });
    }
    document.querySelectorAll("[data-post-section]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.postSection === state.postSection);
    });
    if (els.postExportsList) {
      const files = (p && p.files) || {};
      const entries = Object.entries(files);
      els.postExportsList.innerHTML = entries.length
        ? entries.map(([k, v]) => `<div class="post-export-row"><span class="post-export-key">${escapeHtml(k)}:</span><br/>${escapeHtml(v)}</div>`).join("")
        : `<div>${zh ? "暂无导出文件，运行后将生成 .car / .aer / .mat / .vtu。" : "No exported artifacts yet."}</div>`;
    }
  }

  function renderPostStudioPage() {
    const tc = themeColors();
    const zh = state.lang === "zh";
    const p = state.pipeline?.postprocessing;
    const sec = state.postSection;
    renderPostSidebar(p);
    if (!els.postMainCanvas) return;

    const cards = [];
    if (!p && ["all", "vd", "trad", "advanced"].includes(sec)) {
      cards.push(`
        <div class="post-empty-box">
          <h3>${tr("post_studio_title")}</h3>
          <p>${tr("post_empty")}</p>
          <button class="tb-btn tb-btn-run" id="btnPostEmptyRun">${tr("post_run_all")}</button>
        </div>`);
    }

    const showVD = p && (sec === "all" || sec === "vd");
    const showTrad = p && (sec === "all" || sec === "trad");
    const showAdv = p && (sec === "all" || sec === "advanced");
    const showDelta = sec === "delta" || (sec === "all" && state.pipeline?.delta_report);
    const showCoast = sec === "coastdown" || (sec === "all" && state.pipeline?.coastdown);
    const showEnergy = sec === "energy" || (sec === "all" && state.pipeline?.energy_lts);

    if (showVD && p.vd_bridge) {
      const vd = p.vd_bridge;
      const fileEntries = Object.entries(p.files || {});
      const dClaDhf = vd.dCLA_dhf_per_mm ?? vd.d_CLA_dhf_per_mm;
      const cSideBeta = vd.Cy_beta_per_deg ?? vd.C_side_beta_per_deg;
      cards.push(`
        <section class="post-card">
          <h3>${zh ? "一、车辆动力学交接 (Vehicle Dynamics Bridge · ISO 8855)" : "1. Vehicle Dynamics Bridge (ISO 8855)"}</h3>
          <div class="post-kpi-grid">
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "前轴下压力 CLA_f" : "Front CLA_f"}</div><div class="post-kpi-val">${vd.CLA_f} m²</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "后轴下压力 CLA_r" : "Rear CLA_r"}</div><div class="post-kpi-val">${vd.CLA_r} m²</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "俯仰气动平衡敏感度" : "Pitch Balance Sens"}</div><div class="post-kpi-val">${vd.d_pct_front_dpitch_deg} %/deg</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "前翼离地高敏感度" : "d(CLA)/dh_f"}</div><div class="post-kpi-val">${dClaDhf ?? "-"} m²/mm</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "偏航力矩导数 Cn_beta" : "Cn_beta"}</div><div class="post-kpi-val">${vd.Cn_beta_per_deg} /deg</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "横风侧向力敏感度" : "Cy_beta"}</div><div class="post-kpi-val">${cSideBeta ?? "-"} /deg</div></div>
          </div>
          <h4>${zh ? "已生成车辆动力学格式交付物" : "Exported Vehicle-Dynamics Files"}</h4>
          <table class="data-table"><thead><tr><th>${zh ? "格式标识" : "Target"}</th><th>${zh ? "输出路径" : "File Path"}</th></tr></thead>
            <tbody>${fileEntries.map(([k, v]) => `<tr><td><strong>${escapeHtml(k)}</strong></td><td>${escapeHtml(v)}</td></tr>`).join("")}</tbody>
          </table>
        </section>`);
    }

    if (showTrad && p.trad_post) {
      const tp = p.trad_post;
      const cx = tp.cumulative_x;
      const xs = cx.x_m || [], cda = cx.CDA_x || [], cla = cx.CLA_x || [], dcda = cx.dCDA_dx || [];
      let cumSvg = "";
      if (xs.length > 1) {
        const W = 760, H = 240, pL = 58, pR = 140, pT = 28, pB = 36, iW = W - pL - pR, iH = H - pT - pB;
        const x0 = xs[0], xSpan = Math.max(xs[xs.length - 1] - x0, 1e-6);
        const drawCurve = (vals, color, label, idx) => {
          let lo = Math.min(...vals), hi = Math.max(...vals);
          if (Math.abs(hi - lo) < 1e-9) { lo -= 0.1; hi += 0.1; }
          const pts = vals.map((v, i) => `${(pL + ((xs[i] - x0) / xSpan) * iW).toFixed(1)},${(pT + iH - ((v - lo) / (hi - lo)) * iH).toFixed(1)}`).join(" ");
          const ly = pT + 14 + idx * 18;
          return `<polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/>
            <line x1="${W - pR + 12}" y1="${ly}" x2="${W - pR + 30}" y2="${ly}" stroke="${color}" stroke-width="2.2"/>
            <text x="${W - pR + 35}" y="${ly + 3}" font-size="10.5" fill="${tc.text}">${label}</text>`;
        };
        const dMax = Math.max(1e-9, ...dcda.map((v) => Math.abs(v)));
        const bars = dcda.map((v, i) => {
          const bx = pL + ((xs[i] - x0) / xSpan) * iW;
          const bh = (Math.abs(v) / dMax) * iH * 0.45;
          return `<rect x="${(bx - 3).toFixed(1)}" y="${(pT + iH - bh).toFixed(1)}" width="6" height="${bh.toFixed(1)}" fill="#f59e0b" opacity="0.35"/>`;
        }).join("");
        cumSvg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:240px">
          <text x="${pL}" y="18" font-size="12.5" font-weight="bold" fill="${tc.text}">${zh ? "沿车身 X 轴气动力累积发展曲线 CD*A(x) / CL*A(x) 与局部微元 d(CD*A)/dx" : "Longitudinal Force Development CD*A(x) / CL*A(x) & d(CD*A)/dx"}</text>
          <rect x="${pL}" y="${pT}" width="${iW}" height="${iH}" fill="none" stroke="${tc.axis}"/>
          ${bars}
          ${drawCurve(cda, "#ef4444", "CD*A(x)", 0)}
          ${drawCurve(cla, "#3b82f6", "CL*A(x)", 1)}
          <rect x="${W - pR + 12}" y="${pT + 46}" width="18" height="8" fill="#f59e0b" opacity="0.5"/>
          <text x="${W - pR + 35}" y="${pT + 53}" font-size="10.5" fill="${tc.text}">|d(CD*A)/dx|</text>
          <text x="${pL + iW / 2}" y="${H - 8}" font-size="10.5" fill="${tc.sub}" text-anchor="middle">X (m)</text>
        </svg>`;
      }
      const yp = tp.yplus_qa;
      const ypBars = [
        { lbl: zh ? "粘性底层 (y+<1)" : "Viscous (y+<1)", val: Number(yp.pct_viscous_sublayer_lt_1 ?? 100 * (yp.pct_viscous_sublayer || 0)), c: "#16a34a" },
        { lbl: zh ? "缓冲层 (1..30)" : "Buffer (1..30)", val: Number(yp.pct_buffer_1_to_30 ?? 100 * (yp.pct_buffer_layer || 0)), c: "#f59e0b" },
        { lbl: zh ? "对数律 (30..300)" : "Log-law (30..300)", val: Number(yp.pct_log_law_30_to_300 ?? 100 * (yp.pct_log_law || 0)), c: "#3b82f6" },
        { lbl: zh ? "过粗 (>300)" : "Coarse (>300)", val: Number(yp.pct_gt_300 ?? 100 * (yp.pct_too_coarse || 0)), c: "#ef4444" },
      ].map((b) => `
        <div class="post-bar-row">
          <span>${b.lbl}</span>
          <div class="post-bar-track"><div class="post-bar-fill" style="width:${Math.min(100, Math.max(0, b.val)).toFixed(1)}%;background:${b.c}"></div></div>
          <span class="tabular-nums">${b.val.toFixed(1)}%</span>
        </div>`).join("");
      const comps = Object.entries(tp.component_breakdown || {}).map(([tag, c]) => {
        const cdaP = Number(c.CD_pressure_A ?? c.CDA_pressure ?? 0);
        const cdaV = Number(c.CD_viscous_A ?? c.CDA_viscous ?? 0);
        const claT = Number(c.CLA_downforce ?? c.CLA_total ?? 0);
        return `<tr><td><strong>${escapeHtml(tag)}</strong></td><td>${Number(c.CDA_total || 0).toFixed(4)}</td><td>${cdaP.toFixed(4)}</td><td>${cdaV.toFixed(4)}</td><td>${claT.toFixed(4)}</td></tr>`;
      }).join("");
      cards.push(`
        <section class="post-card">
          <h3>${zh ? "二、传统汽车 CFD 诊断 (沿程阻力 · 尾流 Cpt · y+ 校核 · 分件力贡献)" : "2. Traditional Automotive CFD Diagnostics"}</h3>
          ${cumSvg}
          <div class="post-split-2">
            <div>
              <h4>${zh ? "近壁 y+ 面积加权分布校核" : "Area-Weighted y+ Regime QA"} (mean=${yp.area_mean.toFixed(1)}, max=${yp.max.toFixed(1)})</h4>
              ${ypBars}
              <div class="post-kpi-grid" style="margin-top:8px">
                <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "尾流截面 Cpt_min" : "Wake Cpt_min"}</div><div class="post-kpi-val">${tp.wake_cpt.cpt_min.toFixed(3)}</div></div>
                <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "油流分离占比" : "Oil-flow Separation"}</div><div class="post-kpi-val">${(100 * tp.oilflow_separation_fraction).toFixed(1)}%</div></div>
              </div>
            </div>
            <div>
              <h4>${zh ? "部件气动力压差 / 粘性拆解 (m²)" : "Component Pressure vs. Viscous Breakdown (m²)"}</h4>
              <table class="data-table">
                <thead><tr><th>${zh ? "部件" : "Part"}</th><th>CD*A</th><th>${zh ? "压差阻力" : "Pressure"}</th><th>${zh ? "摩擦阻力" : "Viscous"}</th><th>CL*A</th></tr></thead>
                <tbody>${comps || `<tr><td colspan="5">-</td></tr>`}</tbody>
              </table>
            </div>
          </div>
        </section>`);
    }

    if (showAdv && p.advanced_vortex && p.wake_drag_exergy && p.modal_acoustics) {
      const vx = p.advanced_vortex, wk = p.wake_drag_exergy, ma = p.modal_acoustics;
      const profPct = Number(wk.profile_share_pct || 0);
      const indPct = Number(wk.induced_share_pct || 0);
      const podBars = (ma.pod_energy_ratio || []).map((e, idx) => `
        <div class="post-bar-row">
          <span>POD Mode ${idx + 1}</span>
          <div class="post-bar-track"><div class="post-bar-fill" style="width:${(100 * Number(e)).toFixed(1)}%;background:#6366f1"></div></div>
          <span class="tabular-nums">${(100 * Number(e)).toFixed(1)}%</span>
        </div>`).join("");
      const coreRows = (vx.top_cores || []).slice(0, 8).map((pt, i) => {
        const xyz = pt.xyz_m || pt.xyz || [0, 0, 0];
        const lmag = Number(pt.liutex_1_s ?? pt.liutex_mag ?? 0);
        return `<tr><td>#${i + 1}</td><td>[${xyz.map((v) => Number(v).toFixed(3)).join(", ")}]</td><td>${lmag.toFixed(2)}</td><td>${Number(pt.omega_r || 0).toFixed(3)}</td></tr>`;
      }).join("");
      cards.push(`
        <section class="post-card">
          <h3>${zh ? "三、主机厂先进分析 (Liutex 涡识别 · Onorato 尾流分解 · 体积㶲损 · POD/DMD/Curle)" : "3. OEM Advanced CFD (Liutex · Onorato · Exergy · Modal Acoustics)"}</h3>
          <div class="post-kpi-grid">
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "Liutex 涡核单元数" : "Liutex Core Cells"}</div><div class="post-kpi-val">${vx.core_cells}</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "峰值涡核强度 |R|" : "Peak Liutex |R|"}</div><div class="post-kpi-val">${vx.peak_liutex_1_s.toFixed(2)} 1/s</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "总体积㶲损" : "Total Exergy Loss"}</div><div class="post-kpi-val">${wk.total_exergy_W} W</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "等效气动阻力" : "Exergy Equiv Drag"}</div><div class="post-kpi-val">${wk.equivalent_drag_N} N</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "Welch PSD 峰值" : "Welch PSD Peak"}</div><div class="post-kpi-val">${ma.psd_peak_freq_hz} Hz (${ma.psd_oaspl_db} dB)</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "Curle 声功率峰值 Lw" : "Curle Peak Lw"}</div><div class="post-kpi-val">${ma.curle_peak_Lw_db} dB</div></div>
          </div>
          <h4>${zh ? "Onorato 尾流远场阻力分解 (型阻 Profile vs 诱导阻力 Induced)" : "Onorato Wake Drag Decomposition (Profile vs Induced)"}</h4>
          <div class="post-bar-row" style="grid-template-columns:160px 1fr 140px">
            <span>D_profile=${wk.D_profile_N} N</span>
            <div class="post-bar-track">
              <div class="post-bar-fill" style="width:${profPct.toFixed(1)}%;background:#ef4444" title="Profile"></div>
              <div class="post-bar-fill" style="width:${indPct.toFixed(1)}%;background:#0ea5e9" title="Induced"></div>
            </div>
            <span class="tabular-nums">D_induced=${wk.D_induced_N} N</span>
          </div>
          <div class="post-split-2">
            <div>
              <h4>${zh ? "强涡核位置表 (Omega_R >= 0.52)" : "Strongest Liutex Core Locations (Omega_R >= 0.52)"}</h4>
              <table class="data-table">
                <thead><tr><th>#</th><th>XYZ (m)</th><th>|R| (1/s)</th><th>Omega_R</th></tr></thead>
                <tbody>${coreRows || `<tr><td colspan="4">${zh ? "未检测到大于阈值的强涡核" : "No cores above threshold"}</td></tr>`}</tbody>
              </table>
            </div>
            <div>
              <h4>${zh ? "POD 模态能量谱与 DMD 主导频率" : "Snapshot POD Energy & Exact DMD Frequencies"}</h4>
              ${podBars}
              <div style="margin-top:8px;font-size:11px;color:${tc.sub}">
                <strong>Exact DMD (Hz):</strong> ${(ma.dmd_frequencies_hz || []).join(" · ") || "-"}<br/>
                <strong>${zh ? "粘性/湍流㶲损 (W)" : "Viscous / Turbulent Exergy (W)"}:</strong> ${wk.viscous_exergy_W} / ${wk.turbulent_exergy_W}
              </div>
            </div>
          </div>
        </section>`);
    }

    if (showDelta) {
      const dr = state.pipeline?.delta_report;
      const errD = state.postError.delta ? `<div class="post-error-banner">${escapeHtml(state.postError.delta)}</div>` : "";
      const wfRows = (dr?.waterfall || []).map((r) => `
        <tr><td><strong>${escapeHtml(r.part)}</strong></td><td>${Number(r.delta_Cd_p).toFixed(5)}</td><td>${Number(r.delta_Cd_f).toFixed(5)}</td><td>${Number(r.delta_Cd).toFixed(5)}</td><td>${Number(r.delta_counts).toFixed(2)}</td></tr>`
      ).join("");
      cards.push(`
        <section class="post-card">
          <h3>${zh ? "四、A/B 改型气动增量瀑布 & Sobolev H1 光滑梯度 (Phase R3)" : "4. A/B Aero Delta Waterfall & Sobolev H1 Smoothing (Phase R3)"}</h3>
          ${errD}
          <div class="post-form-row">
            <label>${zh ? "改型阻力缩放比" : "Variant Scale"}:
              <input id="inpDeltaScale" class="post-input" type="number" step="0.01" value="${state._deltaScale}" />
            </label>
            <label>${zh ? "Sobolev 光滑半径 (m)" : "Sobolev L_s (m)"}:
              <input id="inpSobolevRad" class="post-input" type="number" step="0.01" value="${state._sobolevRad}" />
            </label>
            <button class="tb-btn tb-btn-run" id="btnRunDelta">${zh ? "生成 A/B 对比与 Sobolev 分析" : "Run A/B Delta & Sobolev"}</button>
          </div>
          ${dr ? `
          <div class="post-kpi-grid">
            <div class="post-kpi-tile"><div class="post-kpi-lbl">Baseline Cd</div><div class="post-kpi-val">${Number(dr.Cd_A).toFixed(5)}</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">Variant Cd</div><div class="post-kpi-val">${Number(dr.Cd_B).toFixed(5)}</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "总阻力变化 (counts)" : "Delta Counts"}</div><div class="post-kpi-val">${Number(dr.delta_counts).toFixed(2)} cts</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "统计显著性 (>2sigma)" : "Significant (>2sigma)"}</div><div class="post-kpi-val">${dr.statistically_significant ? "YES" : "NO"}</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "Sobolev 粗糙度降低" : "Sobolev Roughness Reduction"}</div><div class="post-kpi-val">${dr.sobolev.roughness_reduction_pct}%</div></div>
          </div>
          <table class="data-table"><thead><tr><th>${zh ? "部件" : "Part"}</th><th>ΔCd_p</th><th>ΔCd_f</th><th>ΔCd</th><th>counts</th></tr></thead><tbody>${wfRows}</tbody></table>
          ` : `<p style="color:${tc.sub}">${zh ? "点击上方按钮生成分部件 ΔCd 瀑布表与表面 Sobolev 光滑度对比。" : "Click above to compute A/B component waterfall and surface Sobolev gradient smoothing."}</p>`}
        </section>`);
    }

    if (showCoast) {
      const cd = state.pipeline?.coastdown;
      const errC = state.postError.coastdown ? `<div class="post-error-banner">${escapeHtml(state.postError.coastdown)}</div>` : "";
      const isPots = state._coastMode === "pots";
      const m = cd?.metrics || {};
      const metricTiles = Object.entries(m).slice(0, 6).map(([k, v]) => `
        <div class="post-kpi-tile"><div class="post-kpi-lbl">${escapeHtml(k)}</div><div class="post-kpi-val">${typeof v === "number" ? Number(v).toPrecision(5) : escapeHtml(v)}</div></div>`
      ).join("");
      const defaultCsv = isPots
        ? (state._potsCsvDraft || "v,dx_fl,dx_fr,dx_rl,dx_rr\n12,0.0037,0.0037,0.0040,0.0040\n16,0.0051,0.0051,0.0056,0.0056\n20,0.0068,0.0068,0.0076,0.0076\n24,0.0089,0.0089,0.0100,0.0100\n28,0.0114,0.0114,0.0129,0.0129\n32,0.0143,0.0143,0.0163,0.0163")
        : (state._coastCsvDraft || "t,v,z\n0.0,32.0,0.0\n1.0,29.9,0.0\n2.0,28.1,0.0\n3.0,26.5,0.0\n4.0,25.0,0.0\n5.0,23.7,0.0\n6.0,22.5,0.0\n7.0,21.4,0.0\n8.0,20.4,0.0\n9.0,19.5,0.0");
      const potsFields = isPots ? `
          <div class="post-form-row">
            <label>k_s_f (N/m):<input id="inpPotKf" class="post-input" type="number" step="1000" value="${state._potKf || 65000}" /></label>
            <label>k_s_r (N/m):<input id="inpPotKr" class="post-input" type="number" step="1000" value="${state._potKr || 70000}" /></label>
            <label>MR_f:<input id="inpPotMrf" class="post-input" type="number" step="0.01" value="${state._potMrf || 0.95}" /></label>
            <label>MR_r:<input id="inpPotMrr" class="post-input" type="number" step="0.01" value="${state._potMrr || 0.92}" /></label>
            <label>${zh ? "簧载质量 (kg)" : "Sprung (kg)"}:<input id="inpPotMs" class="post-input" type="number" step="5" value="${state._potMs || 220}" /></label>
            <label>${zh ? "轴距 (m)" : "Wheelbase (m)"}:<input id="inpPotWb" class="post-input" type="number" step="0.05" value="${state._potWb || 1.55}" /></label>
          </div>` : "";
      cards.push(`
        <section class="post-card">
          <h3>${zh ? "五、赛道滑行积分回归 & 悬架位移计下压力反算 (Phase R4)" : "5. Track Coastdown Integral Regression & Linear Pot Inversion (Phase R4)"}</h3>
          ${errC}
          <div class="post-form-row">
            <label>${zh ? "反算模式" : "Mode"}:
              <select id="inpCoastMode" class="tb-select tb-select-xs">
                <option value="single" ${!isPots ? "selected" : ""}>Single Coastdown (CSV)</option>
                <option value="pots" ${isPots ? "selected" : ""}>Linear Pot Suspension CoP</option>
              </select>
            </label>
            <label>${zh ? "整备质量 (kg)" : "Mass (kg)"}:<input id="inpCoastMass" class="post-input" type="number" step="5" value="${state._coastMass}" /></label>
            <label>${zh ? "迎风面积 A_ref (m²)" : "A_ref (m²)"}:<input id="inpCoastAref" class="post-input" type="number" step="0.05" value="${state._coastAref}" /></label>
            <button class="tb-btn" id="btnCoastSample">${isPots ? (zh ? "填充悬架位移计示例" : "Load Sample Pot CSV") : (zh ? "填充滑行遥测 CSV" : "Load Sample CSV")}</button>
            <button class="tb-btn tb-btn-run" id="btnRunCoast">${zh ? "执行赛道对标反算" : "Run Track Validation"}</button>
          </div>
          ${potsFields}
          <textarea id="inpCoastCsv" class="post-textarea" placeholder="${isPots ? "v,dx_fl,dx_fr,dx_rl,dx_rr" : "t,v,z"}">${escapeHtml(defaultCsv)}</textarea>
          ${cd ? `<div class="post-kpi-grid">${metricTiles}</div>` : ""}
        </section>`);
    }

    if (showEnergy) {
      const elts = state.pipeline?.energy_lts;
      const errE = state.postError.energy ? `<div class="post-error-banner">${escapeHtml(state.postError.energy)}</div>` : "";
      const ev = elts?.oem_ev;
      const fs = elts?.fsae_lts;
      const dCla01 = fs ? 0.1 * Number(fs.dPts_dCLA || 0) : 0;
      const dCda01 = fs ? -0.1 * Number(fs.dPts_dCDA || 0) : 0;
      const evRows = fs?.event_points
        ? Object.entries(fs.event_points).map(([k, v]) => `<tr><td><strong>${escapeHtml(k)}</strong></td><td>${Number(v).toFixed(2)} pts</td></tr>`).join("")
        : "";
      cards.push(`
        <section class="post-card">
          <h3>${zh ? "六、EV 工况续航 (WLTC / CLTC) 与 FSAE 五项积分 LTS (Phase R4)" : "6. EV Drive-Cycle Range & FSAE 5-Event Points LTS (Phase R4)"}</h3>
          ${errE}
          <div class="post-form-row">
            <label>${zh ? "循环工况" : "Cycle"}:
              <select id="inpEvCycle" class="tb-select tb-select-xs">
                <option value="wltc" ${state._evCycle === "wltc" ? "selected" : ""}>WLTC Class 3b</option>
                <option value="cltc" ${state._evCycle === "cltc" ? "selected" : ""}>CLTC-P</option>
                <option value="120kmh" ${state._evCycle === "120kmh" ? "selected" : ""}>120 km/h Steady</option>
              </select>
            </label>
            <label>EV Cd:<input id="inpEvCd" class="post-input" type="number" step="0.005" value="${state._evCd}" /></label>
            <label>EV Pack (kWh):<input id="inpEvPack" class="post-input" type="number" step="5" value="${state._evPack}" /></label>
            <label>FSAE CL*A:<input id="inpFsaeCla" class="post-input" type="number" step="0.1" value="${state._fsaeCla}" /></label>
            <label>FSAE CD*A:<input id="inpFsaeCda" class="post-input" type="number" step="0.05" value="${state._fsaeCda}" /></label>
            <button class="tb-btn tb-btn-run" id="btnRunEnergy">${zh ? "计算续航与 FSAE 积分" : "Evaluate Range & Points"}</button>
          </div>
          ${elts ? `
          <div class="post-kpi-grid">
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${escapeHtml(ev.cycle.toUpperCase())} ${zh ? "续驶里程" : "EV Range"}</div><div class="post-kpi-val">${Number(ev.range_km).toFixed(1)} km</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "每 1 count 增程" : "km / Drag Count"}</div><div class="post-kpi-val">${Number(ev.km_per_drag_count).toFixed(3)} km</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "减阻 10 cts 省电池" : "Pack Saved / 10 cts"}</div><div class="post-kpi-val">${Number(ev.kwh_per_10_counts).toFixed(2)} kWh ($${Number(ev.usd_per_10_counts).toFixed(0)})</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">${zh ? "FSAE 动态总分" : "FSAE Total Pts"}</div><div class="post-kpi-val">${Number(fs.total_points).toFixed(2)} pts</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">+0.1 CL*A ${zh ? "积分收益" : "Gain"}</div><div class="post-kpi-val">${dCla01 >= 0 ? "+" : ""}${dCla01.toFixed(2)} pts</div></div>
            <div class="post-kpi-tile"><div class="post-kpi-lbl">-0.1 CD*A ${zh ? "积分收益" : "Gain"}</div><div class="post-kpi-val">${dCda01 >= 0 ? "+" : ""}${dCda01.toFixed(2)} pts</div></div>
          </div>
          <div class="post-split-2">
            <div><h4>${zh ? "FSAE 五项动态积分明细" : "FSAE 5-Event Points"}</h4><table class="data-table"><tbody>${evRows}</tbody></table></div>
            <div><h4>${zh ? "赛道调车建议卡" : "Trackside Setup Card"}</h4><ul style="margin:4px 0;padding-left:16px;font-size:11px">${(fs.trackside_setup_card || []).map((c) => `<li><strong>${escapeHtml(c.condition)}</strong>: ${escapeHtml(c.action)} (${c.target_cop_front_pct}%F)</li>`).join("")}</ul></div>
          </div>` : `<p style="color:${tc.sub}">${zh ? "点击上方按钮同步评估乘用车 WLTC/CLTC 电耗续航灵敏度与 FSAE 5 项动态积分收益。" : "Click above to compute OEM EV range sensitivity and FSAE 5-event points LTS."}</p>`}
        </section>`);
    }

    els.postMainCanvas.innerHTML = cards.join("");
    const bEmpty = document.getElementById("btnPostEmptyRun");
    if (bEmpty) bEmpty.addEventListener("click", () => dispatchAction("run_post_suite"));
    const bDelta = document.getElementById("btnRunDelta");
    if (bDelta) bDelta.addEventListener("click", async () => {
      try {
        state.postError.delta = null;
        state._deltaScale = Number(document.getElementById("inpDeltaScale")?.value || 0.94);
        state._sobolevRad = Number(document.getElementById("inpSobolevRad")?.value || 0.08);
        state.pipeline = (await api("/api/post/delta", "POST", { variant_scale: state._deltaScale, sobolev_radius: state._sobolevRad })).pipeline;
        renderPostStudioPage();
      } catch (err) {
        state.postError.delta = err.message;
        logEngine(`[ERROR] ${err.message}`);
        showToast(err.message, true);
        renderPostStudioPage();
      }
    });
    const selCoastMode = document.getElementById("inpCoastMode");
    if (selCoastMode) selCoastMode.addEventListener("change", () => {
      state._coastMode = selCoastMode.value;
      state.postError.coastdown = null;
      renderPostStudioPage();
    });
    const bSample = document.getElementById("btnCoastSample");
    if (bSample) bSample.addEventListener("click", () => {
      const box = document.getElementById("inpCoastCsv");
      if (!box) return;
      if (state._coastMode === "pots") {
        box.value = "v,dx_fl,dx_fr,dx_rl,dx_rr\n12,0.0037,0.0037,0.0040,0.0040\n16,0.0051,0.0051,0.0056,0.0056\n20,0.0068,0.0068,0.0076,0.0076\n24,0.0089,0.0089,0.0100,0.0100\n28,0.0114,0.0114,0.0129,0.0129\n32,0.0143,0.0143,0.0163,0.0163";
        state._potsCsvDraft = box.value;
      } else {
        box.value = "t,v,z\n0.0,34.0,0.0\n1.0,31.6,0.0\n2.0,29.5,0.0\n3.0,27.7,0.0\n4.0,26.1,0.0\n5.0,24.6,0.0\n6.0,23.3,0.0\n7.0,22.1,0.0\n8.0,21.0,0.0\n9.0,20.0,0.0\n10.0,19.1,0.0";
        state._coastCsvDraft = box.value;
      }
    });
    const bCoast = document.getElementById("btnRunCoast");
    if (bCoast) bCoast.addEventListener("click", async () => {
      const mode = document.getElementById("inpCoastMode")?.value || "single";
      const mass = Number(document.getElementById("inpCoastMass")?.value || 270);
      const aref = Number(document.getElementById("inpCoastAref")?.value || 1.10);
      const csvText = document.getElementById("inpCoastCsv")?.value || "";
      state._coastMode = mode;
      state._coastMass = mass;
      state._coastAref = aref;
      if (mode === "pots") state._potsCsvDraft = csvText;
      else state._coastCsvDraft = csvText;
      const body = { mode, mass_kg: mass, a_ref: aref, csv_text: csvText };
      if (mode === "pots") {
        state._potKf = Number(document.getElementById("inpPotKf")?.value || 65000);
        state._potKr = Number(document.getElementById("inpPotKr")?.value || 70000);
        state._potMrf = Number(document.getElementById("inpPotMrf")?.value || 0.95);
        state._potMrr = Number(document.getElementById("inpPotMrr")?.value || 0.92);
        state._potMs = Number(document.getElementById("inpPotMs")?.value || 220);
        state._potWb = Number(document.getElementById("inpPotWb")?.value || 1.55);
        Object.assign(body, {
          k_s_f: state._potKf, k_s_r: state._potKr, mr_f: state._potMrf,
          mr_r: state._potMrr, mass_sprung: state._potMs, wheelbase: state._potWb,
        });
      }
      try {
        state.postError.coastdown = null;
        state.pipeline = (await api("/api/post/coastdown", "POST", body)).pipeline;
        renderPostStudioPage();
      } catch (err) {
        state.postError.coastdown = err.message;
        if (state.pipeline) state.pipeline.coastdown = null;
        logEngine(`[ERROR] ${err.message}`);
        showToast(err.message, true);
        renderPostStudioPage();
      }
    });
    const bEnergy = document.getElementById("btnRunEnergy");
    if (bEnergy) bEnergy.addEventListener("click", async () => {
      state._evCycle = document.getElementById("inpEvCycle")?.value || "wltc";
      state._evCd = Number(document.getElementById("inpEvCd")?.value || 0.255);
      state._evPack = Number(document.getElementById("inpEvPack")?.value || 80.0);
      state._fsaeCla = Number(document.getElementById("inpFsaeCla")?.value || 3.30);
      state._fsaeCda = Number(document.getElementById("inpFsaeCda")?.value || 1.35);
      try {
        state.postError.energy = null;
        state.pipeline = (await api("/api/post/energy-lts", "POST", {
          cycle: state._evCycle, cd: state._evCd, e_pack_kwh: state._evPack,
          cla: state._fsaeCla, cda: state._fsaeCda,
        })).pipeline;
        renderPostStudioPage();
      } catch (err) {
        state.postError.energy = err.message;
        logEngine(`[ERROR] ${err.message}`);
        showToast(err.message, true);
        renderPostStudioPage();
      }
    });
  }

  function renderWorkspace() {
    const tabs = [
      { id: "scene", label: tr("tab_scene") },
      { id: "residuals", label: tr("tab_res") },
      { id: "monitor", label: tr("tab_mon") },
      { id: "design_table", label: tr("tab_tbl") },
      { id: "dynamic", label: tr("tab_dyn") },
    ];
    if (!tabs.some((t) => t.id === state.activeTab)) state.activeTab = "scene";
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
              { id: "phys_wheel", label: tr("t_pw"), ico: "ico-phys", stage: "physics_fsi", status: st.physics_fsi },
              { id: "phys_cooling", label: tr("t_pc"), ico: "ico-phys", stage: "physics_fsi", status: st.physics_fsi },
            ],
          },
          {
            id: "regions", label: tr("t_reg"), ico: "ico-reg", stage: "physics_fsi", status: st.physics_fsi,
            children: [
              { id: "reg_fluid", label: tr("t_rf"), ico: "ico-reg", stage: "physics_fsi", status: st.physics_fsi },
              { id: "reg_fsi", label: tr("t_rfsi"), ico: "ico-reg", stage: "physics_fsi", status: st.physics_fsi },
            ],
          },
          {
            id: "solvers", label: tr("t_sol"), ico: "ico-sol", stage: "solve", status: st.solve,
            children: [
              { id: "sol_hw", label: tr("t_sol_hw"), ico: "ico-sol", stage: "solve", status: st.solve },
            ],
          },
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
        <div class="tree-row ${sel}" data-node="${escapeHtml(n.id)}" data-label="${escapeHtml(n.label)}" data-stage="${escapeHtml(n.stage)}" data-tab="${escapeHtml(n.tab || "")}">
          <span class="tree-toggle ${kids.length ? "" : "leaf"}" data-tog="${escapeHtml(n.id)}">${isCol ? "+" : "−"}</span>
          <span class="node-ico ${escapeHtml(n.ico)}"></span>
          <span>${escapeHtml(n.label)}</span>
          <span class="status-dot ${escapeHtml(n.status || "idle")}"></span>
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
        state.selectedNodeLabel = row.dataset.label;
        state.selectedStageId = row.dataset.stage;
        if (row.dataset.tab) { state.activeTab = row.dataset.tab; renderWorkspace(); }
        renderExplorer();
        renderProperties(row.dataset.label);
      });
      row.addEventListener("contextmenu", (e) => {
        e.preventDefault();
        state.selectedNodeId = row.dataset.node;
        state.selectedNodeLabel = row.dataset.label;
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
    if (w1) w1.addEventListener("change", () => { state.wireframeOnly = w1.checked; renderScene(); });
  }

  const PROP_DOCS = {
    clearance: ["前翼离地间隙 / Front Ride Height", "前翼最低点至移动地面的 Z 向最小间隙 (m)。修改将自动标记切割体网格及下游阶段过期。"],
    level: ["八叉树加密层级 / Octree Level", "贴体加密的 Morton 2:1 平衡八叉树深度 (最小网格尺寸 h = L / 2^level)。"],
    mesh_mode: ["离散求解模式 / Discretization Mode", "fr_hp 为高阶 VCJH/ESFR (p >= 2) + 2:1 h/p-AMR 八叉树，fr_overset 为高阶节点重叠 FR。"],
    fr_order: ["FR 多项式阶数 / FR Polynomial Order", "Flux Reconstruction 多项式阶数 p (2..4，严格禁止 p=1 退化为低阶线性元)。"],
    speed: ["来流与移动地面速度 / Speed", "风洞入口来流速度与移动地面带速度 (+X 方向, m/s)。"],
    E0: ["等效碳纤维模量 / CFRP Modulus", "SolidSIMPAdjoint 结构有限元使用的碳纤维层合板等效弹性模量 (Pa)。"],
    diff_mode: ["自动微分开关 / AD Switch", "零开销契约：off 完全跳过伴随求解，adjoint 开启耦合流固敏感性/伴随优化。"],
    maxiter: ["最大优化迭代次数 / Max Iter", "SLSQP / L-BFGS-B 优化器最大允许迭代步数。"],
    cad_region: ["CAD 目标区域 / Target Region", "对外部整车 CAD 框选局部优化区域 (前翼/尾翼/扩散器/侧箱)。"],
    cad_opt_mode: ["CAD 参数化模式 / Param Mode", "ffd 为 3D 自由变形控制笼，rigid_rig 为连通壳体刚体攻角与缝道调节。"],
    linear_solver: ["伴随线性求解器 / Linear Solver", "auto 在大网格 (>4096 单元) 自动切换至 4x4 块 Jacobi 预条件 GMRES 迭代求解。"],
    wheel_model: ["旋转车轮模型 / Wheel Model", "rwbc 为边界旋转壁面+接地切片，mrf 为轮辋多参考系 Coriolis 源项，wm_ibm 为运动壁面函数 IBM，rotor_disk 为制动盘/辐条阻力源。"],
    wheel_radius: ["车轮外半径 / Wheel Radius", "用于旋转线速度 omega = v / R 及接地防锯齿切片高度计算 (m)。"],
    wheel_width: ["轮胎断面宽度 / Tire Width", "轮罩轴向扫描圆柱包络厚度 (m)。"],
    ags_opening: ["主动格栅开度 / AGS Opening", "0..1 区间无量纲开度；闭合降低冷却阻力同时按 1/ags^2 增大散热芯体等效阻损。"],
    fan_rpm: ["冷却电子扇转速 / Fan RPM", "三维促动盘风扇转速 (rpm)，怠速或低速过弯提供附加压升并改善 Weltens 均匀度 gamma。"],
    radiator_D: ["散热器 Darcy D", "Darcy 粘性渗透率倒数 (1/m²)，可通过台架 Δp(v) NNLS 零截距标定。"],
    radiator_F: ["散热器 Forchheimer F", "Forchheimer 惯性阻力系数 (1/m)，决定高速工况压降与局部节点隐式步长。"],
    residual_interval: ["残差同步步长 / Residual Interval", "auto 按盲测 MPI_Allreduce 延时自动选取 ≤5% 通信预算的同步步长。"],
    max_steps: ["最大求解步数 / Max Solver Steps", "稳态/伪时间推进最大迭代步数上限 (1..50000)。"],
  };

  function formatCoolBlindRow(k, v) {
    const meta = COOL_BLIND_LABELS[k];
    const lbl = meta ? (state.lang === "zh" ? meta.zh : meta.en) : k;
    let valStr = "-";
    if (k === "gpu_vram_mib" && (v === null || v === undefined)) {
      valStr = state.lang === "zh" ? "无 (CPU 模式)" : "N/A (CPU)";
    } else if (typeof v === "number") {
      valStr = Number.isInteger(v) ? String(v) : Number(v.toPrecision(4)).toString();
    } else if (v !== null && v !== undefined) {
      valStr = String(v);
    }
    return `<tr><td>${escapeHtml(lbl)}</td><td class="tabular-nums">${escapeHtml(valStr)}</td></tr>`;
  }

  function renderProperties(nodeLabel = null) {
    if (nodeLabel) state.selectedNodeLabel = nodeLabel;
    const sid = state.selectedStageId;
    const st = (state.pipeline?.stages || []).find((s) => s.stage_id === sid);
    const allProps = (state.pipeline?.properties || {})[sid] || [];
    const allowKeys = NODE_PROP_KEYS[state.selectedNodeId];
    const props = Array.isArray(allowKeys)
      ? allProps.filter((p) => allowKeys.includes(p.key))
      : allProps;
    const titleBase = state.selectedNodeLabel || sid;
    els.propHeader.textContent = `${titleBase.split("(")[0].trim()} - ${tr("prop_suffix")}`;
    const status = st ? st.status : "idle";
    els.propStatusBadge.textContent = status;
    els.propStatusBadge.className = `status-pill ${status}`;
    if (els.propError && !state._keepPropErr) els.propError.classList.add("hidden");
    state._keepPropErr = false;

    const rows = props.map((p) => {
      const lbl = state.lang === "zh" && PROP_LABELS_ZH[p.key] ? PROP_LABELS_ZH[p.key] : p.label;
      const cleanVal = p.type === "select"
        ? p.value
        : (typeof p.value === "number" ? Number(p.value.toPrecision(7)) : p.value);
      const minAttr = p.min !== undefined && p.min !== null ? `min="${p.min}"` : "";
      const maxAttr = p.max !== undefined && p.max !== null ? `max="${p.max}"` : "";
      const ctrl = p.type === "select"
        ? `<select id="prop-${sid}-${p.key}" name="${p.key}" class="prop-input" data-key="${p.key}">${p.options.map((o) => `<option value="${o}" ${String(o) === String(p.value) ? "selected" : ""}>${o}</option>`).join("")}</select>`
        : `<input id="prop-${sid}-${p.key}" name="${p.key}" class="prop-input" type="number" ${minAttr} ${maxAttr} step="${p.step || "any"}" data-key="${p.key}" value="${cleanVal}" />`;
      return `<tr data-prop="${p.key}"><td>${escapeHtml(lbl)} (${escapeHtml(p.unit)})</td><td>${ctrl}</td></tr>`;
    }).join("");
    let extra = st && st.summary ? Object.entries(st.summary).filter(([, v]) => typeof v !== "object").map(([k, v]) => `<tr><td>${escapeHtml(k)}</td><td class="tabular-nums">${typeof v === "number" && Math.abs(v) > 0 && (Math.abs(v) < 1e-3 || Math.abs(v) > 1e5) ? v.toExponential(3) : escapeHtml(v)}</td></tr>`).join("") : "";
    if (state.selectedNodeId === "phys_cooling" && state.pipeline?.cooling_summary) {
      extra += Object.entries(state.pipeline.cooling_summary).map(([k, v]) => formatCoolBlindRow(k, v)).join("");
    } else if (state.selectedNodeId === "sol_hw" && state.pipeline?.blind_hardware) {
      extra += Object.entries(state.pipeline.blind_hardware).map(([k, v]) => formatCoolBlindRow(k, v)).join("");
    }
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
          if (els.propError) els.propError.classList.add("hidden");
          const val = inp.tagName === "SELECT" ? inp.value : Number(inp.value);
          const data = await api("/api/pipeline/param", "POST", { stage_id: sid, key: inp.dataset.key, value: val });
          state.pipeline = data.pipeline;
          refreshAll();
        } catch (err) {
          logEngine(`[ERROR] ${err.message}`);
          showToast(err.message, true);
          if (els.propError) {
            els.propError.textContent = err.message;
            els.propError.classList.remove("hidden");
            state._keepPropErr = true;
          }
          renderProperties();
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
    const bh = state.pipeline?.blind_hardware;
    if (els.statusKernel && bh) {
      const bw = bh.gpu_triad_gb_s > 0 ? `${bh.gpu_triad_gb_s} GB/s GPU` : `${bh.cpu_triad_gb_s} GB/s CPU`;
      els.statusKernel.textContent = `${bh.scheduler_source || "blind_test"}: ${bh.device} · ${bw} · FP64/32=${bh.fp64_to_fp32_ratio ?? "-"} (${bh.extension_precision || "f64"})`;
    }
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
      } else if (action === "open_post_page") {
        switchPage("post");
      } else if (action === "back_to_solver") {
        switchPage("solver");
      } else if (action === "run_post_suite" || action === "run_post") {
        const fmt = els.postVdFormat ? els.postVdFormat.value : "all";
        els.statusMsg.textContent = state.lang === "zh" ? "正在运行主机厂级后处理分析..." : "Running Advanced Post-Processing Suite...";
        state.pipeline = (await api("/api/pipeline/post", "POST", { post_mode: "all", vd_format: fmt })).pipeline;
        switchPage("post");
        await selectCase("live_pipeline");
        renderPostStudioPage();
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
      showToast(err.message, true);
    }
  }

  function populateCaseSelector() {
    const visible = state.catalog.filter((c) => c.visibility !== "ci");
    const pure = visible.filter((c) => c.category === "pure_cfd");
    const opt = visible.filter((c) => c.category === "optimization");
    els.caseSelector.innerHTML = `
      <optgroup label="${escapeHtml(tr("live_group"))}"><option value="live_pipeline">${escapeHtml(tr("live_label"))}</option></optgroup>
      <optgroup label="${escapeHtml(tr("opt_group"))}">${opt.map((c) => `<option value="${escapeHtml(c.id)}">${escapeHtml(c.title)}</option>`).join("")}</optgroup>
      <optgroup label="${escapeHtml(tr("pure_group"))}">${pure.map((c) => `<option value="${escapeHtml(c.id)}">${escapeHtml(c.title)}</option>`).join("")}</optgroup>`;
    els.caseSelector.value = state.activeCaseId;
  }

  async function init() {
    const data = await api("/api/catalog");
    state.catalog = data.cases;
    state.pipeline = data.pipeline;
    populateCaseSelector();
    const visibleTutorials = state.catalog.filter((c) => c.visibility !== "ci");
    els.menuShowcaseList.innerHTML = visibleTutorials.map((c) => `<button data-load-case="${escapeHtml(c.id)}">${escapeHtml(c.title)}</button>`).join("");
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
    btn.addEventListener("click", () => {
      state.activeTab = btn.dataset.openTab;
      if (state.page !== "solver") switchPage("solver");
      else renderWorkspace();
    });
  });
  document.querySelectorAll("[data-post-section]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.postSection = btn.dataset.postSection;
      renderPostStudioPage();
    });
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
  window.addEventListener("resize", () => {
    if (state.page === "post") renderPostStudioPage();
    else renderWorkspace();
  });

  init().catch((err) => logEngine(`[ERROR] ${err.message}`));
})();
