(() => {
  const state = {
    catalog: [],
    pipeline: null,
    activeCaseId: "opt_3d_dirty_wing_fsiad",
    activeCase: null,
    selectedBranch: "geometry",
    selectedStageId: "import_cad",
    activeField: "Cp",
    wireframe: false,
    logFilter: "all",
    cam: { yaw: -0.62, pitch: 0.42, zoom: 1.0 },
    dragging: false,
    lastMouse: { x: 0, y: 0 },
  };

  const els = {
    caseSelector: document.getElementById("caseSelector"),
    stepper: document.getElementById("pipelineStepper"),
    simTree: document.getElementById("simTree"),
    treeFilter: document.getElementById("treeFilter"),
    inspectorTitle: document.getElementById("inspectorTitle"),
    inspectorBadge: document.getElementById("inspectorBadge"),
    inspectorBody: document.getElementById("inspectorBody"),
    viewportGrid: document.getElementById("viewportGrid"),
    fieldSelector: document.getElementById("fieldSelector"),
    sceneCanvas: document.getElementById("sceneCanvas"),
    triadCanvas: document.getElementById("triadCanvas"),
    hudTitle: document.getElementById("hudTitle"),
    hudMeta: document.getElementById("hudMeta"),
    cbBar: document.getElementById("cbBar"),
    cbTitle: document.getElementById("cbTitle"),
    cbMax: document.getElementById("cbMax"),
    cbMid: document.getElementById("cbMid"),
    cbMin: document.getElementById("cbMin"),
    plotTitle: document.getElementById("plotTitle"),
    plotBody: document.getElementById("plotBody"),
    kpiBody: document.getElementById("kpiBody"),
    kpiCategoryBadge: document.getElementById("kpiCategoryBadge"),
    diagBody: document.getElementById("diagBody"),
    consoleBody: document.getElementById("consoleBody"),
    statusBackend: document.getElementById("statusBackend"),
    statusMesh: document.getElementById("statusMesh"),
    statusMode: document.getElementById("statusMode"),
  };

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

  function lutColor(t, fieldName) {
    const u = Math.max(0, Math.min(1, t));
    if (fieldName.startsWith("Zone")) {
      if (u > 0.75) return [217, 56, 41];
      if (u > 0.25) return [230, 168, 23];
      return [42, 143, 92];
    }
    if (fieldName.startsWith("Displacement") || fieldName.startsWith("Tolerance")) {
      const r = Math.round(32 + 215 * Math.pow(u, 0.8));
      const g = Math.round(50 + 185 * Math.sin(Math.PI * u));
      const b = Math.round(210 * (1 - u) + 30);
      return [r, g, b];
    }
    // Cool-warm divergent colormap for Cp
    if (u < 0.5) {
      const s = u * 2;
      return [Math.round(23 + 215 * s), Math.round(109 + 130 * s), Math.round(164 + 80 * s)];
    }
    const s = (u - 0.5) * 2;
    return [Math.round(238 - 24 * s), Math.round(239 - 157 * s), Math.round(244 - 208 * s)];
  }

  function updateColorbar(minVal, maxVal, fieldName) {
    els.cbTitle.textContent = fieldName;
    els.cbMax.textContent = maxVal.toFixed(3);
    els.cbMid.textContent = ((minVal + maxVal) / 2).toFixed(3);
    els.cbMin.textContent = minVal.toFixed(3);
    if (fieldName.startsWith("Zone")) {
      els.cbBar.style.background = "linear-gradient(180deg, #d93829 0%, #e6a817 50%, #2a8f5c 100%)";
    } else if (fieldName.startsWith("Displacement") || fieldName.startsWith("Tolerance")) {
      els.cbBar.style.background = "linear-gradient(180deg, #f7a71e 0%, #64d685 50%, #2032d2 100%)";
    } else {
      els.cbBar.style.background = "linear-gradient(180deg, #d65224 0%, #eef0f4 50%, #176da4 100%)";
    }
  }

  function currentMesh() {
    if (state.activeCaseId === "live_pipeline") return state.pipeline?.mesh || null;
    return state.activeCase?.mesh || null;
  }

  function rotPoint(p, yaw, pitch) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = cy * p[0] - sy * p[1];
    const y1 = sy * p[0] + cy * p[1];
    const z1 = p[2];
    const y2 = cp * y1 - sp * z1;
    const z2 = sp * y1 + cp * z1;
    return [x1, y2, z2];
  }

  function renderTriad() {
    const ctx = els.triadCanvas.getContext("2d");
    const w = els.triadCanvas.width, h = els.triadCanvas.height;
    ctx.clearRect(0, 0, w, h);
    const cx = w / 2, cy = h / 2, r = 24;
    const axes = [
      { v: [1, 0, 0], c: "#ef4444", l: "X" },
      { v: [0, 1, 0], c: "#22c55e", l: "Y" },
      { v: [0, 0, 1], c: "#3b82f6", l: "Z" },
    ];
    axes.forEach((a) => {
      const q = rotPoint(a.v, state.cam.yaw, state.cam.pitch);
      const px = cx + r * q[0];
      const py = cy - r * q[2];
      ctx.strokeStyle = a.c;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(px, py);
      ctx.stroke();
      ctx.fillStyle = a.c;
      ctx.font = "bold 10px sans-serif";
      ctx.fillText(a.l, px + 3, py + 3);
    });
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
      ctx.fillStyle = "#94a3b8";
      ctx.font = "12px sans-serif";
      ctx.fillText("Run Stage 1 (Import CAD) or select a Showcase case.", 24, 60);
      return;
    }

    const verts = mesh.vertices;
    const tris = mesh.triangles;
    const fieldNames = Object.keys(mesh.fields || {});
    if (!fieldNames.includes(state.activeField)) {
      state.activeField = fieldNames[0] || "Cp";
    }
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
    for (let i = 0; i < verts.length; i++) {
      cx += verts[i][0]; cy += verts[i][1]; cz += verts[i][2];
    }
    cx /= verts.length; cy /= verts.length; cz /= verts.length;

    let maxSpan = 1e-6;
    const rotVerts = new Array(verts.length);
    for (let i = 0; i < verts.length; i++) {
      const p = [verts[i][0] - cx, verts[i][1] - cy, verts[i][2] - cz];
      const q = rotPoint(p, state.cam.yaw, state.cam.pitch);
      rotVerts[i] = q;
      const m = Math.max(Math.abs(q[0]), Math.abs(q[2]));
      if (m > maxSpan) maxSpan = m;
    }
    const scale = 0.38 * Math.min(W, H) * state.cam.zoom / maxSpan;
    const sx = W * 0.5, sy = H * 0.52;

    const sorted = [];
    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      const a = rotVerts[t[0]], b = rotVerts[t[1]], c = rotVerts[t[2]];
      const depth = (a[1] + b[1] + c[1]) / 3;
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      const shade = 0.58 + 0.42 * Math.abs((0.35 * nx - 0.65 * ny + 0.67 * nz) / nl);
      sorted.push({ i, depth, shade });
    }
    sorted.sort((p, q) => p.depth - q.depth);

    for (let k = 0; k < sorted.length; k++) {
      const item = sorted[k];
      const t = tris[item.i];
      const a = rotVerts[t[0]], b = rotVerts[t[1]], c = rotVerts[t[2]];
      const norm = (scalar[item.i] - minV) / (maxV - minV);
      const rgb = lutColor(norm, state.activeField);
      ctx.beginPath();
      ctx.moveTo(sx + scale * a[0], sy - scale * a[2]);
      ctx.lineTo(sx + scale * b[0], sy - scale * b[2]);
      ctx.lineTo(sx + scale * c[0], sy - scale * c[2]);
      ctx.closePath();
      if (!state.wireframe) {
        ctx.fillStyle = `rgb(${Math.round(rgb[0] * item.shade)},${Math.round(rgb[1] * item.shade)},${Math.round(rgb[2] * item.shade)})`;
        ctx.fill();
      }
      ctx.strokeStyle = state.wireframe ? `rgb(${rgb[0]},${rgb[1]},${rgb[2]})` : "rgba(15,23,42,0.35)";
      ctx.lineWidth = state.wireframe ? 0.9 : 0.45;
      ctx.stroke();
    }

    els.statusMesh.textContent = `Mesh: ${mesh.n_vertices} verts / ${mesh.n_triangles} tris`;
    els.hudTitle.textContent = state.activeCaseId === "live_pipeline" ? "Live Engineering Pipeline" : state.activeCase.title;
    els.hudMeta.textContent = `${state.activeField} · [${minV.toFixed(3)}, ${maxV.toFixed(3)}] · Orbit drag / Zoom`;
  }

  function renderPlot() {
    let plot = null;
    if (state.activeCaseId === "live_pipeline") {
      const tol = state.pipeline?.tolerance;
      const opt = state.pipeline?.optimization;
      if (opt && opt.history && opt.history.length) {
        plot = {
          title: "Live FSI-AD Optimization History (CL*A)",
          kind: "line",
          x: opt.history.map((_, i) => i),
          series: [{ name: "CL*A (m²)", values: opt.history.map((h) => h.objective) }],
        };
      } else if (tol && tol.tornado) {
        plot = {
          title: "Live Workshop Error Tornado (1-sigma %)",
          kind: "bar",
          labels: tol.tornado.map((r) => r.name),
          series: [{ name: "1-sigma |ΔCL·A| %", values: tol.tornado.map((r) => r.cla_1sigma_pct) }],
        };
      }
    } else if (state.activeCase) {
      plot = state.activeCase.plot;
    }

    if (!plot) {
      els.plotTitle.textContent = "2D PLOT";
      els.plotBody.innerHTML = '<div class="muted-label">Run Solve / Tolerance / Optimize to stream convergence and tornado charts.</div>';
      return;
    }
    els.plotTitle.textContent = plot.title;
    const W = 520, H = 260, padL = 62, padR = 20, padT = 22, padB = 46;
    const innerW = W - padL - padR, innerH = H - padT - padB;
    const colors = ["#3b82f6", "#22c55e", "#f59e0b"];

    if (plot.kind === "bar") {
      const labels = plot.labels || [];
      const series = plot.series || [];
      let maxVal = 1e-6;
      series.forEach((s) => s.values.forEach((v) => { if (Math.abs(v) > maxVal) maxVal = Math.abs(v); }));
      const groupW = innerW / Math.max(labels.length, 1);
      const barW = Math.max(8, (groupW * 0.72) / Math.max(series.length, 1));
      let bars = "";
      labels.forEach((lbl, idx) => {
        const gx = padL + idx * groupW + groupW * 0.14;
        series.forEach((s, si) => {
          const v = Number(s.values[idx] || 0);
          const bh = (Math.abs(v) / maxVal) * innerH;
          const x = gx + si * barW;
          const y = padT + innerH - bh;
          bars += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(barW - 2).toFixed(1)}" height="${Math.max(bh, 2).toFixed(1)}" fill="${colors[si % colors.length]}" rx="2"><title>${lbl}: ${v}</title></rect>`;
        });
        const short = lbl.length > 13 ? lbl.slice(0, 12) + "…" : lbl;
        bars += `<text x="${(gx + groupW * 0.36).toFixed(1)}" y="${H - 14}" font-size="9" fill="#94a3b8" text-anchor="middle">${short}</text>`;
      });
      els.plotBody.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%">
        <line x1="${padL}" y1="${padT + innerH}" x2="${W - padR}" y2="${padT + innerH}" stroke="#475569"/>
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + innerH}" stroke="#475569"/>
        <text x="${padL - 6}" y="${padT + 8}" font-size="9" fill="#94a3b8" text-anchor="end">${maxVal.toFixed(3)}</text>
        <text x="${padL - 6}" y="${padT + innerH}" font-size="9" fill="#94a3b8" text-anchor="end">0</text>
        ${bars}
      </svg>`;
      return;
    }

    const s0 = (plot.series && plot.series[0]) || { values: [] };
    const vals = s0.values.map(Number);
    if (!vals.length) return;
    let minY = Math.min(...vals), maxY = Math.max(...vals);
    if (Math.abs(maxY - minY) < 1e-12) { minY -= 0.1; maxY += 0.1; }
    const pts = vals.map((v, i) => {
      const x = padL + (vals.length === 1 ? innerW / 2 : (i / (vals.length - 1)) * innerW);
      const y = padT + innerH - ((v - minY) / (maxY - minY)) * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const circles = vals.map((v, i) => {
      const x = padL + (vals.length === 1 ? innerW / 2 : (i / (vals.length - 1)) * innerW);
      const y = padT + innerH - ((v - minY) / (maxY - minY)) * innerH;
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.5" fill="#38bdf8"><title>iter ${i}: ${v}</title></circle>`;
    }).join("");
    els.plotBody.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%">
      <line x1="${padL}" y1="${padT + innerH}" x2="${W - padR}" y2="${padT + innerH}" stroke="#475569"/>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + innerH}" stroke="#475569"/>
      <text x="${padL - 6}" y="${padT + 8}" font-size="9" fill="#94a3b8" text-anchor="end">${maxY.toPrecision(4)}</text>
      <text x="${padL - 6}" y="${padT + innerH}" font-size="9" fill="#94a3b8" text-anchor="end">${minY.toPrecision(4)}</text>
      <polyline fill="none" stroke="#3b82f6" stroke-width="2" points="${pts.join(" ")}"/>
      ${circles}
      <text x="${W / 2}" y="${H - 12}" font-size="10" fill="#94a3b8" text-anchor="middle">${plot.x_label || "Iteration"}</text>
    </svg>`;
  }

  function renderKPIs() {
    let cards = [];
    if (state.activeCaseId === "live_pipeline") {
      els.kpiCategoryBadge.textContent = "Live Pipeline";
      const k = state.pipeline?.kpis;
      if (k) {
        cards = [
          { name: "CL*A", value: Number(k["CL*A"]).toFixed(4), unit: "m²" },
          { name: "CD*A", value: Number(k["CD*A"]).toFixed(4), unit: "m²" },
          { name: "L/D", value: Number(k["L/D"]).toFixed(3), unit: "-" },
          { name: "%Front", value: Number(k["%Front"]).toFixed(2), unit: "%" },
        ];
      }
    } else if (state.activeCase) {
      els.kpiCategoryBadge.textContent = state.activeCase.category === "optimization" ? "FSI-AD Optimization" : "Pure CFD";
      cards = state.activeCase.kpis || [];
    }
    if (!cards.length) {
      els.kpiBody.innerHTML = '<div class="muted-label">No solved KPIs yet. Click Run All or select a Showcase case.</div>';
      return;
    }
    els.kpiBody.innerHTML = `<div class="kpi-grid">${cards.map((c) => `
      <div class="kpi-card">
        <div class="kpi-name">${c.name}</div>
        <div class="kpi-val">${c.value}</div>
        <div class="kpi-unit">${c.unit || ""}</div>
      </div>`).join("")}</div>`;
  }

  function renderDiagnostics() {
    const stages = state.pipeline?.stages || [];
    const rows = stages.map((s) => `
      <tr>
        <td><span class="dot ${s.status}"></span> ${s.label}</td>
        <td>${s.status}</td>
        <td class="tabular-nums">${s.elapsed_s ? s.elapsed_s.toFixed(2) + " s" : "—"}</td>
      </tr>`).join("");
    els.diagBody.innerHTML = `<table class="prop-table"><thead><tr><th align="left">Stage</th><th align="left">Status</th><th align="left">Time</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  const SHORT_STEP_LABELS = {
    import_cad: "1. CAD",
    cutcell_mesh: "2. Cut-Cell",
    physics_fsi: "3. Physics",
    solve: "4. Solve",
    aeromap_tolerance: "5. Tolerance",
    fsi_ad_optimize: "6. FSI-AD",
    report: "7. Report",
  };

  function renderStepper() {
    const stages = state.pipeline?.stages || [];
    els.stepper.innerHTML = stages.map((s) => `
      <button class="step-pill ${state.selectedStageId === s.stage_id ? "active" : ""}" data-stage="${s.stage_id}" title="${s.label}">
        <span class="dot ${s.status}"></span>
        <span>${SHORT_STEP_LABELS[s.stage_id] || s.label}</span>
      </button>`).join("");
    els.stepper.querySelectorAll(".step-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedStageId = btn.dataset.stage;
        renderStepper();
        renderInspector();
      });
    });
  }

  function renderTree() {
    const tree = state.pipeline?.tree || [];
    const q = els.treeFilter.value.trim().toLowerCase();
    els.simTree.innerHTML = tree.map((b) => {
      const children = (b.children || []).filter((c) => !q || c.label.toLowerCase().includes(q) || b.label.toLowerCase().includes(q));
      if (q && !children.length && !b.label.toLowerCase().includes(q)) return "";
      const sel = state.selectedBranch === b.id ? "selected" : "";
      return `<div class="tree-branch">
        <div class="tree-row ${sel}" data-branch="${b.id}" data-stage="${b.stage_id}">
          <span class="dot ${b.status}"></span><strong>${b.label}</strong>
        </div>
        <div class="tree-children">${children.map((c) => `
          <div class="tree-row" data-branch="${b.id}" data-stage="${c.stage_id}">
            <span class="dot ${c.status}"></span><span>${c.label}</span>
          </div>`).join("")}
        </div>
      </div>`;
    }).join("");
    els.simTree.querySelectorAll(".tree-row").forEach((row) => {
      row.addEventListener("click", () => {
        state.selectedBranch = row.dataset.branch;
        state.selectedStageId = row.dataset.stage;
        renderTree();
        renderStepper();
        renderInspector();
      });
    });
  }

  function renderInspector() {
    const sid = state.selectedStageId;
    const st = (state.pipeline?.stages || []).find((x) => x.stage_id === sid);
    const props = (state.pipeline?.properties || {})[sid] || [];
    els.inspectorTitle.textContent = (st ? st.label : sid).toUpperCase();
    const status = st ? st.status : "idle";
    els.inspectorBadge.textContent = status;
    els.inspectorBadge.className = `badge badge-${status === "converged" ? "converged" : status === "out_of_date" ? "out_of_date" : status === "error" ? "error" : "info"}`;

    const rowsHtml = props.map((p) => {
      let ctrl = "";
      if (p.type === "select") {
        ctrl = `<select id="prop-${sid}-${p.key}" name="${p.key}" class="prop-input" data-key="${p.key}">${p.options.map((o) => `<option value="${o}" ${o === p.value ? "selected" : ""}>${o}</option>`).join("")}</select>`;
      } else {
        ctrl = `<input id="prop-${sid}-${p.key}" name="${p.key}" class="prop-input" type="number" step="${p.step || "any"}" data-key="${p.key}" value="${p.value}" />`;
      }
      return `<tr><td class="prop-key">${p.label}<span class="unit-tag">${p.unit}</span></td><td>${ctrl}</td></tr>`;
    }).join("");

    const summary = st && st.summary ? Object.entries(st.summary).filter(([, v]) => typeof v !== "object").map(([k, v]) => `<tr><td class="prop-key">${k}</td><td class="tabular-nums">${v}</td></tr>`).join("") : "";
    els.inspectorBody.innerHTML = `<table class="prop-table">${rowsHtml}${summary}</table>`;
    els.inspectorBody.querySelectorAll(".prop-input").forEach((inp) => {
      inp.addEventListener("change", async () => {
        try {
          const val = inp.tagName === "SELECT" ? inp.value : Number(inp.value);
          const data = await api("/api/pipeline/param", "POST", { stage_id: sid, key: inp.dataset.key, value: val });
          state.pipeline = data.pipeline;
          refreshPipelineUI();
        } catch (err) {
          appendConsole("error", err.message);
        }
      });
    });
  }

  function renderConsole() {
    const logs = state.pipeline?.logs || [];
    const f = state.logFilter;
    const shown = logs.filter((l) => f === "all" || l.level === f);
    els.consoleBody.innerHTML = shown.map((l) => `<div class="log-line ${l.level}">[${l.level.toUpperCase()}] ${l.message}</div>`).join("");
    els.consoleBody.scrollTop = els.consoleBody.scrollHeight;
  }

  function appendConsole(level, message) {
    if (state.pipeline) {
      state.pipeline.logs.push({ level, message });
      renderConsole();
    }
  }

  function updateFieldOptions() {
    const mesh = currentMesh();
    const names = Object.keys((mesh && mesh.fields) || { Cp: [] });
    if (!names.includes(state.activeField)) state.activeField = names[0];
    els.fieldSelector.innerHTML = names.map((n) => `<option value="${n}" ${n === state.activeField ? "selected" : ""}>${n}</option>`).join("");
  }

  function refreshPipelineUI() {
    renderStepper();
    renderTree();
    renderInspector();
    renderDiagnostics();
    renderConsole();
    if (state.activeCaseId === "live_pipeline") {
      updateFieldOptions();
      renderScene();
      renderPlot();
      renderKPIs();
    }
  }

  async function selectCase(caseId) {
    state.activeCaseId = caseId;
    if (caseId === "live_pipeline") {
      els.statusMode.textContent = "Live 7-Stage Pipeline";
      refreshPipelineUI();
      return;
    }
    const data = await api(`/api/case/${encodeURIComponent(caseId)}`);
    state.activeCase = data.case;
    els.statusMode.textContent = `${data.case.category.toUpperCase()} · ${data.case.hardware}`;
    updateFieldOptions();
    renderScene();
    renderPlot();
    renderKPIs();
  }

  async function init() {
    const data = await api("/api/catalog");
    state.catalog = data.cases;
    state.pipeline = data.pipeline;
    const pure = state.catalog.filter((c) => c.category === "pure_cfd");
    const opt = state.catalog.filter((c) => c.category === "optimization");
    els.caseSelector.innerHTML = `
      <optgroup label="FSI-AD Optimization Showcases">
        ${opt.map((c) => `<option value="${c.id}">${c.title}</option>`).join("")}
      </optgroup>
      <optgroup label="Pure CFD / FSI / Tolerance Showcases">
        ${pure.map((c) => `<option value="${c.id}">${c.title}</option>`).join("")}
      </optgroup>
      <optgroup label="Interactive Engineering Pipeline">
        <option value="live_pipeline">Live 7-Stage Pipeline (CPU)</option>
      </optgroup>`;
    els.caseSelector.value = state.activeCaseId;
    els.statusBackend.textContent = `Backend: ${state.pipeline.backend}`;
    refreshPipelineUI();
    await selectCase(state.activeCaseId);
  }

  // Event wiring
  els.caseSelector.addEventListener("change", () => selectCase(els.caseSelector.value));
  els.treeFilter.addEventListener("input", renderTree);
  els.fieldSelector.addEventListener("change", () => { state.activeField = els.fieldSelector.value; renderScene(); });
  document.getElementById("btnWireframe").addEventListener("click", (e) => {
    state.wireframe = !state.wireframe;
    e.currentTarget.classList.toggle("active", state.wireframe);
    renderScene();
  });
  document.getElementById("btnTheme").addEventListener("click", () => {
    document.body.classList.toggle("theme-light");
  });
  document.getElementById("btnToggleConsole").addEventListener("click", (e) => {
    const rp = document.querySelector(".right-pane");
    const collapsed = rp.classList.toggle("console-collapsed");
    e.currentTarget.textContent = collapsed ? "Expand" : "Collapse";
    renderScene();
  });
  document.querySelectorAll("[data-layout]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-layout]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      els.viewportGrid.className = `viewport-grid layout-${btn.dataset.layout}`;
      renderScene();
    });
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
  document.querySelectorAll("[data-log-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-log-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.logFilter = btn.dataset.logFilter;
      renderConsole();
    });
  });
  document.getElementById("btnRunStage").addEventListener("click", async () => {
    els.statusMode.textContent = `Running ${state.selectedStageId}...`;
    try {
      const data = await api("/api/pipeline/run", "POST", { from_stage: state.selectedStageId, to_stage: state.selectedStageId });
      state.pipeline = data.pipeline;
      els.caseSelector.value = "live_pipeline";
      await selectCase("live_pipeline");
    } catch (err) {
      appendConsole("error", err.message);
    }
  });
  document.getElementById("btnRunAll").addEventListener("click", async () => {
    els.statusMode.textContent = "Running full 7-stage pipeline...";
    try {
      const data = await api("/api/pipeline/run", "POST", {});
      state.pipeline = data.pipeline;
      els.caseSelector.value = "live_pipeline";
      await selectCase("live_pipeline");
    } catch (err) {
      appendConsole("error", err.message);
    }
  });
  document.getElementById("btnReset").addEventListener("click", async () => {
    const data = await api("/api/pipeline/reset", "POST", {});
    state.pipeline = data.pipeline;
    refreshPipelineUI();
  });

  els.sceneCanvas.addEventListener("mousedown", (e) => {
    state.dragging = true;
    state.lastMouse = { x: e.clientX, y: e.clientY };
  });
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
  window.addEventListener("resize", renderScene);

  init().catch((err) => appendConsole("error", err.message));
})();
