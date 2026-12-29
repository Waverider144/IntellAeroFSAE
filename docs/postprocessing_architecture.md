# IntellAero-FSAE 后处理模块工程架构蓝图（对标汽车主机厂与方程式赛车标准）

本文档整理自汽车主机厂（Porsche / BMW / Mercedes / Audi / Toyota / Tesla）及 F1 / Formula Student 工程团队的空气动力学 CFD 后处理实践，作为 `IntellAero-FSAE` 下一阶段 `src/fsae_aero/post/` 模块的开发规范，涵盖三大支柱：**车辆动力学快速交接工具**、**传统汽车 CFD 诊断工具** 与 **先进涡识别/尾流分解/模态噪声工具**。

---

## 一、车辆动力学部门快速交接工具（`src/fsae_aero/post/vd_bridge.py`）

将离散多姿态 CFD 数据转化为车辆动力学（VD）仿真器可直接消费的标准化查表与敏感性指标。

### 1.1 标准化内部数据契约（`AeroMapTable`）
以统一姿态坐标 $\mathbf{q} = (h_f, h_r, \beta, \phi)$（前/后离地间隙 `mm`、偏航/侧滑角 `deg`、侧倾角 `deg`）及 ISO 8855 坐标系（$+X$ 向前、$+Y$ 向左、$+Z$ 向上）作为规范中枢：

```json
{
  "schema_version": "1.0",
  "coord_system": "ISO_8855",
  "ref_length_L_m": 1.55,
  "ref_area_A_m2": 1.10,
  "axes": { "h_f_mm": [20, 30, 40], "h_r_mm": [25, 35, 45], "yaw_deg": [0, 5, 10], "roll_deg": [0, 1.5, 3.0] },
  "tensors": { "CLA_f": "...", "CLA_r": "...", "CDA": "...", "CYA": "...", "CMxA": "...", "CMyA": "...", "CMzA": "..." }
}
```

### 1.2 多平台求解器导出器（Exporters）
- **IPG CarMaker（`.car` / InfoFile + Lookup 矩阵）**：导出 `Aero.Coeff` 偏航角表与三维/四维 `(FRH, RRH, Yaw, Roll)` 矩阵。
- **VI-Grade VI-CarRealTime（TeimOrbit `.aer`）**：导出独立数据块 `[FRONT_DOWNFORCE]`、`[REAR_DOWNFORCE]`、`[DRAG]`、`[SIDE_FORCE]`、`[YAW_MOMENT]` 及 `[YAW_CORRECTION]` / `[ROLL_CORRECTION]` 修正块。
- **Adams/Car（TeimOrbit `.aer`）**：生成 `[MDI_HEADER]`、`[UNITS]` 与面向 `AKISPL` / `CUBSPL` 插值的二维/三维样条块。
- **MATLAB / Simulink（`.mat`）**：通过 `scipy.io.savemat` 直接写出 `Simulink.LookupTable` 兼容结构体。

### 1.3 动力学核心衍生指标
1. **前后轴下压力分摊（$C_L A_f, C_L A_r$）与气动平衡（$\%F$）**：
   $$C_L A_f = C_L A \cdot \frac{x_r - x_{\text{CoP}}}{L}, \qquad C_L A_r = C_L A - C_L A_f, \qquad \%F = \frac{C_L A_f}{C_L A} \times 100\%$$
2. **俯仰与垂向离地敏感性（Pitch / Heave Sensitivity）**：
   $$S_{h_f} = \frac{\partial (C_L A)}{\partial h_f}, \qquad S_{\%F,\theta} = \frac{\partial (\%F)}{\partial \theta} = L\left(\frac{\partial \%F}{\partial h_r} - \frac{\partial \%F}{\partial h_f}\right)$$
   直接用于识别重刹点头时的前后轴失衡与“海豚跳”失速悬崖。
3. **横摆力矩稳定性导数（$C_{n\beta}, C_{y\beta}, C_{l\beta}$）**：校验高速过弯及侧风下的方向气动稳定性（$C_{n\beta} = \partial C_{M_z}/\partial \beta$）。
4. **散热冷却阻力–质量流量 Pareto 权衡（结合 Darcy–Forchheimer 散热芯体模型）**：
   $$\dot{m}_{\text{rad}} = \iint_{S_{\text{rad}}} \rho (\mathbf{u}\cdot\hat{\mathbf{n}})\,dS, \qquad \Delta C_D A_{\text{cool}} = C_D A_{\text{open}} - C_D A_{\text{blanked}}, \qquad \gamma_u = 1 - \frac{1}{2 A_{\text{rad}}\bar{v}_n}\iint |v_n - \bar{v}_n|\,dS$$

---

## 二、传统汽车空气动力学 CFD 后处理工具（`src/fsae_aero/post/trad_post.py`）

1. **沿车身纵向 $X$ 阻力/升力累积曲线（$C_D A(x), C_L A(x)$ 与局部微元梯度 $dC_D A/dx$）**：
   $$C_D A(x) = \frac{1}{q_\infty} \iint_{S_{\text{body}} \cap \{\xi \le x\}} \big[(p - p_\infty)n_x - \tau_{w,x}\big]\,dS$$
   主机厂（BMW / Porsche / Mercedes 等）定位前翼、车轮、侧箱、扩散器及尾翼阻力增量的核心曲线，支持新旧方案差值 $\Delta C_D A(x)$ 叠加车身侧影轮廓。
2. **尾流总压损失截面（$C_{pt}$ Slices & Iso-surfaces）**：
   $$C_{pt} = \frac{p + \frac{1}{2}\rho\|\mathbf{u}\|^2 - p_{t,\infty}}{q_\infty}$$
   在车轮后缘、前翼端板尾流、车身 $x/L = 0.5, 1.05, 1.25$ 等切片追踪高能量损失核区。
3. **表面压力系数 $C_p$ 与壁面极限流线（Surface LIC / 油流图）**：沿单位壁面切应力 $\hat{\boldsymbol{\tau}}_w$ 积分线卷积噪声纹理，通过 $\nabla_s\cdot\hat{\boldsymbol{\tau}}_w < 0$ 识别 3D 分离线与再附着线。
4. **$y^+$ 面积加权分布直方图与分部件气动力瀑布图（Waterfall）**：按 `front_wing`、`rear_wing`、`undertray`、`body`、`wheels`、`radiator` 拆分压差阻力与摩擦阻力并生成自动化质量门槛报告。

---

## 三、汽车主机厂与赛车先进 CFD 分析工具

### 3.1 先进涡识别套件（`src/fsae_aero/post/adv_vortex.py`）
针对速度梯度张量分解 $\nabla\mathbf{u} = \mathbf{S} + \mathbf{W}$，除传统 **$Q$-准则**（$Q = \frac{1}{2}(\|\mathbf{W}\|_F^2 - \|\mathbf{S}\|_F^2) > 0$）、**$\lambda_2$-准则** 及归一化 **$\Omega$-方法**（通用阈值 $\Omega = 0.52$）外，引入新一代无剪切污染旋转矢量方法 **Liutex / Rortex**（Liu et al., 2018–2021）：

- **Liutex 显式公式**：当 $\nabla\mathbf{u}$ 存在实特征值 $\lambda_r$ 与复共轭特征对 $\lambda_{cr} \pm i\lambda_{ci}$（$\lambda_{ci} > 0$）时，令实特征方向单位矢量 $\mathbf{r}$ 满足 $\langle\boldsymbol{\omega}, \mathbf{r}\rangle > 0$，则刚体旋转矢量 $\mathbf{R}$ 与归一化指标 $\Omega_R$ 为：
  $$\mathbf{R} = R\,\mathbf{r}, \qquad R = \langle\boldsymbol{\omega}, \mathbf{r}\rangle - \sqrt{\langle\boldsymbol{\omega}, \mathbf{r}\rangle^2 - 4\lambda_{ci}^2}, \qquad \Omega_R = \frac{\beta^2}{\alpha^2 + \beta^2 + \varepsilon_R}$$
  其中 $\beta = \frac{1}{2}\langle\boldsymbol{\omega},\mathbf{r}\rangle$、$\alpha = \frac{1}{2}\sqrt{\langle\boldsymbol{\omega},\mathbf{r}\rangle^2 - 4\lambda_{ci}^2}$，通用阈值 $\Omega_R = 0.52$ 对阈值不敏感且完全剔除近壁边界层强剪切虚假“涡”信号（轮腔、扩散器、底板近地间隙效果远优于 $Q$ 准则）。
- **涡核线（Liutex Core Lines）提取**：提取 $\nabla R \times \mathbf{r} = \mathbf{0}$ 且 $R > R_{\min}$ 的 3D 涡丝骨架，定量追踪前翼端板涡（Y250 / 外洗涡）沿全车的轨迹与涡强衰减。

### 3.2 尾流 Trefftz 平面阻力分解与局部㶲损（Exergy）映射（`src/fsae_aero/post/wake_drag.py`）
1. **Onorato / Maskell 不可压尾流阻力分解**：在车尾下游切片 $S_W$ 上定义虚拟无黏轴向速度 $u^* = \sqrt{u^2 + \frac{2}{\rho}(p_{t,\infty} - p_t)}$，将总阻力精准拆分为**型阻/黏性阻力 $D_p$** 与**涡致诱导阻力 $D_v$**：
   $$D_p = \iint_{S_W}(p_{t,\infty}-p_t)\,dS + \frac{1}{2}\rho\iint_{S_W}(u^*-u)(u^*+u-2u_\infty)\,dS, \qquad D_v = \frac{1}{2}\rho\iint_{S_W}(v^2+w^2)\,dS - \frac{1}{2}\rho\iint_{S_W}(u^*-u_\infty)^2\,dS$$
   并在 $S_W$ 上绘制局部阻力密度云图（Micro-Drag Density），直观量化车轮尾迹、扩散器对涡与尾翼翼尖涡各自的阻力占比。
2. **三维体积能耗 / 㶲损密度（Volumetric Exergy Destruction）**：
   $$\Phi_{\text{visc}} + \Phi_{\text{turb}} = 2(\mu + \mu_t)\,\mathbf{S}:\mathbf{S}$$
   用于在轮腔、机舱与侧箱内部三维精确定位“尚未流出尾流面但已产生不可逆机械能损耗”的几何死区。

### 3.3 非定常模态分析与风噪气动声学（`src/fsae_aero/post/modal_aero.py`）
面向瞬态非定常流场快照矩阵 $\mathbf{X} = [\mathbf{x}_1, \dots, \mathbf{x}_m]$ 与壁面脉动压力时间序列 $p'(t)$：
1. **快照 POD（本征正交分解）**：对加权脉动矩阵 $\mathbf{W}^{1/2}\mathbf{X}'$ 做 SVD，提取能量占比谱 $E_k$ 与主导模态，识别车尾横向**双稳态（Wake Bi-stability，$St \ll 0.05$）**与底板喘振模态。
2. **精确 DMD（动力学模态分解）**：构造低秩转移算子 $\tilde{\mathbf{A}} = \mathbf{U}_r^T\mathbf{X}_2\mathbf{V}_r\boldsymbol{\Sigma}_r^{-1}$，按特征值直接分离单频涡脱（轮胎尾迹卡门涡街 $St \approx 0.2\text{–}0.3$）与增长/衰减率 $g_k$。
3. **表面脉动压力 PSD 与 Curle 气动声学偶极子源强**：
   $$L_p(f) = 10\log_{10}\!\left(\frac{S_{pp}(f)}{p_{\text{ref}}^2}\right), \qquad I_{\text{Curle}}(\mathbf{y}) = \frac{1}{12\pi\rho_0 c_0^3}\overline{\left(\frac{\partial p}{\partial t}\right)^2}$$
   在后视镜、A 柱及侧窗区域输出表面声功率密度云图（`10*log10(I_Curle/1e-12)`），辅助低风噪外形设计。

---

## 四、在 `IntellAero-FSAE` 中的集成路线

| 阶段 | 模块路径 | 对接现有组件 | 关键交付物 |
|---|---|---|---|
| **Phase 1** | `post/vd_bridge.py` + `post/trad_post.py` | `AeroMapRunner`, `aero_kpis.py`, `write_vtu` | `.aer`/`.car`/`.mat` 导出器；$C_D A(x)$ 累积曲线、$y^+$ 报告与组件瀑布图 |
| **Phase 2** | `post/adv_vortex.py` + `post/wake_drag.py` | `CutCellACSolver` 单元速度与梯度、`gui/static/` 视口 | Liutex / $\Omega_R=0.52$ 3D 涡识别、Onorato 阻力分解、表面 LIC 与 $\Phi$ 耗散云图 |
| **Phase 3** | `post/modal_aero.py` | 瞬态求解历史序列、`dynamic_sim.py` | POD/DMD 模态分解器、Welch PSD 曲线与 Curle 表面声源分布图 |
