# Ground Field v2.5 联合设计审阅与修订方案

以下全部事实均已标明【查过】（直接读过仓库代码/轻量JSON）、【已核实】（本轮提供的数据核查结果）或【推测/待核】；未读取任何 2020 或 222 测试站数据，未修改项目文件，未执行新实验。

---

## 1. 对原稿与 Codex 主张的赞同、分歧及理由

### 1.1 明确赞同的修订
1. **全量保留 908/120/223 注册站与原主评价**：【查过】`protocol.json` 确为 `908 fit / 120 cal`，`v24` `REPORT.md` 与 `complete.json` 确认 `211` 个有 2019 标签的 `dev` 站全量参评（`Hybrid` 0.2 密度双 seed `h0=10.1899, F6=14.1282 mm`）。【已核实】`IAGX` 属 `120 cal` 而非 `fit`，原稿删后写 `907+120` 属事实错误。若在看过 `GUAX=28.55 mm` 后将该站剔出主评与早停，构成典型事后选择偏倚。应保持 `211` 主评价与早停不变，将 `GUAX` 剔除表（`210` 大陆子域）、海岸/高差/边界/夏季及固定中心 `150 km` 人工挖洞压力表均作为单列诊断表（同一布局/起点固定洞心并只统计洞内查询误差，而非对所有查询点同时挖洞）。
2. **信息合同与数值细节纠正**：【查过】`data.py` 第 139 行目前仅切片 `:1`（ZWD），`source_audit.json` 与 `data.py` 第 92 行明确 `CAS_AIR` 中 `TEMP/PRESS` 来自 ERA5 辅助干湿分离产物、非认证站址实测、发布延迟未知、仅能历史回放。故只能用起点及历史上下文 `T/P`，严禁目标气象条件与未来可用性，报告须单列“信息合同升级”对比表。原稿将 `float32` 均值偏差称为“累加溢出”不准确，实为多轴求和尾数截断精度损失；【查过】`protocol.json` 归一化（`78.2819/44.6244`）仅在 `908 fit` 上计算，与 `data_v1/normalization.json`（`78.3357/44.3857`）不同，新增 `T/P` 必须强制 `float64` 且严格限 `908 fit`。原稿“高度违背率 0.00%”属夸大，【查过】`diagnostics/hybrid_*.json` 中该值仅指 12 起点×1 套 20% 布局下输入灵敏度 `>+2 mm/km` 的比例为 `0.0`（均值 `-29.34/-32.83 mm/km`）。
3. **拒绝大杂烩捆绑与纠正 `CPR-FM` 缺陷**：【查过】`v2.2` `stage1/2_selection.json` 显示 `clock`、`direction`、`hole`、`history`、`rollout`、`increment` 均未过当轮门槛（`increment` 与 `rollout` 还劣化）；且 `tokenize()` 已内置日/年 `clock`，`self.temporal[:, -1]` 已概括 168h 历史。原稿在 `A1` 混入衍生6特征+`query_clock`+`80–180km` 改洞，在 `B1` 混入 `30天`+`S1b`+`rollout`，会使收益完全不可归因；`30天` 还会改变聚桶并损失前 `552h` 起点（`hours[0]+167`→`+719`），无法与 `168h` 同起点等价。至于原 `CPR-FM`：Query→80锚点→Query 将查询集反馈入隐状态，违背随机函数一致性；独立对角噪声无路径连续性；独立耦合非 OT；硬裁 `ZWD>=0` 扭曲均值/边际/零速度回退；也不存在“锚点生成必丢 2–4 mm”的一般定理。

### 1.2 补充反驳与关键代码级分歧
1. **不应只跑 `A1(raw T/P)` 就下结论，建议保留干净的 `A2(物理衍生)` 对照，但严禁 `ZWD/e_s`**：我赞同首测标准化原始 `T/P`+各自 `coverage/age` 作为最简合同基线；但若 `A1` 无明显收益，我们无法分辨是“ERA5 `T/P` 无额外信息”还是“原始气压 400 hPa 跨度被高程共线淹没”。因此在 4 臂限额内增设干净对照 `A2`，仅替换气象特征为因果 `(ln e_s, P_slp, Δ3h P, Δ6h P, Δ3h T)`+有效/配对掩码；**明确移除原稿的 `ZWD/e_s(T)`**（低温 `e_s` 极小易导致比值方差爆炸）与 `ThermoGeoAttention`。
2. **发现现行概率代码存在 `dev` 泄漏，比 `120 cal` 复用更急迫**：【查过】`v22_evaluate.py` 第 136 行与 `refine.py` 第 161 行显示，现行 `CalibratedField` 用 `calibration_monitor` 在 **2019 `dev`** 上算分选 `best_state`！`v2.5` 必须先把 `120 cal` 按 100 km `unit`（或空间组+时间块）切分为 `cal-train / cal-val`（或交叉拟合），彻底禁止 `dev` 参与任何校准与生成早停/超参选择。
3. **`B1` 必须补全跨锚点空间消息传递**：【查过】`v22.py` 第 137–140 行只做了“先各自空间聚合再每锚点独立时间注意力”，时间混合后没有锚点间空间交互，难以直接编码水汽平流移速；`B1` 应在 4 帧时间注意力后再接一层锚点空间消息传递。

---

## 2. 建议的最多 4 组新均值训练队列

*前提：`A0` 仅冻结 `v2.4 Hybrid` 做诊断重算（不占训练臂）。所有新训练臂严格复用 `168h`、原 `clock`、`100km p=0.3` 洞、`S1a=0.25`、`908 fit`、40k/20k 晚停、`seed 17/42`、相同共享参数初值与抽样序列；新增模块均置 `__init__` 末尾保 RNG 顺序一致。*

1. **臂 1 `A1_meteo_raw`**：在 `v2.4 Hybrid` 上读取 `[:, context, :3]`，仅追加原始标准化 `(T, P)` 及其各自 `coverage/age`（沿用 `tokenize`），经**单层零末层初始化残差旁路**（前层随机、末层零初始化、固定单位系数 `1.0`，避免双零死梯度）注入站表征。检验纯 ERA5 `(T, P)` 信息合同增益。
2. **臂 2 `A2_meteo_phys`**：除气象输入替换为因果 `(ln e_s, P_slp, Δ3h P, Δ6h P, Δ3h T)`+掩码外，与 `A1` 严格同结构同初值。检验静力学剥离与气压倾向是否优于原始 `(T, P)`。
3. **臂 3 `B1_st4frame`**：接在 Stage A 胜出底座上（若 `A1/A2` 均无益则接在 `pure-ZWD v2.4 Hybrid` 上），完整保留 `decode_point`。仅新增 `(-12, -6, -3, 0)` 4 帧因果快照（须修复 `v22.py` 第 116 行硬编码通道 1 掩码），各帧聚合后经 **4 帧因果时间注意力 + 锚点空间消息传递**，以零末层残差旁路（固定系数 `1.0`）加回 `M_0`。
4. **臂 4 `B2_cond`（条件第 4 臂）**：若 Stage A 胜出且 `B1` 有效，用于单臂隔离检验 `query_clock=True`（绝对目标时刻 `t+h` 相位，验证其对 `F6` 日周期误差的独立作用）；若 `A1/A2` 皆无益且 `B1` 退回 `pure-ZWD` 底座，则评估 `B1` 或单测 `B1 + 多尺度洞(80–180km)` 针对 150 km 填洞极限。**`30天` 窗口不塞入本轮 4 臂**，留待下阶段另立 `hours[0]+719` 同起点双臂配对。

---

## 3. 概率/生成方案的数学定义、训练目标与随机函数一致性

*基础纪律：在 `cal-train / cal-val` 上训练与选超参（“挖洞 ≠ 折外”，禁止用 `fit` 残差训生成器；禁止 `dev` 参与早停）。任意查询 $q$ 的生成输出只能依赖上下文 `obs`、仅由 `obs` 生成的共享潜状态 $Z$，以及按 `(seed, issue, member, unique_key(q))` 哈希生成的独立噪声 $\varepsilon_q$（沿用 `diffusion.py::keyed_noise`），彻底禁止 `Q×Q` 或 `Q->Anchor->Q` 耦合，严格满足 Kolmogorov 子集边缘化、置换等变与分块一致性。*

### 3.1 方案 G-A：一致低秩高斯 Copula + 逐查询条件单调样条（首选低成本校准基线）
- **数学定义**：冻结均值 $\mu_q$、语义特征 $h_q$ 与校准后 `Rank-64` 载荷 $(f_q, d_q)$，记 $\sigma_q = \sqrt{\|f_q\|_2^2 + d_q^2}$、$\tilde{f}_q = f_q/\sigma_q$、$\tilde{d}_q = d_q/\sigma_q$。高斯 copula 变量 $w_q = \tilde{f}_q^\top z + \tilde{d}_q \varepsilon_q \sim \mathcal{N}(0,1)$。用零初始化（初始等于恒等映射）的条件有理二次样条（RQS）或 Sinh-Arcsinh 变换 $g_\theta(\cdot; h_q): \mathbb{R} \to \mathbb{R}$ 映射边际：
  $$Y_q^{\text{obs}} = \mu_q + \sigma_q\, g_\theta(w_q; h_q)$$
- **平滑场与 Nugget 严格分离**：用于空间加密制图的连续无噪场定义为对 $\varepsilon_q$ 解析积分的 Rao-Blackwell 平滑场：
  $$Y_q^{\text{smooth}}(z) = \mu_q + \sigma_q \int g_\theta(\tilde{f}_q^\top z + \tilde{d}_q \varepsilon; h_q)\phi(\varepsilon)d\varepsilon$$
  （7 点 Gauss-Hermite 数值积分即可精确无偏计算），观测 nugget 严格为 $Y_q^{\text{obs}} - Y_q^{\text{smooth}}(z)$。
- **训练目标（闭式精确联合 NLL）**：因 $g_\theta$ 逐查询可逆且雅可比严格对角，联合对数似然可直接利用现成 Woodbury `gaussian_nll` 在 $O(|Q|R^2)$ 精确优化：
  $$\mathcal{L}_{\text{G-A}} = -\log \mathcal{N}\!\left(g_\theta^{-1}((y_Q-\mu_Q)/\sigma_Q; h_Q);\,0,\,\tilde{F}\tilde{F}^\top+\tilde{D}^2\right) + \sum_{q\in Q}\log\!\left(\sigma_q\,g'_\theta(w_q; h_q)\right) + \lambda_{\mu}\|\mathbb{E}_{\text{GH}}[g_\theta]\|_2^2$$
- **表达限制**：仅改变 1D 边际分布（偏态/尖峰），联合相依结构仍锁死在 `Rank-64` 高斯 copula，无法刻画锋面/强湿极值聚类的状态依赖尾部相依。

### 3.2 方案 G-B：Query-Independent 隐状态残差流（`PC-LatentFlow`）
- **为何不优先重型 VAE+LatentFM**：无潜真值 $Z_1$ 时，常规方案需先训集编码后验 $q_\phi(Z\mid r_Q, \text{obs})$ 配只读解码器学 ELBO 再学先验流，架构重且必须先过“后验重构 RMSE 优于闭式 Rank-64 线性后验 + KL 不塌缩 + nugget 不吞噬信号”三道硬门槛（【查过】仓库 `generative/architecture.py` 曾实现此类 VAE/Critic）。
- **更小且可训练的设计（`PC-LatentFlow`）**：无需 VAE 或独立 score 模型。从校准 `Rank-64` 隐变量 $z_0 \sim \mathcal{N}(0, I_{64})$（若 64 维饱和可扩为 $80\times 4$ 锚点矩阵）出发，仅基于上下文锚点表征 $A_{\text{ctx}}$（**绝不读 $Q$**）做 **4 步可微残差 ODE**（零末层初始化，初始即退化为 `Rank-64`）：$z_1 = z_0 + \int_0^1 v_\theta(z_\tau, \tau \mid A_{\text{ctx}})d\tau$。随后在保留 `Hybrid` 点特征 $h_q$ 的逐查询只读解码器中生成连续平滑场与独立异方差 nugget：
  $$Y_q^{\text{smooth}}(z_1) = \mu_q + f_q^\top z_1 + \Delta_\psi(z_1, h_q), \qquad Y_q^{\text{obs}} = Y_q^{\text{smooth}}(z_1) + \big(d_q + s_\psi(z_1, h_q)\big)\varepsilon_q$$
  （$\Delta_\psi, s_\psi$ 零末层初始化，保留了 `decode_point` 高频地形/近邻线索并允许全局模态与局地特征交互）。
- **训练目标（无隐真值下的可微多尺度恰当评分）**：每步采样 $K=8$–$16$ 个联合样本经 4 步可微 ODE（训练开启 100–180km 挖洞防方差萎缩），最小化：
  $$\mathcal{L}_{\text{G-B}} = \mathcal{L}_{\text{ES}}^{\text{unbiased}}(Y_Q, y_Q) + \alpha_1\mathcal{L}_{\text{pair-CRPS}}^{<150\text{km}} + \alpha_2\mathcal{L}_{\text{inc-CRPS}} + \alpha_3\mathcal{L}_{\text{marg-CRPS}} + \lambda_\mu\|\bar{Y}_Q - \mu_Q\|_2^2$$
- **诚实风险边界（非“已解决”）**：① 隐式采样流无闭式 `joint_nll`；② 高维 $L_2$ Energy Score 对局地相关梯度较弱，可能发生集合塌缩或被 nugget $s_\psi$ 吸收；③ `64` 维潜变量对多区域独立强对流自由度可能不足；④ 非线性 $\Delta_\psi$ 可能使集合均值偏离 $\mu_q$。

---

## 4. 主终点、h0 保护、辅助密度工程阈值与停止标准

- **主终点**：全量 `211` 站、20% 主密度三布局、`180` 起点，双种子（17/42）主终点配对差方向一致且 2000 次 7 日时间块 Bootstrap 95% CI 上限 `<0`（A 阶段看 `(h0+F6)/2`；B 阶段主看 `F6` 改善）。`100 km` 空间组 CI、`210` 大陆表及 `150 km` 固定洞内子集误差均作敏感性/诊断表并行汇报。
- **h0 保护**：`h0` 站宏 RMSE 相对对照不得恶化超过 `+0.10 mm`（A 阶段对 `F6` 同设 `+0.10 mm` 保护）。
- **辅助密度工程阈值**：沿用 `v2.4` 规范，`10%` 与 `40%` 密度复合误差点估计 $\Delta \le +0.10\text{ mm}$ 且 95% 时间 CI 上限 `< +0.15 mm`（工程非劣容差，非全局统计学定理）。
- **负结果停止标准**：
  1) **预检即停**：因果扰动泄漏、零初始化步差 `>1e-5`、`float64` 均值断言失败或测试集读取 `!=0`，禁止开训。
  2) **算力止损**：相对 `v2.4 Hybrid`（【查过】`preflight.json`: `0.1092 s/update`, `412.7 MB`），若耗时 `>2.5×`（`>0.27 s/update`）或显存 `>4 GB`，立即停跑瘦身。
  3) **均值止损**：若 `A1/A2` 皆负结果，不反复调特征；`B1` 若在对照底座上 `F6` 双种子未一致改善或 `h0` 劣化 `>0.10 mm`，停止均值时空扩维（不上 `30天`/`rollout`/`S1b`）。
  4) **概率止损（仅在 `cal-val` 判定）**：若 `G-A` 相对 `Rank-64` 无显著改进（残差近高斯），冻结 `Rank-64`/`G-A`，不上 `G-B`；若 `G-B` 出现集合均值劣化 `>0.10 mm`、90% 覆盖率偏离 `[87%, 93%]` 或随机一致性失败，立即停训。

---

## 5. 还须核实的硬问题

1. **`cal120` 空间组切分容量与 `IAGX` 归属**：【查过】现行 `CalibratedField` 用 `dev` 早停必须移除；【待核】`120 cal` 究竟含多少个 100 km 独立 `unit`，按组切出 `cal-val` 后样本量与代表性是否足够，`IAGX` 应入 `cal-train` 还是隔离评估。
2. **`CAS_AIR` 温压列与高程静力学一致性**：【待核】在 `908 fit` 上抽检是否存在 `TEMP/PRESS` 与站点 `height` 明显违背静力学或存在局地坏值站，以及 `ZWD` 与 `T/P` 在 `87.66%` 共同有效率之外的非同步缺测模式。
3. **`Rank-64` Energy Score 劣因与残差非高斯度诊断**：【查过】`Rank-64` 相对对角 `Energy Score` 95% CI 为 `[+0.00813, +0.03587]`；需在 `cal120` 检验究竟是低秩全局协方差轻微过估，还是残差确实存在强偏态/重尾/多峰结构，以此决定是否需要 `G-B`。
4. **`v22.py` 多通道掩码与 `data.py` 接口缺陷**：【查过】`v22.py` 第 116 行硬编码取 `tokens[..., 1]>0` 判活（`V=3` 时会错读均值列），`data.py` 第 131 行硬限制 `history in (72,168,336)`；编码前须一并修正并通过多通道因果/掩码单元测试。
5. **150 km 固定洞心评估协议细节**：【待核】须在评估代码冻结前敲定每起点固定洞心选法、最小上下文保底策略及仅统计洞内站点误差的精确口径。
