<div align="center">

# Western-US GNSS Tropospheric ZWD Field Reconstruction & Forecasting

**稀疏 GNSS 站网连续三维天顶湿延迟（ZWD）空间加密、0–6 小时短临预报与解耦联合概率场建模**

[![v3.0 Space](https://img.shields.io/badge/Ground_Field_v3.0-Space_h0_9.79_mm-059669?style=flat-square)](experiments/us/20261212_station_graph/SPATIAL.md)
[![2020 Rolling](https://img.shields.io/badge/2020_Rolling_v2.5-TP_10.16_%2F_13.49_mm-0284c7?style=flat-square)](experiments/us/20261211_ground_field_v2_final_e5_rolling/REPORT_2020_ROLLING.md)
[![Tests](https://img.shields.io/badge/pytest-109_v3%2BGF_passed-2563eb?style=flat-square)](experiments/us/20261212_station_graph/FORMAL.md)
[![2020 Status](https://img.shields.io/badge/2020_%26_222_Test-v2_Evaluated_%7C_v3_Unassessed-d97706?style=flat-square)](experiments/us/20261211_ground_field_v2_final_e5_rolling/completion.json)
[![Region](https://img.shields.io/badge/Region-Western_US_%2B_Europe-0891b2?style=flat-square)](docs/research/02_DATA_AND_TASKS.md)

[v3.0 站图空间汇报 (Space vs Joint)](experiments/us/20261212_station_graph/SPATIAL.md) · [v3.0 批次综合结果](experiments/us/20261212_station_graph/RESULTS.md) · [2020 全年滚动终评](experiments/us/20261211_ground_field_v2_final_e5_rolling/REPORT_2020_ROLLING.md) · [包 1 同输入强基线](experiments/us/20261212_publication_package1/REPORT.md) · [路线 A 门控与校准](experiments/us/20261212_route_a/REPORT.md) · [v2.5 / v2.4 历史报告](experiments/us/20261210_ground_field_v25_plan/REPORT.md) · [研究导读](docs/research/11_RESEARCH_GUIDE.md) · [评价协议](docs/research/04_EVALUATION.md)

</div>

---

> [!IMPORTANT]
> **最新研究进展（截至 2026-12-13：`Ground Field v3.0` 站图完成 2019 空间审计；`v2` 完成 2020 全年滚动与强基线补充评价）**：
> - 🌐 **`Ground Field v3.0` 真实观测站图（2019 开发回看，211 有效站 × 180 起点，非盲测）**：取消 `v2` 的 `80` 个固定空间锚点，直接用可见且有历史观测的条件站构图，融合 `6 / 24 / 168 / 720 h` 裁剪因果窗口与 `8 / 32 / 96` 自适应邻域门控（详见 [SPATIAL.md](experiments/us/20261212_station_graph/SPATIAL.md) · [RESULTS.md](experiments/us/20261212_station_graph/RESULTS.md)）：
>   - **当前场重建首选 `v3.0 Space`（纯 GNSS，四窗固定融合 + 空间自适应邻域）**：`20%` 主密度下当前场 **`h0 = 9.793 mm`**（`10% / 40%` 分别为 `10.900 / 8.849 mm`），较 `v2.4 Hybrid`（`10.190 mm`）再降 **`−0.397 mm`**，211 站胜出 **`163/211`**（7 日时间块 CI `[−0.519, −0.277]`、100 km 空间块 CI `[−0.518, −0.220]`），且大幅优于 `Kriging-H`（`11.600 mm`）与 `XGBoost-ZWD`（`11.816 mm`）；仅在距最近有效站 **`≥200 km`（仅 20 站）** 极远外推区由 `Kriging-H`（`22.257` vs `24.688 mm`）领先。
>   - **0–6 h 综合候选 `v3.0 Joint`（时间 + 空间双向自适应）**：`20%` 密度 `h0 = 9.819 / F6 = 14.162 mm`，七时效 RMSE 平均值 **`11.766 mm`**（较 `Hybrid` 降 `−0.183 mm`），但与 `Space`（`11.789 mm`）的配对区间均跨零，且 `F6` 仍略高于旧 `v2.4 Hybrid`（`14.128 mm`）与 `v2.5 oldTP`（`13.872 mm`）。`v3.0 tp`（`9.952 / 14.214 mm`）及共享高程物理改正未在 `v3.0` 上优于未改正纯 GNSS 主干。
>   - **概率与点估计边界**：`v3.0 Rank-64` 将 `20%` 近站（`<50 km`）6 小时增量差 CRPS 从独立高斯 `8.344` 降至 `6.658 mm`（`−20.21%`），属于固定均值下的联合协方差改善（且 90% 覆盖率 `98.64%` 偏宽），**不代表单点预测精度提升**。
> - 📊 **`v2` 冻结模型 2020 全年滚动评价与补充诊断（2026-12-11 至 12-12）**：
>   - **`2020` 全年滚动（`8,784 h`，`222` 注册测试站中 `210` 有效站，`20%` 主密度）**：`v2.5 TP` 达 **`10.159 / 13.489 mm`**，`v2.4 Hybrid` 达 **`10.281 / 13.690 mm`**，`v2.4 latent` 为 `10.806 / 13.744 mm`（[2020 滚动报告](experiments/us/20261211_ground_field_v2_final_e5_rolling/REPORT_2020_ROLLING.md)）。
>   - **[包 1 同输入强基线](experiments/us/20261212_publication_package1/REPORT.md)**：`2020` 年 `20%` 密度 `Hybrid`（七时效平均 `11.807 mm`）显著优于 `XGBoost-ZWD`（`13.441 mm`）与 `Kriging-H`（`13.874 mm`）；`v2.5 TP`（`11.649 mm`）优于 `XGBoost-TP`（`12.838 mm`）与无实时观测 `GPT3`（`29.421 mm`）。
>   - **[路线 A 门控与概率校准](experiments/us/20261212_route_a/REPORT.md)**：验证 `Hybrid` 动态门控在 2019/2020 均优于同协议静态门控（2020 七时效 `11.816` vs `11.876 mm`）；`A2` 距离校准将 `2020` 近站 `<50 km` 增量差 CRPS 由 `6.102` 再降至 **`5.705 mm`**（较独立高斯 `7.575 mm` 降 `24.7%`），空间与时间相关分别贡献约 `63% / 37%`；[四项诊断](experiments/us/20261212_frozen_four/REPORT.md)另显示三站传播到达角 45° 命中率仍偏低（`7.69%`）。
> - ⚠️ **2020 数据访问与隔离状态（已更新，取代旧版零读取徽章）**：`2020` 全年观测与 `222` 个注册测试站已于 2026-12-11 在 `v2` 冻结终评中正式打开读取（`terminal_2020_read: true`，[完成回执](experiments/us/20261211_ground_field_v2_final_e5_rolling/completion.json)），并用于包 1、四项诊断与路线 A 的开发后补充评价。**`v3.0` 本轮仅在 `2019` 开发集（211 有效站）训练选型与审计，未评估 `2020` 年；而历史上已查看的 `2020` 年后续也不能再作为新的盲测年份。**

---

## 1. 研究目标与当前核心成绩（v3.0 站图 & v2 2020 终评）

卫星导航（GNSS）信号穿越对流层水汽产生的**天顶湿延迟（Zenith Wet Delay, ZWD，单位 mm）**，在时间上随天气系统快速演变，在空间上受三维海拔、复杂地形与海陆边界层强烈调制。本项目以美国西部（`25–50°N, 125–110°W`，海拔落差近 4,000 m，含欧洲区域外部独立验证）为试验场，在不依赖站点 ID 的前提下，通过稀疏离散 GNSS 站实现：

1. **连续三维空间加密（`h0`）**：在任意连续 `(经度, 纬度, 海拔)` 坐标实时重建当前 ZWD 场；
2. **因果短临预报（`F1–F6`）**：仅凭截止起报时刻的历史观测，推进预报未来 1–6 小时场演变；
3. **解耦联合概率场（$\mathcal{N}(\mu, \Sigma)$）**：在固定边际方差后，输出空间—时间相关协方差，支撑测绘误差传播与物理一致采样。

### 1.1 `v3.0` 真实观测站图核心结果（2019 开发回看，非盲测）

![2019 年 20% 条件站布局下 Space 当前场 RMSE 及其相对 XGBoost-ZWD 和 Hybrid 的降幅](experiments/us/20261212_station_graph/spatial.png)

> 相比 `v2.4 / v2.5` 的 `80` 个固定经纬网格潜点，`v3.0`（[v3.py](src/gnss_field/ground_field/v3.py)）以当前有效观测站为图节点，耦合 `6 / 24 / 168 / 720 h` 先裁剪再分箱的因果时序编码与 `8 / 32 / 96` 站粗到细自适应邻域（另保留剔除自身的区域均值分支）。**条件站 `T/P` 属 `ERA5` 辅助历史回放口径，与纯 GNSS 分开列报**。完整 14 模型三密度空间分层与置信区间见 **[SPATIAL.md](experiments/us/20261212_station_graph/SPATIAL.md)**。

| 信息口径与模型（2019 开发集，180 起点，211 有效站） | 10% `h0` | **20% `h0`** | 40% `h0` | 20% `F6` | 20% 七时效 | 核心结论（20% 主密度） |
|---|---:|---:|---:|---:|---:|---|
| `GPT3`（无实时观测经验格网） | 31.552 | 31.552 | 31.552 | 31.484 | 31.447 | 无条件站观测，仅作气候经验基准 |
| `Kriging-H`（纯 ZWD 指数普通克里金） | 12.676 | 11.600 | 10.677 | 18.186* | 14.554* | `≥200 km`（仅 20 站）极远外推最稳（`22.257 mm`） |
| `XGBoost-ZWD`（纯 ZWD 梯度提升树） | 12.829 | 11.816 | 10.833 | 16.456 | 13.909 | 树模型基线，`Space` 胜出 `201/211` 站 |
| `v2.4 Hybrid`（纯 ZWD，80 锚点潜场） | 11.208 | 10.190 | 9.312 | **14.128** | 11.949 | 纯 GNSS `F6` 仍略低，历史锚点主干 |
| **`v3.0 Space`（纯 ZWD，四窗固定+空间自适应）** | **10.900** | **9.793** | **8.849** | 14.198 | 11.789 | **三密度当前场最优**，较 `Hybrid` 降 `−0.397 mm`（163/211） |
| **`v3.0 Joint`（纯 ZWD，时间+空间双向自适应）** | 10.935 | 9.819 | 8.902 | 14.162 | **11.766** | 七时效综合略低，与 `Space` 配对 CI 跨零 |
| 另列：`v2.5 oldTP`（80 锚点 + 历史 `T/P`） | 11.125 | 10.156 | 9.285 | **13.872** | **11.805** | **允许 `T/P` 时 2019 `F6` 仍最低** |
| 另列：`v3.0 tp`（站图 + 历史 `T/P`） | 11.018 | 9.952 | 9.014 | 14.214 | 11.837 | `h0` 劣于 `Space` `0.159 mm`，`F6` 尚未超越 `oldTP` |

<sub>*注：`Kriging-H` 未来时效采用 `h0` 持久性复制（仅 `h0` 为真实空间插值）；`v3.0` 完整 14 模型及 `distance_km` / `height_gap_m` / `pair_km` / 季节分层见 [SPATIAL.md](experiments/us/20261212_station_graph/SPATIAL.md)。</sub>

### 1.2 `v2` 冻结模型 `2020` 全年滚动与同输入强基线（8,784 h，210 有效测试站）

> 模型与树/克里金参数均先在 `2019` 及以前冻结，再一次性滚动回放 `2020` 全年 `8,784` 小时（20% 主密度三布局双种子均值，详见 [REPORT_2020_ROLLING.md](experiments/us/20261211_ground_field_v2_final_e5_rolling/REPORT_2020_ROLLING.md) 与 [包 1 REPORT.md](experiments/us/20261212_publication_package1/REPORT.md)）。

| 模型（2020 年 20% 主密度） | 输入信息组 | `h0` (mm) | `F6` (mm) | 七时效平均 (mm) | 备注与来源 |
|---|---|---:|---:|---:|---|
| `GPT3` | 无实时观测经验参考 | 29.4207 | 29.4207 | 29.4207 | [包 1](experiments/us/20261212_publication_package1/REPORT.md) |
| `Kriging-H` | 纯 ZWD（未来持久性） | 11.2708 | 16.9847 | 13.8739 | [包 1](experiments/us/20261212_publication_package1/REPORT.md) |
| `XGBoost-ZWD` | 纯 ZWD 历史 | 11.5851 | 15.6386 | 13.4407 | [包 1](experiments/us/20261212_publication_package1/REPORT.md) |
| `v2.4 latent` | 纯 ZWD 历史 | 10.8061 | 13.7440 | — | [2020 全年滚动](experiments/us/20261211_ground_field_v2_final_e5_rolling/REPORT_2020_ROLLING.md) |
| **`v2.4 Hybrid`** | **纯 ZWD 历史** | **10.2811** | **13.6904** | **11.8068** | [2020 全年滚动](experiments/us/20261211_ground_field_v2_final_e5_rolling/REPORT_2020_ROLLING.md) / [包 1](experiments/us/20261212_publication_package1/REPORT.md) |
| `XGBoost-TP` | ZWD + `ERA5` 辅助 `T/P` | 10.8313 | 15.1840 | 12.8380 | [包 1](experiments/us/20261212_publication_package1/REPORT.md) |
| **`v2.5 TP`** | **ZWD + `ERA5` 辅助 `T/P`** | **10.1588** | **13.4888** | **11.6486** | [2020 全年滚动](experiments/us/20261211_ground_field_v2_final_e5_rolling/REPORT_2020_ROLLING.md) / [包 1](experiments/us/20261212_publication_package1/REPORT.md) |

---

## 2. 历史阶段：Ground Field v2.1 → v2.5 开发演进与架构图件（2026-12-09 至 12-11）

> **历史阶段说明**：本节完整保留 `Ground Field v2.1–v2.5`（基于 `80` 地理锚点潜场 `HybridField` / `MeteoHybrid`）在 `2019` 开发集的设计图件与筛选消融记录，作为 `v3.0` 真实站图和 `2020` 冻结终评的上游基线参照；当前 `2019` 纯 GNSS 当前场已由 `v3.0 Space` 更新，`2020` 年评价见上节 1.2。
>
> **新轨道数据与划分（`data_v1`）**：从区域 1,694 个原始站头重整出 1,473 个合格站，按物理站址 + 100 km 空间块（`seed=20261209`）划分为 **908 均值训练 / 120 内部概率校准 / 223 开发（2019 有效 211 站）/ 222 锁定测试（2020 有效 210 站）**；2016–2018 训练（26,304 h），2019 年 180 起点 × 9 套嵌套固定布局（10%/20%/40% × 3）开发评价；严格禁用 PWV/IWV/TCWV。

![Ground Field v2.5 tp + Rank-64 完整连接架构图](docs/figures/readme_20261211/v25_tp_hybrid_architecture.png)

### v2 核心架构机制（v2.4 / v2.5 底座）
1. **双尺度 168 h 因果历史 + 零初始化 `T/P` 旁路**：每站输入过去 7 天（`168 h`：前 144 h 按 3 h 聚为 48 桶 + 近 24 h 逐时 24 桶 = 72 token），再将可见站历史 `(TEMP, PRESS)` 经 `Linear→SiLU→ZeroInit` 旁路以零初始化方式叠加到站级编码，保证第 0 步与纯 ZWD 基线严格等价、仅在真正降低预测误差时开启气象通路。
2. **双空间算子动态门控融合（`HybridField`）**：
   - **`decode_point`（直接点查询，50/100/200/400 km 多尺度几何偏置）**：直接读取近邻观测站细节，在密集区与复杂高差山区保住锐利度；
   - **`decode_latent`（80 地理锚点潜场：8×8 细 + 4×4 粗双向交互）**：滤除单站观测噪声、提取中尺度水汽连续分布（现已于 `v3.0` 中由真实观测站图替代）；
   - **5D 物理上下文门控**：根据是否有有效站、最近站对数距离、高差、有效站密度与预报提前量，逐通道自适应混合 $h_{\text{fused}} = g \odot \text{pt} + (1 - g) \odot \text{lat}$。
3. **Sobolev 空间站对差值正则（`S1a = 0.25`）+ 100 km 空间挖洞**：训练期随机屏蔽目标点周围 100 km 内全部条件站并直接约束站对之差梯度，迫使模型学到跨盲区的物理场规律（并由 `v3.0` 继承沿用）。
4. **严格固定边际的解耦协方差校准（`CalibratedField`）**：先冻结均值头，在保留站拟合边际尺度 $s_i$；再冻结 $s_i$ 拟合低秩相关因子 $B_i$（Rank-64）：

```math
F_i = \frac{s_i B_i}{\sqrt{1 + \|B_i\|^2}}, \qquad d_i = \frac{s_i}{\sqrt{1 + \|B_i\|^2}}, \qquad \Sigma = F F^\top + \operatorname{diag}(d^2).
```

该参数化严格保证 $\Sigma_{ii} = s_i^2$，实现**同一均值、同一边际方差**下的纯净相关结构归因。

![Ground Field v2.1–v2.5 模型演进与密度缩放总览](docs/figures/readme_20261211/v2_evolution_dashboard.png)

### 2.1 v2.4 vs v2.5 三密度历史对比（2019 开发集，站宏 RMSE / mm）

> 按信息合同纪律，**纯 ZWD（`v2.4 Hybrid`）** 与 **`CAS_AIR` 历史 `T/P` 辅助回放（`v2.5 tp`）** 分开列报，不混淆信息条件增益与纯架构增益。

| 条件站点密度 | `v2.4 Hybrid` (纯 ZWD)<br>`h0 / F6` (mm) | **`v2.5 tp` (+ T/P 旁路)**<br>`h0 / F6` (mm) | `tp − Hybrid` 综合改善<br>(95% 7 日时间块 CI) | `h0` 改善 | **`F6` 预报改善** |
|---|---:|---:|---|---:|---:|
| **10% 极稀疏（~91 站）** | `11.208 / 15.067` | **`11.125 / 14.749`** | **`−0.201 mm`** `[−0.277, −0.123]` | `−0.083` | **`−0.319 mm`** |
| **20% 主比较（~182 站）** | `10.190 / 14.128` | **`10.156 / 13.872`** | **`−0.145 mm`** `[−0.230, −0.061]` | `−0.033` | **`−0.256 mm`** |
| **40% 稠密（~363 站）** | `9.312 / 13.481` | **`9.285 / 13.229`** | **`−0.139 mm`** `[−0.222, −0.060]` | `−0.026` | **`−0.252 mm`** |

- `v2.5 tp / seed42` 单种子 20% 密度达 `10.030 / 13.753 mm`，40% 密度达 `9.161 / 13.122 mm`（详见 [selection_tp.json](experiments/us/20261210_ground_field_v25_plan/selection_tp.json)）。

### 2.2 v2.1–v2.5 历史主干、基线与负结果对照（20% 主密度，2019 开发集）

| 版本与模型 | 信息口径 | 更新步数 | `h0` (mm) | `F6` (mm) | 结论与实验来源 |
|---|---|---:|---:|---:|---|
| 空间季节-日内气候态 | 纯几何气候 | — | `32.245` | `32.152` | [v2.1 基线](experiments/us/20261209_ground_field_v2_refinement/README.md) |
| 平面 `IDW` / 高度 `IDW (H=2km)` | 纯 ZWD | — | `19.665 / 13.333` | `23.202 / 18.106` | [v2.1 物理基线](experiments/us/20261209_ground_field_v2_refinement/README.md) |
| `v2.1 point_local` / `latent_local` | 纯 ZWD | 12k | `10.757 / 11.011` | `15.158 / 14.662` | [v2.1 报告](experiments/us/20261209_ground_field_v2_refinement/README.md) |
| `v2.2 hole`（100 km 挖洞） | 纯 ZWD | 16k | `10.924` | `14.492` | [v2.2 8 臂消融](experiments/us/20261209_ground_field_v22/REPORT.md) |
| `v2.3 S1a`（+ 空间站对差 0.25） | 纯 ZWD | 16k | `10.788` | `14.450` | [v2.3 S1a 报告](experiments/us/20261210_ground_field_v23_s1a/README.md) |
| `v2.4 latent`（长训对比底座） | 纯 ZWD | ≤40k | `10.590` | `14.299` | [v2.4 报告](experiments/us/20261210_ground_field_v24_backbone/REPORT.md) |
| `v2.4 Hybrid`（双支路 5D 门控） | 纯 ZWD | ≤40k | `10.190` | `14.128` | [v2.4 报告](experiments/us/20261210_ground_field_v24_backbone/REPORT.md)（v2 纯 ZWD 胜出） |
| `v2.5 tp`（+ 零初始化 T/P 旁路） | ZWD + 历史 T/P | ≤40k | `10.156` | `13.872` | [v2.5 报告](experiments/us/20261210_ground_field_v25_plan/REPORT.md)（v2 气象增强胜出） |
| `v2.5 tp_st4`（+ 4 滞后帧时空快照） | ZWD + 历史 T/P | ≤40k | `10.221` | `14.202` | ❌ 退化 `+0.197 mm`（`seed42` 早停，淘汰） |
| `v2.5 tp_clock`（+ `query_clock`） | ZWD + 历史 T/P | ≤40k | `10.275` | `14.075` | ❌ 退化 `+0.161 mm`（信号已由 T/P 覆盖，淘汰） |

### 2.3 解耦联合概率分布与隐空间生成对照（历史 v2.5 冻结 `tp` 均值，2019 年 20% 密度）

| 分布模型（同均值、严格同边际方差对照） | Energy Score (mm) | 站对差 CRPS (mm) | 小时增量 CRPS (mm) | 边际 CRPS (mm) | 90% 覆盖率 | 判定与解读（见 [probability_selection.json](experiments/us/20261210_ground_field_v25_plan/probability_selection.json)） |
|---|---:|---:|---:|---:|---:|---|
| `diagonal`（零相关对角基准） | `8.3397` | `7.5111` | `4.6666` | `6.3285` | `87.41%` | 未建模时空联合协方差 |
| **`rank64`（64 秩联合协方差）** | `8.3731` | **`6.7274`** | **`3.5302`** | `6.3308` | `87.37%` | **站对差降 `0.784`、增量降 `1.137 mm`**，全坐标负值率 `0.068%` |
| `LatentGenerator`（`generated` 2 步 ODE） | `8.3910` | `6.6732` | `3.5323` | `6.3469` | `87.34%` | ❌ 未通过：ES 与均值 RMSE（`+0.035 mm`）均退化 |
| 拆解：`centered`（扣均值偏移，纯形态） | `8.3729` | `6.7274` | `3.5304` | `6.3306` | `87.41%` | 与 `rank64` 仅差 `1e-4 mm` 量级，说明未学出非高斯结构 |
| 拆解：`shifted`（纯高斯 + 生成偏移量） | `8.3908` | `6.6731` | `3.5321` | `6.3469` | `87.31%` | 完全复现 `generated` 全部指标变化（证实仅均值微漂移） |

---

## 3. 历史基线诊断：2019 `v2.4 Hybrid` 地形、海陆与季节泛化（2026-12-10）

> **历史基线说明**：以下图件与典型站记录针对早期 `v2.4 Hybrid`（2026-12-10），保留作地形与困难站机理背景；`v3.0` 与全 14 模型的最新分层统计已更新至 [SPATIAL.md](experiments/us/20261212_station_graph/SPATIAL.md)。

![2019 开发集全区空间误差分布](docs/figures/v24_generalization_20261210/v24_spatial_error_map.png)

![多维空间与季节泛化分层](docs/figures/v24_generalization_20261210/v24_stratified_generalization.png)

- **高程落差与稀疏外推表现**：高山大高差站 `P490`（海拔 `2,622 m`，与最近已知站高差达 `2,496 m`）`v2.4 Hybrid` 年均 `h0 = 8.09 / F6 = 11.47 mm`；内陆盲区站 `P013`（距最近已知站 `180.9 km`）达 `10.80 / 11.32 mm`；全区 `50–150 km` 站对差梯度符号一致率 **`90.36%`**。
- **物理局限与主要难点区**：南缘太平洋孤岛 **`GUAX`**（距最近训练站 `430.6 km`，`28.55 / 32.36 mm`）与加湾海岸带（`<20 km` 均值 `11.47 mm` vs 内陆 `9.79 mm`）仍是观测缺失造成的主要上限；夏秋季（7–8 月季风/强对流）误差高于冬季（2 月）。
- 更多图表：[4 类代表站点全年曲线](docs/figures/v24_generalization_20261210/v24_representative_stations_curves.png) · [Top-12 困难站与驱动因子散点](docs/figures/v24_generalization_20261210/v24_worst_stations_and_error_drivers.png) · [完整泛化分析报告](experiments/us/20261210_ground_field_v24_backbone/GENERALIZATION_ANALYSIS.md)。

---

## 4. 历史基准轨道（2026-11-26：旧 905 站美国主线 & 欧洲 VMF3 验证）

> 以下为更早期 905 站划分（410 训练 / 137 开发 [135 有效] / 138 隔离；2020 主/补日历）与欧洲 6 小时独立区域的参考成果，与上文 Ground Field v2 / v3 新轨道独立建表。

| 区域与任务 | 推荐方案 | 对比基线 | 实测核心指标 | 改善幅度 | 详情 |
|---|---|---|---|---|---|
| **美国当前场 (`h0`)** | 历史创新 `I1` | Joint 当前输出 (`10.327`) | 合并站宏 RMSE **`10.320 mm`** | CI 跨零，保留 `I1` | [E2 对照](docs/research/05_EXPERIMENTS.md) |
| **美国 6h 预报 (`F6`)** | 联合预报 `Joint v2` | `I1` 持久基准 (`16.220`) | 合并站宏 RMSE **`15.054 mm`** | **`−7.19%`** (`−1.166 mm`) | [E3 对照](docs/research/05_EXPERIMENTS.md#e3-六小时预报整体能力与有向模块增量) |
| **欧洲外部验证 (`h0`)** | **VMF3 物理融合场** | 原欧洲 `I1` (`15.928`) | 2024 59 站 micro RMSE **`11.406 mm`** | **`−28.39%`** | [E5 对照](docs/research/05_EXPERIMENTS.md#e5-欧洲独立训练的区域复现与物理背景融合) |

---

## 5. 仓库结构、测试复现与导航

```text
gnss-western-us-zwd/
├── src/gnss_field/ground_field/              # Ground Field v2–v3 核心模块
│   ├── data.py                               # 1,473 站 100 km 块划分、因果读取与多分辨率分桶
│   ├── model.py                              # 因果 Transformer、GeoAttention 多尺度空间算子、Woodbury NLL
│   ├── refinement.py / distance_calibration.py # 固定边际解耦协方差校准与 A2 距离旋转校准
│   ├── sobolev.py                            # S1a 空间站对一阶差值正则与联合目标
│   ├── v22.py / v24.py / v25.py / v26.py     # v2 挖洞、5D 门控 HybridField、零初始化 T/P 旁路等
│   └── v3.py                                 # v3.0 真实观测站图 StationGraphField（4 窗 + 8/32/96 邻域）
├── research/
│   ├── ground_field_v2/                      # v2.1–v3.0 训练、滚动评价与空间复算脚本 (v3_train, v3_spatial...)
│   └── engine/tests/                         # 单元测试（含 test_ground_field_v3.py 等，全仓共收集 720 项）
├── experiments/us/                           # 轻量实验证据（协议哈希、JSON/CSV 指标、分层诊断）
│   ├── 20261212_station_graph/               # 🌐 v3.0 站图批次 01（SPATIAL.md / RESULTS.md / 14 模型审计）
│   ├── 20261212_route_a/                     # 路线 A：动态 vs 静态门控 & A2 距离校准归因
│   ├── 20261212_frozen_four/                 # 2020 纯 GNSS 传播方向、近站单差/四项差与风险分层
│   ├── 20261212_publication_package1/        # 包 1：2020 同输入强基线（Kriging-H / XGBoost / GPT3）
│   ├── 20261211_ground_field_v2_final_e5_rolling/ # 2020 冻结模型全年滚动终评（已读取 222 测试站）
│   ├── 20261210_ground_field_v25_plan/       # [历史] v2.5 tp + Rank-64 开发选型归档
│   └── 20261210_ground_field_v24_backbone/   # [历史] v2.4 Hybrid 纯 ZWD 开发选型与泛化分析
├── docs/                                     # 系统研究文档、架构与泛化图件
└── artifacts/                                # 本地保留：原始观测、大型数组与模型权重（不入 Git）
```

### 运行测试与复现实验
```powershell
# 1. 运行 Ground Field 与同输入基线核心单元测试（含 v3 站图、因果截窗、T/P 旁路与包 1 基线）
$env:PYTHONPATH='src;research/engine;.'
python -m pytest research/engine/tests/test_ground_field_v3.py -q

# 2. 复算 v3.0 2019 年 14 模型全分层空间审计（需本地 data_v1 与训练/基线误差归档）
$env:PYTHONPATH='src;.'
python research/ground_field_v2/v3_spatial.py
```

### 文档快速导航

| 阅读目标 | 直达链接 |
|---|---|
| 查看最新 v3.0 站图空间对比与 14 模型分层 | [v3.0 空间对比汇报 (SPATIAL.md)](experiments/us/20261212_station_graph/SPATIAL.md) · [v3.0 批次 01 综合结果](experiments/us/20261212_station_graph/RESULTS.md) · [逐层实现](experiments/us/20261212_station_graph/LAYERS.md) |
| 查看 2020 冻结全年终评、强基线与路线 A 诊断 | [2020 全年滚动终评](experiments/us/20261211_ground_field_v2_final_e5_rolling/REPORT_2020_ROLLING.md) · [包 1 强基线](experiments/us/20261212_publication_package1/REPORT.md) · [路线 A 报告](experiments/us/20261212_route_a/REPORT.md) · [四项诊断](experiments/us/20261212_frozen_four/REPORT.md) |
| 追溯 v2.4 / v2.5 历史开发队列与泛化分析 | [v2.5 T/P 报告](experiments/us/20261210_ground_field_v25_plan/REPORT.md) · [v2.4 纯 ZWD 报告](experiments/us/20261210_ground_field_v24_backbone/REPORT.md) · [2019 泛化分析](experiments/us/20261210_ground_field_v24_backbone/GENERALIZATION_ANALYSIS.md) |
| 系统理解研究动机、指标与历史 905 站基线 | [研究导读](docs/research/11_RESEARCH_GUIDE.md) · [模型原理](docs/research/03_MODELS.md) · [评价指标](docs/research/04_EVALUATION.md) · [核心对照](docs/research/05_EXPERIMENTS.md) · [精确结果表](docs/research/06_RESULTS.md) |
| 核查数据划分、因果规则、证据边界与全部目录 | [数据与任务](docs/research/02_DATA_AND_TASKS.md) · [证据与边界](docs/research/07_EVIDENCE_AND_LIMITS.md) · [可复现索引](docs/research/09_REPRODUCIBILITY.md) · [当前研究入口](docs/CURRENT_RESEARCH.md) · [数据精简说明](maintenance/compact_20261127/README.md) |

> **同步边界声明**：Git 仓库仅同步代码、配置、图表与轻量统计 JSON/CSV/Markdown 证据；原始观测、模型权重、大型数组与个人凭据均保留本地。仓库名沿用早期探索命名，当前主线为统一连续时空场与解耦联合概率建模。
