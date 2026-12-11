<div align="center">

# Western-US GNSS Tropospheric ZWD Field Reconstruction & Forecasting

**稀疏 GNSS 站网连续三维天顶湿延迟（ZWD）空间加密、0–6 小时短临预报与解耦联合概率场建模**

[![v2.5 Champion](https://img.shields.io/badge/Ground_Field_v2.5-tp_%2B_Rank64_Winner-059669?style=flat-square)](experiments/us/20261210_ground_field_v25_plan/REPORT.md)
[![Pure ZWD](https://img.shields.io/badge/Pure_ZWD_v2.4-Hybrid_10.19%2F14.13_mm-0284c7?style=flat-square)](experiments/us/20261210_ground_field_v24_backbone/REPORT.md)
[![Tests](https://img.shields.io/badge/pytest-681%2B4_passed-2563eb?style=flat-square)](experiments/us/20261210_ground_field_v25_plan/EXECUTION.md)
[![2020 Terminal](https://img.shields.io/badge/2020_%26_222_Test-Locked_(0_reads)-dc2626?style=flat-square)](docs/research_notes/2026-12-09-ground-field-v2-design.md)
[![Region](https://img.shields.io/badge/Region-Western_US_%2B_Europe-0891b2?style=flat-square)](docs/research/02_DATA_AND_TASKS.md)

[v2.5 T/P 冠军报告](experiments/us/20261210_ground_field_v25_plan/REPORT.md) · [v2.4 纯 ZWD 报告](experiments/us/20261210_ground_field_v24_backbone/REPORT.md) · [2019 时空泛化图解](experiments/us/20261210_ground_field_v24_backbone/GENERALIZATION_ANALYSIS.md) · [v2.5 tp_clock 消融](experiments/us/20261211_ground_field_v25_tp_clock/REPORT.md) · [研究导读](docs/research/11_RESEARCH_GUIDE.md) · [评价协议](docs/research/04_EVALUATION.md)

</div>

---

> [!IMPORTANT]
> **最新研究进展（2026-12-11，`Ground Field v2.5` 完成）**：
> - 🏆 **气象增强总冠军 `v2.5 tp + Rank-64`**（`ERA5` 辅助历史 `T/P` 零初始化旁路，仅条件站输入；全仓 681 + 4 项 `pytest` 通过）：
>   - **20% 主密度（2019 开发集 180 起点 × 9 布局、双种子均值）**：当前场 **`h0 = 10.156 mm`**，6 小时预报 **`F6 = 13.872 mm`**（`seed42` 达 **`10.030 / 13.753 mm`**）；相对纯 ZWD `v2.4 Hybrid` 综合再降 **`−0.145 mm`**，**88% 收益集中在 `F6` 预报（−0.256 mm）**；
>   - **10% 极稀疏（全美西仅约 91 个条件站）**：**`11.125 / 14.749 mm`**，F6 净降 **`−0.319 mm`**；**40% 密度**：**`9.285 / 13.229 mm`**（`seed42` 达 **`9.161 / 13.122 mm`**）；
>   - **高程与联合概率双优**：垂直敏感性先验（`∂Z/∂z > +2 mm/km`）违例率 **`0.00%`**；冻结均值与相同边际方差下，**`Rank-64`** 将 50–150 km 站对差 CRPS 从对角基线 `7.511` 降至 **`6.727 mm`（−0.784 mm）**，小时增量 CRPS 从 `4.667` 降至 **`3.530 mm`（−1.137 mm）**，90% 覆盖率 **`87.4%`**。
> - 🥈 **纯地面 ZWD 冠军 `v2.4 Hybrid + Rank-64`**（零外部气象依赖，仅用可见站 `TROWET` + 地形海岸线）：20% 密度 **`h0 = 10.190 / F6 = 14.128 mm`**（211 有效开发站 `h0` 中位数 **`9.70 mm`**）。
> - 🧪 **透明负结果对照（严格筛选淘汰）**：`v2.5 tp_st4`（4 帧锚点快照：`+0.197 mm`）、[v2.5 tp_clock](experiments/us/20261211_ground_field_v25_tp_clock/REPORT.md)（查询端绝对时钟：`+0.161 mm`）及 64D 隐空间流模型 `LatentGenerator`（`centered ≈ 0.000 mm`，Energy Score `+0.018 mm`）均因未过双种子门槛而被保留作对照证据。
> - 🔒 **科学隔离状态**：`2020` 全年与 `222` 独立测试站至今保持 **`0` 次读取**，待设计冻结后执行一次性盲测终评。

---

## 1. 研究目标与完整模型架构

卫星导航（GNSS）信号穿越对流层水汽产生的**天顶湿延迟（Zenith Wet Delay, ZWD，单位 mm）**，在时间上随天气系统快速演变，在空间上受三维海拔、复杂地形与海陆边界层强烈调制。本项目以美国西部（`25–50°N, 125–110°W`，海拔落差近 4,000 m，含欧洲区域外部独立验证）为试验场，在不依赖站点 ID 的前提下，通过稀疏离散 GNSS 站实现：

1. **连续三维空间加密（`h0`）**：在任意连续 `(经度, 纬度, 海拔)` 坐标实时重建当前 ZWD 场；
2. **因果短临预报（`F1–F6`）**：仅凭截止起报时刻的历史观测，推进预报未来 1–6 小时场演变；
3. **解耦联合概率场（$\mathcal{N}(\mu, \Sigma)$）**：在保证边际不确定度严谨校准的前提下，输出空间—时间相关协方差，支撑测绘误差传播与物理一致采样。

![Ground Field v2.5 tp + Rank-64 完整连接架构图](docs/figures/readme_20261211/v25_tp_hybrid_architecture.png)

### 核心架构设计的物理依据
1. **双尺度 168 h 因果历史 + 零初始化 `T/P` 旁路**：每站输入过去 7 天（`168 h`：前 144 h 按 3 h 聚为 48 桶 + 近 24 h 逐时 24 桶 = 72 token），再将可见站历史 `(TEMP, PRESS)` 经 `Linear→SiLU→ZeroInit` 旁路以零初始化方式叠加到站级编码，保证第 0 步与纯 ZWD 基线严格等价、仅在真正降低预测误差时开启气象通路。
2. **双空间算子动态门控融合（`HybridField`）**：
   - **`decode_point`（直接点查询，50/100/200/400 km 多尺度几何偏置）**：直接读取近邻观测站细节，在密集区与复杂高差山区保住锐利度；
   - **`decode_latent`（80 地理锚点潜场：8×8 细 + 4×4 粗双向交互）**：滤除单站观测噪声、提取中尺度水汽连续分布，在稀疏盲区与 `F6` 时序外推上更稳健；
   - **5D 物理上下文门控**：根据是否有有效站、最近站对数距离、高差、有效站密度与预报提前量，逐通道自适应混合 $h_{\text{fused}} = g \odot \text{pt} + (1 - g) \odot \text{lat}$。
3. **Sobolev 空间站对差值正则（`S1a = 0.25`）+ 100 km 空间挖洞**：训练期随机屏蔽目标点周围 100 km 内全部条件站并直接约束站对之差梯度，迫使模型学到跨盲区的物理场规律。
4. **严格固定边际的解耦协方差校准（`CalibratedField`）**：先冻结均值头，在保留站拟合边际尺度 $s_i$；再冻结 $s_i$ 拟合低秩相关因子 $B_i$（Rank-64）：

```math
F_i = \frac{s_i B_i}{\sqrt{1 + \|B_i\|^2}}, \qquad d_i = \frac{s_i}{\sqrt{1 + \|B_i\|^2}}, \qquad \Sigma = F F^\top + \operatorname{diag}(d^2).
```

该参数化严格保证 $\Sigma_{ii} = s_i^2$，实现**同一均值、同一边际方差**下的纯净相关结构归因。

---

## 2. Ground Field v2.1 → v2.5 完整演进与对比结果

> **新轨道数据与划分（`data_v1`）**：从区域 1,694 个原始站头重整出 1,473 个合格站，按物理站址 + 100 km 空间块（`seed=20261209`）划分为 **908 均值训练 / 120 内部概率校准 / 223 开发（2019 有效 211 站）/ 222 锁定测试**；2016–2018 训练（26,304 h），2019 年 180 起点 × 9 套嵌套固定布局（10%/20%/40% × 3）开发评价；严格禁用 PWV/IWV/TCWV。

![Ground Field v2.1–v2.5 模型演进与密度缩放总览](docs/figures/readme_20261211/v2_evolution_dashboard.png)

### 2.1 两大冠军模型三密度完整对比（2019 开发集，站宏 RMSE / mm）

> 按信息合同纪律，**纯 ZWD（`v2.4 Hybrid`）** 与 **`CAS_AIR` 历史 `T/P` 辅助回放（`v2.5 tp`）** 分开列报，不混淆信息条件增益与纯架构增益。

| 条件站点密度 | `v2.4 Hybrid` (纯 ZWD)<br>`h0 / F6` (mm) | 🏆 **`v2.5 tp` (+ T/P 旁路)**<br>`h0 / F6` (mm) | `tp − Hybrid` 综合改善<br>(95% 7 日时间块 CI) | `h0` 改善 | **`F6` 预报改善** |
|---|---:|---:|---|---:|---:|
| **10% 极稀疏（~91 站）** | `11.208 / 15.067` | **`11.125 / 14.749`** | **`−0.201 mm`** `[−0.277, −0.123]` | `−0.083` | **`−0.319 mm`** |
| **20% 主比较（~182 站）** | `10.190 / 14.128` | **`10.156 / 13.872`** | **`−0.145 mm`** `[−0.230, −0.061]` | `−0.033` | **`−0.256 mm`** |
| **40% 稠密（~363 站）** | `9.312 / 13.481` | **`9.285 / 13.229`** | **`−0.139 mm`** `[−0.222, −0.060]` | `−0.026` | **`−0.252 mm`** |

- **最佳单种子表现（`v2.5 tp / seed42`）**：20% 主密度达 **`10.030 / 13.753 mm`**，40% 密度达 **`9.161 / 13.122 mm`**；100 km 空间块 95% 置信区间在全部三档密度上同样严格小于 0（详见 [selection_tp.json](experiments/us/20261210_ground_field_v25_plan/selection_tp.json)）。

### 2.2 全系列主干、基线与负结果对照（20% 主密度，2019 开发集）

| 版本与模型 | 信息口径 | 更新步数 | `h0` (mm) | `F6` (mm) | 结论与实验来源 |
|---|---|---:|---:|---:|---|
| 空间季节-日内气候态 | 纯几何气候 | — | `32.245` | `32.152` | [v2.1 基线](experiments/us/20261209_ground_field_v2_refinement/README.md) |
| 平面 `IDW` / 高度 `IDW (H=2km)` | 纯 ZWD | — | `19.665 / 13.333` | `23.202 / 18.106` | [v2.1 物理基线](experiments/us/20261209_ground_field_v2_refinement/README.md) |
| `v2.1 point_local` / `latent_local` | 纯 ZWD | 12k | `10.757 / 11.011` | `15.158 / 14.662` | [v2.1 报告](experiments/us/20261209_ground_field_v2_refinement/README.md) |
| `v2.2 hole`（100 km 挖洞） | 纯 ZWD | 16k | `10.924` | `14.492` | [v2.2 8 臂消融](experiments/us/20261209_ground_field_v22/REPORT.md) |
| `v2.3 S1a`（+ 空间站对差 0.25） | 纯 ZWD | 16k | `10.788` | `14.450` | [v2.3 S1a 报告](experiments/us/20261210_ground_field_v23_s1a/README.md) |
| `v2.4 latent`（长训对比底座） | 纯 ZWD | ≤40k | `10.590` | `14.299` | [v2.4 报告](experiments/us/20261210_ground_field_v24_backbone/REPORT.md) |
| 🥈 **`v2.4 Hybrid`（双支路 5D 门控）** | **纯 ZWD** | ≤40k | **`10.190`** | **`14.128`** | 🏆 **[v2.4 报告](experiments/us/20261210_ground_field_v24_backbone/REPORT.md)**（纯 ZWD 最强） |
| 🏆 **`v2.5 tp`（+ 零初始化 T/P 旁路）** | **ZWD + 历史 T/P** | ≤40k | **`10.156`** | **`13.872`** | 🏆 **[v2.5 报告](experiments/us/20261210_ground_field_v25_plan/REPORT.md)**（全场总冠军） |
| `v2.5 tp_st4`（+ 4 滞后帧时空快照） | ZWD + 历史 T/P | ≤40k | `10.221` | `14.202` | ❌ 退化 `+0.197 mm`（`seed42` 早停，淘汰） |
| `v2.5 tp_clock`（+ `query_clock`） | ZWD + 历史 T/P | ≤40k | `10.275` | `14.075` | ❌ 退化 `+0.161 mm`（信号已由 T/P 覆盖，淘汰） |

### 2.3 解耦联合概率分布与隐空间生成对照（基于冻结 `v2.5 tp` 均值，20% 密度）

| 分布模型（同均值、严格同边际方差对照） | Energy Score (mm) | 站对差 CRPS (mm) | 小时增量 CRPS (mm) | 边际 CRPS (mm) | 90% 覆盖率 | 判定与解读（见 [probability_selection.json](experiments/us/20261210_ground_field_v25_plan/probability_selection.json)） |
|---|---:|---:|---:|---:|---:|---|
| `diagonal`（零相关对角基准） | `8.3397` | `7.5111` | `4.6666` | `6.3285` | `87.41%` | 未建模时空联合协方差 |
| 🏆 **`rank64`（64 秩联合协方差）** | `8.3731` | **`6.7274`** | **`3.5302`** | `6.3308` | `87.37%` | **站对差降 `0.784`、增量降 `1.137 mm`**，全坐标负值率 `0.068%` |
| `LatentGenerator`（`generated` 2 步 ODE） | `8.3910` | `6.6732` | `3.5323` | `6.3469` | `87.34%` | ❌ 未通过：ES 与均值 RMSE（`+0.035 mm`）均退化 |
| 拆解：`centered`（扣均值偏移，纯形态） | `8.3729` | `6.7274` | `3.5304` | `6.3306` | `87.41%` | 与 `rank64` 仅差 `1e-4 mm` 量级，说明未学出非高斯结构 |
| 拆解：`shifted`（纯高斯 + 生成偏移量） | `8.3908` | `6.6731` | `3.5321` | `6.3469` | `87.31%` | 完全复现 `generated` 全部指标变化（证实仅均值微漂移） |

---

## 3. 2019 复杂地形、海陆过渡与季节泛化诊断

![2019 开发集全区空间误差分布](docs/figures/v24_generalization_20261210/v24_spatial_error_map.png)

![多维空间与季节泛化分层](docs/figures/v24_generalization_20261210/v24_stratified_generalization.png)

- **高程落差与稀疏外推表现**：高山大高差站 `P490`（海拔 `2,622 m`，与最近已知站高差达 `2,496 m`）`v2.4 Hybrid` 年均 `h0 = 8.09 / F6 = 11.47 mm`；内陆盲区站 `P013`（距最近已知站 `180.9 km`）达 `10.80 / 11.32 mm`；全区 `50–150 km` 站对差梯度符号一致率 **`90.36%`**。
- **物理局限与主要难点区**：南缘太平洋孤岛 **`GUAX`**（距最近训练站 `430.6 km`，`28.55 / 32.36 mm`）与加湾海岸带（`<20 km` 均值 `11.47 mm` vs 内陆 `9.79 mm`）仍是观测缺失造成的主要上限；夏秋季（7–8 月季风/强对流）误差高于冬季（2 月）。
- 更多图表：[4 类代表站点全年曲线](docs/figures/v24_generalization_20261210/v24_representative_stations_curves.png) · [Top-12 困难站与驱动因子散点](docs/figures/v24_generalization_20261210/v24_worst_stations_and_error_drivers.png) · [完整泛化分析报告](experiments/us/20261210_ground_field_v24_backbone/GENERALIZATION_ANALYSIS.md)。

---

## 4. 历史基准轨道（2026-11-26：旧 905 站美国主线 & 欧洲 VMF3 验证）

> 以下为早期 905 站划分（410 训练 / 137 开发 [135 有效] / 138 隔离；2020 主/补日历）与欧洲 6 小时独立区域的参考成果，与上文 Ground Field v2 新轨道独立建表。

| 区域与任务 | 推荐方案 | 对比基线 | 实测核心指标 | 改善幅度 | 详情 |
|---|---|---|---|---|---|
| **美国当前场 (`h0`)** | 历史创新 `I1` | Joint 当前输出 (`10.327`) | 合并站宏 RMSE **`10.320 mm`** | CI 跨零，保留 `I1` | [E2 对照](docs/research/05_EXPERIMENTS.md) |
| **美国 6h 预报 (`F6`)** | 联合预报 `Joint v2` | `I1` 持久基准 (`16.220`) | 合并站宏 RMSE **`15.054 mm`** | **`−7.19%`** (`−1.166 mm`) | [E3 对照](docs/research/05_EXPERIMENTS.md#e3-六小时预报整体能力与有向模块增量) |
| **欧洲外部验证 (`h0`)** | **VMF3 物理融合场** | 原欧洲 `I1` (`15.928`) | 2024 59 站 micro RMSE **`11.406 mm`** | **`−28.39%`** | [E5 对照](docs/research/05_EXPERIMENTS.md#e5-欧洲独立训练的区域复现与物理背景融合) |

---

## 5. 仓库结构、测试复现与导航

```text
gnss-western-us-zwd/
├── src/gnss_field/ground_field/           # Ground Field v2 核心模块
│   ├── data.py                            # 1,473 站 100 km 块划分、因果读取与多分辨率分桶
│   ├── model.py                           # 因果 Transformer、GeoAttention 多尺度空间算子、Woodbury NLL
│   ├── refinement.py                      # 固定边际解耦协方差校准 CalibratedField & 气候态特征
│   ├── sobolev.py                         # S1a 空间站对一阶差值正则与联合目标
│   ├── v22.py / v24.py                    # 空间挖洞机制与 5D 门控双支路 HybridField
│   └── v25.py / v25_generation.py         # 零初始化 T/P 气象旁路 MeteoHybrid & 隐空间流模型实验模块
├── research/
│   ├── ground_field_v2/                   # v2.1–v2.5 全队列可复现脚本 (v24_run, v25_run, v25_clock_run...)
│   └── engine/tests/                      # 全仓回归测试（681+4 项 pytest，含因果/零初始化/不变性断言）
├── experiments/us/                        # 轻量实验证据（协议哈希、JSON 指标、分层诊断）
│   ├── 20261211_ground_field_v25_tp_clock/# v2.5 tp_clock 单变量消融（-）
│   ├── 20261210_ground_field_v25_plan/    # 🏆 v2.5 tp + Rank-64 胜出归档（含生成对照拆解）
│   ├── 20261210_ground_field_v24_backbone/# 🥈 v2.4 Hybrid 纯 ZWD 胜出与泛化分析
│   ├── 20261210_ground_field_v23_s1a/     # v2.3 S1a 空间差值消融（+）
│   └── 20261209_ground_field_v22/         # v2.2 8 臂单机制筛选
├── docs/                                  # 系统研究文档、架构与泛化图件
└── artifacts/                             # 本地保留：原始观测、大型数组与模型权重（不入 Git）
```

### 运行测试与复现实验
```powershell
# 1. 运行全仓单元测试（含因果掩码、Hybrid 门控、T/P 旁路与 query_clock 消融校验）
$env:PYTHONPATH='src;research/engine;.'
python -m pytest -q
python -m pytest research/engine/tests/test_v25_clock.py -q

# 2. 查看或复现 v2.5 队列（需本地 data_v1；严格保持 2020 与 222 测试站 0 读取）
$env:PYTHONPATH='src;.'
python -m research.ground_field_v2.v25_run
```

### 文档快速导航

| 阅读目标 | 直达链接 |
|---|---|
| 查看当前最新实验结论与排行榜 | [v2.5 T/P 报告](experiments/us/20261210_ground_field_v25_plan/REPORT.md) · [v2.4 纯 ZWD 报告](experiments/us/20261210_ground_field_v24_backbone/REPORT.md) · [v2.5 tp_clock 消融](experiments/us/20261211_ground_field_v25_tp_clock/REPORT.md) · [2019 泛化分析](experiments/us/20261210_ground_field_v24_backbone/GENERALIZATION_ANALYSIS.md) |
| 系统理解研究动机、指标与历史基线 | [研究导读](docs/research/11_RESEARCH_GUIDE.md) · [模型原理](docs/research/03_MODELS.md) · [评价指标](docs/research/04_EVALUATION.md) · [核心对照](docs/research/05_EXPERIMENTS.md) · [精确结果表](docs/research/06_RESULTS.md) |
| 核查数据划分、因果规则与证据边界 | [数据与任务](docs/research/02_DATA_AND_TASKS.md) · [证据与边界](docs/research/07_EVIDENCE_AND_LIMITS.md) · [可复现索引](docs/research/09_REPRODUCIBILITY.md) · [完整 147 实验目录](docs/research/13_EXPERIMENT_CATALOG.md) |
| 项目当前入口与存储精简记录 | [当前研究入口](docs/CURRENT_RESEARCH.md) · [最新进展](docs/research/12_STATUS.md) · [数据精简说明](maintenance/compact_20261127/README.md) · [交接总纲](HANDOFF_FOR_GPT.md) · [快速上手](docs/GETTING_STARTED.md) |

> **同步边界声明**：Git 仓库仅同步代码、配置、图表与轻量统计 JSON/Markdown 证据；原始观测、模型权重、大型数组与个人凭据均保留本地。仓库名沿用早期探索命名，当前主线为统一连续时空场与解耦联合概率建模。
