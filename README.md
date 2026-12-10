<div align="center">

# Western-US GNSS Tropospheric ZWD Field Reconstruction & Forecasting

**稀疏 GNSS 天顶湿延迟（ZWD）连续时空场重建、短临预报与解耦联合概率建模**

[![v2.4 Status](https://img.shields.io/badge/Ground_Field_v2.4-Hybrid_Winner-16a34a?style=flat-square)](experiments/us/20261210_ground_field_v24_backbone/REPORT.md)
[![v2.3 S1a](https://img.shields.io/badge/Ground_Field_v2.3-S1a_Accepted-0891b2?style=flat-square)](experiments/us/20261210_ground_field_v23_s1a/README.md)
[![Tests](https://img.shields.io/badge/pytest-667_passed-2563eb?style=flat-square)](experiments/us/20261210_ground_field_v24_backbone/verification.json)
[![2020 Terminal](https://img.shields.io/badge/2020_Terminal_Eval-Locked-dc2626?style=flat-square)](docs/research_notes/2026-12-09-ground-field-v2-design.md)
[![Region](https://img.shields.io/badge/Region-Western_US_%2B_Europe-0891b2?style=flat-square)](docs/research/02_DATA_AND_TASKS.md)

[v2.4 Hybrid 报告](experiments/us/20261210_ground_field_v24_backbone/REPORT.md) · [时空泛化图解](experiments/us/20261210_ground_field_v24_backbone/GENERALIZATION_ANALYSIS.md) · [v2.2 机制消融](experiments/us/20261209_ground_field_v22/REPORT.md) · [研究导读](docs/research/11_RESEARCH_GUIDE.md) · [模型原理](docs/research/03_MODELS.md) · [指标详解](docs/research/04_EVALUATION.md) · [历史基准对照](docs/research/05_EXPERIMENTS.md)

</div>

---

> [!IMPORTANT]
> **最新突破（2026-12-10）**：
> - 🏆 **[Ground Field v2.4](experiments/us/20261210_ground_field_v24_backbone/REPORT.md) 正式选出新轨道最强唯一主干——`Hybrid`（共享因果编码 + 动态门控双支路 + 100 km 挖洞 + `S1a` 空间站对差）**（全仓 **667** 项 `pytest` 通过）：
>   - **20% 主密度（双种子均值，2019 开发集 180 起点，纯 ZWD）**：当前场 **`h0 = 10.190 mm`**，6 小时预报 **`F6 = 14.128 mm`**（单种子 `hybrid_42` 达 **`9.999 / 13.883 mm`**；211 有效开发站 `h0` 中位数 **`9.70 mm`**）；
>   - **40% 稠密 / 10% 极稀疏**：40% 密度达 **`h0 = 9.312 / F6 = 13.481 mm`**，10% 极稀疏 **`11.208 / 15.067 mm`**，全密度通过预登记主终点与辅密度非劣门槛；
>   - **物理与概率双优**：垂直高程先验（`∂Z/∂z > +2 mm/km`）违例率 **`0.00%`**；冻结均值后 **`Rank-64`** 相对同边际对角高斯将 F6 站对差值 CRPS 改善 **`−0.411 mm`**（时间块与 100 km 空间组双重显著），小时增量 CRPS 改善 **`~−1.12 mm`**。
> - 📊 **时空泛化诊断已补齐**：详见 [2019 时空泛化图解](experiments/us/20261210_ground_field_v24_backbone/GENERALIZATION_ANALYSIS.md)（含海陆、高海拔/大高差、稀疏距离、Top-12 困难站与逐月季节曲线）。
> - 🔒 **科学隔离**：2020 全年逐时滚动终评与 222 个独立测试站继续保持零读取，待最终冻结后唯一一次执行。

---

## 1. 研究目标与核心架构

卫星导航（GNSS）信号穿过对流层水汽会产生**天顶湿延迟（Zenith Wet Delay, ZWD，单位 mm）**。本项目面向美国西部复杂地形区（25–50°N, 125–110°W，高差近 4,000 m，并含欧洲区域独立外部验证），利用稀疏可见站的因果历史观测，同时解决三项核心任务：

1. **当前场重建（`h0`）**：在任意未观测经纬度与高程位置，实时重建当前时刻连续 ZWD 场；
2. **短临预报（`F1–F6`）**：仅用截至起报时刻的因果历史，连续预报未来 1–6 小时时空演变；
3. **联合概率场（`N(μ, Σ)`）**：给出校准的边际不确定度与跨站/跨时效空间相关性，支持物理一致的集合采样。

![Ground Field v2 统一连续时空架构](docs/figures/readme_20261209/hero_architecture.svg)

### 为什么这套架构有效？
- **显式多尺度局部几何先验**：四头注意力分别初始化于 `50 / 100 / 200 / 400 km` 半径并叠加高差惩罚，避免全区远距站点互相平滑（单此一项将短训 `h0` 从 `16.12 mm` 降至 `11.76 mm`）。
- **点查询 vs 双尺度潜空间的物理分工**：
  - `point_local` 直接跨站读取近邻精确观测，无网格压缩 → **20%/40% 密度下 `h0` 当前场最锐利**；
  - `latent_local` 先汇总到 `8×8 细 + 4×4 粗` 共 80 个固定地理锚点并做粗细全局交互 → **滤除单站噪声、捕捉中尺度水汽演变，所有密度下 `F6` 预报全面胜出**（10% 极稀疏密度下连 `h0` 也反超点查询）。
- **严格解耦的联合协方差校准（`CalibratedField`）**：先冻结整个均值主干，在 120 个独立保留训练站上拟合边际标准差 $s_i$；再冻结 $s_i$ 拟合低秩相关因子 $B_i$：

```math
F_i = \frac{s_i B_i}{\sqrt{1 + \|B_i\|^2}}, \qquad d_i = \frac{s_i}{\sqrt{1 + \|B_i\|^2}}, \qquad \Sigma = F F^\top + \operatorname{diag}(d^2).
```

该构造保证任意相关模型与对角基线具有**完全相同的均值与边际方差 $s_i^2$**，彻底消除方差通胀并实现干净的相关结构归因。

---

## 2. 最新突破：Ground Field v2.4（`Hybrid` 胜出主干与 2019 时空泛化分析）

> **评价口径**：美国西部 1,473 站新轨道（908 均值拟合 / 120 内部概率校准 / 223 开发 [211 站有标签] / 222 锁定测试），2016–2018 训练（26,304 h），**纯 ZWD 输入（未用 T/P/ERA5）**，2019 年 180 个起点 × 9 套固定布局（10%/20%/40% × 3），`40,000` 步早停长训 + `S1a` 空间站对差值约束（`0.25`）+ 100 km 挖洞，双种子（17/42）平均。

### 2.1 `Hybrid` vs `latent` 全密度配对结果（站宏 RMSE / mm，越低越好）

| 站点密度 | `latent` (`h0 / F6`) | 🏆 **`Hybrid` (`h0 / F6`)** | 综合差值 (`Hybrid − latent`) | 7 日时间块 95% CI | 100 km 空间组 95% CI |
|---|---:|---:|---:|---|---|
| **10% 极稀疏** | `11.346 / 15.129` | **`11.208 / 15.067`** | `−0.100` (`−0.138 / −0.062`) | `[−0.199, −0.002]` | `[−0.220, +0.055]` |
| **20% 主比较** | `10.590 / 14.299` | **`10.190 / 14.128`** | **`−0.285`** (`−0.400 / −0.170`) | **`[−0.385, −0.179]`** | **`[−0.411, −0.110]`** |
| **40% 稠密** | `10.020 / 13.753` | **`9.312 / 13.481`** | **`−0.490`** (`−0.708 / −0.272`) | **`[−0.597, −0.373]`** | **`[−0.668, −0.252]`** |

- **解耦概率校准（冻结 `Hybrid` 均值、同边际方差）**：`Rank-64` 相对对角高斯将 **F6 站对差值 CRPS 改善 `−0.411 mm`**（时间块 `[−0.468, −0.358]`、100 km 空间组 `[−0.491, −0.280]`），**小时增量 CRPS 改善 `~−1.12 mm`**（`[−1.199, −1.036]`）；需如实记录权衡：`Energy Score` 上 `Rank-64` 略高于对角约 `+0.02 mm`（`[+0.008, +0.036]`）。
- **梯度与物理单调性**：`50–150 km` 站间差 RMSE 降至 `12.666 mm`（梯度符号一致率 `90.36%`），强变化方向准确率 `76.66%`；高程输入敏感性违例（`∂Z/∂z > +2 mm/km`）占比 **`0.00%`**（均值 `−31.09 mm/km`）。（说明：本轮检验整体 `Hybrid` 结构收益；Stage 2 固定门控/容量对照待按需另行启动。）

### 2.2 2019 全区空间误差分布与多维时空泛化诊断

![2019 开发集全区空间误差分布](docs/figures/v24_generalization_20261210/v24_spatial_error_map.png)

![多维空间与季节泛化分层](docs/figures/v24_generalization_20261210/v24_stratified_generalization.png)

- **代表站与地形/稀疏表现**：
  - 高海拔大高差山区 **`P490`**（海拔 `2,622 m`，与最近训练站高差 **`2,496 m`**）全年 `h0 = 8.09 / F6 = 11.47 mm`；内陆稀疏远距 **`P013`**（最近训练站 **`180.9 km`**）全年 `h0 = 10.80 / F6 = 11.32 mm`；海岸低海拔 **`MIG1`**（距海岸 `1.7 km`）受海洋水汽变化影响为 `13.96 / 18.57 mm`。
  - **误差极值与季节律动**：全区最难站集中在南缘外海孤岛 **`GUAX`**（距最近训练站 **`430.6 km`**，`28.55 / 32.36 mm`）与加湾北岸 **`TNPP`**（`25.20 / 26.30 mm`）；全年误差冬季 2 月最低（`h0 = 7.42 / F6 = 11.17 mm`），7–8 月季风与强对流期达峰（`h0 = 13.02–13.81 / F6 = 16.56–16.86 mm`）。
  - 更多图表与完整逐站/分层数据：[4 类典型站点全年曲线](docs/figures/v24_generalization_20261210/v24_representative_stations_curves.png) · [Top-12 困难站与物理驱动散点](docs/figures/v24_generalization_20261210/v24_worst_stations_and_error_drivers.png) · [完整时空泛化分析报告](experiments/us/20261210_ground_field_v24_backbone/GENERALIZATION_ANALYSIS.md)。

---

## 3. 演进对比：Ground Field v2.1 → v2.2 → v2.3（2019 开发集）

> **说明**：各轮均使用同一套美国西部 1,473 站新轨道（纯 ZWD），随工程修复、长训收敛与机制消融逐级演化。

![Ground Field v2.1 多密度性能与统计检验总览](docs/figures/readme_20261209/v21_performance_dashboard.svg)

### 3.1 v2.1 基准多密度对照（12,000 步）

| 模型 / 基线 | 10% 极稀疏 (`h0 / F6`) | **20% 主比较 (`h0 / F6`)** | 40% 稠密 (`h0 / F6`) | 20% 相对高度 IDW 改善 (`h0 / F6`) |
|---|---:|---:|---:|---:|
| **`point_local`（直接点查询）** | `11.98 / 16.02` | **`10.757` / `15.158`** | **`9.81` / `14.59`** | `−2.576 / −2.948 mm` |
| **`latent_local`（双尺度潜空间）** | **`11.75 / 15.45`** | `11.011` / **`14.662`** | `10.55` / **`14.22`** | `−2.323 / −3.444 mm` |
| `point_physical`（固定 H=2 km 底座） | `12.31 / 16.11` | `11.492 / 15.329` | `10.84 / 14.82` | `−1.841 / −2.777 mm` |
| 强物理基线：`height_idw`（H=2 km） | `13.95 / 18.42` | `13.333 / 18.106` | `13.02 / 17.86` | — |
| 弱基线：平面 `idw` | `20.26 / 23.56` | `19.665 / 23.202` | `19.27 / 22.81` | — |
| 空间季节-日内气候态 | `32.25 / 32.15` | `32.245 / 32.152` | `32.25 / 32.15` | — |

- v2.1 中 `CalibratedField (Rank-32)` 将 F6 站对差值 CRPS 从 `9.364 mm` 降至 `8.794 mm`（`−0.570 mm`），F6 名义 90% 覆盖率校准至 `91.84%`。完整回执见 [v2.1 报告](experiments/us/20261209_ground_field_v2_refinement/README.md)。

---

## 4. Ground Field v2.2 & v2.3 机制消融摘要

![项目演进路线与数据隔离协议](docs/figures/readme_20261209/research_roadmap.svg)

**[Ground Field v2.2](experiments/us/20261209_ground_field_v22/REPORT.md)** 完成 8 臂单机制消融（16,000 步），**[Ground Field v2.3 (`S1a`)](experiments/us/20261210_ground_field_v23_s1a/README.md)** 进一步验证空间站对一阶差值损失通过双种子一致晋级标准（相对 `hole_ctrl` 综合改善 `−0.113 mm`，7 日块 95% CI `[−0.155, −0.073]`），直接奠定了 v2.4 的底座：

### 4.1 v2.2 机制消融结果（双种子均值，站宏 RMSE / mm）

| 模型 / 机制 | 10% 极稀疏 (`h0 / F6`) | **20% 主比较 (`h0 / F6`)** | 40% 稠密 (`h0 / F6`) | 结论 |
|---|---:|---:|---:|---|
| 🏆 **`hole`（100 km 空间挖洞）** | **`11.667 / 15.252`** | **`10.924 / 14.492`** | `10.407` / **`13.958`** | **v2.2 全场双种子综合第一**；双种子稳跑满 16k 步 |
| `clock`（目标时刻日/年时钟） | `11.722 / 15.323` | `10.978 / 14.584` | `10.477 / 14.041` | 双种子稳定，次佳 |
| `history`（6 帧历史潜场） | `11.801 / 15.376` | `11.024 / 14.654` | `10.505 / 14.154` | 双种子稳定，未超单帧潜空间 |
| `rollout`（6 帧 + 残差 GRU） | `11.791 / 15.438` | `11.044 / 14.688` | `10.473 / 14.092` | 与 `history` 持平，未见额外递推增益 |
| `point` / `latent` / `direction` | `12.23–12.39 / 15.66–16.44` | `11.24–11.54 / 14.95–15.65` | `10.31–11.07 / 14.44–15.10` | `seed17` 强（`direction_17` 达 `10.77/14.45`），均值受 `seed42` 6–7k 步早停拖高 |
| `increment`（增量 + 差分损失） | `12.737 / 16.222` | `11.927 / 15.508` | `11.456 / 15.054` | 明确负收益，淘汰 |
| 🌟 **`fusion_17`（0.3 点 + 0.7 潜）** | **`11.369 / 15.176`** | **`10.497 / 14.419`** | **`9.823 / 13.863`** | 零训练融合（120 校准站选权），启发了 v2.4 `Hybrid` |

### 4.2 v2.2 独立概率比较（冻结相同均值与边际方差，2,000 次 Bootstrap）

| 相关模式（相对对角高斯） | F6 站对差值 CRPS 改善 | 7 日历日时间 95% CI | 100 km 空间组 95% CI | 小时增量 CRPS 95% CI | Energy Score 95% CI |
|---|---:|---|---|---|---|
| `Rank-32` | `−0.579 mm` | `[−0.637, −0.522]` | `[−0.768, −0.284]` | `[−1.536, −1.349]` | `[−0.012, +0.023]` |
| 🏆 **`Rank-64`** | **`−0.600 mm`** | **`[−0.664, −0.537]`** | **`[−0.809, −0.269]`** | **`[−1.718, −1.497]`** | `[−0.022, +0.010]` |

> 原始证据：[v2.2 报告](experiments/us/20261209_ground_field_v22/REPORT.md) · [v2.3 S1a 报告](experiments/us/20261210_ground_field_v23_s1a/README.md) · [v2.3 comparison.json](experiments/us/20261210_ground_field_v23_s1a/comparison.json)。

---

## 5. 历史基准轨道（2026-11-26：905 站美国主线 & 欧洲独立验证）

> 以下结果属于早期 905 站划分（410 训练 / 137 开发 [135 有标签] / 138 隔离确认；2020 主/补日历；含气象特征）与欧洲独立区域复现，与新轨道 1,473 站/纯 ZWD 口径分开建表、不混排。

| 区域与任务 | 推荐 / 核心方案 | 关键对比基线 | 核心实测指标 | 相对提升 | 原始证据 |
|---|---|---|---|---|---|
| **美国当前场 (`h0`)** | 历史创新 `I1` | Joint 当前输出 (`10.327`) | 合并站宏 RMSE **`10.320 mm`** | CI 跨零，保留 `I1` | [E2 对照](docs/research/05_EXPERIMENTS.md) |
| **美国 6h 预报 (`F6`)** | 联合预报 `Joint v2` | `I1` 起点持久性 (`16.220`) | 合并站宏 RMSE **`15.054 mm`** | **`−7.19%`** (`−1.166 mm`) | [E3 对照](docs/research/05_EXPERIMENTS.md#e3-六小时预报整体能力与有向模块增量) |
| **美国 F6 概率场** | `G265` / `Affine` / `Local` | 共享 `Joint v2` 均值（raw K32） | Fair CRPS **`7.658 / 8.750 mm`** | `G265` 贡献 95%+ 联合增益 | [E4 对照](docs/research/05_EXPERIMENTS.md#e4-概率场强高斯基线仿射和非线性传输) |
| **欧洲外部验证 (`h0`)** | **VMF3 物理融合场** | 原欧洲 `I1` (`15.928`) / Aligned (`12.666`) | 2024 59 站 micro RMSE **`11.406 mm`** | **`−28.39%`**（较 Aligned `−9.95%`） | [E5 对照](docs/research/05_EXPERIMENTS.md#e5-欧洲独立训练的区域复现与物理背景融合) |

<details>
<summary>展开：查看常用术语速查与 K16 对称化说明</summary>

- **站宏 RMSE / micro RMSE**：每站先算 RMSE 再跨站等权平均（防止密集区/高完整率站掩盖边缘站） / 所有有效记录合并计算 RMSE。
- **CRPS / 站对差值 CRPS / 小时增量 CRPS**：分别评价单点预测分布、两站之差的空间相关分布、以及相邻小时变化的时间相关分布（单位 mm，越小越好）。
- **主日历 / 补日历（旧轨道）**：2020 年每月 8–10 日 / 15–17 日各 36 天（均已开发暴露；新轨道 Ground Field v2 已改为 2016–2018 连续全年训练、2019 开发、2020 全年逐时滚动终评）。
- **旧轨道 K16 均值保持版本**：对两个独立完整场做 $Z_{\mathrm{pair}} = \mu_{\mathrm{Joint}} + (Z - Z')/\sqrt{2}$，K16 Local 的 F6 fair CRPS 为 `7.696 / 8.794 mm`，相对同版本 Affine 在两组日期区间均跨零，与 raw K32 分表报告。

</details>

---

## 6. 仓库结构与快速复现

```text
gnss-western-us-zwd/
├── src/gnss_field/                 # 核心 Python 包（ground_field v2/v2.4 Hybrid 模型、因果读取、Sobolev 损失与解耦校准）
├── research/
│   ├── ground_field_v2/            # Ground Field v2.1–v2.4 训练队列（v24_run.py / v24_evaluate.py 等）
│   └── engine/                     # 历史 905 站与欧洲研究工具及全仓单元测试（667 项 pytest）
├── experiments/us/                 # 轻量实验证据（协议、指标 JSON/CSV、诊断分层、检查点哈希）
│   ├── 20261210_ground_field_v24_backbone/   # v2.4 Hybrid 胜出结果与时空泛化诊断
│   ├── 20261210_ground_field_v23_s1a/        # v2.3 S1a 空间站对差值损失晋级结果
│   ├── 20261209_ground_field_v22/            # v2.2 精简机制实验队列
│   └── 20261209_ground_field_v2_refinement/  # v2.1 基准成果
├── docs/
│   ├── figures/                    # 项目图表（含 v24_generalization_20261210 与 readme_20261209）
│   ├── research/                   # 系统文档（导读、数据任务、模型原理、指标、147 条实验总目录）
│   └── research_notes/             # Ground Field v2 设计方案与预登记文档
└── artifacts/                      # 本地保留：原始观测、大型数组与模型权重（不入 Git）
```

### 运行全仓测试与查看最新实验
```powershell
# 1. 运行全仓 667 项回归测试（含因果掩码、Hybrid 门控上下文、解耦协方差与旧权重兼容）
$env:PYTHONPATH='src;research/engine;.'
python -m pytest -q

# 2. 复现 / 核验 Ground Field v2.4 开发队列（需本地已准备 data_v1；不触碰 2020 与测试站）
$env:PYTHONPATH='src;.'
python -m research.ground_field_v2.v24_run
```

---

## 7. 文档导航

| 阅读目的 | 入口 |
|---|---|
| 查看最新 v2.4 `Hybrid` 胜出结果与时空泛化图解 | [v2.4 报告](experiments/us/20261210_ground_field_v24_backbone/REPORT.md) · [时空泛化分析](experiments/us/20261210_ground_field_v24_backbone/GENERALIZATION_ANALYSIS.md) · [v2.3 S1a](experiments/us/20261210_ground_field_v23_s1a/README.md) · [v2.2 队列](experiments/us/20261209_ground_field_v22/REPORT.md) |
| 从头理解 GNSS ZWD 问题、指标与历史模型 | [论文式研究导读](docs/research/11_RESEARCH_GUIDE.md) · [评价指标详解](docs/research/04_EVALUATION.md) · [模型原理](docs/research/03_MODELS.md) |
| 查历史核心对照与全部 147 条实验目录 | [核心实验对照](docs/research/05_EXPERIMENTS.md) · [精确结果表](docs/research/06_RESULTS.md) · [完整目录](docs/research/13_EXPERIMENT_CATALOG.md) |
| 核查数据隔离、代码复现与存储边界 | [数据与任务](docs/research/02_DATA_AND_TASKS.md) · [证据边界](docs/research/07_EVIDENCE_AND_LIMITS.md) · [模型注册表](docs/research/09_REPRODUCIBILITY.md) · [数据精简说明](maintenance/compact_20261127/README.md) |
| 项目交接与状态总览 | [最新进展页](docs/research/12_STATUS.md) · [交接文档](HANDOFF_FOR_GPT.md) · [快速上手](docs/GETTING_STARTED.md) |

> **同步边界说明**：仓库仅同步代码、配置、图表与轻量统计证据；原始观测数据、模型权重、大型数组与凭据均保留在本地。仓库名保留早期 GAN 探索阶段命名，当前主线为统一连续时空场与解耦概率建模。
