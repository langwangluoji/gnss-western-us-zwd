<div align="center">

# Western-US GNSS Tropospheric ZWD Field Reconstruction & Forecasting

**稀疏 GNSS 天顶湿延迟（ZWD）连续时空场重建、短临预报与解耦联合概率建模**

[![v2.1 Status](https://img.shields.io/badge/Ground_Field_v2.1-Complete-16a34a?style=flat-square)](experiments/us/20261209_ground_field_v2_refinement/README.md)
[![v2.2 Status](https://img.shields.io/badge/Ground_Field_v2.2-Running-7c3aed?style=flat-square)](experiments/us/20261209_ground_field_v22/README.md)
[![Tests](https://img.shields.io/badge/pytest-656_passed-2563eb?style=flat-square)](experiments/us/20261209_ground_field_v22/README.md)
[![2020 Terminal](https://img.shields.io/badge/2020_Terminal_Eval-Locked-dc2626?style=flat-square)](docs/research_notes/2026-12-09-ground-field-v2-design.md)
[![Region](https://img.shields.io/badge/Region-Western_US_%2B_Europe-0891b2?style=flat-square)](docs/research/02_DATA_AND_TASKS.md)

[v2.1 完整成果](experiments/us/20261209_ground_field_v2_refinement/README.md) · [v2.2 运行中队列](experiments/us/20261209_ground_field_v22/README.md) · [研究导读](docs/research/11_RESEARCH_GUIDE.md) · [模型原理](docs/research/03_MODELS.md) · [指标详解](docs/research/04_EVALUATION.md) · [历史基准对照](docs/research/05_EXPERIMENTS.md) · [全部实验目录](docs/research/13_EXPERIMENT_CATALOG.md)

</div>

---

> [!IMPORTANT]
> **最新状态（2026-12-09）**：
> - ✅ **[Ground Field v2.1](experiments/us/20261209_ground_field_v2_refinement/README.md) 已完成发布**（1,473 站新空间块划分、纯 ZWD 输入、2019 开发集 180 起点 × 9 布局）：直接点查询当前场 **`h0 = 10.757 mm`**（40% 密度 **`9.81 mm`**），双尺度潜空间 6 小时预报 **`F6 = 14.662 mm`**，相对高度归算 IDW 均降低约 **19%**；解耦联合协方差模型在严格同均值、同边际方差下将 F6 站对差值 CRPS 降低 **`0.570 mm`**，90% 覆盖率校准至 **`91.84%`**。
> - 🔄 **[Ground Field v2.2](experiments/us/20261209_ground_field_v22/README.md) 精简双种子队列运行中**（全仓 656 项测试通过）：正在系统消融目标时刻时钟、方向性边特征、100 km 空间挖洞、6 帧历史潜场、残差 GRU 递推与增量差分损失。
> - 🔒 **科学隔离**：2020 全年逐时滚动终评与 222 个独立测试站继续保持零读取，待 2019 开发选型冻结后唯一一次执行。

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

## 2. 最新成果：Ground Field v2.1（2019 开发集）

> **评价口径**：美国西部 1,473 站新轨道（908 均值拟合 / 120 内部概率校准 / 223 开发，其中 211 站有标签 / 222 锁定测试），2016–2018 训练（26,304 h），**纯 ZWD 输入（未用 T/P/ERA5）**，2019 年 180 个抽样起点 × 9 套固定布局（10%/20%/40% × 3），双种子（17/42）平均，同步 7 日历日循环分块 Bootstrap 95% 区间。

![Ground Field v2.1 多密度性能与统计检验总览](docs/figures/readme_20261209/v21_performance_dashboard.svg)

### 2.1 多密度均值精度对比（站宏 RMSE / mm，越低越好）

| 模型 / 基线 | 10% 极稀疏 (`h0 / F6`) | **20% 主比较 (`h0 / F6`)** | 40% 稠密 (`h0 / F6`) | 20% 相对高度 IDW 改善 (`h0 / F6`) |
|---|---:|---:|---:|---:|
| **`point_local`（直接点查询）** | `11.98 / 16.02` | **`10.757` / `15.158`** | **`9.81` / `14.59`** | `−2.576 / −2.948 mm` |
| **`latent_local`（双尺度潜空间）** | **`11.75 / 15.45`** | `11.011` / **`14.662`** | `10.55` / **`14.22`** | `−2.323 / −3.444 mm` |
| `point_physical`（固定 H=2 km 底座） | `12.31 / 16.11` | `11.492 / 15.329` | `10.84 / 14.82` | `−1.841 / −2.777 mm` |
| 强物理基线：`height_idw`（H=2 km） | `13.95 / 18.42` | `13.333 / 18.106` | `13.02 / 17.86` | — |
| 弱基线：平面 `idw` | `20.26 / 23.56` | `19.665 / 23.202` | `19.27 / 22.81` | — |
| 空间季节-日内气候态 | `32.25 / 32.15` | `32.245 / 32.152` | `32.25 / 32.15` | — |

- **显著配对差异（20% 主比较）**：`latent_local − point_local` 在 F6 上为 **`−0.496 mm`**（95% CI `[−0.705, −0.280]`），在 h0 上为 **`+0.253 mm`**（95% CI `[+0.092, +0.410]`）。
- **独立概率校准结果（`latent_local`，同均值、同边际方差）**：Rank-32 相关模型将 F6 站对差值 CRPS 从 `9.364 mm` 降至 **`8.794 mm`**（净改善 **`−0.570 mm`**，95% CI `[−0.631, −0.512]`），F6 名义 90% 覆盖率为 **`91.84%`**（首轮联合训练 99.95% 过覆盖问题已彻底解决）。
- **原始证据与透明说明**：完整回执见 [v2.1 报告](experiments/us/20261209_ground_field_v2_refinement/README.md)、[summary.json](experiments/us/20261209_ground_field_v2_refinement/summary.json) 与 [baselines.json](experiments/us/20261209_ground_field_v2_refinement/baselines.json)。（注：v2.1 中 `min_delta=0.05 mm` 同时控制最佳权重保存与早停，v2.2 已彻底解耦。）

---

## 3. 研究演进与正在运行的 Ground Field v2.2

![项目演进路线与数据隔离协议](docs/figures/readme_20261209/research_roadmap.svg)

当前正在运行的 **[Ground Field v2.2 精简队列](experiments/us/20261209_ground_field_v22/README.md)**（提交 `2331843`，全仓 656 项 `pytest` 通过）针对 v2.1 发现的瓶颈做单变量配对验证：
- **工程基准修复**：解耦 `best.pt` 保存与早停阈值；仅由 908 拟合站固定锚点地理域；
- **第一阶段（空间/时钟/采样）**：查询端目标时刻日/年时钟、有符号方向性边特征（`Δx, Δy, Δh` 末层零初始化）、已通过距离诊断触发的 **100 km 空间挖洞**（训练近邻 P50/P90 为 `27.1/81.4 km` vs 开发集 `52.5/107.7 km`），外加在 120 内部校准站拟合的零训练点/潜凸组合；
- **第二阶段（时序预报专项）**：**6 帧历史潜场**（`t−12..t`）、**共享残差 GRU 逐时递推**、**增量输出 + 差分损失（权重 0.2）**；
- **概率升级**：冻结最优均值后对比对角、Rank-32 与 Rank-64，并补齐 64 样本 **Energy Score** 与 100 km 空间组重采样敏感性。

---

## 4. 历史基准轨道（2026-11-26：905 站美国主线 & 欧洲独立验证）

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

## 5. 仓库结构与快速复现

```text
gnss-western-us-zwd/
├── src/gnss_field/                 # 核心 Python 包（含 ground_field v2 模型、因果数据读取、解耦校准与统计检验）
├── research/
│   ├── ground_field_v2/            # Ground Field v2.1 / v2.2 训练队列、诊断脚本与评估入口
│   └── engine/                     # 历史 905 站与欧洲研究工具及全仓单元测试（656 项 pytest）
├── experiments/us/                 # 轻量实验证据（协议、指标 JSON/CSV、学习曲线、检查点哈希与复核报告）
│   ├── 20261209_ground_field_v2_refinement/  # v2.1 完整成果
│   └── 20261209_ground_field_v22/            # v2.2 精简机制实验队列
├── docs/
│   ├── figures/                    # 项目图表（含最新 readme_20261209 矢量图）
│   ├── research/                   # 系统文档（导读、数据任务、模型原理、指标、147 条实验总目录）
│   └── research_notes/             # Ground Field v2 设计方案与预登记文档
└── artifacts/                      # 本地保留：原始观测、大型数组与模型权重（不入 Git）
```

### 运行全仓测试与查看最新实验
```powershell
# 1. 运行全仓 656 项回归测试（含因果掩码、解耦协方差、早停解耦与旧权重兼容）
$env:PYTHONPATH='src;research/engine;.'
python -m pytest -q

# 2. 复现 / 断点恢复 Ground Field v2.2 开发队列（需本地已准备 data_v1；不触碰 2020 与测试站）
python -m research.ground_field_v2.v22_run
```

---

## 6. 文档导航

| 阅读目的 | 入口 |
|---|---|
| 查看最新 v2.1 已验证成果与 v2.2 运行状态 | [v2.1 完成报告](experiments/us/20261209_ground_field_v2_refinement/README.md) · [v2.2 队列说明](experiments/us/20261209_ground_field_v22/README.md) · [v2 设计稿](docs/research_notes/2026-12-09-ground-field-v2-design.md) |
| 从头理解 GNSS ZWD 问题、指标与历史模型 | [论文式研究导读](docs/research/11_RESEARCH_GUIDE.md) · [评价指标详解](docs/research/04_EVALUATION.md) · [模型原理](docs/research/03_MODELS.md) |
| 查历史核心对照与全部 147 条实验目录 | [核心实验对照](docs/research/05_EXPERIMENTS.md) · [精确结果表](docs/research/06_RESULTS.md) · [完整目录](docs/research/13_EXPERIMENT_CATALOG.md) |
| 核查数据隔离、代码复现与存储边界 | [数据与任务](docs/research/02_DATA_AND_TASKS.md) · [证据边界](docs/research/07_EVIDENCE_AND_LIMITS.md) · [模型注册表](docs/research/09_REPRODUCIBILITY.md) · [数据精简说明](maintenance/compact_20261127/README.md) |
| 项目交接与状态总览 | [最新进展页](docs/research/12_STATUS.md) · [交接文档](HANDOFF_FOR_GPT.md) · [快速上手](docs/GETTING_STARTED.md) |

> **同步边界说明**：仓库仅同步代码、配置、图表与轻量统计证据；原始观测数据、模型权重、大型数组与凭据均保留在本地。仓库名保留早期 GAN 探索阶段命名，当前主线为统一连续时空场与解耦概率建模。
