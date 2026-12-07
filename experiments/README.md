# 实验导航

本目录保存逐实验的轻量证据：协议、报告、指标 JSON、状态与配对汇总。原始观测、权重、大数组和缓存不进入 Git；它们的本地位置见[产物说明](../artifacts/README.md)。

完整旧目录机器索引在[LEGACY_INDEX.md](LEGACY_INDEX.md)。研究结论与指标口径以[docs/research](../docs/research/README.md)为准；本页只负责“去哪个目录找证据”。

## 先看哪里

| 你想找 | 入口 |
|---|---|
| 当前结论与推荐模型 | [docs/research/06_RESULTS.md](../docs/research/06_RESULTS.md) |
| E1–E6 实验注册表 | [docs/research/05_EXPERIMENTS.md](../docs/research/05_EXPERIMENTS.md) |
| 指标定义与不可比规则 | [docs/research/04_EVALUATION.md](../docs/research/04_EVALUATION.md) |
| 证据边界与负结果 | [docs/research/07_EVIDENCE_AND_LIMITS.md](../docs/research/07_EVIDENCE_AND_LIMITS.md) |
| 147 个旧目录的机器索引 | [LEGACY_INDEX.md](LEGACY_INDEX.md) |

## 按实验族找

| 实验 | 问题 | 代表证据 |
|---|---|---|
| E1 | 数据与评价合同 | [数据与任务](../docs/research/02_DATA_AND_TASKS.md)、[评价协议](../docs/research/04_EVALUATION.md) |
| E2.1 | 固定支撑背景场是否可用 | [p14 正式实验](us/20261124_fixed_support_encoder_p14_formal/REPORT.md) |
| E2.2 | 历史创新校正是否优于背景 | [I1 主评价](us/20261125_warm_joint_precision/combined_precision/REPORT.md)、[补充日历](us/20261125_innovation_calendar15/REPORT.md) |
| E2.3 | Joint 当前场是否优于 I1 | [主日历](us/20261126_directed_lag_v2/paired_calendar8/REPORT.md)、[补日历](us/20261126_directed_lag_v2/paired_calendar15/REPORT.md) |
| E3.1 | 时序骨干是否优于持久性 | [时序预报筛选](us/20261125_temporal_forecast_screen/REPORT.md) |
| E3.2 | Joint v2 是否优于同预算对照 | [主日历](us/20261126_directed_lag_v2/paired_calendar8/REPORT.md)、[补日历](us/20261126_directed_lag_v2/paired_calendar15/REPORT.md) |
| E3.3 | H_delta / factorized 消融 | [有向传递配对报告](us/20261126_directed_lag_v2/paired_calendar8/REPORT.md) |
| E4.1 | 天气相关高斯基线 | [GP 过程 seed17](us/20261126_gp_process/s17/summary/REPORT.md)、[seed42](us/20261126_gp_process/s42/summary/REPORT.md) |
| E4.2 | Affine 传输 | [新基础场配对](us/20261126_best_base_diffusion_fusion/paired/REPORT.md)、[天气 G265 之上](us/20261126_weather_transport/paired/REPORT.md) |
| E4.3 | Local 扩散 | [新基础场配对](us/20261126_best_base_diffusion_fusion/paired/REPORT.md) |
| E4.4 | K16 均值保持 | [独立配对中心化](us/20261126_independent_pair_centering/paired/REPORT.md) |
| E4.5 | 天气尺度与重尾 | [天气尺度尾部](us/20261126_weather_scale_tail/paired/REPORT.md) |
| E4.6 | 频域分支 | [联合谱试点](us/20261125_joint_spectral_pilot_v2/REPORT.md)、[native 概率谱](us/20261126_native_weather_probability/paired_spectral/REPORT.md) |
| E5.1–E5.3 | 欧洲 VMF3 与概率 | [欧洲 VMF3 报告](../research/europe_vmf3_20261126/REPORT.md)、[欧洲迁移报告](../research/europe_transfer_20261126/REPORT.md) |
| E6.1 | 负结果与未成立的主张 | [证据与边界](../docs/research/07_EVIDENCE_AND_LIMITS.md) |
| E6.2 | 新协议提案，尚未执行 | [地形–时序扩散 v2 规范](../docs/superpowers/specs/2026-11-23-terrain-temporal-diffusion-v2.md) |

## 目录结构

- us/：美国实验。一个实验目录下通常有多个子运行：s17、s42、calendar8、calendar15、paired、summary。
- europe/：欧洲实验的轻量入口。
- legacy/：147 个旧实验的 README 存根；正文指回 us/ 或欧洲的实际来源目录。
- [index.json](index.json)：旧索引生成器的机器清单，保留原分类与来源，不代表当前结论。

## 一个实验目录里看什么

| 文件 | 用途 |
|---|---|
| REPORT.md | 人读的结论、表、边界；优先看这个 |
| summary.json | 配对差值、区间、聚合后的机器可读结果 |
| metrics.json | 单个子运行的指标 |
| status.json | 运行状态；不等于科学结论 |
| protocol.json | 数据、预算、条件、评价合同 |
| manifest.json | 权重/产物来源与哈希 |

## 阅读顺序

1. 先在[实验注册表](../docs/research/05_EXPERIMENTS.md)找到 E 编号与对照。
2. 打开本页对应目录的 REPORT.md，确认任务、数据角色、指标与聚合单位。
3. 需要区间或复算时看 summary.json；需要协议时看 protocol.json。
4. 旧目录只用于追溯；不要用旧编号或旧协议覆盖新文档。

## 维护

新增实验时：建立 us/日期_短名/ 或 europe/日期_短名/ 目录，写 REPORT.md 与 summary.json，在[实验注册表](../docs/research/05_EXPERIMENTS.md)加一行，再更新[结果总表](../docs/research/06_RESULTS.md)。旧目录不重命名，避免破坏证据路径与外部引用。
