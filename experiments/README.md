# 实验与结果导航

[当前模型、结果与代码](us/README.md) · [2026 年 11 月美国实验归档](archive-2026-11/)

[项目首页](../README.md) · [核心实验优化对照](../docs/research/05_EXPERIMENTS.md) · [147条完整登记目录](../docs/research/13_EXPERIMENT_CATALOG.md) · [最新进展](../docs/research/12_STATUS.md)

## 怎样看每个实验的效果

1. 在[核心实验页](../docs/research/05_EXPERIMENTS.md)阅读“问题、改动、基线、结果、判断”。
2. 在[完整目录](../docs/research/13_EXPERIMENT_CATALOG.md)找到具体条目，进入原报告及指标/合同JSON。
3. 核对区域、日期、站点角色、信息条件、时效和指标，再理解改善幅度。术语见[导读](../docs/research/11_RESEARCH_GUIDE.md)，公式见[指标详解](../docs/research/04_EVALUATION.md)。

## 核心实验族

| 实验族 | 看什么改进 | 原始证据入口 |
|---|---|---|
| E1 数据合同 | 条件站、目标站、允许变量与评价日期 | [数据与任务](../docs/research/02_DATA_AND_TASKS.md) |
| E2 当前重建 | 背景续训、空间特征、时间模块、I0/I1/I2及Joint当前输出 | [背景对照](archive-2026-11/20261125_p14_continuous_fusion/REPORT.md)、[创新同队列](archive-2026-11/20261125_warm_joint_precision/combined_precision/REPORT.md) |
| E3 六小时预报 | 持久性、历史分支H_delta、factorized与Joint | [主日期](archive-2026-11/20261126_directed_lag_v2/paired_calendar8/REPORT.md)、[补充日期](archive-2026-11/20261126_directed_lag_v2/paired_calendar15/REPORT.md) |
| E4 概率 | 当前Joint匹配G265/Affine/Local、raw/K16、历史重尾与频域 | [当前融合raw/K16](archive-2026-11/20261126_best_base_diffusion_fusion/paired/REPORT.md) |
| E5 欧洲 | 区域内独立训练、物理背景对齐/融合、匹配概率 | [独立训练](../research/europe_transfer_20261126/REPORT.md)、[VMF3融合](../research/europe_vmf3_20261126/REPORT.md) |
| E6 探索与新方案 | 未形成稳定收益的对照、完整连续生成方案P0 | [当前问题](../docs/research/12_STATUS.md)、[P0验收](../docs/research/10_EXECUTION_AND_P0.md) |

## 目录和证据身份

美国实验有137个目录，欧洲有2个区域目录；旧147条索引还包含8个研究协调/审阅条目。legacy/的147份README是旧导航副本，不能再算成147次新增实验。[旧机器索引](index.json)和[旧全索引](LEGACY_INDEX.md)按历史身份保留。

REPORT.md/RESULTS.md解释结果，summary.json或results.json提供机器指标，protocol/lock约束数据与预算，status.json只表示相应子运行的声明。缺少状态声明时标记证据未定位，不按指标文件存在就判定完成。原始观测、权重、大数组在本地；存储与恢复范围见[精简说明](../maintenance/compact_20261127/README.md)。

新增科学实验保留独立目录、协议、报告和JSON，更新当前实验对照与进展。历史目录、指标和科学锁保持原文。
