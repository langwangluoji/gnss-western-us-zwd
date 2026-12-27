## 2026 年 12 月 27 日 · 架构重训与误差相关

[第二阶段配对实验](../experiments/us/20261227_architecture_refinement/)已在本机完成六个新架构各两个种子的 26,000 步训练。2019 开发评价保留[原图 111 的两个 26,000 步成员](../experiments/us/20261227_architecture_refinement/mean_freeze.json)。182 个参考代码时，当前站均 RMSE 为 9.3569 mm。固定方向偏置降低 0.0264 mm，近广差分使 25 km 内月内站差误差降低 0.035%，均未过各自的预定门槛。40,000 步续训结果单列。

学习更新相对重跑在当前和未来 1–5 小时分别多出 0.195 和 0.280 mm。精确缓存复用保持六个对齐均值相同，在线中位时延下降 14.0% 和 18.1%。75–150 km 的站对实测月内平均相关为 0.851，当前及第六小时误差相关为 0.101 和 0.428。原图共享因子使当前站均值的区间从欠覆盖转为过覆盖。以上均为已暴露开发集结果。本轮未启用保留评价，独立确认仍待新协议。

## 2026 年 12 月 27 日 · 稀疏站网下的空间尺度与观测价值

[空间机制、物理与时间分支复核](../experiments/us/20261227_field_mechanisms/)使用 2019 年开发数据及既有已评价样本，原冻结评价保持不变。固定每次读取 64 站时，在距离相近的候选中均衡方向，比相邻距离排名内随机选择少 0.181 mm 误差，比直接选择最近站多 0.138 mm。100 km 距离图中，最低三分之一非恒定模态贡献起报均方误差改善的 73.9%。近邻站月内差异按观测方差放大后，误差增加 0.743 mm。

整柱保留原图模型，近地层单独解释指数尺度。2024 参考站拟合的共享偏移仅作为待验证候选。第 4–7 天均值仍受益于起报信息，本轮未找到第 30 或 90 天超出季节项的明确逐日增益。[同样本经验模型对照](../experiments/us/20261227_zwd_baselines/)与[公开核验入口](../experiments/us/20261227_field_mechanisms/verify.py)分别保留。

## 2026 年 12 月 26 日 · 稀疏站网下的空间学习与泛化

[冻结后的新位置验证](../experiments/us/20261225_field_learning/evidence/)覆盖 2025 年 1 月至 2026 年 10 月。150 个预选位置中有 148 站满足评分门槛，起报时纳入 264,853 条记录。完整图、匹配注意力和高程改正克里金的站均重建 RMSE 分别为 10.729、11.124 和 12.673 mm。固定主模型在 56 种方案中排第七，与最低值的差为 0.026 mm，逐项区间跨零。验证时段的其他站点已用于早期研究，本项评价针对区域内新增位置。

[模型实现与复算](../experiments/us/20261225_field_learning/) · [同样本对照](../experiments/us/20261225_field_learning/REVIEW_2019.md) · [地理范围与新位置选择](../experiments/us/20261225_field_learning/evaluation_plan.json)

当前区域沿用 25°–50°N、125°–110°W 的站网边界。2016–2018 年 908 个站点代码对应 891 个物理组，2019 年 223 个开发代码中有 211 个提供本次评分记录。参考站提供逐时湿延迟，查询点只提供位置和地形等静态描述。探空剖面独立用于整柱和分层对照。30 天及 90 天预报使用单独的逐日模型。

在 182 个参考站的三个布局上，完整图网络的站均重建 RMSE 为 9.357 mm，相对坐标版为 9.318 mm。对 39 个方案和三种站网密度进行[排名复核](../experiments/us/20261225_field_learning/SELECTION_2019.md)，两者差值的同时区间包含零。近站[月内差分检验](../experiments/us/20261225_field_learning/ANOMALIES_2019.md)表明，月均差异与月内变化的恢复程度不同。150 个新位置按另行冻结的方案评价，2019 年结果只用于开发分析。

## 2026 年 12 月 25 日 · 无本站观测的长期湿延迟预报

[英文复算说明与数据来源](../experiments/us/20261225_forecast_evidence/) · [西部长期预报协议](../experiments/us/20261224_horizon90/) · [探空积分与逐年核对](../experiments/us/20261225_forecast_evidence/launch_check/) · [已留存的 90 天预报](../experiments/us/20261224_prospective/)

北美西部 2022–2025 年，分时效模型将前 30 天均值的站点平均 RMSE 从 14.332 降至 13.798 mm。只改动首周便能重现这项收益。第 30 天、第 90 天和第 31–90 天均值的增益区间均包含零。前 90 天均值的结论受季节基准和重抽样设置影响。每次起报后不再接收新观测，原有空间重建与小时滚动结果沿用各自的评价条件。

> [当前模型与结果](../experiments/us/README.md) · [已完成的 v2 2020 年滚动评价](../experiments/us/20261211_ground_field_v2_final_e5_rolling/REPORT_2020_ROLLING.md)

## 历史研究记录（数据隔离状态以当时协议为准）

> 新研究轨道总览：已完成 [v2.5 T/P 旁路与概率评价](../experiments/us/20261210_ground_field_v25_plan/REPORT.md)、[v2.5 tp_clock 单变量消融](../experiments/us/20261211_ground_field_v25_tp_clock/REPORT.md)、[v2.4 Hybrid 纯 ZWD 胜出骨干](../experiments/us/20261210_ground_field_v24_backbone/REPORT.md) 及 v2.1–v2.3 开发验证；2020 全年终评与 222 独立测试站继续保持零读取隔离。

# 当前研究入口

2026-12-11：[v2.5 有限执行队列](../experiments/us/20261210_ground_field_v25_plan/REPORT.md) 已完成：`tp + Rank-64` 全面胜出（20% 密度 **`10.156 / 13.872 mm`**），`tp_st4`（`+0.197 mm`）、[tp_clock](../experiments/us/20261211_ground_field_v25_tp_clock/REPORT.md)（`+0.161 mm`）与隐空间 `LatentGenerator` 均未过筛选，概率模型保留 `Rank-64`。

2026-12-10：[v2.4 长训与动态门控双支路队列](../experiments/us/20261210_ground_field_v24_backbone/REPORT.md) 已完成：`Hybrid + Rank-64` 确立为**纯地面 ZWD 最强主干**（20% 密度 **`10.190 / 14.128 mm`**，[2019 泛化分析](../experiments/us/20261210_ground_field_v24_backbone/GENERALIZATION_ANALYSIS.md)）。2020 与 222 测试站继续保持零读取隔离。

> 当前阅读入口：[最新进展与当前问题](research/12_STATUS.md) · [研究导读](research/11_RESEARCH_GUIDE.md)。

> **旧版页面（2026-12-07 前）**：编号、指标口径与结论以[新研究文档](research/README.md)为准；本页保留原文，仅用于追溯。

截至 2026-12-07。最近一次模型训练与评价停留在 2026-11-26；11-27 完成数据精简；12-07 完成审稿人界面重构。当前没有新训练在跑。

## 先读

- [审稿人指南](REVIEWER_GUIDE.md)：主张-证据映射、证据强度、常见问题、什么会推翻主张。
- [研究进展](RESEARCH_PROGRESS.md)：阶段状态、负结果、下一步门。
- [理论框架](THEORY.md)：问题定义、假设、误差分解、可识别性、已证明与未证明。
- [评价协议](EVALUATION.md)：指标定义、聚合顺序、统计区间、可比性规则。
- [实验矩阵](EXPERIMENTS.md)：每个实验的假设、对照、结果、判定、缺口。
- [模型命名](MODEL_NAMING.md)：公共名与代码别名对照。

## 当前结论

美国西部：当前场推荐历史创新当前场（I1），合并站宏 RMSE 10.320 mm；六小时预报推荐有向时滞 Transformer（joint v2），合并站宏 RMSE 15.054 mm；概率分支 Local 的 F6 边际 CRPS 最低（7.658/8.750 mm），但相对 Affine 的额外优势未在两日历同时成立。欧洲：VMF3 融合场（EU-VMF3）把 2024 确认站当前场从 15.928 降到 11.406 mm（-28.39%），增益来自物理背景与均值融合，不是扩散。

## 结果与材料

- [结果入口](../paper/README.md)：美国当前场/F6、概率场、欧洲点场的完整数字与口径。
- [架构详解](../paper/ARCHITECTURE.md)：从条件站到任意坐标查询，再到物理单位点值与随机场。
- [模块贡献](../paper/MODULE_CONTRIBUTIONS.md)：每个模块的功能、直接证据与待补消融。
- [美国最佳基础场＋残差生成融合](research_notes/2026-11-26-best-base-diffusion-fusion.md)
- [欧洲 VMF3 融合全年结果](../research/europe_vmf3_20261126/REPORT.md)

## 历史与恢复

- [2026-11-27 数据精简、核心保留与模型恢复](../maintenance/compact_20261127/README.md)
- [迁移前进展记录](../archive/legacy/navigation_before/CURRENT_RESEARCH.md)

新论文合同和补实验计划保存在[批准的实施计划](superpowers/plans/2026-11-26-paper-ready-restructure.md)。2026-11-26 之后没有启动新训练或读取确认站标签；后续正式实验按独立协议执行。
