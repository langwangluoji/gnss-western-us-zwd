# 文档导航

本目录按“读者要做什么”组织，而不是按文件生成时间堆链接。审稿人、论文写作者、开发者和实验执行者各有入口。

## 1. 审稿人 / 外部读者

| 顺序 | 文档 | 用途 |
|---|---|---|
| 1 | [项目首页](../README.md) | 问题、主结果、模型选择、快速开始 |
| 2 | [审稿人指南](REVIEWER_GUIDE.md) | 主张-证据映射、证据强度、常见问题、什么会推翻主张 |
| 3 | [理论框架](THEORY.md) | 问题定义、假设、误差分解、可识别性、已证明与未证明 |
| 4 | [评价协议](EVALUATION.md) | 指标定义、聚合顺序、统计区间、可比性规则 |
| 5 | [实验矩阵](EXPERIMENTS.md) | 每个实验的假设、对照、结果、判定、缺口 |
| 6 | [研究进展](RESEARCH_PROGRESS.md) | 阶段状态、负结果、下一步门 |
| 7 | [模型命名](MODEL_NAMING.md) | 公共名与代码别名对照 |
| 8 | [结果入口](../paper/README.md) / [架构](../paper/ARCHITECTURE.md) / [模块贡献](../paper/MODULE_CONTRIBUTIONS.md) | 完整数字与实现细节 |

## 2. 新读者 / 复现者

| 文档 | 用途 |
|---|---|
| [GETTING_STARTED.md](GETTING_STARTED.md) | 安装、环境、最小运行、测试 |
| [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md) | 包结构、数据流、入口 |
| [LOCAL_ARTIFACTS.md](LOCAL_ARTIFACTS.md) | 本地大产物与轻量证据的边界 |
| [METHOD_VALIDATION.md](METHOD_VALIDATION.md) | 证据分级、实验锁、最低评价要求、数据隔离 |
| [EXPERIMENT_RUNBOOK.md](EXPERIMENT_RUNBOOK.md) | 实验执行步骤与检查清单 |

## 3. 论文写作者

| 文档 | 用途 |
|---|---|
| [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md) | 先搭主张-证据骨架 |
| [THEORY.md](THEORY.md) | 理论段落与假设边界 |
| [EVALUATION.md](EVALUATION.md) | 指标与统计协议 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 实验章节的矩阵与负结果 |
| [paper/README.md](../paper/README.md) | 结果表与口径 |
| [paper/ARCHITECTURE.md](../paper/ARCHITECTURE.md) | 符号、公式、模块细节 |
| [paper/MODULE_CONTRIBUTIONS.md](../paper/MODULE_CONTRIBUTIONS.md) | 模块证据与待补消融 |

写作时不要把开发抽样日历写成盲测；不要把欧洲 VMF3 增益写成扩散收益；不要把美国站宏与欧洲 micro 拼成总榜。

## 4. 当前状态与历史

| 文档 | 性质 |
|---|---|
| [CURRENT_RESEARCH.md](CURRENT_RESEARCH.md) | 当前研究入口，指向审稿人/进展页面 |
| [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md) | 实验索引入口，指向实验矩阵 |
| [NEXT_STAGE.md](NEXT_STAGE.md) | 早期后续路线，部分“待实现”已过时 |
| [OPTIMIZATION_ROADMAP.md](OPTIMIZATION_ROADMAP.md) | 早期优化路线，作为历史设计来源 |
| [research_notes/2026-11-26-final-research-summary.md](research_notes/2026-11-26-final-research-summary.md) | 2026-11-26 阶段总报告，最完整的内部台账 |

历史文档不删除，但不应作为当前结论的直接入口。当前主张以本页第 1 节与[研究进展](RESEARCH_PROGRESS.md)为准。

## 5. 维护规则

- 新结果先更新[实验矩阵](EXPERIMENTS.md)与[研究进展](RESEARCH_PROGRESS.md)，再更新首页数字。
- 新模型先进入[模型命名](MODEL_NAMING.md)，再在正文使用缩写。
- 指标定义只维护一份：[评价协议](EVALUATION.md)；其他页面链接，不复制公式。
- 证据边界随结果一起写，不把边界堆在文末当审计备注。
- 文件名、输出目录、实验锁中的旧代号不改；叙述层用公共名。
