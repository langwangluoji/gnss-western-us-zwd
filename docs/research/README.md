# 研究文档：按问题阅读

[项目首页](../../README.md) · [最新进展与问题](12_STATUS.md) · [全部实验](13_EXPERIMENT_CATALOG.md)

## 第一次看项目

1. [研究导读](11_RESEARCH_GUIDE.md)：ZWD是什么，主日历/补日历是什么，Joint如何工作。
2. [指标详解](04_EVALUATION.md)：RMSE、CRPS、覆盖率、联合与事件评分，公式与例子。
3. [实验对照](05_EXPERIMENTS.md)：每组改动、基线、优化幅度和结论。
4. [最新进展与问题](12_STATUS.md)：完成位置、现有证据、下一项工作。

## 论文式阅读顺序

| 论文中对应的位置 | 本仓库内容 |
|---|---|
| 问题与研究范围 | [00研究章程](00_CHARTER.md)、[11研究导读](11_RESEARCH_GUIDE.md) |
| 数据与实验设定 | [02数据与任务](02_DATA_AND_TASKS.md)、[04评价指标](04_EVALUATION.md) |
| 方法与模型 | [03模型原理](03_MODELS.md)、[09实现与权重](09_REPRODUCIBILITY.md) |
| 实验结果与消融 | [05实验对照](05_EXPERIMENTS.md)、[06精确结果表](06_RESULTS.md) |
| 讨论与后续工作 | [07证据边界](07_EVIDENCE_AND_LIMITS.md)、[12当前问题](12_STATUS.md)、[01路线](01_ROADMAP.md) |
| 复现与全部证据 | [08仓库地图](08_REPOSITORY_MAP.md)、[13完整实验目录](13_EXPERIMENT_CATALOG.md)、[10新方案P0](10_EXECUTION_AND_P0.md) |

## 找资料

- 某个实验的完整报告：从[147条登记目录](13_EXPERIMENT_CATALOG.md)进入。
- 模型参数、数据及执行入口：从[复现注册表](09_REPRODUCIBILITY.md)进入。
- 代码安装与本地布局：[快速上手](../GETTING_STARTED.md)。
- 可重绘图件：[日历/Joint/实验对比](../figures/reader_portal_20261207/README.md)、[合同/输出/区间图](../figures/handoff_20261207/README.md)。
- 转交其他协作者：[HANDOFF_FOR_GPT](../../HANDOFF_FOR_GPT.md)。

## 命名与维护

M1–M7是模型导航，E1–E6是实验族导航；第一次介绍先写中文功能，再附旧代码名，数字指标附任务、日期、单位和权重。旧代码名保留在实验路径与科学锁中。新结果先更新原始报告/JSON与实验对照，再更新进展和首页；旧锁和历史结果不改写。

本目录是当前说明入口；旧docs根目录和paper页保留历史细节，若有说法差异，回查对应合同、运行代码和JSON。编号更新不改变原始事实。旧入口包括[CURRENT_RESEARCH](../CURRENT_RESEARCH.md)、[EXPERIMENT_INDEX](../EXPERIMENT_INDEX.md)、[paper技术附录](../../paper/README.md)。
