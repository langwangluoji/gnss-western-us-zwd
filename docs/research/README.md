# 研究文档

这里是从 2026-12-07 起生效的 canonical 研究文档层。旧页面保留原路径与原文，只作为历史记录；编号、指标口径或结论冲突时，以本目录为准。

## 文档

| 文档 | 回答什么 | 适合谁 |
|---|---|---|
| [00_CHARTER.md](00_CHARTER.md) | 研究问题、核心分解、贡献、范围与“不做什么” | 第一次了解项目的人 |
| [01_ROADMAP.md](01_ROADMAP.md) | 阶段、门槛、当前决策与下一步 | 项目负责人、合作者 |
| [02_DATA_AND_TASKS.md](02_DATA_AND_TASKS.md) | 美国/欧洲数据、站角色、任务定义、输入禁用项 | 复现实验的人 |
| [03_MODELS.md](03_MODELS.md) | M1–M7 的输入、结构、输出与旧代码名映射 | 读代码/改模型的人 |
| [04_EVALUATION.md](04_EVALUATION.md) | 指标公式、聚合顺序、配对区间、不可比规则 | 审稿人、写论文的人 |
| [05_EXPERIMENTS.md](05_EXPERIMENTS.md) | E1–E6 实验注册表、对应精度对比、旧 E0–E12 映射 | 查实验/找证据的人 |
| [06_RESULTS.md](06_RESULTS.md) | 主结果全表、区间、负结果与结论 | 写摘要/答辩/审稿回复的人 |
| [07_EVIDENCE_AND_LIMITS.md](07_EVIDENCE_AND_LIMITS.md) | 证据等级、边界、不能主张的内容、什么会改变结论 | 审稿人、对外沟通 |
| [08_REPOSITORY_MAP.md](08_REPOSITORY_MAP.md) | 代码、实验、文档、产物、兼容入口在哪里 | 新协作者、维护者 |
| [09_REPRODUCIBILITY.md](09_REPRODUCIBILITY.md) | 模型到实现、合同、权重、推理与恢复 | 接手复现 |
| [10_EXECUTION_AND_P0.md](10_EXECUTION_AND_P0.md) | 已有证据、补实验与新方案准入 | 继续研究 |

## 推荐阅读顺序

**第一次了解项目**：00 → 06 → 03 → 07。先看问题和结论，再看模型，最后看边界。

**审稿人**：00 → 04 → 05 → 06 → 07。重点检查任务定义、聚合顺序、配对区间和证据等级。

**要改代码**：08 → 02 → 03 → 04 → 05。先确认数据合同和评价口径，再看模型。

**要写论文**：00 → 06 → 04 → 07 → [HANDOFF_FOR_GPT.md](../../HANDOFF_FOR_GPT.md)。不要从旧报告里直接摘数字。

**要跑实验**：[GETTING_STARTED.md](../GETTING_STARTED.md) → [EXPERIMENT_RUNBOOK.md](../EXPERIMENT_RUNBOOK.md) → 02 → 05。

## 编号约定

- 模型：M1 固定支撑背景场、M2 历史创新校正、M3 有向时序预报、M4 天气相关高斯、M5 仿射传输、M6 局部扩散、M7 VMF3 融合。
- 实验族：E1 数据与评价合同、E2 确定性当前场、E3 六小时预报、E4 概率场、E5 欧洲外部验证、E6 探索与负结果。
- 旧代码名（p14、I1、joint v2、G265、Affine、Local、VMF3）继续出现在实验路径与报告里，仅作可追溯标识；新文档不新造代号。
- 旧 E0–E12 只用于追溯，不再作为新编号。映射见[实验注册表](05_EXPERIMENTS.md)。

## 旧页面

以下页面保留原文，但不再是主入口；编号和口径以本目录为准：

- [CURRENT_RESEARCH.md](../CURRENT_RESEARCH.md)
- [EXPERIMENT_INDEX.md](../EXPERIMENT_INDEX.md)
- [REVIEWER_GUIDE.md](../REVIEWER_GUIDE.md)
- [EVALUATION.md](../EVALUATION.md)
- [THEORY.md](../THEORY.md)
- [EXPERIMENTS.md](../EXPERIMENTS.md)
- [RESEARCH_PROGRESS.md](../RESEARCH_PROGRESS.md)
- [MODEL_NAMING.md](../MODEL_NAMING.md)
- [paper/README.md](../../paper/README.md)
- [paper/ARCHITECTURE.md](../../paper/ARCHITECTURE.md)
- [paper/MODULE_CONTRIBUTIONS.md](../../paper/MODULE_CONTRIBUTIONS.md)

## 维护规则

1. 新结果先写进对应的 E 实验页或 06 表，再改 00/README 的摘要；不要只改首页数字。
2. 新增模型给 M 编号，新增实验给 E 编号；旧路径不重命名。
3. 任何“更好”的声明必须同时给候选、对照、指标、聚合单位和区间；没有区间的单点差只写成描述。
4. 旧实验锁、负结果、退役模型不改写；新协议另立文件。
