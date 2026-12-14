# 仓库地图

> 2026-12-07。本文说明代码、研究脚本、实验证据、文档与本地大产物的位置，以及新增工作时应该把文件放在哪里。旧路径不因文档重构而改名；新读者从本页与[研究章程](00_CHARTER.md)进入即可。

## 1. 顶层结构

| 路径 | 内容 | 说明 |
|---|---|---|
| [README.md](../../README.md) | 研究主页 | 面向审稿人与新读者的 landing page |
| [AGENTS.md](../../AGENTS.md) | 项目范围与同步规则 | 数据角色、写作、GitHub 同步边界 |
| [pyproject.toml](../../pyproject.toml) | 包与依赖 | 包名 gnss-field，Python≥3.11，PyTorch 2.8.x |
| [src/gnss_field](../../src/gnss_field) | 核心 Python 包 | 数据、评价、生成、几何、模型、目标、编排、资源、训练 |
| [research/engine](../../research/engine) | 研究实现与工程测试 | 研究工具、配置、测试、集群脚本 |
| [research](../../research) | 研究脚本与欧洲/专题实验 | 区域实验与一次性分析 |
| [experiments](../../experiments) | 轻量实验证据 | 每个实验的 protocol、REPORT、summary、图 |
| [docs](../../docs) | 文档 | 新 canonical 文档在 docs/research；旧指南保留 |
| [paper](../../paper) | 论文技术附录 | 架构、模块贡献；当前无正式论文稿 |
| [artifacts](../../artifacts) | 大型产物 | 本机/集群产物，不全部进 Git |
| [configs](../../configs) | 本机与集群配置 | local.yaml、A800/L40 配置 |
| [maintenance](../../maintenance) | 维护记录 | 数据精简、论文重构、归档回执 |
| [archive](../../archive) | 历史归档 | 旧版入口与本地运行记录 |

## 2. 当前模型的实际实现

`src/gnss_field`是可复用核心包；当前p14/GRU、I1、Joint v2及天气GP/轨迹传输的具体实现主要在`research/engine/tools/terrain_diffusion`，欧洲适配在`research/europe_*`。核心包同名评分接口与研究评分入口可能采用不同估计量，复现须定位实际运行源。

逐模型代码、合同、权重、推理入口及恢复范围见[09_REPRODUCIBILITY](09_REPRODUCIBILITY.md)；当前行动与完整新方案P0见[10_EXECUTION_AND_P0](10_EXECUTION_AND_P0.md)。

### 可复用核心代码

### src/gnss_field

| 子目录/文件 | 作用 |
|---|---|
| data | 数据读取、质控、时间对齐、站点元数据 |
| evaluation | RMSE、CRPS、Energy Score、覆盖率、事件评分 |
| generative | 残差生成、扩散/传输组件 |
| geometry | 坐标、地形、海岸距离、支撑图 |
| models | 背景场、时序、概率头等模型组件 |
| objectives | 损失与训练目标 |
| orchestration | 实验编排、运行入口 |
| resources | 资源配置与路径 |
| training | 训练循环、检查点、日志 |
| artifacts.py | 产物清单、哈希、实验锁 |
| cli.py | 命令行入口 gnss-field |
| contracts.py | 数据/实验合同 |
| runtime.py | 运行时环境与设备 |
| reporting.py | 报告与表格生成 |
| monitor.py | 运行监控 |

核心包应保持可复用、可测试；一次性研究逻辑放 research，不把实验脚本塞进核心包。

### research/engine

研究实现与工程测试层。包含 tests、tools、slurm、configs；src、build、configs、docs、results、local_validation 是指向根目录或本机结果的兼容入口。工程测试约 568 项，欧洲专题另有 30 项测试；测试回执见 maintenance/compact_20261127。

## 3. 实验证据

### experiments/us

137 个美国实验目录，按日期_主题命名。当前主线关键入口：

| 主题 | 路径 |
|---|---|
| 背景场 p14 | [20261124_fixed_support_encoder_p14_formal](../../experiments/archive-2026-11/20261124_fixed_support_encoder_p14_formal) |
| 历史创新 I1 | [20261125_innovation_calendar15](../../experiments/archive-2026-11/20261125_innovation_calendar15) |
| 时序筛查 | [20261125_temporal_forecast_screen](../../experiments/archive-2026-11/20261125_temporal_forecast_screen) |
| 有向时序 Joint v2 | [20261126_directed_lag_v2](../../experiments/archive-2026-11/20261126_directed_lag_v2) |
| 站点尾部审计 | [20261126_directed_lag_v2/station_tail_audit](../../experiments/archive-2026-11/20261126_directed_lag_v2/station_tail_audit) |
| 概率融合主对照 | [20261126_best_base_diffusion_fusion](../../experiments/archive-2026-11/20261126_best_base_diffusion_fusion) |
| 天气相关 GP | [20261126_gp_process](../../experiments/archive-2026-11/20261126_gp_process) |
| 均值融合 v2 | [20261126_mean_fusion_v2](../../experiments/archive-2026-11/20261126_mean_fusion_v2) |
| K16 均值保持 | [20261126_independent_pair_centering](../../experiments/archive-2026-11/20261126_independent_pair_centering) |
| 重尾 | [20261126_weather_scale_tail](../../experiments/archive-2026-11/20261126_weather_scale_tail) |
| 频域 | [20261125_joint_spectral_pilot_v2](../../experiments/archive-2026-11/20261125_joint_spectral_pilot_v2) |

每个实验通常包含 protocol.json、REPORT.md、summary.json 与图；以 REPORT.md 为准，summary.json 用于机器复核。旧目录不改名，避免破坏实验锁与外部引用。

### experiments/europe

| 路径 | 内容 |
|---|---|
| [europe_transfer_20261126](../../experiments/europe/europe_transfer_20261126) | 欧洲迁移、VMF3 对齐前基线 |
| [europe_vmf3_20261126](../../experiments/europe/europe_vmf3_20261126) | VMF3 对齐、融合、欧洲概率 |

### experiments/legacy

147 个历史导航目录是原登记条目的兼容副本，不再额外计为147个独立实验；早期GAN、扩散、局部生成与筛查证据按各条目的原报告追溯。完整清单见[全部登记目录](13_EXPERIMENT_CATALOG.md)与[历史路径索引](../../experiments/LEGACY_INDEX.md)。

### experiments/index.json

机器可读的实验索引；用于工具与导航，不替代 REPORT.md。新实验加入后应更新索引与[实验注册表](05_EXPERIMENTS.md)。

## 4. 文档

### 新 canonical 文档

| 路径 | 内容 |
|---|---|
| [docs/research/00_CHARTER.md](00_CHARTER.md) | 研究问题、分解、贡献、边界 |
| [01_ROADMAP.md](01_ROADMAP.md) | 阶段、门槛、下一步 |
| [02_DATA_AND_TASKS.md](02_DATA_AND_TASKS.md) | 区域、站点角色、输入、任务 |
| [03_MODELS.md](03_MODELS.md) | M1–M7 模型目录 |
| [04_EVALUATION.md](04_EVALUATION.md) | 指标、聚合、配对、不可比规则 |
| [05_EXPERIMENTS.md](05_EXPERIMENTS.md) | E1–E6 实验导航 |
| [06_RESULTS.md](06_RESULTS.md) | 结果总表 |
| [07_EVIDENCE_AND_LIMITS.md](07_EVIDENCE_AND_LIMITS.md) | 证据等级与边界 |
| [08_REPOSITORY_MAP.md](08_REPOSITORY_MAP.md) | 本页 |
| [09_REPRODUCIBILITY.md](09_REPRODUCIBILITY.md) | 实现、合同、权重与推理入口 |
| [10_EXECUTION_AND_P0.md](10_EXECUTION_AND_P0.md) | 执行顺序与完整新方案P0验收 |
| [11_RESEARCH_GUIDE.md](11_RESEARCH_GUIDE.md) | 论文式导读、日历与术语 |
| [12_STATUS.md](12_STATUS.md) | 最新进展、问题与下一步 |
| [13_EXPERIMENT_CATALOG.md](13_EXPERIMENT_CATALOG.md) | 全部147个登记条目及原报告 |

### 旧文档

docs 根目录保留 GETTING_STARTED、EXPERIMENT_RUNBOOK、METHOD_VALIDATION、LOCAL_ARTIFACTS、OPTIMIZATION_ROADMAP、CURRENT_RESEARCH、EXPERIMENT_INDEX、EVALUATION、EXPERIMENTS、MODEL_NAMING、THEORY、RESEARCH_PROGRESS、REVIEWER_GUIDE、PROJECT_ARCHITECTURE 等。它们包含历史细节与操作命令；若编号/口径与新文档冲突，以 docs/research 为准。旧页会加旧版提示，但不删除原文。

### paper

| 文件 | 内容 |
|---|---|
| [paper/README.md](../../paper/README.md) | 技术附录入口 |
| [paper/ARCHITECTURE.md](../../paper/ARCHITECTURE.md) | 架构细节、图、模块 |
| [paper/MODULE_CONTRIBUTIONS.md](../../paper/MODULE_CONTRIBUTIONS.md) | 模块贡献与参数 |

paper 目前不是正式论文稿，也不含 BibTeX/引用条目；主叙事以 docs/research 为准。

## 5. 本地大产物

| 路径 | 内容 | Git 策略 |
|---|---|---|
| artifacts/campaigns | 训练/推理产物、检查点、数组 | 大型文件本地保留；轻量清单/哈希可提交 |
| artifacts/legacy_layout | 旧布局兼容产物 | 本地保留 |
| research/**/figures | 论文/报告图 | 轻量 PNG/SVG 可提交 |
| maintenance/compact_20261127 | 数据精简清单与回执 | 提交清单与回执，不提交大数组 |
| maintenance/paper_restructure_20261126 | 论文重构迁移记录 | 提交记录 |

原始数据、唯一权重、大型数组、缓存与凭据不进 Git；实验进展同步协议、指标、报告和来源/哈希清单。

## 6. 兼容入口

| 入口 | 指向 | 说明 |
|---|---|---|
| research_pipeline | research/engine 或旧研究路径 | 旧命令兼容；新代码用 src/gnss_field 与 research/engine |
| maintenance/<旧研究> | research/<旧研究> | 维护期符号链接；不是 canonical |
| experiments/legacy | 旧实验目录 | 历史证据；不进入当前主表 |

这些入口只为兼容，不应在新文档中作为主路径引用；GitHub 链接使用 src/gnss_field、research/engine、experiments 下的真实路径。

## 7. 新增工作放在哪里

1. **核心可复用代码**：src/gnss_field；加测试，保持 CLI/合同兼容。
2. **研究实现**：research/engine 或 research/<专题>；一次性分析不要进核心包。
3. **新实验**：experiments/us/YYYYMMDD_slug 或 experiments/europe/YYYYMMDD_slug；至少包含 protocol.json、REPORT.md、summary.json、必要图。
4. **新实验导航**：更新 experiments/index.json、[05_EXPERIMENTS.md](05_EXPERIMENTS.md)、[06_RESULTS.md](06_RESULTS.md)（若进入主表）。
5. **新图**：docs/figures/YYYYMMDD_slug；图脚本与图一起提交，保证可重绘。
6. **新文档**：canonical 放 docs/research；操作指南放 docs 根目录；旧页只加提示，不重写证据。

## 8. 阅读顺序

首次阅读从[11研究导读](11_RESEARCH_GUIDE.md)开始；[12最新进展与问题](12_STATUS.md)为固定状态入口，[13完整目录](13_EXPERIMENT_CATALOG.md)覆盖全部147条原始登记。

- 新读者：[README.md](../../README.md) → [00_CHARTER.md](00_CHARTER.md) → [06_RESULTS.md](06_RESULTS.md)。
- 审稿人：[00_CHARTER.md](00_CHARTER.md) → [04_EVALUATION.md](04_EVALUATION.md) → [07_EVIDENCE_AND_LIMITS.md](07_EVIDENCE_AND_LIMITS.md)。
- 复现者：[02_DATA_AND_TASKS.md](02_DATA_AND_TASKS.md) → [05_EXPERIMENTS.md](05_EXPERIMENTS.md) → 对应 REPORT.md。
- 开发者：[08_REPOSITORY_MAP.md](08_REPOSITORY_MAP.md) → [GETTING_STARTED.md](../GETTING_STARTED.md) → src/gnss_field。

## 9. 相关页面

- [研究章程](00_CHARTER.md)
- [研究路线](01_ROADMAP.md)
- [数据与任务](02_DATA_AND_TASKS.md)
- [模型目录](03_MODELS.md)
- [评价协议](04_EVALUATION.md)
- [实验注册表](05_EXPERIMENTS.md)
- [结果总表](06_RESULTS.md)
- [证据与边界](07_EVIDENCE_AND_LIMITS.md)
