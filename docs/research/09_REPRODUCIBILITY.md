# 模型复现与产物注册表

2026-12-07。读者从模型名称定位到具体实现、合同、权重与评价人口。本表登记现有证据，示例为seed42；seed17按原合同配对。机器表含实际权重及合同SHA256：[model_registry.json](../../maintenance/handoff_20261207/model_registry.json)。

## 1. 路径与数据合同

`US_RESULTS = artifacts/legacy_layout/research_pipeline/studies/us_dense_zwd_20261105_v1/03_code/gnss_field_server/results`，是本机真实产物路径。`research/engine/results`为兼容入口；公开Git中的轻量证据在`experiments/us`，不把两个位置当作同一份完整数据。

美国当前链：[连续小时合同](../../experiments/archive-2026-11/20261125_temporal_continuous_data/contract.json) → v2天气缓存 → 冻结Joint → Joint残差概率分支。数据与模型配置还须核对各protocol的cache、embeddings及source哈希。欧洲：[站点及来源合同](../../research/europe_transfer_20261126/REPORT.md) → [VMF3数据收据](../../research/europe_vmf3_20261126/vmf3_data_receipt.json) → 2023选择 → 概率锁。训练期归一化、I1系数、Gaussian位置/尺度和GP相关参数都属于模型依赖。

## 2. 模型到实现及权重

| 模型 | 实现与符号 | 配置/合同来源 | 本地参数示例 |
|---|---|---|---|
| M1 | [P14Fusion](../../research/engine/tools/terrain_diffusion/p14_fusion.py) | [合同/选择](../../experiments/archive-2026-11/20261125_p14_continuous_fusion/gru_s42/fit.json) | `US_RESULTS/20261125_p14_continuous_fusion/gru_s42/last.pt` |
| M2 | [innovation_fields / causal_features](../../research/engine/tools/terrain_diffusion/innovation_refinement.py) | [合同/选择](../../experiments/archive-2026-11/20261125_observed_innovation_precision/I1_history_s42/fit.json) | `US_RESULTS/20261125_observed_innovation_precision/I1_history_s42/coefficients.pt` |
| M3 | [NativeDirectedLagV2](../../research/engine/tools/terrain_diffusion/native_directed_lag_v2.py) | [合同/选择](../../experiments/archive-2026-11/20261126_directed_lag_v2/joint_s42/protocol.json) | `US_RESULTS/20261126_directed_lag_v2/joint_s42/last.pt` |
| M4 | [WeatherProjectiveGP](../../research/engine/tools/terrain_diffusion/native_weather_gp.py) | [合同/选择](../../experiments/archive-2026-11/20261126_best_base_diffusion_fusion/s42/G265/protocol.json) | `US_RESULTS/20261126_best_base_diffusion_fusion/s42/G265/last.pt` |
| M5 | [AffineTrajectoryVelocity](../../research/engine/tools/terrain_diffusion/native_process_models.py) | [合同/选择](../../experiments/archive-2026-11/20261126_best_base_diffusion_fusion/s42/affine/protocol.json) | `US_RESULTS/20261126_best_base_diffusion_fusion/s42/affine/last.pt` |
| M6 | [LocalTrajectoryVelocity](../../research/engine/tools/terrain_diffusion/native_process_models.py) | [合同/选择](../../experiments/archive-2026-11/20261126_best_base_diffusion_fusion/s42/local/protocol.json) | `US_RESULTS/20261126_best_base_diffusion_fusion/s42/local/last.pt` |
| M7 | [BackgroundCorrection](../../research/europe_vmf3_20261126/model.py) | [合同/选择](../../research/europe_vmf3_20261126/selection_2023.json) | `artifacts/campaigns/europe_vmf3_20261126/runs/vmf3_s42/best.pt` |

M1此处登记当前连续p14/GRU链，早期p14 formal保留为历史底座，不能替换当前来源。M2的coefficients.pt是拟合参数。M4–M6必须同时恢复冻结Joint、S175位置/尺度、G265、归一化与对应embedding，不是单独加载一个last.pt即可推理。欧洲概率实现位于[prob_models.py](../../research/europe_vmf3_20261126/prob_models.py)，在欧洲新残差上拟合；不是使用美国概率权重。

## 3. 锁、指标与评分入口

| 对象 | 身份/选择 | 指标JSON | 评分/汇总入口 |
|---|---|---|---|
| 美国当前与F6 | [Joint协议](../../experiments/archive-2026-11/20261126_directed_lag_v2/joint_s42/protocol.json)；两日历paired summary的sources | [合并点指标](../../experiments/archive-2026-11/20261126_final_research_summary/point_metrics.json) | [final_point_metrics.py](../../research/weather_native_20261126/final_point_metrics.py) |
| 美国raw K32 / Joint-K16 | [融合lock](../../research/joint_fusion_20261126/lock.json)；[交付回执](../../research/joint_fusion_20261126/delivery_verification.json) | [融合summary](../../experiments/archive-2026-11/20261126_best_base_diffusion_fusion/paired/summary.json) | [summary.py](../../research/joint_fusion_20261126/summary.py)及[fair Energy](../../research/weather_native_20261126/probability_joint_audit.py) |
| 欧洲点场 | [2023选择](../../research/europe_vmf3_20261126/selection_2023.json) | [point_results.json](../../research/europe_vmf3_20261126/point_results.json) | [results.py](../../research/europe_vmf3_20261126/results.py) |
| 欧洲概率 | [probability_lock.json](../../research/europe_vmf3_20261126/probability_lock.json) | [probability_results.json](../../research/europe_vmf3_20261126/probability_results.json) | [prob_evaluate.py](../../research/europe_vmf3_20261126/prob_evaluate.py) |

## 4. 推理入口与执行边界

本机已使用解释器`D:/anaconda3-2025.12-2/envs/pytorch/python.exe`。切换机器后先恢复依赖、核对哈希，再运行`python -m research.layout`建立兼容目录；本次未重新运行bootstrap。

美国融合源代码中的历史评价入口（本次仅核对代码分支，未执行推理）：

```powershell
python research/joint_fusion_20261126/campaign.py --phase evaluate --seed 42
python research/joint_fusion_20261126/campaign.py --phase evaluate --seed 17
```

迁移后调用还须保持历史路径键身份：原lock中的`maintenance/...`键与当前`research/...`位置对应。当前源码内容可按归一映射逐项校验，但这不等于旧协调器的原样路径键比较已通过；原布局重放优先在`archive/pre-paper-restructure-20261126`的独立检出中恢复数据与权重，不改原科学锁。

这两个命令只选择evaluate分支；它们会验证原合同、必要时采样并写登记产物，已有产物则校验复用。不是只读命令，也不允许借机换评价日期或覆盖科学锁。底层独立推理参数见[native_directed_lag_v2_experiment.py](../../research/engine/tools/terrain_diffusion/native_directed_lag_v2_experiment.py)的`--phase evaluate`与[native_weather_gp_diffusion_experiment.py](../../research/engine/tools/terrain_diffusion/native_weather_gp_diffusion_experiment.py)的`--phase evaluate`。迁移到新输出目录须先登记新合同，不改原锁路径。

欧洲已有点推理入口为`python -m research.europe_vmf3_20261126.model --predict --seed 42 --arm vmf3`（seed17同理）；概率入口为`python -m research.europe_vmf3_20261126.prob_evaluate --seed 42`。这些命令会写文件，已有输出可能拒绝覆盖；仅作为历史复现入口记录，本次未执行。不要省略点推理的`--predict`，默认分支会训练。

无需模型推理的文档检查与重绘：

```powershell
python -B maintenance/reader_portal_20261207/verify.py
python -B docs/figures/handoff_20261207/build_figures.py
```

前者只读；后者只重绘既有JSON。图件脚本不导入模型、不加载观测或启动CUDA。

## 5. 本地保留与恢复

| 类别 | 当前状态 | 恢复方式 |
|---|---|---|
| 当前美国十组核心链、欧洲transfer/VMF3 | 本地保留 | 按本表与原合同核对参数、数组和哈希 |
| 原始GNSS、地形、站址及核心归一化 | 本地保留 | 原始来源/库存核对；Git不包含原始数据 |
| 退役权重、拟合参数与小数组 | GitHub Release归档 | 依[精简恢复说明](../../maintenance/compact_20261127/README.md)和Release对象索引恢复 |
| 退役的大型评价/embedding/训练缓存 | 未作为大型数组备份 | 按历史合同重新生成；Git标签不能恢复这些数组 |
| D盘旧ref frozen数据 | 继续本地保留 | 气象原料尚未证明齐全，保留原包 |

本次检查注册示例权重存在及哈希，不重复宣称已重验全部435权重或全部年度推理。旧611项测试属于11月27日回执。

当前阅读门户的核验回执位于[reader_portal维护目录](../../maintenance/reader_portal_20261207/README.md)。此前handoff核验脚本保留其当时的文档快照要求，阅读入口变更后的检查以当前门户脚本为准。
