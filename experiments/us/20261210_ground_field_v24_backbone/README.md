# Ground Field v2.4：长训与动态门控双支路

比较 `latent + 100 km hole + S1a` 与共享历史编码的 `Hybrid + hole + S1a`，按预登记规则选择后续概率建模主干。2026-12-10 18:14（北京时间）启动正式队列，首个 1000 步开发监测与断点保存已通过；实际完成状态见 `completion.json`，结果生成后见 `REPORT.md`。本地运行状态位于 `artifacts/ground_field_v2/refinement_v4_backbone/campaign_status.json`。

两臂各从头训练 seed 17/42；每个种子共用 80,000 个微批及挖洞事件。每组最多 40,000 次更新、累积 2 微批、warmup 500、余弦周期 40,000。20k 更新建立早停参考，patience=4、minDelta=0.03 mm，最早 24k 早停；任意更低监测值独立保存最佳权重。空间站对差损失权重为 0.25。

2016–2018 年用于 908 站均值拟合与 120 站概率校准；2019 年 223 个开发站、180 起点、9 套布局用于选型。2020 年和 222 个测试站保持隔离。

Hybrid 晋级需同时满足：20% 密度 h0/F6 站宏 RMSE 综合差值双种子同向改善、同步七日历日 Bootstrap 95% CI 上界小于零，各时效点估计退化不超过 0.10 mm；10% 与 40% 密度各自综合点退化不超过 0.10 mm，CI 上界小于 0.15 mm。0.15 mm 是执行前冻结的工程容差。否则继续采用 latent。100 km 空间组区间作为敏感性分析单列。

冻结选中均值后，在相同均值、相同边际方差下比较对角高斯、Rank-32 与 Rank-64，并输出两臂空间／时间分层、站间差值和趋势诊断。12–48 h 外推与高程输入敏感性采用预先固定的小面板；长时效参照为模型 h0 持久性和训练期气候态。门控数值及推理期支路干预表示敏感性，不解释为因果贡献。

本轮评价整体 Hybrid 结构效果。Stage 2 固定门控／容量对照和 S1b/S2/S3 不自动启动。协议与源码哈希见 [activation.json](activation.json)，吞吐见 `preflight.json`，管线检查见 `pipeline_smoke.json`。

运行（项目根目录，PyTorch CUDA 环境）：

```powershell
$env:PYTHONPATH='src;.'
python -m research.ground_field_v2.v24_run --preflight-only
python -u -m research.ground_field_v2.v24_run
```

支持中断恢复；源码、协议或采样哈希不一致时停止。轻量证据同步 GitHub，权重及大型数组保留本地。
