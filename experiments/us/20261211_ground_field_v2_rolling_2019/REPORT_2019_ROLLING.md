# 2019 冻结模型全年滚动评价

覆盖 8760 个目标小时、223 个注册站，其中 211 站有有效标签；9 套布局、双种子。

模型保持冻结，条件数据来自 908 个拟合站。v2.5 T/P 为 ERA5 辅助历史回放。2020 结果属于开发后冻结全年评价，历史上已有该年份数据暴露。

| 模型 | h0 RMSE (mm) | F6 RMSE (mm) |
|---|---:|---:|
| v24_latent | 10.5461 | 13.9427 |
| v24_hybrid | 10.1935 | 13.8666 |
| v25_tp | 10.1725 | 13.6928 |

表中为 20% 主密度三布局、双种子均值。完整逐时效、季节、月份、几何分层、修正与自纠错指标见 summary.json；配对时间块与空间组区间按种子和布局分别报告。

Within each champion same mean/marginal diagonal vs Rank64. Across versions calibration differs: v24 used2019 dev monitoring, v25 used90/30 internal split.

![逐月误差](monthly_rmse.png)

![七日过程](case_7days.png)

终评排序用于报告冻结模型的表现，不用于再次调参或修改模型。
