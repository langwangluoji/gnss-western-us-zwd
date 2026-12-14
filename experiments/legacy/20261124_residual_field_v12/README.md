# 20261124_residual_field_v12

当前公开来源：`experiments/archive-2026-11/20261124_residual_field_v12`；[来源目录](../../archive-2026-11/20261124_residual_field_v12)。

历史路径：`research_pipeline/studies/us_dense_zwd_20261105_v1/03_code/gnss_field_server/results/20261124_residual_field_v12`。

用途类别：`uncertain`。状态索引：`reported_states`。状态表示来源中的声明，各子运行分别列出。

## 目标

- [experiments/archive-2026-11/20261124_residual_field_v12/RESULTS.md](../../archive-2026-11/20261124_residual_field_v12/RESULTS.md)，第1行：# v12 overnight residual field results

## 类别依据

未定位到明确证据。

## 状态依据

- [experiments/archive-2026-11/20261124_residual_field_v12/status.json](../../archive-2026-11/20261124_residual_field_v12/status.json)，state：completed
- [experiments/archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/verification.json](../../archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/verification.json)，status：passed

## 报告中的阶段声明

- [experiments/archive-2026-11/20261124_residual_field_v12/RESULTS.md](../../archive-2026-11/20261124_residual_field_v12/RESULTS.md)，第3行：All experiments completed.

## 历史证据范围与信息条件

- [experiments/archive-2026-11/20261124_residual_field_v12/RESULTS.md](../../archive-2026-11/20261124_residual_field_v12/RESULTS.md)，第17行：K1 deterministic CRPS is MAE; probability arms K16 at expansion (matches post-calibration ensemble features). Independent selection K16. Baseline is selected by two-seed quarterly RMSE. Model-family budgets include its own fold fitting; downstream dependencies are extra cost. Trees can early-stop. Fixed spatial Gaussian covariance is a meaningful correlated baseline, not a learned temporal model. Diffusion has full point residual support but retains query-graph dependence. Post-XGBoost common correction preserves ensemble spread. Historical PWV station-cohort selection remains.

## 原始协议、结果与报告

- [experiments/archive-2026-11/20261124_residual_field_v12/RESULTS.md](../../archive-2026-11/20261124_residual_field_v12/RESULTS.md)（report；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/protocol.json](../../archive-2026-11/20261124_residual_field_v12/protocol.json)（protocol；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/status.json](../../archive-2026-11/20261124_residual_field_v12/status.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/final/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/final/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/fold0/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/fold0/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/fold1/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/fold1/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/fold2/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/fold2/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s17/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/final/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/final/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/fold0/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/fold0/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/fold1/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/fold1/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/fold2/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/fold2/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1201_mlp/s42/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/final/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/final/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/fold0/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/fold0/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/fold1/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/fold1/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/fold2/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/fold2/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s17/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/final/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/final/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/fold0/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/fold0/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/fold1/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/fold1/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/fold2/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/fold2/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1202_cnn_lstm/s42/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1203_xgboost/s17/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1203_xgboost/s17/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1203_xgboost/s17/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1203_xgboost/s17/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1203_xgboost/s42/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1203_xgboost/s42/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1203_xgboost/s42/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1203_xgboost/s42/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1204_xgb_residual/s17/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1204_xgb_residual/s17/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1204_xgb_residual/s17/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1204_xgb_residual/s17/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1204_xgb_residual/s42/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1204_xgb_residual/s42/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1204_xgb_residual/s42/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1204_xgb_residual/s42/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s17/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s17/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s17/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s17/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s17/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s17/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s42/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s42/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s42/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s42/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s42/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1205_correlated_gaussian/s42/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s17/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s17/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s17/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s17/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s17/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s17/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s42/progress.json](../../archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s42/progress.json)（status；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s42/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s42/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s42/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1206_diffusion/s42/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1207_diffusion_xgb/s17/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1207_diffusion_xgb/s17/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1207_diffusion_xgb/s17/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1207_diffusion_xgb/s17/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1207_diffusion_xgb/s42/expanded/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1207_diffusion_xgb/s42/expanded/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1207_diffusion_xgb/s42/selection/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1207_diffusion_xgb/s42/selection/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/verification.json](../../archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/verification.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s17/diffusion_k64/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s17/diffusion_k64/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s17/diffusion_nested_k16/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s17/diffusion_nested_k16/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s17/post_first_k16/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s17/post_first_k16/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s17/post_four_k16/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s17/post_four_k16/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s42/diffusion_k64/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s42/diffusion_k64/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s42/diffusion_nested_k16/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s42/diffusion_nested_k16/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s42/post_first_k16/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s42/post_first_k16/metrics.json)（metadata；read）
- [experiments/archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s42/post_four_k16/metrics.json](../../archive-2026-11/20261124_residual_field_v12/E1208_frozen_sampling/s42/post_four_k16/metrics.json)（metadata；read）

## 待核查项

- 未找到明确的实验用途声明，类别暂记 uncertain。

本页整理来源位置和原文声明，不重算或重写原始指标。扫描上限为5层、单文件512 KiB；数据、标签、权重和数组目录不读取。
