# 实验注册表

> 2026-12-07。本文是当前主线的实验导航：按 E1–E6 分组，给出每个实验的目的、对照、主结果、证据等级与报告入口。旧实验目录不物理重命名，完整目录清单见[实验目录索引](../../experiments/LEGACY_INDEX.md)；旧 E0–E12 与新编号的映射见本文第 7 节。

## 1. 实验族

| 编号 | 名称 | 回答的问题 | 主要产物 |
|---|---|---|---|
| E1 | 数据与评价合同 | 站点角色、允许变量、聚合口径是否冻结？ | 数据角色表、评价协议 |
| E2 | 确定性当前场 | 当前场能否超过背景与简单修正？ | M1 背景、M2 I1、M3 Joint 当前场 |
| E3 | 六小时预报 | 历史与有向时滞是否超过持久性和同预算骨干？ | M3 Joint v2、H_delta、factorized |
| E4 | 概率场 | 条件残差生成是否优于强 Gaussian/Affine？ | M4 G265、M5 Affine、M6 Local、K16、重尾、频域 |
| E5 | 欧洲外部验证 | VMF3 物理背景能否在独立区域/年份迁移？ | M7 对齐、融合、欧洲概率 |
| E6 | 探索与负结果 | 哪些结构先验没有稳定收益？新协议是否已执行？ | 负结果清单、新协议状态 |

## 2. E2 确定性当前场

| 子项 | 模型 | 主日历 RMSE | 补日历 RMSE | 合并 RMSE | 对照与结论 | 报告 |
|---|---|---|---|---|---|---|
| E2.1 | M1 固定支撑背景 | — | — | — | 底座，不单独作为最终结果 | [p14 formal](../../experiments/us/20261124_fixed_support_encoder_p14_formal/REPORT.md) |
| E2.2 | M2 历史创新校正 I1 | 9.817064 | 10.740343 | 10.319804 | 美国当前场推荐；主日历相对 reference 9.929151→9.817064（-0.112086，区间 [-0.193456,-0.042281]）；合并 reference 10.441761→10.319804 | [I1 主评价](../../experiments/us/20261125_warm_joint_precision/combined_precision/REPORT.md) / [补充日历](../../experiments/us/20261125_innovation_calendar15/REPORT.md) |
| E2.3 | M3 Joint 当前场 | 9.806169 | 10.767129 | 10.327014 | 相对 I1 合并差 +0.007210 mm，区间 [-0.040866,+0.057260] 跨零；不替换 I1 | [calendar8](../../experiments/us/20261126_directed_lag_v2/paired_calendar8/REPORT.md) / [calendar15](../../experiments/us/20261126_directed_lag_v2/paired_calendar15/REPORT.md) |

E2 的结论是“当前场保留 I1”。Joint 当前场在主日历低 0.010895 mm，但补日历高 0.026786 mm，合并后反而高 0.007210 mm；区间跨零，不能按单日历年小数点选模型。

## 3. E3 六小时预报

| 子项 | 模型 | 主日历 F6 | 补日历 F6 | 合并 F6 | 对照与结论 | 报告 |
|---|---|---|---|---|---|---|
| E3.1 | 起点持久性 I1 | 14.959594 | 17.297820 | 16.219944 | 最弱基线；Joint 相对它降低 1.166017 mm（7.19%） | [forecast screen](../../experiments/us/20261125_temporal_forecast_screen/REPORT.md) |
| E3.3 | H_delta | 13.973126 | 16.207798 | 15.179783 | 只保留历史分支；Joint 相对它降低 0.125856 mm，区间 [-0.166287,-0.084262] | [calendar8](../../experiments/us/20261126_directed_lag_v2/paired_calendar8/REPORT.md) / [calendar15](../../experiments/us/20261126_directed_lag_v2/paired_calendar15/REPORT.md) |
| E3.3 | factorized | 13.877675 | 16.109646 | 15.082875 | 同参数、同预算的可分离对照；Joint 相对它降低 0.028948 mm，区间 [-0.042988,-0.015651] | [calendar8](../../experiments/us/20261126_directed_lag_v2/paired_calendar8/REPORT.md) / [calendar15](../../experiments/us/20261126_directed_lag_v2/paired_calendar15/REPORT.md) |
| E3.2 | Joint v2 | 13.852222 | 16.077837 | 15.053927 | 美国 F6 推荐；相对持久性 7.19%，相对 H_delta 0.126 mm，相对 factorized 0.029 mm | [calendar8](../../experiments/us/20261126_directed_lag_v2/paired_calendar8/REPORT.md) / [calendar15](../../experiments/us/20261126_directed_lag_v2/paired_calendar15/REPORT.md) |

补充审计：[站点尾部审计](../../experiments/us/20261126_directed_lag_v2/station_tail_audit/REPORT.md) 检查站点级尾部与误差构成，不能只看合并均值。Joint 的增益包含“新增时序预报能力”，不能全部归因最后的有向模块；相对 H_delta 与 factorized 的差值才是模块增量。

## 4. E4 概率场

### E4.1–E4.3 主对照

美国F6 fair CRPS，单位mm，越小越好；以下主对照为raw K32、两个固定训练种子平均，两日历均为开发暴露。

| 子项 | 模型 | 主日历 | 补日历 | 相对 G265 | 相对 Affine | 结论 | 报告 |
|---|---|---|---|---|---|---|---|
| E4.1 | M4 G265 | 7.675242 | 8.771587 | — | — | 强 Gaussian 基线 | [GP s17](../../experiments/us/20261126_gp_process/s17/summary/REPORT.md) / [s42](../../experiments/us/20261126_gp_process/s42/summary/REPORT.md) |
| E4.2 | M5 Affine | 7.672983 | 8.755594 | -0.002259 / -0.015993 | — | 强传输对照；小时增量优于 Local | [probability paired](../../experiments/us/20261126_best_base_diffusion_fusion/paired/REPORT.md) |
| E4.3 | M6 Local | 7.657557 | 8.750280 | -0.017685 / -0.021307 | -0.015427 / -0.005314 | 边际最低；相对 G265 约 0.23%/0.24%，相对 Affine 只在主日历成立 | [probability paired](../../experiments/us/20261126_best_base_diffusion_fusion/paired/REPORT.md) |

Local 相对 Affine 的主日历区间 [-0.026485,-0.005474]，补日历 [-0.011222,+0.000898] 跨零；相对 G265 的改善很小但方向一致。Local 的内部增量 CRPS 比 Affine 差 0.664%/0.722%，说明“整体 CRPS 最低”不等于“每个评分都最好”。

### E4.4 均值保持

| 子项 | 目的 | 结果 | 报告 |
|---|---|---|---|
| E4.4 | 当前Joint残差的K16独立成员差分 | Local F6 7.695685/8.794499；相对同版本Affine两日历区间均跨零；总体均值保持Joint | [当前融合K16](../../experiments/us/20261126_best_base_diffusion_fusion/paired/REPORT.md) |
| E4.4 历史方法诊断 | 较早TF3000概率链的K16差分 | 用于追溯差分机制及高阶分布变化；不替代当前Joint的K16成绩 | [历史pair centering](../../experiments/us/20261126_independent_pair_centering/paired/REPORT.md) |

### E4.5 重尾

这组实验基于原 TF3000 概率底座，不是冻结 joint v2 的新概率；数字不能与 E4.3 的 7.65 mm 直接比较。

| 子项 | 模型 | F6 fair CRPS | 相对天气 G | 结论 | 报告 |
|---|---|---|---|---|---|
| E4.5 | Affine time（冻结） | 7.809858 | — | 冻结强对照 | [weather scale tail](../../experiments/us/20261126_weather_scale_tail/paired/REPORT.md) |
| E4.5 | 常数 t | 7.831004 | — | 匹配协方差的重尾 | 同上 |
| E4.5 | 天气 t | 7.830358 | -0.011290，区间 [-0.019208,-0.005174] | 重尾有小幅概率收益 | 同上 |
| E4.5 | 天气 G | 7.841648 | — | 天气自适应高斯 | 同上 |

但天气 t 相对冻结 Affine 的 F6 CRPS 增加 0.020500 mm，内部增量增加 0.059963 mm 且区间为正，20 mm 增湿/减湿 Brier 增加。结论：匹配协方差的重尾有小幅收益；天气自适应尾部没有稳定额外收益；不能把单个评分合成“全面最好”。

### E4.6 频域

| 子项 | 结果 | 结论 | 报告 |
|---|---|---|---|
| E4.6 | 完整 GFT×DCT 最大逆变换误差约 0.000107 mm；16/32/64 图频重构 RMSE 8.598/7.608/6.232 mm | 表示可逆，截断有损 | [joint spectral](../../experiments/us/20261125_joint_spectral_pilot_v2/REPORT.md) |
| E4.6 | C64 频率 token 相对近同容量 joint 扩散 F6 CRPS 改善约 1.53%–1.96% | 超过强 Gaussian 的额外收益不稳定 | [spectral paired](../../experiments/us/20261126_native_weather_probability/paired_spectral/REPORT.md) |

频域分支的 DCT 作用于白化 η，不能当作真实 ZWD 物理频谱。

## 5. E5 欧洲外部验证

### E5.1–E5.2 当前场

2024 确认站，59 站共同有效记录 63,494 键，双种子预测集成 micro RMSE，单位 mm。

| 子项 | 模型 | micro RMSE | 相对原 I1 | 结论 | 报告 |
|---|---|---|---|---|---|
| E5.1 | 原 p14+GRU+I1 | 15.927922 | — | 旧欧洲基线 | [Europe VMF3](../../research/europe_vmf3_20261126/REPORT.md) |
| E5.1 | 同结构、VMF3 输入置零 | 15.825800 | -0.102122（-0.64%） | 只加校正头、不给 VMF3 | 同上 |
| E5.1 | VMF3 native 直接背景 | 16.093232 | +0.165310（+1.04%，更差） | 未对齐的物理背景不够 | 同上 |
| E5.1 | VMF3 aligned 直接背景 | 12.666135 | -3.261787（-20.48%） | 对齐后物理背景有效 | 同上 |
| E5.2 | M7 VMF3 融合基础场 | 11.406422 | -4.521500（-28.39%） | 欧洲当前场推荐；站宏 10.7419 | 同上 |

28.39% 改善来自新增 VMF3 物理信息与均值融合，不是扩散收益；相对 aligned 直接背景再降 9.95%。欧洲 2024 是历史回看，VMF3 归档只核验有效时刻映射，未逐文件追溯发布时间。

### E5.3 欧洲概率

| 时效 | Local | GP | Affine | Local−GP | Local−Affine | 结论 | 报告 |
|---|---|---|---|---|---|---|---|
| 当前 | 5.818850 | 5.841710 | 5.801660 | -0.022860 | +0.017190 | Local 不如 Affine | [Europe VMF3](../../research/europe_vmf3_20261126/REPORT.md) |
| +6 h | 9.827850 | 9.922660 | 9.829470 | -0.094810 | -0.001620 | Local 略优于 GP；对 Affine 区间跨零 | 同上 |
| +36 h | 18.923400 | 18.967750 | 18.932640 | -0.044350 | -0.009240 | 差异很小 | 同上 |

Local 相对 GP 的 +6 h 改善约 0.96%；相对 Affine 的 +6 h 差 -0.001620 mm，区间 [-0.02264,+0.02238] 跨零。结论与美国一致：传输相对强 Gaussian 有收益，非高斯独立优势未建立。

## 6. E6 探索与负结果

| 子项 | 内容 | 状态 | 证据 |
|---|---|---|---|
| E6.1 | Joint 当前场不优于 I1 | 负结果 | 见 E2.3 表 |
| E6.1 | 非高斯相对 Affine 不稳 | 负结果 | 见 E4.3 表 |
| E6.1 | 天气自适应尾部不稳 | 负结果 | 见 E4.5 表 |
| E6.1 | 频域额外收益不稳 | 负结果 | 见 E4.6 表 |
| E6.2 | 新协议：地形条件下连续演化的生成式 ZWD 场序列 | 未执行；P0 数据合同未完成 | [新协议规格](../superpowers/specs/2026-11-23-terrain-temporal-diffusion-v2.md) |

## 7. 旧 E0–E12 映射

| 旧编号 | 旧主题 | 新编号 |
|---|---|---|
| E0 | 数据与评价合同 | E1 |
| E1 | 背景场 | E2.1 |
| E2 | 历史创新 I1 | E2.2 |
| E3 | 时序骨干 | E3.1 |
| E4 | Joint v2 | E3.2 |
| E5 | G265 | E4.1 |
| E6 | Affine / Local | E4.2 / E4.3 |
| E7 | 重尾 | E4.5 |
| E8 | 频域 | E4.6 |
| E9 | VMF3 对齐/融合 | E5.1 / E5.2 |
| E10 | 欧洲概率 | E5.3 |
| E11 | 负结果 | E6.1 |
| E12 | 新协议未执行 | E6.2 |

旧编号只用于追溯历史报告；新文档与首页使用 E1–E6。旧实验目录不重命名，避免破坏 REPORT、实验锁和外部引用。

## 8. 相关页面

- [研究章程](00_CHARTER.md)
- [研究路线](01_ROADMAP.md)
- [数据与任务](02_DATA_AND_TASKS.md)
- [模型目录](03_MODELS.md)
- [评价协议](04_EVALUATION.md)
- [结果总表](06_RESULTS.md)
- [证据与边界](07_EVIDENCE_AND_LIMITS.md)
- [实验目录索引](../../experiments/LEGACY_INDEX.md)
