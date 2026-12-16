# 美国西部 GNSS 站网实验

| 要找的内容 | 入口 |
| --- | --- |
| 汇报与模型原理 | [项目首页](../../README.md) · [逐层结构](20261212_station_graph/LAYERS.md) |
| v4.1 收尾复核 | [同条件基线、场景差异与论文选型](20261216_v41_validation/) |
| v4.0 预测站历史与递推 | [信息条件、分量建模与概率评价](20261216_v40_evolution/) |
| v3.10–v3.11 | [随机扰动输送](20261216_v310_transport/) · [参考站时间编码](20261216_v311_memory/) |
| v3.8–v3.9 | [历史差分](20261216_v38_scale/) · [历史贡献和概率动力学](20261216_v39_history/) |
| v3.5–v3.7 | [局地化](20261215_v35_local/) · [增益](20261215_v35_gain/) · [站间图](20261215_v36_graph/) · [时空演变](20261215_v37_dynamics/) |
| v3.4 | [设计](20261215_v34_design/) · [时滞](20261215_v34_lag/) · [递归编码](20261215_v34_lstm/) · [本站更新](20261215_v34_update/) · [观测同化](20261215_v34_assim/) |
| 时空联合演变 | [残差与平流小试](20261214_evolution/) · [v3.3 站点时间编码](20261214_v33_time/) |
| v3.0 正式实验 | [训练方案](20261212_station_graph/FORMAL.md) · [结果与选型](20261212_station_graph/RESULTS.md) · [空间重建对比](20261212_station_graph/SPATIAL.md) |
| v3.1 空间改正 | [误差分析](20261214_space_audit/) · [观测状态](20261214_signal/) · [地形尺度](20261214_terrain/) · [DEM](20261214_dem/) |
| 多尺度地形实验设计 | [路径采样核查与十二组对照](20261214_v32_terrain_design/) |
| v3.2 模块小试 | [四项设计与双种子结果](20261214_v32/) |
| v3.1 开发站复核 | [近站共同误差与固定相关对照](20261214_v31_transfer/) |
| v3.1 同济正式实验 | [六布局交叉验证与选型](20261214_v31_formal/) |
| 近站联合概率 | [校准](20261214_calibration/) · [概率头](20261214_heads/) · [背景改正与站间差值](20261214_smooth/) |
| 历史基线 | [传统方法与 XGBoost](20261212_publication_package1/) · [v2 年度滚动评价](20261211_ground_field_v2_final_e5_rolling/REPORT_2020_ROLLING.md) |
| 代码 | [站点图模型](../../src/gnss_field/ground_field/v3.py) · [v3.1 训练](../../research/ground_field_v2/v31_formal.py) · [测试](../../research/engine/tests/test_ground_field_v3.py) |

## 归档与复现

[2026 年 11 月实验](../archive-2026-11/)按原实验名存放。[历史索引](../LEGACY_INDEX.md)列出各实验的证据来源。原始数据、权重与服务器回传结果留在本地，当前批次位于 `artifacts/ground_field_v2/tongji_v3`。

需要运行引用旧路径的脚本时，在仓库根目录运行 `python research/layout.py`。Windows 也可以单独运行 `.\research\restore_november.ps1`。目录联接和硬链接共享归档内容，修改旧入口会同时修改归档。

## 版本编号与历史复核

v3.3 至 v3.11 的目录采用日期、版本号与主题。v3.7a、v3.7b 共用 v3.7 目录，v3.9a、v3.9b 共用 v3.9 目录。v4.0 单列使用本站严格历史观测的任务。已有结果表的行标、本地缓存名、服务器运行标识和权重哈希保留生成时的值。

|原实验编号|版本|目录|
|---|---|---|
|E1|v3.3|[20261214_v33_time](20261214_v33_time/)|
|E2|v3.4|[20261215_v34_design](20261215_v34_design/)|
|E2.1|v3.4.1|[20261215_v34_lag](20261215_v34_lag/)|
|E2.2|v3.4.2|[20261215_v34_lstm](20261215_v34_lstm/)|
|E2.3|v3.4.3|[20261215_v34_update](20261215_v34_update/)|
|E2.4|v3.4.4|[20261215_v34_assim](20261215_v34_assim/)|
|P4|v3.5|[20261215_v35_local](20261215_v35_local/)|
|P4.5|v3.5.1|[20261215_v35_gain](20261215_v35_gain/)|
|P5|v3.6|[20261215_v36_graph](20261215_v36_graph/)|
|P6 / P7|v3.7a / v3.7b|[20261215_v37_dynamics](20261215_v37_dynamics/)|
|P8|v3.8|[20261216_v38_scale](20261216_v38_scale/)|
|P9 / P10|v3.9a / v3.9b|[20261216_v39_history](20261216_v39_history/)|
|P11|v3.10|[20261216_v310_transport](20261216_v310_transport/)|
|P12|v3.11|[20261216_v311_memory](20261216_v311_memory/)|

历史训练以代码字节计算哈希。目录引用更新后，复核原始断点和历史代码指纹请使用[改名前快照](https://github.com/langwangluoji/gnss-western-us-zwd/tree/571b65d49779f3de76f969b73f9efb4fbc1cbaa8)。
