# 美国西部 GNSS 站网实验

| 要找的内容 | 入口 |
| --- | --- |
| 汇报与模型原理 | [项目首页](../../README.md) · [逐层结构](20261212_station_graph/LAYERS.md) |
| 时空联合演变 | [残差与平流小试](20261214_evolution/) · [E1 站点时间编码](20261214_e1_time/) |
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
