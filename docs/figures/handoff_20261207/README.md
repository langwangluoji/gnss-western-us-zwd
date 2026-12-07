# 交接图件：合同、输出与证据

2026-12-07。PNG便于直接阅读，SVG便于排版编辑；每张图均附可重绘源与原始证据哈希。图中的科学结果全部来自已有JSON，无新增训练或评价。

| 图件 | 读图目的 | 矢量版 |
|---|---|---|
| [合同状态图](contracts.png) | 区分历史合同、角色清单、已执行开发合同与完整P0 | [SVG](contracts.svg) |
| [输出合同图](output_contracts.png) | 区分点输出、raw概率中心与Joint均值保持K16 | [SVG](output_contracts.svg) |
| [配对证据图](probability_intervals.png) | Local−Affine配对差与95%月份区间 | [SVG](probability_intervals.svg) |
| [分任务成果图](task_results.png) | 分开呈现当前场、F6与欧洲物理融合 | [SVG](task_results.svg) |

![分任务成果](task_results.png)

![合同状态](contracts.png)

![输出合同](output_contracts.png)

![配对区间](probability_intervals.png)

重绘：在仓库根目录执行`python -B docs/figures/handoff_20261207/build_figures.py`。依赖NumPy、Matplotlib与本机Microsoft YaHei字体；换机器时需替换字体路径。脚本只读既有证据，写本目录PNG/SVG/sources.json，Matplotlib缓存位于maintenance/handoff_20261207/cache（不进入Git）。来源、图件哈希和画布文本检查见[sources.json](sources.json)。

公式由Matplotlib数学渲染器排版（STIX数学字体）：上下标、分式、根号、希腊字母与期望符号均为正式数学字形；SVG保留矢量路径，不依赖阅读机器安装数学字体。
