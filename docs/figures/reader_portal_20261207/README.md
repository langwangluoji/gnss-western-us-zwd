# 研究阅读图件

[研究导读](../../research/11_RESEARCH_GUIDE.md) · [实验对照](../../research/05_EXPERIMENTS.md) · [项目首页](../../../README.md)

| 图 | 阅读任务 | 矢量版 |
|---|---|---|
| [主日历、补日历与时效](calendar.png) | 把日期清单、预测起点和未来六小时区分开 | [SVG](calendar.svg) |
| [Joint机制](joint.png) | 说明输入、因果编码、联合有向读取和点场输出 | [SVG](joint.svg) |
| [实验优化对比](experiments.png) | 同口径呈现当前场、预报、概率、欧洲和历史重尾 | [SVG](experiments.svg) |

![评价日期](calendar.png)

![Joint机制](joint.png)

![实验优化](experiments.png)

数值先由`python -B maintenance/reader_portal_20261207/build_evidence.py`从既有JSON提取，再用`python -B docs/figures/reader_portal_20261207/build_figures.py`重绘。本目录保留可编辑源码、PNG、矢量路径SVG和[sources.json](sources.json)；公式用STIX数学字体渲染，包含上下标、根号、分式及希腊字母。Matplotlib缓存留在本次维护目录的cache下，不进入Git。效果图各面板的指标、区域、日期和底座独立，不跨表排序。
