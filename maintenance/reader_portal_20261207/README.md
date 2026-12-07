# 研究导读与GitHub阅读入口交付

2026-12-07。用户要求逐项解释日历、Joint与评价指标，并重排GitHub主页，展示实验效果、最新进展和当前问题。本次只更新文档、图件和核验工具，原模型、数据及科学锁保持身份。

- [项目首页](../../README.md)、[论文式导读](../../docs/research/11_RESEARCH_GUIDE.md)、[指标教程](../../docs/research/04_EVALUATION.md)。
- [核心实验对照](../../docs/research/05_EXPERIMENTS.md)、[进展与问题](../../docs/research/12_STATUS.md)、[147条登记目录](../../docs/research/13_EXPERIMENT_CATALOG.md)。
- [图件源码与PNG/SVG](../../docs/figures/reader_portal_20261207/README.md)。
- [源保护快照](protected_sources.json)、[数值来源快照](effects.json)、[完整目录机器版](catalog.json)。
- [本轮核验](validation.json)、[桌面/窄屏渲染记录](preview.json)。

`build_evidence.py`只读原始JSON和登记索引，生成核心对照与完整目录；`build_figures.py`只重绘既有结果；`preview.py`用Markdown和数学渲染器生成阅读预览；`verify.py`默认只读核验，`--write`只写本目录validation.json。模型训练和原始观测均不进入这些执行路径。

本轮显示精度统一到原JSON；欧洲概率表原先五位小数补零展示的末位差异已修正，属于展示变化，不是新的科学成绩。教学算例在指标教程中明确标注，未写入任何实验JSON。

线上核查发现普通美元符号公式在中文相邻位置可能未解析，Markdown还会消耗部分TeX转义；现统一采用GitHub专用行内数学语法和math围栏。`format_math.py`负责此格式转换，`preview.py --live`检查线上指标页65处MathML、未渲染美元符号、数学错误及集合括号/范数转义，并保留[线上首页](preview/github_live.png)与[线上公式截图](preview/github_metrics_live.png)。桌面及窄屏的本地预览另见[桌面](preview/home_desktop_top.png)与[窄屏](preview/home_mobile_top.png)。
