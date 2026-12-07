# 交接澄清与图件交付

2026-12-07。范围为已获授权的六项文档补充与可视化，不启动训练、不读取新的确认标签、不改变科学锁或历史结果。

- 研究入口：[HANDOFF_FOR_GPT](../../HANDOFF_FOR_GPT.md)。
- 可操作复现表：[09_REPRODUCIBILITY](../../docs/research/09_REPRODUCIBILITY.md)。
- 当前工作与新协议门槛：[10_EXECUTION_AND_P0](../../docs/research/10_EXECUTION_AND_P0.md)。
- 图件与可重绘源：[图件说明](../../docs/figures/handoff_20261207/README.md)。
- 原始保护哈希：[protected_sources.json](protected_sources.json)；本次核验：[validation.json](validation.json)。

`verify.py`核验文档链接、概率表来源、关键点场值和保护文件哈希；不运行任何实验模块。`--write`仅写本目录validation.json。图件脚本只读取既有JSON并输出PNG/SVG与来源清单。历史611项测试是11月27日回执，本次不将其当作新测试结果。

内容提交已核对远端main与工作分支一致，见[发布回执](publication.json)。
