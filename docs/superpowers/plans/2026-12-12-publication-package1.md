# 包1强基线 Implementation Plan

> **For agentic workers:** Use executing-plans to implement this plan task-by-task.

**Goal:** 执行有限 Kriging-H、XGBoost-ZWD/TP、GPT3 基线并完成冻结2020全年补充评价。

**Architecture:** 独立 `publication_*` 模块共享现有只读数据与滚动指标；拟合/开发进程与终评读取器由已推送冻结清单隔离。

**Tech Stack:** NumPy/SciPy、XGBoost 3.0.5、CUDA、原子JSON/NPZ、pytest。

**Spec:** `experiments/us/20261212_publication_package1/CONTRACT.md`

## Global Constraints

仅包1；908/120/223/222角色；2016–2018拟合校准、2019选择、2020冻结补充评价；零包3训练、零收费计算、旧证据不改写。

## Review Focus

- 查询站同组泄漏与未来特征泄漏。
- 克里金观测噪声与跨查询联合协方差一致性。
- GPT3度/弧度、米/毫米、年积日与椭球/正高转换。
- 冻结清单远端校验后再读取新增2020结果。
- 年初六起点对齐、空掩码、断点最终化和同配置恢复。

## Tasks

- [x] 合同审查、来源和数据哈希登记，提交推送。
- [x] 测试先行：因果特征、角色隔离、Kriging解析协方差与GPT3公式；实现 `publication_baselines.py`、`publication_gpt3.py`。
- [x] 实现固定抽样/训练/选择/校准和冻结，`publication_run.py`；真实2019预检。
- [x] 实现2020流式预测、配对统计和报告，`publication_evaluate.py`；合成年度与恢复测试。
- [x] 一次独立全改动审查、修复与针对性/相关完整测试，封存验证证据。
- [ ] 执行包1并核验阶段进展，完成后报告同步停止。

## Ledger

- 2026-12-12：收到用户包1明确执行授权。沿用现有 `codex/data-compaction-20261127` 分支和独立产物目录；不创建重复数据工作树。现有工作区干净。
- 裁定：树用固定4096微批样本面板，保留来源抽样和挖洞，但不宣称训练访问次数相同；候选数量有限以控制事后调参。
- 裁定：GPT3官方原始格网留本地；公开来源、哈希和验证，不把厂商大型文件提交仓库。
