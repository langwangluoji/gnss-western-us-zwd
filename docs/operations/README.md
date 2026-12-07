# 运行与维护文档

研究结论、模型编号与评价口径见[研究文档](../research/README.md)。本目录只放“怎么装、怎么跑、怎么验证、产物在哪”的操作文档。

| 文档 | 用途 |
|---|---|
| [GETTING_STARTED.md](../GETTING_STARTED.md) | 环境、安装、数据布局、最小运行、测试 |
| [EXPERIMENT_RUNBOOK.md](../EXPERIMENT_RUNBOOK.md) | 实验执行步骤、检查清单、失败处理 |
| [METHOD_VALIDATION.md](../METHOD_VALIDATION.md) | 证据分级、实验锁、最低评价要求、数据隔离 |
| [LOCAL_ARTIFACTS.md](../LOCAL_ARTIFACTS.md) | 本地大产物、轻量证据、Git 边界 |
| [OPTIMIZATION_ROADMAP.md](../OPTIMIZATION_ROADMAP.md) | 工程优化与后续维护项 |
| [PROJECT_ARCHITECTURE.md](../PROJECT_ARCHITECTURE.md) | 包结构、数据流、入口 |
| [NEXT_STAGE.md](../NEXT_STAGE.md) | 阶段性待办；若与[路线图](../research/01_ROADMAP.md)冲突，以路线图为准 |

## 常用命令

~~~powershell
python -m pip install -e ".[dev]"
python -m research.layout
python -m gnss_field --help
python -m pytest -q
~~~

## 维护边界

- 原始观测、权重、大数组、缓存与凭据不提交 Git。
- 实验目录不重命名；新增实验另建目录，并在[实验注册表](../research/05_EXPERIMENTS.md)登记。
- 任何“已同步”的说法必须核对本地与远端提交一致；不要用“已启动后台任务”代替验证完成。
- 收费服务器任务、确认站标签读取与新训练协议必须单独授权，不在日常维护中自动执行。
