# Ground Field v2 本机实现与复现

本目录实现新轨道的来源重审、独立空间划分、两种神经骨干和有限预算训练。核心API在 `src/gnss_field/ground_field`，首轮合同及结果在 [实验登记](../../experiments/us/20261209_ground_field_v2_start/README.md)。

## 运行

在项目根目录的PowerShell中使用现有PyTorch环境：

```powershell
$env:PYTHONPATH='src;research/engine'
$python='D:/anaconda3-2025.12-2/envs/pytorch/python.exe'
& $python -m pytest research/engine/tests/test_ground_field_v2.py -q
& $python research/ground_field_v2/prepare.py --out artifacts/ground_field_v2/data_v2
& $python research/ground_field_v2/run.py --data artifacts/ground_field_v2/data_v2 --out artifacts/ground_field_v2/pilot_v2 --benchmark
& $python research/ground_field_v2/run.py --data artifacts/ground_field_v2/data_v2 --out artifacts/ground_field_v2/pilot_v2 --activation experiments/us/20261209_ground_field_v2_start/activation.json
```

已准备好的 `data_v1` 可直接复用，无需重制包。运行器校验文件哈希；已有合同和检查点目录不会被覆盖。该命令按冻结的首轮配置运行点查询和潜空间模型，种子17、42。`last.pt` 保存模型、优化器、实际更新步数及随机状态；当前CLI从新目录启动，不自动续训或扩大预算。

## 数据与模型

候选站从原始头信息恢复，按预2020来源覆盖与几何生成新空间组。100米平面距离且50米内高差的站址通过连通分量归为同物理组，100公里空间块与物理组共同约束角色。划分文件先写出，再打开训练/开发站源文件；测试站原始文件不打开。

首轮读取产品TROWET（毫米），采用逐记录质量控制。产品头注明CAS_AIR ZTD与ERA5，湿干分离也可能包含辅助气象；本轮属于既有GNSS产品的因果历史回放，不代表已核实实时发布延迟的纯原始传感器实验。TEMP/PRESS只随原始QC缓存并标明来源，首轮模型不接收这些变量。历史PWV完整性筛选不再用于本次候选选择。

2016–2018训练，2019开发；开发读取器拒绝测试角色、2020目标、非法索引和负时效。归一化只拟合训练站2016–2018的ZWD。训练中条件/查询物理组互斥，三档条件密度等概率采样，每个历史窗口内条件集合固定。

逐站168小时历史聚合为72个token，经共享2层128维因果Transformer编码；潜空间路径使用64+16个地理锚点，点查询对照直接读取站点编码。查询头生成均值及联合位置×时效的秩32因子、正对角标准差。核心网络输出标准化单位，`FieldPrediction.to_mm(mean,std)`统一还原毫米。`covariance()`和`sample()`保证重复位置键与时效共享同一个随机变量。

## 工程验证与后续

测试覆盖未来/迟到/未知到达时间、缺测、空间分组、角色与时间边界、标签与输入隔离、查询顺序/子集/重复时效、低秩NLL、采样统计和实际更新计数。无标签抽样不消耗优化步数或预热步数；四组任务受同一个时长上限控制。

首轮是工程与学习信号验证。完整的2019多布局评估、气候/克里金/局地图对照、固定均值和边际尺度的相关结构实验、最终重拟合及2020全年终评仍按主设计逐阶段推进。
