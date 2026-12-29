# 方向信息何时改善连续湿延迟场的重建

**实际选模保留图网络 111。** 2016–2018 年拟合，在已多次查看的 2019 年开发样本中，原生图模型当前站均 RMSE 为 9.357 mm，加入有符号方向读取为 9.344 mm。差值 −0.013 mm，同时 95% 区间 [−0.061, +0.036] mm。改善未达到事前门槛 0.10 mm。结果没有确定真实场预测上限。

## 主要发现

- **观测几何决定方向能否辨认，查询位置决定辨认方向有多少用。** 平流轴垂直于站线时，两个方向给出完全相同的历史分布。线外目标仍会因方向不同而改变。靠近这一极限时，后验均值相对线性估计的首项为三次交互，平方收益在一般非退化情形下为站网沿轴宽度的二阶量。[推导](THEORY.md)与[积分核验](CUBIC.md)。
- **两个场的全部时空协方差都相同，方向读取的作用仍能不同。** 每段轨迹共享一个方向时，有符号 S 相对去符号 U 在 Transformer 和 111 中分别降低当前点值超额 MSE 4.558 和 3.370 模拟 mm²。改为两个反向高斯场相加，对应变化为 −0.018 和 +0.053。两场效应差的同时区间分别为 [−5.135, −3.945] 与 [−3.944, −2.902]。[匹配实验](matched_design.json)与[结果](matched/)。
- **当前时刻优先研究新增观测怎样改变各目标的估计。** 两种掩码各自独有 32 份报告。原有 S 仅取回这些报告所能带来收益的 2.60%–4.50%。已知核族并用训练样本估计参数后，只换门控可达 7.39%–8.95%，只换完整读取可达 52.14%–56.91%。六小时后，后者条件收益转负。这里的基准是每个预测器自身的条件平均。[信息分解](INNOVATIONS.md)与[交叉替换](READOUT.md)给出定义、假设及反例。
- **不确定性和空间连续性需要各自的检查。** 预测值相同仍可能需要不同的区间。图 111 在 2019 年开发资料中的名义 90% 区间分别覆盖 87.73% 的当前点值和 95.94% 的近站原始差值。可在任意坐标查询的网络在近邻更换处也可能不连续。[条件区间](uncertainty/)、[实测诊断](real_diagnostics/)与[边界检验](CONTINUITY.md)。
- **报告时间决定网络能用上哪些乘积。** 每站上报三次、各时次观测数相同，错时安排让原四端点方向分数恒为零，而开阔布局仍可用完整概率模型以 97.03% 的平均准确率辨别方向。只要求每个乘积的两份报告可见，在新的开阔和成簇模板上，Transformer 与图 111 的当前点值超额 MSE 相对四端点分别降低 7.56% 与 7.22%。没有平移时，两者分别增加 0.526 与 0.427 模拟 mm²。实测邻域并未出现三个时差均缺少四端点的情况。[构造与验证](ASYNC.md) · [实测可见性](support/counts.csv)。

## 研究记录与证据

|要核实的问题|入口|
|---|---|
|实验的决策顺序、信息条件、停止规则|[研究记录](RESEARCH_PLAN.md) · [原始登记](protocol.json) · [实测登记](real_design.json)|
|历史研究与现有模型的关系|[文献与原文](LITERATURE.md) · [上一轮时间读取](../20261229_attention_field/) · [图网络来源](../20261225_field_learning/)|
|读取能力和理论假设|[标量限制与双通道构造](CAPACITY.md) · [局部压缩、错时观测](ASYNC.md) · [同协方差与条件方差](SPECIFICITY.md)|
|模型构建、输入输出、计算量|[结构定义](architecture.json) · [共同支路](motion.py) · [两端点读取](pair_read.py) · [执行清单](execution.json)|
|端到端受控检验|[移动场](synthetic/primary.csv) · [同协方差](matched/) · [错时场](pair_read_results/primary.csv)|
|训练和评价各自改变什么|[交叉评价的事后分解](LAW_TRANSFER.md) · [逐模板差值](law_transfer_units.csv) · [同时区间](law_transfer.csv)|
|实测结果|[站均误差](real_results/means.csv) · [同时区间](real_results/ci.csv) · [近站差值](real_results/contrast_intervals.csv) · [时间分解](temporal_results/)|
|实测方向信号的替代解释|[相邻时窗](persistence/) · [共同可见时次](reference/) · [四端点数量](support/)|
|新增报告的价值|[条件副本](innovation/) · [矩估计](moments/) · [幅度与方向](response/) · [投影上限](filter/) · [冻结交叉](crossed/)|
|总误差与新增报告能否反向变化|[配对分解](PAIRED_GAIN.md) · [八点均值](paired_spatial_mean.csv) · [200 项同时区间](paired_gain.csv)|
|已知方向概率后还需要哪些历史|[条件仿射投影与方向概率的限制](HISTORY.md) · [完整历史](affine/means.csv) · [所有方向概率函数的上界](scalar/means.csv)|
|所有观测一起放大是否足够|[只调强度与相对权重](AMPLITUDE.md) · [配对上界](amplitude/means.csv)。当前点值下，两向量读取高出只调强度上界约 8.94 和 9.29 个百分点，六小时尚不能排序。|
|下一阶段研究|[显式观测更新与偏差可核算的评价](NEXT_STUDY.md)，独立设计，尚未启动|

## 数据与计分

模拟只使用已知生成规律的连续场。给出真值方向、已知核函数或正确方向预测的计算只用来辨别机制。神经网络不以这些量为输入或监督。点值和差值的模拟超额均方误差是预测与相应后验均值的平方距离，单位为模拟 mm²。主评价在站网模板层面配对，两个固定种子不作为独立测试单位。

GNSS 产品为 GPAC-Repro 的 CAS_AIR 小时天顶湿延迟。产品方静力项采用 ERA5 气压廓线。模型输入为参考站 ZWD、报告状态、日期时钟和静态几何地形。目标站只给静态位置、地形与时钟。没有目标实测历史、GPT3、外部天气或水汽柱条件。训练池 908 站码、891 物理组。2019 开发有 180 个起报时刻、223 个登记站码，211 个站码实际可计分。主结果先在站内对有效起报求均方根，再等权平均站码、三个 182 参考站布局与两个训练种子。未来误差为 1–6 h 各时效结果的算术平均。91、363 参考站属于辅助分析。2020、额外 148 站、确认材料和独立长时效协议均未启用。

## 复现范围

[运行核验](fit_inventory.py)记录 48 次完整拟合，即 40 次模拟与 8 次 GNSS 训练，共 528,000 次参数更新。单卡训练段累计 8,454.82 秒，含 4 个千步试跑前缀各一次。另有 6 次固定专家下的三参数门控拟合与 4 次历史原生重放，不计入完整拟合。计时范围不含制包、另行推理与出图。训练和评估只用本机，未启用服务器。

建议在仓库根目录使用与记录相同的 Python 和数值库，保留仓库相对路径。导入同级与历史脚本时须直接运行脚本文件。原始文件按字节核验，重新格式化代码、变更换行或在不同 BLAS 环境重建随机训练张量可能使哈希检查失败。出现不一致时应定位环境差异，保留原有清单。

### 公开表格与数学复算

~~~powershell
$m = "experiments/us/20261230_motion_attention"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -B -m pytest -p no:cacheprovider -q $m
python -B "$m/verify_public.py"
python -B "$m/verify_real.py"
python -B "$m/verify_diagnostics.py"
python -B "$m/fit_inventory.py"
python -B "$m/continuity.py" --verify
python -B "$m/cubic.py" --verify
python -B "$m/posterior_integral.py" --verify
python -B "$m/training_moments.py" --verify
python -B "$m/response_geometry.py" --verify
python -B "$m/conditional_filter.py" --verify
python -B "$m/affine_ceiling.py" --verify
python -B "$m/scalar_bound.py" --verify
python -B "$m/amplitude_bound.py" --verify
python -B "$m/crossed_read.py" --tables
python -B "$m/paired_gain.py"
python -B "$m/law_transfer.py"
~~~

公开核验包括配对区间、数据来源哈希、解析计算和逐模板结果。四项 CUDA 捕获测试在没有 CUDA 时跳过。核验环境为 Python 3.11.13、PyTorch 2.8.0+cu129、NumPy 2.3.5、SciPy 1.16.3、pandas 2.3.3、pytest 9.0.3 和 Matplotlib 3.10.9。训练和原权重重放另需本机档案，训练使用 RTX 4060 Laptop。图 6 底图和位置数据在本地绘图包内，其余图由公开脚本与表格生成。

### 训练与推断入口

新的从头复算使用独立工作副本与输出区。下列顺序记录原始流程。每一步保留自己的输入合同和最终权重，已完成的本机目录供审计。

|材料|运行顺序|
|---|---|
|模拟和主网络|mechanism.py，fit_motion.py --pilot，fit_motion.py，panel_motion.py --predict，score_motion.py|
|同协方差反证|matched_train.py，matched_evaluate.py|
|条件副本|conditional_replay.py --predict，training_moments.py，crossed_read.py，复算时使用 crossed_read.py --verify|
|错时观测|asynchronous.py，pair_gate.py，达到门槛后 pair_train.py 和 pair_evaluate.py|
|实测|transfer.py replay，transfer.py check，transfer.py fit --seed 17 --steps 1000，检查监测值，再运行 transfer.py fit 与 score_real.py|
|保留本机的权重核验|fit_inventory.py --private，continuity.py --replay|
|条件副本的空间分解|paired_gain.py --private，读取已存的模拟预测，核对 19,200 项配对量|
|同协方差场的训练和评价差异|law_transfer.py --private，重建两个后验，从已存预测核对 3,072 项配对差值|

实测依赖站组划分、历史抽样、2016–2019 归档和模型文件。公开表格支持指标复核。工程中的原始站点、逐样本输出、权重和未投稿文稿只保存在本机。参见[历史数据复现说明](../20261225_field_learning/REPLICATION_2019.md)。
