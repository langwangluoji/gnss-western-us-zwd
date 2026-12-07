# 稀疏 GNSS 天顶湿延迟场重建

**Sparse GNSS ZWD Field Reconstruction and Probabilistic Forecasting**

把稀疏 GNSS 观测重建为可查询的天顶湿延迟（ZWD）场：先给出可解释的条件均值，再在冻结均值上生成概率场并检验校准；美国西部为主区域，欧洲在区域内独立训练并作外部验证。当前场、0–6 h 预报与概率场按任务分别评价，不合成单一排行榜。

> 仓库名保留早期 GAN 研究阶段。当前主线是“均值场 + 条件残差扩散/传输”；GAN 结果作为历史证据保留，不进入当前主张。

![研究框架](docs/figures/research_map_20261207/overview.png)

*图 1：研究框架。数据与任务 → 均值场（背景、历史创新、有向预报、物理融合）→ 不确定性（标准化残差、Gaussian/GP、Affine、Local）→ 分任务评价。跨表数字不可直接比较。*

## 60 秒

**问题**：GNSS 站网稀疏，但水汽场连续。如何给出任意坐标的当前 ZWD、未来 6 h 增量，以及可校准的不确定性？

**做法**：把观测写成

$$
y = \mu + b + s\,\varepsilon
$$

均值场 μ 由背景场、历史创新校正、有向时序预报与欧洲 VMF3 融合组成；概率场在冻结的 μ 上对标准化残差建模。点值与概率场分开训练、分开评价。

| 任务 | 当前推荐 | 关键结果 | 证据 |
|---|---|---|---|
| 美国当前场 | M2 历史创新校正（I1） | 合并站宏 RMSE **10.319804 mm** | 两日历；Joint 当前差 +0.007210 mm，区间跨零 |
| 美国 0–6 h | M3 有向时序预报（Joint v2） | F6 合并 **15.053927 mm** | 较持久性降低 7.19%；较 H_delta 降低 0.125856 mm |
| 美国概率场（F6 边际） | M6 局部扩散（Local，边际最低） | F6 fair CRPS **7.657557 / 8.750280 mm** | 较 G265 改善 0.23%；较 Affine 仅主日历成立 |
| 欧洲当前场 | M7 VMF3 融合 | micro RMSE **11.406422 mm** | 较原 I1 降低 28.39%；来自物理背景与均值融合 |

**一句话结论**：当前场保留 I1，六小时预报采用 Joint v2，概率场按指标选择；Local 相对强 Gaussian 有小幅稳定收益，但相对 Affine 的额外优势尚未在两个日历同时成立。欧洲 28.39% 的提升来自 VMF3 物理信息，不是扩散。

## 研究问题

1. **均值场**：稀疏站网下，如何构建可查询任意坐标、保留地形与海岸结构的 ZWD 当前场？
2. **预报**：历史观测创新与有向时滞信息，能否让 0–6 h 预报超过起点持久性和同预算时序骨干？
3. **概率场**：在冻结均值上，条件残差生成能否改善概率评分？相对强 Gaussian 与 Affine 的增益是否稳健？
4. **外部验证**：VMF3 物理背景与区域迁移，能否在欧洲独立站点与年份上提升当前场？

完整问题、贡献与“不做什么”见[研究章程](docs/research/00_CHARTER.md)。

## 方法总览

| 层 | 模型 | 作用 | 关键设计 |
|---|---|---|---|
| 均值底座 | M1 固定支撑背景场 | 任意坐标背景 μ_bg | 113 维查询特征 + 30 通道支撑图 + U-Net16 + GRU72 |
| 当前场 | M2 历史创新校正（I1） | μ_I1 = μ_bg + δ_I1 | 0/1/3 h 滞后 × 50/150/300 km 软核，3 km 高差输送，9 维岭回归，限幅 ±5 mm |
| 0–6 h | M3 有向时序预报（Joint v2） | μ_Joint = μ_I1 + δ_H + δ_dir | 逐站因果 Transformer；四尺度注意力；0/1/3/6/12/24 h 历史 key；有向边 MLP |
| 概率基线 | M4 天气相关高斯（G265） | 条件高斯相关结构 | c265 = c175 + 90 维天气摘要；学习半正定、单位对角相关 R；7×7 块白化 |
| 概率对照 | M5 仿射传输（Affine） | 线性速度场传输 | 与 Local 同起点、同噪声、同预算 |
| 概率候选 | M6 局部扩散（Local） | 非线性轨迹传输 | K32 原始成员；Heun0 20 步；K16 均值保持版另报 |
| 欧洲融合 | M7 VMF3 融合 | 物理背景并入均值 | VMF3-FC 1°；四格点 Kouba 修正；native/aligned/difference 三特征 |

概率输出写成：

$$
Z = \mu + b + s\,[m(c) + \sigma(c)\,T(\eta)]
$$

m(c)与σ(c)是条件位置与尺度，T是残差轨迹传输，η是空间相关标准噪声。raw版本保留独立点输出μ，概率分布的总体中心可由b、m(c)和传输改变。K16差分版本才解析保持$\mathbb{E}[Z_{\mathrm{pair}}\mid c]=\mu$；有限K16样本均值仍有采样方差。点场RMSE与概率评分分别报告。模型细节与参数见[模型目录](docs/research/03_MODELS.md)。

## 主要结果

### 美国当前场

| 模型 | 主日历 | 补日历 | 合并 |
|---|---:|---:|---:|
| M2 I1 | 9.817064 | 10.740343 | **10.319804** |
| M3 Joint（当前时效） | 9.806169 | 10.767129 | 10.327014 |

站宏 RMSE，mm。Joint 在主日历低 0.010895 mm，在补日历高 0.026786 mm；合并高 0.007210 mm，95% 区间 [-0.040866,+0.057260] 跨零。当前场保留 I1。

### 美国 0–6 h 预报

| 模型 | 主日历 F6 | 补日历 F6 | 合并 F6 |
|---|---:|---:|---:|
| I1 起点持久性 | 14.959594 | 17.297820 | 16.219944 |
| H_delta | 13.973126 | 16.207798 | 15.179783 |
| factorized | 13.877675 | 16.109646 | 15.082875 |
| M3 Joint v2 | 13.852222 | 16.077837 | **15.053927** |

Joint 相对持久性降低 1.166017 mm（7.19%）；相对 H_delta 降低 0.125856 mm，区间 [-0.166287,-0.084262]；相对 factorized 降低 0.028948 mm，区间 [-0.042988,-0.015651]。其中包含新增时序预报能力，不能全部归因最后的有向模块。

### 美国概率场

| 模型 | 主日历 F6 CRPS | 补日历 F6 CRPS |
|---|---:|---:|
| M4 G265 | 7.675242 | 8.771587 |
| M5 Affine | 7.672983 | 8.755594 |
| M6 Local | **7.657557** | **8.750280** |

fair CRPS，mm，越低越好；raw K32，双种子平均。Local 相对 G265 改善 0.2304%/0.2429%；相对 Affine 改善 0.2010%/0.0607%，补日历区间 [-0.011222,+0.000898] 跨零。Local 的小时增量 CRPS 还不如 Affine。

### 欧洲外部验证

| 当前点场 | micro RMSE |
|---|---:|
| 原 p14 + GRU + I1 | 15.927922 |
| 同结构、VMF3 输入置零 | 15.825800 |
| VMF3 native 直接背景 | 16.093232 |
| VMF3 aligned 直接背景 | 12.666135 |
| M7 VMF3 融合 | **11.406422** |

2024 确认站，59 站、63,494 个共同站–UTC 键；双种子预测先等权平均，再算 micro RMSE。融合场相对原 I1 降低 28.39%，相对 aligned 直接背景再降 9.95%；站宏 10.7419 mm。

![欧洲 2024 确认站当前场](research/europe_vmf3_20261126/figures/02_point_rmse.png)

*图 2：欧洲 2024 确认站当前场 micro RMSE。VMF3 aligned 直接背景与新 VMF3 融合分别对应口径对齐和均值融合的增量。*

欧洲概率场共享新 VMF3 均值：+6 h Local 9.827850 mm，GP 9.922660 mm（改善 0.96%）；相对 Affine 9.829470 mm 差 -0.001620 mm，区间 [-0.02264,+0.02238] 跨零。当前时效 Local 5.818850 mm，略高于 Affine 5.801660 mm。

![概率版本的配对证据](docs/figures/handoff_20261207/probability_intervals.png)

*图3：Local−Affine的F6 fair CRPS配对差及95%月份区间。raw K32在主日历区间低于零；Joint均值保持K16在两日历区间均跨零。确定性点输出、概率总体均值和有限成员均值分别解释。*

完整数字、raw/K16分表、区间与日历值见[结果总表](docs/research/06_RESULTS.md)。复现从[模型注册表](docs/research/09_REPRODUCIBILITY.md)进入，后续工作见[执行与P0验收](docs/research/10_EXECUTION_AND_P0.md)。

## 评价指标

| 对象 | 主指标 | 怎么读 |
|---|---|---|
| 美国点场 | 站宏 RMSE | 每站先 RMSE，再平均站、布局、种子；每站等权 |
| 欧洲点场 | micro RMSE | 共同有效键上合并平方误差与计数；每记录等权 |
| 概率场 | fair CRPS | 有限集合修正的连续分级概率评分；越小越好 |
| 联合场 | Energy Score | 评价空间/时间联合结构，不能由边际 CRPS 替代 |
| 校准 | 80% 覆盖率 | 必须同时看区间宽度；覆盖率可被宽区间“刷高” |
| 事件 | Brier | 20 mm 增湿/减湿事件；同时报事件基率 |
| 时间演变 | 小时增量 RMSE/CRPS | 跨起点与同起点内部两种口径，不能混用 |

关键规则：美国站宏与欧洲 micro 不可直接比较；RMSE 与 CRPS 不可直接比较；边际 CRPS 与联合 Energy Score 不可互替。公式、聚合顺序、配对区间见[评价协议](docs/research/04_EVALUATION.md)。

## 证据边界

- **美国**：2020 两组抽样日历，72 个抽样日、1728 个名义小时×3 种条件布局；135 站有标签；两日历均已开发暴露，strict_oof=false。不是完整年度、独立盲测或服务器规模验证；138 个确认站未读。
- **历史数据包**：存在 PWV 参与筛选、以及按未来可用性选站的谱系；新协议禁止 PWV/IWV/TCWV 作为条件或教师。旧实验锁与负结果不改写。
- **欧洲**：2024 是历史回看，不是业务实时；VMF3 归档只核验有效时刻映射，未逐文件追溯发布时间。
- **统计**：95% 区间条件于固定种子、共同月份与已暴露日期；多轮开发探索未做多重比较校正。
- **解释**：美国与欧洲、点场与概率场、主日历与补日历分别解释；不能把欧洲 28.39% 归因于扩散，也不能把 Local 写成全面优于 Gaussian/Affine。

完整证据等级与“什么会改变结论”见[证据与边界](docs/research/07_EVIDENCE_AND_LIMITS.md)。

## 命名

模型用 M1–M7，实验族用 E1–E6；旧代码名（p14、I1、joint v2、G265、Affine、Local、VMF3）保留在实验路径与报告里，作为可追溯标识。旧 E0–E12 只用于追溯历史，不再作为新文档编号。

| 新名 | 旧代码名 | 任务 |
|---|---|---|
| M1 固定支撑背景场 | p14 | 当前场底座 |
| M2 历史创新校正 | I1 | 美国当前场 |
| M3 有向时序预报 | Joint v2 | 美国 0–6 h |
| M4 天气相关高斯 | G265 | 概率基线 |
| M5 仿射传输 | Affine | 概率对照 |
| M6 局部扩散 | Local | 概率候选 |
| M7 VMF3 融合 | VMF3 fusion | 欧洲当前场 |

完整对照、旧 E0–E12 映射见[模型目录](docs/research/03_MODELS.md)与[实验注册表](docs/research/05_EXPERIMENTS.md)。

## 仓库与文档

| 入口 | 内容 |
|---|---|
| [docs/research/README.md](docs/research/README.md) | 研究文档总索引与阅读顺序 |
| [docs/research/00_CHARTER.md](docs/research/00_CHARTER.md) | 研究问题、分解、贡献、边界 |
| [docs/research/01_ROADMAP.md](docs/research/01_ROADMAP.md) | 阶段 S0–S7、准入门槛、下一步 |
| [docs/research/05_EXPERIMENTS.md](docs/research/05_EXPERIMENTS.md) | E1–E6 实验导航与精度对比 |
| [docs/research/06_RESULTS.md](docs/research/06_RESULTS.md) | 全部主结果与区间 |
| [docs/research/07_EVIDENCE_AND_LIMITS.md](docs/research/07_EVIDENCE_AND_LIMITS.md) | 证据等级与不能主张的内容 |
| [docs/research/08_REPOSITORY_MAP.md](docs/research/08_REPOSITORY_MAP.md) | 代码、实验、文档、产物位置 |
| [HANDOFF_FOR_GPT.md](HANDOFF_FOR_GPT.md) | 给外部协作者的 self-contained 交接文档 |
| [experiments/README.md](experiments/README.md) | 实验目录导航；完整旧目录见[LEGACY_INDEX](experiments/LEGACY_INDEX.md) |
| [paper/](paper/README.md) | 架构与模块贡献技术附录 |
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | 安装、数据布局、测试 |
| [artifacts/README.md](artifacts/README.md) | 本地大产物与复现边界 |

代码核心在 src/gnss_field；研究实现与测试在 research/engine；逐实验轻量证据在 experiments/us 与 experiments/europe；大型产物在 artifacts，不进 Git。

## 快速开始

需要 Python≥3.11、PyTorch 2.8.x。在仓库根目录运行：

~~~powershell
python -m pip install -e ".[dev]"
python -m research.layout
python -m gnss_field --help
python -m pytest -q
~~~

公开仓库只含代码、协议、指标与图件；原始观测、核心权重和大数组保存在本地 artifacts，退役权重在 GitHub Release。公开克隆缺少观测数据时，real_data/CUDA 检查会跳过。完整步骤见[快速上手](docs/GETTING_STARTED.md)。

## 给 GPT 的交接

如果要把项目交给外部模型协同，直接使用[HANDOFF_FOR_GPT.md](HANDOFF_FOR_GPT.md)：它包含当前结论、编号、指标、边界、负结果与四类协作任务，不依赖旧对话。

## 状态

- 最近一次模型训练与评价：2026-11-26。
- 数据精简：2026-11-27。
- 文档与编号重构：2026-12-07；当前没有新训练在跑。
- 论文状态：尚未形成投稿稿；paper/ 目前是技术附录。

历史研究版本固定在标签 **archive/pre-paper-restructure-20261126**；旧实验锁、负结果与退役模型不改写。
