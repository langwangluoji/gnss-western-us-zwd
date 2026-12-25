# 北美西部无本站观测的 1–90 天 ZWD 预报

[核对主结果、跨区域比较和数据来源](../20261225_forecast_evidence/) · [查询后续留存预报](../20261224_prospective/)

主站组登记的 222 个目标站码中，209 个在美国，13 个在墨西哥。实际年度样本由观测天数和各时段的有效起报次数确定。

本研究检验稀疏参考站的历史和当前观测，可以把季节气候值的误差降低多少。每次起报一次性给出未来 90 个日均值。下一次起报可以接收新观测，上一条预报轨迹保持原样。

| 术语 | 本研究的定义 |
| --- | --- |
| 天顶湿延迟（ZWD） | GNSS 产品中的湿延迟，单位为 mm。模型仅接收参考站 ZWD、可用性、地形几何和时钟 |
| 目标位置 | 输入中没有该位置的历史或当前观测。按物理位置分组后分配参考和目标角色 |
| 第 30 天和第 90 天 | 从起报日的下一天开始计数，各取一个日均值 |
| 前 30 天、前 90 天和第 31–90 天 | 三个独立评分窗口。每个窗口在所有方法共同的有效日期上取平均 |
| 站宏 RMSE | 各站跨起报日求均方根误差，再等权平均站点。跨年汇总给各年相同权重 |
| 增益 | 基线误差减模型误差。正数表示模型降低误差 |

## 开发实验

[用户确认的任务](design.json)采用独立的年度划分。已有 [2019 年探空与小时预报](../20261224_sonde19/) 和 [2020 年小时尺度研究](../20261218_v57_frozen/) 保留原评价条件。早期项目已经分析过 2021 年美国数据，因此原产品的 2021 年结果归入历史回看。

参考站历史从 2000 年起按实际覆盖读取。模型用 2006–2016 年拟合，在 2017–2018 年开发，留出 2019 年校准预报区间。早期年份的向前检验逐年用以前年份拟合回归系数，2011–2016 年在当年伪目标站按登记顺序每四站取一站。2017–2018 年使用开发站。三套布局均从拟合池的 908 个站中预先选取 182 个参考站，实际有效站随日期变化。

| 开发证据 | 可核查内容 |
| --- | --- |
| [站点](station_geometry.csv) · [布局](layouts.json) · [输入摘要](cas_development.csv) | 登记顺序、站点角色、地形与文件摘要。输入文件保留在本地 |
| [初试](linear_dev.csv) · [时空响应](response_dev.csv) · [条件网络](pilot_dev.csv) | 早期季节面、日尺度回归、时间记忆和神经网络对照 |
| [季节插值](background_dev.csv) · [相似历史](analogue_dev.csv) · [季节平滑](cycle_risk.csv) | 高程、局地起伏、海岸距离、历年相近日历日与最近年份权重 |
| [时效回归](filter_dev.csv) · [空间对比](contrast_dev.csv) · [长短分离](separated_risk.csv) | 固定信息条件下的历史长度、方向、小时变化和慢变修正 |
| [本地探空复核](local_profile_check.csv) · [有限高度积分](local_closure.csv) | 用户提供的低层资料与 NOAA IGRA 全廓线重积分的处理差异 |
| [外部产品](ngl_plan.json) · [新增位置](extra_plan.json) · [筛选规则](selection_plan.json) · [验证方案](forecast_plan.json) | 测试资料、角色和预报时点限制、主要比较、误差分解与相关性处理 |

原产品的文件头标明 CAS_AIR ZTD 与 ERA5。NGL 解算也采用气象模型辅助。模型在名义产品时刻上作历史回报，资料的实际发布延迟尚未纳入。

## 开发结果与评分前选择

[筛选](selection_plan.json)在 2017–2018 年的两个种子上，用第 1 天和第 2–7 天平均值的对数 RMSE 等权选择近期响应。移除显式观测密度输入的模型得分最低。随后加入第三个种子，保持同一参考站和监督样本，按[补充方案](extension_plan.json)重训对照。下表是逐年、布局和种子等权平均的[开发误差](adaptive_dev.csv)，单位为 mm。每个种子独立计分。后续评价在预报值上平均三个种子。

| 近期分支 | 第 1 天 | 第 2–7 天均值 |
| --- | ---: | ---: |
| 选定模型 | 15.179 | 21.398 |
| 去掉起报日内的小时变化 | 20.228 | 21.834 |
| 去掉方向核 | 16.137 | 21.498 |
| 仅保留一个 35 km 核 | 17.079 | 21.737 |
| 门控仅读取静态与日历背景 | 15.242 | 21.267 |
| 去掉门控中的地理描述 | 15.225 | 21.318 |

三套布局的 2006–2016 年训练样本含 2,879,034 个完整窗口。相邻窗口共享观测，同一站点可在不同布局中充当伪目标。第 1–7 天用条件残差网络修正线性响应，之后保留线性响应。自第 4 天起按指数函数把权重转移给季节面和最近 30 天的空间异常。主模型的[慢变系数](response_coefficients.csv)为 0.02486 和 −0.04438，分别乘以局地减区域的标准化异常和区域标准化异常。该权重函数是模型假设。预报价值的判断同时参考逐日直接回归与直接输出 90 天的网络。

[统一历史跨度](alignment_risk.csv)后，前向开发年份第 31–90 天均值的误差由 9.541 降至 9.506 mm。这个收益只用起报年前的历史资料即可获得。在新季节面上，[加入最近一个月的异常](innovation_risk.csv)又降至 9.490 mm。开发阶段保留原主模型，并将这一组合列为补充候选，各自与对应季节面比较。

2019 年 191 个开发站用于[误差分布校准](probability_plan.json)。[小时尺度回放](hourly_plan.json)沿用 v5.6 的两个冻结权重，2019 年前六个抽检起报与原存档偏差为 0 mm。[同产品拟合](replication_plan.json)另用较早的 NGL 参考站轮流充当伪目标。

[本地探空来源核验](zenodo_summary.json)对照 [Zheng 等的公开数据集](https://doi.org/10.5281/zenodo.5854312)。本地 34,434 条记录中，34,307 条匹配，六个核对字段均在绝对容差 0.000001 内一致。公开包中未找到 74612 站的 126 条记录和 72493 站 2017 年的一条记录。用本地明细直接作有限高度积分，34,385 个可积廓线平均少 28.11 mm。改用 NOAA IGRA 气压层重新积分后，32,291 个通过质控的共同廓线与本地地面 ZWD 的绝对差中位数为 0.431 mm，两种处理共享原始放球观测。

## 开发阶段复现

从仓库根目录运行。需要 Python 3.11 或更新版本、NumPy 2.x、SciPy、pandas、requests、PyTorch、pytest。重建新增站点的地形属性另需 rasterio 和 pyproj。静态站表和布局已随目录保存。已有产品和缓存路径由 `daily.py` 定义，下载的资料、权重和大数组保留在 `artifacts/ground_field_v2/horizon90`。

```powershell
$h = "experiments/us/20261224_horizon90"
python "$h/daily.py"
python "$h/season.py"
python "$h/bank.py"
python "$h/compare.py"
python "$h/response.py"
python "$h/conditional.py" --build --device cpu
python "$h/products.py" cas_reference cas_hourly
python "$h/background.py"
python "$h/state.py"
python "$h/filters.py"
python "$h/slow.py"
python "$h/analogue.py"
python "$h/cycle_control.py"
python "$h/separation.py"
python "$h/neural.py" --build --device cuda
python "$h/neural.py" --device cuda --runs today_support_off today_ns_daily today_ns_radial today_ns_noland today_ns_noclock today_ns_fixed today_ns_local today --seeds 73
python "$h/align.py"
python "$h/innovation.py"
python "$h/calibrate.py"
python "$h/forecast.py" --regions local replay balloon_cas
python -m pytest -q "$h"
```

NGL 按[年度压缩文件](https://geodesy.unr.edu/gps_timeseries/IGS20/trop/)获取。`acquire.py` 获取主站网和原目标站，`--extra` 获取早期参考站和新增目标站。`extra.py --profiles` 缓存 [NOAA NCEI IGRA v2.2](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/) 探空资料。`soundings.py` 默认仅读 2014–2019 年，`partial.py` 复核本地低层资料。归档产品可能更新，需核对输入摘要。

## 评分前补充检验

按[补充方案](refinement_plan.json)检验六种地形插值。给定参考站已拟合的季节曲线，逐次留出物理位置估计插值误差，再按年内相位组合六个估计。第 31–90 天均值的[前向开发误差](terrain_cycle_risk.csv)由 9.5064 mm 降至 9.4715 mm，全年固定权重为 9.4716 mm。两种权重的开发误差接近。28 组近期变化和波动幅度修正均未通过[跨年筛选](memory_risk.csv)，保留原主模型、季节组合、组合加近期响应及无指数衰减的逐日回归。另用 [XGBoost 与 Transformer](direct_plan.json) 作直接预报对照。

| 证据 | 用途 |
| --- | --- |
| [来源](input_ngl.csv) · [参考站质控](qc_references.csv) · [站点引用](station_citations.csv) | 已规划的 5,068 个站年中，4,558 个有归档。时间跨度包括 2026 年的固定快照。缺失归档保留原站号和状态 |
| [单次起报复算](cutoff_audit.csv) | 截断参考站序列，在 19 个日期抽取目标位置重算，2,296,530 个逐日预测值的最大绝对差低于 0.00005 mm |
| [同来源训练](replica_input.json) · [站点折](replica_folds.csv) | NGL 参考站分四组轮流充当伪目标，2012–2021 年共 334,506 个完整窗口 |
| [探空配对](local_plan.json) · [跨产品检验](hourly_plan.json) | 本地 2014–2019 年共同放球的两种解算。2022–2025 年另验冻结小时网络 |
| [时间相关](dependence_plan.json) · [相关系数](temporal_lags.csv) | 在 199 个逐日分位值不变的条件下，改变未来 90 天之间的秩相关，评价整条轨迹和窗口均值 |
| [季度](quarter_plan.json) · [不完整第五年](extension2026.json) | 四年 16 次互不重叠的起报，另给 2022–2025 全日历和 2022–2026 同期检验 |
| [推断](inference_plan.json) · [软件环境](runtime.json) | 双层时段重抽样、五个主要终点与逐日同时区间。主评价按原有站点在 2022–2025 年的年内完整时域定义 |

在具备开发缓存的本地副本上，依次生成对照、参考资料、预报与核验记录。大文件路径见 [daily.py](daily.py) 与 [products.py](products.py)。站点代码 CSTL、RICH 在部分年份指向其他地点，按预设 100 m 坐标门限过滤。研究以产品的名义观测时刻回放，实际发布需要额外时间。

```powershell
python "$h/extra.py" --profiles
python "$h/acquire.py"
python "$h/acquire.py" --extra
python "$h/recent2026.py" download prepare
python "$h/products.py" prior references
python "$h/soundings.py"
python "$h/partial.py"
python "$h/zenodo_check.py"
python "$h/station_doi.py"
python "$h/relief.py"
python "$h/terrain_cycle.py"
python "$h/memory_response.py"
python "$h/tree.py"
python "$h/attention.py"
python "$h/bridge.py"
python "$h/forecast.py" --regions original additional balloon
python "$h/recent2026.py" predict
python "$h/replica.py" build train predict
python "$h/competitors.py"
python "$h/refined.py"
python "$h/quarters.py" issue
python "$h/local_pair.py" issue
python "$h/dependence.py"
python "$h/receipts.py"
python "$h/cutoff_audit.py"
python -m pytest -q "$h"
```

上述步骤用于独立重建。原评估的 `freeze.py create` 保存预测与评分代码的 SHA-256 清单。原始输入、权重、逐次预测和未投稿论文留在本机。新训练或归档更新所生成的文件另建清单，不覆盖已记录的结果。
