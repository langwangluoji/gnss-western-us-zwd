# 美国西部无本站观测的 1–90 天 ZWD 预报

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
python -m pytest -q "$h/test_horizon.py"
```

NGL 按[年度压缩文件](https://geodesy.unr.edu/gps_timeseries/IGS20/trop/)获取。`acquire.py` 获取主站网和原目标站，`--extra` 获取早期参考站和新增目标站。`extra.py --profiles` 缓存 [NOAA NCEI IGRA v2.2](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/) 探空资料。`soundings.py` 默认仅读 2014–2019 年，`partial.py` 复核本地低层资料。归档产品可能更新，需核对输入摘要。
