# 切萨皮克湾逐小时水位的可用性

**12 站可用于检验强周期与海岸屏障下的空间重建。** 2016–2018 年共有 313,204 个有效站时，覆盖率 99.23%。2018 年有 8,340 个小时全站齐报，天然缺测主要集中在少数时段。若要检验间歇性、成片断报和跨站错时，应对原本有值的记录施加配对掩码，单列天然缺测结果。

|年份与用途|有效站时|12 站齐报小时|最少同时可用站数|最长单站中断（小时）|
|---|---:|---:|---:|---:|
|2016 训练|104,097|7,602|9|80|
|2017 训练|104,446|8,111|7|65|
|2018 开发|104,661|8,340|7|42|

2019 年只核查各站产品目录列出的起止时间，未请求观测。目录覆盖只说明存在候选产品。当前站表偏向持续运营的站，记录采用事后核验的名义整点。产品按月核验，缺少接收时间，适合回顾重建。

## 站点与质量

[NOAA CO-OPS 站表](https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=waterlevels)在北纬 36.75–39.65°、西经 75.72–77.25° 内列出 16 站。逐站查询 [MDAPI](https://api.tidesandcurrents.noaa.gov/mdapi/prod/) 的基准表和产品目录。其中 14 站提供有效的 NAVD88 高程转换数值，潮汐基准历元均为 1983–2001。8638901 和 8639348 只有基准名称，未采用。部分基准表在 2020 年获批，统一采用现行核验版做历史回看。

[逐小时水位](https://api.tidesandcurrents.noaa.gov/api/prod/)取 hourly_height，NAVD，米，GMT。按[字段定义](https://api.tidesandcurrents.noaa.gov/api/prod/responseHelp.html)依次剔除缺值、推算值 I、其余超限标志 L。主湾 12 站分别剔除 151、2,290 和 3 个站时。超限可能含真实极值，极端事件分析应另核查。保留零值和负水位，不插补。重复时刻、非整点、越年或未知标志触发失败。

## 水域连通性

用 [GSHHG 2.3.7](https://github.com/GenericMappingTools/gshhg-gmt/releases/tag/2.3.7) 全分辨率一级陆地多边形，在西经 77.36–75.61°、北纬 36.67–39.71° 范围取包含西经 76.25°、北纬 38.70° 的连续水域。采用 UTM 18N，主组允许站点距该水域至多 1 km。12 站最大偏离 291 m。Chesapeake City 和 Washington 距该图层水域分别约 5.2 和 28.7 km，窄河道连通性在此分辨率下无法确认，两站保留在 14 站质控表中。

两站连线两端各扣除 1 km 后，66 对中 65 对仍有至少 1 km 位于主湾水域之外。二元屏障分组严重失衡，可用域外线段占比作描述性诊断。连线长度不能代表沿水路的传播距离。沿岸 12 站也不足以单独检验高密度站点冗余。模型比较应保留时钟和几何对照，检验潮汐周期之外的增益。

## 复现

在仓库根目录运行，使用 Python、NumPy、PyShp、Shapely 2 和 pyproj。首次下载用 `--fetch`，已缓存时省略。公开测试只依赖 NumPy、pytest 与本目录表格。

```powershell
$m="experiments/us/20261230_field_memory"
python -B "$m/coast_audit.py" --fetch
python -B -m pytest -p no:cacheprovider -q "$m/test_coast_audit.py"
```

[站表](coast/catalogue.csv) · [站年质控](coast/quality.csv) · [年度覆盖](coast/coverage.csv) · [站对几何](coast/pairs.csv) · [原始来源和内容校验](coast/sources.csv)

仅本地保存的 `artifacts/field_memory/coast/connected.npz` 为 12 站主组，`hourly.npz` 为 14 站基准合格组。两个文件均含 `values[time,site]`、整点 `time`、站号 `site`、`lat` 与 `lon`，无效值为 NaN。此阶段完成数据审计，尚未评价模型。
