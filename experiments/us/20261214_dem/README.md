# 美国西部 SRTM 3 角秒地形数据

研究范围为西经125°至110°、北纬25°至50°。CGIAR-CSI SRTM 4.1，WGS84 经纬度，3角秒（南北约92米，东西随纬度变化）。14块输入与拼接输出逐像元核对一致。西南角 srtm_12_07 源站未提供，保留为缺测。海面和无效值均为 −32768。SRTM 含插值填补与地表覆盖影响。

## 本地数据接口

在仓库根目录运行 python research/ground_field_v2/dem_v1.py fetch build features verify 生成全套文件。已有拼接图时只需 features verify。依赖 numpy、pandas、scipy、requests、rasterio。校验见 [tiles.csv](tiles.csv) 和 [verification.json](verification.json)。

- artifacts/ground_field_v2/dem_v1/west_srtm_3s.tif 为18000列、30000行压缩 GeoTIFF。
- station_terrain.csv 含站点采样及1、5、15 km圆形窗口内的有效比例、平均高程、起伏（标准差）、相对位置（站点DEM减均值）、局部拟合平面东向与北向坡度。窗口包含研究域外时将域外记为无效。
- terrain_sidecar.npz 与 data_v1 的 train、dev 站序一致，字段见 fields。使用各角色的 _finite 掩码、_direct 直接采样标记、_support 三尺度有效比例至少50%的标记。仅作为新增特征，保留旧输入和已提交的训练版本。
- GNSS椭球高减去 [EGM96 格网](https://cdn.proj.org/us_nga_egm96_15.tif) 大地水准面起伏后再与SRTM比较。1250个可比站绝对高差中位数7.84 m，95分位31.66 m。差异含天线架设和像元代表性，不能直接解释成DEM精度。
- 1249站有直接双线性采样支持。P438 使用约259 m外最近像元，ELLY距最近有效像元约13.8 km，站点DEM保持缺测。三个尺度有效比例低于50%的站数分别为19、35、46。

来源为 Jarvis A., H.I. Reuter, A. Nelson, E. Guevara (2008), Hole-filled seamless SRTM data V4, International Centre for Tropical Agriculture (CIAT), [CGIAR-CSI](https://srtm.csi.cgiar.org/)。原始数据和衍生站表仅存本地，使用限制见数据包 CIAT_README.txt。
