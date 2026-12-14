# 评价指标详解：定义、公式与读表方法

[返回首页](../../README.md) · [先读研究导读](11_RESEARCH_GUIDE.md) · [实验对照](05_EXPERIMENTS.md) · [精确结果](06_RESULTS.md)

评价指标分别描述点值、概率分布、空间—时间关系与事件。本文按“评什么—怎么算—怎么读—在本项目中怎么实现”逐项说明。除专门标为教学的例子，实验数值以结果JSON为准。

## 1. 先确定评价对象和符号

| 符号 | 含义 |
|---|---|
| $`y_n`$、$`\mu_n`$ | 第$`n`$个有效评价键的观测标签、确定性点预测，均用mm。 |
| $`e_n=\mu_n-y_n`$ | 评分误差；正值表示预测偏高。训练残差另用$`r_n=y_n-\mu_n`$。 |
| $`Z_{nk}`$、$`K`$ | 第$`n`$个键、第$`k`$个概率成员；$`K`$为成员数。 |
| $`q,t,h`$ | 查询位置、预测起点、提前时长；美国$`h=0\ldots6`$小时。 |
| $`N`$、$`N_s`$ | 有效键总数、站点$`s`$的有效键数；实际人口按共同有效掩码锁定。 |
| $`D`$ | 联合评分中同一起点实际有标签的站点—时效坐标数。 |

一个评价键至少确定站点、起点、时效和条件布局。美国两组日期为2020每月8–10日与15–17日；详细定义见[评价日历](11_RESEARCH_GUIDE.md#3-主日历和补日历两组固定评价日期)。

| 评价层 | 指标 | 单位与方向 |
|---|---|---|
| 点值准确度 | RMSE、MAE、绝对误差P90/P95 | mm，越小越好 |
| 系统偏差 | Bias | mm，越接近零越好 |
| 单点分布 | CRPS、fair CRPS | mm，越小越好 |
| 联合场 | 本项目归一化fair Energy Score | mm，越小越好 |
| 区间校准与集中度 | 覆盖率、区间宽度 | 比例与mm；需联合判断 |
| 参数分布密度 | NLL/d | 每维负对数密度；随变量/归一化而变，越小越好 |
| 事件概率 | Brier、fair Brier | 无量纲，越小越好 |
| 时间/空间结构 | 增量误差、站对差值CRPS | mm，越小越好 |

## 2. 点值误差

### 2.1 RMSE：均方根误差

均方根误差（root mean square error）把误差平方后平均，再开平方：

```math
\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{n=1}^N(\mu_n-y_n)^2}.
```
平方使大误差占更高权重，适合观察模型的整体精度及大误差代价。它与ZWD同用mm。RMSE为10 mm表示该人口上的均方根误差为10 mm，并不表示每条预测都在±10 mm内。

### 2.2 站宏RMSE与micro RMSE：同一公式，不同权重

**站宏**先对每站求RMSE，再平均站点；本项目美国还对条件布局和固定训练种子等权平均。有效组合完整时可写成：

```math
\mathrm{RMSE}_{\mathrm{macro}}
=\frac{1}{SLJ}\sum_{s=1}^S\sum_{\ell=1}^L\sum_{j=1}^J
\sqrt{\frac{\sum_t e_{s\ell jt}^{\,2}}{N_{s\ell j}}}.
```
$`S`$为有效站数，$`L`$为布局数，$`J`$为训练种子数。无标签组合按实现排除，每站的地位不会仅因记录更多而提高。

**micro**先把共同有效记录的平方误差合在一起，再开方：

```math
\mathrm{RMSE}_{\mathrm{micro}}=\sqrt{\frac{\sum_s\sum_t e_{st}^2}{\sum_sN_s}}.
```
每条记录等权，因此记录多的站贡献更大。欧洲点场主表先平均两种子预测，再在共同键上求micro RMSE；美国先每种子评分再平均，两者也有区别。

**教学算例，非本项目成绩：** 两站RMSE分别为4与12 mm，站宏为8 mm。若两站分别有900与100条有效记录，micro为$`\sqrt{(900\times4^2+100\times12^2)/1000}=5.367`$ mm（四舍五入到三位）。指标差异来自权重，而非计算矛盾。

### 2.3 主日历、补日历和合并RMSE

在每个固定种子、布局和站点内部，先把两组日期的误差平方和、有效计数相加：

```math
\mathrm{RMSE}_{s\ell j,\,\mathrm{both}}
=\sqrt{\frac{\mathrm{SSE}_{s\ell j,8:10}+\mathrm{SSE}_{s\ell j,15:17}}
{N_{s\ell j,8:10}+N_{s\ell j,15:17}}}.
```
SSE表示误差平方和。随后对有效站、布局和种子平均。布局分别开方，两个已算出的RMSE不直接平均。站内记录较多的日期组占更高权重，但外层仍保持站点等权。

实现见[native_weather_evaluation.point_metrics](../../research/engine/tools/terrain_diffusion/native_weather_evaluation.py)、[final_point_metrics.level](../../research/weather_native_20261126/final_point_metrics.py)。

### 2.4 MAE：平均绝对误差

平均绝对误差（mean absolute error）为：

```math
\mathrm{MAE}=\frac1N\sum_n|\mu_n-y_n|.
```
它直接表示平均绝对偏离，单位mm；与RMSE一起看，可以判断改善是否主要来自少数大误差。报告时仍需说明站宏或记录权重。

### 2.5 Bias：平均带符号误差

```math
\mathrm{Bias}=\frac1N\sum_n(\mu_n-y_n).
```
正值为系统偏高，负值为系统偏低。正负误差会相抵，所以Bias接近零并不意味着预测准确。**教学算例：** 误差为−2、+1、+1 mm时，Bias为0，但MAE为1.333 mm，RMSE为1.414 mm。仅将符号反过来定义训练残差，不应反转已报告Bias的解释。

### 2.6 P90与P95：绝对误差的高分位数

```math
P_{95}=Q_{0.95}\!\left(\{|e_n|\}_{n=1}^N\right).
```
P95为95%绝对误差所不超过的分位数，用于描述尾部；它不是95%置信区间。当前逐站审计的P90/P95先按每种子汇总布局，再按种子平均。有限样本的分位数插值规则也应保持一致，通用核心接口采用linear规则。

## 3. 单点概率分布

### 3.1 CRPS：连续分级概率评分

连续分级概率评分（continuous ranked probability score）比较完整预测分布与实际观测。设预测累积分布函数为$`F(z)`$：

```math
\mathrm{CRPS}(F,y)=\int_{-\infty}^{+\infty}
\left[F(z)-\mathbf{1}\{y\le z\}\right]^2\,\mathrm dz.
```
$`F(z)`$表示预测ZWD不超过$`z`$的概率，$`\mathbf{1}`$在条件成立时为1，否则为0。分布若整体远离观测会被罚，过于宽散也会付出代价；因此CRPS同时反映位置、离散程度和分布形状。它是适当评分规则，单位mm，越小越好。当预测退化为一个固定值时，CRPS等于该值的绝对误差，对应MAE而非RMSE。

### 3.2 集合CRPS与fair修正

由$`K`$个成员构成的经验分布，其CRPS为：

```math
\mathrm{CRPS}_{\mathrm{emp}}
=\frac1K\sum_k|Z_k-y|-\frac1{2K^2}\sum_{k,j}|Z_k-Z_j|.
```
如果成员是在相同条件下独立同分布抽取，用fair版本估计背后预测分布的CRPS：

```math
\mathrm{fair\ CRPS}
=\frac1K\sum_k|Z_k-y|-\frac1{2K(K-1)}\sum_{k\ne j}|Z_k-Z_j|,\qquad K\ge2.
```
修正的是有限成员估计偏差，而不是把预测数据变好。比较K32与K16时需保留实际$`K`$并使用对应修正；若K16还经过差分变换，分布中心和高阶结构也改变，不能将全部分差归为成员数。

当前Joint融合采用[research侧fair_crps](../../research/engine/tools/terrain_diffusion/native_weather_evaluation.py)；核心包另有经验集合CRPS接口。两者分母不同，报告时标明实际入口。

### 3.3 80%覆盖率与区间宽度

中心80%预测区间常以预测分布的10%和90%分位数$`L_n,U_n`$定义：

```math
\mathrm{Coverage}_{80}=\frac1N\sum_n\mathbf{1}\{L_n\le y_n\le U_n\},
\qquad \mathrm{Width}_{80}=\frac1N\sum_n(U_n-L_n).
```
覆盖率接近目标表示区间频率较匹配；宽度表示预测还保留多少不确定性。把区间无限放宽可以提高覆盖率，却不能带来有用预测，因此二者与CRPS联合报告。

有限成员的秩区间需使用其实际校准参考：K32第3至第30顺序统计量对连续IID预测的参考覆盖为$`27/33\approx81.818\%`$；K16第2至第15参考为$`13/17\approx76.471\%`$。它们与解析10%–90%分位区间、插值分位区间、随机化80%覆盖的口径分别登记。实现与说明见[原融合诊断](../../experiments/archive-2026-11/20261126_best_base_diffusion_fusion/paired/DIAGNOSTICS.md)、[历史配对秩说明](../../experiments/archive-2026-11/20261126_independent_pair_centering/paired/REPORT.md)。

## 4. 联合空间—时间结构

### 4.1 Energy Score：联合随机场评分

Energy Score（能量评分，ES）把同一起点的多站、多时效值看作一个向量。当前美国融合表在共同有效的$`D`$个坐标上计算fair ES，并用$`\sqrt D`$归一：

```math
\mathrm{fair\ ES}=\frac1{\sqrt D}\left[
\frac1K\sum_k\|\mathbf Z_k-\mathbf y\|_2-
\frac1{2K(K-1)}\sum_{k\ne j}\|\mathbf Z_k-\mathbf Z_j\|_2\right].
```
$`\|\cdot\|_2`$为欧氏距离。它评价整个预测向量的分布，单位mm；先逐起点评分再按原summary汇总。高维下单个ES也不充分展示所有依赖差异，因此还看站对差值、时间增量和事件。

美国实现为[fair_energy](../../research/weather_native_20261126/probability_joint_audit.py)。欧洲用两个不重叠半集合的独立成员差估计第二项，目标相同、估计方式与方差不同，见[prob_evaluate](../../research/europe_vmf3_20261126/prob_evaluate.py)。通用核心包的K²分母V-statistic接口不是当前美国主表的实现。

### 4.2 站对差值CRPS：两个位置是否一起变化

对站点$`i,j`$构造每个成员的空间差值$`Z_{i,k}-Z_{j,k}`$，再对观测差$`y_i-y_j`$计算fair CRPS。这直接检查站间差异的概率分布，按站对间距0–50、50–150、150–300、300 km以上分层。它与“查询位置到最近有效条件站的距离分层”是不同概念。

### 4.3 小时增量RMSE与CRPS

同一预测起点的内部增量为：

```math
\Delta_h Z(t,h)=Z(t,h+1)-Z(t,h).
```
对确定性增量误差算RMSE，对集合增量分布算fair CRPS，检验模型是否预测出逐小时变化。跨起点的当前场增量则为$`\mu(t+1,0)-\mu(t,0)`$，比较的是不同预测起点的当前输出。

原概率成员在各起点独立采样，因此相邻起点的第$`k`$个成员不能直接当成同一条连续生成天气轨迹。同起点内部的七时效成员才具有该轮定义的轨迹身份。所有跨起点增量在每个72小时连续片段内算，不跨日历空档。

## 5. 事件概率与分布密度

### 5.1 Brier与fair Brier：增湿/减湿概率

本项目主事件为同一起点六小时端点差$`y(t+6)-y(t)\ge20`$ mm，或$`\le-20`$ mm；它与“六小时中任一时刻超过阈值”不同。另有10、30 mm阈值作辅助。

设事件是否发生为$`o_n\in\{0,1\}`$，预测概率为$`p_n`$：

```math
\mathrm{Brier}=\frac1N\sum_n(p_n-o_n)^2.
```
概率由$`K`$个独立成员的事件比例$`\widehat p_n`$估计时，当前研究代码使用：

```math
\mathrm{fair\ Brier}=\frac1N\sum_n\left[(\widehat p_n-o_n)^2-
\frac{\widehat p_n(1-\widehat p_n)}{K-1}\right].
```
越小越好，单位为无量纲。fair估计在有限样本中可为负，不擅自截断。必须同时给事件基率$`\overline o`$，因为罕见事件上持续报低概率也可能取得较低的原始Brier。代码与冻结事件定义见[event_audit.py](../../research/weather_native_20261126/event_audit.py)及[event lock](../../research/weather_native_20261126/event_audit_lock.json)。

尾部加权CRPS将六小时差值在增湿阈值处取$`\max(x,20)`$，或在减湿阈值处取$`\min(x,-20)`$后评分，用于强调相应尾部，仍以mm表示。它与Brier评价对象不同。

### 5.2 NLL/d：每维负对数似然

负对数似然（negative log-likelihood）在模型提供密度$`p`$时定义为：

```math
\mathrm{NLL}/d=-\frac1d\log p(\mathbf y\mid c).
```
$`d`$为被评分向量维数。它衡量模型给观测分配了多大的联合密度，越小越好。与只给出集合成员的模型相比，参数化Gaussian/Student-t可以按其密度计算；纯样本Local不能凭成员数直接得到可比的NLL。数值还依赖物理单位或残差标准化，比较须保持相同变量、维数和归一化；不是mm误差。

## 6. 优化幅度和不确定性

### 6.1 差值、相对改善与消融

对误差型指标，定义候选减对照：

```math
\Delta S=S_{\mathrm{candidate}}-S_{\mathrm{reference}},\qquad
\mathrm{Gain}(\%)=100\frac{S_{\mathrm{reference}}-S_{\mathrm{candidate}}}{S_{\mathrm{reference}}}.
```
负差值、正改善率均表示候选误差更低。Joint的F6相对持久性为−1.166017 mm、改善7.19%；相对同预算factorized为−0.028948 mm。更换对照会改变这个数字回答的科学问题，不能把它们当作同一个“模块贡献”。

**消融实验**是在可比较条件下移除或替换某个模块，观察改变。例如H_delta与Joint、factorized与Joint。新增VMF3则同时新增物理信息；对原I1的28.39%包含信息条件扩充，不只是网络结构变化。

### 6.2 配对bootstrap与95%区间

Bootstrap是重复重采样估计统计量波动的方法。当前美国主比较使用2000次共同月份重采样：每次对候选/对照、全部站点、布局和两个固定种子使用同一批月份。RMSE先在每次重采样中分别重算两个模型的站宏统计量，再相减；CRPS等可加分数按原登记权重聚合。

区间下、上界来自差值重采样分布的2.5%与97.5%分位数。区间横跨零表示这些条件下尚不能稳定确定改善方向，不代表已经证明两模型相同。区间条件于固定种子、采样流与开发暴露日期，未经多重开发比较校正；它不承担盲测总体显著性的解释。实现见[paired_interval](../../research/weather_native_20261126/paired_mean_summary.py)。

### 6.3 有效人口、分层与strict_oof

指标至少附区域、年份/日期、站点角色、时效、共同键、聚合权重、种子和成员数。按月份、地形、高程、沿海距离、最近条件站距离和困难站分层，可以查看总体平均所覆盖的不同场景。

strict_oof=false记录残差并非由完整严格折外基础预测构造；两组2020日期已开发暴露是另一条证据边界。严格折外残差、空间确认和时间盲测需要分别设计，不能通过修改同一个状态字段相互替代。

## 7. 读表检查表

1. 先确认当前场、未来点值还是概率分布，再选RMSE或CRPS等指标。
2. 确认站宏/micro、先集成/先评分、日期与有效人口一致。
3. 确认对照的信息条件与预算，区分整体方案收益和模块增量。
4. 看主/补日期与区间，再看合并平均；概率结果同时读增量、联合、事件和覆盖。
5. 需要精确复算时进入对应的JSON及代码入口，不从截图中反推全部合同。

## 8. 定义依据

- Gneiting & Raftery (2007), *Strictly Proper Scoring Rules, Prediction, and Estimation*. [DOI](https://doi.org/10.1198/016214506000001437)。用于适当评分规则、CRPS及相关概率评分概念。
- Ferro, *Fair scores for ensemble forecasts*. [DOI](https://doi.org/10.1002/qj.2270)。用于独立集合的fair评分思想；本项目具体估计量以上述代码为准。
- [当前融合summary](../../experiments/archive-2026-11/20261126_best_base_diffusion_fusion/paired/summary.json)、[点场合并JSON](../../experiments/archive-2026-11/20261126_final_research_summary/point_metrics.json)、[欧洲报告](../../research/europe_vmf3_20261126/REPORT.md)提供实际计算与聚合合同。
