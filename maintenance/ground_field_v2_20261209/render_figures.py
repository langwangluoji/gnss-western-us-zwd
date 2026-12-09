from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import fontManager
fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','svg.fonttype':'none'})
OUT=Path(__file__).resolve().parents[2]/'docs/figures/ground_field_v2_20261209';OUT.mkdir(parents=True,exist_ok=True)
BLUE='#1D4ED8';ORANGE='#D97706';SLATE='#475569'
def canvas(title,sub):
 f,a=plt.subplots(figsize=(16,9)); f.patch.set_facecolor('#F8FAFC');a.set(xlim=(0,16),ylim=(0,9));a.axis('off');a.text(.6,8.35,title,size=25,weight='bold',color='#0F172A');a.text(.6,7.8,sub,size=12,color=SLATE);return f,a
def box(a,x,y,w,h,title,body,color=BLUE):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08,rounding_size=0.15',facecolor='white',edgecolor=color,linewidth=1.8));a.text(x+.18,y+h-.42,title,size=15,weight='bold',color=color);a.text(x+.18,y+h-.85,body,size=11,color=SLATE,va='top',linespacing=1.8)
def arrow(a,p,q,color=SLATE): a.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=18,color=color,lw=1.6))
def save(f,n):
 f.savefig(OUT/(n+'.svg'),bbox_inches='tight');f.savefig(OUT/(n+'.png'),dpi=160,bbox_inches='tight');plt.close(f)
 p=OUT/(n+'.svg');p.write_text('\n'.join(x.rstrip() for x in p.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
f,a=canvas('地面观测 → 连续 ZWD 场','GROUND FIELD v2   /   全部新模块为设计 · 待验证')
box(a,.6,3.5,3.2,3.6,'01  站点历史','ZWD + 可用地面气象\n逐变量数值 / mask / age\n位置、高程、地形、时钟\n168小时 → 72个时间token',SLATE)
box(a,4.35,3.5,3.2,3.6,'02  多尺度潜状态','共享因果 Transformer\n128维 · 2层\n8×8细锚点 + 4×4粗锚点\n跨尺度信息交互')
box(a,8.1,3.5,3.1,3.6,'03  连续查询','任意位置 + 地形 + 时效\n独立读取条件潜状态\n查询重排 / 子集一致\n主版本 h = 0,…,6')
box(a,11.85,5.4,3.5,1.7,'均值 μ','直接预测 ZWD / mm')
box(a,11.85,3,3.5,2,'协方差 Σ','Σ = F F^T + diag(d²)\nF: QH×32；d > 0',ORANGE)
for p,q in [((3.85,5.3),(4.25,5.3)),((7.6,5.3),(8,5.3)),((11.25,5.3),(11.8,6.1)),((11.25,5.3),(11.8,4))]:arrow(a,p,q)
box(a,.6,.7,7.0,1.7,'单机制归因','值搬运 / 有效高度 / 传播特征：逐项加入，与相同骨干配对',SLATE)
box(a,8.1,.7,7.25,1.7,'精度与误差传播','h0 / F6 站宏 RMSE；F6站对差 CRPS；覆盖率与时间增量',ORANGE)
save(f,'architecture')
f,a=canvas('实验推进：先验证，再选择，最后全年终评','设计登记完成 ≠ 实验完成   /   预算待定 · 尚未启动训练')
items=[('E0  数据与运行','来源 / 新分组 / 因果测试\n无更新小批前后向与吞吐'),('E1  骨干比较','持久 / 气候 / 插值\n点查询 / 局地图 / 潜空间'),('E2  机制归因','值搬运 / 高度 / 传播\n紧接E1，逐项配对'),('E3  随机模型','固定相同均值与边际尺度\n对角 / 距离 / 天气相关'),('E4  泛化与时效','10 / 20 / 40%嵌套布局\n空洞压力 / 12–48h诊断'),('E5  最终评价','冻结后重拟合至2019末\n2020全年统一运行与报告')]
coords=[(.6,4.5),(5.8,4.5),(11,4.5),(.6,1.5),(5.8,1.5),(11,1.5)]
for i,((t,b),(x,y)) in enumerate(zip(items,coords)):box(a,x,y,4.35,2.1,t,b,ORANGE if i==3 else BLUE)
for p,q in [((5,5.5),(5.7,5.5)),((10.2,5.5),(10.9,5.5)),((5,2.5),(5.7,2.5)),((10.2,2.5),(10.9,2.5))]:arrow(a,p,q)
a.text(.6,4.0,'E0测量 → 确定预算 → E1–E4在2019开发集筛选 → 冻结全部终评臂',size=13,color=ORANGE)
a.text(.6,.55,'每阶段保留负结果；配对收益、校准和计算成本共同决定晋级。E5后不依据2020成绩调参。',size=12,color=SLATE)
save(f,'experiments')
f,a=canvas('一个后续年份，完整滚动评价','2016–2018训练 → 2019开发 → 预2020重拟合 → 2020冻结后终评')
for x,t,b in [(.6,'2016–2018','训练站拟合\n来源 / QC / 标准化'),(4.35,'2019','开发站选择架构\n确定消融与训练规则'),(8.1,'2016–2019','合并训练与开发站\n按冻结规则最终拟合'),(11.85,'2020全年','8784个名义逐时起点\n固定权重与统计量')]:box(a,x,4.9,3.45,2.2,t,b)
for x in [4.1,7.85,11.6]:arrow(a,(x-.2,6),(x+.2,6))
box(a,.6,2.7,14.7,1.55,'每个起点 t：观测更新，参数固定','截至t已到达的条件观测 → 历史编码 → 查询h0…F6；测试标签单独评分，越过2020年底的目标键不计分',SLATE)
for x,w,t,b,c in [(.6,3.45,'0–6小时','主任务：均值 + 联合误差',BLUE),(4.35,3.45,'12–48小时','独立诊断版本 / 技能衰减',BLUE),(8.1,3.45,'1–7天','外部NWP资料与三时钟预研',SLATE),(11.85,3.45,'月 / 季','平均异常 / 独立远期课题',SLATE)]:box(a,x,.65,w,1.55,t,b,c)
a.text(.6,.1,'2020有历史开发暴露；本轮采用冻结后全年评价，不称从未暴露盲测。',size=11,color=SLATE)
save(f,'timeline')
