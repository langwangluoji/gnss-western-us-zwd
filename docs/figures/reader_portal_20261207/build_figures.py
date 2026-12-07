# Render explanations and existing experiment comparisons. No model/data evaluation.
from pathlib import Path
import json,hashlib,os
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'maintenance/reader_portal_20261207/cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
import numpy as np
FONT=font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
plt.rcParams.update({'font.family':FONT,'font.size':12,'axes.unicode_minus':False,'mathtext.fontset':'stix','svg.fonttype':'path','svg.hashsalt':'gnss-reader-20261207','figure.facecolor':'white','axes.facecolor':'white'})
INK='#17344D';MUTED='#5B7182';TEAL='#008087';BLUE='#2867AF';ORANGE='#B65D25';LINE='#DCE5EB';PALE='#EFF7F7';LIGHT='#F3F6F9'
E=json.loads((ROOT/'maintenance/reader_portal_20261207/effects.json').read_text(encoding='utf-8'));QA={}
def canvas(title,subtitle,size=(15,8.6)):
 f=plt.figure(figsize=size);a=f.add_axes([0,0,1,1]);a.set(xlim=(0,1),ylim=(0,1));a.axis('off')
 a.text(.045,.95,title,fontsize=22,fontweight='bold',color=INK,va='top');a.text(.045,.887,subtitle,fontsize=12,color=MUTED,va='top')
 return f,a
def card(a,x,y,w,h,title,body,color=TEAL,fill=PALE,fs=12):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.012',facecolor=fill,edgecolor=LINE,lw=1))
 a.plot([x+.014,x+.014],[y+.025,y+h-.025],color=color,lw=3,solid_capstyle='round');a.text(x+.03,y+h-.032,title,fontsize=15,color=color,fontweight='bold',va='top');a.text(x+.03,y+h-.105,body,fontsize=fs,color=INK,va='top',linespacing=1.65)
def arrow(a,p,q,color=MUTED):a.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=15,lw=1.5,color=color))
def save(f,name,title):
 f.canvas.draw();ren=f.canvas.get_renderer();out=[]
 for text in f.findobj(matplotlib.text.Text):
  if text.get_visible() and text.get_text():
   b=text.get_window_extent(ren);fb=f.bbox
   if b.x0<fb.x0-2 or b.y0<fb.y0-2 or b.x1>fb.x1+2 or b.y1>fb.y1+2:out.append(text.get_text())
 if out:raise ValueError((name,'text outside canvas',out))
 f.savefig(HERE/(name+'.png'),dpi=170,facecolor='white');svg=HERE/(name+'.svg');f.savefig(svg,facecolor='white',metadata={'Date':None,'Title':title})
 svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n')
 QA[name]={'title':title,'text_within_canvas':True,'size_inches':list(f.get_size_inches())};plt.close(f)
def calendar():
 f,a=canvas('主日历与补日历：两组固定的评价起点','以2020年1月为例；其他月份沿用相同日号。每个日期窗口内按小时连续建立预测起点。')
 x0=.075;w=.87/31;y=.67
 for day in range(1,32):
  c=BLUE if 8<=day<=10 else ORANGE if 15<=day<=17 else '#E9EFF3'
  a.add_patch(Rectangle((x0+(day-1)*w,y),w*.88,.064,facecolor=c,edgecolor='none'))
  if day in (1,8,10,15,17,24,31):a.text(x0+(day-.56)*w,y-.025,str(day)+'日',ha='center',va='top',fontsize=10,color=INK)
 a.text(x0+8.5*w,.785,'主日历：每月8–10日',ha='center',fontsize=13,color=BLUE,fontweight='bold')
 a.text(x0+15.5*w,.785,'补日历：每月15–17日',ha='center',fontsize=13,color=ORANGE,fontweight='bold')
 a.text(.5,.565,'每组36天、864个名义小时；合计72天、1728小时，再按三个固定条件布局分别评价',ha='center',fontsize=12.5,color=INK)
 card(a,.06,.20,.30,.25,'一个预测起点','1月8日08时：读取此时及以前历史\n同时输出当前值与未来1–6小时\n下一小时重新建立一个起点',fs=11.5)
 a.text(.46,.46,'同一起点的七个输出',fontsize=14,color=TEAL,fontweight='bold')
 for h in range(7):
  x=.46+h*.073;a.plot(x,.33,'o',color=TEAL if h==0 else BLUE,ms=9);a.text(x,.385,f'{8+h:02d}:00',ha='center',fontsize=11,color=INK);a.text(x,.275,rf'$h={h}$',ha='center',fontsize=13,color=INK)
  if h<6:arrow(a,(x+.012,.33),(x+.060,.33),BLUE)
 a.text(.46,.20,'当前值',ha='center',color=TEAL,fontsize=11);a.text(.898,.20,'提前六小时（F6）',ha='center',color=BLUE,fontsize=11)
 a.text(.045,.075,'两组日期目前均为开发暴露评价；72个抽样日不代表完整年度。合并RMSE在每个站/布局/种子内部合并平方误差与计数。',fontsize=10,color=MUTED)
 save(f,'calendar','主日历、补日历与预测时效')
def joint():
 f,a=canvas('Joint：把空间关系、历史滞后与预测时效一起读取','输入始终截至预测起点；未来标签用于监督与评价。下图是与实际实现对应的机制示意。',size=(16,9))
 card(a,.055,.235,.235,.57,'允许的观测与查询','条件站历史：\nZWD、气温、气压\n有效掩码、数据年龄\n地理特征、站点身份\n\n查询位置与地形\n当前/未来时效 '+r'$h$',fs=12)
 card(a,.365,.555,.265,.25,'逐站因果Transformer','编码72小时有效状态历史\n保留每个历史时刻的key\n上游依赖约146小时原始数值',fs=11.5)
 card(a,.365,.235,.265,.25,'联合有向时滞读取','方向/距离/高差/海岸/地形\n历史滞后0/1/3/6/12/24小时\n按时效联合评分并逐变量归一',color=BLUE,fill='#EFF4FB',fs=11.2)
 card(a,.71,.235,.24,.57,'点场输出','以I1当前场为参考\n加入历史状态校正\n加入有向时滞新增校正\n\n输出当前与未来六小时\n当前重建推荐I1\n六小时预报采用Joint',color=TEAL,fs=12)
 arrow(a,(.305,.68),(.35,.68));arrow(a,(.497,.54),(.497,.50),BLUE);arrow(a,(.305,.35),(.35,.35),BLUE);arrow(a,(.645,.35),(.695,.35),BLUE)
 a.text(.5,.13,r'$\mu_{\mathrm{Joint}}(q,t,h)=\mu_{\mathrm{I1}}(q,t,0)+\delta_H(q,t,h)+\delta_{\mathrm{dir}}(q,t,h)$',ha='center',fontsize=21,color=INK)
 a.text(.045,.055,'空间、历史key与时效的联合设计是当前对照检验的组合机制；“有向”是学习到的关系，不直接等同已证明的物理平流路径。',fontsize=10.5,color=MUTED)
 save(f,'joint','Joint联合空间历史与时效的模型机制')
def bars(f,pos,title,sub,labels,values,colors,xmax,note):
 ax=f.add_axes(pos);y=np.arange(len(labels));ax.barh(y,values,height=.52,color=colors);ax.invert_yaxis()
 for i,v in enumerate(values):ax.text(v+xmax*.012,i,f'{v:.3f}',ha='left',va='center',fontsize=10,color=INK)
 ax.set(yticks=y,yticklabels=labels,xlim=(0,xmax));ax.tick_params(axis='y',length=0,labelsize=10);ax.tick_params(axis='x',labelsize=9,colors=MUTED);ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color(LINE);ax.set_xlabel(sub,color=MUTED,fontsize=10)
 x,z,w,h=pos;f.text(x-.035,z+h+.035,title,fontsize=15,fontweight='bold',color=INK);f.text(x-.035,z-.085,note,fontsize=10,color=MUTED,va='top',linespacing=1.5)
def experiments():
 f,a=canvas('实验优化对比：先看相同任务，再看同口径对照','数据来自已有结果JSON；各面板的区域、日期、模型底座与指标单独标注，不跨面板排名。',size=(18,13.5))
 bg=E['background_main'];P=E['point'];eu=E['europe_point'];tail=E['tail_on_TF3000']
 bars(f,[.105,.585,.195,.225],'当前场：背景到历史创新','每月8–10日 · 站宏RMSE / mm',['续训背景p14','空间特征组合','GRU背景','历史创新I1'],[bg['p14'],bg['features'],bg['gru'],E['innovation_main']['I1_history']],['#CAD7E0','#AFC5D1','#7499B1',TEAL],11.6,'I1相对GRU主日期低约0.112 mm；\n空间特征组合与单变量贡献分开解释。')
 names=['I1_persistence','H_delta','factorized','joint']
 bars(f,[.425,.585,.195,.225],'六小时：整体能力与模块增量','两组日期合并 · 站宏RMSE / mm',['起点持久性','历史分支','可分离对照','联合Joint'],[P[n]['macro_rmse_mm'][6] for n in names],['#CAD7E0','#AFC5D1','#7499B1',TEAL],18.8,'相对持久性低7.19%；相对同参数\nfactorized低约0.029 mm。')
 names=['old_I1','control','vmf_native','vmf_aligned','vmf_field']
 bars(f,[.76,.585,.195,.225],'欧洲：物理信息与均值融合','2024共同键 · micro RMSE / mm',['原I1','无VMF3头','native背景','aligned背景','VMF3融合'],[eu[n] for n in names],['#CAD7E0','#CAD7E0','#CAD7E0','#7499B1',TEAL],19.2,'较原I1低28.39%；来自新增物理信息\n与均值融合，归档可用时钟待核验。')
 ax=f.add_axes([.105,.155,.195,.225]);spec=[(8,'local_vs_affine'),(15,'local_vs_affine'),(8,'paired_local_vs_paired_affine'),(15,'paired_local_vs_paired_affine')]
 ax.axvline(0,color=MUTED,ls='--',lw=1)
 for i,(day,n) in enumerate(spec):
  r=E['probability_comparisons'][f'day{day}/{n}'];lo,hi=r['delta_ci95'];v=r['delta'];color=ORANGE if i<2 else BLUE;ax.errorbar(v,3-i,xerr=[[v-lo],[hi-v]],fmt='o',capsize=4,color=color,lw=2,ms=6)
 ax.set(yticks=[3,2,1,0],yticklabels=['raw 主日期','raw 补日期','K16 主日期','K16 补日期'],xlim=(-.03,.006),ylim=(-.5,3.5),xticks=[-.03,-.015,0]);ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color(LINE);ax.tick_params(axis='y',length=0,labelsize=10);ax.tick_params(axis='x',labelsize=9,colors=MUTED);ax.set_xlabel(r'F6 fair CRPS配对差 $\Delta$ / mm',fontsize=10,color=MUTED)
 f.text(.07,.415,'概率：Local相对Affine',fontsize=15,fontweight='bold',color=INK);f.text(.07,.070,'点为差值，线为95%共同月份区间；\n只有raw主日期区间完全低于零。',fontsize=10,color=MUTED,va='top',linespacing=1.5)
 bars(f,[.425,.155,.195,.225],'历史重尾：保留强对照','TF3000主日期 · F6 fair CRPS / mm',['冻结Affine','常数Student-t','天气Student-t','天气Gaussian'],[tail[n] for n in ['fixed','T_constant','T_weather','G_weather']],[TEAL,'#CAD7E0','#7499B1','#AFC5D1'],9.0,'天气Student-t较天气Gaussian有小幅收益，\n但未稳定超过冻结Affine；底座不是Joint。')
 eup=E['europe_probability']
 bars(f,[.76,.155,.195,.225],'欧洲概率：共享新均值','提前6小时 · fair CRPS / mm',['天气相关GP','仿射Affine','非线性Local'],[eup[n][1] for n in ['gp','affine','local']],['#AFC5D1','#7499B1',TEAL],11.4,'Local相对GP有小幅收益；\n相对Affine额外差区间跨零。')
 a.text(.045,.022,'美国为2020已暴露抽样日期；欧洲为2024历史回看。新增训练、独立确认和完整连续生成方案的准入状态分别登记。',fontsize=10.5,color=MUTED)
 save(f,'experiments','当前场预报概率与欧洲实验优化对比')
def main():
 calendar();joint();experiments()
 def sha(p):
  with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
 meta={'date':'2026-12-07','purpose':'reader explanations and existing numerical comparisons','effect_source':'maintenance/reader_portal_20261207/effects.json','effect_sha256':sha(ROOT/'maintenance/reader_portal_20261207/effects.json'),'script_sha256':sha(Path(__file__)),'figures':QA,'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.png','.svg')}}
 (HERE/'sources.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({'rendered_figures':list(QA),'math_rendering':'STIX mathtext; vector paths','all_text_within_canvas':True},ensure_ascii=False))
if __name__=='__main__':main()