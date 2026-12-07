# Rebuild explanatory research figures from existing evidence; no model imports.
from pathlib import Path
import hashlib,json,os
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'maintenance/handoff_20261207/cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib import font_manager
import numpy as np
FONT=font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
plt.rcParams.update({'font.family':FONT,'axes.unicode_minus':False,'svg.fonttype':'path','font.size':12,'mathtext.fontset':'stix','figure.facecolor':'white','axes.facecolor':'white'})
INK='#16324A';MUTED='#586C7C';TEAL='#007F86';BLUE='#2665A8';ORANGE='#B65C24';LINE='#DCE5EB';PALE='#EEF6F7';LIGHT='#F3F6F8'
SOURCES=['experiments/us/20261126_best_base_diffusion_fusion/paired/summary.json','experiments/us/20261126_final_research_summary/point_metrics.json','experiments/us/20261125_temporal_continuous_data/contract.json','research/europe_vmf3_20261126/point_results.json','research/joint_fusion_20261126/lock.json','docs/superpowers/specs/2026-11-23-terrain-temporal-diffusion-v2.md','docs/superpowers/specs/assets/20261123_diffusion_v2/station_assignment_proposal.csv']
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))
D=read(SOURCES[0]);P=read(SOURCES[1]);EU=read(SOURCES[3])['cohorts']['confirm']
def value(day,name):return float(np.mean([r['records']['crps_h6']['value'] for r in D['rows'] if r['day']==day and r['name']==name]))
def canvas(title,subtitle,size=(15,8.4)):
 f=plt.figure(figsize=size);a=f.add_axes([0,0,1,1]);a.set(xlim=(0,1),ylim=(0,1));a.axis('off')
 a.text(.045,.945,title,fontsize=23,fontweight='bold',color=INK,va='top')
 a.text(.045,.882,subtitle,fontsize=12,color=MUTED,va='top')
 return f,a
def card(a,x,y,w,h,title,body,color=TEAL,fill=PALE,body_size=12):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.014',facecolor=fill,edgecolor=LINE,lw=1))
 a.plot([x+.016,x+.016],[y+.03,y+h-.03],color=color,lw=3,solid_capstyle='round')
 a.text(x+.032,y+h-.035,title,fontsize=15,fontweight='bold',color=color,va='top')
 a.text(x+.032,y+h-.103,body,fontsize=body_size,color=INK,va='top',linespacing=1.65)
def arrow(a,p,q,color=MUTED,style='-'):
 a.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=14,lw=1.5,color=color,linestyle=style,connectionstyle='arc3'))
QA={}
def save(f,name):
 f.canvas.draw();ren=f.canvas.get_renderer();fb=f.bbox
 outside=[]
 for t in f.findobj(matplotlib.text.Text):
  if t.get_visible() and t.get_text():
   b=t.get_window_extent(ren)
   if b.x0<fb.x0-2 or b.y0<fb.y0-2 or b.x1>fb.x1+2 or b.y1>fb.y1+2:outside.append(t.get_text())
 if outside:raise ValueError('Text outside figure '+name+repr(outside))
 QA[name]={'text_within_canvas':True,'figure_inches':list(f.get_size_inches())}
 f.savefig(HERE/(name+'.png'),dpi=170,facecolor='white')
 f.savefig(HERE/(name+'.svg'),metadata={'Date':None},facecolor='white')
 # Matplotlib emits trailing spaces in multi-line SVG path attributes.
 # Normalize XML whitespace without changing vector geometry.
 svg=HERE/(name+'.svg')
 svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n')
 plt.close(f)

def contracts():
 f,a=canvas('同一组站点，区分三种合同状态','几何角色清单已被后续开发合同使用；连续生成完整方案仍按P0单独验收。')
 card(a,.055,.50,.265,.29,'历史ABCD合同','A174 / B511 / C110 / D110\n旧数据包与科学锁保持原身份\n按原信息条件复现',color=MUTED,fill=LIGHT)
 card(a,.37,.50,.265,.29,'11月23日角色清单','训练410  /  开发137  /  确认138\n物理组 + 100 km空间块\n先完成几何与角色分配',color=BLUE,fill='#F0F5FC',body_size=11.5)
 card(a,.685,.50,.265,.29,'11月25日开发合同','410 / 137已实际用于开发\nZWD / T / P独立记录质控\n当前场、预报及概率已有结果',body_size=11.5)
 arrow(a,(.33,.645),(.355,.645));arrow(a,(.645,.645),(.67,.645))
 a.text(.5,.428,'当前与F6：137个注册开发查询，实际135站有标签；138确认保持隔离',ha='center',color=INK,fontsize=13,fontweight='bold')
 card(a,.055,.15,.425,.20,'已有底座，可继续复用','连续小时数据、允许变量记录QC、模型与配对结果\n已有合同按原版本保留，结果来源可追溯',body_size=11.5)
 card(a,.525,.15,.425,.20,'完整新方案，待P0验收','历史站网谱系、因果历史缓存、固定掩码与访问隔离\n提交统一验收回执，再进入连续生成实验',color=MUTED,fill=LIGHT,body_size=11.5)
 a.text(.045,.055,'记录级质控与站网入队谱系分别登记  ·  状态依据既有合同/报告  ·  2026-12-07文档澄清',color=MUTED,fontsize=10)
 save(f,'contracts')

def outputs():
 f,a=canvas('点输出、分布中心、集合均值分开读','raw K32与Joint均值保持K16是两种预测分布；两者都保留独立的确定性点输出。')
 card(a,.06,.60,.26,.20,'冻结Joint v2点场',r'保存确定性预测 $\mu_{\mathrm{joint}}$'+'\n'+r'构造训练残差 $r=y-\mu_{\mathrm{joint}}$',color=TEAL,body_size=11.5)
 card(a,.405,.60,.54,.20,'匹配残差的概率重训','训练期偏差/尺度 + S175位置/尺度 + 天气GP + Affine / Local\n'+r'raw输出 $Z=\mu_{\mathrm{joint}}+b+s[m(c)+\sigma(c)\,T(\eta)]$',color=ORANGE,fill='#FCF4ED',body_size=12)
 arrow(a,(.332,.70),(.392,.70))
 card(a,.06,.19,.26,.29,'独立点输出',r'$\mu_{\mathrm{joint}}$保持原值'+'\nF6站宏RMSE / mm\n'+f'{next(r for r in P["rows"] if r["arm"]=="joint")["main_R_F6"][1]:.6f}  /  {next(r for r in P["rows"] if r["arm"]=="joint")["supplement_R_F6"][1]:.6f}',color=TEAL,body_size=12)
 card(a,.375,.19,.26,.29,'raw K32分布','概率总体中心可变化\nF6 fair CRPS / mm\n'+f'{value(8,"local"):.6f}  /  {value(15,"local"):.6f}',color=ORANGE,fill='#FCF4ED',body_size=12)
 card(a,.69,.19,.26,.29,'Joint均值保持K16',r'$\mathbb{E}[Z_{\mathrm{pair}}\mid c]=\mu_{\mathrm{joint}}$'+'\nF6 fair CRPS / mm\n'+f'{value(8,"paired_local"):.6f}  /  {value(15,"paired_local"):.6f}',color=BLUE,fill='#F0F5FC',body_size=12)
 arrow(a,(.19,.585),(.19,.495),TEAL);arrow(a,(.505,.585),(.505,.495),ORANGE);arrow(a,(.822,.585),(.822,.495),BLUE)
 a.text(.82,.545,r'$Z_{\mathrm{pair}}=\mu_{\mathrm{joint}}+\frac{Z-Z^\prime}{\sqrt{2}}$',ha='center',fontsize=11,color=BLUE,bbox={'facecolor':'white','edgecolor':'none','pad':3})
 a.text(.5,.115,'K16用不重叠独立成员配对：保持总体均值与协方差，分布被对称化；有限集合均值仍有采样误差。',ha='center',fontsize=12,color=INK)
 a.text(.045,.045,'主日历 / 补日历  ·  CRPS为Local双种子平均  ·  点场RMSE与CRPS分别评价  ·  来源：当前Joint融合summary',fontsize=10,color=MUTED)
 save(f,'output_contracts')

def intervals():
 f,a=canvas('额外概率收益：raw与均值保持版本分别判断','美国F6：Local − Affine的fair CRPS配对差 / mm；点越靠左，Local评分越低。')
 ax=f.add_axes([.19,.23,.46,.52]);ys=[3,2,1,0]
 ax.axvspan(-.03,0,color='#F3F8F8',zorder=0);ax.axvline(0,color=MUTED,lw=1.1,ls='--')
 specs=[(8,'local_vs_affine','raw K32 · 主日历',ORANGE),(15,'local_vs_affine','raw K32 · 补日历',ORANGE),(8,'paired_local_vs_paired_affine','均值保持 K16 · 主日历',BLUE),(15,'paired_local_vs_paired_affine','均值保持 K16 · 补日历',BLUE)]
 for y,(day,key,label,c) in zip(ys,specs):
  rec=D['comparisons'][f'day{day}/{key}']['crps_h6'];v=rec['delta'];lo,hi=rec['delta_ci95']
  ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',color=c,ecolor=c,ms=9,lw=2.5,capsize=5)
  a.text(.70,.23+.52*(y+.55)/4.1,f'{v:+.6f}  [{lo:+.6f}, {hi:+.6f}]',fontsize=11,color=INK,va='center',fontfamily='DejaVu Sans')
 ax.set(yticks=ys,yticklabels=[s[2] for s in specs],xlim=(-.03,.006),ylim=(-.55,3.55),xticks=[-.03,-.02,-.01,0])
 ax.tick_params(axis='y',length=0,pad=14,labelsize=11);ax.tick_params(axis='x',colors=MUTED);ax.spines[['top','left','right']].set_visible(False);ax.spines['bottom'].set_color(LINE)
 ax.set_xlabel(r'配对差 $\Delta\,\mathrm{fair\ CRPS}$ / mm',labelpad=12,color=MUTED);ax.axhline(1.5,color=LINE,lw=1)
 a.text(.70,.79,'估计值  [95%月份区间]',fontsize=12,fontweight='bold',color=INK)
 a.text(.70,.12,'raw主日历区间低于零；\n其余三项区间均跨零。',fontsize=12,color=INK,linespacing=1.6)
 a.text(.045,.065,'同月配对bootstrap，两个固定训练种子；2020两组日期已开发暴露，未经多重比较校正。',color=MUTED,fontsize=10.5)
 a.text(.045,.027,'来源：experiments/us/20261126_best_base_diffusion_fusion/paired/summary.json；本图只重绘已有结果。',color=MUTED,fontsize=10)
 save(f,'probability_intervals')

def task_results():
 f,a=canvas('现有成果按任务读：当前场、六小时预报、欧洲物理融合','三栏各用自己的评价人口与指标；横向并列展示，不形成跨区域或跨任务排名。',size=(16,8.8))
 rows={r['arm']:r for r in P['rows']}
 panels=[(.09,.34,.21,.39,'美国当前场','两日历合并 · 站宏RMSE', ['I1','Joint当前'],[rows['I1_persistence']['macro_rmse_mm'][0],rows['joint']['macro_rmse_mm'][0]],[TEAL,'#CAD6E0'],11.9),(.42,.34,.21,.39,'美国六小时预报','两日历合并 · 站宏RMSE',['I1持久性','H_delta','factorized','Joint v2'],[rows[n]['macro_rmse_mm'][6] for n in ['I1_persistence','H_delta','factorized','joint']],['#CAD6E0','#A9BDC9','#7296AF',TEAL],18.5),(.75,.34,.21,.39,'欧洲当前场','2024共同键 · micro RMSE',['原I1','无VMF3校正','VMF3 native','VMF3 aligned','VMF3融合'],[EU[n]['micro_rmse_mm'] for n in ['old_I1','control','vmf_native','vmf_aligned','vmf_field']],['#CAD6E0','#CAD6E0','#CAD6E0','#7296AF',TEAL],19)]
 for x,y,w,h,title,sub,labels,vals,colors,xmax in panels:
  ax=f.add_axes([x,y,w,h]);yy=np.arange(len(labels));ax.barh(yy,vals,color=colors,height=.52);ax.invert_yaxis()
  for k,v in enumerate(vals):ax.text(v+.12,k,f'{v:.3f}',va='center',color=INK,fontsize=10)
  ax.set(yticks=yy,yticklabels=labels,xlim=(0,xmax));ax.tick_params(axis='y',length=0,labelsize=10);ax.tick_params(axis='x',colors=MUTED,labelsize=9);ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color(LINE);ax.set_xlabel('RMSE / mm',color=MUTED,fontsize=10)
  a.text(x-.035,.80,title,color=INK,fontsize=17,fontweight='bold');a.text(x-.035,.755,sub,color=MUTED,fontsize=10.5)
 notes=[(.055,'保留I1','Joint − I1为+0.007210 mm\n95%区间跨零，当前场选择保持I1。'),(.385,'F6较持久性降低7.19%','有向模块增量另看配对对照：\n相对H_delta −0.126；factorized −0.029 mm。'),(.715,'融合较原I1降低28.39%','收益来自新增VMF3物理信息与均值融合；\n欧洲模型独立训练，2024为历史回看。')]
 for x,title,body in notes:card(a,x,.10,.265,.17,title,body,body_size=10.3)
 a.text(.045,.04,'美国：2020已暴露抽样日历，135有效开发站；欧洲：59站、63,494共同站–UTC键，双种子预测集成。',fontsize=10.5,color=MUTED)
 save(f,'task_results')

def main():
 contracts();outputs();intervals();task_results()
 def sha(p):
  with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
 manifest={'date':'2026-12-07','purpose':'redraw existing evidence; no fitting or model evaluation','source_sha256':{p:sha(ROOT/p) for p in SOURCES},'figures':QA,'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.png','.svg')},'script_sha256':sha(Path(__file__)),'figure_data':{'probability_f6':{str(day):{n:value(day,n) for n in ('G265','affine','local','paired_G265','paired_affine','paired_local')} for day in (8,15)}}}
 (HERE/'sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'figures':list(QA),'sources':len(SOURCES),'all_text_within_canvas':True},ensure_ascii=False))
if __name__=='__main__':main()
