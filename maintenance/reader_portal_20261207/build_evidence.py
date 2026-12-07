# Generate core comparisons and a complete source-linked experiment catalogue.
from pathlib import Path
import hashlib,json,collections,re
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
SOURCES={
 'point':'experiments/us/20261126_final_research_summary/point_metrics.json',
 'background':'experiments/us/20261125_p14_continuous_fusion/summary.json',
 'innovation':'experiments/us/20261125_observed_innovation_precision/summary.json',
 'supplement':'experiments/us/20261125_innovation_calendar15/results.json',
 'probability':'experiments/us/20261126_best_base_diffusion_fusion/paired/summary.json',
 'tail':'experiments/us/20261126_weather_scale_tail/paired/summary.json',
 'eu_point':'research/europe_vmf3_20261126/point_results.json',
 'eu_probability':'research/europe_vmf3_20261126/probability_results.json',
 'index':'experiments/index.json'}
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))
def write(p,text):
 q=ROOT/p;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(text.strip()+'\n',encoding='utf-8',newline='\n')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mean(v):return sum(v)/len(v)
def table(head,rows):return '| '+' | '.join(head)+' |\n|'+ '|'.join('---' for _ in head)+'|\n'+'\n'.join('| '+' | '.join(str(x) for x in row)+' |' for row in rows)
def main():
 data={k:read(v) for k,v in SOURCES.items()};point={r['arm']:r for r in data['point']['rows']}
 bg={n:mean([r['metrics']['macro_rmse_mm'] for r in data['background'] if r['kind']==n]) for n in ('frozen','p14','features','mlp','gru','lstm','transformer')}
 innovation={n:mean([r['metrics']['macro_rmse_mm'] for r in data['innovation'] if r['case']==n]) for n in ('I0_current','I1_history','I2_seasonal')}
 supp={n:mean([r['macro_rmse_mm'] for r in data['supplement']['records'] if r['case']==n]) for n in ('reference','I0_current','I1_history','I2_seasonal')}
 prob={str(day):{name:mean([r['records']['crps_h6']['value'] for r in data['probability']['rows'] if r['day']==day and r['name']==name]) for name in ('G265','affine','local','paired_G265','paired_affine','paired_local')} for day in (8,15)}
 eu=data['eu_point']['cohorts']['confirm'];eup={name:data['eu_probability']['models']['vmf_'+name]['fair_crps_mm_by_lead'] for name in ('local','gp','affine')}
 tail={name:mean([r['records']['crps_h6']['value'] for r in data['tail']['rows'] if r['name']==name]) for name in ('fixed','T_constant','T_weather','G_weather')}
 effects={'date':'2026-12-07','background_main':bg,'innovation_main':innovation,'innovation_supplement':supp,'point':point,'point_intervals':data['point']['combined_R_F6_delta_ci95_mm'],'probability':prob,'probability_comparisons':{k:v['crps_h6'] for k,v in data['probability']['comparisons'].items()},'europe_point':{k:v['micro_rmse_mm'] for k,v in eu.items()},'europe_probability':eup,'tail_on_TF3000':tail,'sources':{k:{'path':v,'sha256':sha(ROOT/v)} for k,v in SOURCES.items()}}
 write('maintenance/reader_portal_20261207/effects.json',json.dumps(effects,ensure_ascii=False,indent=2))
 sections=['''# 实验对照：改了什么，效果如何

[返回首页](../../README.md) · [术语与日历导读](11_RESEARCH_GUIDE.md) · [评价指标](04_EVALUATION.md) · [最新进展](12_STATUS.md) · [全部147条登记目录](13_EXPERIMENT_CATALOG.md)

本页按数据合同、当前场、未来预报、概率场、欧洲区域复现和探索六类实验组织。每组先交代问题与对照，再给效果和结论。数值来自原始JSON，不把不同数据、任务、底座或指标混成一张排名。

**读表约定：** 美国主日期为2020每月8–10日，补充日期为15–17日；点表用站宏RMSE，概率表用fair CRPS，均以mm表示且越小越好。主/补日期各36天，共72天；两者均开发暴露。欧洲点表为2024共同键的双种子预测集成micro RMSE。差值均为候选减对照，负值表示候选误差更低。

![分任务实验优化对比](../figures/reader_portal_20261207/experiments.png)

## E1 数据与评价合同

**目的：** 先确定哪些输入、哪些站点与日期属于同一个可比实验。当前美国410训练/137登记开发已执行，实际135站有当前与六小时标签，138确认隔离；三种条件布局与两个训练种子分别报告。连续自由生成新方案的完整P0另行验收。

**产物：** [连续数据合同](../../experiments/us/20261125_temporal_continuous_data/contract.json)、[数据角色与沿革](02_DATA_AND_TASKS.md)、[指标与聚合定义](04_EVALUATION.md)。本组是合同核验，不给出一个可与RMSE混排的精度分数。

## E2 当前场：怎样提高同一时刻隐藏位置的精度

### E2.1 背景场的续训、空间特征与时间模块

**问题与修改：** 从冻结背景出发，区分继续训练本身、新空间特征和额外时间编码带来的变化。所有神经候选使用连续2016–2019训练、3000步预算；frozen是零步冻结参考。以下仅每月8–10日当前场，不能当作两日历合并结果。
''']
 names={'frozen':'冻结原背景','p14':'继续训练p14','features':'加入空间特征组合','mlp':'加入MLP时间读出','gru':'加入GRU历史编码','lstm':'加入LSTM历史编码','transformer':'加入Transformer历史编码'}
 sections.append(table(['方案','主日期站宏RMSE','相对续训p14差值'],[(names[n],f'{v:.6f}','—' if n=='frozen' else f'{v-bg["p14"]:+.6f}') for n,v in bg.items()]))
 sections.append('''**解释：** 此阶段GRU为后续参考背景；空间特征是海岸、高差、坡度/粗糙度与边消息的组合，不能将全部收益归给某一个变量。上表是描述性均值，配对区间、分层和曲线见[原报告](../../experiments/us/20261125_p14_continuous_fusion/REPORT.md)、[summary](../../experiments/us/20261125_p14_continuous_fusion/summary.json)。

### E2.2 观测创新：当前创新、历史创新、季节项

**问题与修改：** 用可见站“观测减背景”的创新校正隐藏位置。I0只用当前创新，I1加入历史滞后，I2再加入季节交互。系数由训练池拟合，补充日期使用原系数、没有新增拟合。''')
 sections.append(table(['方案','每月8–10日','每月15–17日'],[['GRU参考背景',f'{bg["gru"]:.6f}',f'{supp["reference"]:.6f}']]+[[n,f'{innovation[n]:.6f}',f'{supp[n]:.6f}'] for n in innovation]))
 sections.append('''**效果与选择：** I1从主日期9.929151降至9.817064，补充日期10.869282降至10.740343；两日历合并为10.319804。I2主日期略低、补充日期略高，历史合并值与I1近乎相同，继续保留已冻结的I1选择。I0的小时增量代价说明当前误差下降与时间变化质量需要分别评价。

**证据：** [主日期同队列报告](../../experiments/us/20261125_warm_joint_precision/combined_precision/REPORT.md)、[补充日期报告](../../experiments/us/20261125_innovation_calendar15/REPORT.md)、[I1来源](../../experiments/us/20261125_observed_innovation_precision/summary.json)。

### E2.3 Joint的当前输出能否替代I1

**问题：** Joint同时输出当前与未来，但预报收益不自动等于当前场收益。与I1在相同两组日期、种子、布局与人口上比较。''')
 sections.append(table(['方案','每月8–10日','每月15–17日','合并'],[[label,f'{point[n]["main_R_F6"][0]:.6f}',f'{point[n]["supplement_R_F6"][0]:.6f}',f'{point[n]["macro_rmse_mm"][0]:.6f}'] for n,label in [('I1_persistence','历史创新I1'),('joint','Joint当前输出')]]))
 sections.append('''**判定：** Joint−I1合并+0.007210，95%共同月份区间[−0.040866,+0.057260]跨零，当前场保留I1。这里没有通过六小时成绩替换当前场结论。

## E3 六小时预报：整体能力与有向模块增量

### E3.1 起点持久性与历史预报

**问题：** 未来ZWD是否比“沿用当前值”预测得更好？持久性把I1起点值用于全部未来时效；H_delta保留历史状态和未来增量分支。

### E3.2–E3.3 Joint v2与可分离对照

**修改：** Joint联合读取历史key，并让地理、滞后和预测时效进入非可分离边评分；factorized把地理/时间关系分开评分并使用历史终态key。两者同参数、同起点、同预算，因此比较的是这两项设计的组合。''')
 sections.append(table(['六小时点预测','每月8–10日','每月15–17日','合并'],[[label,f'{point[n]["main_R_F6"][1]:.6f}',f'{point[n]["supplement_R_F6"][1]:.6f}',f'{point[n]["macro_rmse_mm"][6]:.6f}'] for n,label in [('I1_persistence','I1起点持久性'),('H_delta','历史分支H_delta'),('factorized','可分离对照factorized'),('joint','联合预报Joint v2')]]))
 sections.append('''| Joint相对的对照 | 合并F6差值/mm | 95%月份区间/mm | 对应解释 |
|---|---:|---|---|
| 起点持久性 | −1.166017 | [−1.379490,−0.921286] | 整体预报能力，改善7.19% |
| H_delta | −0.125856 | [−0.166287,−0.084262] | 加入有向时滞路径的增量 |
| factorized | −0.028948 | [−0.042988,−0.015651] | 联合历史读取与非可分离评分的组合增量 |

**判定：** Joint用于六小时预报；最后一行的小幅稳定增量不能扩展为所有任务都由Joint领先。逐时效轨迹、尾部与来源见[主日期报告](../../experiments/us/20261126_directed_lag_v2/paired_calendar8/REPORT.md)、[补充日期报告](../../experiments/us/20261126_directed_lag_v2/paired_calendar15/REPORT.md)、[逐站尾部](../../experiments/us/20261126_directed_lag_v2/station_tail_audit/REPORT.md)。

## E4 概率场：强高斯基线、仿射和非线性传输

### E4.1–E4.3 冻结Joint上的匹配概率重训

**问题：** 点预测固定后，非线性残差生成能否在相同条件下改善概率评分？Gaussian位置/尺度、天气相关GP、Affine和Local均在当前Joint残差上匹配拟合，采用两个固定训练种子、原始32成员（raw K32）。G265是当前融合链中的强基线，早期TF3000同名实验不能替换这一表。''')
 sections.append(table(['概率分支','每月8–10日F6 CRPS','每月15–17日F6 CRPS'],[[name,f'{prob["8"][name]:.6f}',f'{prob["15"][name]:.6f}'] for name in ('G265','affine','local')]))
 sections.append('''**效果：** Local相对G265的F6 fair CRPS改善0.2304%/0.2429%；相对Affine改善0.2011%/0.0607%。Local−Affine主日期区间[−0.026485,−0.005474]低于零，补充日期[−0.011222,+0.000898]跨零。Local内部增量CRPS相对Affine反而增加0.664%/0.722%，因此保留按指标选择的结论。

### E4.4 严格保持Joint总体均值的K16后处理

**修改：** 将32个原始独立场按不重叠双场差分配成16成员，解析保持Joint总体均值和原场协方差，同时对称化分布。全部分支使用同一变换。''')
 sections.append(table(['均值保持分支','每月8–10日F6 CRPS','每月15–17日F6 CRPS'],[[name.removeprefix('paired_'),f'{prob["8"][name]:.6f}',f'{prob["15"][name]:.6f}'] for name in ('paired_G265','paired_affine','paired_local')]))
 sections.append('''**判定：** Local−Affine差值为−0.004540/−0.003686，两个区间均跨零。该结果属于冻结模型后的差分后处理；固定概率中心后重新训练仍是下一轮独立实验。

![raw与均值保持版的配对区间](../figures/handoff_20261207/probability_intervals.png)

**证据：** [当前Joint融合raw/K16报告](../../experiments/us/20261126_best_base_diffusion_fusion/paired/REPORT.md)、[summary与全部分层](../../experiments/us/20261126_best_base_diffusion_fusion/paired/summary.json)、[覆盖与重点站](../../experiments/us/20261126_best_base_diffusion_fusion/paired/DIAGNOSTICS.md)。较早[独立配对诊断](../../experiments/us/20261126_independent_pair_centering/paired/REPORT.md)属于历史TF3000底座，单独追溯。

### E4.5 重尾：匹配协方差后是否还有收益

**问题与对照：** 在原TF3000概率底座上比较冻结Affine、常数Student-t、天气Student-t和天气Gaussian；Student-t允许更重尾部。此表不是当前Joint概率成绩。''')
 sections.append(table(['TF3000分支','主日期F6 fair CRPS/mm'],[[label,f'{tail[n]:.6f}'] for n,label in [('fixed','冻结Affine'),('T_constant','常数Student-t'),('T_weather','天气Student-t'),('G_weather','天气Gaussian')]]))
 sections.append('''**判定：** 天气Student-t较天气Gaussian低约0.011290 mm，但较冻结Affine高约0.020500 mm，时间增量及部分事件评分未形成稳定额外收益。[完整配对报告](../../experiments/us/20261126_weather_scale_tail/paired/REPORT.md)。

### E4.6 频域：表示压缩与概率增益分别判断

**修改：** 采用图傅里叶变换（GFT）和离散余弦变换（DCT）表示空间/时间分量；完整变换、截断重构与频率token预测分别检验。

**结果：** 完整GFT×DCT最大逆变换误差约0.000107 mm；16/32/64图频重构RMSE为8.598/7.608/6.232 mm，说明截断会丢失信息。C64频率token较近同容量joint扩散的F6 CRPS改善约1.53%–1.96%，超过强Gaussian的额外收益不稳定。这一“joint扩散”是历史概率实验名，不等于当前确定性Joint v2；DCT作用于白化残差变量，不直接代表物理ZWD频谱。

**证据：** [联合谱试点](../../experiments/us/20261125_joint_spectral_pilot_v2/REPORT.md)、[频率token对照](../../experiments/us/20261126_native_weather_probability/paired_spectral/REPORT.md)。

## E5 欧洲：独立训练的区域复现与物理背景融合

### E5.1–E5.2 对齐与融合的作用

**合同：** 架构在273个欧洲训练站上独立拟合，2023独立开发站址选模，2024年度回看；主表59站、63,494共同键，先等权集成两个种子的预测再算micro RMSE。

**对照：** 原I1；同结构但不给VMF3；直接native背景；进行高程与干湿口径对齐的aligned背景；最终VMF3融合。''')
 sections.append(table(['当前场方案','micro RMSE/mm','相对原I1差值/mm'],[[label,f'{eu[n]["micro_rmse_mm"]:.6f}',f'{eu[n]["micro_rmse_mm"]-eu["old_I1"]["micro_rmse_mm"]:+.6f}'] for n,label in [('old_I1','原I1'),('control','同结构无VMF3'),('vmf_native','VMF3 native'),('vmf_aligned','VMF3 aligned'),('vmf_field','VMF3融合')]]))
 sections.append('''**判定：** 融合较原I1降低28.39%，较aligned再降低9.95%；这些是新增物理信息及均值融合收益。VMF3归档有效时刻已映射，逐文件发布时间还未核验，因此维持历史回看表述。

### E5.3 欧洲匹配概率分支

**问题：** 共享新VMF3均值与相同条件的GP、Affine和Local，是否显示非线性额外收益？每模型K32，两种子评分平均；欧洲每一步为六小时。''')
 sections.append(table(['时效','Local CRPS','GP CRPS','Affine CRPS'],[[label,f'{eup["local"][i]:.6f}',f'{eup["gp"][i]:.6f}',f'{eup["affine"][i]:.6f}'] for i,label in [(0,'当前'),(1,'+6小时'),(6,'+36小时')]]))
 delta=eup['local'][1]-eup['affine'][1]
 sections.append(f'**判定：** +6小时Local−Affine为{delta:+.6f} mm，原月份区间约[−0.022641,+0.022378]跨零；当前时效Affine更低。表格从JSON统一保留六位小数，较原报告五位展示的补零数有末位差异，属于显示精度修正，不是新实验。')
 sections.append('''**证据：** [欧洲独立训练报告](../../research/europe_transfer_20261126/REPORT.md)、[VMF3完整报告](../../research/europe_vmf3_20261126/REPORT.md)、[精确概率JSON](../../research/europe_vmf3_20261126/probability_results.json)。

## E6 探索结论与下一轮门槛

| 已有比较 | 当前判断 | 下一项可检验工作 |
|---|---|---|
| Joint当前输出对I1 | 合并差值区间跨零，保留I1 | 若研究当前重建，单列同口径配对，不借用F6优势 |
| Local对Affine | raw仅主日期区间低于零，K16两组均跨零 | 严格折外残差、固定中心重拟合与预登记主要终点 |
| 重尾/频域 | 存在局部评分收益，尚无稳定综合优势 | 保留强Gaussian/Affine与事件、增量对照 |
| 连续自由生成方案 | 完整P0尚未验收，已有开发底座可复用 | 按[验收清单](10_EXECUTION_AND_P0.md)冻结访问层、历史缓存、掩码与评价人口 |

当前进行位置及问题状态见[12_STATUS](12_STATUS.md)。本次页面重排没有启动新训练，也没有读取新的确认标签。

<details>
<summary>旧E0–E12到当前实验族的映射</summary>

| 旧编号 | 当前编号 | 主题 |
|---|---|---|
| E0 | E1 | 合同 |
| E1/E2 | E2.1/E2.2 | 背景/I1 |
| E3/E4 | E3.1/E3.2 | 时序骨干/Joint v2 |
| E5/E6 | E4.1/E4.2–E4.3 | G265/Affine/Local |
| E7/E8 | E4.5/E4.6 | 重尾/频域 |
| E9/E10 | E5.1–E5.2/E5.3 | 欧洲均值/概率 |
| E11/E12 | E6.1/E6.2 | 探索/完整新方案 |

旧路径和科学锁保留原编号；新文档用当前编号导航。

</details>

## 来源与更新

本页数值表由[build_evidence.py](../../maintenance/reader_portal_20261207/build_evidence.py)从原JSON提取，机器快照和源哈希见[effects.json](../../maintenance/reader_portal_20261207/effects.json)。更新新的实验时先写独立报告/合同，再更新本页与[结果总表](06_RESULTS.md)，不回写旧锁。
''')
 write('docs/research/05_EXPERIMENTS.md','\n\n'.join(sections))
 # Catalogue titles are read from actual Markdown, avoiding mojibake copied in the old index.
 idx=data['index'];entries=[]
 for old in idx['experiments']:
  root=ROOT/old['original_path'];sources=[a for a in old['source_artifacts'] if (ROOT/a['path']).exists()]
  reports=[ROOT/a['path'] for a in sources if a.get('kind')=='report']
  for name in ('REPORT.md','RESULTS.md','RESEARCH.md','REVIEW.md','README.md'):
   p=root/name
   if p.is_file() and p not in reports:reports.append(p)
  reports.sort(key=lambda p:(p.parent!=root,p.name!='REPORT.md',len(p.parts)))
  report=next((p for p in reports if p.name!='README.md'),reports[0] if reports else None)
  title=old['id']
  if report:
   txt=report.read_text(encoding='utf-8-sig');heading=next((line.lstrip('# ').strip() for line in txt.splitlines() if line.startswith('# ')),None)
   if heading and '\ufffd' not in heading:title=heading
  metadata=[ROOT/a['path'] for a in sources if a.get('kind') in ('metadata','protocol')]
  preferred=next((root/name for name in ('summary.json','results.json','metrics.json','status.json','protocol.json') if (root/name).is_file()),metadata[0] if metadata else None)
  state={'reported_states':'有子运行状态声明','reported_prose':'有原报告状态声明','no_evidence':'旧扫描未定位状态声明'}[old['status']]
  entries.append(dict(id=old['id'],origin=old['origin'],path=old['original_path'],title=title,source_status=old['status'],status_description=state,report=report.relative_to(ROOT).as_posix() if report else None,metadata=preferred.relative_to(ROOT).as_posix() if preferred else None,scope='source-linked historical record; not a common benchmark'))
 assert len(entries)==147 and len({e['id'] for e in entries})==147
 assert len([p for p in (ROOT/'experiments/us').iterdir() if p.is_dir()])==137
 counts=collections.Counter(e['id'][:8] if re.match(r'^\d{8}',e['id']) else 'research' for e in entries)
 lines=['# 全部实验登记目录','[返回首页](../../README.md) · [核心实验效果与优化](05_EXPERIMENTS.md) · [最新进展与问题](12_STATUS.md)',
 '本页覆盖旧机器索引中的全部147个登记条目：137个美国实验目录、2个欧洲研究条目、8个研究协调/审阅条目。147个legacy目录是历史导航副本，不再计为147次新实验；一个目录内部可以有多个种子、候选、日期或诊断。',
 '每项保留独立的结果报告和指标/合同入口。历史实验的数据人口、信息条件与评分不同，改善幅度在各自原报告中解释；进入当前论文主线的对照已整理到[核心实验页](05_EXPERIMENTS.md)。状态栏只转述旧索引定位到的声明，不根据目录名或文件存在推断“训练完成”。',
 '旧索引有82条定位到子运行状态、13条定位到报告声明、52条未在原扫描范围定位状态。后者表示证据定位缺口，不表示实验从未运行；深层运行与后来补充的证据仍需打开原报告。']
 for key in sorted(counts):
  group=[e for e in entries if (e['id'][:8] if re.match(r'^\d{8}',e['id']) else 'research')==key]
  lines.extend([f'## {key if key!="research" else "研究协调、区域与审阅条目"} · {len(group)}项','| 登记ID / 内容 | 结果报告 | 指标或合同 | 状态证据 |','|---|---|---|---|'])
  for e in group:
   title=e['title'].replace('|',' / ')
   label=f'`{e["id"]}`<br>{title}'
   report=f'[阅读报告](../../{e["report"]})' if e['report'] else f'[原目录](../../{e["path"]})'
   meta=f'[原始JSON](../../{e["metadata"]})' if e['metadata'] else '本扫描未定位'
   lines.append(f'| {label} | {report} | {meta} | {e["status_description"]} |')
 lines.extend(['## 目录维护','原[旧索引](../../experiments/index.json)与[历史导航](../../experiments/LEGACY_INDEX.md)保持原文。本页只生成导航和证据入口，不更改任何科学锁、原始指标或状态声明。机器可读版本见[catalog.json](../../maintenance/reader_portal_20261207/catalog.json)。'])
 write('docs/research/13_EXPERIMENT_CATALOG.md',re.sub(r'(?<=\|)\n\n(?=\|)','\n','\n\n'.join(lines)))
 write('maintenance/reader_portal_20261207/catalog.json',json.dumps({'date':'2026-12-07','count':len(entries),'origin_counts':dict(collections.Counter(e['origin'] for e in entries)),'status_source_counts':dict(collections.Counter(e['source_status'] for e in entries)),'source_sha256':sha(ROOT/SOURCES['index']),'entries':entries},ensure_ascii=False,indent=2))
 print(json.dumps({'core_comparison_page':'written','catalog_entries':len(entries),'source_files':len(SOURCES)},ensure_ascii=False))
if __name__=='__main__':main()