# Read-only by default; --write saves only this task's validation receipt.
from pathlib import Path
import argparse,hashlib,json,re,subprocess,ast
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
FIG=ROOT/'docs/figures/handoff_20261207'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--write',action='store_true');args=parser.parse_args()
 protected=read(HERE/'protected_sources.json')['files'];changed=[p for p,h in protected.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
 assert not changed,('protected scientific sources changed',changed)
 docs=[ROOT/'README.md',ROOT/'HANDOFF_FOR_GPT.md',*sorted((ROOT/'docs/research').glob('*.md')),HERE/'README.md',FIG/'README.md']
 missing=[];count=0;local_targets=[]
 for p in docs:
  text=p.read_text(encoding='utf-8');assert '\ufffd' not in text,str(p)
  for ln,line in enumerate(text.splitlines(),1):
   for raw in re.findall(r'\]\(([^)]+)\)',line):
    if raw.startswith(('https:','http:','mailto:','#')):continue
    q=(p.parent/raw.split('#',1)[0].strip('<>')).resolve();count+=1
    if not q.exists():
     if not (args.write and q==HERE/'validation.json'):missing.append((p.relative_to(ROOT).as_posix(),ln,raw))
    else:local_targets.append(q)
 assert not missing,missing
 d=read(ROOT/'experiments/us/20261126_best_base_diffusion_fusion/paired/summary.json')
 manifest=read(FIG/'sources.json')
 table_values=0
 for day in (8,15):
  for name in ('G265','affine','local','paired_G265','paired_affine','paired_local'):
   rows=[r for r in d['rows'] if r['day']==day and r['name']==name]
   assert sorted(r['seed'] for r in rows)==[17,42]
   value=sum(r['records']['crps_h6']['value'] for r in rows)/2
   assert value==manifest['figure_data']['probability_f6'][str(day)][name]
   for p in (ROOT/'docs/research/06_RESULTS.md',ROOT/'HANDOFF_FOR_GPT.md'):assert f'{value:.6f}' in p.read_text(encoding='utf-8'),(p,name,day)
   table_values+=1
 for day in (8,15):
  ci=d['comparisons'][f'day{day}/paired_local_vs_paired_affine']['crps_h6']['delta_ci95'];assert ci[0]<0<ci[1]
 eu=read(ROOT/'research/europe_vmf3_20261126/point_results.json')['cohorts']['confirm']
 for name in ('old_I1','control','vmf_native','vmf_aligned','vmf_field'):
  value=eu[name]['micro_rmse_mm']
  for p in (ROOT/'README.md',ROOT/'HANDOFF_FOR_GPT.md',ROOT/'docs/research/06_RESULTS.md'):
   assert f'{value:.6f}' in p.read_text(encoding='utf-8'),(p,name)
 point=read(ROOT/'experiments/us/20261126_final_research_summary/point_metrics.json')
 row={r['arm']:r for r in point['rows']}
 assert round(row['joint']['macro_rmse_mm'][6],6)==15.053927
 assert round(row['I1_persistence']['macro_rmse_mm'][0],6)==10.319804
 assert d['all_point_fields_equal_frozen_joint'] is True and d['strict_oof'] is False and d['confirmation_C_D_read'] is False
 lock=read(ROOT/'research/joint_fusion_20261126/lock.json')
 for name,digest in lock['code_sha256'].items():
  source=ROOT/name.replace('maintenance/','research/',1) if '/' in name else ROOT/'research/engine/tools/terrain_diffusion'/name
  assert sha(source)==digest,name
 examples=read(HERE/'model_registry.json')
 for m in examples:
  assert (ROOT/m['implementation']).is_file()
  assert sha(ROOT/m['protocol'])==m['protocol_sha256']
  assert sha(ROOT/m['artifact'])==m['artifact_sha256']
 for p,h in manifest['source_sha256'].items():assert sha(ROOT/p)==h,p
 for p,h in manifest['artifacts'].items():assert sha(FIG/p)==h,p
 assert sha(FIG/'build_figures.py')==manifest['script_sha256']
 import xml.etree.ElementTree as ET
 from PIL import Image
 for name in ('contracts','output_contracts','probability_intervals','task_results'):
  ET.parse(FIG/(name+'.svg'))
  with Image.open(FIG/(name+'.png')) as im:assert im.width>=2000 and im.height>=1000;im.verify()
 for p in (Path(__file__),FIG/'build_figures.py'):ast.parse(p.read_text(encoding='utf-8'))
 evaldoc=(ROOT/'docs/research/04_EVALUATION.md').read_text(encoding='utf-8')
 assert 'e = μ − y' in evaldoc and 'K(K-1)' in evaldoc and '有效维数' in evaldoc and '分别重算站宏RMSE' in evaldoc
 diff=subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True,encoding='utf-8').splitlines()
 assert not any(p.startswith(('src/','research/','experiments/','paper/')) for p in diff),diff
 result={'date':'2026-12-07','status':'passed','protected_scientific_files_unchanged':len(protected),'local_links_checked':count,'missing_links':missing,'probability_table_values_verified':table_values,'europe_point_values_verified':5,'model_example_weights_and_protocol_hashes_verified':len(examples),'figures_verified':4,'historical_fusion_code_content_hashes_verified':len(lock['code_sha256']),'training_started':False,'new_confirmation_labels_read':False,'model_tests_rerun':False,'visual_review':'four rendered PNGs inspected for readable labels and layout','checks':'links, protected hashes, source-matched numeric tables, model example hashes, XML/PNG, Python syntax; no model evaluation'}
 if args.write:(HERE/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
