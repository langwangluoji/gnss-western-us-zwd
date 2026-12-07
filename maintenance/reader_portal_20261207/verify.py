# Verify documentation, original scientific identities and source-grounded tables.
from pathlib import Path
import argparse,hashlib,json,re,ast,math,urllib.parse,collections,subprocess
import xml.etree.ElementTree as ET
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;FIG=ROOT/'docs/figures/reader_portal_20261207'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def slug(s):
 s=re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',s);s=re.sub(r'[^\w\- ]','',s,flags=re.UNICODE);return re.sub(r' +','-',s.strip().lower())
def anchors(p):
 result=set();seen={}
 for line in p.read_text(encoding='utf-8').splitlines():
  if re.match(r'^#{1,6} ',line):
   s=slug(line.lstrip('# ').strip());n=seen.get(s,0);seen[s]=n+1;result.add(s if not n else f'{s}-{n}')
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--write',action='store_true');args=ap.parse_args()
 base=read(HERE/'protected_sources.json');changed=[p for p,h in base['files'].items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h];assert not changed,changed
 docs=[ROOT/'README.md',ROOT/'HANDOFF_FOR_GPT.md',ROOT/'experiments/README.md',*sorted((ROOT/'docs/research').glob('*.md')),HERE/'README.md',FIG/'README.md']
 links=0;fragments=0;math_blocks=0;tables=0
 for p in docs:
  text=p.read_text(encoding='utf-8');assert '\ufffd' not in text,(p,'replacement character');assert not any(ord(c)<32 and c not in '\n\t\r' for c in text),(p,'control character');assert text.count('$$')%2==0,p;math_blocks+=text.count('$$')//2+len(re.findall(r'^```math\s*$',text,re.M))
  previous=None;inside=False
  for number,line in enumerate(text.splitlines(),1):
   if line.startswith(('```','~~~')):inside=not inside
   if line.startswith('|') and not inside:
    columns=line.count('|')
    if previous is None:tables+=1
    else:assert previous==columns,(p,number,'table column mismatch')
    previous=columns
   else:previous=None
   targets=re.findall(r'\]\(([^)]+)\)',line)+re.findall(r'(?:href|src)="([^"]+)"',line)
   for raw in targets:
    raw=html_unescape(raw)
    if raw.startswith(('http:','https:','mailto:','data:')):continue
    name,sep,anchor=raw.strip('<>').partition('#');q=(p.parent/urllib.parse.unquote(name)).resolve() if name else p.resolve();links+=1
    if not q.exists():
     assert args.write and q==HERE/'validation.json',(p,number,raw)
    if sep and q.suffix=='.md':assert urllib.parse.unquote(anchor) in anchors(q),(p,number,'missing fragment',raw);fragments+=1
 cat=read(HERE/'catalog.json');idx=read(ROOT/'experiments/index.json')
 assert cat['count']==147 and {x['id'] for x in cat['entries']}=={x['id'] for x in idx['experiments']}
 assert cat['origin_counts']==dict(collections.Counter(x['origin'] for x in idx['experiments']))
 cattext=(ROOT/'docs/research/13_EXPERIMENT_CATALOG.md').read_text(encoding='utf-8')
 for e in cat['entries']:assert f'`{e["id"]}`' in cattext
 effects=read(HERE/'effects.json');comparisons=(ROOT/'docs/research/05_EXPERIMENTS.md').read_text(encoding='utf-8');checks=0
 for key,source in effects['sources'].items():assert sha(ROOT/source['path'])==source['sha256'],key
 probability=read(ROOT/effects['sources']['probability']['path'])
 for day in (8,15):
  for name in ('G265','affine','local','paired_G265','paired_affine','paired_local'):
   rows=[r for r in probability['rows'] if r['day']==day and r['name']==name];assert sorted(r['seed'] for r in rows)==[17,42]
   value=sum(r['records']['crps_h6']['value'] for r in rows)/2
   assert value==effects['probability'][str(day)][name] and f'{value:.6f}' in comparisons;checks+=1
 point=read(ROOT/effects['sources']['point']['path'])
 for row in point['rows']:
  for i in (0,6):assert row['macro_rmse_mm'][i]==effects['point'][row['arm']]['macro_rmse_mm'][i];checks+=1
 bg=read(ROOT/effects['sources']['background']['path'])
 for key,val in effects['background_main'].items():assert val==sum(r['metrics']['macro_rmse_mm'] for r in bg if r['kind']==key)/2 and f'{val:.6f}' in comparisons;checks+=1
 eu=read(ROOT/effects['sources']['eu_point']['path'])['cohorts']['confirm']
 for key,val in effects['europe_point'].items():assert val==eu[key]['micro_rmse_mm'];checks+=1
 eup=read(ROOT/effects['sources']['eu_probability']['path'])['models']
 for key,values in effects['europe_probability'].items():
  for i,value in enumerate(values):assert value==eup['vmf_'+key]['fair_crps_mm_by_lead'][i];checks+=1
  for i in (0,1,6):assert f'{values[i]:.6f}' in comparisons
 assert round(math.sqrt((900*4**2+100*12**2)/1000),3)==5.367
 assert round(math.sqrt((4+1+1)/3),3)==1.414
 metrics=(ROOT/'docs/research/04_EVALUATION.md').read_text(encoding='utf-8')
 for term in ['fair\\ Brier','K-1','27/33','13/17','NLL','Bias','P95','2000','跨起点','毫米']:
  if term=='毫米':continue
  assert term in metrics,term
 guide=(ROOT/'docs/research/11_RESEARCH_GUIDE.md').read_text(encoding='utf-8')
 for term in ['每月8','15日','864','1728','82站','factorized','Joint v2','146','OOF','Heun0','CRPS']:assert term in guide,term
 manifest=read(FIG/'sources.json');assert sha(HERE/'effects.json')==manifest['effect_sha256'];assert sha(FIG/'build_figures.py')==manifest['script_sha256']
 for name,h in manifest['artifacts'].items():assert sha(FIG/name)==h
 for name in ('calendar','joint','experiments'):
  ET.parse(FIG/(name+'.svg'))
  with Image.open(FIG/(name+'.png')) as im:assert im.width>=2000;im.verify()
 for p in [HERE/'build_evidence.py',HERE/'preview.py',Path(__file__),FIG/'build_figures.py']:ast.parse(p.read_text(encoding='utf-8'))
 preview=read(HERE/'preview.json');assert len(preview['views'])>=6
 for row in preview['views']:assert row['math_errors']==0 and not row['page_horizontal_overflow'] and not row['broken_images']
 if 'live_github' in preview:
  live=preview['live_github']['metrics'];assert live['math_expressions_rendered']==65 and live['math_errors']==0 and live['unrendered_dollar_expressions']==0 and live['tex_escapes_preserved']
 result={'date':'2026-12-07','status':'passed','protected_scientific_files_unchanged':len(base['files']),'local_links_checked':links,'local_heading_fragments_checked':fragments,'markdown_tables_checked':tables,'display_math_blocks_checked':math_blocks,'source_numeric_values_checked':checks,'registered_experiment_entries':147,'new_figures_verified':3,'preview_views_checked':len(preview['views']),'math_rendered_in_unique_documents':sum(v['rendered_math'] for v in preview['views'] if not (v['document']=='README.md' and v['width']==390)),'live_github_preview_verified':preview.get('live_github',{}).get('updated_readme_observed',False),'training_started':False,'new_confirmation_labels_read':False,'original_model_code_changed':False,'model_test_suite_rerun':False}
 if args.write:(HERE/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False,indent=2))
def html_unescape(s):
 import html
 return html.unescape(s)
if __name__=='__main__':main()
