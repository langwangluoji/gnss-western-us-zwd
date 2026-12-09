from pathlib import Path
import json,re,hashlib,csv,xml.etree.ElementTree as ET
from PIL import Image
r=Path(__file__).resolve().parents[2];here=Path(__file__).resolve().parent
files=[r/'docs/research_notes/2026-12-09-ground-field-v2-design.md',r/'docs/research_notes/2026-12-09-ground-field-v2-review.md',r/'docs/superpowers/plans/2026-12-09-ground-field-v2.md']
links=[]
for p in files:
 for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
  if not target.startswith(('http','#')):
   q=(p.parent/target.split('#')[0]);assert q.exists(),str(q);links.append(target)
e=r/'experiments/us/20261209_ground_field_v2_design';d=json.loads((e/'design.json').read_text(encoding='utf-8'))
assert not any(d[k] for k in ['activated','training_started','split_materialized']);assert all(x is None for x in d['budget'].values());assert d['time']['nominal_origins']==366*24
rows=list(csv.DictReader((e/'experiments.csv').open(encoding='utf-8')));assert len(rows)==11 and all(x['status']=='PLANNED' for x in rows)
figures={}
for n in ['architecture','experiments','timeline']:
 p=r/'docs/figures/ground_field_v2_20261209'/n;root=ET.parse(p.with_suffix('.svg')).getroot();assert any(x.tag.endswith('text') for x in root.iter());im=Image.open(p.with_suffix('.png'));assert im.width>1500;figures[n]=list(im.size)
sources=files+[r/'docs/research_notes/2026-12-09-physics-e2e-covariance-architecture-proposal.md',here/'gemini_review.txt',Path('C:/Users/user/.gemini/antigravity/brain/809d89e9-77bd-4926-b1db-015cf011ce7c/PROJECT_POSITIONING_AND_VALUE_FOR_GPT.md')]
receipt={'status':'passed','scope':'design_artifacts_only','links_checked':len(links),'experiment_rows':len(rows),'figures':figures,'training_started':False,'new_split_materialized':False,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
(here/'verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt,ensure_ascii=False))
