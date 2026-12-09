"""Publish lightweight evidence from completed local pilots, never model weights."""
from pathlib import Path
import csv,json,shutil,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'artifacts/ground_field_v2/data_v1'
RUNS=ROOT/'artifacts/ground_field_v2/pilot_v1'
OUT=ROOT/'experiments/us/20261209_ground_field_v2_start'


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def export():
    names=['point_17','point_42','latent_17','latent_42'];summary=[];curves=[]
    for name in names:
        p=RUNS/name;metrics=json.loads((p/'metrics.json').read_text(encoding='utf-8'))
        assert metrics['status']=='COMPLETED' and metrics['updates']==2000 and metrics['evaluation_complete']
        assert metrics['checkpoint_sha256']==digest(p/'last.pt')
        target=OUT/name;target.mkdir(parents=True,exist_ok=True)
        for file in ['metrics.json','run_config.json']:shutil.copyfile(p/file,target/file)
        record={'run':name,'h0_macro_rmse_mm':metrics['model']['0']['station_macro_rmse_mm'],'f6_macro_rmse_mm':metrics['model']['6']['station_macro_rmse_mm'],'f6_pair_crps_mm':metrics['f6_pair_difference_crps_mm'],'coverage90':metrics['coverage90'],'interval90_width_mm':metrics['interval90_width_mm'],'training_seconds':metrics['training_seconds'],'parameters_active':metrics['parameters_with_gradient'],'updates':metrics['updates']};summary.append(record)
        rows=[json.loads(x) for x in (p/'training.jsonl').read_text(encoding='utf-8').splitlines()]
        assert [x['step'] for x in rows]==list(range(1,2001))
        for lo in range(0,len(rows),50):
            segment=rows[lo:lo+50];curves.append({'run':name,'end_step':segment[-1]['step'],'mean_mse':float(np.mean([x['mse'] for x in segment])),'mean_nll':float(np.mean([x['nll'] for x in segment]))})
    for name,rows in [('summary.csv',summary),('learning_curves.csv',curves)]:
        with (OUT/name).open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for source,target in [('split.csv','split.csv'),('candidate_audit.csv','candidate_audit.csv'),('layouts.json','layouts.json'),('source_audit.json','source_audit.json'),('normalization.json','normalization.json'),('contract.json','data_contract.json')]:shutil.copyfile(DATA/source,OUT/target)
    shutil.copyfile(RUNS/'benchmark.json',OUT/'benchmark.json')
    manifest={'training_completed':True,'total_actual_optimizer_updates':8000,'terminal_2020_evaluation':False,'new_test_sources_opened':0,'local_checkpoint_root':'artifacts/ground_field_v2/pilot_v1','source_code_sha256':{str(p.relative_to(ROOT)):digest(p) for folder in [ROOT/'src/gnss_field/ground_field',ROOT/'research/ground_field_v2'] for p in folder.glob('*.py')},'summary':summary}
    (OUT/'completion.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':export()
