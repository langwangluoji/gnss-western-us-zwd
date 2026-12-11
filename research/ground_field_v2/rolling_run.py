"""Authorized zero-retraining 2019 then2020 rolling campaign."""
import argparse
import copy
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from gnss_field.ground_field.data import sha
from gnss_field.ground_field.v22 import EvolvingField
from gnss_field.ground_field.v24 import HybridField
from gnss_field.ground_field.v25 import MeteoHybrid
from gnss_field.ground_field.refinement import CalibratedField,transport,climatology_features
from research.ground_field_v2.v22_run import ROOT,write
from research.ground_field_v2.v25_probability import atomic_npz
from research.ground_field_v2.rolling import RollingDataset,year_hours,target_aligned,rolling_metrics,daily_statistics
from research.ground_field_v2.rolling_probability import ProbabilityAccumulator,pair_panel

DATA=ROOT/'artifacts/ground_field_v2/data_v1'
V4=ROOT/'artifacts/ground_field_v2/refinement_v4_backbone'
V5=ROOT/'artifacts/ground_field_v2/refinement_v5_meteo_st_gen'
TERMINAL=ROOT/'artifacts/ground_field_v2/data_terminal_2020_zeroretrain'
EVIDENCE={2019:ROOT/'experiments/us/20261211_ground_field_v2_rolling_2019',2020:ROOT/'experiments/us/20261211_ground_field_v2_final_e5_rolling'}
OUT={2019:ROOT/'artifacts/ground_field_v2/rolling_audit_2019',2020:ROOT/'artifacts/ground_field_v2/rolling_audit_2020'}
MODELS=['v24_latent','v24_hybrid','v25_tp']


def assets():
    result={}
    for model in MODELS:
        base=V5 if model=='v25_tp' else V4;arm={'v24_latent':'latent','v24_hybrid':'hybrid','v25_tp':'tp'}[model]
        for seed in (17,42):
            row={'mean':base/'mean'/f'{arm}_{seed}'/'best.pt','anchors':base/'anchors.npy','protocol':base/'protocol.json',
                 'historical_evaluation':base/'mean'/f'{arm}_{seed}'/'mean_evaluation.npz'}
            if model=='v24_hybrid':row.update(scale=V4/'calibration'/f'hybrid_{seed}'/'scale.pt',correlation=V4/'calibration'/f'hybrid_{seed}'/'rank64/correlation.pt')
            if model=='v25_tp':row.update(scale=V5/'probability'/f'seed{seed}'/'scale.pt',correlation=V5/'probability'/f'seed{seed}'/'correlation.pt')
            result[f'{model}_{seed}']={k:{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for k,p in row.items()}
    return result


def freeze(seal=True):
    cfg=json.loads((V5/'protocol.json').read_text(encoding='utf8'));cfg4=json.loads((V4/'protocol.json').read_text(encoding='utf8'))
    assert cfg['split']==cfg4['split'] and cfg['normalization']==cfg4['normalization']
    assert all(set(c)<=set(cfg['split']['fit']) for c in cfg['split']['layouts'].values())
    current=pd.read_csv(DATA/'split.csv');old=pd.read_csv(ROOT/'docs/superpowers/specs/assets/20261123_diffusion_v2/station_assignment_proposal.csv')
    test=current[current.role=='test'][['station','unit']].merge(old[['station','role','new_role']],on='station',how='left')
    exposure={'scope':'Historical candidate/role overlap, not proof of exact record-level access.2020 historical evaluation already exposed; no independent-blind claim.',
        'registered_test_stations':len(test),'in_old905_candidate_metadata':int(test.role.notna().sum()),
        'old_role_counts':test.role.fillna('not_in_old905_metadata').value_counts().to_dict(),'station_roles':test.fillna('unknown').to_dict('records')}
    sources=list((ROOT/'research/ground_field_v2').glob('*.py'))+list((ROOT/'src/gnss_field/ground_field').glob('*.py'))
    manifest={'user_authorized_2020':True,'authorization':'2026-12-11 user: start and complete testing,2020 data may be used',
        'mode':'zero retraining; frozen post-development full-year evaluation','models':assets(),'fit':cfg['split']['fit'],'layouts':cfg['split']['layouts'],
        'normalization':cfg['normalization'],'meteo_normalization':cfg['meteo_normalization'],
        'seeds':[17,42],'years':[2019,2020],'warmup_origins':6,'target_leads':list(range(7)),
        'ES_stride_hours':6,'ES_members':64,'pair_panel_per_bin':128,'pair_bins_km':[50,150,300],
        'bootstrap_replicates':2000,'bootstrap_calendar_days':7,'regime_delta6_mm':[5,15],'direction_threshold_mm':5,
        'dry_threshold_mm':20,'geometry_seed':20261211,'data_contract_sha256':sha(DATA/'contract.json'),
        'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in sources},'exposure':exposure,
        'data_hashes':{str((DATA/name).relative_to(ROOT)):sha(DATA/name) for name in ('train.npy','dev.npy','hours.npy','geometry.npz','split.csv','contract.json')},
        'probability_comparison':'Within each champion same mean/marginal diagonal vs Rank64. Across versions calibration differs: v24 used2019 dev monitoring, v25 used90/30 internal split.',
        'case_selection':'Fixed station with most valid labels; 7-day window of largest six-hour observed change, descriptive only',
        'ES_population':'Every sixth in-year issue;2019=1460,2020=1464 per layout and seed',
        'pressure_panel':'12 evenly spaced in-year issues,one20percent layout;50/100/200km holes and same-size random deletion; all three means,both seeds',
        'climatology':'Frozen2016-2018 fit coefficients fromv24; no new baseline fitting'}
    path=EVIDENCE[2020]/'E5_FREEZE_MANIFEST.json'
    if seal:
        if path.exists() and json.loads(path.read_text(encoding='utf8'))!=manifest:raise ValueError('Freeze manifest changed; preserve earlier evidence')
        write(path,manifest);write(EVIDENCE[2019]/'activation.json',manifest)
    return manifest,cfg


def load_models(manifest,device):
    nets={}
    for name,row in manifest['models'].items():
        model=name.rsplit('_',1)[0];anchors=np.load(ROOT/row['anchors']['path'])
        cls={'v24_latent':EvolvingField,'v24_hybrid':HybridField,'v25_tp':MeteoHybrid}[model]
        base=cls(anchor_geometry=anchors,operator='latent' if model=='v24_latent' else 'hybrid').to(device)
        state=torch.load(ROOT/row['mean']['path'],map_location=device,weights_only=True);base.load_state_dict(state['model'],strict=True)
        base.eval();prob=None
        if 'scale' in row:
            prob=CalibratedField(base,rank=64).to(device)
            for stage in ('scale','correlation'):
                saved=torch.load(ROOT/row[stage]['path'],map_location=device,weights_only=True)
                getattr(prob,stage).load_state_dict(saved['best_state'],strict=True)
            prob.use_correlation=True;prob.eval()
        for p in base.parameters():p.requires_grad_(False)
        if prob is not None:
            for p in prob.parameters():p.requires_grad_(False)
        nets[name]=(base,prob)
    return nets


def check_assets(manifest):
    for row in manifest['models'].values():
        for item in row.values():
            if sha(ROOT/item['path'])!=item['sha256']:raise ValueError('Frozen asset changed:'+item['path'])
    for name,digest in manifest['source_hashes'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen evaluation source changed:'+name)
    for name,digest in manifest['data_hashes'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen development data changed:'+name)


def forecast_layout(ds,nets,manifest,cfg,key,out,limit=None):
    folder=out/key;folder.mkdir(parents=True,exist_ok=True);n=len(ds.year_hours);origins=np.arange(ds.year_hours[0]-6,ds.year_hours[-1]+1)
    if limit is not None:origins=origins[:limit]
    q=len(ds.geometry[ds.role]);shape=(n+6,q,7)
    paths={name:folder/(name+'.npy') for name in list(nets)+['idw_height3000','climatology']}
    fingerprint={'manifest':hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),'year':ds.year,'layout':key,'limit':limit}
    identity=folder/'identity.json'
    if identity.exists() and json.loads(identity.read_text())!=fingerprint:raise ValueError('Frozen run identity mismatch')
    write(identity,fingerprint)
    arrays={name:np.load(p,mmap_mode='r+') if p.exists() else np.lib.format.open_memmap(p,mode='w+',dtype='f4',shape=shape) for name,p in paths.items()}
    if any(a.shape!=shape for a in arrays.values()):raise ValueError('Forecast shape mismatch')
    pairs=pair_panel(ds.geometry[ds.role]);scores={name+'_'+mode:ProbabilityAccumulator(n+6,q,pairs) for name,(_,prob) in nets.items() if prob is not None for mode in ('diagonal','rank64')}
    progress=folder/'progress.json';first=0
    if progress.exists():
        saved=json.loads(progress.read_text());first=saved['completed_origins']
        if saved['year']!=ds.year or saved['layout']!=key:raise ValueError('Resume identity mismatch')
        with np.load(folder/saved['checkpoint']) as z:
            for name,obj in scores.items():
                for field in obj.data:obj.data[field]=z[name+'__'+field]
    if (folder/'complete.json').exists():
        done=json.loads((folder/'complete.json').read_text())
        for filename,digest in done['files'].items():
            if sha(folder/filename)!=digest:raise ValueError('Completed prediction hash mismatch')
        if sha(folder/done['probability_checkpoint'])!=done['probability_sha256']:raise ValueError('Completed probability hash mismatch')
        return
    checkpoint=saved['checkpoint'] if progress.exists() else None
    context=manifest['layouts'][key];coef=np.asarray(cfg['climatology_coefficients']);start=time.monotonic()
    with torch.no_grad():
        for i in range(first,len(origins)):
            issue=int(origins[i]);obs,req=ds.observations(issue,context);y,mask=ds.labels(issue,req.leads.cpu().numpy())
            valid_time=(issue+np.arange(7)>=ds.year_hours[0])&(issue+np.arange(7)<=ds.year_hours[-1])
            for name,(base,prob) in nets.items():
                pred=base(obs,req);mu=pred.mean[0].cpu().numpy().reshape(q,7)*ds.std[0]+ds.mean[0]
                if not np.isfinite(mu).all():raise FloatingPointError('Frozen mean nonfinite')
                arrays[name][i]=mu
                if prob is not None:
                    f,d=prob.distribution(pred.features);f=f[0].cpu().numpy()*ds.std[0];d=d[0].cpu().numpy()*ds.std[0]
                    sigma=np.sqrt((f*f).sum(-1)+d*d)
                    es_seed=(int(name.rsplit('_',1)[1])*100000000+ds.year*10000+i) if i>=6 and (i-6)%6==0 else None
                    scores[name+'_rank64'].update(i,mu,f,d,y,mask,valid_time,es_seed)
                    scores[name+'_diagonal'].update(i,mu,np.zeros_like(f),sigma,y,mask,valid_time,es_seed)
            arrays['idw_height3000'][i]=(transport(obs,req,ds.mean[0],ds.std[0],3000)[0].cpu().numpy().reshape(q,7)*ds.std[0]+ds.mean[0])
            geo=np.broadcast_to(ds.geometry[ds.role][:,None,:],(q,7,8));times=np.broadcast_to(issue+np.arange(7),(q,7))
            arrays['climatology'][i]=climatology_features(geo,times)@coef
            if (i+1)%168==0 or i+1==len(origins):
                for a in arrays.values():a.flush()
                checkpoint='probability_checkpoint_'+str(i+1)+'.npz'
                atomic_npz(folder/checkpoint,{name+'__'+field:value for name,obj in scores.items() for field,value in obj.data.items()})
                write(progress,{'year':ds.year,'layout':key,'checkpoint':checkpoint,'completed_origins':i+1,'total_origins':n+6,'elapsed_session_seconds':time.monotonic()-start})
                print(json.dumps({'stage':'rolling','year':ds.year,'layout':key,'origins_done':i+1,'total':n+6}),flush=True)
    if limit is None:
        write(folder/'probability_summary.json',{name:obj.report() for name,obj in scores.items()})
        write(folder/'complete.json',{'origins':n+6,'targets':n,'pair_a':pairs[0].tolist(),'pair_b':pairs[1].tolist(),'pair_strata':pairs[2].tolist(),
            'files':{p.name:sha(p) for p in paths.values()},'probability_checkpoint':checkpoint,'probability_sha256':sha(folder/checkpoint)})


def publish(paths,main=False):
    git=str(Path.home()/'.agents/tools/mingit/cmd/git.exe');branch=subprocess.check_output([git,'branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='codex/data-compaction-20261127':raise RuntimeError('Unexpected branch; no publication')
    names=[str(p.relative_to(ROOT)) for p in paths]
    subprocess.run([git,'add','--',*names],cwd=ROOT,check=True)
    diff=subprocess.run([git,'diff','--cached','--quiet','--',*names],cwd=ROOT)
    if diff.returncode==1:subprocess.run([git,'commit','--only','-m','results: frozen annual rolling evaluation','--',*names],cwd=ROOT,check=True)
    subprocess.run([git,'push','origin',branch],cwd=ROOT,check=True)
    head=subprocess.check_output([git,'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    remote=subprocess.check_output([git,'ls-remote','origin','refs/heads/'+branch],cwd=ROOT,text=True).split()[0]
    if remote!=head:raise RuntimeError('Remote branch verification failed')
    if main:
        subprocess.run([git,'fetch','origin','main'],cwd=ROOT,check=True)
        if subprocess.run([git,'merge-base','--is-ancestor','origin/main','HEAD'],cwd=ROOT).returncode==0:
            subprocess.run([git,'push','origin',branch+':main'],cwd=ROOT,check=True)
            remote_main=subprocess.check_output([git,'ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]
            if remote_main!=head:raise RuntimeError('Remote main verification failed')
        else:raise RuntimeError('Results pushed to feature branch; main is divergent and was preserved')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    manifest,cfg=freeze(seal=not args.preflight_only);check_assets(manifest);nets=load_models(manifest,'cuda')
    if args.preflight_only:
        ds=RollingDataset(DATA,cfg,2019);tag=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:12]
        root=ROOT/'artifacts/ground_field_v2/rolling_engineering_smoke'/tag
        started=time.monotonic();forecast_layout(ds,nets,manifest,cfg,'20261210_0.2',root,limit=24)
        replay={}
        with torch.no_grad():
            for name,(net,_) in nets.items():
                with np.load(ROOT/manifest['models'][name]['historical_evaluation']['path']) as z:
                    key=str(z['layouts'][0]);maximum=0.
                    for ix in (0,len(z['origins'])-1):
                        issue=int(z['origins'][ix]);obs,req=ds.observations(issue,manifest['layouts'][key]);y,mask=ds.labels(issue,np.arange(7))
                        error=net(obs,req).mean[0].cpu().numpy().reshape(y.shape)*ds.std[0]+ds.mean[0]-y
                        maximum=max(maximum,float(abs(error-z['errors'][0,ix])[z['mask'][0,ix]].max()))
                    if maximum>.002:raise ValueError('Historical frozen model replay mismatch:'+name+' '+str(maximum))
                    replay[name]=maximum
        from research.ground_field_v2.rolling_report import probability_intervals,block_weights,clean,diagnostic_panel
        folder=root/'20261210_0.2';progress=json.loads((folder/'progress.json').read_text());pairs=pair_panel(ds.geometry[ds.role])
        _,groups=np.unique(np.floor(ds.geometry[ds.role][:,:2]*10).astype(int),axis=0,return_inverse=True)
        receipt={'probability_checkpoint':progress['checkpoint'],'pair_a':pairs[0],'pair_b':pairs[1],'pair_strata':pairs[2]}
        interval=probability_intervals(folder,receipt,block_weights(365,20),groups)
        panel=diagnostic_panel(ds,nets,cfg,manifest)
        write(root/'diagnostics.json',clean({'probability_interval_smoke':interval,'fixed_panel':panel}))
        write(EVIDENCE[2019]/'preflight.json',{'passed':True,'origins':24,'seconds':time.monotonic()-started,'historical_replay_max_difference_mm':replay,'source_hashes':manifest['source_hashes'],'scope':'Real2019 warmup/Jan1 and12 fixed diagnostic origins, frozen weights, no2020/test sources;not annual result'})
        return
    verification=json.loads((EVIDENCE[2019]/'verification.json').read_text(encoding='utf8'))
    if not verification['passed'] or verification['source_hashes']!=manifest['source_hashes']:raise RuntimeError('Verification gate')
    publish([EVIDENCE[2020]/'E5_FREEZE_MANIFEST.json'])
    status={'status':'RUNNING','pid':os.getpid(),'started_unix':time.time()}
    try:
        for year in (2019,2020):
            status.update(year=year,stage='prepare');write(OUT[2019]/'campaign_status.json',status)
            if year==2020:
                check_assets(manifest)
                from research.ground_field_v2.rolling_terminal import prepare_terminal
                terminal=prepare_terminal(ROOT,DATA,TERMINAL,manifest,EVIDENCE[2019]/'completion.json')
                write(EVIDENCE[2020]/'data_receipt.json',{k:v for k,v in terminal.items() if k!='sources'})
            ds=RollingDataset(DATA,cfg,year,terminal=TERMINAL if year==2020 else None)
            for key in manifest['layouts']:
                status.update(stage='rolling',layout=key);write(OUT[2019]/'campaign_status.json',status)
                forecast_layout(ds,nets,manifest,cfg,key,OUT[year])
            from research.ground_field_v2.rolling_report import finish_year
            status['stage']='report';write(OUT[2019]/'campaign_status.json',status)
            finish_year(ds,nets,cfg,manifest,OUT[year],EVIDENCE[year])
            write(EVIDENCE[year]/'completion.json',{'status':'COMPLETE','year':year,'finished_unix':time.time(),
                'test_sources_opened':0 if year==2019 else 222,'terminal_2020_read':year==2020,
                'freeze_sha256':sha(EVIDENCE[2020]/'E5_FREEZE_MANIFEST.json')})
            publish([p for p in EVIDENCE[year].rglob('*') if p.is_file()],main=True)
        check_assets(manifest);status.update(status='COMPLETE',stage='archived',finished_unix=time.time());write(OUT[2019]/'campaign_status.json',status)
    except BaseException as exc:
        status.update(status='STOPPED',error=repr(exc));write(OUT[2019]/'campaign_status.json',status);raise


if __name__=='__main__':
    OUT[2019].mkdir(parents=True,exist_ok=True)
    with (OUT[2019]/'campaign.lock').open('a+b') as lock:
        if lock.tell()==0:lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:main()
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
