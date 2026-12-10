"""Finite, resumable v2.2 campaign. No wall-clock cutoff and no terminal-year reader."""
import argparse
import copy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from gnss_field.ground_field.data import FieldDataset,sha
from gnss_field.ground_field.refinement import draw_indices
from gnss_field.ground_field.v22 import EvolvingField,Selection,hole_context,hole_trigger,difference_loss
from research.ground_field_v2.run import metrics
from research.ground_field_v2.refine import population

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'artifacts/ground_field_v2/refinement_v1'
OUT=ROOT/'artifacts/ground_field_v2/refinement_v2'
EVIDENCE=ROOT/'experiments/us/20261209_ground_field_v22'
ARMS={'point':{'operator':'point'},'latent':{'operator':'latent'},
      'clock':{'operator':'latent','query_clock':True},'direction':{'operator':'latent','directional':True},
      'hole':{'operator':'latent'},'history':{'operator':'latent','history_frames':True},
      'rollout':{'operator':'latent','history_frames':True,'rollout':True},
      'increment':{'operator':'latent','incremental':True}}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');temp.replace(path)


class Dataset(FieldDataset):
    def batch(self,*args,**kwargs):
        obs,req,y,mask=super().batch(*args,**kwargs)
        issue=args[0] if args else kwargs['issue']
        req.target_hours=issue+req.leads.long()[None]
        return obs,req,y,mask


def fixed_domain(fit_geometry):
    xy=np.asarray(fit_geometry)[:,:2]
    return {'minimum_Mm':xy.min(0).tolist(),'maximum_Mm':xy.max(0).tolist(),'fine_size':8,'coarse_size':4}


def anchors(domain):
    from tools.terrain_diffusion.data import static_geometry,STUDY
    from tools.terrain_diffusion.coast_features import load_coast,distance_to_coast
    lo=np.array(domain['minimum_Mm'])*1e6;hi=np.array(domain['maximum_Mm'])*1e6
    grid=np.load(STUDY/'02_data/processed/gnss_field_server_v1/geometry.npz');nodes=[]
    coast=ROOT/'research/engine/results/20261125_temporal_continuous_data/coast_source';lines,_=load_coast(coast)
    for size in (domain['fine_size'],domain['coarse_size']):
        yy,xx=np.meshgrid(np.linspace(lo[1],hi[1],size),np.linspace(lo[0],hi[0],size),indexing='ij');xy=np.c_[xx.ravel(),yy.ravel()]
        uv=(xy-grid['origin'])/25000-.5;ix=np.clip(np.rint(uv[:,0]).astype(int),0,grid['height'].shape[1]-1);iy=np.clip(np.rint(uv[:,1]).astype(int),0,grid['height'].shape[0]-1)
        frame=pd.DataFrame({'x':xy[:,0],'y':xy[:,1],'height':grid['height'][iy,ix]});st,_=static_geometry(frame)
        nodes.append(np.c_[st,distance_to_coast(xy/1000,lines)/500])
    return np.concatenate(nodes).astype('f4')


def load(device='cuda'):
    cfg=json.loads((OUT/'protocol.json').read_text());ds=Dataset(ROOT/'artifacts/ground_field_v2/data_v1',device)
    ds.mean=np.asarray(cfg['normalization']['mean'],dtype='f4');ds.std=np.asarray(cfg['normalization']['std'],dtype='f4')
    return ds,cfg


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);EVIDENCE.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():return
    cfg=json.loads((OLD/'protocol.json').read_text());ds=Dataset(ROOT/'artifacts/ground_field_v2/data_v1')
    cfg.update(version='2.2',mean_max_updates=16000,gpu_wall_hours_cap=None,arms=copy.deepcopy(ARMS),
               anchor_domain=fixed_domain(ds.geometry['train'][cfg['split']['fit']]),fine_count=64,
               user_scope='two seeds; no physical arm; no retries/tuning; stop after final probability report',
               selection={'stage1_h0_tolerance_mm':.1,'stage2_h0_tolerance_mm':.2,'alpha':.05},
               fusion_population='120 internal calibration stations,2016-2018',
               hole={'probability':.3,'radius_km':100.,'trigger':'train P50 OR P90 < 0.8 dev at20%'},
               difference_loss_weight=.2,stage2_order=['history','rollout','increment'])
    np.save(OUT/'anchors.npy',anchors(cfg['anchor_domain']))
    cfg['anchors_sha256']=sha(OUT/'anchors.npy')
    cfg['source_hashes']={str(p.relative_to(ROOT)):sha(p) for p in list((ROOT/'src/gnss_field/ground_field').glob('*.py'))+list(Path(__file__).parent.glob('v22*.py'))}
    write(OUT/'protocol.json',cfg);write(EVIDENCE/'activation.json',cfg)


def schedule(ds,cfg,seed):
    path=OUT/f'samples_{seed}.npz'
    if not path.exists():
        rng=np.random.default_rng(seed);n=cfg['mean_max_updates']*cfg['mean_microbatches']
        context=np.zeros((n,len(ds.geometry['train'])),dtype=bool);query=np.empty((n,cfg['queries']),dtype=np.int32);issues=np.empty(n,dtype=np.int64)
        stop=int(np.datetime64('2019-01-01','h').astype('i8'))-7
        for i in range(n):
            c,q=draw_indices(cfg['split'],rng,ds.geometry['train_groups'],queries=cfg['queries'])
            context[i,c]=True;query[i]=q;issues[i]=rng.integers(ds.hours[0]+167,stop+1)
        temporary=path.with_suffix('.tmp.npz');np.savez_compressed(temporary,context=context,query=query,issues=issues);temporary.replace(path)
    with np.load(path) as a:result={k:a[k] for k in a.files}
    manifest=EVIDENCE/f'samples_{seed}.json';digest=sha(path)
    if manifest.exists() and json.loads(manifest.read_text())['sha256']!=digest:raise ValueError('Sampling schedule hash mismatch')
    write(manifest,{'sha256':digest,'microbatches':len(result['issues']),'train_only':True})
    return result


def diagnose(ds,cfg,samples):
    path=OUT/'distance_diagnosis.json'
    if path.exists():return json.loads(path.read_text())
    train={d:[] for d in (.1,.2,.4)};dev={d:[] for d in train}
    for i in np.linspace(0,len(samples['issues'])-1,1200,dtype=int):
        c=np.flatnonzero(samples['context'][i]);q=samples['query'][i]
        density=min(train,key=lambda d:abs(len(c)/len(cfg['split']['fit'])-d))
        distance=np.linalg.norm(ds.geometry['train'][q,None,:2]-ds.geometry['train'][None,c,:2],axis=-1).min(1)*1000
        train[density].extend(distance.tolist())
    for key,c in cfg['split']['layouts'].items():
        density=float(key.split('_')[-1]);distance=np.linalg.norm(ds.geometry['dev'][:,None,:2]-ds.geometry['train'][None,c,:2],axis=-1).min(1)*1000
        dev[density].extend(distance.tolist())
    result={str(d):{'train_P10_P50_P90_km':np.quantile(train[d],[.1,.5,.9]).tolist(),'dev_P10_P50_P90_km':np.quantile(dev[d],[.1,.5,.9]).tolist()} for d in train}
    r=result['0.2'];result['activate_hole']=hole_trigger(r['train_P10_P50_P90_km'][1:],r['dev_P10_P50_P90_km'][1:])
    result['population']='geometric availability; missing-observation effects reported separately by evaluation'
    write(path,result);write(EVIDENCE/'distance_diagnosis.json',result);return result


def build(ds,cfg,arm,seed):
    torch.manual_seed(seed)
    cls=EvolvingField
    if cfg['arms'][arm].get('operator')=='hybrid':
        from gnss_field.ground_field.v24 import HybridField
        cls=HybridField
    if cfg['arms'][arm].get('meteo') or cfg['arms'][arm].get('st4'):
        from gnss_field.ground_field.v25 import MeteoHybrid
        cls=MeteoHybrid
    return cls(anchor_geometry=np.load(OUT/'anchors.npy'),fine_count=cfg['fine_count'],**cfg['arms'][arm]).to(ds.device)


def evaluate(net,ds,cfg,full=False,save=None):
    net.eval();origins,keys=population(cfg,full);query=np.arange(len(ds.geometry['dev']));errors=[];masks=[];results={}
    with torch.no_grad():
        for key in keys:
            ee=[];mm=[]
            for issue in origins:
                obs,req,y,mask=ds.batch(int(issue),cfg['split']['layouts'][key],query,'dev')
                prediction=net(obs,req).mean
                if not torch.isfinite(prediction).all():raise FloatingPointError('Evaluation')
                ee.append(((prediction-y)*ds.std[0])[0].cpu().numpy());mm.append(mask[0].cpu().numpy())
            results[key]=metrics(ee,mm);errors.append(ee);masks.append(mm)
    report={'score_h0_F6_macro_mm':float(np.mean([r[h]['station_macro_rmse_mm'] for r in results.values() for h in ('0','6')])),'by_layout':results}
    if save:
        np.savez_compressed(save/'mean_evaluation.npz',errors=np.array(errors),mask=np.array(masks),origins=origins,layouts=np.array(keys))
        write(save/'mean_evaluation.json',report)
    return report


def save_checkpoint(path,net,opt,step,selection,arm,seed,cfg):
    value={'model':net.state_dict(),'optimizer':opt.state_dict(),'step':step,'selection':asdict(selection),
           'arm':arm,'seed':seed,'architecture':cfg['arms'][arm],'normalization':cfg['normalization'],
           'fine_count':cfg['fine_count'],'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
           'samples_sha256':sha(OUT/f'samples_{seed}.npz')}
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)


def train(ds,cfg,arm,seed,samples):
    folder=OUT/'mean'/f'{arm}_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        write(EVIDENCE/'mean'/f'{arm}_{seed}.json',json.loads((folder/'complete.json').read_text()));return
    net=build(ds,cfg,arm,seed);opt=torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'],weight_decay=.01)
    selection_cls=Selection
    if cfg.get('late_patience'):
        from gnss_field.ground_field.v24 import LateSelection
        selection_cls=LateSelection
    selection=selection_cls();first=0;hole_fallbacks=0
    if (folder/'last.pt').exists():
        saved=torch.load(folder/'last.pt',weights_only=True,map_location=ds.device)
        if saved['architecture']!=cfg['arms'][arm] or saved['samples_sha256']!=sha(OUT/f'samples_{seed}.npz'):raise ValueError('Resume contract mismatch')
        net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);first=saved['step'];selection=selection_cls(**saved['selection'])
        torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    maximum=cfg['mean_max_updates'];accum=cfg['mean_microbatches'];step=first;started=time.monotonic()
    while step<maximum and not (step>=cfg['mean_min_updates'] and selection.stale>=cfg['mean_patience']):
        lr=cfg['learning_rate']*min((step+1)/cfg['warmup'],1)*(.05+.95*.5*(1+math.cos(math.pi*step/maximum)))
        for group in opt.param_groups:group['lr']=lr
        net.train();opt.zero_grad(set_to_none=True);losses=[]
        for micro in range(accum):
            index=step*accum+micro;c=np.flatnonzero(samples['context'][index]);q=samples['query'][index]
            if arm=='hole' or arm in cfg.get('hole_arms',[]) or 'hole' in cfg.get('combo_components',[]) and arm=='combo':
                rng=np.random.default_rng(seed*100000+index)
                use_hole=bool(samples['hole_apply'][index]) if 'hole_apply' in samples else rng.random()<cfg['hole']['probability']
                if use_hole:
                    centre=int(samples['hole_query'][index]) if 'hole_query' in samples else int(rng.integers(len(q)))
                    c,fallback=hole_context(c,ds.geometry['train'],ds.geometry['train'][q[[centre]]],cfg['hole']['radius_km']);hole_fallbacks+=fallback
            obs,req,y,mask=ds.batch(int(samples['issues'][index]),c,q)
            if not mask.any():continue
            prediction=net(obs,req).mean;loss=(prediction[mask]-y[mask]).square().mean()
            spatial_weight=cfg.get('spatial_loss_weights',{}).get(arm,0.)
            if spatial_weight:
                from gnss_field.ground_field.sobolev import mean_objective
                loss=mean_objective(prediction,y,mask,req.geometry,spatial_weight)
            if arm=='increment' or (arm=='combo' and 'increment' in cfg.get('combo_components',[])):loss=loss+cfg['difference_loss_weight']*difference_loss(prediction,y,mask)
            if not torch.isfinite(loss):raise FloatingPointError('Mean loss')
            (loss/accum).backward();losses.append(float(loss.detach()))
        if losses:
            torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step()
        step+=1
        if step%250==0:
            record={'arm':arm,'seed':seed,'step':step,'loss':float(np.mean(losses)) if losses else None,'elapsed_seconds':time.monotonic()-started,'lr':lr}
            with (folder/'training.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
        if step%cfg['mean_eval_every']==0 or step==maximum:
            report=evaluate(net,ds,cfg)
            improved=selection.observe(report['score_h0_F6_macro_mm'],step,cfg['mean_min_updates'],cfg['mean_min_delta_mm']) if cfg.get('late_patience') else selection.update(report['score_h0_F6_macro_mm'],cfg['mean_min_delta_mm'])
            record={'step':step,**report,**asdict(selection)}
            with (folder/'validation.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            if improved:save_checkpoint(folder/'best.pt',net,opt,step,selection,arm,seed,cfg)
            print(json.dumps({'stage':'validation','arm':arm,'seed':seed,'step':step,**asdict(selection)}),flush=True)
        if step%250==0:save_checkpoint(folder/'last.pt',net,opt,step,selection,arm,seed,cfg)
    state=torch.load(folder/'best.pt',weights_only=True,map_location=ds.device);net.load_state_dict(state['model'])
    report=evaluate(net,ds,cfg,True,folder)
    result={'status':'EARLY_STOP' if step<maximum else 'MAX_UPDATES','updates':step,'best_step':state['step'],'selection':asdict(selection),'hole_fallbacks_this_session':hole_fallbacks,'seconds_this_session':time.monotonic()-started,'best_checkpoint_sha256':sha(folder/'best.pt'),'evaluation':report}
    write(folder/'complete.json',result);write(EVIDENCE/'mean'/f'{arm}_{seed}.json',result)


def throughput(ds,cfg,samples):
    path=OUT/'throughput.json'
    if path.exists():return
    result={};c=np.flatnonzero(samples['context'][0]);q=samples['query'][0];batch=ds.batch(int(samples['issues'][0]),c,q)
    for arm in ('point','latent','history','rollout','increment'):
        net=build(ds,cfg,arm,17);torch.cuda.reset_peak_memory_stats();obs,req,y,mask=batch
        for _ in range(2):
            net.zero_grad(set_to_none=True);p=net(obs,req).mean;loss=(p[mask]-y[mask]).square().mean();loss.backward()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        for _ in range(5):
            net.zero_grad(set_to_none=True);p=net(obs,req).mean;loss=(p[mask]-y[mask]).square().mean();loss.backward()
        torch.cuda.synchronize();result[arm]={'seconds_per_microbatch':(time.monotonic()-start)/5,'peak_MB':torch.cuda.max_memory_allocated()/2**20,'parameters':sum(p.numel() for p in net.parameters()),'finite_loss':bool(torch.isfinite(loss))}
        del net,p,loss;torch.cuda.empty_cache()
    write(path,result);write(EVIDENCE/'throughput.json',result)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare-only',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not args.prepare_only and (OUT/'campaign_status.json').exists() and json.loads((OUT/'campaign_status.json').read_text()).get('status')=='COMPLETE':
        print('Campaign already complete; no experiments repeated',flush=True);return
    prepare();ds,cfg=load();samples={seed:schedule(ds,cfg,seed) for seed in cfg['seeds']}
    diag=diagnose(ds,cfg,samples[17]);throughput(ds,cfg,samples[17])
    if args.prepare_only:return
    from research.ground_field_v2.v22_evaluate import select,fusion,final_probability,archive,publish
    receipt={'status':'RUNNING','pid':os.getpid(),'wall_hours_cap':None,'completed':[]}
    def group(arm):
        receipt['stage']=arm;write(OUT/'campaign_status.json',receipt)
        for seed in cfg['seeds']:train(ds,cfg,arm,seed,samples[seed])
        receipt['completed'].append(arm);write(OUT/'campaign_status.json',receipt)
    try:
        for arm in ('point','latent'):group(arm)
        fusion(ds,cfg)
        first=['clock','direction']+(['hole'] if diag['activate_hole'] else [])
        if not diag['activate_hole']:write(EVIDENCE/'hole_skipped.json',{'status':'NOT_TRIGGERED','diagnosis':'distance_diagnosis.json'})
        for arm in first:group(arm)
        first_selection=select(cfg,first,'stage1')
        for arm in ('history','rollout','increment'):group(arm)
        second_selection=select(cfg,['history','rollout','increment'],'stage2')
        candidates=first_selection['accepted']+second_selection['accepted']
        candidates=sorted(candidates,key=lambda x:x['composite_delta_mm'])
        # Rollout includes historical frames; do not count that prerequisite twice.
        components=[]
        for item in candidates:
            arm=item['arm']
            if arm=='history' and 'rollout' in components or arm=='rollout' and 'history' in components:continue
            components.append(arm)
            if len(components)==2:break
        finalists=['point','latent']+[x['arm'] for x in candidates]
        if len(components)==2:
            options={'operator':'latent'}
            for arm in components:options.update(cfg['arms'][arm])
            cfg['arms']['combo']=options;cfg['combo_components']=components
            write(OUT/'runtime_config.json',cfg);write(EVIDENCE/'combo_registration.json',{'components':components,'architecture':options})
            group('combo');decision=select(cfg,['combo'],'combo',stage2=any(x in ('history','rollout','increment') for x in components))
            if decision['accepted']:finalists.append('combo')
        from research.ground_field_v2.v22_evaluate import mean_score
        winner=min(finalists,key=lambda arm:mean_score(cfg,arm))
        write(OUT/'selection.json',{'winner':winner,'components':components,'candidates':finalists});write(EVIDENCE/'selection.json',json.loads((OUT/'selection.json').read_text()))
        receipt['stage']='probability';write(OUT/'campaign_status.json',receipt);final_probability(ds,cfg,winner)
        receipt.update(status='COMPLETE',stage='archived',finished_unix=time.time());archive(cfg,receipt);write(OUT/'campaign_status.json',receipt)
        publish()
    except BaseException as exc:
        receipt.update(status='STOPPED',error=repr(exc));write(OUT/'campaign_status.json',receipt);raise


if __name__=='__main__':main()
