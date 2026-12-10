"""Finite v2.5 mean queue; activation, paired selection and exact schedule reuse."""
import argparse
import copy
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
import torch
from gnss_field.ground_field.data import sha
from gnss_field.ground_field.v25 import MeteoDataset
from gnss_field.ground_field.sobolev import mean_objective
from research.ground_field_v2 import v22_run as engine
from research.ground_field_v2.sobolev_trial import validate_existing_contract

ROOT=engine.ROOT
BASE=ROOT/'artifacts/ground_field_v2/refinement_v4_backbone'
OUT=ROOT/'artifacts/ground_field_v2/refinement_v5_meteo_st_gen'
EVIDENCE=ROOT/'experiments/us/20261210_ground_field_v25_plan'


def fit_meteo_statistics(ds,fit):
    stop=int(np.searchsorted(ds.hours,np.datetime64('2019-01-01','h').astype('i8')))
    sums=np.zeros(2,dtype='f8');squares=sums.copy();counts=np.zeros(2,dtype='i8')
    for start in range(0,stop,512):
        x=np.asarray(ds.arrays['train'][start:min(start+512,stop)][:,fit,1:3],dtype='f8')
        valid=np.isfinite(x);safe=np.where(valid,x,0)
        sums+=safe.sum((0,1),dtype='f8');squares+=(safe*safe).sum((0,1),dtype='f8');counts+=valid.sum((0,1))
    if not (counts>0).all():raise ValueError('Empty fit meteorology')
    mean=sums/counts;std=np.sqrt(np.maximum(squares/counts-mean**2,0))
    if not np.isfinite(std).all() or not (std>0).all():raise ValueError('Degenerate meteorological variance')
    return {'mean':mean.tolist(),'std':std.tolist(),'count':counts.tolist(),'accumulator':'float64','population':'908 fit,2016-2018'}


def calibration_split(calibration,groups):
    calibration=np.asarray(calibration);units,counts=np.unique(np.asarray(groups)[calibration],return_counts=True)
    # Metadata-only deterministic choice: ~25% stations and ~25% complete units.
    target=len(calibration)*.25;unit_target=max(2,round(len(units)*.25));best=None
    for n in range(max(2,unit_target-1),min(len(units),unit_target+2)):
        for indices in itertools.combinations(range(len(units)),n):
            size=counts[list(indices)].sum()
            cost=(abs(size-target),abs(n-unit_target),max(counts[list(indices)]),indices)
            if best is None or cost<best[0]:best=(cost,units[list(indices)])
    if best is None:raise ValueError('Insufficient calibration units')
    selected=np.isin(np.asarray(groups)[calibration],best[1])
    return {'fit':calibration[~selected].tolist(),'selection':calibration[selected].tolist(),
            'selection_units':best[1].tolist(),'rule':'metadata-only nearest25percent stations and units; whole units; no label access'}


def prepare(device='cuda'):
    cfg=copy.deepcopy(json.loads((BASE/'protocol.json').read_text(encoding='utf8')))
    plain=engine.Dataset(ROOT/'artifacts/ground_field_v2/data_v1',device)
    stats=fit_meteo_statistics(plain,cfg['split']['fit'])
    if not 280<stats['mean'][0]<295 or not 900<stats['mean'][1]<960:raise ValueError('Meteorological units/range')
    frame=pd.read_csv(plain.path/'split.csv').set_index('station')
    units=frame.loc[plain.geometry['train_ids'],'unit'].to_numpy()
    cal=calibration_split(cfg['split']['calibration'],units)
    cal['fit_station_ids']=plain.geometry['train_ids'][cal['fit']].tolist()
    cal['selection_station_ids']=plain.geometry['train_ids'][cal['selection']].tolist()
    cfg.update(version='2.5',arms={'tp':{'operator':'hybrid','meteo':True},'tp_st4':{'operator':'hybrid','meteo':True,'st4':True}},
        hole_arms=['tp','tp_st4'],spatial_loss_weights={'tp':.25,'tp_st4':.25},meteo_normalization=stats,
        internal_calibration=cal,user_scope='2026-12-10 arrange execution: A17/42 then B17/42 only if A passes; one final probability suite',
        information_contract='ERA5-assisted historical T/P replay,condition stations only,no known release delay',
        stage_b_requires_a_pass=True,terminal_2020_read=False,test_sources_opened=0,
        probability_protocol={'scale_updates':2000,'correlation_updates':2000,'generator_updates':4000,
            'generator_min_updates':1000,'eval_every':250,'patience':4,'learning_rate':.0003,
            'train_members':16,'eval_members':64,'generator_loss':'energy_U_statistic_div_sqrt_valid_coordinates',
            'ode_steps':4,'ode_check_steps':[2,4,8,16],'mean_samples':[256,512,1024,2048],
            'mean_tolerance_mm':.02,'score_tolerance_mm':.01,'query_atol':2e-5,'query_rtol':2e-5,
            'negative_probability_limit':.001,'coverage90_range':[.87,.93],'crps_noninferiority_mm':.05},
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(engine.__file__),ROOT/'src/gnss_field/ground_field/v25.py']})
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ['anchors.npy','samples_17.npz','samples_42.npz']:
        dest=OUT/name
        if dest.exists():
            if sha(dest)!=sha(BASE/name):raise ValueError('Frozen v2.4 schedule/anchor mismatch')
        else:shutil.copy2(BASE/name,dest)
    cfg['reuse_hashes']={name:sha(OUT/name) for name in ['anchors.npy','samples_17.npz','samples_42.npz']}
    # Repeat validation includes the immutable reused inputs.
    validate_existing_contract(OUT/'protocol.json',cfg)
    engine.write(OUT/'protocol.json',cfg);engine.write(EVIDENCE/'activation.json',cfg)
    ds=MeteoDataset(plain.path,device,stats['mean'],stats['std'])
    ds.mean=np.asarray(cfg['normalization']['mean'],dtype='f4');ds.std=np.asarray(cfg['normalization']['std'],dtype='f4')
    engine.OUT=OUT;engine.EVIDENCE=EVIDENCE
    return ds,cfg


def preflight(ds,cfg,samples):
    report={};i=int(np.flatnonzero(samples['context'].sum(1)>300)[0])
    obs,req,y,mask=ds.batch(int(samples['issues'][i]),np.flatnonzero(samples['context'][i]),samples['query'][i])
    trial=copy.deepcopy(cfg);trial['arms']['baseline']={'operator':'hybrid'}
    baseline=None
    for arm in ['baseline','tp','tp_st4']:
        net=engine.build(ds,trial,arm,17)
        with torch.no_grad():initial=net(obs,req).mean
        if baseline is None:baseline=initial.clone()
        else:torch.testing.assert_close(initial,baseline,rtol=0,atol=0)
        opt=torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'])
        for _ in range(2):
            opt.zero_grad();mean_objective(net(obs,req).mean,y,mask,req.geometry,.25).backward();opt.step()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        for _ in range(5):
            opt.zero_grad()
            for _ in range(2):(mean_objective(net(obs,req).mean,y,mask,req.geometry,.25)/2).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step()
        torch.cuda.synchronize()
        report[arm]={'seconds_per_update':(time.monotonic()-start)/5,'peak_MB':torch.cuda.max_memory_allocated()/2**20,'parameters':sum(p.numel() for p in net.parameters())}
        del net,opt;torch.cuda.empty_cache()
    report['passed']=all(report[a]['seconds_per_update']<2.5*report['baseline']['seconds_per_update'] and report[a]['peak_MB']<4096 for a in ('tp','tp_st4'))
    report['scope']='disposable warmup2 + 5 accumulation2 updates; initial equivalence exact; no weights reused'
    engine.write(EVIDENCE/'preflight.json',report)
    if not report['passed']:raise RuntimeError('Preflight compute gate failed')


def selection(ds,cfg,arm,reference,reference_root):
    from research.ground_field_v2.v24_evaluate import development_units,spatial_scores,decision
    from research.ground_field_v2.refine_evaluate import macro
    from gnss_field.ground_field.statistics import calendar_block_weights
    summary={};groups=development_units(ds)
    for density in (.1,.2,.4):
        changes=[];space=[];scores={}
        for seed in cfg['seeds']:
            def read(root,name):
                with np.load(root/'mean'/f'{name}_{seed}'/'mean_evaluation.npz') as z:return dict(z)
            a=read(OUT,arm);b=read(reference_root,reference)
            for key in ('mask','origins','layouts'):np.testing.assert_array_equal(a[key],b[key])
            ix=np.array([str(k).endswith('_'+str(density)) for k in a['layouts']])
            weights=np.r_[np.ones((1,len(a['origins']))),calendar_block_weights(a['origins'],2000,7,20261210)]
            means=[np.stack([macro(x['errors'][ix,...,h],x['mask'][ix,...,h],weights) for h in (0,6)]) for x in (a,b)]
            spaces=[np.stack([spatial_scores(x['errors'][ix,...,h],x['mask'][ix,...,h],groups) for h in (0,6)]) for x in (a,b)]
            changes.append(means[0]-means[1]);space.append(spaces[0]-spaces[1]);scores[str(seed)]={arm:means[0][:,0].tolist(),reference:means[1][:,0].tolist()}
        delta=np.mean(changes,0);combined=delta.mean(0);primary=delta[1] if arm=='tp_st4' else combined
        summary[str(density)]={'scores_h0_F6_mm':scores,'delta_mm':float(combined[0]),'ci95_mm':np.quantile(combined[1:],[.025,.975]).tolist(),
            'primary_ci95_mm':np.quantile(primary[1:],[.025,.975]).tolist(),'h0_F6_delta_mm':delta[:,0].tolist(),
            'seed_primary_delta_mm':[float(d[1,0] if arm=='tp_st4' else d[:,0].mean()) for d in changes],
            'spatial_primary_ci95_mm':np.quantile(np.mean(space,0)[1] if arm=='tp_st4' else np.mean(space,axis=(0,1)),[.025,.975]).tolist()}
    p=summary['0.2'];protected=p['h0_F6_delta_mm'][:1] if arm=='tp_st4' else p['h0_F6_delta_mm']
    passed=decision(p['seed_primary_delta_mm'],p['primary_ci95_mm'],protected,[summary['0.1'],summary['0.4']])
    result={'arm':arm,'reference':reference,'passed':passed,'by_density':summary,'scope':'2019 development,all registered stations with valid labels; not independent test'}
    engine.write(EVIDENCE/f'selection_{arm}.json',result);return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args()
    if (EVIDENCE/'completion.json').exists():
        from research.ground_field_v2.v25_probability import publish_results
        publish_results();return
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ds,cfg=prepare();samples={}
    for seed in cfg['seeds']:
        with np.load(OUT/f'samples_{seed}.npz') as z:samples[seed]=dict(z)
    if not (EVIDENCE/'preflight.json').exists():preflight(ds,cfg,samples[17])
    elif not json.loads((EVIDENCE/'preflight.json').read_text())['passed']:raise RuntimeError('Preflight failed')
    if args.preflight_only:return
    status={'status':'RUNNING','pid':os.getpid(),'started_unix':time.time(),'completed':[]}
    try:
        winner='hybrid';winner_root=BASE
        for arm in cfg['arms']:
            for seed in cfg['seeds']:
                status.update(stage='mean',arm=arm,seed=seed);engine.write(OUT/'campaign_status.json',status)
                engine.train(ds,cfg,arm,seed,samples[seed]);status['completed'].append(f'{arm}_{seed}')
            result=selection(ds,cfg,arm,winner,winner_root)
            if not result['passed']:break
            winner=arm;winner_root=OUT
        status.update(status='MEAN_COMPLETE',stage='probability_pending',winner=winner,winner_root=str(winner_root))
        engine.write(OUT/'campaign_status.json',status);engine.write(EVIDENCE/'mean_selection.json',status)
        from research.ground_field_v2.v25_probability import run_probability
        run_probability(ds,cfg,status)
    except BaseException as exc:
        status.update(status='STOPPED',error=repr(exc));engine.write(OUT/'campaign_status.json',status);raise


if __name__=='__main__':
    import sys
    if '--preflight-only' in sys.argv:main()
    else:
        from research.ground_field_v2.v25_launch import guarded_main
        guarded_main()
