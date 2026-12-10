"""Finite v2.4 core experiment, selection, calibration and diagnostics."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from gnss_field.ground_field.data import sha
from gnss_field.ground_field.refinement import draw_indices
from gnss_field.ground_field.sobolev import mean_objective
from research.ground_field_v2 import v22_run as engine
from research.ground_field_v2.sobolev_trial import validate_existing_contract

ROOT=engine.ROOT
BASE=ROOT/'artifacts/ground_field_v2/refinement_v2'
OUT=ROOT/'artifacts/ground_field_v2/refinement_v4_backbone'
EVIDENCE=ROOT/'experiments/us/20261210_ground_field_v24_backbone'


def prepare():
    engine.OUT=BASE
    ds,base=engine.load()
    cfg=copy.deepcopy(base)
    cfg.update(version='2.4',seeds=[17,42],mean_max_updates=40000,mean_microbatches=2,
               warmup=500,mean_min_updates=20000,late_patience=True,mean_patience=4,
               mean_min_delta_mm=.03,mean_eval_every=1000,
               arms={'latent':{'operator':'latent'},'hybrid':{'operator':'hybrid'}},
               hole_arms=['latent','hybrid'],spatial_loss_weights={'latent':.25,'hybrid':.25},
               selection={'density_noninferiority_mm':.15,'density_point_tolerance_mm':.1,
                          'primary_horizon_tolerance_mm':.1,'resamples':2000},
               user_scope='approved rev2 core 2 arms x 2 seeds; final probability and diagnostics; no automatic stage2',
               normalization_source='v2.2 training-only unchanged',
               climatology_coefficients=np.load(engine.OLD/'climatology.npy').tolist(),
               climatology_sha256=sha(engine.OLD/'climatology.npy'),
               source_hashes={str(p.relative_to(ROOT)):sha(p) for p in
                   [Path(__file__),Path(engine.__file__),Path(__file__).with_name('v24_evaluate.py'),
                    Path(__file__).with_name('v22_evaluate.py'),Path(__file__).with_name('refine.py'),
                    Path(__file__).with_name('refine_evaluate.py'),Path(__file__).with_name('run.py'),
                    *sorted((ROOT/'src/gnss_field/ground_field').glob('*.py'))]})
    validate_existing_contract(OUT/'protocol.json',cfg)
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/'anchors.npy'
    if dest.exists():
        if sha(dest)!=sha(BASE/'anchors.npy'):raise ValueError('Anchor mismatch')
    else:shutil.copy2(BASE/'anchors.npy',dest)
    engine.write(OUT/'protocol.json',cfg);engine.write(EVIDENCE/'activation.json',cfg)
    engine.OUT=OUT;engine.EVIDENCE=EVIDENCE
    return ds,cfg


def schedule(ds,cfg,seed):
    path=OUT/f'samples_{seed}.npz'
    if not path.exists():
        rng=np.random.default_rng(seed);n=cfg['mean_max_updates']*2
        context=np.zeros((n,len(ds.geometry['train'])),bool);query=np.empty((n,cfg['queries']),np.int32)
        issues=np.empty(n,np.int64);apply=np.empty(n,bool);centre=np.zeros(n,np.int16)
        stop=int(np.datetime64('2019-01-01','h').astype('i8'))-7
        for i in range(n):
            c,q=draw_indices(cfg['split'],rng,ds.geometry['train_groups'],queries=cfg['queries'])
            context[i,c]=True;query[i]=q;issues[i]=rng.integers(ds.hours[0]+167,stop+1)
            hr=np.random.default_rng(seed*100000+i);apply[i]=hr.random()<.3
            if apply[i]:centre[i]=hr.integers(len(q))
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,context=context,query=query,issues=issues,hole_apply=apply,hole_query=centre);tmp.replace(path)
    digest=sha(path);receipt=EVIDENCE/f'samples_{seed}.json'
    if receipt.exists() and json.loads(receipt.read_text())['sha256']!=digest:raise ValueError('Schedule mismatch')
    engine.write(receipt,{'sha256':digest,'microbatches':80000,'hole_sequence_frozen':True})
    with np.load(path) as f:return {k:f[k] for k in f.files}


def preflight(ds,cfg,samples):
    path=EVIDENCE/'preflight.json'
    if path.exists():return
    report={};index=int(np.flatnonzero(samples['context'].sum(1)>300)[0])
    c=np.flatnonzero(samples['context'][index]);q=samples['query'][index]
    obs,req,y,mask=ds.batch(int(samples['issues'][index]),c,q)
    shared=None
    for arm in cfg['arms']:
        net=engine.build(ds,cfg,arm,17)
        if shared is None:shared={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        else:
            for k,v in shared.items():torch.testing.assert_close(v,net.state_dict()[k].cpu(),rtol=0,atol=0)
        opt=torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'],weight_decay=.01)
        for warm in range(2):
            opt.zero_grad();mean_objective(net(obs,req).mean,y,mask,req.geometry,.25).backward();opt.step()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        for _ in range(5):
            opt.zero_grad()
            for micro in range(2):
                loss=mean_objective(net(obs,req).mean,y,mask,req.geometry,.25)
                (loss/2).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step()
        torch.cuda.synchronize()
        report[arm]={'registered_parameters':sum(p.numel() for p in net.parameters()),
                     'mean_gradient_parameters':sum(p.numel() for p in net.parameters() if p.grad is not None),
                     'seconds_per_update':(time.monotonic()-start)/5,
                     'peak_allocated_MB':torch.cuda.max_memory_allocated()/2**20,
                     'finite_loss':bool(torch.isfinite(loss)),'queries':len(q),'conditions':len(c)}
        prediction=net(obs,req)
        parameters=list(net.parameters())
        reachable=torch.autograd.grad(prediction.mean.sum()+prediction.factor.sum()+prediction.diagonal_std.sum(),parameters,allow_unused=True)
        report[arm]['forward_graph_parameters']=sum(p.numel() for p,g in zip(parameters,reachable) if g is not None)
        report[arm]['forward_graph_definition']='parameters connected to mean, factor or diagonal outputs'
        del prediction,reachable,parameters,loss
        del net,opt;torch.cuda.empty_cache()
    report['scope']='disposable warmup2 + 5 updates with accumulation2; no preflight weights reused'
    report['shared_initialization_exact']=True
    engine.write(path,report)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ds,cfg=prepare()
    # Bind the legacy evaluation functions only after the isolated directory is set.
    from research.ground_field_v2 import v22_evaluate as ev
    ev.OUT=OUT;ev.EVIDENCE=EVIDENCE
    from research.ground_field_v2 import v24_evaluate as audit
    if (EVIDENCE/'completion.json').exists():audit.publish();return
    samples={s:schedule(ds,cfg,s) for s in cfg['seeds']}
    preflight(ds,cfg,samples[17])
    if args.preflight_only:return
    status={'status':'RUNNING','pid':os.getpid(),'started_unix':time.time(),'completed':[]}
    try:
        for arm in cfg['arms']:
            for seed in cfg['seeds']:
                status.update(stage='mean',arm=arm,seed=seed);engine.write(OUT/'campaign_status.json',status)
                engine.train(ds,cfg,arm,seed,samples[seed]);status['completed'].append(f'{arm}_{seed}')
        selection=audit.select(ds,cfg);winner=selection['winner']
        status.update(stage='probability',winner=winner);engine.write(OUT/'campaign_status.json',status)
        ev.final_probability(ds,cfg,winner)
        status['stage']='diagnostics';engine.write(OUT/'campaign_status.json',status)
        for arm in cfg['arms']:audit.diagnostics(ds,cfg,arm)
        audit.finish(cfg,status,selection)
        status.update(status='COMPLETE',stage='archived',finished_unix=time.time())
        engine.write(OUT/'campaign_status.json',status);engine.write(EVIDENCE/'completion.json',status)
        audit.publish()
    except BaseException as exc:
        status.update(status='STOPPED',error=repr(exc));engine.write(OUT/'campaign_status.json',status);raise


if __name__=='__main__':main()
