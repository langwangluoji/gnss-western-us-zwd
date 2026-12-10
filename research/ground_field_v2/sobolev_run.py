"""Paired convergent S1a campaign, isolated from historical runs and the pilot."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import torch
from gnss_field.ground_field.data import sha
from research.ground_field_v2 import v22_run as engine
from research.ground_field_v2.sobolev_trial import validate_existing_contract

ROOT = engine.ROOT
BASE = engine.OUT
OUT = ROOT/'artifacts/ground_field_v2/refinement_v3_sobolev/convergence_s1a'
EVIDENCE = ROOT/'experiments/us/20261210_ground_field_v23_s1a'


def prepare():
    ds, base = engine.load()
    cfg = copy.deepcopy(base)
    cfg.update(version='2.3-s1a', seeds=[17,42], mean_max_updates=16000,
               mean_min_updates=10000, mean_patience=3, mean_min_delta_mm=.05,
               mean_eval_every=1000, mean_microbatches=2,
               arms={'hole_ctrl': {'operator':'latent'}, 's1a': {'operator':'latent'}},
               hole_arms=['hole_ctrl','s1a'], spatial_loss_weights={'s1a':.25},
               user_scope='2026-12-10: convergence for S1a and paired control; no S1b/S2/S3',
               initialization='fresh seed17/42, never resume pilot',
               evaluation='2019 development only; 2020/test locked',
               source_hashes={str(p.relative_to(ROOT)):sha(p) for p in
                   [Path(__file__),Path(engine.__file__),*sorted((ROOT/'src/gnss_field/ground_field').glob('*.py'))]})
    validate_existing_contract(OUT/'protocol.json',cfg)
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ['anchors.npy','samples_17.npz','samples_42.npz']:
        dest=OUT/name
        if dest.exists():
            if sha(dest)!=sha(BASE/name): raise ValueError('Historical schedule/domain mismatch')
        else: shutil.copy2(BASE/name,dest)
    engine.write(OUT/'protocol.json',cfg);engine.write(EVIDENCE/'activation.json',cfg)
    engine.OUT=OUT;engine.EVIDENCE=EVIDENCE
    return ds,cfg


def summarize(cfg):
    from research.ground_field_v2.v22_evaluate import macro,calendar_block_weights
    differences=[];table={}
    for seed in cfg['seeds']:
        arrays={}
        for arm in cfg['arms']:
            folder=OUT/'mean'/f'{arm}_{seed}'
            with np.load(folder/'mean_evaluation.npz') as f: arrays[arm]={k:f[k] for k in f.files}
        a,b=arrays['s1a'],arrays['hole_ctrl']
        for key in ('origins','layouts','mask'):np.testing.assert_array_equal(a[key],b[key])
        ix=np.array([str(k).endswith('_0.2') for k in a['layouts']])
        w=np.r_[np.ones((1,len(a['origins']))),calendar_block_weights(a['origins'],2000,7,20261210)]
        scores={arm:np.stack([macro(x['errors'][ix,...,h],x['mask'][ix,...,h],w) for h in (0,6)]) for arm,x in arrays.items()}
        differences.append(scores['s1a']-scores['hole_ctrl'])
        table[str(seed)]={arm:{'h0':float(s[0,0]),'F6':float(s[1,0])} for arm,s in scores.items()}
    delta=np.mean(differences,axis=0);primary=delta.mean(0)
    ci=np.quantile(primary[1:],[.025,.975]);seed_delta=[float(x[:,0].mean()) for x in differences]
    result={'population':'2019 development, 180 origins,20% three layouts; all densities in per-run files',
            'scores_mm':table,'seed_composite_delta_mm':seed_delta,
            'h0_F6_delta_mm':delta[:,0].tolist(),'composite_delta_mm':float(primary[0]),
            'synchronous_7day_CI95_mm':ci.tolist(),'comparisons':1,
            'accepted':bool(all(x<0 for x in seed_delta) and ci[1]<0 and max(delta[:,0])<=.1)}
    engine.write(EVIDENCE/'comparison.json',result)
    return result


def publish():
    def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    try:
        if git('diff','--cached','--name-only'): raise RuntimeError('Existing staged changes')
        branch=git('branch','--show-current')
        if branch!='codex/data-compaction-20261127': raise RuntimeError('Branch changed')
        git('add','--',str(EVIDENCE.relative_to(ROOT)))
        if git('diff','--cached','--name-only'):git('commit','-m','research: archive converged S1a paired campaign')
        git('push','origin',branch)
        head=git('rev-parse','HEAD');remote=git('ls-remote','origin','refs/heads/'+branch).split()[0]
        engine.write(OUT/'publication.json',{'status':'SYNCED' if head==remote else 'MISMATCH','head':head,'remote':remote})
    except Exception as exc:engine.write(OUT/'publication.json',{'status':'FAILED','error':str(exc)})


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ds,cfg=prepare()
    if (EVIDENCE/'completion.json').exists():
        print('Already complete; retry publication only',flush=True);publish();return
    status={'status':'RUNNING','pid':os.getpid(),'started_unix':time.time(),'completed':[]}
    try:
        for arm in cfg['arms']:
            for seed in cfg['seeds']:
                status.update(arm=arm,seed=seed);engine.write(OUT/'campaign_status.json',status)
                with np.load(OUT/f'samples_{seed}.npz') as f:samples={k:f[k] for k in f.files}
                engine.train(ds,cfg,arm,seed,samples)
                status['completed'].append(f'{arm}_{seed}')
        result=summarize(cfg)
        status.update(status='COMPLETE',finished_unix=time.time(),comparison=result)
        engine.write(OUT/'campaign_status.json',status);engine.write(EVIDENCE/'completion.json',status)
        publish()
    except BaseException as exc:
        status.update(status='STOPPED',error=repr(exc));engine.write(OUT/'campaign_status.json',status);raise


if __name__=='__main__':main()
