"""Ground Field 2.6: finite development-only campaign. Run with PYTHONPATH=src."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
import msvcrt
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from gnss_field.ground_field import sobolev
from gnss_field.ground_field.v26 import EvolutionField, mixed_objective
from gnss_field.ground_field.refinement import CalibratedField
from gnss_field.ground_field.data import sha
from research.ground_field_v2 import v22_run as engine, v22_evaluate as ev
from research.ground_field_v2.v22_run import ROOT, write
from research.ground_field_v2.frozen_four_scores import arrivals
from research.ground_field_v2.rolling_probability import pair_panel

V4 = ROOT/'artifacts/ground_field_v2/refinement_v4_backbone'
OLD = ROOT/'experiments/us/20261210_ground_field_v24_backbone'
WORK = V4.parent/'v26_evolution'
E = ROOT/'experiments/us/20261212_ground_field_v26'
ARMS = ['m1','m2','m3']
SEEDS = [17,42]


def read(p):
    return json.loads(p.read_bytes())


def setup():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    engine.OUT = V4
    ds,cfg = engine.load()
    engine.OUT = ev.OUT = WORK
    engine.EVIDENCE = ev.EVIDENCE = E
    hashes = {}
    assert cfg['mean_max_updates']==40000 and cfg['mean_microbatches']==2
    assert len(cfg['split']['fit'])==908 and len(cfg['split']['calibration'])==120
    for file in ['anchors.npy','samples_17.npz','samples_42.npz']:
        digest = sha(V4/file)
        expected = cfg['anchors_sha256'] if file=='anchors.npy' else read(OLD/(file[:-4]+'.json'))['sha256']
        assert digest==expected
        if not (WORK/file).exists():
            shutil.copyfile(V4/file,WORK/file)
        assert sha(WORK/file)==digest
        hashes[file] = digest
    for seed in SEEDS:
        folder = V4/'mean'/f'hybrid_{seed}'
        assert sha(folder/'best.pt')==read(folder/'complete.json')['best_checkpoint_sha256']
        hashes[f'baseline_{seed}'] = sha(folder/'mean_evaluation.npz')
    files = [Path(__file__),Path(engine.__file__),Path(ev.__file__),E/'DESIGN.md',V4/'protocol.json',
             *sorted((ROOT/'src/gnss_field/ground_field').glob('*.py'))]
    hashes.update({str(p.relative_to(ROOT)):sha(p) for p in files})
    contract = dict(inputs=hashes,seeds=SEEDS,arms=ARMS,year=2019,max_steps=40000,
                    optional_combo=1,probability='winner only',terminal=False)
    if (E/'activation.json').exists() and read(E/'activation.json')!=contract:
        raise ValueError('Preserve the existing campaign')
    write(E/'activation.json',contract)
    cfg['arms'] = {'hybrid':{'operator':'hybrid'}}
    cfg['hole_arms'] = []
    cfg['spatial_loss_weights'] = {}
    for arm in ARMS:
        register(cfg,arm)
    return ds,cfg


def register(cfg,arm):
    cfg['arms'][arm] = dict(operator='hybrid',mechanisms=arm.split('_'))
    cfg['hole_arms'].append(arm)
    cfg['spatial_loss_weights'][arm] = .25


def build(ds,cfg,arm,seed):
    torch.manual_seed(seed)
    return EvolutionField(anchor_geometry=np.load(WORK/'anchors.npy'),fine_count=cfg['fine_count'],
                          **cfg['arms'][arm]).to(ds.device)


def preflight(ds,cfg):
    with np.load(WORK/'samples_17.npz') as data:
        i = int(np.argmax(data['context'].sum(1)))
        obs,req,y,mask = ds.batch(int(data['issues'][i]),np.flatnonzero(data['context'][i]),data['query'][i])
    ref = engine.build(ds,cfg,'hybrid',17).eval()
    initial = ref(obs,req)
    report = {}
    for arm in [*ARMS,'m1_m2']:
        if arm not in cfg['arms']:
            register(cfg,arm)
        model = build(ds,cfg,arm,17).eval()
        pred = model(obs,req)
        for attr in ['mean','factor','diagonal_std','inverse']:
            torch.testing.assert_close(getattr(pred,attr),getattr(initial,attr),atol=1e-6,rtol=0)
        objective = mixed_objective if 'm3' in arm else sobolev.mean_objective
        loss = objective(pred.mean,y,mask,req.geometry,.25)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        for module in (model.trend,model.motion):
            if module is not None:
                assert module[-1].weight.grad.abs().sum()>0
        opt = torch.optim.AdamW(model.parameters(),lr=.0003)
        opt.step()
        ids = [4,2,4]
        sub = replace(req,geometry=req.geometry[:,ids],keys=tuple(req.keys[j] for j in ids))
        with torch.no_grad():
            torch.testing.assert_close(model(obs,sub).mean,model(obs,req).mean[:,ids],atol=1e-5,rtol=1e-5)
            empty = replace(obs,station_mask=torch.zeros_like(obs.station_mask))
            assert torch.isfinite(model(empty,sub).mean).all()
            prob = CalibratedField(model,rank=64).to(ds.device).eval()
            prob.use_correlation = True
            result = prob(obs,sub)
            assert result.factor.shape==(1,21,64) and result.diagonal_std.min()>0
            torch.testing.assert_close(result.inverse[:7],result.inverse[-7:])
        report[arm] = dict(parameters=sum(p.numel() for p in model.parameters()),loss=loss.item(),
                           gradient_norm=norm.item(),passed=True)
    write(E/'preflight.json',report)
    print(report,flush=True)


def arrays(arm,seed):
    source = V4 if arm=='hybrid' else WORK
    with np.load(source/'mean'/f'{arm}_{seed}'/'mean_evaluation.npz') as z:
        return dict(z)


def compare(arm,reference):
    summary = {}
    for density in ['0.2','0.1','0.4']:
        changes = []
        for seed in SEEDS:
            a,b = arrays(arm,seed),arrays(reference,seed)
            for key in ['origins','layouts','mask']:
                np.testing.assert_array_equal(a[key],b[key])
            ix = np.array([k.endswith('_'+density) for k in a['layouts']])
            w = np.ones((1,len(a['origins'])))
            if density=='0.2':
                w = np.r_[w,ev.calendar_block_weights(a['origins'],2000,7,20261212)]
            def scores(z):
                return np.stack([ev.macro(z['errors'][ix,...,h],z['mask'][ix,...,h],w) for h in range(7)])
            changes.append(scores(a)-scores(b))
        bylead = np.mean(changes,axis=0)
        delta = bylead.mean(0)
        summary[density] = dict(delta=float(delta[0]),by_lead=bylead[:,0].tolist(),
                                seed_deltas=[float(v[:,0].mean()) for v in changes])
        if density=='0.2':
            summary[density]['ci'] = np.quantile(delta[1:],[.025,.975]).tolist()
    p = summary['0.2']
    passed = max(p['seed_deltas'])<0 and p['ci'][1]<0 and max(p['by_lead'][::6])<=.1
    passed = passed and max(summary[k]['delta'] for k in ('0.1','0.4'))<=.1
    return dict(arm=arm,reference=reference,passed=bool(passed),density=summary)



def diagnose(ds,arm,seed):
    z = arrays(arm,seed)
    idx = np.searchsorted(ds.hours,z['origins'])
    y = np.stack([ds.arrays['dev'][idx+h,:,0] for h in range(7)],-1)
    geo = ds.geometry['dev']
    score = arrivals(y,geo)
    a,b,bins = pair_panel(geo)
    a,b = a[bins==0],b[bins==0]
    delta = y[:,:,6]-y[:,:,0]
    rows = []
    for key,err,valid in zip(z['layouts'],z['errors'],z['mask']):
        np.testing.assert_array_equal(valid,np.isfinite(y))
        error = np.where(valid,err,np.nan)
        pred = y+error
        inc = pred[:,:,6]-pred[:,:,0]
        change = (inc-delta)[:,a]-(inc-delta)[:,b]
        active = abs(delta)>15
        rmse = np.sqrt(np.nansum(error**2,axis=0)/np.maximum(valid.sum(0),1))
        leads = np.nanmean(np.where(valid.any(0),rmse,np.nan),axis=0)
        rows.append(dict(arm=arm,seed=seed,layout=key,macro=leads.mean(),h0=leads[0],F6=leads[6],
                         strong_direction=(np.sign(inc[active])==np.sign(delta[active])).mean(),
                         wet=inc[delta>15].mean(),dry=inc[delta< -15].mean(),
                         near_change_rmse=np.nanmean(change**2)**.5,**score(pred)))
    return rows


def status(stage,**kwargs):
    write(WORK/'status.json',dict(stage=stage,pid=os.getpid(),timestamp=time.time(),**kwargs))


def train_arm(ds,cfg,arm):
    for seed in SEEDS:
        status('training',arm=arm,seed=seed)
        with np.load(WORK/f'samples_{seed}.npz') as archive:
            samples = dict(archive)
        objective = patch.object(sobolev,'mean_objective',mixed_objective) if 'm3' in arm else nullcontext()
        with patch.object(engine,'build',build),objective:
            engine.train(ds,cfg,arm,seed,samples)
        folder = WORK/'mean'/f'{arm}_{seed}'
        assert sha(folder/'best.pt')==read(folder/'complete.json')['best_checkpoint_sha256']


def campaign(ds,cfg):
    rows = []
    results = []
    for arm in ['hybrid',*ARMS]:
        if arm!='hybrid':
            train_arm(ds,cfg,arm)
            results.append(compare(arm,'hybrid'))
            write(E/'comparisons.json',results)
        for seed in SEEDS:
            rows.extend(diagnose(ds,arm,seed))
        pd.DataFrame(rows).to_csv(E/'diagnostics.csv',index=False)
    ranked = sorted((x for x in results if x['passed']),key=lambda x:x['density']['0.2']['delta'])
    winner = ranked[0]['arm'] if ranked else 'hybrid'
    if len(ranked)>=2:
        arm = '_'.join(sorted(x['arm'] for x in ranked[:2]))
        register(cfg,arm)
        train_arm(ds,cfg,arm)
        for seed in SEEDS:
            rows.extend(diagnose(ds,arm,seed))
        pd.DataFrame(rows).to_csv(E/'diagnostics.csv',index=False)
        results.append(compare(arm,winner))
        if results[-1]['passed']:
            winner = arm
    write(E/'selection.json',dict(winner=winner,results=results))
    if winner!='hybrid':
        status('calibration',winner=winner)
        with patch.object(ev,'build',build):
            ev.final_probability(ds,cfg,winner)
    summary = pd.DataFrame(rows)
    primary = summary[summary.layout.str.endswith('0.2')].groupby('arm')[['h0','F6','macro','strong_direction','near_change_rmse','hit45']].mean()
    primary.to_csv(E/'primary.csv')
    lines = ['# Ground Field v2.6 开发集结果','',f'按预设规则选中 {winner}。2019 开发站 180 起报，20% 三布局，种子 17、42 等权。无 2020 评价。','',
             '|模型|h0 mm|F6 mm|七时效 mm|强变化方向正确率|近站增量差 RMSE mm|三站 45° 命中率|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name,values in primary.iterrows():
        lines.append('|'+name+'|'+'|'.join(f'{x:.5f}' for x in values)+'|')
    lines.extend(['','方向指标为比例。原模型只读复用。区间用于开发筛选，不代表独立确认。',
                  '[实验设计](DESIGN.md) · [配对结果](selection.json) · [诊断明细](diagnostics.csv)'])
    (E/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(E/'completion.json',dict(winner=winner,selection_sha256=sha(E/'selection.json'),year=2019))
    status('complete',winner=winner)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight-only',action='store_true')
    args = parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'campaign.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            ds,cfg = setup()
            preflight(ds,cfg)
            if not args.preflight_only:
                campaign(ds,cfg)
        except BaseException as exc:
            status('stopped',error=repr(exc))
            raise
