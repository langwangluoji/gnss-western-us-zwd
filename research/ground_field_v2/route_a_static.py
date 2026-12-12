"""A4 isolated retraining, gate-only intervention, then paired mean evaluation."""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from research.ground_field_v2 import v22_run as engine
from research.ground_field_v2.frozen_four import (DATA, TERMINAL, START, OUT, V5, ROOT, sha, read, write, RollingDataset)

V4 = DATA.parent/'refinement_v4_backbone'
SRC = ROOT/'experiments/us/20261210_ground_field_v24_backbone'
E = ROOT/'experiments/us/20261212_route_a'
WORK = DATA.parent/'route_a_static'
original = engine.build


class ConstantChannels(nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.full((128,),-.85))

    def forward(self,x):
        return self.theta.expand(*x.shape[:-1],-1)


def build(ds,cfg,arm,seed):
    model = original(ds,cfg,arm,seed)
    model.gate = ConstantChannels().to(ds.device)
    return model


def score(err):
    count = np.isfinite(err).sum(0)
    sq = np.nansum(err**2,axis=0,dtype=float)
    rmse = np.sqrt(sq/np.maximum(count,1))
    return np.nanmean(np.where(count,rmse,np.nan),axis=0)


def record(rows,year,key,seed,sta,dyn):
    assert np.array_equal(np.isfinite(sta),np.isfinite(dyn))
    for arm,err in [('static',sta),('dynamic',dyn)]:
        values = score(err)
        assert values.shape==(7,) and np.isfinite(values).all()
        rows.append(dict(year=year,layout=key,seed=seed,arm=arm,macro=values.mean(),
                         **{f'h{i}':x for i,x in enumerate(values)}))


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    WORK.mkdir(exist_ok=True)
    engine.OUT = V4
    ds,cfg = engine.load()
    engine.OUT,engine.EVIDENCE = WORK,E
    hashes = {}
    for file in ['anchors.npy','samples_17.npz','samples_42.npz']:
        digest = sha(V4/file)
        expected = cfg['anchors_sha256'] if file=='anchors.npy' else read(SRC/(file[:-4]+'.json'))['sha256']
        assert digest==expected
        hashes[file] = digest
        if not (WORK/file).exists():
            shutil.copyfile(V4/file,WORK/file)
        assert sha(WORK/file)==digest
    cfg.update(arms={'static':{'operator':'hybrid'}},hole_arms=['static'],spatial_loss_weights={'static':.25})
    activation = dict(hashes=hashes,protocol=sha(V4/'protocol.json'),design=sha(E/'DESIGN.md'),
                      source=sha(Path(__file__)),engine=sha(Path(engine.__file__)),gate='constant 128 logits',
                      seeds=[17,42],init=-.85)
    if (E/'activation.json').exists():
        assert activation==read(E/'activation.json')
    write(E/'activation.json',activation)
    engine.build = build
    rows = []
    frozen = {}
    for seed in [17,42]:
        with np.load(WORK/f'samples_{seed}.npz') as archive:
            samples = dict(archive)
        obs,req,y,mask = ds.batch(int(samples['issues'][0]),np.flatnonzero(samples['context'][0]),samples['query'][0])
        ref = original(ds,cfg,'static',seed).eval()
        test = build(ds,cfg,'static',seed).eval()
        pred = test(obs,req)
        initial = ref(obs,req)
        for attr in ['mean','factor','diagonal_std']:
            torch.testing.assert_close(getattr(pred,attr),getattr(initial,attr),atol=1e-6,rtol=0)
        pred.mean.sum().backward()
        grad = test.gate.theta.grad
        assert torch.isfinite(grad).all() and grad.abs().sum()>0
        print('verified',seed,flush=True)
        del pred,initial,ref,test
        engine.train(ds,cfg,'static',seed,samples)
        folder = WORK/'mean'/f'static_{seed}'
        frozen[str(seed)] = sha(folder/'best.pt')
        assert frozen[str(seed)]==read(folder/'complete.json')['best_checkpoint_sha256']
        with np.load(folder/'mean_evaluation.npz') as a, np.load(V4/'mean'/f'hybrid_{seed}'/'mean_evaluation.npz') as b:
            for field in ['origins','layouts','mask']:
                np.testing.assert_array_equal(a[field],b[field])
            for i,key in enumerate(a['layouts']):
                errors = [np.where(z['mask'][i],z['errors'][i],np.nan).reshape(180,-1,7) for z in (a,b)]
                record(rows,2019,key,seed,*errors)
    pd.DataFrame(rows).to_csv(E/'static_dev.csv',index=False)
    lock = dict(weights=frozen,dev=sha(E/'static_dev.csv'),activation=activation)
    if (E/'static_freeze.json').exists():
        assert lock==read(E/'static_freeze.json')
    write(E/'static_freeze.json',lock)
    for file,digest in read(TERMINAL/'ready.json')['files'].items():
        assert sha(TERMINAL/file)==digest
    replay = RollingDataset(DATA,read(V5/'protocol.json'),2020,terminal=TERMINAL)
    y = np.stack([replay.truth()[START+h] for h in range(7)],axis=-1)
    for seed in [17,42]:
        path = WORK/'mean'/f'static_{seed}'/'best.pt'
        assert sha(path)==frozen[str(seed)]
        net = build(ds,cfg,'static',seed).eval()
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cuda')['model'])
        for key,ctx in cfg['split']['layouts'].items():
            if not key.endswith('_0.2'):
                continue
            base = OUT[2020]/key
            file = f'v24_hybrid_{seed}.npy'
            assert sha(base/file)==read(base/'complete.json')['files'][file]
            dyn = np.load(base/file,mmap_mode='r')[START+6]
            with torch.inference_mode():
                sta = np.stack([net(*replay.observations(int(replay.year_hours[t]),ctx)).mean[0].cpu().numpy().reshape(-1,7)
                                for t in START])*ds.std[0]+ds.mean[0]
            record(rows,2020,key,seed,sta-y,dyn-y)
            print('2020',key,seed,flush=True)
    pd.DataFrame(rows).to_csv(E/'static_paired.csv',index=False)
    write(E/'static_completion.json',dict(groups=len(rows)//2,freeze=sha(E/'static_freeze.json')))


if __name__=='__main__':
    main()
