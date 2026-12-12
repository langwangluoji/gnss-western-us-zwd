"""Replay only the frozen pure-ZWD Hybrid, retaining reduced variances locally."""
import json
import numpy as np
import torch
from research.ground_field_v2.rolling_run import (
    ROOT, DATA, OUT, TERMINAL, V5, EVIDENCE, RollingDataset, load_models,
    check_assets, pair_panel, sha, write, atomic_npz)

DEST = ROOT/'experiments/us/20261212_frozen_four'
CACHE = DATA.parent/'frozen_four'
START = np.arange(0, 8784-6, 6)


def read(path):
    return json.loads(path.read_bytes())


def var(f, d):
    return (f*f).sum(-1)+d


def contrasts(f, d, a, b):
    # Last time axis before rank has endpoints h0, F6.
    marginal = var(f, d*d)
    diff = f[a]-f[b]
    noise = d[a]**2+d[b]**2
    single = var(diff, noise)
    double = var(diff[:, 1]-diff[:, 0], noise.sum(1))
    return marginal, single, double


def verify():
    rng = np.random.default_rng(42)
    f = rng.normal(size=(4, 5))
    d = rng.random(4)
    dense = f@f.T+np.diag(d*d)
    m,s,t = contrasts(f.reshape(2,2,5),d.reshape(2,2),[0],[1])
    np.testing.assert_allclose(m.ravel(),np.diag(dense))
    for c,v in zip(np.array([[1,0,-1,0],[0,1,0,-1],[-1,1,1,-1]]),[*s[0],t[0]]):
        np.testing.assert_allclose(c@dense@c,v)


@torch.inference_mode()
def run():
    verify()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    manifest = read(EVIDENCE[2020]/'E5_FREEZE_MANIFEST.json')
    check_assets(manifest)
    for n,digest in read(TERMINAL/'ready.json')['files'].items():
        assert sha(TERMINAL/n)==digest
    cfg = read(V5/'protocol.json')
    ds = RollingDataset(DATA,cfg,2020,terminal=TERMINAL)
    nets = load_models({'models':{k:v for k,v in manifest['models'].items()
                                   if k.startswith('v24_hybrid_')}},'cuda')
    a,b,bins = pair_panel(ds.geometry['test'])
    CACHE.mkdir(exist_ok=True)
    assert len(START)==1463 and len(nets)==2
    records = []
    for key,context in manifest['layouts'].items():
        if not key.endswith('_0.2'):
            continue
        path = OUT[2020]/key
        done = read(path/'complete.json')
        for col,arr in zip(['pair_a','pair_b','pair_strata'],[a,b,bins]):
            np.testing.assert_array_equal(done[col],arr)
        for name,(base,prob) in nets.items():
            file = name+'.npy'
            assert sha(path/file)==done['files'][file]
            ref = np.load(path/file,mmap_mode='r')
            values = []
            delta = 0.
            for i,offset in enumerate(START):
                obs,req = ds.observations(int(ds.year_hours[offset]),context)
                pred = base(obs,req)
                mu = pred.mean[0].cpu().numpy().reshape(-1,7)*ds.std[0]+ds.mean[0]
                np.testing.assert_allclose(mu,ref[offset+6],rtol=0,atol=.001)
                delta = max(delta,float(abs(mu-ref[offset+6]).max()))
                f,d = prob.distribution(pred.features)
                f = f[0].cpu().numpy().reshape(len(mu),7,64)[:,[0,6]]*ds.std[0]
                d = d[0].cpu().numpy().reshape(len(mu),7)[:,[0,6]]*ds.std[0]
                values.append(contrasts(f,d,a,b))
                if i%500==0:
                    print(key,name,i,delta,flush=True)
            arrays = dict(zip(['marginal','single','double'],map(np.stack,zip(*values))))
            assert all(np.isfinite(v).all() and v.min()>0 for v in arrays.values())
            target = CACHE/f'{key}_{name}.npz'
            atomic_npz(target,arrays)
            records.append(dict(layout=key,name=name,windows=len(values),max_delta_mm=delta,
                                sha256=sha(target),mean_sha256=sha(path/file)))
    assert len(records)==6
    write(DEST/'replay.json',records)


if __name__ == '__main__':
    run()
