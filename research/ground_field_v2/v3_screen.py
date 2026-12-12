"""Internal paired screen. Run from repository root."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

root = Path('artifacts/ground_field_v2')
data = root/'data_v1'
fit = np.array(json.loads((root/'refinement_v4_backbone/protocol.json').read_bytes())['split']['fit'])
g = np.load(data/'geometry.npz')
groups = g['train_groups'][fit]
geo = g['train'][fit,:3].astype(float)
hours = np.load(data/'hours.npy')
mid, end = np.searchsorted(hours, np.array(['2018','2019'], dtype='datetime64[h]').astype(int))
assert len(fit)==908 and end==26304 and np.all(np.diff(hours[:end])==1)
y = np.load(data/'train.npy', mmap_mode='r')[:end,:,0][:,fit].astype(float)
d = 1000*cdist(geo[:,:2],geo[:,:2])
z = geo[:,2]*3
train = np.arange(2160,mid-6,6)
test = np.arange(mid,end-6,6)
times = np.r_[train,test]
clock = np.stack([fn(hours[times]*2*np.pi/p) for p in (8766,4383,24)
                  for fn in (np.cos,np.sin)],1)
pool = np.unique(groups,return_index=True)[1]
order = np.random.default_rng(317).permutation(pool)
qfit,qtest = order[:180],order[180:480]
assert len(order)>=843
q = np.r_[qfit,qtest]
a,b = np.triu_indices(len(qtest),1)
dist = d[qtest[a],qtest[b]]
bins = [(0,10),(10,25),(25,50),(50,100)]
edges = {f'{lo}-{hi}':(a[m],b[m]) for lo,hi in bins
         for m in [(dist>lo)&(dist>=lo)&(dist<hi)]}


def score(e):
    n = np.isfinite(e).sum(0)
    ok = n>=100
    return [int(ok.sum()),float(np.sqrt(np.nansum(e[:,ok]**2,0)/n[ok]).mean()) if ok.any() else None]


def run(c):
    assert not np.intersect1d(groups[c],groups[q]).size
    r = d[np.ix_(q,c)]
    dz = z[q,None]-z[c]
    weights = [1/(r*r+25),1/(r*r+10000)]
    raw = y[:,c]
    valid = np.isfinite(raw)
    sums = [np.vstack([np.zeros(len(c)),np.cumsum(v,0)]) for v in (np.nan_to_num(raw),valid)]
    def spatial(lo,hi,w):
        s,n = [v[times-lo+1]-v[times-hi] for v in sums]
        return (s@w.T)/np.maximum(n@w.T,1e-14)
    now = spatial(0,0,weights[0])
    ok = valid[times].any(1)
    target = np.stack([y[np.ix_(times+h,q)] for h in (0,6)],2)
    target[~ok] = np.nan
    target[~np.isfinite(target).all(2)] = np.nan
    features = [now,spatial(0,0,weights[1]),np.broadcast_to(z[q],now.shape),
                *[np.broadcast_to(v[:,None],now.shape) for v in clock.T]]
    def evaluate():
        def design(rows,cols):
            return np.stack([v[rows,cols].reshape(-1) for v in features],1)
        tr,te = slice(None,len(train)),slice(len(train),None)
        u,v = slice(None,len(qfit)),slice(len(qfit),None)
        labels = target[tr,u].reshape(-1,2)
        mask = np.isfinite(labels[:,0])
        X = design(tr,u)[mask]
        mu,sd = X.mean(0),X.std(0)+1e-8
        X = (X-mu)/sd
        avg = labels[mask].mean(0)
        beta = np.linalg.solve(X.T@X+10*np.eye(X.shape[1]),X.T@(labels[mask]-avg))
        truth = target[te,v]
        pred = (((design(te,v)-mu)/sd)@beta+avg).reshape(truth.shape)
        e,f = (pred-truth).transpose(2,0,1)
        delta = truth[:,:,1]-truth[:,:,0]
        def pair(i,j):
            diff = lambda x: score(x[:,i]-x[:,j])
            return dict(h0=diff(e),f6=diff(f),change=diff(f-e),zero_change=diff(delta))
        return dict(h0=score(e),f6=score(f),change=score(f-e),
                    pairs={k:pair(*ij) for k,ij in edges.items()})
    result = {'now':evaluate()}
    features.extend([spatial(0,0,weights[0]*np.exp(-.5*(dz/.6)**2)),
                     z[q]-spatial_height(raw,weights[0],c)])
    result['height'] = evaluate()
    for lo,hi in [(1,3),(4,23),(24,167),(168,719),(720,2159)]:
        features.extend(spatial(lo,hi,w) for w in weights)
        result[str(hi+1)] = evaluate()
    # Interactions of relative height with the local level and recent anomaly.
    features[:] = features[:15]  # through 24 hours
    features.extend([features[10]*now,features[10]*(now-features[11]),
                     features[10]*(now-features[13])])
    result['interaction24'] = evaluate()
    return result


def spatial_height(raw,w,c):
    m = np.isfinite(raw[times]).astype(float)
    return ((m*z[c])@w.T)/np.maximum(m@w.T,1e-14)


with threadpool_limits(2):
    out = {}
    for seed in (17,42,73):
        candidates = np.random.default_rng(seed).permutation(order[480:])
        for n in (91,182,363):
            out[f'{seed}_{n}'] = run(candidates[:n])
            print(seed,n,flush=True)
Path('experiments/us/20261212_v3_screen/scores.json').write_text(
    json.dumps(out,indent=1,allow_nan=False),encoding='utf8')
