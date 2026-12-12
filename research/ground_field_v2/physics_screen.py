"""Internal paired screen. Run from repository root."""
import json
import sys

shared = "--shared" in sys.argv
graph = "--graph" in sys.argv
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
    forecasts = {}
    def evaluate(name):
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
        forecasts[name] = pred
        return metrics(pred,truth)

    def metrics(pred,truth):
        e,f = (pred-truth).transpose(2,0,1)
        delta = truth[:,:,1]-truth[:,:,0]
        def pair(i,j):
            diff = lambda x: score(x[:,i]-x[:,j])
            return dict(h0=diff(e),f6=diff(f),change=diff(f-e),zero_change=diff(delta))
        return dict(h0=score(e),f6=score(f),change=score(f-e),
                    pairs={k:pair(*ij) for k,ij in edges.items()})

    features.extend([spatial(0,0,weights[0]*np.exp(-.5*(dz/.6)**2)),
                     z[q]-spatial_height(raw,weights[0],c)])
    for lo,hi in [(1,3),(4,23)]:
        features.extend(spatial(lo,hi,w) for w in weights)
    features.extend([features[10]*now,features[10]*(now-features[11]),
                     features[10]*(now-features[13])])
    base = features.copy()
    if graph:
        result = {}
        m = valid[times]
        level = np.nan_to_num(raw[times])
        lag = raw[times-6]
        change = np.where(m & np.isfinite(lag), level-lag, 0.)
        def read(v,w):
            return (v@w.T)/np.maximum(m.astype(float)@w.T,1e-14)
        local = 1/(r*r+25)
        broad = weights[1]
        # Local and regional interpolation of changes are available to all arms.
        direct = base+[read(change,local),read(change,broad)]
        def message(randomize=False,uniform=False):
            dd = d[np.ix_(c,c)]
            if randomize:
                perm = np.random.default_rng(92).permutation(len(c))
                dd = dd[np.ix_(perm,perm)]
            w = 1/(dd*dd+25)
            if uniform: w.fill(1.)
            np.fill_diagonal(w,0)
            assert not w.diagonal().any()
            active = m & ((m.astype(float)@w.T)>0)
            return [np.where(active,v-read(v,w),0) for v in (level,change)]
        real = message(False)
        fake = message(True)
        for kind,msg in [('direct',[]),('shuffled',fake),('uniform',message(uniform=True)),('graph',real)]:
            features[:] = direct+[read(v,w) for v in msg for w in (local,broad)]
            result[kind] = evaluate(kind)
        # Spatial detail selector uses only observed six-hour change disagreement.
        disagreement = read(np.abs(real[1]),local)
        gate = disagreement/(disagreement+10)
        contrast = [read(v,local)-read(v,broad) for v in (level,change,*real)]
        for name,gating in [('control',np.broadcast_to(np.sin(hours[times,None]*2*np.pi/24),gate.shape)),('adaptive',gate)]:
            features[:] = direct+[read(v,w) for v in real for w in (local,broad)]
            features.extend(gating*v for v in contrast)
            result[name] = evaluate(name)
        return result
    result = {'base':evaluate('base')}
    m = valid[times]
    w = weights[0]
    den = np.maximum(m.astype(float)@w.T,1e-14)
    def avg(v):
        return (np.nan_to_num(v)@w.T)/den
    level = np.nan_to_num(raw[times])
    exp2 = (level@(w*np.exp(-dz/2)).T)/den
    height = [exp2-now]
    tc,pc = tp[times[:,None],c].transpose(2,0,1)
    assert np.all(np.isfinite(tc[m]) & np.isfinite(pc[m]))
    tc = np.where(m,tc,0)
    pc = np.where(m,pc,0)
    temp = avg(tc)
    press = avg(pc)
    tfeat = [temp,temp*features[10],temp*now]
    pfeat = [press,press*features[10],press*now]
    trends = []
    for j,v in enumerate((tc,pc)):
        past = tp[(times-6)[:,None],c,j]
        trends.append(avg(np.where(m & np.isfinite(past),v-past,0)))
    coastfeat = [np.broadcast_to(coast[q],now.shape),coast[q]*now]
    # First-order change of exp(-dz/H) around H=2 km.
    sensitivity = (level@(w*np.exp(-dz/2)*dz/4).T)/den
    dynamic = [sensitivity,sensitivity*(temp-280),sensitivity*(press-900)]
    combined = height+tfeat+pfeat+trends+coastfeat
    for name,extra in dict(exp2=height,T=tfeat,P=pfeat,TP=tfeat+pfeat,
                           TP6=tfeat+pfeat+trends,coast=coastfeat,
                           all_aux=combined,scale=combined+[sensitivity],dynamic=combined+dynamic).items():
        features[:] = base+extra
        result[name] = evaluate(name)
    if shared:
        truth = target[len(train):,len(qfit):]
        for ref in ('TP','TP6'):
            # One common offset for both leads, preserving the reference increment.
            direct = forecasts[ref]
            shift = forecasts['dynamic'][:,:,:1]-direct[:,:,:1]
            corrected = direct+shift
            assert np.allclose(np.diff(corrected,axis=2),np.diff(direct,axis=2),atol=1e-10)
            result['shared_'+ref] = metrics(corrected,truth)
    return result


def spatial_height(raw,w,c):
    m = np.isfinite(raw[times]).astype(float)
    return ((m*z[c])@w.T)/np.maximum(m@w.T,1e-14)


import csv
with (data/'split.csv').open(encoding='utf-8-sig') as f:
    mapping = {r['station']:float(r['coast_km']) for r in csv.DictReader(f)}
coast = np.log1p([mapping[str(i)] for i in g['train_ids'][fit]])
tp = np.load(data/'train.npy', mmap_mode='r')[:end,:,1:3][:,fit].astype(float)
coverage = np.isfinite(y)&np.isfinite(tp).all(2)
audit = dict(valid=int(np.isfinite(y).sum()),joint=int(coverage.sum()),
             stations=int(coverage.any(0).sum()),potential=int(y.size))
print(audit,flush=True)
with threadpool_limits(2):
    out = {}
    for seed in (17,42,73):
        candidates = np.random.default_rng(seed).permutation(order[480:])
        for n in (91,182,363):
            out[f'{seed}_{n}'] = run(candidates[:n])
            print(seed,n,flush=True)
Path('experiments/us/20261212_station_graph/scores.json' if graph else 'experiments/us/20261212_v3_design/shared.json' if shared else 'experiments/us/20261212_physics_screen/scores.json').write_text(
    json.dumps(dict(audit=audit,results=out),indent=1,allow_nan=False),encoding='utf8')
