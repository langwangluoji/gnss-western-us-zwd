"""Exploratory temporal-scale probe, entirely inside 908 fit stations."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

root = Path('artifacts/ground_field_v2')
data = root/'data_v1'
cfg = json.loads((root/'refinement_v4_backbone/protocol.json').read_bytes())
fit = np.asarray(cfg['split']['fit'])
g = np.load(data/'geometry.npz')
geo = g['train'][fit,:3].astype(float)
groups = g['train_groups'][fit]
hours = np.load(data/'hours.npy')
start,end = np.searchsorted(hours,np.array(['2018','2019'],dtype='datetime64[h]').astype(int))
assert end==26304 and len(fit)==908 and np.all(np.diff(hours[:end])==1)
y = np.load(data/'train.npy',mmap_mode='r')[:end,:,0][:,fit].astype(float)
t = hours[:end].astype(float)
x = np.stack([np.ones(len(t))]+[fn(t*2*np.pi/period) for period in (8766,4383,24)
                                 for fn in (np.sin,np.cos)],1)
idx = np.arange(start,end-6,6)
dist = cdist(geo[:,:2],geo[:,:2])*1000
kernel = np.exp(-.5*((dist/250)**2+((geo[:,2,None]-geo[:,2])*3)**2))


def lagcorr(v,lag):
    a,b = v[lag:],v[:-lag]
    ok = np.isfinite(a)&np.isfinite(b)
    n = ok.sum(0)
    def center(z):
        z = np.where(ok,z,0.)
        return np.where(ok,z-z.sum(0)/np.maximum(n,1),0.)
    a,b = center(a),center(b)
    den = np.sqrt((a*a).sum(0)*(b*b).sum(0))
    valid = (n>=500)&(den>0)
    return [int(valid.sum()),float(np.median((a*b).sum(0)[valid]/den[valid]))]


def rmse(e):
    n = np.isfinite(e).sum(0)
    return float(np.sqrt(np.nansum(e*e,0)[n>0]/n[n>0]).mean())


def probe(layout):
    c = np.flatnonzero(np.isin(fit,layout)&(np.isfinite(y[:start]).sum(0)>=8760))
    q = np.flatnonzero(~np.isin(groups,groups[np.isin(fit,layout)]))
    # Query labels are used exclusively below for scoring in 2018.
    assert not np.intersect1d(groups[c],groups[q]).size
    w = 1/(dist[np.ix_(q,c)]**2+25)
    values = y[np.ix_(idx,c)]
    den = np.isfinite(values).astype(float)@w.T
    empty = den[:,0]==0
    den[empty] = 1.
    def interp(v):
        return (np.where(np.isfinite(values),v,0)@w.T)/den
    pred = interp(values)
    a,b = np.triu_indices(len(q),1)
    keep = (dist[q[a],q[b]]<50)&(groups[q[a]]!=groups[q[b]])
    a,b = a[keep],b[keep]
    truth = [y[np.ix_(idx+h,q)] for h in [0,6]]
    for obs in truth:
        obs[empty] = np.nan
    def evaluate(u,v):
        e,f = u-truth[0],v-truth[1]
        return [rmse(e),rmse(f),rmse(f-e),rmse(f[:,a]-f[:,b]),rmse((f-e)[:,a]-(f-e)[:,b])]
    out = dict(conditions=len(c),queries=len(q),empty=int(empty.sum()),idw=evaluate(pred,pred),background={},combined={})
    spatial = kernel[np.ix_(q,c)]@np.linalg.inv(kernel[np.ix_(c,c)]+.05*np.eye(len(c)))
    for name,m in [('constant',1),('annual_semiannual',5),('plus_daily',7)]:
        coefficients = []
        for j in c:
            ok = np.isfinite(y[:start,j])
            coefficients.append(np.linalg.lstsq(x[:start,:m][ok],y[:start,j][ok],rcond=None)[0])
        beta = np.stack(coefficients)
        avg = beta.mean(0)
        query_beta = avg + spatial@(beta-avg)
        bg = [x[idx+h,:m]@query_beta.T for h in [0,6]]
        residual = interp(values-x[idx,:m]@beta.T)
        out['background'][name] = evaluate(*bg)
        out['combined'][name] = evaluate(bg[0]+residual,bg[1]+residual)
    # Correlations only on input stations, same clocks 2016-17 vs 2018.
    z = y[:,c]
    residual = z-x@beta.T
    inc = z[6:]-z[:-6]
    out['lags'] = {h:[lagcorr(z[start-h::6],h//6),lagcorr(residual[start-h::6],h//6),
                      lagcorr(inc[start-h::6],h//6)] for h in [6,24,48,72,168,720,8760]}
    return out


with threadpool_limits(2):
    rows = {k:probe(v) for k,v in cfg['split']['layouts'].items() if k.endswith('_0.2')}
assert len(rows)==3
Path('experiments/us/20261212_ssl_review/long_memory.json').write_text(
    json.dumps(rows,indent=2,allow_nan=False),encoding='utf8')
for k,row in rows.items():
    print(k,row['conditions'],row['queries'],row['empty'])
for key in ['background','combined']:
    for name in row[key]:
        print(key,name,np.mean([r[key][name] for r in rows.values()],0).round(4))
print('idw',np.mean([r['idw'] for r in rows.values()],0).round(4))
for h in row['lags']:
    print(h,np.mean([r['lags'][h] for r in rows.values()],0)[:,1].round(4))
