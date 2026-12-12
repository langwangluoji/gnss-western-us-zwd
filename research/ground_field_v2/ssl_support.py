"""Read-only support audit. Uses the 908 fitting stations before 2019."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.distance import cdist

root = Path('artifacts/ground_field_v2')
v4 = root/'refinement_v4_backbone'
data = root/'data_v1'
cfg = json.loads((v4/'protocol.json').read_bytes())
fit = np.array(cfg['split']['fit'])
assert len(np.unique(fit)) == 908
hours = np.load(data/'hours.npy')
stop = np.searchsorted(hours, np.datetime64('2019-01-01','h').astype(int))
assert stop == 26304 and np.all(np.diff(hours[:stop]) == 1)
y = np.load(data/'train.npy',mmap_mode='r')[:stop,:,0][:,fit]
geo = np.load(data/'geometry.npz')
xy = geo['train'][fit,:2]*1000
groups = geo['train_groups'][fit]
dist = cdist(xy,xy)
edge = (dist>0)&(dist<50)&(groups[:,None]!=groups[None,:])
report = dict(hours=int(stop), fit=len(fit), observed=int(np.isfinite(y).sum()),
              near_edges=int(edge.sum()//2), stations_with_edge=int(edge.any(1).sum()),seeds={})
lookup = np.full(len(geo['train']),-1)
lookup[fit] = np.arange(len(fit))
for seed in [17,42]:
    with np.load(v4/f'samples_{seed}.npz') as z:
        ix = np.linspace(0,len(z['issues'])-1,4096,dtype=int)
        t = z['issues'][ix]-hours[0]
        q = lookup[z['query'][ix]]
    assert t.min()>=167 and t.max()+6<stop and q.min()>=0
    # Simulate an auxiliary history cutoff ending at t. The ordinary query
    # branch never receives the withheld station history.
    r = {}
    for h in [6,12,24]:
        block = np.stack([y[(t-j)[:,None],q] for j in range(h+1)],axis=-1)
        diff = block[...,0]-block[...,-1]
        ok = np.isfinite(diff)
        r[str(h)] = dict(endpoints=int(ok.sum()),potential=int(ok.size),
                         complete=int(np.isfinite(block).all(-1).sum()),
                         strong=int((abs(diff)>15).sum()),persistence_mae=float(np.nanmean(abs(diff))))
    windows = np.stack([y[(t-j)[:,None],q] for j in [18,12,6,0]],axis=-1)
    delta = np.diff(windows,axis=-1)
    r['history'] = dict(valid=int(np.isfinite(delta).sum()),potential=int(delta.size),
                        strong=int((abs(delta)>15).sum()),
                        unique_station_starts=int(np.unique(
                            ((t[:,None,None]-np.array([18,12,6]))*len(fit)+q[...,None])[np.isfinite(delta)]
                        ).size))
    good = np.isfinite(y[t[:,None],q]) & np.isfinite(y[(t+6)[:,None],q])
    a,b = np.triu_indices(q.shape[1],1)
    near = edge[q[:,a],q[:,b]] & good[:,a] & good[:,b]
    counts = near.sum(1)
    r['pairs'] = dict(mean=float(counts.mean()),median=float(np.median(counts)),
                      empty_fraction=float((counts==0).mean()),
                      active_query_fraction=float((edge[q[:,:,None],q[:,None,:]] &
                            good[:,:,None] & good[:,None,:]).any(2).sum()/good.sum()))
    report['seeds'][seed] = r
out = Path('experiments/us/20261212_ssl_review/support.json')
out.parent.mkdir(exist_ok=True,parents=True)
out.write_text(json.dumps(report,indent=2),encoding='utf8')
print(report)
