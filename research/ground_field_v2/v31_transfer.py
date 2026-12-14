"""Run with PYTHONPATH=src;. and argument large. No fitting on 2019."""
from research.ground_field_v2.v31_terrain import *
from research.ground_field_v2 import v31_signal
from pathlib import Path

report = Path("experiments/us/20261214_v31_transfer")
weights = cache.parent / "tongji_v3/v31_results"
reps = defaultdict(list)
scores, strata, decomposition = [], [], []
assert max(td)+6 < np.datetime64("2020-01-01","h").astype(int)
dem = np.load(cache.parent/"dem_v1/terrain_sidecar.npz")
relief = dem["dev"][:,9+2]
assert dem["fields"][11] == "relief_5"
ok = dem["dev_support"][:,1].astype(bool)


def test_density(den):
    ks = [k for k in layouts if k.endswith(str(den))]
    assert len(ks)==3
    p = pack(ks, dg, td)
    md = meteo(ks, dg, td)
    masks5 = {"cool24":md[...,2]<=-6, "pressure6":abs(md[...,5])>=4,
              "rough5":np.broadcast_to(ok & (relief>=200),md.shape[:-1]),
              "flat5":np.broadcast_to(ok & (relief<50),md.shape[:-1])}
    for seed in seeds:
        ar = np.load(folder(seed)/"errors.npz")
        assert np.array_equal(ar["origins"],td) and list(ar["layouts"]) == list(layouts)
        e = np.stack([errors(seed,k,True) for k in ks]).astype(float)
        for radius in [0,10,50]:
            i,j,d = pairs(dg,radius)
            x = e[:,:,i]-e[:,:,j] if radius else e
            if radius:
                a,b = e[:,:,i], e[:,:,j]
                for h in range(7):
                    y,z = a[...,h], b[...,h]
                    m = np.isfinite(y+z)
                    y,z = y[m],z[m]
                    pooled = np.mean((y*y+z*z)/2)
                    common = np.mean(((y+z)/2)**2)
                    diff = np.mean((y-z)**2)
                    assert np.isclose(common+diff/4,pooled)
                    decomposition.append(dict(seed=seed,density=den,radius=radius,h=h,
                        count=len(y),pairs=np.isfinite(x[...,h]).any((0,1)).sum(),
                        common_ms=common,endpoint_ms=pooled,relative_ms=diff,
                        corr=np.corrcoef(y,z)[0,1],rmse=np.sqrt(diff)))
        for arm in [-1,0,3,14,10]:
            loss, coverage, width = {},{},{}
            for fold in range(6):
                net = Head(arm).cuda().eval()
                net.load_state_dict(torch.load(weights/str(seed)/f"fold{fold}_arm{arm}.pt",
                                               weights_only=True,map_location="cpu"))
                A = infer(net,p,e.shape)
                v = (A[...,:5].astype(float)**2).sum(-1)
                for radius in [0,10,50]:
                    i,j,d = pairs(dg,radius)
                    x = e[:,:,i]-e[:,:,j] if radius else e
                    if radius:
                        u,w = A[...,8][:,:,i],A[...,8][:,:,j]
                        r = (u*u+w*w)/2
                        cov = sum(A[...,m][:,:,i]*A[...,m][:,:,j]*u*w/r*
                            np.exp(-d[:,None]/(ell*np.sqrt(r))) for m,ell in enumerate(ranges))
                        var = v[:,:,i]+v[:,:,j]
                        sd = np.sqrt((var-2*cov).clip(.0001))
                    else:
                        sd = np.sqrt(v)
                    for label,s in [(str(arm),sd)]+([("diag",np.sqrt(var))] if radius and arm==10 else []):
                        key = label,radius
                        assert np.isfinite(s).all()
                        loss[key] = loss.get(key,0)+crps(x,s)/6
                        coverage[key] = coverage.get(key,0)+np.where(np.isfinite(x),abs(x)<=1.644854*s,np.nan)/6
                        width[key] = width.get(key,0)+np.where(np.isfinite(x),3.289708*s,np.nan)/6
            print(den,seed,arm,flush=True)
            for (label,radius),val in loss.items():
                meta = dict(model=label,seed=seed,density=den,radius=radius)
                key = label,radius
                for h in range(7):
                    scores.append(dict(**meta,h=h,crps=np.nanmean(val[...,h]),
                        coverage=np.nanmean(coverage[key][...,h]),width=np.nanmean(width[key][...,h])))
                if den==0.2:
                    reps[key].append((np.nansum(val,0),np.isfinite(val).sum(0)))
                    i,j,d = pairs(dg,radius)
                    for subset,m in masks5.items():
                        take = m[:,:,i]&m[:,:,j] if radius else m
                        sub = np.where(take[...,None],val,np.nan)
                        if np.isfinite(sub).any():
                            strata.append(dict(**meta,subset=subset,n=np.isfinite(sub).any((0,1,3)).sum(),
                                origins=np.isfinite(sub).any((0,2,3)).sum(),crps=np.nanmean(sub)))
    for name,rows in [('scores',scores),('subsets',strata),('errors',decomposition)]:
        pd.DataFrame(rows).to_csv(report/(name+'.csv'),index=False)


if __name__=="__main__":
    with threadpool_limits(2):
        for den in [.2,.1,.4]:
            test_density(den)
            if den==.2:
                v31_signal.dest=report
                v31_signal.bootstrap(reps,[("10",k) for k in ["-1","0","3","14"]]+[("0","-1")])
