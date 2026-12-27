"""Read development labels only after both the interventions and fits are fixed."""
import numpy as np
import pandas as pd
from issue import (BASE, HERE, DEST, START, T, ST, DEV, DG, QIDX, TRAIN, MASKS, LAY,
                   masks, panel, read, digest, dump)
from domain import table
from adapt import METHODS, features, predict
from resampling import Blocks, Macro, stats

def rmse(a):
    return np.sqrt(np.nanmean(a*a))

def details(e,pairs):
    e=e.astype(float)
    u,v=pairs
    x=e[...,0]
    a=np.abs(x[np.isfinite(x)])
    return dict(n=len(a),sites=int(np.any(np.isfinite(x),axis=0).sum()),micro=rmse(x),
                mae=a.mean(),bias=np.nanmean(x),p90=np.quantile(a,.9),p95=np.quantile(a,.95),
                spatial=rmse(x[:,u]-x[:,v]),increment=rmse(np.diff(e,axis=2)))

def site(x,mask):
    ok=np.isfinite(x)&mask
    n=ok.sum(axis=0)
    r=(np.where(ok,x,0.)**2).sum(axis=0)/np.maximum(n,1)
    return int(n.sum()),np.sqrt(r[n>0]).mean() if n.any() else np.nan


def strata(x,q,ts,f,header):
    months=ts.astype("datetime64[h]").astype("datetime64[M]").astype(int)%12+1
    parts={"month":months[:,None],"distance":np.digitize(np.expm1(f[...,0]),[25,75,150]),
           "relief":np.digitize(q[:,5]*500,[100,300]),"height":np.digitize(q[:,2]*3000,[500,1500]),
           "coast":np.digitize(q[:,7]*500,[50,200]),"slope":np.digitize(f[...,7]/10,[.005,.02]),
           "height_gap":np.digitize(f[...,2]*1000,[200,500]),
           "week_pair":(ts[:,None]//24-ts.min()//24)//14}
    for key,a in parts.items():
        for i in np.unique(a):
            n,score=site(x,a==i)
            if n>0:
                yield dict(**header,group=key,bin=i,n=n,macro=score)


def maskstats(sel,keep,q,l):
    assert keep.all()
    rows=[]
    for k,name in enumerate(MASKS):
        g=TRAIN[sel[:,k]]
        v=(g[...,:2]-q[None,:,None,:2])*1000
        d=np.linalg.norm(v,axis=-1)
        z=abs(g[...,2]-q[None,:,None,2])*3000
        w=v[:,:,:16]/np.maximum(d[:,:,:16,None],1e-6)
        rows.append(dict(layout=l,rule=name,nearest=d.min(-1).mean(),distance16=d[:,:,:16].mean(),
                         abs_dz16=z[:,:,:16].mean(),concentration=np.linalg.norm(w.mean(2),axis=-1).mean(),
                         count=len(sel)*len(q)))
        if k>=2:
            np.testing.assert_array_equal(sel[:,k,:,0],sel[:,0,:,0])
            np.testing.assert_array_equal(sel[:,k,:,16:],sel[:,2,:,16:])
    return rows


def task(masked,labels):
    times,q,ids=(ST,DEV[QIDX],QIDX) if masked else (T,DEV,np.arange(len(DEV)))
    y=labels[::3,QIDX] if masked else labels
    block=Blocks(times,q,draws=2048)
    macro=Macro(block,np.isfinite(y),1)
    u,v=np.triu_indices(len(q),1)
    pair=(DG[ids[u]]!=DG[ids[v]])&(np.linalg.norm(q[u,:2]-q[v,:2],axis=-1)<=.15)
    draws={}; results=[];groups=[]; geo=[]
    for l in range(3):
        if masked:
            sel,keep=masks(l,times)
            geo.extend(maskstats(sel,keep,q,l))
        else:
            f=features(panel("dev",l))
        for seed in [17,42]:
            if masked:
                mat=np.load(DEST/f"mask_{seed}_{l}.npy")
                p={k:mat[:,i] for i,k in enumerate(MASKS)}
            else:
                mat=np.load(DEST/f"adapters_{seed}.npy")
                p={k:a[l] for k,a in predict("dev",seed).items()}
                p.update({k:mat[i,l] for i,k in enumerate(METHODS)})
            for key,z in p.items():
                e=z.astype(float)-y
                d=macro.evaluate(e)[:,0,0]
                draws.setdefault(key,[]).append(d)
                hdr=dict(model=key,layout=l,seed=seed)
                results.append(dict(**hdr,**details(e,(u[pair],v[pair])),now=d[0,0],future=d[0,-1],h6=d[0,6]))
                np.testing.assert_allclose(site(e[...,0],True)[1],d[0,0],rtol=1e-8)
                if not masked:
                    groups.extend(strata(e[...,0],q,times,f,hdr))
    arr={k:np.mean(v,axis=0) for k,v in draws.items()}
    comparisons=([("hole","near"),("aligned","random"),("height","random")] if masked else
                 [(k,"base") for k in ("fixed","raw",*METHODS)]+[("adaptive","constant")])
    cmp={f"{a}-{b}":arr[a][:,0]-arr[b][:,0] for a,b in comparisons}
    contrasts=stats(cmp,simultaneous=list(cmp))
    contrasts["future"]=[arr[a][0,-1]-arr[b][0,-1] for a,b in comparisons]
    frame=pd.DataFrame(results)
    for seed in [17,42]:
        mean=frame[frame.seed==seed].groupby("model").now.mean()
        contrasts[f"s{seed}"]=[mean[a]-mean[b] for a,b in comparisons]
    name="mask" if masked else "adapter"
    frames={"members":frame,"effects":contrasts,
            "summary":frame.drop(columns=["layout","seed"]).groupby("model",as_index=False).mean()}
    if groups: frames["strata"]=pd.DataFrame(groups).groupby(["model","group","bin"],as_index=False).agg(
        n_mean=("n","mean"),macro=("macro","mean"),cells=("n","count"))
    if geo: frames["geometry"]=pd.DataFrame(geo)
    for tag,f in frames.items():
        table(HERE/f"{name}_{tag}.csv",f)
    print(contrasts[["name","estimate","sim_lo","sim_hi","s17","s42","future"]].round(4).to_string(index=False))
    print(frames["summary"][["model","n","sites","now","future"]].round(4).to_string(index=False))
    return contrasts


def main():
    issued=read(DEST/"issued.json"); frozen=read(DEST/"fitted.json")
    for p in ["plan.json","issue.py"]:
        assert digest(HERE/p)==issued["inputs"][p]
    assert frozen["inputs"]==digest(DEST/"full.json")
    assert frozen["fitting"]==digest(HERE/"adapt.py")
    for seed in ("17","42"):
        assert digest(DEST/f"adapters_{seed}.npy")==frozen["model"][seed]["output"]
    for name,h in issued["arrays"].items():
        assert digest(DEST/name)==h
    y=np.load(BASE/"dev.npy",mmap_mode="r")[(T-START)[:,None]+np.arange(7),:,0].transpose(0,2,1)
    scores=task(False,y).set_index("name")
    task(True,y)
    passed=[]
    for m in METHODS:
        s=scores.loc[m+"-base"]
        if (s.estimate<=-.1 and s.sim_hi<0 and max(s.s17,s.s42)<0 and s.future<=.05
            and (m!="adaptive" or scores.loc["adaptive-constant","sim_hi"]<0)):
            passed.append(m)
    dump(HERE/"checks.json",dict(**issued,dev=digest(BASE/"dev.npy"),program=digest(HERE/"score.py"),
        fitted=digest(DEST/"fitted.json"),adapter=digest(HERE/"adapt.py"),resampling=digest(HERE.parents[1]/"20261225_field_learning/resampling.py"),
        draws=2048,forward_candidates=passed,
        outputs={p.name:digest(p) for prefix in ("adapter_", "mask_") for p in HERE.glob(prefix+"*.csv")}))
    print("advance",passed)


if __name__=="__main__":
    main()
