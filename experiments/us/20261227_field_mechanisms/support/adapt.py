"""One-pass linear postprocessors. Inputs exclude all verification measurements."""
import json
import numpy as np
from issue import (ARMS, BASE, CA, DEST, HERE, START, T, digest, dump, panel, read)

FEATURES = ["log_km","axis_gap","abs_dz","signed_dz","altitude","roughness",
            "coast","slope","coverage","availability24","availability337","wet_level"]
METHODS = ("constant","adaptive","physical","joint")


def features(d):
    ts=d["ts"]-d["start"]
    q,g,z=d["q"].astype(float),d["g"].astype(float),d["z"]
    off=g[None,:,:2]-q[:,None,:2]
    dist=np.linalg.norm(off,axis=-1)*1000
    unit=off/(1e-8+dist[...,None]/1000)
    dz=(g[None,:,2]-q[:,None,2])*3
    ok=np.isfinite(z[ts])
    hist=np.isfinite(z[ts[:,None]+np.arange(-336,1)])
    out=[]
    for k,v in enumerate(ok):
        w=v[None,:]/(dist**2+25)
        assert v.sum()>0
        w/=w.sum(1,keepdims=True)
        val=np.nan_to_num(z[ts[k]])[None,:]
        s=(w*abs(dz)).sum(1)
        x=np.stack([np.log1p(dist[:,v].min(1)),np.linalg.norm((w[...,None]*unit).sum(1),axis=1),
            s,(w*dz).sum(1),q[:,2],q[:,5],q[:,7],np.linalg.norm(q[:,3:5],axis=1),
            np.full(len(q),v.mean()),w@hist[k,-24:].mean(0),w@hist[k].mean(0),
            (w*val).sum(1),(w*val*np.exp(np.clip(dz/2.2,-1,1))).sum(1)],axis=-1)
        out.append(x)
    return np.array(out)


def design(f,p,h,mode,params=None):
    ex=f[...,:-1]
    s=ex.reshape(-1,len(FEATURES))
    if params is None:
        loc=s.mean(0); scale=s.std(0).clip(.00001)
    else:
        loc=np.array(params["mean"]);scale=np.array(params["scale"])
    z=np.clip((ex-loc)/scale,-4,4)
    a=p["base"][...,h]
    diff=[p[name][...,h]-a for name in ["narrow","wide"]]
    phy=[f[...,-1]-a,f[...,-1]-f[...,-2]]
    inputs=phy if mode=="physical" else diff+phy if mode=="joint" else diff
    d=np.stack(inputs,-1)
    if mode!="constant":
        d=np.concatenate([d,(d[...,None]*z[...,None,:]).reshape(*a.shape,-1)],-1)
    d=d.reshape(a.size,-1).astype(float)
    sd=d.std(0).clip(1e-5) if params is None else np.array(params["sd"])
    return d/sd,dict(mean=loc.tolist(),scale=scale.tolist(),sd=sd.tolist())


def fit(f,p,y):
    rule={}
    for mode in METHODS:
        rule[mode]=[]
        for h in range(7):
            x,stats=design(f,p,h,mode)
            target=(y[None,...,h]-p["base"][...,h]).ravel()
            m=np.isfinite(target)
            x=x[m]
            b=np.linalg.solve(x.T@x+len(x)*.05*np.eye(x.shape[1]),x.T@target[m].astype(float))
            rule[mode].append(dict(stats,b=b.tolist(),n=int(m.sum())))
    return rule


def apply(f,p,rule):
    for mode in METHODS:
        v=p["base"].copy()
        for h,param in enumerate(rule[mode]):
            x,_=design(f,p,h,mode,param)
            v[...,h]+=np.clip(x@np.array(param["b"]),-8,8).reshape(v.shape[:-1])
        assert np.isfinite(v).all() and np.max(abs(v-p["base"]))<8.001
        p[mode]=v
    return p


def predict(part,seed):
    return {arm:np.load(DEST/f"{part}_{seed}_{arm}.npy").astype(float) for arm in ARMS}


def main():
    record=read(DEST/"full.json")
    assert record["inputs"]["plan.json"]==digest(HERE/"plan.json")
    assert record["inputs"]["issue.py"]==digest(HERE/"issue.py")
    assert all(digest(DEST/n)==v for n,v in record["arrays"].items())
    f={part:np.stack([features(panel(part,l)) for l in range(3)]) for part in ("cal","dev")}
    # These labels come exclusively from internal calibration stations in 2018.
    t=(T-365*24)[:,None]+np.arange(7)
    assert t.min()>=420768 and t.max()<429528
    y=np.load(BASE/"train.npy",mmap_mode="r")[t-START,:,0][:,:,CA].transpose(0,2,1)
    frozen={}
    for seed in (17,42):
        rule=fit(f["cal"],predict("cal",seed),y)
        full=apply(f["dev"],predict("dev",seed),rule)
        dest=DEST/f"adapters_{seed}.npy"
        np.save(dest,np.stack([full[m] for m in METHODS]))
        frozen[str(seed)]=dict(parameters=rule,output=digest(dest))
    dump(DEST/"fitted.json",dict(model=frozen,features=FEATURES,
        inputs=digest(DEST/"full.json"),fitting=digest(HERE/"adapt.py")))
    print("Frozen before scoring",digest(DEST/"fitted.json"),np.isfinite(y[...,0]).sum())


if __name__=="__main__":
    main()
