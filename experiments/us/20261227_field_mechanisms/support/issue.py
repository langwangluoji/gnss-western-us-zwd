"""Frozen western development inference. No dev labels or test series loaded."""
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "20261225_field_learning"
sys.path.insert(0, str(SRC))
from domain import GF, WORK, read, dump, digest

DEST = WORK / "mechanisms_20261227"
BASE = GF / "data_v1"
CONTRACT = GF / "tongji_v3/formal_01/contract.json"
C = read(CONTRACT)
LAY = [np.array(v) for k, v in C["split"]["layouts"].items() if k.endswith("_0.2")]
T = np.array(C["origins"])
START = int(np.load(BASE / "hours.npy")[0])
CA = np.array(C["split"]["calibration"])
GE = np.load(BASE / "geometry.npz")
TRAIN, DEV = GE["train"], GE["dev"]
SG = GE["train_groups"]
DF = pd.read_csv(BASE / "split.csv", dtype={"station":str})
DG = DF[DF.role=="dev"].physical_group.to_numpy()
np.testing.assert_array_equal(DF[DF.role=="dev"].station.to_numpy(),GE["dev_ids"])
np.testing.assert_array_equal(DF[DF.role=="train"].physical_group.to_numpy(),SG)
FIT = C["split"]["fit"]
assert not (set(DG)&set(SG)) and not (set(SG[CA])&set(SG[FIT]))
assert all(set(k)<=set(FIT) and len(k)==182 for k in LAY)
assert len(LAY)==3 and T.max()+6 < 438288 and T.min()>=429528
Z = np.load(BASE / "train.npy",mmap_mode="r")[:,:,0]
ARMS = ("base","narrow","wide","fixed","raw")
MASKS = ("near","hole","random","aligned","height")
RNG = np.random.default_rng(2712)
QIDX = np.sort(RNG.choice(np.unique(DG,return_index=True)[1],64,replace=False))
ST = T[::3]


def panel(part,l):
    cols = LAY[l]
    return dict(z=Z[:,cols].copy(),g=TRAIN[cols],q=DEV if part=="dev" else TRAIN[CA],
                ts=T if part=="dev" else T-365*24,start=START)


def masks(layout,ts):
    # Retain the first eligible reporter per physical group in the locked layout.
    rng=np.random.default_rng(2712+layout)
    cols=LAY[layout]
    q=DEV[QIDX]
    valid=(np.isfinite(Z[ts-START][:,cols]) &
           np.isfinite(Z[ts[:,None]-START+np.arange(-168,0)][:,:,cols]).any(1))
    out=[]; keep=[]
    for ok in valid:
        sel=cols[ok]
        sel=sel[np.unique(SG[sel],return_index=True)[1]]
        keep.append(len(sel)>=79)
        if not keep[-1]:
            out.append(np.zeros((len(MASKS),len(q),64),int))
            continue
        rank=np.argsort(((q[:,None,:2]-TRAIN[sel,:2])**2).sum(2),axis=1,kind="stable")
        ref=sel[rank]
        pairs=ref[:,1:31].reshape(len(q),15,2)
        v=TRAIN[ref[:,:31],:2]-q[:,None,:2]
        v=v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)
        align=(v[:,1:]*v[:,:1]).sum(-1).reshape(pairs.shape)
        dz=np.abs(TRAIN[pairs,2]-q[:,None,None,2])
        cases=[ref[:,:64],ref[:,6:70]]
        for k in (rng.integers(2,size=pairs.shape[:2]),align.argmax(-1),dz.argmin(-1)):
            tab=np.take_along_axis(pairs,k[...,None],axis=-1).squeeze(-1)
            cases.append(np.concatenate([ref[:,:1],tab,ref[:,31:79]],1))
        out.append(np.stack(cases))
    out=np.stack(out); keep=np.asarray(keep)
    if keep.any():
        out1=out[keep]
        assert (np.diff(np.sort(SG[out1],axis=-1),axis=-1)>0).all()
        assert (out1[:,2:,:,[0]]==out1[:,2:3,:,[0]]).all()
        assert np.isfinite(Z[ts[keep,None,None,None]-START,out1]).all()
    return out, keep


def masked_predict(model,selection,times,device,bs=64):
    import torch as t
    device=t.device(device)
    nt,nm,nq,nr=selection.shape
    ids=selection.reshape(-1,nr)
    tt=np.repeat(times,nm*nq)
    qq=np.tile(QIDX,nt*nm)
    pad=-len(ids)%bs
    def batched(a):
        ar=t.as_tensor(np.concatenate([a,a[:pad]]),device=device)
        return ar.reshape(-1,bs,*ar.shape[1:])
    ix=batched(ids); ti=batched(tt); qi=batched(qq)
    i,h,j=(a[0].clone() for a in (ix,ti,qi))
    train=t.as_tensor(TRAIN,device=device,dtype=t.float)
    dev=t.as_tensor(DEV,device=device,dtype=t.float)
    # Only the three unioned reference layouts are copied to compute memory.
    sources=np.unique(np.concatenate(LAY))
    remap=np.full(len(TRAIN),-1,dtype="int64");remap[sources]=np.arange(len(sources))
    assert (remap[ids]>=0).all()
    mapping=t.as_tensor(remap,device=device)
    z=t.as_tensor(np.ascontiguousarray(Z[:,sources].T),device=device,dtype=t.float)
    lag=t.arange(-336,1,device=device)
    active=t.ones((bs,nr),device=device,dtype=t.bool)
    def block():
        x=z[mapping[i][...,None],(h[:,None,None]-START)+lag]
        return model(x,train[i],dev[j,None],active,h)[0][:,0]*45+80
    result=t.empty((len(ix),bs,7),device=device)
    with t.inference_mode():
        stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3): block()
        t.cuda.current_stream().wait_stream(stream)
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph): value=block()
        for b in range(len(ix)):
            i.copy_(ix[b]);h.copy_(ti[b]);j.copy_(qi[b]);graph.replay()
            result[b].copy_(value)
        t.testing.assert_close(value,block(),atol=0.002,rtol=1e-5)
        assert result.isfinite().all()
        return result.cpu().numpy().reshape(-1,7)[:len(ids)].reshape(nt,nm,nq,7)


def main():
    from predict import load,infer,t
    t.set_num_threads(1)
    device="cuda"
    assert t.cuda.is_available()
    DEST.mkdir(exist_ok=True,parents=True)
    hashes={p.name:digest(p) for p in [Path(__file__),HERE/"plan.json",CONTRACT,SRC/"predict.py",
        WORK/"core/wet_field.py",BASE/"train.npy",BASE/"split.csv",BASE/"geometry.npz",BASE/"hours.npy"]}
    paths={}
    start=time.monotonic()
    for seed in [17,42]:
        for arm,tag in zip(ARMS,["111"]*3+["110","full_raw"]):
            model,sha=load(tag,seed,device)
            hashes[f"{tag}_{seed}"]=sha
            if arm in ("wide","narrow"):
                model.radii.mul_(1.6 if arm=="wide" else .65)
            for part in ("cal","dev"):
                path=DEST/f"{part}_{seed}_{arm}.npy"
                p=np.stack([infer(model,tag,panel(part,l),device=device,bsize=8)[0] for l in range(3)])
                np.save(path,p)
                paths[path.name]=digest(path)
                print(seed,arm,part,round(time.monotonic()-start,2),flush=True)
            del model
    dump(DEST/"full.json",dict(inputs=hashes,arrays=paths))
    for seed in [17,42]:
        model,sha=load("111",seed,device)
        assert sha==hashes[f"111_{seed}"]
        for l in range(3):
            sel,keep=masks(l,ST)
            y=masked_predict(model,sel[keep],ST[keep],device)
            path=DEST/f"mask_{seed}_{l}.npy"
            np.save(path,y)
            paths[path.name]=digest(path)
            print(seed,l,y.shape,round(time.monotonic()-start,2),flush=True)
        del model
    dump(DEST/"issued.json",dict(inputs=hashes,arrays=paths,device=t.cuda.get_device_name(0),torch=t.__version__))


if __name__=="__main__":
    main()
