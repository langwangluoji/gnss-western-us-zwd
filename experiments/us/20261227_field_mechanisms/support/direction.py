"""Disjoint development sites for a single bearing-balance test."""
import numpy as np
import issue as src
from issue import (TRAIN, SG, DEV, DG, ST, T, QIDX, HERE, DEST, digest, dump, read, masks)
IDS=np.setdiff1d(np.unique(DG,return_index=True)[1],QIDX)
TIMES=T[1::3]
assert len(IDS)==153 and not set(DG[IDS])&set(DG[QIDX]) and not set(TIMES)&set(ST)
NAMES=("nearest","coin","balance")


def selection(l):
    # Reuse the exact validation, availability and sampling rule of the first experiment.
    saved=src.QIDX
    try:
        src.QIDX=IDS
        tab,keep=masks(l,TIMES)
    finally:
        src.QIDX=saved
    assert keep.all()
    coin=tab[:,2].copy()
    # Ranks 1..31 are all in the unthinned nearest set.
    pairs=tab[:,0,:,1:31].reshape(*coin.shape[:2],15,2)
    balance=coin.copy()
    def unit(ids):
        r=TRAIN[ids,:2]-DEV[IDS,:2][None,:,None,:]
        return r/np.maximum(np.linalg.norm(r,axis=-1,keepdims=True),1e-8)
    resultant=unit(coin[...,:1]).copy()
    for i in range(15):
        opts=pairs[:,:,i,:]
        v=unit(opts)
        k=((resultant+v)**2).sum(-1).argmin(-1,keepdims=True)
        balance[...,i+1:i+2]=np.take_along_axis(opts,k,axis=-1)
        resultant+=np.take_along_axis(v,k[...,None],axis=2)
    pack=np.stack([tab[:,0],coin,balance],1)
    assert np.all(np.diff(np.sort(SG[pack],axis=-1),axis=-1)>0)
    assert np.all(pack[:,:,:,0]==pack[:,:1,:,0])
    assert np.all(pack[:,1:,:,16:]==pack[:,1:2,:,16:])
    return pack


def main():
    from predict import load
    info=read(DEST/"issued.json")["inputs"]
    assert info["issue.py"]==digest(HERE/"issue.py")
    paths={}
    for seed in (17,42):
        model,sha=load("111",seed)
        assert sha==info[f"111_{seed}"]
        for l in range(3):
            sel=selection(l)
            saved=src.QIDX
            try:
                src.QIDX=IDS
                out=src.masked_predict(model,sel,TIMES,"cuda")
            finally:
                src.QIDX=saved
            path=DEST/f"bearing_{seed}_{l}.npy"
            np.save(path,out)
            paths[path.name]=digest(path)
            print(seed,l,out.shape,flush=True)
        del model
    dump(DEST/"direction.json",dict(arrays=paths,code=digest(HERE/"direction.py"),
        plan=digest(HERE/"direction_plan.json"),issued=digest(DEST/"issued.json")))


if __name__=="__main__":
    main()
