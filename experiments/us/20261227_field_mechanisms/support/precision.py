"""Numerical sensitivity of all geometry experiments to TF32 on the same device."""
import numpy as np
import issue
from issue import DEST,ST,QIDX,HERE,START,BASE,masks,masked_predict
from domain import table
from direction import IDS,TIMES,selection,NAMES
from predict import load,t
import pandas as pd


def main():
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    rows=[]
    for seed in [17,42]:
        model,_=load("111",seed)
        for l in range(3):
            for times,ids,tab,names,tag in [(TIMES,IDS,selection(l),NAMES,"bearing"),(ST,QIDX,masks(l,ST)[0],issue.MASKS,"mask")]:
                try:
                    issue.QIDX=ids
                    val=masked_predict(model,tab,times,"cuda")
                finally:
                    issue.QIDX=QIDX
                np.save(DEST/f"strict_{tag}_{seed}_{l}.npy",val)
                old=np.load(DEST/f"{tag}_{seed}_{l}.npy")
                truth=np.load(BASE/"dev.npy",mmap_mode="r")[(times-START)[:,None]+np.arange(7),:,0][:,:,ids].transpose(0,2,1)
                ok=np.isfinite(truth)
                def macro(p):
                    ss=np.nansum((p.astype(float)-truth)**2,axis=0)
                    return np.nanmean(np.sqrt(np.divide(ss,ok.sum(0),out=np.full_like(ss,np.nan),where=ok.sum(0)>0)),axis=0)
                for i,name in enumerate(names):
                    x=macro(val[:,i])-macro(old[:,i])
                    rows.append(dict(panel=tag,layout=l,seed=seed,model=name,max_abs=float(np.abs(val[:,i]-old[:,i]).max()),
                                now=x[0],future=x[1:].mean(),largest_lead=abs(x).max()))
                print(seed,l,tag,flush=True)
        del model
    df=pd.DataFrame(rows)
    table(HERE/"precision.csv",df)
    print(df.groupby(["panel","model"]).now.mean())
    print("largest",df.largest_lead.max(),df.max_abs.max())


if __name__=="__main__":
    main()
