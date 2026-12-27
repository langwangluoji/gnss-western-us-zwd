"""Independent CPU replay of selected GPU outputs from unbatched 337-hour slices."""
import numpy as np
from direction import IDS,TIMES,selection
from issue import (START,TRAIN,DEV,ST,QIDX,Z,DEST,masks)
from predict import load,t


def main():
    worst=0.
    t.set_num_threads(1)
    with t.inference_mode():
        for seed in (17,42):
            model,_=load("111",seed,"cpu")
            for l in range(3):
                for times,ids,network,tag in ((TIMES,IDS,selection(l),"bearing"),(ST,QIDX,masks(l,ST)[0],"mask")):
                    original=np.load(DEST/f"strict_{tag}_{seed}_{l}.npy")
                    for k in (0,len(times)-1):
                        j=(k*3+l+seed)%len(ids)
                        a=network[k,:,j,:]
                        x=t.as_tensor(Z[times[k]-START-336:times[k]-START+1,a].transpose(1,2,0).copy())
                        g=t.as_tensor(TRAIN[a])
                        q=t.as_tensor(DEV[ids[j]]).reshape(1,1,-1).expand(len(a),1,-1)
                        active=t.ones(a.shape,dtype=t.bool)
                        h=t.full((len(a),),int(times[k]),dtype=t.long)
                        pred=model(x,g,q,active,h)[0].numpy()[:,0]*45+80
                        err=abs(pred-original[k,:,j]).max()
                        worst=max(worst,err)
                        assert np.isfinite(err) and err<.01
    print("Maximum CPU to GPU absolute error (mm)",worst)


if __name__=="__main__":
    main()
