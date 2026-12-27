"""Second split of the 64-report test. Disjoint physical groups and issue times."""
import numpy as np
import pandas as pd
from direction import IDS,TIMES,NAMES,selection
from issue import BASE,DEST,DEV,DG,START,HERE,digest,dump,read
from score import stats,Blocks,Macro,maskstats,details,table


def main():
    record=read(DEST/"direction.json")
    assert digest(HERE/"direction_plan.json")==record["plan"]
    assert digest(HERE/"direction.py")==record["code"]
    assert digest(DEST/"issued.json")==record["issued"]
    assert all(digest(DEST/p)==sha for p,sha in record["arrays"].items())
    y=np.load(BASE/"dev.npy",mmap_mode="r")[(TIMES-START)[:,None]+np.arange(7),:,0][:,:,IDS].transpose(0,2,1)
    q=DEV[IDS]
    macro=Macro(Blocks(TIMES,q,draws=2048),np.isfinite(y),1)
    u,v=np.triu_indices(len(q),1)
    m=np.linalg.norm(q[u,:2]-q[v,:2],axis=1)<=.15
    assert len(IDS)==len(np.unique(DG[IDS]))
    geom=[];member=[];scores={k:[] for k in NAMES}
    for l in range(3):
        pack=selection(l)
        for i in range(3):
            # Reuse the same geometry calculations. Index 2 of this helper is a generic paired design.
            z=maskstats(pack[:,[0,0,i,i,i]],np.ones(len(TIMES),bool),q,l)[2]
            geom.append(dict(z,rule=NAMES[i]))
        for seed in (17,42):
            a=np.load(DEST/f"bearing_{seed}_{l}.npy")
            for i,k in enumerate(NAMES):
                e=a[:,i].astype(float)-y
                d=macro.evaluate(e)[:,0,0]
                scores[k].append(d)
                member.append(dict(layout=l,seed=seed,model=k,now=d[0,0],future=d[0,-1],
                                   h6=d[0,6],**details(e,(u[m],v[m]))))
    frame=pd.DataFrame(member)
    contrasts={"balance-"+k:np.array(scores["balance"])-np.array(scores[k]) for k in NAMES[:2]}
    result=stats({k:v.mean(0)[:,0] for k,v in contrasts.items()},simultaneous=list(contrasts))
    result["future"]=[v.mean(0)[0,-1] for v in contrasts.values()]
    for j,seed in enumerate([17,42]):
        result[f"s{seed}"]=[v[j::2,0,0].mean() for v in contrasts.values()]
    s=result.iloc[0]
    change=bool(s.estimate<=-.1 and s.sim_hi<0 and max(s.s17,s.s42)<0 and s.future<=.05)
    print(result.to_string(index=False))
    print(frame.groupby("model").mean().iloc[:,:7].to_string())
    print(pd.DataFrame(geom).groupby("rule").mean().to_string())
    print("adopt",change)
    outputs={}
    for k,d in dict(members=frame,effects=result,geometry=pd.DataFrame(geom)).items():
        p=HERE/f"bearing_{k}.csv"
        table(p,d)
        outputs[p.name]=digest(p)
    dump(HERE/"bearing_checks.json",dict(**record,outputs=outputs,adopt=change,
                 scorer=digest(HERE/"score_direction.py")))


if __name__=="__main__":
    main()
