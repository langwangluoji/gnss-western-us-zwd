"""Conditional mean and paired capacity tests for the 1D translation study."""
import json
import csv
from pathlib import Path
import numpy as np
import torch as t

from line_model import CFG, HERE, OUT, VAR, SCENES, LagBank, simulate, oracle
from line_train import digest

DEST = HERE/"line_results"


def write_csv(name, rows):
    DEST.mkdir(exist_ok=True)
    with (DEST/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mse(y,z):
    return float(np.square(y-z).mean())


def boot(delta,seed=7319):
    rng = np.random.default_rng(seed)
    n = delta.shape[0]
    samples = rng.integers(n,size=(CFG["resamples"],n))
    d = delta.mean(0)
    bs = delta[samples].mean(axis=1)
    sd = bs.std(axis=0,ddof=1)
    assert np.all(sd>0)
    z = np.quantile(np.abs((bs-d)/sd).max(1),.95)
    return d,d-z*sd,d+z*sd


def capacity(rows):
    """[trajectory, trained replicate, contrast, K, query task]."""
    one,two = [],[]
    for a,b in ["AB","CD"]:
        terms = []
        for seed in CFG["seed"]:
            sub = []
            for k in CFG["K"]:
                effect = rows[(a,k,seed)]-rows[(b,k,seed)]
                single,multi=effect[:,0],effect.mean(1)
                sub.append(multi-single)
                one.append(dict(contrast=a+"-"+b,seed=seed,k=k,
                                G_one=single.mean(),G_four=multi.mean()))
            terms.append(sub[0]-sub[1])
        two.append(np.stack(terms,1))
    tests = np.stack(two,-1)
    mean,lo,hi=boot(tests.mean(1))
    estimates=tests.mean(0)
    write_csv("advantages.csv",one)
    summary=[]
    for i,tag in enumerate(("A-B","C-D")):
        summary.append(dict(contrast=tag,seed17=estimates[0,i],seed42=estimates[1,i],
                            interaction=mean[i],sim_lo=lo[i],sim_hi=hi[i],
                            support=bool((estimates[:,i]>0).all() and lo[i]>0)))
    write_csv("capacity.csv",summary)
    print(summary)


def proof_check():
    # Blind Gaussian observation y=U+e. Evaluate any matrix under fixed design.
    rng=np.random.default_rng(18137)
    n=131072
    latent=rng.normal(size=(n,4))
    noise=rng.normal(size=(n,4))
    q,_ = np.linalg.qr(rng.normal(size=(4,4)))
    rows=[]
    for known in [0.,CFG["measurement_sd"]]:
        v=1+known**2
        x=latent+known*noise
        for k in [0,1,2,3,4]:
            for r in [1,4]:
                w = np.eye(4) if r==1 else q
                proj=w[:,:k]@w[:,:k].T
                pred=(x@proj/v)[:,:r]
                bound=1-min(k,r)/(r*v)
                exact=(np.trace(np.eye(4)[:r,:r]-proj[:r,:r]/v)/r)
                trial=mse(pred,latent[:,:r])
                assert abs(exact-bound)<1e-12 and abs(trial-bound)<.012
                rows.append(dict(sigma=known,targets=r,K=k,lower=bound,
                                 construction_mse=exact,simulation_mse=trial,
                                 early_mse=1-1/v if k else 1))
        # Finite-temperature attention with 1 scalar value per offset.
        att = np.exp(12*(np.eye(4)-1))
        att/=att.sum(1,keepdims=True)
        assert mse(x@att/v,latent) < 1-1/v+.002
    assert np.allclose((1-1/(VAR*4))-(1-1/VAR),3/(4*VAR))
    write_csv("analytic.csv",rows)


@t.no_grad()
def score():
    t.set_num_threads(1)
    n=CFG["eval_tracks"]
    ledgers,metrics,gates,recs = [],[],[],{}
    for i,scene in enumerate(SCENES):
        # Block and scattered share every field coefficient and noise realization.
        stream=SCENES.index("block") if scene=="scattered" else i
        x,y,d=simulate(np.random.default_rng([122936,stream]),n,scene)
        mean,v,post=oracle(x)
        known,kv,_=oracle(x,d)
        ledgers.append(dict(scene=scene,tracks=n,posterior_risk=v.mean(),
                            oracle_mse=mse(mean,y),known_velocity_risk=kv.mean(),
                            direction_penalty=mse(known,mean),
                            p_true=post[np.arange(n),(d<0).astype(int)].mean()))
        u=t.from_numpy(x)
        for seed in CFG["seed"]:
            for k in CFG["K"]:
                for a in CFG["arms"]:
                    folder=OUT/f"{a}{k}_{seed}"
                    receipt=json.loads((folder/"receipt.json").read_text())
                    assert receipt["step"]==CFG["steps"] and receipt["checkpoint"]==digest(folder/"last.pt")
                    assert all(digest(HERE/f)==s for f,s in receipt["inputs"].items())
                    net=LagBank(a,k)
                    data=t.load(folder/"last.pt",weights_only=True,map_location="cpu")
                    net.load_state_dict(data["weights"])
                    value,prob=net(u,return_gate=True)
                    z=value.numpy()
                    if scene=="east":
                        recs[a,k,seed]=(z-mean)**2
                    if scene=="empty":
                        assert not z.any()
                    metrics.append(dict(scene=scene,arm=a,k=k,seed=seed,
                               field_mse=mse(z,y),excess=mse(z,mean),
                               delta_mse=mse(np.diff(z),np.diff(y)),
                               delta_excess=mse(np.diff(z),np.diff(mean)),
                               gate_mse=mse(prob.numpy(),post)))
                    if scene=="hidden":
                        for action in ["same","opposite","copy4","split4"]:
                            other=net(u,action).numpy()
                            max_abs=float(abs(other-z).max())
                            if action=="split4":
                                assert max_abs<2.e-6
                            gates.append(dict(arm=a,k=k,seed=seed,intervention=action,
                                  delta_excess=mse(other,mean)-mse(z,mean),
                                  changed_mse=mse(other,z),max_abs=max_abs))
    capacity(recs)
    write_csv("oracle.csv",ledgers)
    write_csv("errors.csv",metrics)
    write_csv("gates.csv",gates)
    train=[]
    for p in sorted(OUT.glob("*/receipt.json")):
        r=json.loads(p.read_text())
        if r["arm"] not in CFG["arms"]:
            continue
        train.append(dict(arm=r["arm"],k=r["k"],seed=r["seed"],steps=r["step"],
                          weights=r["checkpoint"],elapsed_s=sum(q["seconds"] for q in r["history"]),
                          max_MiB=max(q["peak_MiB"] for q in r["history"]),monitor=r["history"][-1]["monitor"]))
    assert len(train)==16 and sum(q["steps"] for q in train)==80000
    write_csv("runs.csv",train)
    print("verified line runs",len(train))


if __name__=="__main__":
    import sys
    proof_check()
    if "--proof-only" not in sys.argv:
        score()
