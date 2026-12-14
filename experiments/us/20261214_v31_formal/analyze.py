"""Run from repository root after the Tongji results have been verified."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

root = Path("artifacts/ground_field_v2/tongji_v3/v31_results")
out = Path(__file__).resolve().parent
manifest = json.loads((root / "verified.json").read_bytes())
assert len(manifest) == 185
for name, expected in manifest.items():
    f = root / name.removeprefix("artifacts/ground_field_v2/v31_calibration/formal/")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == expected
for line in (root / "manifest.sha256").read_text().splitlines():
    sha, name = line.split()
    if name.startswith(("research/", "src/", "artifacts/")):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha, name
design = np.load(root.parents[1] / "v31_calibration/formal_design.npz")
geo = np.load(root.parents[1] / "data_v1/geometry.npz")["train"]
rows, errors = [], []
for seed, job in [(17, 4585121), (42, 4585123)]:
    log = (root / f"logs/{job}.out").read_text()
    assert log.strip().endswith(f"DONE {seed}")
    for fold in range(6):
        g = geo[design[f"q_{fold}"]]
        i, j = np.triu_indices(len(g), 1)
        dist = np.linalg.norm(g[i,:2]-g[j,:2],axis=1)*1000
        for den, count in [(10,91),(20,182),(40,363)]:
            x = np.load(root / str(seed) / f"c_{fold}_{count}.npy")
            assert x.shape == (360,528,7)
            for r in (0,10,50):
                take = (dist>0)&(dist<r)
                e = x[:,i[take]]-x[:,j[take]] if r else x
                for h,v in enumerate(np.sqrt(np.nanmean(e.astype(float)**2,axis=(0,1)))):
                    errors.append((seed,fold,den,r,h,e.shape[1],np.isfinite(e[:,:,h]).sum(),v))
        for a in [-1,-2,0,3,10,14]:
            assert f"complete {seed} {fold} {a}\n" in log
            f = root / str(seed) / f"fold{fold}_arm{a}.json"
            for rec in json.loads(f.read_bytes()):
                for h in range(7):
                    rows.append((seed,fold,rec["density"],rec["radius"],h,a,rec["crps"][h],rec["coverage"][h]))
keys = ["seed","fold","density","radius","lead"]
df = pd.DataFrame(rows,columns=keys+["arm","crps","coverage"])
assert len(df)==4536 and not df.duplicated(keys+["arm"]).any()
assert np.isfinite(df.values).all() and df.coverage.between(0,1).all()
pd.DataFrame(errors,columns=keys+["sites_or_pairs","records","rmse"]).to_csv(out/"mean.csv",index=False)
df.to_csv(out/"scores.csv",index=False)
summary = df.groupby(["density","radius","arm"])[["crps","coverage"]].mean()
summary.to_csv(out/"summary.csv")
print(summary.loc[20].round(5))
print(summary.crps.unstack().round(5))
for a,b in [(0,-1),(3,0),(10,3),(10,14),(10,-1),(-2,-1)]:
    wide = df.groupby(["radius","seed","fold","arm"]).crps.mean().unstack()
    delta = wide[a]-wide[b]
    print(a,b,delta.groupby(level=0).mean().round(5).tolist(),(delta<0).groupby(level=0).sum().tolist())

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1,3,figsize=(12,4),sharey=True)
for ax,r,title in zip(axes,[0,10,50],["Single site","Pairs < 10 km","Pairs < 50 km"]):
    w = df.query("density == 20 and radius == @r").groupby(["seed","fold","arm"]).crps.mean().unstack()
    for k,arm in enumerate([-1,0,14,3]):
        gain = 1000*(w[arm]-w[10])
        assert gain.min() > -5 and gain.max() < 30
        for s,col,offset in [(17,"#007c83",-0.09),(42,"#db7136",0.09)]:
            ax.scatter(k+offset+np.linspace(-.045,.045,6),gain.loc[s].to_numpy(),s=23,c=col,alpha=.78,label=f"Seed {s}" if k==0 else None)
        ax.plot([k-.23,k+.23],[gain.mean()]*2,color="#172c42",lw=2,label="Mean" if k==0 else None)
    ax.axhline(0,color="#707780",ls="--",lw=1)
    ax.set_xticks(range(4),["GNSS","A0","A14","A3"])
    ax.set_title(title,weight="bold")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.15)

axes[0].set_ylabel("CRPS reduction with A10 (µm)")
axes[0].legend(frameon=False,fontsize=8)
fig.suptitle("20% network density   /   6 held-out layouts per seed   /   h0–F6",fontsize=13)
fig.tight_layout()
fig.savefig(out/"gain.png",dpi=175)
