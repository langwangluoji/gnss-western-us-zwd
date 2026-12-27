"""Check public digests, paired means, selection rules and geometric comparisons."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np


ROOT=Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    a,b=(json.loads((ROOT/f).read_bytes()) for f in ("checks.json","bearing_checks.json"))
    for filename,digest in {**a["outputs"],**b["outputs"],"score.py":a["program"],
            "issue.py":a["inputs"]["issue.py"],"plan.json":a["inputs"]["plan.json"],
            "adapt.py":a["adapter"],"score_direction.py":b["scorer"],
            "direction.py":b["code"],"direction_plan.json":b["plan"]}.items():
        assert sha(ROOT/filename)==digest,filename
    for name in ["adapter","mask","bearing"]:
        x=pd.read_csv(ROOT/f"{name}_members.csv")
        tab=pd.read_csv(ROOT/f"{name}_effects.csv")
        assert x.groupby("model").size().eq(6).all()
        assert len(x.drop_duplicates(["model","layout","seed"]))==len(x)
        assert x.n.nunique()==x.sites.nunique()==1
        m=x.groupby("model").mean(numeric_only=True)
        for row in tab.itertuples():
            i,j=row.name.split("-")
            np.testing.assert_allclose([m.now[i]-m.now[j],m.future[i]-m.future[j]],
                                       [row.estimate,row.future],atol=2e-9)
            np.testing.assert_allclose(row.estimate+row.se*row.critical*np.array([-1,1]),
                                       [row.sim_lo,row.sim_hi],atol=2e-9)
            for seed in [17,42]:
                u=x[x.seed==seed].groupby("model").now.mean()
                np.testing.assert_allclose(u[i]-u[j],getattr(row,"s"+str(seed)),atol=2e-9)
        if name=="adapter":
            passed=tab.query("estimate<=-0.10 & sim_hi<0 & s17<0 & s42<0 & future<=0.05")
            assert passed.empty and a["forward_candidates"]==[]
        else:
            g=pd.read_csv(ROOT/f"{name}_geometry.csv")
            assert (g[g.rule!="hole"].groupby("layout").nearest.nunique()==1).all()
            if name=="bearing":
                assert not b["adopt"] and tab.set_index("name").loc["balance-nearest","sim_lo"]>0
    print("All three paired development tables and manifests passed.")


if __name__=="__main__":
    main()
