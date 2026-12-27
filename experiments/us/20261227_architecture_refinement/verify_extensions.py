"""Audit aggregate extension results. No network, CUDA or private arrays."""
from verify import read, digest, close, ROOT
import pandas as pd
import numpy as np


def check_freeze():
    fr = read(ROOT/"mean_freeze.json")
    assert fr["selection"]=="111" and fr["steps"]==26000
    assert all(digest(ROOT/p)==h for p,h in fr["checks"].items())
    for row in read(ROOT/"replay.json")["controls"]:
        assert row["exact"] and row["max_mm"]==0
        assert fr["members"][str(row["seed"])]["sha256"]==row["weights"]
    ck = read(ROOT/"intervention_checks.json")
    assert ck["program"]==digest(ROOT/"intervention.py") and ck["plan"]==digest(ROOT/"intervention.json")
    wt = {k:v["weights"] for a in "AB" for k,v in read(ROOT/f"results_{a}/members.json").items()}
    assert wt == ck["weights"] and ck["exact_intact"]==30
    data = pd.read_csv(ROOT/"intervention.csv")
    assert len(data)==42 and (data.groupby(["model","case"]).size()==6).all()
    assert not data.duplicated(["model","case","seed","layout"]).any()
    print("Mean freeze and 30 intact checks passed.")


def check_update():
    out = ROOT/"results_C"
    train = read(out/"training.json")
    audit = read(out/"audit.json")
    check = read(out/"update_checks.json")
    cost = read(out/"cost_update.json")
    assert audit["program"]==digest(ROOT/"audit_update.py")
    assert audit["training"]==digest(out/"training.json") and audit["lock"]==cost["lock"]
    assert len(audit["prior_query_batching"])==6
    sensitivity = pd.read_csv(out/"prior_223_minus_405.csv")
    assert len(sensitivity)==6 and not sensitivity.duplicated(["seed","layout"]).any()
    assert sensitivity.drop(columns=["seed","layout"]).abs().max().max()<.0001
    assert all(digest(ROOT/k)==v for k,v in train["lock"]["code"].items())
    assert all(digest(out/k)==v for k,v in cost["tables"].items())
    for r,seed in zip(train["members"], [17,42], strict=True):
        assert r["lock"]==audit["lock"] and r["seed"]==seed and r["steps"]==26000
        assert r["weights"]==check["inputs"][f"increment_{seed}"]==cost["weights"][f"increment_{seed}"]
        assert cost["weights"][f"111_{seed}"]==read(ROOT/"mean_freeze.json")["members"][str(seed)]["sha256"]
    assert check["sites"]==[211]*6 and check["cache_exact"]
    assert check["blocks"]["draws"]==4096 and check["records"][0]==33214
    data = pd.read_csv(out/"update_members.csv")
    assert len(data)==42 and not data.duplicated(["model","seed","layout"]).any()
    cols = ["now"]+[f"h{i}" for i in range(1,6)]
    close(data[cols[1:]].mean(axis=1),data.future)
    names = cols+["future"]
    means = pd.read_csv(out/"update_means.csv").set_index("model").sort_index()
    close(data.groupby("model")[names].mean(), means[names])
    def subset(m):
        return data[data.model==m].set_index(["seed","layout"]).sort_index()[cols]
    close(subset("cached"),subset("fresh"))
    pollution = pd.read_csv(out/"update_pollution.csv")
    assert len(pollution)==36 and not pollution.duplicated(["model","metric","seed","layout"]).any()
    close(pollution[cols[1:]].mean(axis=1),pollution.future)
    historical = pd.read_csv(ROOT/"results_A/detail.csv").query("model=='111' and density==20")
    np.testing.assert_allclose(subset("fresh"),historical.set_index(["seed","layout"]).sort_index()[cols],rtol=0,atol=2e-6)
    ci = pd.read_csv(out/"update_ci.csv").set_index("name")
    for name,row in ci.iterrows():
        close(row.estimate, means.loc["learned",name]-means.loc["fresh",name])
        close(row.sim_hi,row.estimate+row.se*row.critical)
        assert row.valid_draws==4096 and row.upper95<=row.sim_hi
    t = pd.read_csv(out/"cost_update_samples.csv")
    assert len(t)==48*14 and not t.duplicated(["seed","model","index"]).any()
    close(t.build_ms+t.update_ms,t.total_ms)
    table = pd.read_csv(out/"cost_update.csv").set_index(["seed","model"]).sort_index()
    assert len(table)==14 and (table.n==48).all()
    for k in ["build","update","total"]:
        c = t.groupby(["seed","model"])[k+"_ms"]
        close(c.quantile(.9),table[k+"_p90_ms"])
        close(c.median(),table[k+"_median_ms"])
    print("Matched update scores, 672 timings and two training receipts passed.")


def check_uncertainty():
    out = ROOT/"results_E"
    u = read(out/"uncertainty.json")
    assert u["architecture"]=="111" and u["trajectories"]==29698 and u["exact_replays"]==6
    assert u["program"]==digest(ROOT/"uncertainty.py") and u["plan"]==digest(ROOT/"uncertainty_plan.json")
    for seed,r in read(ROOT/"mean_freeze.json")["members"].items():
        assert u["inputs"]["111_"+seed]["weights"] == r["sha256"]
    assert all(digest(out/k)==v for k,v in u["tables"].items())
    m = pd.read_csv(out/"uncertainty_members.csv")
    s = pd.read_csv(out/"uncertainty.csv").set_index("name")
    assert len(m)==12 and s.primary.sum()==2 and len(s)==53
    for law in ["sites","neural"]:
        close(s[law],m[m.law==law][s.index].mean())
    close(s.neural-s.sites,s.estimate)
    for _,r in s[s.primary].iterrows():
        assert r.valid_draws==4096
        close(r.sim_lo,r.estimate-r.se*r.critical)
        close(r.sim_hi,r.estimate+r.se*r.critical)
    close(s[s.index.str.startswith("site_")].estimate,0.)
    d = read(out/"dependence_checks.json")
    assert d["program"]==digest(ROOT/"residual_pairs.py") and d["plan"]==digest(ROOT/"dependence.json")
    assert d["panel"]==u["panel"] and d["table"]==digest(out/"dependence.csv")
    assert d["source"]==digest(ROOT/"results_B/contrast_checks.json")
    dep = pd.read_csv(out/"dependence.csv")
    close(dep.error,(dep.error17+dep.error42)/2)
    for _,v in dep.groupby(["lead","hi"]):
        a = v.set_index("height").loc["all"]
        b = v[v.height!="all"]
        assert a.pairs==b.pairs.sum() and a.records==b.records.sum()
        for key in ["observed","error"]:
            close(a[key],np.average(b[key],weights=b.pairs))
    print("Matched Gaussian laws and descriptive correlations passed.")


if __name__ == "__main__":
    check_freeze()
    check_update()
    check_uncertainty()
