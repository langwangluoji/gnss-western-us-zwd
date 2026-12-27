"""Read-only consistency checks on published aggregate results. No private observations."""
from pathlib import Path
import argparse
import json
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def close(left, right):
    np.testing.assert_allclose(left, right, atol=2e-8, rtol=0)


def verify(phase):
    plan = read(ROOT / ("design.json" if phase == "A" else "local_plan.json"))
    tags = plan["A"]["arms"] if phase == "A" else plan["arms"]
    pilots = read(ROOT / f"pilot_{phase}.json")
    lock = read(ROOT / f"lock_{phase}.json")
    assert lock["updates"] == 26000 and lock["seeds"] == [17, 42]
    assert sorted(lock["checks"]) == sorted(tags)
    assert [p["arm"] for p in pilots["pilots"] if p["passed"]] == tags
    for file, h in (pilots["scoring"] | lock["sources"]).items():
        if file.endswith((".py", ".json")):
            assert digest(ROOT / file) == h
    folder = ROOT / f"results_{phase}"
    meta = read(folder / "scores.json")
    members = read(folder / "members.json")
    for file, h in meta["tables"].items():
        assert digest(folder / f"{file}.csv") == h
    assert read(folder / "contrast_checks.json")["inputs"] == meta["errors"]
    for tag in tags:
        for seed in [17, 42]:
            key = f"{tag}_{seed}"
            member = members[key]
            assert (member["arm"], member["seed"], member["steps"]) == (tag,seed,26000)
            assert member["lock"] == pilots["lock"] and member["dev"] == meta["errors"][key]
    detail = pd.read_csv(folder / "detail.csv")
    assert len(detail) == (len(tags)+1) * 18 and (detail.n == 33214).all()
    assert (detail.sites == 211).all() and not detail.duplicated(["model","layout","seed"]).any()
    close(detail.future, detail[[f"h{i}" for i in range(1,7)]].mean(axis=1))
    means = pd.read_csv(folder / "means.csv").set_index(["model","density"]).sort_index()
    cols = ["now","future","mae","micro","spatial","increment"]
    close(detail.groupby(["model","density"])[cols].mean(), means[cols])
    close(means.loc[("111",20), "now"],9.35685416274)
    holes = pd.read_csv(folder / "hole_members.csv")
    h = pd.read_csv(folder / "hole_means.csv").set_index(["model","mask"]).sort_index()
    assert read(folder / "holes.json")["skipped"] == 0
    close(holes.groupby(["model","mask"])[["now","future"]].mean(), h[["now","future"]])
    ci = pd.read_csv(folder / "ci.csv").query("sampling=='two_way' and endpoint=='now'").set_index("name")
    pairs = pd.read_csv(folder / "contrast_pairs.csv").query("hi==25 and scale=='centred' and layout=='pooled'")
    within = pairs.query("seed==0").set_index("model")
    assert (within.pairs==225).all() and (within.records==35938).all()
    close(within.loc["111","rmse"], 6.176875100)
    w = pd.read_csv(folder / "contrast_intervals.csv").set_index("name")
    for tag in tags:
        name = tag + "-111"
        for row in [ci.loc[name], w.loc[name]]:
            assert row.valid_draws==4096
            close(row.sim_lo, row.estimate-row.se*row.critical)
            close(row.sim_hi, row.estimate+row.se*row.critical)
        close(ci.loc[name,"estimate"],means.loc[(tag,20),"now"]-means.loc[("111",20),"now"])
        close(w.loc[name,"estimate"],within.loc[tag,"rmse"] - within.loc["111","rmse"])
        close(h.loc[(tag,"hole"),"now_vs_111"],h.loc[(tag,"hole"),"now"]-h.loc[("111","hole"),"now"])
    print(phase, "paired checks passed", tags)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["A","B"], nargs="+")
    for phase in parser.parse_args().phase:
        verify(phase)
