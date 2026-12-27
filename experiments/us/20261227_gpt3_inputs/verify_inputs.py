"""Verify public training and evaluation evidence with NumPy and pandas only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
P = D / "paired"
H = D / "holes"
OLD = D.parent / "20261227_gpt3_field"
sys.path.insert(0,str(OLD))
from verify_gpt3 import read, digest, frame, same, decision, LEADS, A, F

ARMS = ("feature","residual")


def provenance():
    lock = read(D / "lock.json")
    old = read(OLD / "lock.json")
    assert lock["calendar"] == old["climate"] and lock["schedule"] == old["schedule"]
    assert lock["steps"] == 26000 and lock["seeds"] == [17,42]
    sources = {**old["sources"], **lock["sources"]}
    for name, sha in sources.items():
        assert digest(D.parent / name) == sha, name
    expected = {}
    for tag, size in zip(ARMS, (473483,471883)):
        checks = lock["checks"][tag]
        assert checks["parameters"] == size and checks["loss_restore_abs"] < 1e-6
        assert checks["height_grad"] > 0
        if tag == "feature":
            assert checks["initial_change_mm"] == 0.
            assert len(checks["extra_grads"]) == 6 and min(checks["extra_grads"].values()) > 0
        pilot = read(D / f"pilot_{tag}.json")
        assert pilot["passed"] and max(pilot["change"]) <= 1
        assert pilot["record"]["lock"] == digest(D/"lock.json")
        assert pilot["record"]["steps"] == 1000
        training = read(D / f"training_{tag}.json")
        for seed in lock["seeds"]:
            rec = training[str(seed)]
            assert (rec["arm"],rec["seed"],rec["steps"]) == (tag,seed,26000)
            assert rec["lock"] == digest(D/"lock.json")
            expected[f"{tag}_{seed}"] = rec["dev"]
    replay = read(D/"replay_inputs.json")
    assert replay["program"] == digest(D/"field_checks.py")
    assert replay["plan"] == digest(D/"diagnostics_plan.json")
    assert replay["lock"] == digest(D/"lock.json") and expected == replay["exact"]
    before = read(OLD/"reproduction.json")["exact_error_arrays"]
    ref = {k:v for k,v in before.items() if k.startswith("111_")}
    edge = {k:v for k,v in before.items() if k.startswith("gpt3_")}
    scores = read(P/"scores.json")
    check = read(P/"contrast_checks.json")
    other = read(D/"secondary.json")
    assert scores["errors"] == check["inputs"] == {**ref,**expected}
    assert other["errors"] == {**edge,**expected}
    assert other["table"] == digest(D/"secondary.csv")
    assert other["program"] == digest(D/"secondary.py")
    assert check["historical_replay"] and check["family"] == list(ARMS)
    assert check["code"] == digest(A/"contrasts.py")
    assert scores["program"] == check["readers"] == digest(A/"scores.py")
    assert scores["blocks"] == other["blocks"] == read(OLD/"paired/scores.json")["blocks"]
    for name, sha in scores["tables"].items():
        assert sha == digest(P/f"{name}.csv")
    for name, sha in scores["inputs"].items():
        assert sha == digest(F/name)


def codes(frame):
    return frame.set_index(["model","density"]).sort_index()


def paired():
    df = frame(P/"detail.csv")
    assert len(df)==54 and df.sites.eq(211).all() and df.n.eq(33214).all()
    assert not df.duplicated(["model","layout","seed"]).any()
    assert set(df.seed)=={17,42} and set(df.density)=={10,20,40}
    idx = ["density","seed","layout"]
    original = frame(OLD/"paired/detail.csv")
    def control(d):
        return d.query("model=='111'").set_index(idx).sort_index()
    pd.testing.assert_frame_equal(control(df),control(original), check_exact=True)
    same(df.future, df[LEADS[1:7]].mean(axis=1))
    summary = codes(frame(P/"means.csv"))
    for tag in ARMS:
        pd.testing.assert_index_equal(df[df.model==tag].set_index(idx).sort_index().index,
                                      control(df).index)
    mean = df.drop(columns=["layout","seed"]).groupby(["model","density"]).mean()
    same(summary[mean.columns], mean)
    for seed in (17,42):
        sub = df[df.seed==seed].groupby(["model","density"])[["now","future"]].mean()
        same(summary[[f"now{seed}",f"future{seed}"]],sub)
    all_methods = pd.concat([summary,codes(frame(OLD/"paired/means.csv").query("model=='gpt3'"))])
    def change(name):
        left,right = name.split("-")
        return all_methods.loc[(left,20)] - all_methods.loc[(right,20)]
    primary = frame(P/"ci.csv")
    supplementary = frame(D/"secondary.csv")
    assert len(primary)==12 and len(supplementary)==6
    for family in [primary,supplementary]:
        assert family.valid_draws.eq(4096).all()
        for row in family.itertuples():
            diff = change(row.name)
            same(row.estimate,diff[row.endpoint])
            if family is supplementary:
                same([row.seed17,row.seed42],[diff[row.endpoint+"17"],diff[row.endpoint+"42"]])
        ci = family.dropna(subset=["critical"])
        same(ci.sim_hi-ci.estimate,ci.se*ci.critical)
        same(ci.estimate-ci.sim_lo,ci.se*ci.critical)
    main = primary.query("endpoint=='now' and sampling=='two_way'").set_index("name")
    assert main.critical.nunique()==1 and set(main.index)=={f"{tag}-111" for tag in ARMS}
    for tag in ARMS:
        diff = change(tag+"-111")
        ci = main.loc[tag+"-111"]
        passed = decision(ci.estimate, [diff.now17,diff.now42], ci.sim_hi, diff.future)
        print(tag,"now",float(diff.now),"future",float(diff.future),"passes",passed)
    return df


def interventions(df):
    v = frame(D/"neutral.csv")
    assert len(v)==24 and set(zip(v.model,v.neutral)) == {
        ("feature","both"),("feature","query"),("feature","reference"),("residual","both")}
    sub = df[df.density==20]
    panel = v.merge(sub,on=["model","seed","layout"], validate="many_to_one")
    assert len(panel)==24
    for key in ("now","future"):
        same(panel[key+"_x"] - panel[key+"_y"],panel["delta_"+key])
    cols = LEADS + ["delta_now","delta_future","rms_shift_now"]
    same(v.groupby(["model","neutral"])[cols].mean(),frame(D/"neutral_means.csv")[cols])
    support = read(H/"holes.json")
    assert digest(H/"hole_support.csv") == digest(OLD/"holes/hole_support.csv")
    assert (support["issues"],support["references"],support["skipped"]) == (48,182,0)
    holes = frame(H/"hole_members.csv")
    assert len(holes)==36
    previous = frame(OLD/"holes/hole_members.csv")
    pd.testing.assert_frame_equal(holes.query("model=='111'"),previous.query("model=='111'"))
    means = holes.groupby(["model","mask"])[LEADS].mean()
    same(means,frame(H/"hole_means.csv")[LEADS])
    assert read(H/"intervals.json")["program"] == digest(D/"field_checks.py")
    intervals = frame(H/"intervals.csv")
    check_family(intervals)
    for row in intervals.itertuples():
        tag = row.name.split("-")[0]
        same(row.estimate,means.loc[(tag,"hole"),"now"]-means.loc[("111","hole"),"now"])
    timing = frame(D/"latency.csv")
    assert len(timing)==6 and timing.median_ms.gt(0).all()
    same(timing.parameters,471883+1600*(timing.model=="feature").astype(int))


def check_family(intervals):
    assert len(intervals) == 2 and set(intervals.name) == {tag+"-111" for tag in ARMS}
    assert intervals.critical.nunique() == 1 and intervals.valid_draws.eq(4096).all()
    same(intervals.estimate - intervals.sim_lo, intervals.se * intervals.critical)
    same(intervals.sim_hi - intervals.estimate, intervals.se * intervals.critical)


def spatial():
    groups = ["density","group","bin"]
    strata = frame(P/"strata.csv")
    summary = frame(P/"groups.csv").set_index(groups).sort_index()
    means = strata.groupby(groups + ["model"]).macro.mean().unstack()
    pd.testing.assert_index_equal(means.index, summary.index)
    same(summary[["original",*ARMS]], means[["111",*ARMS]])
    for tag in ARMS:
        same(summary[tag+"_change"],summary[tag]-summary.original)
    review = read(D/"distance.json")
    assert review["program"] == digest(D/"distance_review.py")
    assert review["scores"] == digest(P/"scores.json")
    dist = frame(D/"distance.csv").set_index(["minimum","bin"]).sort_index()
    assert set(dist.index) == {(n,k) for n in (1,6,24) for k in range(5)} and len(dist)==15
    cols = ["min_sites","max_sites","original","residual","feature_change","residual_change"]
    same(dist.loc[1,cols],summary.loc[(20,"distance_km"),cols])
    same(dist.residual-dist.original,dist.residual_change)
    pairs = frame(P/"contrast_pairs.csv").query(
        "seed==0 and scale=='centred' and lo==0 and hi==25").set_index("model")
    assert len(pairs)==3 and pairs.pairs.eq(225).all() and pairs.records.eq(35938).all()
    intervals = frame(P/"contrast_intervals.csv")
    check_family(intervals)
    for row in intervals.itertuples():
        same(row.estimate,pairs.loc[row.name.split("-")[0],"rmse"]-pairs.loc["111","rmse"])


if __name__ == "__main__":
    provenance()
    interventions(paired())
    spatial()
    print("Checked paired 2019 data, train records, simultaneous contrasts, switches and spatial masks.")
