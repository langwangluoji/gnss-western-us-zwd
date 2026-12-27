"""Check the GPT3 study using aggregate data without station series, weights or CUDA."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
A = B.parent / "20261227_architecture_refinement"
F = B.parent / "20261225_field_learning"
P = B / "paired"
H = B / "holes"
LEADS = ["now", *[f"h{i}" for i in range(1, 7)], "future"]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame(path):
    return pd.read_csv(path, dtype={"model":str, "parent":str, "group":str})


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=2e-9)


def decision(change, seeds, upper, future):
    assert len(seeds) == 2 and np.isfinite([change, *seeds, upper, future]).all()
    return bool(change <= -.10 and max(seeds) < 0 and upper < 0 and future <= .05)


def provenance():
    lock = read(B / "lock.json")
    replay = read(A / "replay.json")
    assert lock["updates"] == 26000 and lock["zero"] == 0 and lock["parameters"] == 471884
    assert lock["schedule"] == {str(c["seed"]): c["schedule"] for c in replay["controls"] if c["exact"]}
    for rec in (lock["sources"], read(B / "supplement.json")["sha256"],
                read(B / "kriging_ties.json")["sha256"]):
        for name, sha in rec.items():
            assert sha == digest(B.parent / name), name
    pilot = read(B / "pilot.json")
    assert pilot["record"]["steps"] == 1000 and pilot["grad"] > 0
    assert pilot["passed"] and max(pilot["difference"]) <= 1
    assert pilot["record"]["lock"] == digest(B / "lock.json")
    training = read(B / "training.json")
    assert set(training) == {"gpt3_17", "gpt3_42"}
    hashes = {f"111_{c['seed']}": c["errors"] for c in replay["controls"]}
    for name, rec in training.items():
        assert name == "gpt3_" + str(rec["seed"]) and rec["arm"] == "gpt3"
        assert rec["steps"] == 26000 and abs(rec["alpha"]) <= 1
        assert rec["lock"] == digest(B / "lock.json")
        assert len(set([rec["curve"], rec["weights"], rec["dev"]])) == 3
        hashes[name] = rec["dev"]
    reproduction = read(B / "reproduction.json")
    assert reproduction["program"] == digest(B / "diagnostics.py")
    assert reproduction["calendar"] == lock["climate"]
    assert reproduction["lock"] == digest(B / "lock.json")
    scores = read(P / "scores.json")
    pairs = read(P / "contrast_checks.json")
    assert scores["errors"] == hashes == reproduction["exact_error_arrays"] == pairs["inputs"]
    assert pairs["family"] == ["gpt3"] and pairs["historical_replay"]
    assert pairs["code"] == digest(A / "contrasts.py")
    assert pairs["readers"] == scores["program"] == digest(A / "scores.py")
    for name, sha in scores["inputs"].items():
        assert sha == digest(F / name)
    for name, sha in scores["tables"].items():
        assert sha == digest(P / (name + ".csv"))
    blocks = scores["blocks"]
    assert (blocks["days"], blocks["km"], blocks["draws"]) == (14, 200, 4096)
    assert blocks == read(B / "headroom.json")["blocks"]
    assert scores["data"] == read(H / "holes.json")["contract"] == read(B / "headroom.json")["contract"]


def check_means():
    data = frame(P / "detail.csv")
    ix = ["model", "density", "seed", "layout"]
    assert len(data) == 36 and not data.duplicated(ix).any()
    assert data.sites.eq(211).all() and data.n.eq(33214).all()
    assert set(data.seed) == {17, 42} and set(data.density) == {10, 20, 40}
    assert data.groupby(ix[:3]).size().eq(3).all()
    same(data.future, data[LEADS[1:7]].mean(axis=1))
    old = frame(A / "results_A/detail.csv")
    for m in (old, data):
        assert len(m[m.model == "111"]) == 18
    def control(m):
        return m[m.model == "111"].set_index(ix).sort_index()
    pd.testing.assert_frame_equal(control(old), control(data), check_exact=True)
    summary = frame(P / "means.csv").set_index(ix[:2]).sort_index()
    avg = data.groupby(ix[:2]).mean(numeric_only=True).drop(columns="seed")
    same(summary[avg.columns], avg)
    for seed in (17, 42):
        by_seed = data[data.seed == seed].groupby(ix[:2])[["now", "future"]].mean()
        same(summary[[f"now{seed}", f"future{seed}"]], by_seed)
    diff = summary.loc[("gpt3", 20)] - summary.loc[("111", 20)]
    ci = frame(P / "ci.csv")
    assert len(ci) == 6 and ci.name.eq("gpt3-111").all() and ci.valid_draws.eq(4096).all()
    for r in ci.itertuples():
        same(r.estimate, diff[r.endpoint])
    main = ci.query("endpoint == 'now' and sampling == 'two_way'").squeeze()
    same(main.sim_hi, main.estimate + main.critical * main.se)
    same(main.sim_lo, main.estimate - main.critical * main.se)
    keep = decision(main.estimate, [diff.now17, diff.now42], main.sim_hi, diff.future)
    print("gpt3-111", main.estimate, (main.sim_lo, main.sim_hi),
          "future", diff.future, "passes", keep)
    return data, summary


def diagnostics(data, summary):
    single = frame(B / "standalone.csv").iloc[0]
    assert single.n == 33214 and single.sites == 211
    same(single.future, single[LEADS[1:7]].mean())
    k = frame(B / "kriging.csv")
    assert len(k) == 9 and set(k.layout) == set(data.layout) and k.issues.eq(180).all()
    assert k.n.eq(33214).all() and k.sites.eq(211).all()
    same(k.gpt3_kriging_mm - k.kriging_mm, k.delta_mm)
    ties = read(B / "kriging_ties.json")["layouts"]
    old = frame(F / "review_classical_detail.csv").query("model == 'kriging'").set_index("layout")
    for r in k.itertuples():
        change = ties[r.layout]["history"]["macro_shift_mm"][0]
        same(abs(old.loc[r.layout, "now"] - r.kriging_mm), change)
    inter = frame(B / "interventions.csv")
    assert len(inter) == len(data)
    assert set(zip(inter.model, inter.parent)) == {("full","111"), ("off","gpt3")}
    check = inter.merge(data.rename(columns={"model":"parent"}),
        on=["parent","density","seed","layout"], how="outer", validate="1:1")
    for key in ("now", "future"):
        same(check[key + "_x"] - check[key + "_y"], check["change_" + key])
    cols = LEADS + ["change_now","change_future","rms_shift_now"]
    same(inter.groupby(["model","density"])[cols].mean(), frame(B / "intervention_means.csv")[cols])
    assert digest(H / "hole_support.csv") == digest(A / "results_A/hole_support.csv")
    holes = read(H / "holes.json")
    assert holes["issues"] == 48 and holes["references"] == 182 and holes["skipped"] == 0
    assert holes["program"] == digest(A / "holes.py")
    members = frame(H / "hole_members.csv")
    assert len(members) == 24 and members.groupby(["model","mask"]).size().eq(6).all()
    same(members.groupby(["model","mask"])[LEADS].mean(), frame(H / "hole_means.csv")[LEADS])
    old = frame(A / "results_A/hole_members.csv")
    pd.testing.assert_frame_equal(old[old.model == "111"], members[members.model == "111"])
    extra = read(H / "exploratory.json")
    assert extra["source"] == digest(H / "holes.json")
    assert extra["program"] == digest(B / "hole_intervals.py")
    assert extra["valid_now"] == 8816 and extra["sites_now"] == 211
    explored = frame(H / "exploratory.csv").set_index("name")
    delta = members.groupby(["model","mask"]).now.mean().unstack()
    cost = delta.loc["gpt3"] - delta.loc["111"]
    same(explored.loc[["intact","hole","hole-minus-intact"], "estimate"],
         [cost.intact, cost.hole, cost.hole - cost.intact])
    assert explored.valid_draws.eq(4096).all()
    same(explored.sim_hi - explored.estimate, explored.critical * explored.se)
    same(explored.estimate - explored.sim_lo, explored.critical * explored.se)
    timing = frame(B / "latency.csv")
    assert len(timing) == 4 and (timing.median_ms > 0).all()
    same(timing.parameters, 471883 + (timing.model == "gpt3").astype(int))
    rec = read(B / "headroom.json")
    assert rec["nested"] and rec["plan"] == digest(B / "headroom_plan.json")
    assert rec["program"] == digest(B / "headroom.py")
    head = frame(B / "headroom_layouts.csv").groupby("group")[LEADS].mean()
    same(head.loc[["91","182","363"]], summary.loc["111", LEADS])
    for row in frame(B / "headroom.csv").itertuples():
        a, b = row.name.split("-")
        gap = head.loc[a] - head.loc[b]
        same([gap.now, gap.future], [row.estimate, row.future])
    print("Verified public tables, reference replays, masks, contrasts and diagnostic parents.")


if __name__ == "__main__":
    provenance()
    diagnostics(*check_means())
