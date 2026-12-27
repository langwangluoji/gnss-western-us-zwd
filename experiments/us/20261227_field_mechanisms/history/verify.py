"""Check all 56 history effects from lightweight evidence without observations."""

from history import HERE, SP, SOURCE, P, digest, read, one, Blocks
import numpy as np
import pandas as pd


def close(a, b):
    # Layout-mean counts above 10,000 are rounded to 12 significant digits.
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=2e-9)


def synthetic():
    rng = np.random.default_rng(20261227)
    ts = np.arange(100) * 48
    mask = rng.random((len(ts), 12)) < 0.4
    mask[:, 0] = False
    mask[:, 1] = False
    mask[0, 1] = True
    e = rng.normal(size=(3, *mask.shape))
    block = Blocks(ts, rng.normal(size=(12, 2)), draws=8)
    got = one(e, mask, block)
    for k, draw in enumerate(block.B):
        w = draw[block.t, None] * mask
        num = (w * e**2).sum(axis=1)
        den = w.sum(axis=0)
        use = den > 0
        close(
            got[:, k],
            np.average(
                np.sqrt(num[:, use] / den[use]), weights=block.station[k, use], axis=1
            ),
        )


def public():
    inp = read(HERE / "checks.json")
    assert inp["plan"] == digest(HERE / "plan.json")
    assert inp["source"]["paired.py"] == digest(SP / "paired.py")
    assert inp["source"]["spatial_plan.json"] == digest(SP / "plan.json")
    for k in ("pathway.py", "resampling.py", "dev_statistics.py"):
        assert inp["source"][k] == digest(SOURCE / k)
    assert inp["representatives"] == 177 and inp["trajectories"] == 29698
    assert inp["threshold_n"] == 223 * 180 * 3 and len(inp["fits"]) == 10
    members = pd.read_csv(HERE / "members.csv")
    groups = ["model", "h", "group"]
    metrics = ["sites", "records", "km", "change", "rmse"]
    assert len(members) == 300 and (members.groupby(groups).size() == 6).all()
    assert (members.query("group=='near'").km < 50).all()
    assert (members.query("group=='far'").km >= 50).all()
    assert (members.query("group=='low'").change < inp["shift_cut_mm"]).all()
    assert (members.query("group=='high'").change >= inp["shift_cut_mm"]).all()
    for _, v in members.groupby(["model", "h", "seed", "layout"]):
        n = v.set_index("group").records
        assert n["high"] + n["low"] == n["near"] + n["far"] == n["all"] == 29698
    summary = pd.read_csv(HERE / "scores.csv").set_index(groups).sort_index()
    close(summary[metrics], members.groupby(groups)[metrics].mean())
    ci = pd.read_csv(HERE / "effects.csv")
    assert len(ci) == ci.name.nunique() == 56 and (ci.valid_draws == 4096).all()
    close(ci.sim_lo, ci.estimate - ci.critical * ci.se)
    close(ci.sim_hi, ci.estimate + ci.critical * ci.se)
    seed_scores = members.groupby([*groups, "seed"]).rmse.mean()
    for row in ci.itertuples():
        model, label, g = row.name.split("/")
        h = int(label[1:])
        for seed in P["seeds"]:
            effect = 0.0
            for i, gg in enumerate(g.split("-")):
                effect += (-1) ** i * (
                    seed_scores.loc[model, h, gg, seed]
                    - seed_scores.loc["111", h, gg, seed]
                )
            close(effect, getattr(row, f"s{seed}"))
        close((row.s17 + row.s42) / 2, row.estimate)


if __name__ == "__main__":
    synthetic()
    public()
    print(
        "Passed weighted synthetic example, membership and all history contrast checks."
    )
