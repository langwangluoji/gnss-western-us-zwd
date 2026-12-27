"""Check the published aggregate arithmetic with no private observations."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parents[1] / "20261224_horizon90"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_windows(annual, summary):
    assert len(annual) == 3 * 4 * 7
    assert not annual.duplicated(["region", "year", "endpoint"]).any()
    assert annual.groupby(["region", "endpoint"]).year.nunique().eq(4).all()
    assert (
        len(summary) == 42
        and not summary.duplicated(["region", "cut", "endpoint"]).any()
    )
    archived = pd.read_csv(FROZEN / "evidence/paired_years.csv")
    old = archived.loc[
        (archived["sample"] == "pair")
        & (archived.period == "main")
        & (archived["mode"] == "standard")
        & archived.model.isin(["season", "persistence", "split"])
    ]
    joined = annual.merge(
        old, on=["region", "year", "endpoint"], suffixes=["", "_archive"]
    )
    assert len(joined) == 180
    for field in ["records", "sites"]:
        assert joined[field].eq(joined[field + "_archive"]).all()
    for model, g in joined.groupby("model"):
        np.testing.assert_allclose(g[model], g.rmse, atol=1e-7, rtol=0)
    for row in summary.itertuples():
        s = annual[(annual.region == row.region) & (annual.endpoint == row.endpoint)]
        cut = s[f"cut{row.cut}"]
        ref = s.split
        np.testing.assert_allclose(
            [row.delta, row.shortcut, row.split, row.season, row.persistence],
            [
                (cut - ref).mean(),
                cut.mean(),
                ref.mean(),
                s.season.mean(),
                s.persistence.mean(),
            ],
            rtol=0,
            atol=1.1e-7,
        )
        assert row.sim_lo <= row.delta <= row.sim_hi
        assert row.higher_years == (cut > ref).sum()
        if row.endpoint in ("D30", "D90", "D31-90", "D8-37"):
            np.testing.assert_array_equal(cut, s.season)
        if row.endpoint == "D4-7":
            np.testing.assert_array_equal(cut, ref if row.cut == 7 else s.season)


def check_memory(summary, sample):
    assert len(summary) == 3 * 2 * 3 * 90 and len(sample) == 3 * 2 * 3 * 10 * 4
    keys = ["region", "lead", "center", "part"]
    vals = ["x2", "y2", "xy", "centered_gain", "raw_gain"]
    for dat, ix in ((summary, keys), (sample, keys + ["year"])):
        assert not dat.duplicated(ix).any()
        assert dat.memory.abs().le(1).all() and dat.records.gt(0).all()
        indexed = dat.set_index(ix)[vals].sort_index()
        np.testing.assert_allclose(
            indexed.xs("network", level="part") + indexed.xs("contrast", level="part"),
            indexed.xs("all", level="part"),
            atol=1.1e-5,
            rtol=1e-8,
        )
    np.testing.assert_allclose(
        sample.xy / np.sqrt(sample.x2 * sample.y2), sample.memory, atol=1e-8
    )
    g = sample.groupby(keys)
    ix = summary.set_index(keys).loc[g.size().index]
    np.testing.assert_array_equal(g.records.sum(), ix.records)
    np.testing.assert_allclose(
        g[vals + ["memory"]].mean(), ix[vals + ["memory"]], rtol=1e-8, atol=1e-6
    )


def main():
    doc = json.loads((HERE / "checks.json").read_text("utf8"))
    assert sha(HERE / "plan.json") == doc["plan_sha256"]
    assert sha(HERE / "horizon.py") == doc["method_sha256"]
    manifest = pd.read_csv(FROZEN / "frozen_outputs.csv").set_index("relative").sha256
    entries = [(k, v) for k, v in doc["inputs"].items() if k.startswith("forecasts/")]
    assert len(entries) == 48 and all(manifest[k] == v for k, v in entries)
    assert (
        json.loads((FROZEN / "release_receipt.json").read_bytes())["commit"]
        == doc["archive"]
    )
    data = {}
    for key, expected in doc["outputs"].items():
        path = HERE / (key + ".csv")
        assert sha(path) == expected
        data[key] = pd.read_csv(path)
    check_windows(data["annual"], data["windows"])
    check_memory(data["memory"], data["memory_years"])
    original = data["windows"].query("region=='original'").reset_index(drop=True)
    sensitivity = data["block_sensitivity"]
    assert len(sensitivity) == 28 and set(sensitivity.block) == {30, 120}
    cols = ["region", "endpoint", "cut", "delta", "shortcut"]
    for _, g in sensitivity.groupby("block"):
        pd.testing.assert_frame_equal(g[cols].reset_index(drop=True), original[cols])
        assert (g.sim_lo <= g.delta).all() and (g.delta <= g.sim_hi).all()
    for d in doc["decisions"]:
        sel = data["windows"].loc[data["windows"].cut == d["cut"]]
        a = sel[sel.region == "original"].sim_hi.max()
        b = sel[sel.region != "original"].delta.max()
        np.testing.assert_allclose(
            [a, b], [d["worst_original_bound_mm"], d["worst_other_delta_mm"]]
        )
        assert d["passed"] == (a < doc["tolerance_mm"] and b <= doc["tolerance_mm"])
    print(
        "Verified hashes, 180 archived scores, 42 policy contrasts, alternate blocks and memory projections."
    )


if __name__ == "__main__":
    main()
