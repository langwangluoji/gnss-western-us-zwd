"""Reconstruct window scores by iterating over valid release-day subsets."""

import json
import numpy as np
import pandas as pd
from match_sites import EVIDENCE, HERE, sha, dump, PERIOD
from matched_scores import load_region
from paired_daily import read

BANDS = {
    "D1": (1, 1),
    "D1-7": (1, 7),
    "D30": (30, 30),
    "D90": (90, 90),
    "D1-30": (1, 30),
    "D1-90": (1, 90),
    "D31-90": (31, 90),
}


def direct(d, pred, ndays):
    d = d.sort_values("date")
    if len(d) < 60:
        return []
    keep = d.date.dt.dayofyear.to_numpy() - 1
    label = d[["S", "H", "G"]].to_numpy()
    out = []
    for key, (i, j) in BANDS.items():
        origin, inds = np.where(
            (keep[None, :] >= np.arange(ndays - 90)[:, None] + i)
            & (keep[None, :] <= np.arange(ndays - 90)[:, None] + j)
        )
        lead = keep[inds] - origin - 1
        n = np.bincount(origin, minlength=ndays - 90)
        use = n >= np.ceil(0.8 * (j - i + 1))
        if use.sum() < 10:
            continue

        def pooled(a):
            return np.bincount(origin, a, minlength=ndays - 90)[use] / n[use]

        y = np.stack([pooled(row[inds]) for row in label.T], axis=1)
        for k, v in pred.items():
            z = pooled(v[origin, lead])
            e = z[:, None] - y
            row = dict(model=k, endpoint=key, starts=use.sum())
            for name, b in zip(["S", "H", "G"], e.T):
                row[name + "_rmse"] = np.linalg.norm(b) / np.sqrt(len(b))
                row[name + "_mae"] = abs(b).mean()
                row[name + "_bias"] = b.mean()
            out.append(row)
    return out


def main():
    m = json.loads((EVIDENCE / "results.json").read_bytes())
    for k, v in m["scores"].items():
        assert sha(EVIDENCE / (k + ".csv")) == v
    x = read()
    x = x[x.panel == "assessment"]
    rows = []
    for reg in PERIOD:
        for year in PERIOD[reg]:
            panel, pred = load_region(reg, year)
            for k, d in x[(x.region == reg) & (x.year == year)].groupby("station"):
                ix = list(panel.names).index(k)
                p = {v: a[:, ix] for v, a in pred.items()}
                for a in direct(d, p, len(panel.y)):
                    rows.append(dict(station=k, year=year, region=reg, **a))
    a = pd.DataFrame(rows)
    b = pd.read_csv(EVIDENCE / "station_scores.csv")
    both = a.merge(
        b, on=["station", "year", "region", "model", "endpoint"], validate="one_to_one"
    )
    assert len(both) == len(a) == len(b)
    assert (both.starts_x == both.starts_y).all()
    errors = {
        k: (both[k + "_x"] - both[k + "_y"]).abs().max()
        for k in a.columns
        if k.endswith(("_rmse", "_bias", "_mae"))
    }
    assert max(errors.values()) < 5.2e-9
    info = dict(
        table=sha(EVIDENCE / "results.json"),
        code=sha(HERE / "recount.py"),
        rows=len(a),
        dates=int(both.starts_x.sum()),
        worst={k: float(v) for k, v in errors.items()},
    )
    dump(info, EVIDENCE / "recount.json")
    print(info)


if __name__ == "__main__":
    main()
