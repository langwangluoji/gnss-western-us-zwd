"""Independent arithmetic from raw daily series and the sealed forecast matrices."""

from pathlib import Path
import sys
import math
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from stable_design import (
    YEAR,
    F,
    X,
    REGIONS,
    STORE,
    SCORES,
    load,
    read,
    write,
    digest,
    table,
)
from spatial_release import released
from observations import truth
from crossfit import data, YEARS
from stable_issue import annual

WINDOWS = [
    (1, 1),
    (2, 7),
    (1, 7),
    (8, 14),
    (15, 30),
    (30, 30),
    (31, 60),
    (61, 90),
    (90, 90),
    (1, 30),
    (1, 90),
    (31, 90),
    (8, 90),
    (8, 30),
]
BANDS = {("D" + str(i) if i == j else "D%d-%d" % (i, j)): (i, j) for i, j in WINDOWS}
WEEKS = {"W" + str(i + 1): (7 * i + 1, min(90, 7 * (i + 1))) for i in range(13)}
DAYS = {"D" + str(i): (i, i) for i in range(1, 91)}
SELECT = (
    "S",
    "B",
    "short_B",
    "short_S",
    "R",
    "short_R",
    "T",
    "short_T",
    "M",
    "short_M",
)


def load_region(r):
    t = read(F / "files.csv")
    p = STORE / "issued" / r
    q = STORE / "outcomes" / (r + ".npz")
    assert digest(q) == load(F / "target_inputs.json")[r]["file"]
    arr = {}
    for row in t[t.region == r].itertuples():
        f = p / row.name
        assert digest(f) == row.sha256
        if f.suffix == ".npy":
            arr[f.stem] = np.load(f, mmap_mode="r")
    with np.load(q) as a, np.load(p / "metadata.npz") as m:
        assert np.array_equal(m["names"], a["stations"])
        z = a["z"].astype(float)
    assert len(arr) == 18 and len(z) == 334
    return z, arr


def indices(z):
    return z[np.arange(244)[:, None] + np.arange(1, 91)[None, :]]


def recalc(z, arr, details):
    o = indices(z)
    eligible = np.isfinite(z).sum(0) >= 180
    rows = []
    rules = [("days", DAYS), ("weeks", WEEKS), ("band", BANDS)]
    for mode, endpoints in rules:
        for name, (i, j) in endpoints.items():
            observed = o[:, i - 1 : j, :]
            valid = np.isfinite(observed)
            count = valid.sum(1)
            den = count.clip(min=1)
            truth = np.nansum(observed, 1) / den
            choices = {}
            for q in ("standard", "complete"):
                if mode == "days" and q == "complete":
                    continue
                h = j - i + 1
                take = count >= (h if q == "complete" else math.ceil(4 * h / 5))
                site = eligible & (take.sum(0) >= 30)
                choices[q] = take, site
            for label, f in arr.items():
                d = f[:, :, i - 1 : j].transpose(0, 2, 1)
                diff = np.sum(np.where(valid, d, 0), 1, dtype=np.float64) / den - truth
                for q, (mask, site) in choices.items():
                    keep = mask[:, site]
                    e = np.where(keep, diff[:, site], 0.0)
                    n = keep.sum(0)

                    def av(x):
                        return x.sum(0) / n

                    s = av(e**2)
                    rows.append(
                        dict(
                            region=details,
                            series=mode,
                            endpoint=name,
                            model=label,
                            support=q,
                            sites=site.sum(),
                            records=n.sum(),
                            rmse=np.sqrt(s).mean(),
                            mse=s.mean(),
                            mae=av(abs(e)).mean(),
                            pooled_rmse=np.sqrt((e**2).sum() / n.sum()),
                            bias=av(e).mean(),
                            target=av(np.where(keep, truth[:, site], 0)).mean(),
                        )
                    )
    return pd.DataFrame(rows)


def compare(a, b, keys, counts, metrics):
    assert len(a) == len(b)
    z = a.merge(b, on=keys, validate="one_to_one", suffixes=("_check", ""))
    assert len(z) == len(a)
    out = {"rows": len(z)}
    for k in counts:
        assert (z[k + "_check"] == z[k]).all()
    for k in metrics:
        diff = np.abs(z[k + "_check"] - z[k])
        assert np.isfinite(diff).all()
        out[k] = float(diff.max())
        assert out[k] < 1e-6
    return out


def old(r, y):
    h = data(r, y, "query")
    c, _ = annual({k: h[k] for k in ("S", "T", "M")}, r, y, data(r, 2017, "query"))
    out = {}
    for k, v in c.items():
        if k not in SELECT:
            continue
        j = np.arange(len(v) - 90)[:, None] + np.arange(1, 91)[None, :]
        a = v[j].astype("f4")
        out[k] = a
        t = a.copy()
        t[:, :7, :] = h["early"].transpose(0, 2, 1)
        out["short_" + k] = t
    return truth(r, y), out


def dates(y, lag):
    hist = pd.date_range(str(y) + "-01-01", str(y) + "-12-31")
    fresh = pd.date_range("2026-01-01", "2026-11-30")
    # Join the complete 91-date issue calendar, and optionally the second calendar.
    x = hist.strftime("%m%d").to_numpy()
    v = fresh.strftime("%m%d").to_numpy()
    j = {k: i for i, k in enumerate(x)}
    matched = []
    for i, t in enumerate(v[: 244 - lag]):
        q = j[t]
        if all(
            np.array_equal(v[i + d : i + d + 91], x[q + d : q + d + 91])
            for d in {0, lag}
        ):
            matched.append((q, i))
    a, b = np.asarray(matched).T
    return (a[:, None] + np.arange(1, 91)), (b[:, None] + np.arange(1, 91))


def check_change(r, z, f, y, lag, oldz, oldarr):
    a, b = dates(y, lag)
    ai, bi = a[:, 0] - 1, b[:, 0] - 1
    site = (np.isfinite(oldz).sum(0) >= 180) & (np.isfinite(z).sum(0) >= 180)
    obs = z[b] - oldz[a]
    if lag:
        obs = (z[b + lag] - oldz[a + lag] - obs) * 0.5
    else:
        obs = obs / np.sqrt(2.0)
    ok = np.isfinite(obs)
    rows = []
    for model in SELECT:
        recent = f[model].transpose(0, 2, 1)
        past = oldarr[model]
        pred = recent[bi].astype(float) - past[ai]
        if lag:
            pred = (recent[bi + lag].astype(float) - past[ai + lag] - pred) * 0.5
        else:
            pred = pred / np.sqrt(2.0)
        for e in ("D1", "D1-7", "D8-30", "D1-30", "D1-90", "D31-90", "D30", "D90"):
            i, j = BANDS[e]
            m = ok[:, i - 1 : j]
            cnt = m.sum(1)
            den = cnt.clip(min=1)

            def avg(q):
                return np.sum(np.where(m, q[:, i - 1 : j], 0), axis=1) / den

            error = avg(pred - obs)
            ytrue = avg(obs)
            for support in ("standard", "complete"):
                h = j - i + 1
                valid = cnt >= (math.ceil(0.8 * h) if support == "standard" else h)
                n = valid.sum(0)
                use = site & (n >= 30)

                def mse(v):
                    return np.sum(np.where(valid, v**2, 0), axis=0)[use] / n[use]

                sq = mse(error)
                zs = mse(ytrue)
                rows.append(
                    dict(
                        region=r,
                        year=y,
                        lag=lag,
                        model=model,
                        support=support,
                        endpoint=e,
                        cases=n[use].sum(),
                        sites=use.sum(),
                        rmse=np.sqrt(sq).mean(),
                        zero_rmse=np.sqrt(zs).mean(),
                        target_sq=zs.mean(),
                        model_sq=sq.mean(),
                    )
                )
    return pd.DataFrame(rows)


def run():
    commit = released()
    first = load(SCORES / "summary.json")
    second = load(SCORES / "difference_summary.json")
    for series in [first["hashes"], second["files"]]:
        for name, dig in series.items():
            assert digest(SCORES / (name + ".csv")) == dig
    file = STORE / "results/all_changes.csv.gz"
    assert digest(file) == second["local"]
    direct = []
    change = []
    for r in REGIONS:
        z, f = load_region(r)
        direct.append(recalc(z, f, r))
        for y in YEARS:
            source = old(r, y)
            for lag in (0, 90):
                change.append(check_change(r, z, f, y, lag, *source))
            print(r, y, flush=True)
    keys = ["series", "support", "endpoint", "model"]
    original = pd.concat(
        [read(SCORES / (k + ".csv")) for k in ("bands", "weeks", "daily")]
    )
    new = pd.concat(direct, ignore_index=True)
    agg = compare(
        new,
        original,
        ["region", *keys],
        ["sites", "records"],
        ["rmse", "bias", "mse", "mae", "pooled_rmse", "target"],
    )
    a = new.groupby(keys, as_index=False).agg(
        sites=("sites", "sum"),
        records=("records", "sum"),
        rmse=("rmse", "mean"),
        mse=("mse", "mean"),
    )
    pooled = compare(
        a, read(SCORES / "mean.csv"), keys, ["sites", "records"], ["rmse", "mse"]
    )
    ch = pd.concat(change, ignore_index=True)
    keys = ["lag", "model", "support", "endpoint"]
    alt = compare(
        ch,
        read(file),
        ["region", "year", *keys],
        ["sites", "cases"],
        ["rmse", "zero_rmse", "target_sq", "model_sq"],
    )
    reg = ch.groupby(keys, as_index=False).agg(
        cases=("cases", "sum"),
        rmse=("rmse", "mean"),
        model_sq=("model_sq", "mean"),
        target_sq=("target_sq", "mean"),
    )
    reg["vs_zero"] = 1 - reg.model_sq / reg.target_sq
    tot = compare(
        reg, read(SCORES / "change_average.csv"), keys, ["cases"], ["rmse", "vs_zero"]
    )
    out = dict(
        commit=commit,
        code=digest(Path(__file__)),
        direct=agg,
        averages=pooled,
        matched=alt,
        changes=tot,
    )
    print(out, flush=True)
    write(OUT / "recount.json", out)


if __name__ == "__main__":
    run()
