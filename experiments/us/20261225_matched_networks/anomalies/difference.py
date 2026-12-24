"""Evaluation of interannual changes on exactly matched calendar days.

All transforms act on complete forecast arrays at verification. The construction
uses no fitted coefficients. See design.json for the estimands.
"""

import calendar
from functools import lru_cache

import numpy as np
import pandas as pd

BANDS = {
    "D1": (1, 1),
    "D1-7": (1, 7),
    "D8-30": (8, 30),
    "D30": (30, 30),
    "D90": (90, 90),
    "D1-30": (1, 30),
    "D1-90": (1, 90),
    "D31-90": (31, 90),
}
LAGS = (0, 7, 30, 90)
MODELS = ("season", "short", "split", "gru", "persistence")
MEASURES = [
    "target_sq",
    "season_sq",
    "model_sq",
    "displacement_sq",
    "product",
    "gain_sq",
    "season_rms",
    "model_rms",
    "gain_rms",
    "first",
    "next",
    "late",
]
KEYS = ["lag", "support", "endpoint", "model"]
PAIR = ["a", "b"]


@lru_cache(10)
def monthdays(year):
    d = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    tags = d.month.to_numpy() * 100 + d.day.to_numpy()
    return np.lib.stride_tricks.sliding_window_view(tags, 91)


@lru_cache(40)
def matched(a, b):
    assert a < b
    aa, bb = monthdays(a), monthdays(b)
    lookup = {int(v): i for i, v in enumerate(bb[:, 0])}
    hits = []
    for i, u in enumerate(aa):
        j = lookup.get(int(u[0]))
        if j is not None and np.array_equal(u, bb[j]):
            hits.append([i, j])
    ai, bi = np.asarray(hits).T
    assert np.array_equal(aa[ai], bb[bi])
    if calendar.isleap(a) != calendar.isleap(b):
        assert ai[0] > 0
    else:
        assert len(ai) == len(aa)
    return ai, bi


def match_lag(ai, bi, lag):
    # Require true time separation in both years, including around leap days.
    if lag == 0:
        return np.arange(len(ai)), None
    p = np.searchsorted(ai, ai + lag)
    take = np.flatnonzero(p < len(ai))
    valid = (ai[p[take]] - ai[take] == lag) & (bi[p[take]] - bi[take] == lag)
    i = take[valid]
    return i, p[i]


def annual(A, B):
    ai, bi = matched(A["year"], B["year"])
    # Keep the leading and trailing dimensions in their original order.
    assert np.array_equal(A["names"], B["names"])
    site = (A["days"] >= 180) & (B["days"] >= 180)
    delta = {}
    for key in ("obs", *MODELS):
        # Align memory order so reductions over the same lead values use the
        # same summation order, including the exactly equal post-week control.
        delta[key] = np.subtract(A[key][ai], B[key][bi], dtype=np.float64, order="C")
        delta[key] /= np.sqrt(2)
    ok = np.isfinite(delta["obs"]) & site[None, :, None]
    delta["obs"][~ok] = 0.0
    return ai, bi, ok, delta


def transform(ai, bi, common, v, lag):
    if not lag:
        return common, v
    i, j = match_lag(ai, bi, lag)
    return common[i] & common[j], {k: (u[j] - u[i]) / np.sqrt(2) for k, u in v.items()}


def endpoint(good, z, lo, hi):
    mask = good[..., lo - 1 : hi]
    n = mask.sum(2)
    den = np.maximum(n, 1)

    def avg(v, i=lo, j=hi):
        ii, jj = max(i, lo), min(j, hi)
        if jj < ii:
            return np.zeros(n.shape)
        return (
            np.sum(
                v[..., ii - 1 : jj], 2, where=good[..., ii - 1 : jj], dtype=np.float64
            )
            / den
        )

    means = {k: avg(q) for k, q in z.items()}
    comp = {}
    if lo == 1 and hi in (30, 90):
        # e=e1+e2+e3 and short−season only differs on the first term.
        obs, ref = z["obs"], z["season"]
        comp = {
            k: avg(obs, i, j) - avg(ref, i, j)
            for k, i, j in [("first", 1, 7), ("next", 8, 30), ("late", 31, 90)]
        }
        np.testing.assert_allclose(
            sum(comp.values()), means["obs"] - means["season"], atol=1e-10, rtol=0
        )
    if lo >= 8:
        assert np.array_equal(means["short"], means["season"])
    return n, means, comp


def scores(lag, kind, name, eligible, t, comp, min_dates=30):
    m = eligible.sum(0)
    sel = m >= min_dates
    days = int(m[sel].sum())
    meta = dict(lag=lag, support=kind, endpoint=name, cases=days, sites=int(sel.sum()))
    if not np.any(sel):
        return [
            dict(**meta, model=k, **dict.fromkeys(MEASURES, np.nan)) for k in MODELS
        ]

    def per(v):
        return np.sum(v, 0, where=eligible)[sel] / m[sel]

    def mean(v):
        return float(np.mean(per(v)))

    y = t["obs"]
    c = t["season"]
    e = y - c
    base = per(e**2)
    ty = mean(y**2)
    out = []
    for k in MODELS:
        d = t[k] - c
        err = per((y - t[k]) ** 2)
        v = dict(
            **meta,
            model=k,
            target_sq=ty,
            season_sq=base.mean(),
            model_sq=err.mean(),
            displacement_sq=mean(d**2),
            product=mean(e * d),
            gain_sq=(base - err).mean(),
            season_rms=np.sqrt(base).mean(),
            model_rms=np.sqrt(err).mean(),
            gain_rms=(np.sqrt(base) - np.sqrt(err)).mean(),
            first=np.nan,
            next=np.nan,
            late=np.nan,
        )
        assert abs(v["gain_sq"] - 2 * v["product"] + v["displacement_sq"]) < 1.0e-7
        if k == "short" and comp:
            for label, b in comp.items():
                v[label] = mean(2 * d * b) - (
                    v["displacement_sq"] if label == "first" else 0
                )
            assert abs(sum(v[j] for j in comp) - v["gain_sq"]) < 1.0e-8
        out.append(v)
    return out


def analyze(a, b):
    with np.errstate(invalid="raise", over="raise", divide="raise"):
        raw = annual(a, b)
        records = []
        for lag in LAGS:
            good, z = transform(*raw, lag)
            for name, (lo, hi) in BANDS.items():
                n, t, comp = endpoint(good, z, lo, hi)
                for key, mask in [
                    ("standard", n * 5 >= 4 * (hi - lo + 1)),
                    ("complete", n == hi - lo + 1),
                ]:
                    records.extend(scores(lag, key, name, mask, t, comp))
            del good, z
        return pd.DataFrame(records).assign(a=a["year"], b=b["year"])


def ratios(z):
    d = z.copy()

    def safe(x, y):
        return x / y.where(y > 0)

    d["gain_fraction"] = safe(d.gain_sq, d.season_sq)
    d["uncentered"] = safe(d["product"], np.sqrt(d.season_sq * d.displacement_sq))
    d["vs_zero"] = 1 - safe(d.model_sq, d.target_sq)
    return d


def pool(t, expected):
    assert not t.duplicated(PAIR + KEYS + ["study", "region"]).any()
    counts = (
        t.groupby(PAIR + KEYS)
        .agg(
            cases=("cases", "sum"),
            nonempty=("sites", lambda x: (x > 0).sum()),
            station_pairs=("sites", "sum"),
        )
        .reset_index()
    )
    cell = t.groupby(PAIR + KEYS + ["region"])[MEASURES].mean().reset_index()
    v = (
        cell.groupby(PAIR + KEYS)[MEASURES]
        .mean()
        .reset_index()
        .merge(counts, on=PAIR + KEYS, validate="one_to_one")
    )
    v.loc[v.nonempty != expected, MEASURES] = np.nan
    return v


def average(t):
    g = t.groupby(KEYS)
    d = g[MEASURES].mean().reset_index()
    n = g.agg(pairs=("season_sq", "count"), planned=("season_sq", "size")).reset_index()
    counts = (
        t[t.season_sq.notna()]
        .groupby(KEYS)[["cases", "station_pairs"]]
        .sum()
        .reset_index()
    )
    d = d.merge(n, on=KEYS, validate="one_to_one").merge(
        counts, on=KEYS, how="left", validate="one_to_one"
    )
    return ratios(d)


def summaries(t, years):
    details = []
    for y in years:
        a = average(t[(t.a != y) & (t.b != y)])
        details.append(a.assign(omitted=y))
    leaves = pd.concat(details, ignore_index=True)
    fields = ["gain_fraction", "gain_rms", "gain_sq", "vs_zero"]
    ranges = leaves.groupby(KEYS)[fields].agg(["min", "max"])
    ranges.columns = ["_".join(k) for k in ranges]
    d = average(t).merge(ranges.reset_index(), on=KEYS, validate="one_to_one")
    d["selection"] = "all"
    adjacent = average(t[t.b == t.a + 1]).assign(selection="adjacent")
    return pd.concat([d, adjacent], ignore_index=True), leaves
