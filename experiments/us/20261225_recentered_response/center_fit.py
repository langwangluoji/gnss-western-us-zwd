"""One fixed-prior shrinkage per band, estimated at reference stations only."""

from functools import lru_cache
import numpy as np
import pandas as pd
from center_frame import REGIONS, PERIOD, U, load, read, digest, table, write
from center_folds import prediction, YEARS, LEDGER
from compare import windows
from verification import BANDS, ENDPOINTS, eligibility, statistics, collapse

PRESET = ("D1-7", "D8-30", "D31-90")
STATS = U / "fold_moments.csv"
DECISION = U / "coefficients.json"
VALIDATION = U / "validation.csv"
PRIORS = (1.0, 0.0, 0.0)
LAMBDA = 0.25


def signals(d, k):
    if k == 0:
        return d["L"], d["center_L"]
    lo, hi = BANDS[PRESET[k]]
    return d["S"][..., lo - 1 : hi], d["center_G"][..., lo - 1 : hi]


def record(d, y, k):
    obs = windows(y)
    e = PRESET[k]
    i = ENDPOINTS.index(e)
    lo, hi = BANDS[e]
    take = eligibility(obs, np.isfinite(y).sum(0))[..., i]
    sel = take.sum(0) > 0
    mask = obs[..., lo - 1 : hi]
    use = np.isfinite(mask)
    count = use.sum(2).clip(min=1)

    def avg(x):
        return np.sum(x, axis=2, dtype=float, where=use) / count

    baseline, changed = signals(d, k)
    a = avg(baseline)
    x = avg(changed) - a
    z = avg(mask)

    def risk(v):
        return np.mean((np.sum(v, 0, where=take)[sel] / take.sum(0)[sel]))

    return dict(
        sites=int(sel.sum()),
        starts=int(take.sum()),
        x2=risk(x * x),
        xy=risk(x * (z - a)),
        y2=risk((z - a) ** 2),
        prior=PRIORS[k],
    )


def optimum(x2, xy, prior):
    assert 0.0 <= prior <= 1.0 and x2 >= 0
    if x2 <= 1.0e-12:
        return prior
    return float(np.clip((xy / x2 + LAMBDA * prior) / (1.0 + LAMBDA), 0.0, 1.0))


def fit(table, cut):
    d = table[table.year < cut]
    assert set(d.year) == set(range(2017, cut)) and len(d) == (cut - 2017) * 9
    assert not d.duplicated(["year", "region", "endpoint"]).any()
    out = []
    for i, e in enumerate(PRESET):
        g = d[d.endpoint == e]
        out.append(optimum(g.x2.mean(), g.xy.mean(), PRIORS[i]))
    return out


def assess(d, y, coeff):
    n = len(y) - 90
    obs = windows(y)
    keep = eligibility(obs, np.isfinite(y).sum(0))

    def clip(x):
        return np.maximum(0.0, x)

    def pieces(k):
        s = d["S"]
        if k == "S":
            return s
        if k in ("G", "mean_G", "offset_G", "center_G"):
            return clip(d[k])
        t = s.copy()
        if k in ("L", "mean_L", "offset_L", "center_L"):
            t[..., :7] = clip(d[k])
            return t
        assert k in ("blend", "blend_L")
        for j in range(3 if k == "blend" else 1):
            v, w = signals(d, j)
            a, b = BANDS[PRESET[j]]
            t[..., a - 1 : b] = clip(v + (w.astype(float) - v) * coeff[j])
        return t

    output = []
    for k in (
        "S",
        "L",
        "mean_L",
        "offset_L",
        "center_L",
        "blend_L",
        "G",
        "mean_G",
        "offset_G",
        "center_G",
        "blend",
    ):
        p = pieces(k)
        for e in ["D1", "D1-7", "D8-30", "D31-90", "D1-30", "D1-90", "D30", "D90"]:
            i = ENDPOINTS.index(e)
            a, b = BANDS[e]
            good = np.isfinite(obs[..., a - 1 : b])

            def avg(x):
                return np.sum(x[..., a - 1 : b], 2, dtype=float, where=good) / good.sum(
                    2
                ).clip(min=1)

            s = statistics(avg(p)[..., None], avg(obs)[..., None], keep[..., i : i + 1])
            row = collapse(s)
            output.append(
                dict(
                    model=k,
                    endpoint=e,
                    **{
                        n: row[n][0]
                        for n in ("sites", "records", "rmse", "mae", "bias")
                    },
                )
            )
    return output


def run():
    log = read(LEDGER)
    assert len(log) == 108 and log.replay_error_mm.max() < 0.005
    rows = []
    stats = []
    fits = {}

    def decide(y):
        fits[str(y)] = fit(pd.DataFrame(stats), y)
        print(y, np.round(fits[str(y)], 6), flush=True)

    for y in YEARS:
        if y >= 2019:
            decide(y)
        for region in REGIONS:
            d, obs = prediction(region, y)
            for i, e in enumerate(PRESET):
                stats.append(
                    dict(year=y, region=region, endpoint=e, **record(d, obs, i))
                )
            if y >= 2019:
                rows.extend(
                    dict(year=y, region=region, **v)
                    for v in assess(d, obs, fits[str(y)])
                )
    decide(2026)
    score = pd.DataFrame(rows)
    m = table(STATS, pd.DataFrame(stats))
    g = table(VALIDATION, score)
    print(
        score.groupby(["model", "endpoint"]).rmse.mean().unstack().round(4).to_string()
    )
    print(
        write(
            DECISION,
            dict(
                coefficients=fits,
                bands=list(PRESET),
                priors=list(PRIORS),
                penalty=LAMBDA,
                script=digest(U / "center_fit.py"),
                moments=m,
                source=digest(LEDGER),
                scores=g,
            ),
        )
    )


@lru_cache(1)
def parameters():
    m = load(DECISION)
    assert m["source"] == digest(LEDGER) and m["script"] == digest(U / "center_fit.py")
    assert m["scores"] == digest(VALIDATION) and m["moments"] == digest(STATS)
    assert sorted(map(int, m["coefficients"])) == list(PERIOD)
    return {int(y): v for y, v in m["coefficients"].items()}


if __name__ == "__main__":
    run()
