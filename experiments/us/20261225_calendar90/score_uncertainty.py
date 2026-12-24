"""Paired calibration contrasts on identical centres and complete 90-day records."""

import numpy as np
import pandas as pd

from archive_design import YEARS, DOMAINS, EXTRA
from score_calendar import Evaluation, EVIDENCE
from issue_set import Trial, PROJECT
from regional_law import get, WINDOWS, LAWS, target_class, complete
from support_calendar import paired as matched
from intervals import blocks, REPS
from resampling import station_stat
from compare import windows
from spec import BANDS
from probability import empirical_crps
from verification import save_table

METRICS = ("crps", "cover50", "width50", "is50", "cover90", "width90", "is90")
ENDS = ("D1", "D1-90")
A, B = "pooled", "past_region"


def metrics(y, mu, s, q):
    out = [empirical_crps(mu, s, y, q)]
    for level in (50, 90):
        low, high = q[[99 - level, 99 + level]]
        a, b = np.maximum(0.0, mu + s * low), np.maximum(0.0, mu + s * high)
        gap = np.maximum(0.0, a - y) + np.maximum(0.0, y - b)
        out.extend(
            [
                ((y >= a) & (y <= b)).astype(float),
                b - a,
                b - a + 2.0 / (1.0 - level / 100.0) * gap,
            ]
        )
    return np.stack(out, axis=1)


def site_mean(values, mask):
    j = np.nonzero(mask)[1]
    n = mask.sum(0)
    w = 1.0 / (n[j] * (n > 0).sum())
    assert np.isclose(w.sum(), 1.0) and len(values) == len(w)
    return w @ values


def calculate(p, grids, reps=REPS):
    ok = complete(p.y)
    if not ok.any():
        fields = {name: np.nan for name in METRICS}
        missing = [
            dict(
                year=p.year,
                panel=p.case.region,
                sites=0,
                paths=0,
                law=k,
                endpoint=t,
                **fields,
            )
            for k in LAWS
            for t in WINDOWS
        ]
        return missing, np.full(len(ENDS), np.nan), np.full((reps, len(ENDS)), np.nan)
    codes = target_class(p.f)[np.nonzero(ok)[1]]
    truth = p.yday[ok]
    forecasts = p.pred(PROJECT)[ok]
    scales = windows(p.scale)[ok]
    common = dict(
        year=p.year,
        panel=p.case.region,
        sites=int(ok.any(0).sum()),
        paths=int(ok.sum()),
    )
    scores = []
    diff = []
    for j, key in enumerate(WINDOWS):
        lo, hi = BANDS[key]

        def agg(x):
            return x[:, lo - 1 : hi].mean(1, dtype="f8")

        y, mu, s = map(agg, [truth, forecasts, scales])
        assert np.isfinite(y).all()
        u = {}
        for name in LAWS:
            if name == "strata":
                v = np.full((len(y), len(METRICS)), np.nan)
                for k in np.unique(codes):
                    subset = codes == k
                    v[subset] = metrics(
                        y[subset], mu[subset], s[subset], grids[name][k, j]
                    )
            else:
                v = metrics(y, mu, s, grids[name][j])
            assert np.isfinite(v).all()
            scores.append(
                dict(
                    **common,
                    law=name,
                    endpoint=key,
                    **dict(zip(METRICS, site_mean(v, ok))),
                )
            )
            u[name] = v[:, 0]
        if key in ENDS:
            diff.append(u[A] - u[B])
    d = np.column_stack(diff)
    point = site_mean(d, ok)
    mask = np.broadcast_to(ok[..., None], (*ok.shape, len(ENDS)))
    values = np.zeros(mask.shape)
    values[ok] = d
    draw = station_stat(values, mask, blocks(p.year, p.n, 90, reps), root=False)
    return scores, point, draw


def main():
    years = []
    obs = []
    within = []
    for reg in DOMAINS:
        points = []
        draws = []
        for y in (*YEARS, EXTRA):
            c = Trial(reg, y)
            p = Evaluation(c)
            rows, v, d = calculate(p, get(c))
            years.extend(rows)
            if y in YEARS:
                points.append(v)
                draws.append(d)
            print(reg, y, rows[0]["paths"], flush=True)
        obs.append(np.stack(points))
        within.append(np.stack(draws))
    times = pd.DataFrame(years)
    save_table(times, "law_years", EVIDENCE)
    main_rows = times[times.year.isin(YEARS)]
    g = main_rows.groupby(["panel", "law", "endpoint"])
    a = g[list(METRICS)].mean()
    a["sites"] = g.sites.sum()
    a["paths"] = g.paths.sum()
    a["years"] = g.crps.count()
    v = a.reset_index().groupby(["law", "endpoint"])
    mean = v[list(METRICS)].mean().assign(panel="equal", years=len(YEARS))
    mean["sites"] = v.sites.sum()
    mean["paths"] = v.paths.sum()
    mean.loc[v.years.min() < len(YEARS), list(METRICS)] = np.nan
    mean.loc[v.years.min() < len(YEARS), "years"] = 0
    summary = pd.concat([a.reset_index(), mean.reset_index()], ignore_index=True)
    save_table(summary.rename(columns={"sites": "site_years"}), "law_scores", EVIDENCE)
    paired = matched(obs, within, [(A, B, k) for k in ENDS], EVIDENCE, "law", "crps")
    if paired is None:
        return
    save_table(paired, "law_intervals", EVIDENCE)
    print(
        paired[
            ["endpoint", "mode", "gain", "sim_low", "sim_high", "positive"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
