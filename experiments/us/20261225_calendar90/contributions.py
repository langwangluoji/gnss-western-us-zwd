"""Matched calendar dates, additive mean-square terms and heterogeneity."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from archive_design import DOMAINS, YEARS, SEED
from calendar_inputs import geometry
from issue_set import Trial
from score_calendar import Evaluation, EVIDENCE
from verification import ENDPOINTS, save_table, statistics
from diagnostics import centered
from weather_diagnostics import decompose
from intervals import REPS
from spec import PRIMARY, BANDS
from season import xy

PAIRS = (
    ("season", "calendar"),
    ("calendar", "dynamic"),
    ("season", "dynamic"),
    ("early", "dynamic"),
    ("season", "split"),
    ("season", "gru"),
    ("previous", "dynamic"),
    ("history", "dynamic"),
    ("fixed_range", "adaptive_range"),
    ("fixed", "dynamic"),
)
METHODS = tuple(dict.fromkeys(k for pair in PAIRS for k in pair))
SPANS = ("D1-30", "D1-90", "D31-90")


def phases(p, values, key):
    lo, hi = BANDS[key]
    n = hi - lo + 1
    j = ENDPOINTS.index(key)
    keep = p.keep()[..., j]
    out = []
    for offset in range(n):
        v = keep[offset::n]
        ix = v.any(0)
        if not ix.any():
            continue
        m = {}
        for a in ("season", "calendar", "dynamic", "early"):
            err = values[a][offset::n, :, j] - p.yband[offset::n, :, j]
            mse = (np.where(v, err**2, 0.0)).sum(0) / np.maximum(1, v.sum(0))
            m[a] = np.sqrt(mse[ix]).mean()
        out.append(
            dict(
                panel=p.case.region,
                year=p.year,
                endpoint=key,
                days=n,
                offset=offset,
                sites=int(ix.sum()),
                windows=int(v.sum()),
                **m,
            )
        )
    return out


def corrections(p):
    rows = []
    for base in ("season", "calendar"):
        for name in ("D1-7", "D8-30", *SPANS):
            for mode in ("standard", "complete"):
                keep = p.keep(mode=mode)[..., ENDPOINTS.index(name)]
                if not keep.any():
                    assert mode == "complete"
                    continue
                values = decompose(
                    p.yday,
                    p.pred(base),
                    p.pred("calendar"),
                    p.pred("dynamic"),
                    keep,
                    *BANDS[name],
                )
                rows.append(
                    dict(
                        panel=p.case.region,
                        year=p.year,
                        base=base,
                        mode=mode,
                        endpoint=name,
                        **values["terms"],
                        **values["other"],
                    )
                )
    return rows


def categories(p):
    q = p.case.query()
    allr = geometry(p.case.region, "reference")
    r = allr[allr.station.isin(p.f["refs"])].reset_index(drop=True)
    dist = cdist(xy(q), xy(r))
    nearest = dist.min(1)
    np.testing.assert_allclose(nearest, p.f["eligible_km"], atol=0.0001)
    dh = np.abs(q.height.values - r.height.values[dist.argmin(1)])
    return dict(
        height_500m=q.height.values > 500.0,
        abs_dh_150m=dh > 150.0,
        relief_150m=q.rough.values > 150.0,
        slope_001=np.hypot(q.slope_e.values, q.slope_n.values) * 0.1 > 0.01,
        coast_100km=q.coast_km.values > 100.0,
        distance_75km=nearest > 75.0,
        density_4=(dist <= 150.0).sum(1) > 4,
    )


def subset(p, score):
    result = []
    for k, mask in categories(p).items():
        for high in (False, True):
            ids = mask == high
            for name in ("D1", "D31-90", "D1-30"):
                j = ENDPOINTS.index(name)
                n = np.isfinite(score[METHODS[0]][ids, j]).sum()
                if n == 0:
                    continue
                vals = {m: np.nanmean(score[m][ids, j]) for m in score}
                result.append(
                    dict(
                        panel=p.case.region,
                        year=p.year,
                        stratum=k,
                        above=int(high),
                        endpoint=name,
                        sites=int(n),
                        **vals,
                    )
                )
    return result


def spatial(gains, coords, reg):
    out = []
    rng = np.random.default_rng(SEED + 80 + DOMAINS.index(reg))
    cells, assign = np.unique(np.floor(coords / 200.0), axis=0, return_inverse=True)
    n = len(cells)
    w = rng.multinomial(n, np.full(n, 1 / n), size=REPS)[:, assign]
    for (key, a, b), g in gains.items():
        change = np.stack(g)
        denom = w @ np.isfinite(change).astype(float).T
        draws = (w @ np.nan_to_num(change).T) / np.maximum(1, denom)
        means = draws[(denom > 0).all(1)].mean(1)
        assert len(means) >= 0.8 * REPS
        left, right = np.quantile(means, [0.025, 0.975])
        out.append(
            dict(
                panel=reg,
                endpoint=key,
                baseline=a,
                model=b,
                cells=n,
                reps=len(means),
                gain=np.nanmean(change, 1).mean(),
                lower=left,
                upper=right,
            )
        )
    return out


def within_dates(panels, values):
    out = []
    for p in panels:
        np.testing.assert_array_equal(p.names, panels[0].names)
    for key in ("D1", "D1-7", *PRIMARY):
        j = ENDPOINTS.index(key)
        lo, hi = BANDS[key]
        dates = [
            list(
                zip(
                    p.dates.strftime("%m%d"),
                    (p.dates + pd.Timedelta(days=lo)).strftime("%m%d"),
                    (p.dates + pd.Timedelta(days=hi)).strftime("%m%d"),
                )
            )
            for p in panels
        ]
        ix = {v: i for i, v in enumerate(sorted(set().union(*map(set, dates))))}
        indices = [np.array([ix[t] for t in d]) for d in dates]
        y = np.zeros((len(panels), len(ix), panels[0].m))
        ok = np.zeros_like(y, dtype=bool)
        f = {k: np.zeros_like(y) for k in METHODS}
        for i, p in enumerate(panels):
            y[i, indices[i]] = p.yband[..., j]
            ok[i, indices[i]] = p.keep(mode="complete")[..., j]
            for k in f:
                f[k][i, indices[i]] = values[i][k][..., j]
        for base, model in PAIRS:
            z = centered(y - f[base], f[model] - f[base], ok, min_events=2)
            assert z is not None
            out.append(
                dict(
                    panel=panels[0].case.region,
                    endpoint=key,
                    baseline=base,
                    model=model,
                    **z,
                )
            )
    return out


def run():
    histories = []
    attrs = []
    alignment = []
    spatial_rows = []
    effects = []
    for reg in DOMAINS:
        panels = [Evaluation(Trial(reg, yr)) for yr in YEARS]
        values = []
        margins = {}
        for p in panels:
            v = {k: p.band(p.pred(k)) for k in METHODS}
            values.append(v)
            score = {k: statistics(f, p.yband, p.keep())[..., 1] for k, f in v.items()}
            attrs += subset(p, score)
            effects += corrections(p)
            for name in SPANS:
                histories += phases(p, v, name)
                j = ENDPOINTS.index(name)
                for a, b in PAIRS[:4]:
                    margins.setdefault((name, a, b), []).append(
                        score[a][:, j] - score[b][:, j]
                    )
        alignment += within_dates(panels, values)
        spatial_rows += spatial(margins, xy(panels[0].case.query()), reg)
        print("diagnostics", reg, flush=True)
    save_table(pd.DataFrame(effects), "contributions_annual", EVIDENCE)
    keys = ["panel", "base", "mode", "endpoint"]
    g = (
        pd.DataFrame(effects)
        .drop(columns=["year", "stations", "issues"])
        .groupby(keys)
        .mean()
    )
    a = (
        g.reset_index()
        .drop(columns="panel")
        .groupby(keys[1:])
        .mean()
        .assign(panel="equal")
    )
    years = pd.DataFrame(effects).groupby(keys).year.nunique()
    g["years"] = years
    a["years"] = years.groupby(level=keys[1:]).min()
    a = a[a.years == len(YEARS)]
    save_table(
        pd.concat([g.reset_index(), a.reset_index()], ignore_index=True),
        "contributions",
        EVIDENCE,
    )
    save_table(pd.DataFrame(spatial_rows), "spatial_sensitivity", EVIDENCE)
    save_table(pd.DataFrame(alignment), "calendar_anomalies", EVIDENCE)
    h = pd.DataFrame(histories).groupby(["panel", "endpoint", "days", "offset"])
    t = h[["season", "calendar", "dynamic", "early"]].mean()
    t["years"] = h.year.nunique()
    save_table(t.reset_index(), "nonoverlap", EVIDENCE)
    v = pd.DataFrame(attrs)
    g = v.groupby(["panel", "stratum", "above", "endpoint"])
    a = g[list(METHODS)].mean()
    a["site_years"] = g.sites.sum()
    a["years"] = g.year.nunique()
    save_table(a.reset_index(), "strata", EVIDENCE)


if __name__ == "__main__":
    run()
