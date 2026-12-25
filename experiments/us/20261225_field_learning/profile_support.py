"""Post-hoc site support sensitivity for western sounding comparisons.

Some launch sites contributed just two profiles. Vary the minimum from all
sites to 30, 120 and 365 launches. The time-only analysis retains the
original fixed-site estimand. Crossed draws also vary site representation.
No model is fitted or selected from these outcomes.
"""

import numpy as np
import pandas as pd

from domain import H, HERE, US, dump, digest, table
from resampling import DRAWS, multiplicities, ratio, stats
from vertical_score import ByStation, LEVELS, METHODS, predicted, observations
from column_cross import PAIRS

CUTS = (1, 30, 120, 365)
CONTRASTS = [("kriging", "111"), ("kriging", "continued"), *PAIRS.values()]


def site_matrix(engine, error):
    """Time-resampled site RMSEs averaged over fitted members."""
    acc = 0.0
    mass = engine.weights @ engine.count
    for sample in error:
        acc += np.sqrt(ratio(engine.weights @ engine.sum(sample**2), mass))
    arr = acc / len(error)
    expected, site = engine.score(error)
    np.testing.assert_allclose(arr[0], site, atol=1e-9, rtol=0)
    np.testing.assert_allclose(np.nanmean(arr, axis=1), expected, atol=1e-9, rtol=0)
    return arr


def combine(v, w):
    keep = np.isfinite(v)
    return ratio((w * np.where(keep, v, 0)).sum(1), (w * keep).sum(1))


def measures(arr, weights):
    # Reuse a common denominator under every contrast
    mask = np.isfinite(arr["111"])
    if not all(np.array_equal(np.isfinite(a), mask) for a in arr.values()):
        raise ValueError("Different site-year support")
    rows = {k: combine(x, weights) for k, x in arr.items()}
    equal = {k: x[0] for k, x in arr.items()}
    for a, b in CONTRASTS:
        tag = b + "-" + a
        rows[tag] = rows[b] - rows[a]
        equal[tag] = equal[b] - equal[a]
        np.testing.assert_allclose(
            combine(arr[b] - arr[a], weights),
            rows[tag],
            atol=1e-9,
            rtol=0,
            equal_nan=True,
        )
    result = stats(rows)
    result["negative_sites"] = [int((equal[k] < 0).sum()) for k in result.name]
    result["median_site"] = [np.median(equal[k]) for k in result.name]
    result["minimum_site"] = [equal[k].min() for k in result.name]
    result["maximum_site"] = [equal[k].max() for k in result.name]
    return result


def report(engine, err, period, source, metric):
    n = engine.count.sum(0)
    counts = engine.weights @ engine.count
    arr = {k: site_matrix(engine, v) for k, v in err.items()}
    record = []
    scores = []
    for j, loc in enumerate(engine.names):
        record.append(
            dict(
                period=period,
                source=source,
                metric=metric,
                station=loc,
                launches=int(n[j]),
                omitted=int((counts[1:, j] == 0).sum()),
                **{k: x[0, j] for k, x in arr.items()},
            )
        )
    for cut in CUTS:
        good = n >= cut
        size = int(good.sum())
        assert size > 1
        # Each sounding site occupies a separate 200 km cell, as checked in run.
        wt = multiplicities(size, DRAWS, np.random.default_rng(20261226 + size))
        x = {k: v[:, good] for k, v in arr.items()}
        for kind, w in (("time", np.ones_like(wt)), ("time_site", wt)):
            sub = measures(x, w)
            scores.append(
                sub.assign(
                    period=period,
                    source=source,
                    metric=metric,
                    minimum=cut,
                    sampling=kind,
                    n=int(n[good].sum()),
                    sites=size,
                    minimum_n=int(n[good].min()),
                )
            )
    return scores, record


def verify(summary):
    common = summary[summary.minimum.eq(1) & summary.sampling.eq("time")]
    assert not common.duplicated(["period", "source", "metric", "name"]).any()
    full = pd.read_csv(HERE / "column_total_scores.csv")
    cross = pd.read_csv(HERE / "column_cross_scores.csv")
    for row in full.itertuples():
        if row.name not in set(common.name):
            continue
        match = common[
            common.source.eq(row.source)
            & common.period.eq(row.period)
            & common.name.eq(row.name)
            & common.metric.eq("ground")
        ]
        np.testing.assert_allclose(
            match[["estimate", "lo", "hi"]].to_numpy().ravel(),
            [row.estimate, row.lo, row.hi],
            atol=2.0e-9,
            rtol=0,
        )
    for row in cross[cross.minimum.eq(1) & cross.name.eq("total")].itertuples():
        match = common[
            common.period.eq(row.period)
            & common.source.eq(row.source)
            & common.metric.eq(row.metric)
            & common.name.eq(row.second + "-" + row.first)
        ]
        np.testing.assert_allclose(
            match[["estimate", "lo", "hi"]].to_numpy().ravel(),
            [row.estimate, row.lo, row.hi],
            atol=2.0e-9,
            rtol=0,
        )
        assert match.negative_sites.item() == row.negative_sites


def run():
    grid = H / "sonde_sites.csv"
    pts = pd.read_csv(grid)
    xy = np.floor(pts[["sx", "sy"]].to_numpy() * 5).astype(int)
    assert len(np.unique(xy, axis=0)) == len(pts) == 19
    sites = pd.read_csv(US / "20261224_sonde19" / "profiles.csv")
    joined = sites.merge(pts, left_on="site", right_on="station", validate="one_to_one")
    assert len(joined) == len(sites) == 10
    for k in ("lat", "lon"):
        np.testing.assert_allclose(
            joined[k + "_x"], joined[k + "_y"], atol=1e-5, rtol=0
        )
    results = []
    support = []
    for period, when in (("2019", "nominal"), ("2022-25", "release")):
        y, df = predicted(observations(period, when), period, METHODS)
        assert set(df.station) <= set(pts.station)
        m = (df.gap500 <= 500).to_numpy()
        if period == "2019":
            m &= (df.localgap500 <= 500).to_numpy()
        ground = {k: p[..., 0] for k, p in y.items()}
        upper = {k: p[:, m, LEVELS.index(500)] for k, p in y.items()}
        layer = {k: p[:, m] - upper[k] for k, p in ground.items()}
        a = df.loc[m]
        panels = [
            ("ground", "igra", df, ground, df.integral),
            ("upper", "igra", a, upper, a.integral - a.igra500),
            ("layer", "igra", a, layer, a.igra500),
        ]
        if period == "2019":
            panels.extend(
                [
                    ("ground", "local", df, ground, df.local_ground),
                    ("layer", "interval", a, layer, a.left500),
                ]
            )
        for metric, source, sub, estimates, obs in panels:
            engine = ByStation(
                sub.hour.to_numpy(), sub.station.to_numpy(), int(period[:4])
            )
            r, rec = report(
                engine,
                {k: p - obs.to_numpy() for k, p in estimates.items()},
                period,
                source,
                metric,
            )
            results.extend(r)
            support.extend(rec)
    tab = pd.concat(results, ignore_index=True)
    assert len(tab) == 8 * 8 * (len(METHODS) + len(CONTRASTS))
    verify(tab)
    info = pd.DataFrame(support)
    table(HERE / "profile_support.csv", tab)
    table(HERE / "profile_site_scores.csv", info)
    dump(
        HERE / "profile_support_checks.json",
        dict(
            code=digest(HERE / "profile_support.py"),
            grid=digest(grid),
            reference=digest(HERE / "column_cross_checks.json"),
            minimum_launches=list(CUTS),
            grid_km=200,
            cells=19,
            draws=DRAWS,
        ),
    )
    focus = tab[
        tab.period.eq("2022-25")
        & tab.sampling.eq("time_site")
        & tab.metric.eq("layer")
        & tab.name.str.contains("-")
    ]
    print(
        focus[["name", "minimum", "n", "sites", "estimate", "lo", "hi"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
