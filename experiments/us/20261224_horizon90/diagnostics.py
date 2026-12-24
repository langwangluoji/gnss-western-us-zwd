"""Matched dates and exact reductions in squared error at fixed forecast windows."""

import numpy as np
import pandas as pd
from compare import macro
from spec import BANDS, PRIMARY, YEARS, Case
from verification import ENDPOINTS, Panel, save_table, VERIFY
from resampling import REPS, SEED, ratio

BLOCKS = [(1, 7), (8, 30), (31, 90)]
CORE = ("D1", "D2-7", "D8-14", *PRIMARY, "D8-30", "D8-90")
TESTS = [
    ("season", "split"),
    ("aligned", "innovation"),
    ("season", "ridge"),
    ("season", "fast_only"),
    ("season", "prior_year"),
    ("fast_only", "split"),
    ("aligned_fast", "innovation"),
    ("terrain", "terrain_fast"),
    ("terrain", "free"),
    ("season", "terrain"),
    ("season", "terrain_fast"),
    ("aligned", "terrain"),
]


def weighted(mean, ok):
    n = ok.sum(0)
    return (
        np.nanmean(ratio(np.where(ok, mean, 0.0).sum(0), n)) if n.max() > 0 else np.nan
    )


def parts(e, d, ok):
    def u(a):
        return weighted(a, ok)

    v = d.sum(-1)
    skill = u(2 * e * v - v * v)
    terms = [u(a * (2 * e - v)) for a in d.transpose(2, 0, 1)]
    base = u(e * e)
    candidate = u((e - v) ** 2)
    np.testing.assert_allclose(skill, base - candidate, atol=2.0e-8)
    np.testing.assert_allclose(skill, sum(terms), atol=2.0e-8)
    return dict(
        seasonal_mse=base,
        model_mse=candidate,
        reduction=skill,
        d1_7=terms[0],
        d8_30=terms[1],
        d31_90=terms[2],
        cross=u(2 * e * v),
        cost=u(v * v),
        relative=skill / base if base > 0 else np.nan,
        bias_correction=u(v),
    )


def attribution(p):
    keep = p.keep()
    rows = []
    for base, model in TESTS:
        if model not in p.methods:
            continue
        c = p.pred(base)
        y = p.pred(model)
        change = y.astype(float) - c
        e = p.yband - p.band(c)
        h = p.band(y) - p.band(c)
        for key in CORE:
            j = ENDPOINTS.index(key)
            lo, hi = BANDS[key]
            ok = keep[..., j]
            if not ok.any():
                continue
            components = []
            for a, b in BLOCKS:
                i, k = max(a, lo) - 1, min(b, hi)
                value = np.where(p.valid[..., i:k], change[..., i:k], 0.0).sum(-1)
                components.append(value / np.maximum(1, p.count[..., j]))
            d = np.stack(components, -1)
            np.testing.assert_allclose(d.sum(-1), h[..., j], atol=1.0e-8)
            rows.append(
                dict(
                    **p.keys,
                    baseline=base,
                    model=model,
                    endpoint=key,
                    sites=int(ok.any(0).sum()),
                    n=int(ok.sum()),
                    **parts(e[..., j], d, ok),
                )
            )
    return rows


def centered(e, d, valid, min_events=1):
    """Align year by day of year by site. Remove each local calendar intercept."""
    mask = valid & (valid.sum(0)[None, :, :] >= 2)
    if not mask.any():
        return None

    def avg(x):
        return np.where(mask, x, 0.0).sum(0) / np.maximum(mask.sum(0), 1)

    a = e - avg(e)[None]
    b = d - avg(d)[None]
    ref = e.reshape(-1, e.shape[-1])
    pred = d.reshape(-1, d.shape[-1])
    a = a.reshape(ref.shape)
    b = b.reshape(ref.shape)
    ok = mask.reshape(ref.shape)
    ok &= ok.sum(0) >= min_events
    if not ok.any():
        return None

    def u(x):
        return weighted(x, ok)

    base = u(a * a)
    mse = u((a - b) ** 2)
    den = u(b * b)
    cross = u(a * b)
    np.testing.assert_allclose(2 * cross - den, base - mse, atol=1.0e-7)
    return dict(
        year_site_dates=int(ok.sum()),
        site_dates=int(ok.reshape(mask.shape).any(0).sum()),
        sites=int(ok.any(0).sum()),
        raw_mse_reduction=u(pred * (2 * ref - pred)),
        residual_mse=base,
        mse=mse,
        change_mse=den,
        cross=cross,
        correlation=cross / np.sqrt(base * den) if base * den > 0 else np.nan,
        reduction=base - mse,
        skill=1 - mse / base if base > 0 else np.nan,
    )


def matched(panels):
    rows = []
    for p in panels:
        assert np.array_equal(p.names, panels[0].names)
    for key in CORE:
        a, b = BANDS[key]
        j = ENDPOINTS.index(key)
        # Calendars are aligned by issue date AND ending date, e.g. leap-year windows.
        dates = [
            list(
                zip(
                    p.dates.strftime("%m%d"),
                    (p.dates + pd.Timedelta(days=b)).strftime("%m%d"),
                )
            )
            for p in panels
        ]
        lookup = sorted(set.union(*(set(x) for x in dates)))
        index = [np.array([lookup.index(x) for x in day]) for day in dates]
        y = np.zeros((len(panels), len(lookup), panels[0].m), float)
        valid = np.zeros_like(y, bool)
        for i, p in enumerate(panels):
            y[i, index[i]] = p.yband[..., j]
            valid[i, index[i]] = p.keep(mode="complete")[..., j]
        raw = {}
        for model in dict.fromkeys(k for pair in TESTS for k in pair):
            block = np.zeros_like(y)
            for i, p in enumerate(panels):
                block[i, index[i]] = p.pred(model)[..., a - 1 : b].mean(-1, dtype="f8")
            raw[model] = block
        for base, model in TESTS:
            out = centered(
                y - raw[base], raw[model] - raw[base], valid.copy(), min_events=2
            )
            if out is not None:
                rows.append(
                    dict(
                        region=p.case.name,
                        endpoint=key,
                        baseline=base,
                        model=model,
                        **out,
                    )
                )
    return rows


def latency(p):
    """Issue d days earlier than the nominal forecast, fixing the valid endpoints."""
    rows = []
    good = p.keep()
    c = p.pred("season")
    s = p.pred("split")
    for key in ("D1", "D2-7", "D1-7", "D8-14", "D30", "D1-30", "D31-60"):
        j = ENDPOINTS.index(key)
        lo, hi = BANDS[key]
        for delay in (1, 3, 7, 14, 30):
            assert hi + delay <= 90
            m = p.valid[delay:, :, lo - 1 : hi]
            ok = good[delay:, :, j].copy()
            ok &= ok.sum(0) >= 30
            truth = p.yband[delay:, :, j]

            def measure(x):
                avg = np.where(m, x, 0.0).sum(-1, dtype="f8") / np.maximum(m.sum(-1), 1)
                return macro(np.where(ok, avg - truth, np.nan))

            u = measure(c[delay:, :, lo - 1 : hi])
            b = measure(s[delay:, :, lo - 1 : hi])
            alt = measure(s[:-delay, :, lo - 1 + delay : hi + delay])
            rows.append(
                dict(
                    year=p.year,
                    endpoint=key,
                    delay=delay,
                    matched=int(ok.sum()),
                    season=u,
                    on_time=b,
                    earlier=alt,
                    earlier_gain=u - alt,
                    delay_cost=alt - b,
                )
            )
    return rows


def rotations(p):
    rows = []
    a = p.error("season")
    b = p.error("split")
    for name in PRIMARY:
        j = ENDPOINTS.index(name)
        for period in [7, 30, 90]:
            for offset in range(period):
                x = a[offset::period, :, j]
                y = b[offset::period, :, j]
                first = macro(x)
                model = macro(y)
                rows.append(
                    dict(
                        year=p.year,
                        endpoint=name,
                        period=period,
                        offset=offset,
                        origins=len(x),
                        records=int(np.isfinite(x).sum()),
                        season=first,
                        split=model,
                        gain=first - model,
                    )
                )
    return rows


def spatial(panels):
    from verification import archive

    q = panels[0].case.query()
    assert all((p.names == q.station.values).all() for p in panels)
    keys = np.array(
        [f"{int(np.floor(v.lat))},{int(np.floor(v.lon))}" for v in q.itertuples()]
    )
    unique, unit = np.unique(keys, return_inverse=True)
    rng = np.random.default_rng(SEED + 117)
    weights = rng.multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=REPS
    )[:, unit]
    values = []
    rows = []
    locations = []
    for p in panels:
        arr = archive(p, "rmse")
        diff = arr["season"] - arr["split"]
        ok = np.isfinite(diff)
        v = ratio(weights @ np.nan_to_num(diff), weights @ ok.astype("f8"))
        values.append(v)
        for key in CORE:
            j = ENDPOINTS.index(key)
            losses = pd.DataFrame(dict(group=q.physical_group, diff=diff[:, j]))
            bygroup = losses.groupby("group")["diff"].mean().dropna()
            rows.append(
                dict(
                    year=p.year,
                    endpoint=key,
                    stations=int(ok[:, j].sum()),
                    physical=len(bygroup),
                    station_gain=np.nanmean(diff[:, j]),
                    group_gain=bygroup.mean(),
                    share_positive=(bygroup > 0).mean(),
                )
            )
        for i, st in enumerate(p.names):
            if p.nobs[i] < 180:
                continue
            for j, key in enumerate(ENDPOINTS):
                if not ok[i, j]:
                    continue
                locations.append(
                    dict(
                        year=p.year,
                        station=st,
                        physical=q.physical_group.iloc[i],
                        endpoint=key,
                        lat=q.lat.iloc[i],
                        lon=q.lon.iloc[i],
                        elevation=q.height.iloc[i],
                        near=float(np.median(p.f["nearest_km"][: p.n, i])),
                        season=arr["season"][i, j],
                        split=arr["split"][i, j],
                        gain=diff[i, j],
                    )
                )
    alt = np.mean(values, axis=0)
    ci = np.nanquantile(alt, [0.025, 0.975], axis=0)
    df = pd.DataFrame(rows)
    r = (
        df.groupby("endpoint")[["station_gain", "group_gain", "share_positive"]]
        .mean()
        .reset_index()
    )
    idx = [ENDPOINTS.index(j) for j in r.endpoint]
    r["cells"] = len(unique)
    r["cell_lower"] = ci[0, idx]
    r["cell_upper"] = ci[1, idx]
    save_table(r, "spatial_blocks")
    save_table(df, "physical_aliases")
    save_table(pd.DataFrame(locations), "station_effects", VERIFY)


def main():
    from freeze import require_seal

    require_seal()
    parts0 = []
    cal = []
    for group in ("original", "additional", "balloon"):
        panels = [Panel(Case(group, y)) for y in YEARS]
        if group == "original":
            spatial(panels)
            save_table(
                pd.DataFrame([row for p in panels for row in latency(p)]), "latency"
            )
            offset = pd.DataFrame([row for p in panels for row in rotations(p)])
            save_table(offset, "spacing", VERIFY)
            g = offset.groupby(["endpoint", "period", "offset"]).gain.mean()
            summary = g.groupby(["endpoint", "period"]).agg(
                ["min", "median", "max", "mean", "size"]
            )
            summary["positive"] = (g > 0).groupby(["endpoint", "period"]).sum()
            save_table(summary.reset_index(), "spacing")
        for p in panels:
            parts0.extend(attribution(p))
            print(group, p.year, "identity passed", flush=True)
        cal.extend(matched(panels))
    a = pd.DataFrame(parts0)
    save_table(a, "decomposition_years", VERIFY)
    summary = a.groupby(["region", "baseline", "model", "endpoint"])[
        [
            "seasonal_mse",
            "model_mse",
            "reduction",
            "d1_7",
            "d8_30",
            "d31_90",
            "cross",
            "cost",
            "bias_correction",
        ]
    ].mean()
    summary["skill"] = summary.reduction / summary.seasonal_mse
    save_table(summary.reset_index(), "decomposition")
    save_table(pd.DataFrame(cal), "matched_calendars")


if __name__ == "__main__":
    main()
