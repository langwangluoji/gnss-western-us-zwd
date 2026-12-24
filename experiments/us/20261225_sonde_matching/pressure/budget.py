"""Daily and endpoint differences between sounding columns and nearby solutions.

This module depends on archived forecasts. There is no reverse dependency.
"""

import numpy as np
import pandas as pd
from launches import (
    HERE,
    EVIDENCE,
    verified,
    read,
    sha,
    dump,
    M,
    split_days,
    save_table,
)
from matched_scores import BANDS, load_region, LEVELS, PERIOD

FIELDS = [
    "S",
    "H",
    "G",
    "Wstar",
    "at_site",
    "p_plus",
    "p_minus",
    "wet_dz",
    "apparent_dry",
    "remaining",
    "factor",
]
LABELS = FIELDS[:7]
OUT = EVIDENCE / "budget.json"


def attach():
    d = verified()
    a = read()
    core = ["station", "release", "receiver", "original_hour"]
    details = split_days(a).merge(d, on=core, validate="many_to_one", how="left")
    assert len(details) == 2 * len(a) and details.nominal.notna().all()
    # Exactly the archived float32 hourly labels in all scores. Hw was recalculated before rounding.
    np.testing.assert_allclose(details.Hw, details.original_hour, atol=5e-5, rtol=0.0)
    details["apparent_dry"] = details["T"] - details.original_hour - details.dry
    details["p_plus"] = details.at_site - details.factor
    details["p_minus"] = details.at_site + details.factor
    cols = ["station", "panel", "date", "receiver"]
    physical = details.groupby(cols)[FIELDS[3:] + ["integral"]].mean().reset_index()
    result = a.merge(physical, on=cols, validate="one_to_one")
    assert len(result) == len(a)
    np.testing.assert_allclose(result.integral, result.S, rtol=0, atol=1e-9)
    assert np.isfinite(result[FIELDS]).all().all()
    check(result)
    return result, details


def check(d):
    np.testing.assert_allclose(
        d.S - d.H, d.wet_dz + d.apparent_dry + d.remaining, rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(d.S - d.at_site, d.remaining, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        d.at_site - d.H, d.apparent_dry + d.wet_dz, rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(d.p_plus - d.p_minus, -2 * d.factor, rtol=0, atol=1e-9)


def rms(a):
    return np.sqrt(np.mean(np.asarray(a) ** 2))


def transform(t):
    check(t)
    e = t.S - t.H
    components = dict(
        total=e, vertical=t.wet_dz, dry=t.apparent_dry, remaining=t.remaining
    )
    m = {}
    for k, v in components.items():
        m.update(
            {k + "_bias": v.mean(), k + "_rms": rms(v), k + "_product": (e * v).mean()}
        )
    assert (
        abs(
            m["total_product"]
            - sum(m[k + "_product"] for k in ("vertical", "dry", "remaining"))
        )
        < 1.0e-8
    )
    m.update(
        signed_pressure=(t.apparent_dry / t.factor).mean(),
        factor_mean=t.factor.mean(),
        higher_rms=rms(t.S - t.p_plus),
        lower_rms=rms(t.S - t.p_minus),
    )
    return m


def subset(t):
    return t.loc[t.sampled_wet.notna() & t.sampled_total.notna()].copy()


def snapshot(releases):
    # Every row is a release. Collapse before pooling to avoid treating nearby dates as independent.
    t = subset(releases)
    direct = t.integral - t.original_hour
    near = t.integral - t.sampled_wet
    post = t.integral - t.wet_dz - (t.sampled_total - t.dry)
    hour = t.integral - t.at_site
    return dict(
        n=len(t),
        all_observed=len(releases),
        mean_seconds=t.seconds.mean(),
        hourly_bias=direct.mean(),
        nearest_bias=near.mean(),
        hourly_rms=rms(direct),
        nearest_rms=rms(near),
        time_shift=rms(near - direct),
        adjusted_hour_bias=hour.mean(),
        adjusted_nearest_bias=post.mean(),
        adjusted_hour_rms=rms(hour),
        adjusted_nearest_rms=rms(post),
    )


def day_summaries(r, d):
    groups = ["panel", "region", "station", "receiver", "radius", "year"]
    sr = []
    d = d.assign(year=d.date.dt.year)
    by = d.groupby(groups)
    for key, t in r.groupby(groups):
        h = by.get_group(key)
        assert len(h) == len(t) * 2
        row = dict(zip(groups, key), dates=len(t), **transform(t), **snapshot(h))
        if key[0] == "historical":
            for label in ("local", "joined", "partial"):
                assert np.isfinite(t[label]).all()
                for col in ("S", "H", "G", "at_site"):
                    delta = t[label] - t[col]
                    row[label + "_" + col + "_bias"] = delta.mean()
                    row[label + "_" + col + "_rms"] = rms(delta)
        sr.append(row)
    return pd.DataFrame(sr)


def windows(t, dates, start, stop):
    # Explicit timeline, same dates for every term.
    x = t.set_index("date")[FIELDS].reindex(dates).to_numpy(dtype=float)
    assert np.isfinite(x).all(1).sum() == len(t)
    win = np.lib.stride_tricks.sliding_window_view(x[1:], 90, axis=0)[
        ..., start - 1 : stop
    ]
    count = np.isfinite(win[:, 0]).sum(-1)
    eligible = 5 * count >= 4 * (stop - start + 1)
    valid = np.isfinite(win[eligible, 0])
    mean = np.nansum(win[eligible], axis=2) / count[eligible, None]
    return eligible, valid, pd.DataFrame(mean, columns=FIELDS)


def assess(data):
    rows = []
    for reg in PERIOD:
        for y in PERIOD[reg]:
            panel, pred = load_region(reg, y)
            dates = pd.date_range(f"{y}-01-01", f"{y}-12-31")
            group = data[
                (data.panel == "assessment") & (data.region == reg) & (data.year == y)
            ]
            for (station, rx, radius), t in group.groupby(
                ["station", "receiver", "radius"]
            ):
                if len(t) < 60:
                    continue
                j = list(panel.names).index(station)
                for endpoint, (a, b) in BANDS.items():
                    keep, valid, z = windows(t, dates, a, b)
                    if len(z) < 10:
                        continue
                    baseline, model = [
                        np.where(valid, pred[k][keep, j, a - 1 : b], 0.0).sum(1)
                        / valid.sum(1)
                        for k in ("season", "split")
                    ]
                    fields = transform(z)
                    fields["cases"] = int(keep.sum())
                    for label in LABELS:
                        target = z[label].to_numpy()
                        fields[label + "_rmse"] = rms(model - target)
                        fields[label + "_gain"] = rms(baseline - target) - rms(
                            model - target
                        )
                    for k, left, right in (
                        ("dry_step", "Wstar", "H"),
                        ("height_step", "at_site", "Wstar"),
                        ("residual_step", "S", "at_site"),
                    ):
                        fields[k] = fields[left + "_gain"] - fields[right + "_gain"]
                    assert (
                        abs(
                            fields["dry_step"]
                            + fields["height_step"]
                            + fields["residual_step"]
                            - fields["S_gain"]
                            + fields["H_gain"]
                        )
                        < 1e-9
                    )
                    rows.append(
                        dict(
                            station=station,
                            region=reg,
                            receiver=rx,
                            radius=radius,
                            year=y,
                            endpoint=endpoint,
                            **fields,
                        )
                    )
    f = pd.DataFrame(rows)
    old = pd.read_csv(HERE.parent / "evidence/station_scores.csv").query(
        "model=='split'"
    )
    q = f.merge(
        old,
        on=["region", "year", "station", "receiver", "endpoint"],
        validate="one_to_one",
    )
    assert len(q) == len(f) == len(old)
    assert (q.starts == q.cases).all()
    gaps = []
    for label in ["S", "H", "G"]:
        gaps.append(np.max(np.abs(q[label + "_rmse_x"] - q[label + "_rmse_y"])))
        gaps.append(np.max(np.abs(q[label + "_gain"] - q[label + "_rmse_gain"])))
    assert max(gaps) < 5.2e-9
    return f, len(gaps) * len(q), float(max(gaps))


def summarize(d, fields, count):
    stats = [
        k
        for k in d.columns
        if k
        not in (
            fields
            + ["year", "station", "receiver", "radius", count, "n", "all_observed"]
        )
    ]
    rows = []
    annual = []
    for rad, _ in LEVELS:
        for key, sub in d[d.radius <= rad].groupby(fields):
            meta = dict(zip(fields, key), limit=rad)
            t = sub.groupby("year")
            a = (
                t[stats]
                .mean()
                .assign(sites=t.station.nunique(), records=t[count].sum())
                .reset_index()
            )
            annual.append(a.assign(**meta))
            item = dict(
                **meta,
                **a[stats].mean().to_dict(),
                sites=sub.station.nunique(),
                years=len(a),
                records=int(a.records.sum()),
                site_years=len(sub),
            )
            if "n" in sub:
                item.update(releases=int(sub.all_observed.sum()), near=int(sub.n.sum()))
            rows.append(item)
    return pd.concat(annual, ignore_index=True), pd.DataFrame(rows)


def run():
    d, h = attach()
    every = day_summaries(d, h)
    dy, dd = summarize(every, ["panel", "region"], "dates")
    station, n, delta = assess(d)
    years, summary = summarize(station, ["region", "endpoint"], "cases")
    for f in (dy, dd, years, summary):
        np.testing.assert_allclose(
            f.total_product,
            f.vertical_product + f.dry_product + f.remaining_product,
            rtol=0.0,
            atol=1.0e-8,
        )
    hashes = {}
    for name, y in [
        ("release_site", every),
        ("release_annual", dy),
        ("release_summary", dd),
        ("forecast_site", station),
        ("forecast_annual", years),
        ("forecast_summary", summary),
    ]:
        hashes[name] = sha(save_table(y, name, EVIDENCE))
    dump(
        dict(
            inputs=sha(M),
            tables=hashes,
            checker=sha(HERE / "budget.py"),
            verified=n,
            maximum_mm=delta,
            consistency="All score terms on exactly the same daily pairs. Hourly TRWET matched to the saved receiver rounding before the identities.",
        ),
        OUT,
    )
    print(
        summary.query("region=='west' and limit==10")[
            [
                "endpoint",
                "sites",
                "total_bias",
                "dry_bias",
                "vertical_bias",
                "remaining_bias",
                "total_rms",
                "remaining_rms",
                "S_gain",
                "at_site_gain",
                "H_gain",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
