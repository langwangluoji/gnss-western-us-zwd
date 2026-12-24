"""Evaluate frozen v5.6 trajectories and distinguish launch time from nominal time."""

import time
import numpy as np
import pandas as pd
from bridge import BRIDGE, hour, positions, schedule
from compare import windows
from products import destinations
from daily import OUT
from resampling import draw_blocks, station_stat, year_samples, REPS, SEED
from spec import YEARS, Case
from verification import (
    Panel,
    collapse,
    statistics,
    save_table,
    VERIFY,
    ENDPOINTS,
    averages,
    band_reduce,
    eligibility,
)


def bundle(tag):
    info = {}
    timegrid = schedule(tag)
    names = positions(tag).station.to_numpy()
    for k in (17, 42, "krige"):
        with np.load(BRIDGE / f"{tag}_{k}.npz") as h:
            assert np.array_equal(h["origins"], timegrid) and np.array_equal(
                names, h["names"]
            )
            info[k] = h["p"].astype(float)
    p = (info[17] + info[42]) / 2
    return (
        timegrid,
        names,
        dict(
            model=p,
            hold=np.broadcast_to(p[..., :1], p.shape),
            krige=np.broadcast_to(info["krige"][..., None], p.shape),
            s17=info[17],
            s42=info[42],
        ),
    )


def gnss_cases(tag):
    ts, ids, forecast = bundle(tag)
    with np.load(destinations(tag)[0]) as d:
        assert np.array_equal(d["names"], ids)
        y = d["hourly"].transpose(0, 2, 1).reshape(-1, len(ids))
    for yr in YEARS:
        select = (ts >= hour(f"{yr}-01-01")) & (ts < hour(f"{yr + 1}-01-01"))
        bound = ts[select] - hour("2022-01-01")
        target = np.stack([y[bound + j] for j in range(7)], -1)
        assert (bound % 24 == 23).all()
        yield yr, target, {k: v[select] for k, v in forecast.items()}, 1


def sonde_cases(timing):
    base = "sonde"
    ts, ids, forecast = bundle(base)
    frame = pd.read_csv(
        OUT / "soundings/igra_profiles.csv", parse_dates=["nominal", "release"]
    )
    df = frame[
        (frame.qc == "pass")
        & frame.nominal.dt.hour.isin([0, 12])
        & frame.minutes.between(-120, 30)
    ].copy()
    assert set(df.station).issubset(ids)
    for yr in YEARS:
        d = df[df[timing].dt.year == yr].copy()
        start = hour(f"{yr}-01-01")
        end = hour(f"{yr + 1}-01-01")
        epoch = d[timing].to_numpy().astype("datetime64[h]").astype("i8")
        offset = epoch - ts[0]
        assert offset.min() >= 6 and offset.max() < len(ts)
        st = pd.Index(ids).get_indexer(d.station)
        slots = (epoch - start) // 6
        assert len(np.unique(slots * len(ids) + st)) == len(d)
        y = np.full(((end - start) // 6, len(ids), 7), np.nan)
        y[slots, st] = d.integral.values[:, None]
        future = np.arange(7)
        i = offset[:, None] - future
        assert np.array_equal(ts[i] + future, np.broadcast_to(epoch[:, None], i.shape))
        out = {}
        for name, p in forecast.items():
            field = np.full(y.shape, np.nan)
            field[slots, st] = p[i, st[:, None], future]
            out[name] = field
        yield yr, y, out, 4


def score_hourly(group, yr, y, forecasts, bins):
    valid = np.isfinite(y) & np.logical_and.reduce(
        [np.isfinite(x) for x in forecasts.values()]
    )
    valid &= valid.sum(0) >= 30
    lead = np.arange(7)
    assert len(y) % bins == 0
    w = draw_blocks(
        len(y) // bins, 90, REPS, np.random.default_rng(SEED + yr * 1000 + 90)
    )
    if bins > 1:
        w = np.repeat(w, bins, 1)
    result = []
    sample = {}
    point = {}
    for k, p in forecasts.items():
        scores = collapse(statistics(p, y, valid))
        if k in ("hold", "model", "krige"):
            sample[k] = station_stat(np.square(p - y), valid, w)
            point[k] = scores["rmse"]
        table = pd.DataFrame(
            dict(region=group, year=yr, method=k, lead_h=lead, **scores)
        )
        result.append(table)
    return pd.concat(result, ignore_index=True), sample, point


def compute():
    records = []
    ci = []
    t = time.monotonic()
    for group in ("sealed", "transfer", "release", "nominal"):
        series = (
            gnss_cases(group) if group in ("sealed", "transfer") else sonde_cases(group)
        )
        result = []
        for yr, y, p, k in series:
            table, boot, point = score_hourly(group, yr, y, p, k)
            records.append(table)
            result.append((boot, point))
            print(group, yr, round(time.monotonic() - t, 1), flush=True)
        for base in ["hold", "krige"]:
            x = np.stack([a[base] - a["model"] for a, b in result])
            v = np.stack([b[base] - b["model"] for a, b in result])
            draws = year_samples(v, x, SEED + 90)["combined"]
            lo, hi = np.nanquantile(draws, [0.025, 0.975], axis=0)
            for i in range(7):
                ci.append(
                    dict(
                        region=group,
                        baseline=base,
                        lead_h=i,
                        gain=v[:, i].mean(),
                        lower=lo[i],
                        upper=hi[i],
                        years_better=int((v[:, i] > 0).sum()),
                        replicates=int(np.isfinite(draws[:, i]).sum()),
                    )
                )
    annual = pd.concat(records, ignore_index=True)
    save_table(annual, "hourly_years")
    summary = annual.groupby(["region", "method", "lead_h"])[
        ["rmse", "bias", "mae", "pooled_rmse"]
    ].mean()
    summary["records"] = annual.groupby(["region", "method", "lead_h"]).records.sum()
    summary["site_years"] = annual.groupby(["region", "method", "lead_h"]).sites.sum()
    save_table(summary.reset_index(), "hourly_summary")
    save_table(pd.DataFrame(ci), "hourly_intervals")


def sampling():
    """GNSS sampling at two hours within a day versus the daily target."""
    rows = []
    for tag, region in [("sealed", "original"), ("transfer", "additional")]:
        with np.load(destinations(tag)[0]) as source:
            daily = source["z"]
            pair = source["two_samples"]
            for yr in YEARS:
                p = Panel(Case(region, yr))
                offset = p.o[0] - int(source["start"])
                both = pair[offset : offset + p.n + 90]
                np.testing.assert_allclose(
                    daily[offset : offset + p.n + 90], p.y, equal_nan=True
                )
                for j, timing in enumerate(("00+12", "11+23")):
                    z = both[..., j].astype(float)
                    use = np.isfinite(z) & np.isfinite(p.y)
                    y0 = windows(np.where(use, p.y, np.nan))
                    ok = np.isfinite(y0)
                    count = band_reduce(ok, ok)
                    keep = eligibility(y0, use.sum(0))
                    base = averages(y0, ok, count)
                    proxy = averages(windows(z), ok, count)
                    pred = averages(p.pred("split"), ok, count)
                    climate = averages(p.pred("season"), ok, count)
                    fields = {
                        "sampling": (proxy, base),
                        "split_daily": (pred, base),
                        "split_proxy": (pred, proxy),
                        "season_daily": (climate, base),
                        "season_proxy": (climate, proxy),
                    }
                    for name, (a, b) in fields.items():
                        metrics = collapse(statistics(a, b, keep))
                        rows.append(
                            pd.DataFrame(
                                dict(
                                    region=region,
                                    year=yr,
                                    timing=timing,
                                    quantity=name,
                                    endpoint=ENDPOINTS,
                                    **metrics,
                                )
                            )
                        )
    frame = pd.concat(rows, ignore_index=True)
    save_table(frame, "sampling_years", VERIFY)
    avg = (
        frame.groupby(["region", "timing", "quantity", "endpoint"])[
            ["rmse", "bias", "mae"]
        ]
        .mean()
        .reset_index()
    )
    save_table(avg, "two_launch_proxy")


if __name__ == "__main__":
    from freeze import require_seal

    require_seal()
    compute()
    sampling()
