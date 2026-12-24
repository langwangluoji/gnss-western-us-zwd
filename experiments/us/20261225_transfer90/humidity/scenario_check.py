"""Post-release verification sensitivity with a common finite upper boundary."""

import json
import numpy as np
import pandas as pd
from cold_profiles import (
    DIR,
    HERE,
    REGISTER,
    sha,
    dump,
    save_table,
    validate_east,
    truth,
    require_release,
    NAMES,
)
from bounds import limits
from casework import Frame
from transfer_setup import YEARS
from spec import BANDS, PRIMARY

MODELS = ("season", "split", "gru", "project_early", "time_lag")
ENDS = ("D1", "D2-7", "D1-7", *PRIMARY)


def load(region):
    p = DIR / (region + ".csv")
    d = json.loads((HERE / (region + "_receipt.json")).read_bytes())
    assert d["table"] == sha(p) and d["plan"] == sha(REGISTER)
    assert d["parser"] == sha(HERE / "cold_profiles.py")
    return pd.read_csv(p, parse_dates=["release", "nominal"])


def daily(accepted, flag):
    t = accepted[
        accepted.nominal.dt.hour.isin([0, 12]) & accepted.minutes.between(-120, 30)
    ].copy()
    if flag == "reported":
        t = t[t.known == 1].copy()
    t["day"] = t.release.dt.normalize()
    a = t.groupby(["station", "day"])
    stats = a.agg(
        n=("release", "size"), early=("release", "min"), late=("release", "max")
    )
    valid = (stats.n == 2) & (
        (stats.late - stats.early) / pd.Timedelta(hours=1)
    ).between(8, 16)
    d = a[list(NAMES)].mean()[valid].reset_index()
    assert np.isfinite(d[list(NAMES)].values).all()
    d = d[d.day.dt.year.between(2017, 2025)].copy()
    d["year"] = d.day.dt.year
    d["month"] = d.day.dt.month
    return d


def stored(c, key):
    v = c.read(key)
    if v.shape[-1] == 7:
        p = c.read("season").copy()
        p[..., :7] = v
        return p
    return v


def score(d, flag):
    rows = []
    for y in YEARS:
        c = Frame("japan", "sonde", y)
        sites = c.info()["names"]
        dates = pd.date_range(f"{y}-01-01", periods=len(c.orig) + 90)
        series = np.stack(
            [
                d.pivot(index="day", columns="station", values=k)
                .reindex(index=dates, columns=sites)
                .to_numpy()
                for k in NAMES
            ]
        )
        base = stored(c, "season")
        for key in MODELS:
            pred = stored(c, key)
            for ep in ENDS:
                q = limits(base, pred, series, *BANDS[ep])
                rows.append(dict(heights=flag, year=y, model=key, endpoint=ep, **q))
    return rows


def simultaneous(local, data, region):
    y = local[local.valid_local & local.same_surface & local.region.eq(region)][
        ["station", "nominal", "ZWD"]
    ]
    same = data.merge(y, on=["station", "nominal"], how="inner", validate="one_to_one")
    rows = []
    for kind, group in [("all", same), ("reported", same[same.known == 1])]:
        for station, v in [("all", group), *group.groupby("station")]:
            if len(v) == 0:
                continue
            inside = (v.ZWD >= v.dry) & (v.ZWD <= v.saturated)
            for method in ("subtotal", *NAMES):
                e = v[method] - v.ZWD
                rows.append(
                    dict(
                        region=region,
                        method=method,
                        station=station,
                        heights=kind,
                        launches=len(v),
                        heights_missing=v.fallback.sum(),
                        bias=e.mean(),
                        mae=e.abs().mean(),
                        median_abs=e.abs().median(),
                        rmse=np.sqrt((e * e).mean()),
                        in_range=inside.mean(),
                        mean_width=(v.saturated - v.dry).mean(),
                    )
                )
    return rows


def main():
    release = require_release()
    validate_east()
    local = truth("joined")
    closure = []
    items = []
    for region in ["east", "japan"]:
        f = load(region)
        g = f[f.reason == "pass"]
        closure += simultaneous(local, g, region)
        d = f[f.year.between(2017, 2025)]
        for st, v in [("all", d), *d.groupby("station")]:
            a = v[v.reason == "pass"]
            h = v[v.qc == "top"]
            width = a.saturated - a.dry
            items.append(
                dict(
                    region=region,
                    station=st,
                    profiles=len(v),
                    top_fail=len(h),
                    reversals=h.reversal.eq(True).sum(),
                    stop_over200=h.pressure.gt(200).sum(),
                    t40=np.isclose(h.temperature, -40.1).sum(),
                    cold=h.temperature.le(-38).sum(),
                    known100=h.thermal_100.eq(True).sum(),
                    accepted=len(a),
                    accepted_with_height=a.known.sum(),
                    median_join=a.p_join.median(),
                    median_width=width.median(),
                    q95_width=width.quantile(0.95),
                )
            )
    save_table(pd.DataFrame(closure), "match_local", HERE)
    save_table(pd.DataFrame(items), "ceilings", HERE)
    annual = []
    meta = []
    path = DIR / "pairs.csv"
    for flag in ["reported", "fallback_allowed"]:
        dt = daily(g, flag)
        dt["heights"] = flag
        meta.append(dt)
        annual.extend(score(dt, flag))
        print(flag, len(dt), dt.groupby("month").size().to_dict(), flush=True)
    z = pd.concat(meta, ignore_index=True)
    z.to_csv(path, index=False)
    save_table(
        z.groupby(["heights", "year", "month", "station"])
        .size()
        .reset_index(name="days"),
        "seasons",
        HERE,
    )
    table = pd.DataFrame(annual)
    assert len(table) == len(YEARS) * 2 * len(MODELS) * len(ENDS)
    save_table(table, "scenario_years", HERE)
    g = table.groupby(["heights", "model", "endpoint"])
    mean = g[
        [
            k
            for k in table.columns
            if k.endswith(("_gain", "_rmse", "_bias")) or k in ["lower", "upper"]
        ]
    ].mean()
    mean["eligible_years"] = g.lower.count()
    mean["station_years"] = g.sites.sum()
    mean["records"] = g.records.sum()
    report = mean.reset_index()
    save_table(report, "scenario_results", HERE)
    print(pd.DataFrame(items).query("station=='all'").round(3).to_string(index=False))
    print(
        report[
            (report.heights == "reported")
            & report.endpoint.isin(["D1", "D1-30", "D1-90", "D31-90"])
        ][
            [
                "endpoint",
                "model",
                "half_rmse",
                "lower",
                "upper",
                "eligible_years",
                "station_years",
                "records",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    from pathlib import Path

    dump(
        dict(
            base=release,
            partial_column_top_hpa=100,
            scores=sha(HERE / "scenario_results.csv"),
            pairs=sha(path),
            bound_code=sha(HERE / "bounds.py"),
            parser=sha(HERE / "cold_profiles.py"),
            script=sha(Path(__file__)),
            plan=sha(REGISTER),
        ),
        HERE / "summary.json",
    )


if __name__ == "__main__":
    main()
