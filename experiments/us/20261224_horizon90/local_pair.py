"""Compare the user's product and the IGRA column for identical launches."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from compare import windows, prediction
from daily import OUT, HERE, LAYOUTS, T0, dump, sha
from filters import direct, pooled
from forecast import Model, reference_data, setup
from separation import sufficient, contenders, fast_linear, slow_response, compose
from spec import BANDS, Case
from state import FIT
from verification import (
    save_table,
    statistics,
    collapse,
    averages,
    eligibility,
    band_reduce,
    METRICS,
    VERIFY,
)

YEARS = tuple(range(2014, 2020))
PATH = OUT / "local_pairs"
FILE = OUT / "soundings/local_profiles.csv"


def issue():
    PATH.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    model = Model()
    meta = []
    for y in YEARS:
        fit = [k for k in FIT if k < y]
        beta = direct(pooled(fit), end=1)
        gamma = contenders(sufficient(fit))["month"]
        for key in LAYOUTS:
            c = Case("local", y, key)
            z, h, r, q, o = reference_data(c)
            f = setup(z, h, r, q, o)
            assert "labels" not in f and max(fit) < y
            signal = fast_linear(f, beta)
            delta = slow_response(f, gamma)
            forecasts = dict(
                season=windows(f["season"]),
                persistence=prediction(f, method="persist"),
                linear=compose(f, signal, delta),
            )
            if y > 2016:
                forecasts["split"] = model.core(f)
            for name, v in forecasts.items():
                assert np.isfinite(v).all() and v.min() >= 0
                if y == 2019:
                    np.testing.assert_allclose(v, c.read(name), atol=0.00015)
            p = PATH / (c.path.name + ".npz")
            np.savez(p, origins=o, names=f["stations"], refs=f["refs"], **forecasts)
            meta.append(
                dict(
                    year=y,
                    layout=key,
                    fit_through=max(fit),
                    models=list(forecasts),
                    queries=len(q),
                    references=len(f["refs"]),
                    file=p.name,
                    sha256=sha(p),
                )
            )
        print(y, max(fit), len(o), flush=True)
    dump(
        dict(
            files=meta,
            plan=sha(HERE / "local_plan.json"),
            code=sha(HERE / "local_pair.py"),
        ),
        HERE / "local_archive.json",
    )


def daily_pair(obs, actual=True):
    keep = (
        obs.ZWD.notna()
        & (obs.qc == "pass")
        & obs.nominal.dt.hour.isin([0, 12])
        & obs.same_surface.eq(True)
    )
    x = obs.loc[keep].copy()
    if actual:
        x = x[x.minutes.between(-120, 30)]
        x["date"] = x.release.dt.normalize()
    else:
        x["date"] = x.nominal.dt.normalize()
    grp = x.groupby(["station", "date"]).agg(
        local=("ZWD", "mean"),
        igra=("integral", "mean"),
        n=("ZWD", "size"),
        lo=("release", "min"),
        hi=("release", "max"),
    )
    ok = grp.n == 2
    if actual:
        ok &= ((grp.hi - grp.lo) / pd.Timedelta(hours=1)).between(8, 16)
    values = grp[ok].reset_index()
    assert np.isfinite(values[["local", "igra"]].values).all()
    return values


def score(d, meta, mode):
    p = PATH / meta["file"]
    assert sha(p) == meta["sha256"]
    year = meta["year"]
    with np.load(p) as z:
        origins, names = z["origins"], z["names"]
        dates = pd.date_range(
            T0 + pd.Timedelta(days=int(origins[0])), periods=len(origins) + 90
        )
        assert dates[-1] == pd.Timestamp(f"{year}-12-31")
        pair = []
        for source in ["local", "igra"]:
            a = d.pivot(index="date", columns="station", values=source).reindex(
                index=dates, columns=names
            )
            pair.append(a.to_numpy(float))
        np.testing.assert_array_equal(np.isfinite(pair[0]), np.isfinite(pair[1]))
        n = np.isfinite(pair[0]).sum(0)
        valid = np.isfinite(windows(pair[0]))
        count = band_reduce(valid, valid)
        ok = eligibility(windows(pair[0]), n, sonde=True)
        models = {k: averages(z[k], valid, count) for k in meta["models"]}
    detail = []
    stats = []
    for source, a in zip(["local", "igra"], pair):
        y = averages(windows(a), valid, count)
        for name, pred in models.items():
            st = statistics(pred, y, ok)
            common = dict(
                timing=mode, year=year, layout=meta["layout"], source=source, model=name
            )
            stats.append(
                pd.DataFrame(dict(**common, endpoint=list(BANDS), **collapse(st)))
            )
            for j in np.flatnonzero(n >= 60):
                detail.append(
                    pd.DataFrame(
                        dict(
                            **common,
                            station=names[j],
                            pair_days=int(n[j]),
                            endpoint=list(BANDS),
                            **dict(zip(METRICS, st[j].T)),
                        )
                    )
                )
    return pd.concat(stats), pd.concat(detail)


def verify():
    from freeze import require_seal

    require_seal()
    samples = pd.read_csv(FILE, parse_dates=["nominal", "release"])
    receipt = json.loads((HERE / "local_archive.json").read_bytes())
    panels, sites, counts = [], [], []
    for timing in ("launch", "nominal"):
        values = daily_pair(samples, timing == "launch")
        values["year"] = values.date.dt.year
        values = values[values.year.isin(YEARS)].copy()
        values["diff"] = values.igra - values.local
        stats = values.groupby(["station", "year"]).agg(
            days=("diff", "size"),
            bias=("diff", "mean"),
            mae=("diff", lambda v: np.abs(v).mean()),
            rmse=("diff", lambda v: np.sqrt((v * v).mean())),
        )
        counts.append(stats.reset_index().assign(timing=timing))
        print(timing, len(values), flush=True)
        for meta in receipt["files"]:
            a, b = score(values, meta, timing)
            panels.append(a)
            sites.append(b)
    df = pd.concat(panels, ignore_index=True)
    summary = (
        df.groupby(["timing", "source", "year", "endpoint", "model"])[
            ["sites", "records", "rmse", "mae", "bias"]
        ]
        .mean()
        .reset_index()
    )
    save_table(pd.concat(counts, ignore_index=True), "local_concurrent")
    save_table(summary, "local_years")
    save_table(df, "local_years_layout", VERIFY)
    bysite = pd.concat(sites, ignore_index=True)
    save_table(bysite, "local_station_layout", VERIFY)
    s = (
        bysite.query("timing=='launch' and year>=2017 and n>0")
        .groupby(["station", "year", "model", "endpoint", "source"])[
            ["rmse", "mae", "bias", "pair_days", "n"]
        ]
        .mean()
    )
    save_table(s.reset_index(), "local_stations")
    out = []
    for start in (2014, 2017):
        x = summary.query("year>=@start").groupby(
            ["timing", "source", "endpoint", "model"]
        )
        u = x[["rmse", "mae", "bias"]].mean()
        u["years"] = x.rmse.count()
        out.append(u[u.years == 2020 - start].reset_index().assign(first=start))
    save_table(pd.concat(out), "local_summary")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["issue", "verify"])
    args = ap.parse_args()
    issue() if args.action == "issue" else verify()
