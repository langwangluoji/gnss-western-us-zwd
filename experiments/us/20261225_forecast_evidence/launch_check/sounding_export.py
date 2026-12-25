"""Local launch ledger and site-level comparison based on frozen forecasts.

All launch identities, numerical profile estimates, day pairs, observations,
point predictions and case errors stay outside Git. Only aggregate scores,
counts and hashes are written under experiments.
"""

from pathlib import Path
import argparse
import sys
import pandas as pd
import numpy as np
from itertools import product

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from catalog import BASE, A, H, digest, load, write, table

OUTPUT = A / "launch_check"
RAW = BASE / "data" / "data"
LAND = A / "soundings"
OLD = H / "audit" / "column_scores.csv"
NEW = H / "evidence" / "paired_years.csv"
T0 = pd.Timestamp("2000-01-01")
SOURCES = ["local", "joined", "integral", "partial"]
CONTROL = ["season", "persistence", "linear", "split"]
BANDS = {
    "D1": (1, 1),
    "D2-7": (2, 7),
    "D1-7": (1, 7),
    "D8-14": (8, 14),
    "D15-30": (15, 30),
    "D30": (30, 30),
    "D31-60": (31, 60),
    "D61-90": (61, 90),
    "D90": (90, 90),
    "D1-30": (1, 30),
    "D1-90": (1, 90),
    "D31-90": (31, 90),
    "D8-90": (8, 90),
    "D8-30": (8, 30),
}
METRICS = ["rmse", "mae", "bias", "records", "sites"]
KEY = ["period", "year", "layout", "station", "endpoint"]


def save_local(d, name):
    p = OUTPUT / name
    raw = d.to_csv(
        index=False, lineterminator="\n", encoding="utf-8", float_format="%.10f"
    ).encode("utf-8-sig")
    if p.exists():
        assert p.read_bytes() == raw, p.name
    else:
        OUTPUT.mkdir(exist_ok=True, parents=True)
        p.write_bytes(raw)
    return dict(hash=digest(p), rows=len(d))


def frozen():
    lock = load(H / "seal.json")
    rec = load(H / "release_receipt.json")
    assert digest(H / "seal.json") == rec["seal_sha256"]
    for filename in [
        "frozen_outputs.csv",
        "local_input.csv",
        "local_archive.json",
        "sonde_sites.csv",
    ]:
        p = H / filename
        assert lock["sha256"][p.relative_to(BASE).as_posix()] == digest(p)
    return pd.read_csv(H / "frozen_outputs.csv").set_index("relative").sha256.to_dict()


def read_launches(meta):
    f = LAND / "local_profiles.csv"
    assert digest(f) == meta[f.relative_to(A).as_posix()]
    cols = ["nominal", "release"]
    u = pd.read_csv(f, parse_dates=cols)
    u = u[u.ZWD.notna()].copy()
    assert len(u) == 34434
    fields = ["station", "nominal"]
    assert not u.duplicated(fields).any()
    # Verify each launch and ground value against the supplied first row.
    src = pd.read_csv(H / "local_input.csv")
    for r in src.itertuples():
        file = RAW / str(r.year) / (r.station + "_met")
        assert digest(file) == r.sha256
        raw = pd.read_csv(
            file, usecols=lambda s: s in {"Unnamed: 0", "ZWD"}, parse_dates=[0]
        )
        assert list(raw.columns) == ["Unnamed: 0", "ZWD"]
        raw.columns = ["nominal", "given"]
        raw = raw.drop_duplicates("nominal")
        t = u[(u.station == r.station) & (u.nominal.dt.year == r.year)]
        k = t.merge(raw, on="nominal", validate="one_to_one")
        assert len(k) == r.nominal == len(raw) == len(t)
        np.testing.assert_allclose(k.given, k.ZWD, atol=1.0e-8, rtol=0.0)
    a = pd.read_csv(A / "column_checks/matched.csv", parse_dates=cols)
    matched = u.merge(
        a[
            fields
            + [
                "status",
                "surface_row",
                "first60",
                "top_height",
                "top_pressure",
                "upper",
                "partial",
                "joined",
                "levels",
                "comparable",
                "ZWD",
                "integral",
            ]
        ],
        on=fields,
        how="left",
        suffixes=("", "_review"),
        validate="one_to_one",
    )
    assert len(matched) == len(u)
    hit = matched.status.notna()
    for k in ["ZWD", "integral"]:
        np.testing.assert_allclose(
            matched.loc[hit, k], matched.loc[hit, k + "_review"], rtol=0, atol=1.0e-8
        )
    # 'levels' without suffix counts levels in IGRA if present, never local layers.
    if "levels_review" in matched:
        matched.rename(
            columns={"levels": "igra_levels", "levels_review": "lower_layers"},
            inplace=True,
        )
    m = matched.rename(
        columns={"ZWD": "local", "ELV": "height", "LAT": "lat", "LON": "lon"}
    )
    m["status"] = m.status.fillna("not_compared")
    m["common"] = m.status.eq("pass")
    assert m.common.sum() == 32262
    v = m[m.common]
    np.testing.assert_allclose(v.partial + v.upper, v.joined, rtol=0, atol=1e-8)
    closure = (
        pd.read_csv(H / "audit/column_closure.csv")
        .query("group=='all'")
        .set_index("method")
    )
    for k in ["integral", "partial", "joined"]:
        e = v[k] - v.local
        assert abs(e.mean() - closure.loc[k, "mean"]) < 1.0e-7
        assert abs(np.sqrt((e**2).mean()) - closure.loc[k, "rmse"]) < 1.0e-7
    eligible = (
        m.common
        & m.minutes.between(-120, 30)
        & m.nominal.dt.hour.isin([0, 12])
        & m.same_surface.eq(True)
        & m.qc.eq("pass")
    )
    m["date"] = m.release.dt.normalize()
    t = m.loc[eligible].groupby(["station", "date"])
    days = (
        t[SOURCES + ["upper"]]
        .mean()
        .join(t.release.agg(lo="min", hi="max", n="size"))
        .reset_index()
    )
    days = days[
        days.n.eq(2)
        & days.date.dt.year.between(2014, 2019)
        & ((days.hi - days.lo) / pd.Timedelta(hours=1)).between(8, 16)
    ].copy()
    days["period"] = "local"
    keys = ["station", "date"]
    pair_ids = pd.MultiIndex.from_frame(days[keys])
    m["paired"] = eligible & pd.MultiIndex.from_frame(m[keys]).isin(pair_ids)
    assert m.paired.sum() == 2 * len(days)
    launch = m[
        [
            "station",
            "nominal",
            "release",
            "date",
            "minutes",
            "lat",
            "lon",
            "height",
            "local",
            "partial",
            "upper",
            "joined",
            "integral",
            "top_height",
            "top_pressure",
            "top",
            "lower_layers",
            "igra_levels",
            "qc",
            "status",
            "common",
            "paired",
        ]
    ]
    return launch.sort_values(fields), days


def western():
    p = pd.read_csv(LAND / "igra_daily.csv", parse_dates=["date", "lo", "hi"])
    p = p[p.date.dt.year.between(2022, 2025) & p.case.eq("pair")].copy()
    assert p.n.eq(2).all() and not p.duplicated(["station", "date"]).any()
    assert ((p.hi - p.lo) / pd.Timedelta(hours=1)).between(8, 16).all()
    check = pd.read_csv(H / "evidence" / "coverage.csv").query(
        "region=='balloon' and sample=='pair' and period=='main'"
    )
    counts = p.groupby(p.date.dt.year).size()
    np.testing.assert_array_equal(
        counts.values, check.sort_values("year").obs_days.to_numpy()
    )
    return (
        p.drop(columns="case")
        .rename(columns={"z": "integral"})
        .assign(period="western")
    )


def mappings(mapping):
    for m in load(H / "local_archive.json")["files"]:
        f = A / "local_pairs" / m["file"]
        assert digest(f) == m["sha256"] == mapping[f.relative_to(A).as_posix()]
        with np.load(f) as a:
            yield "local", m["year"], m["layout"], a["names"], a["origins"], {
                k: a[k] for k in m["models"]
            }
    for y in range(2022, 2026):
        label = "20261210_0.2"
        base = A / "forecasts" / f"balloon_{y}_{label}"
        sources = [*CONTROL, "gru"]
        for f in [base / "meta.npz", *(base / (k + ".npy") for k in sources)]:
            assert digest(f) == mapping[f.relative_to(A).as_posix()]
        with np.load(base / "meta.npz") as d:
            n = len(pd.date_range(f"{y}-01-01", f"{y}-12-31")) - 90
            yield "western", y, label, d["names"], d["origins"][:n], {
                k: np.load(base / (k + ".npy"))[:n] for k in sources
            }


def aggregate(dates, names, days, methods, year, layout, period):
    var = SOURCES if period == "local" else ["integral"]
    names = list(names)
    values = {}
    for k in var:
        arr = (
            days.pivot(index="date", columns="station", values=k)
            .reindex(index=dates, columns=names)
            .values.astype(float)
        )
        values[k] = np.lib.stride_tricks.sliding_window_view(arr[1:], 90, axis=0)
    valid = np.isfinite(values["integral"])
    assert all(np.array_equal(np.isfinite(v), valid) for v in values.values())
    assert all(
        p.shape == valid.shape and np.isfinite(p).all() for p in methods.values()
    )
    yearly = (
        days[days.date.dt.year == year]
        .groupby("station")
        .size()
        .reindex(names, fill_value=0)
        .to_numpy()
    )
    records = []
    for label, (a, b) in BANDS.items():
        use = valid[..., a - 1 : b]
        n = use.sum(2)
        keep = n * 5 >= 4 * (b - a + 1)
        ok = keep & ((yearly >= 60) & (keep.sum(0) >= 10))[None, :]
        idx, j = np.where(ok)
        if len(idx) == 0:
            continue
        vectors = {}
        for k, w in {**values, **methods}.items():
            t = w[..., a - 1 : b]
            avg = np.sum(t, where=use, axis=2, dtype=float) / np.maximum(n, 1)
            vectors[k] = avg[idx, j]
        assert not set(values) & set(methods)
        records.append(
            pd.DataFrame(
                dict(
                    period=period,
                    year=year,
                    layout=layout,
                    station=np.asarray(names)[j],
                    endpoint=label,
                    issue=dates[idx],
                    first=dates[idx + a],
                    last=dates[idx + b],
                    days=n[idx, j],
                    annual_pairs=yearly[j],
                    **vectors,
                )
            )
        )
    return pd.concat(records, ignore_index=True)


def summarize(issued):
    records = []
    for period, sub in issued.groupby("period"):
        for source, model in product(
            SOURCES if period == "local" else ["integral"],
            [*CONTROL] + (["gru"] if period == "western" else []),
        ):
            q = sub.loc[sub[model].notna(), KEY].copy()
            error = sub.loc[q.index, model] - sub.loc[q.index, source]
            assert np.isfinite(error).all()
            q["bias"] = error
            q["mse"] = error**2
            q["mae"] = abs(error)
            rows = (
                q.groupby(KEY)
                .agg(
                    bias=("bias", "mean"),
                    mse=("mse", "mean"),
                    mae=("mae", "mean"),
                    records=("bias", "size"),
                )
                .reset_index()
            )
            rows["rmse"] = np.sqrt(rows.mse)
            records.append(rows.assign(source=source, model=model))
    t = pd.concat(records, ignore_index=True)
    k = ["period", "year", "layout", "source", "model", "endpoint"]
    u = (
        t.groupby(k)
        .agg(
            rmse=("rmse", "mean"),
            mae=("mae", "mean"),
            bias=("bias", "mean"),
            sites=("station", "size"),
            records=("records", "sum"),
        )
        .reset_index()
    )
    m = u.groupby([h for h in k if h != "layout"])[METRICS].mean().reset_index()
    return t, m


def verify(m):
    details = {}
    for period in ("local", "western"):
        if period == "local":
            ref = pd.read_csv(OLD)
            ref = ref[ref.source.isin(SOURCES)]
        else:
            ref = (
                pd.read_csv(NEW)
                .query(
                    "region=='balloon' and sample=='pair' and period=='main' and mode=='standard'"
                )
                .assign(source="integral")
            )
        keys = ["source", "year", "model", "endpoint"]
        t = ref.merge(
            m[m.period == period], on=keys, validate="one_to_one", suffixes=("_old", "")
        )
        assert len(t) == len(ref)
        assert set(ref.model).issubset(set(t.model))
        diffs = {}
        for k in METRICS:
            diff = float(abs(t[k] - t[k + "_old"]).max())
            assert diff < 1.0e-6, (period, k, diff)
            diffs[k] = diff
        details[period] = dict(cells=len(t), differences=diffs)
    return details


def run(publish=False):
    mapping = frozen()
    launches, d = read_launches(mapping)
    pairs = pd.concat([d, western()], ignore_index=True).sort_values(
        ["period", "station", "date"]
    )
    panels = []
    for period, y, k, names, o, forecast in mappings(mapping):
        days = pd.date_range(f"{y}-01-01", f"{y}-12-31")
        assert np.array_equal(T0 + pd.to_timedelta(o, unit="D"), days[:-90])
        p = aggregate(
            days, names, pairs[pairs.period == period], forecast, y, k, period
        )
        panels.append(p)
    issued = pd.concat(panels, ignore_index=True)
    assert not issued.duplicated(KEY + ["issue"]).any()
    station, summary = summarize(issued)
    checks = verify(summary)
    print(checks)
    print(pairs.groupby("period").size().to_dict())
    print(issued.groupby("period").size().to_dict())
    if not publish:
        return
    private = {
        name: save_local(d, name + ".csv")
        for name, d in [
            ("launches", launches),
            ("paired_days", pairs),
            ("issues", issued),
            ("site_scores", station),
            ("annual", summary),
        ]
    }
    groups = (
        launches.groupby(["station", launches.nominal.dt.year.rename("year")])
        .agg(
            supplied=("local", "size"),
            accepted=("common", "sum"),
            paired_launches=("paired", "sum"),
        )
        .reset_index()
    )
    geographic = (
        launches[launches.common]
        .groupby("station")
        .upper.agg(median_upper="median", mean_upper="mean")
        .reset_index()
    )
    curve = launches[launches.common].copy()
    curve["month"] = curve.nominal.dt.month
    monthly = (
        curve.groupby(["station", "month"])
        .agg(
            launches=("local", "size"),
            upper_mean=("upper", "mean"),
            upper_median=("upper", "median"),
            local_mean=("local", "mean"),
            joined_mean=("joined", "mean"),
            top_height=("top_height", "median"),
        )
        .reset_index()
    )
    results = dict(
        annual=table(HERE / "annual.csv", summary),
        counts=table(HERE / "counts.csv", groups),
        layers=table(HERE / "upper.csv", geographic),
        calendar=table(HERE / "monthly.csv", monthly),
    )
    obj = dict(
        offline_exports=private,
        rechecked=checks,
        summary=results,
        script=digest(Path(__file__)),
        alignment="Reported release date in UTC with two accepted launches 8-16 hours apart. Only common full profiles and pressure joins in 2014-19. GNSS forecasts are at the sounding site. Unobserved days are excluded from both sides of every paired mean.",
        original={
            q.relative_to(BASE).as_posix(): digest(q)
            for q in [
                H / "seal.json",
                H / "local_input.csv",
                OLD,
                NEW,
                H / "audit/column_closure.csv",
                LAND / "igra_daily.csv",
                A / "column_checks/matched.csv",
            ]
        },
    )
    print(write(HERE / "verification.json", obj))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    run(parser.parse_args().save)
