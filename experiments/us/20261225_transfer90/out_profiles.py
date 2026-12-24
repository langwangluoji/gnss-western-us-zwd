"""Reintegrate eastern and Japanese soundings with exactly the western specification.

No forecast code imports any observation table. Access to both local files and the
NCEI profiles requires release of all methods and the manifest of source files.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from transfer_setup import BASE, HERE, ROOT, sha, dump
from verification import save_table, SAMPLES
import soundings

sys.path.insert(0, str(BASE / "audit"))
from reintegrate import compare_one, summarize

OUT = ROOT / "observed_sondes"
DEST = HERE / "evidence"
SENS = ("provided", "independent", "joined", "wider_local", "wider_igra")
LOCAL = Path("data/data")


def path_for(st):
    return ROOT / "igra" / f"{st}-data.txt.zip"


def read_local(site, inputs):
    """Ground values are used only for comparison against complete integrals."""
    from embargo import require_release

    require_release()
    items = []
    for yr, p, digest in inputs:
        assert sha(p) == digest and 2014 <= yr <= 2019
        d = pd.read_csv(p, usecols=[0, 3, 4, 5, 9, 10, 11], parse_dates=[0])
        d = d.rename(columns={d.columns[0]: "nominal"})
        assert (d.nominal.dt.year == yr).all()
        a = d.drop_duplicates("nominal", keep="first").set_index("nominal")
        a["valid_local"] = a.ZWD.between(0, 600) & np.isclose(
            a.ZWD + a.ZHD, a.ZTD, atol=0.001
        )
        items.append(a[["LAT", "LON", "ELV", "ZWD", "valid_local"]])
    result = pd.concat(items)
    assert result.index.is_unique
    result["same_surface"] = (
        (result.LAT.sub(site.lat).abs() < 0.01)
        & (result.LON.sub(site.lon).abs() < 0.01)
        & (result.ELV.sub(site.H).abs() < 0.51)
    )
    km = 111.0 * np.hypot(
        result.LAT - site.lat, (result.LON - site.lon) * np.cos(np.deg2rad(site.lat))
    )
    result["close_surface"] = (km <= 2.0) & (result.ELV.sub(site.H).abs() <= 20.0)
    return result


def one(job):
    from embargo import require_release

    require_release()
    site, ledger, digest = job
    st = site.station
    assert sha(path_for(st)) == digest
    # Within this worker the original parser and all QC rules are reused.
    prior = soundings.archive
    soundings.archive = path_for
    try:
        obs, _ = soundings.process((site, 2014 if ledger else 2017, 2026, False))
        obs["region"] = site.region
        if not ledger:
            return obs, None, None, None
        files = [(y, LOCAL / str(y) / (st + "_met"), key) for y, key in ledger]
        local = read_local(site, files)
        matched = local.join(
            obs.set_index("nominal"), how="left", validate="one_to_one"
        )
        matched["station"] = st
        matched["region"] = site.region
        matched["qc"] = matched.qc.fillna("unmatched")
        matched = matched.reset_index()
        selected = matched.loc[
            (matched.qc == "pass") & matched.valid_local & matched.same_surface
        ]
        if not len(selected):
            return obs, matched, None, None
        pairs, err = compare_one(
            st, site.lat, files, selected, soundings.raw(st, 2014, 2019)
        )
        return obs, matched, pairs, err
    finally:
        soundings.archive = prior


def matching(d):
    """All three exact methods use identical launches; 'wider' gives a two-way check."""
    v = d[
        d.valid_local
        & (d.qc == "pass")
        & d.minutes.between(-120, 30)
        & d.nominal.dt.hour.isin([0, 12])
    ].copy()
    v["date"] = v.release.dt.normalize()
    groups = []
    for exact, mask, keys in [
        (
            True,
            v.same_surface & v.status.eq("pass"),
            {"provided": "ZWD", "independent": "integral", "joined": "joined"},
        ),
        (False, v.close_surface, {"wider_local": "ZWD", "wider_igra": "integral"}),
    ]:
        z = v[mask].copy()
        cols = ["station", "date"]
        g = z.groupby(cols, sort=True)
        a = g.agg(n=("nominal", "size"), lo=("release", "min"), hi=("release", "max"))
        ok = (a.n == 2) & ((a.hi - a.lo) / pd.Timedelta(hours=1)).between(8, 16)
        for tag, k in keys.items():
            q = a.join(g[k].mean().rename("z"))[ok]
            assert q.z.notna().all()
            groups.append(q.reset_index().assign(case=tag))
    return pd.concat(groups, ignore_index=True)


def store_table(frame, name, receipts):
    p = OUT / (name + ".csv")
    frame.to_csv(p, index=False)
    receipts[name] = dict(rows=len(frame), sha256=sha(p))


def run(workers=3):
    from embargo import require_release

    require_release()
    OUT.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    f = pd.read_csv(HERE / "sonde_geometry.csv")
    files = pd.read_csv(HERE / "igra_sources.csv").set_index("station")
    overlap = pd.read_csv(HERE / "provided_profiles.csv")
    todo = []
    for _, s in f.iterrows():
        a = overlap[overlap.station == s.station]
        todo.append((s, list(zip(a.year, a.sha256)), files.loc[s.station, "sha256"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = []
        for j, (d, matched, pairs, err) in enumerate(pool.map(one, todo)):
            print(todo[j][0].station, len(d), int(d.qc.eq("pass").sum()), flush=True)
            results.append((d, matched, pairs, err))
    allobs, local, pairs, errors = [
        pd.concat([v for v in x if v is not None], ignore_index=True)
        for x in zip(*results)
    ]
    observed = local.merge(
        pairs.drop(columns=["year"]),
        on=["station", "nominal"],
        how="left",
        validate="one_to_one",
    )
    observed["year"] = observed.nominal.dt.year
    assert not allobs.duplicated(["station", "nominal"]).any()
    assert set(f.station) == set(allobs.station)
    summary = (
        allobs.assign(year=allobs.nominal.dt.year)
        .groupby(["region", "station", "year", "qc"])
        .size()
        .reset_index(name="n")
    )
    save_table(summary, "profile_counts", DEST)
    dimensions = []
    for (region, station), g in observed.groupby(["region", "station"]):
        dimensions.append(
            dict(
                region=region,
                station=station,
                total=len(g),
                valid=g.valid_local.sum(),
                strict=g.same_surface.sum(),
                wider=g.close_surface.sum(),
                good=(g.qc == "pass").sum(),
                exact_integral=(
                    (g.qc == "pass") & g.same_surface & g.valid_local
                ).sum(),
                joined=g.status.eq("pass").sum(),
                lat=g.LAT.median(),
                lon=g.LON.median(),
                height=g.ELV.median(),
            )
        )
    save_table(pd.DataFrame(dimensions), "profile_overlap", DEST)
    save_table(
        observed.groupby(["station", "year", "status"], dropna=False)
        .size()
        .reset_index(name="n"),
        "profile_join_qc",
        DEST,
    )
    summarize(observed, errors, DEST)
    daily = pd.concat(
        [soundings.daily_records(allobs, SAMPLES), matching(observed)],
        ignore_index=True,
    )
    daily = daily[daily.date.dt.year.between(2017, 2025)].copy()
    daily["region"] = daily.station.map(f.set_index("station").region)
    assert (
        daily.region.notna().all()
        and not daily.duplicated(["station", "case", "date"]).any()
    )
    fcount = (
        daily.assign(year=daily.date.dt.year)
        .groupby(["case", "region", "station", "year"])
        .size()
        .reset_index(name="days")
    )
    save_table(fcount, "profile_days", DEST)
    closure = []
    for reg, z in observed.groupby("region"):
        for label, mask in [
            ("all_exact", z.same_surface),
            ("joined", z.status.eq("pass")),
            ("wider", z.close_surface),
        ]:
            a = z[z.valid_local & z.qc.eq("pass") & mask]
            for method in ["integral"] + (
                ["partial", "joined", "joined_trap", "joined_logp"]
                if label == "joined"
                else []
            ):
                x = a[method] - a.ZWD
                closure.append(
                    dict(
                        region=reg,
                        sample=label,
                        method=method,
                        profiles=len(a),
                        sites=a.station.nunique(),
                        mean=x.mean(),
                        median_abs=x.abs().median(),
                        mae=x.abs().mean(),
                        rmse=np.sqrt((x * x).mean()),
                        p95=x.abs().quantile(0.95),
                    )
                )
    save_table(pd.DataFrame(closure), "profile_closure", DEST)
    receipts = {}
    for data, tag in [
        (allobs, "igra"),
        (daily, "daily"),
        (observed, "joined"),
        (errors, "layer_errors"),
    ]:
        store_table(data, tag, receipts)
    dump(receipts, DEST / "profile_receipt.json")
    print(pd.DataFrame(closure).round(4).to_string(index=False))


def fetch(c, tag="pair"):
    from embargo import require_release

    require_release()
    assert c.soundings and tag in (*SAMPLES, *SENS)
    p = OUT / "daily.csv"
    assert (
        sha(p)
        == json.loads((DEST / "profile_receipt.json").read_bytes())["daily"]["sha256"]
    )
    a = pd.read_csv(p, parse_dates=["date"])
    a = a[(a["case"] == tag) & (a.region == c.region) & (a.date.dt.year == c.year)]
    grid = pd.date_range(f"{c.year}-01-01", periods=len(c.orig) + 90)
    return (
        a.pivot(index="date", columns="station", values="z")
        .reindex(index=grid, columns=c.query().station)
        .values.astype("f8")
    )


if __name__ == "__main__":
    run()
