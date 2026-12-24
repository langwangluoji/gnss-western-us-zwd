"""Obtain and reduce only public GNSS observations used for the measurement check."""

import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import csv
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd

from match_sites import DIR, HERE, OUT, PREV, PERIOD, H, X, sha, selected, dump
from products import xyz, ngl_one
import acquire

RAW = DIR / "receiver"
LOG = DIR / "requests.csv"
COLS = "group station year status bytes sha256".split()
LOCAL = {"western": OUT / "ngl", "transfer": PREV / "ngl", "new": DIR}
TABLE = HERE / "receiver_sources.csv"


def jobs():
    core = pd.read_csv(
        OUT / "column_checks" / "matched.csv", usecols=["station", "status"]
    )
    other = pd.read_csv(
        PREV / "observed_sondes" / "joined.csv", usecols=["station", "status"]
    )
    local = set(pd.concat([core, other]).query("status=='pass'").station)
    for p in selected().itertuples():
        yrs = set(PERIOD[p.region])
        if p.sonde in local:
            yrs.update(range(2014, 2020))
        for yr in sorted(yrs):
            yield p.receiver, yr


def catalogue():
    sources = {}
    wanted = set(jobs())

    def include(tag, rows):
        for r in rows:
            node = (r.station, r.year)
            if node not in wanted or r.status not in (200, 404):
                continue
            prev = sources.get(node)
            if prev and prev["status"] == 200:
                if r.status == 200:
                    assert prev["sha256"] == r.sha256
                continue
            sources[node] = dict(
                cache=tag,
                group=r.group,
                station=r.station,
                year=r.year,
                status=r.status,
                bytes=r.bytes,
                sha256=r.sha256 if r.status == 200 else "",
            )

    already = pd.read_csv(H / "input_ngl.csv", dtype={"site": str}).rename(
        columns={"site": "station", "role": "group"}
    )
    include("western", already.itertuples())
    f = pd.concat(
        [
            pd.read_csv(X / (phase + "_sources.csv"), dtype={"station": str})
            for phase in ("stream", "target", "history")
        ]
    )
    include("transfer", f.itertuples())
    if LOG.exists():
        df = pd.read_csv(LOG, dtype={"station": str}).drop_duplicates(
            ["station", "year"], keep="last"
        )
        include("new", df.itertuples())
    return sources


def locate(r):
    return LOCAL[r.cache] / r.group / f"{r.station}.{r.year}.trop.zip"


def run(workers, download):
    RAW.mkdir(exist_ok=True, parents=True)
    known = catalogue()
    todo = [("receiver", s, y) for s, y in jobs() if (s, y) not in known]
    print("reused", len(known), "missing from cache", len(todo), flush=True)
    if not download:
        return
    acquire.NG = DIR
    if todo:
        new = not LOG.exists()
        start = time.monotonic()
        with (
            ThreadPoolExecutor(workers) as pool,
            LOG.open("a", newline="", encoding="utf8") as f,
        ):
            w = csv.writer(f)
            if new:
                w.writerow(COLS)
            for j, row in enumerate(pool.map(acquire.task, todo), 1):
                w.writerow(row)
                f.flush()
                if j % 20 == 0 or j == len(todo):
                    print(j, row[:4], round(time.monotonic() - start, 1), flush=True)
    d = catalogue()
    assert set(d) == set(jobs())
    table = pd.DataFrame([d[key] for key in sorted(d)])
    for row in table.itertuples():
        if row.status == 200:
            f = locate(row)
            assert f.stat().st_size == row.bytes and sha(f) == row.sha256
        else:
            assert row.status == 404
    t = table.to_csv(index=False, lineterminator="\n").encode()
    if TABLE.exists():
        assert TABLE.read_bytes() == t
    else:
        TABLE.write_bytes(t)
    print(table.groupby(["cache", "status"]).size(), sha(TABLE), flush=True)


def year_data(row):
    row = SimpleNamespace(**row)
    info = selected().set_index("receiver").loc[row.station]
    pos = xyz(info.lat, info.lon, info.height)
    found = row.status == 200
    args = (
        "verification",
        row.station,
        row.year,
        pos,
        locate(row) if found else None,
        row.sha256 if found else "",
    )
    day, nh, log, _, _, hourly = ngl_one(args)
    assert np.array_equal(np.isfinite(day), np.isfinite(hourly).sum(1) >= 18)
    assert np.array_equal(np.isfinite(hourly).sum(1), nh)
    ok = np.isfinite(day)
    if ok.any():
        np.testing.assert_allclose(
            day[ok], np.nanmean(hourly.astype(float)[ok], axis=1), atol=5e-5
        )
    f = DIR / f"{row.station}_{row.year}.npz"
    np.savez(f, daily=day, hours=hourly)
    log["data"] = sha(f)
    return log


def convert(workers):
    t = pd.read_csv(TABLE, dtype={"station": str})
    assert sorted(jobs()) == list(zip(t.station, t.year, strict=True))
    with ProcessPoolExecutor(workers) as pool:
        logs = list(pool.map(year_data, t.to_dict("records")))
    df = pd.DataFrame(logs)
    assert df.bad_format.sum() == 0
    out = HERE / "receiver_qc.csv"
    df.drop(columns=["first_error"]).to_csv(out, index=False, lineterminator="\n")
    dump(
        dict(
            source=sha(TABLE),
            qc=sha(out),
            map=sha(HERE / "selection.json"),
            adapter=sha(HERE / "receiver.py"),
            reducer=sha(H / "products.py"),
        ),
        HERE / "receiver_inputs.json",
    )
    print(
        df[
            [
                "archive",
                "present",
                "available",
                "valid_hours",
                "bad_coord",
                "bad_format",
            ]
        ].sum(),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("count", "download", "convert"))
    ap.add_argument("--workers", type=int, default=2, choices=[1, 2, 3])
    args = ap.parse_args()
    if args.step == "convert":
        convert(args.workers)
    else:
        run(args.workers, args.step == "download")
