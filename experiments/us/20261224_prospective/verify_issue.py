"""Manual, single-origin verification. No training, scheduling or changes to issue files."""

import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import os
from pathlib import Path
import time
import zipfile
import numpy as np
import pandas as pd
import requests

from snapshot import (
    ROOT,
    HERE,
    RESULT,
    MANIFEST,
    FIRST_STUDY,
    GROUPS,
    METHODS,
    FIRST_VALID,
    LAST_VALID,
    info,
    stamp,
)
from daily import sha, dump
from products import ngl_one, xyz
from soundings import integrate, daily_records
from spec import BANDS, PRIMARY

ADJUSTED = ROOT / "age_adjusted"
DATES = pd.date_range(FIRST_VALID, LAST_VALID)
NG = info(FIRST_STUDY / "ngl_plan.json")["url"]
NOAA = "https://www.ncei.noaa.gov/pub/data/igra/data/data-por/{site}-data.txt.zip"
CLOCK = pd.Timestamp(LAST_VALID) + pd.Timedelta(days=1)
ORIGIN_YEAR = pd.Timestamp(FIRST_VALID).year
WEEKS = {f"week{i + 1}": (j, min(90, j + 6)) for i, j in enumerate(range(1, 91, 7))}
ENDPOINTS = (
    {f"D{j}": (j, j) for j in range(1, 91)} | WEEKS | {k: BANDS[k] for k in PRIMARY}
)


def check_date():
    if stamp().date() < CLOCK.date():
        raise RuntimeError(
            "Awaiting complete observations through "
            + LAST_VALID
            + " UTC. No files fetched."
        )


def issued():
    """Read both sets of frozen predictions with no edits."""
    for record, folder in [(MANIFEST, RESULT), (HERE / "age_issue.json", ADJUSTED)]:
        for k, meta in info(record)["files"].items():
            if k.startswith("nominal"):
                continue
            assert sha(folder / k) == meta["sha256"]
    d = pd.read_csv(RESULT / "prospective_daily.csv", dtype={"station": str})
    s = pd.read_csv(
        RESULT / "prospective_weeks_and_windows.csv", dtype={"station": str}
    )
    a = pd.read_csv(ADJUSTED / "age_daily.csv", dtype={"station": str})
    b = pd.read_csv(ADJUSTED / "age_windows.csv", dtype={"station": str})
    assert d.record.eq("prospective").all() and s.record.eq("prospective").all()
    assert d.groupby(["panel", "station"]).size().eq(90).all()
    daily = d.assign(endpoint="D" + d.lead.astype(str))
    extra = s[s["first"] != s["last"]].copy()
    extra["endpoint"] = extra.period.replace({"week1": "D1-7"})
    vals = pd.concat([daily, extra], ignore_index=True)
    key = ["panel", "station", "endpoint"]
    intervals = pd.concat([a, b[b["first"] != b["last"]]], ignore_index=True)
    cols = [k for k in a if k.startswith(("age_", "fresh_"))]
    joint = vals.merge(intervals[key + cols], on=key, how="left", validate="one_to_one")
    assert len(joint) == 341 * len(ENDPOINTS)
    match = joint.age_center.notna()
    np.testing.assert_allclose(
        joint.loc[match, "age_center"], joint.loc[match, "season"], atol=2e-8, rtol=0
    )
    for lead, day in enumerate(DATES, 1):
        assert daily.loc[daily.lead == lead, "valid_day"].eq(str(day.date())).all()
    return daily, joint.set_index(key).sort_index()


def archives(sites, folder):
    for s in sites.itertuples():
        for year in [0] if s.panel == "balloon" else [ORIGIN_YEAR, ORIGIN_YEAR + 1]:
            uri = (NOAA if not year else NG).format(site=s.station, year=year)
            dest = folder / uri.split("/")[-1]
            yield dict(
                station=s.station, panel=s.panel, year=year, url=uri, file=dest.name
            )


def fetch(args):
    r, folder = args
    path = folder / r["file"]
    if not path.exists():
        tmp = path.with_suffix(".part")
        for trial in range(4):
            try:
                time.sleep(0.45)
                with requests.get(
                    r["url"],
                    timeout=(25, 120),
                    stream=True,
                    headers={
                        "User-Agent": "GNSS-ZWD-verification/1.0 academic research"
                    },
                ) as z:
                    if z.status_code == 404:
                        return dict(**r, status=404, bytes=0, sha256="")
                    if z.status_code in (429, 503):
                        time.sleep(45 * (trial + 1))
                    z.raise_for_status()
                    with tmp.open("wb") as out:
                        for block in z.iter_content(131072):
                            out.write(block)
                if not zipfile.is_zipfile(tmp):
                    raise ValueError("Expected zip")
                os.replace(tmp, path)
                break
            except (requests.RequestException, ValueError):
                if trial == 3:
                    raise
                time.sleep(5 * (trial + 1))
    if not zipfile.is_zipfile(path):
        raise ValueError(str(path))
    return dict(**r, status=200, bytes=path.stat().st_size, sha256=sha(path))


def soundings(path, st, first, limit):
    """Process IGRA headers up to and including 00 UTC on the day after verification."""
    with zipfile.ZipFile(path) as z, z.open(path.name[:-4]) as inp:
        for head in inp:
            assert head.startswith(b"#" + st.encode() + b" ")
            yr = int(head[13:17])
            h = int(head[24:26])
            levels = [next(inp) for _ in range(int(head[32:36]))]
            if yr < first or h == 99:
                continue
            t = pd.Timestamp(yr, int(head[18:20]), int(head[21:23]), h)
            if t > limit:
                break
            when = int(head[27:31])
            off = (
                ((when // 100) * 60 + when % 100 - 60 * h + 720) % 1440 - 720
                if 0 <= when // 100 < 24 and 0 <= when % 100 < 60
                else np.nan
            )
            a = np.array(
                [
                    [
                        int(v[1:2]),
                        int(v[9:15]) / 100,
                        int(v[16:21]),
                        int(v[22:27]) / 10,
                        int(v[28:33]) / 10,
                        int(v[34:39]) / 10,
                    ]
                    for v in levels
                    if v[:1] != b"3"
                ]
            )
            yield t, off, int(head[55:62]) / 1.0e4, int(head[63:71]) / 1.0e4, a


def launches(path, site, first, limit):
    seq = list(soundings(path, site.station, first, limit))
    surfaces = {}
    for y in range(first, limit.year + 1):
        z = [
            a[0, 2]
            for t, off, lat, lon, a in seq
            if t.year == y and a.size and a[0, 0] == 1 and abs(a[0, 2] - site.H) <= 60
        ]
        surfaces[y] = float(np.median(z)) if z else site.H
    out = []
    for t, off, lat, lon, a in seq:
        km = 111 * np.hypot(
            lat - site.lat, (lon - site.lon) * np.cos(np.deg2rad(site.lat))
        )
        v = (
            {"qc": "relocation"}
            if km > 10
            else integrate(a, site.H, site.lat, surfaces[t.year])
        )
        release = t + pd.Timedelta(minutes=off) if np.isfinite(off) else pd.NaT
        out.append(
            dict(station=site.station, nominal=t, minutes=off, release=release, **v)
        )
    profiles = pd.DataFrame(out)
    if not len(profiles) or not profiles.qc.eq("pass").any():
        return pd.Series(dtype=float)
    assert not profiles.nominal.duplicated().any()
    pairs = daily_records(profiles, ["pair"])
    return pairs.set_index("date").z


def parse(job):
    r, folder, site = job
    path = folder / r["file"]
    if r["status"] == 404:
        return pd.Series(dtype=float), {}
    assert sha(path) == r["sha256"]
    if not r["year"]:
        y = launches(path, site, ORIGIN_YEAR, CLOCK)
        qc = dict(pairs=len(y))
    else:
        ref = xyz(site.lat, site.lon, site.height_m)
        a, _, qc, *_ = ngl_one(
            (r["panel"], r["station"], r["year"], ref, path, r["sha256"])
        )
        y = pd.Series(a, index=pd.date_range(f"{r['year']}-01-01", periods=len(a)))
    return y.loc[y.index < CLOCK], qc


def get_data(d, folder, workers):
    sites = d[d.lead == 1]
    assert sites.station.is_unique and len(sites) == 341
    folder.mkdir(exist_ok=True)
    todo = list(archives(sites, folder))
    with ThreadPoolExecutor(max_workers=min(workers, 3)) as pool:
        src = list(pool.map(fetch, [(r, folder) for r in todo]))
    pd.DataFrame(src).to_csv(folder.parent / "archives.csv", index=False)
    geo = sites.set_index("station")
    sonde = pd.read_csv(FIRST_STUDY / "sonde_sites.csv").set_index(
        "station", drop=False
    )
    tasks = [
        (r, folder, (sonde if r["panel"] == "balloon" else geo).loc[r["station"]])
        for r in src
    ]
    by, notes = {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r, (vals, qc) in zip(src, pool.map(parse, tasks)):
            by.setdefault(r["station"], []).append(vals)
            notes.append(dict(**qc, source=r["file"]))
    table = pd.DataFrame(
        {k: pd.concat(v, verify_integrity=True) for k, v in by.items()}
    )
    obs = table.reindex(pd.date_range(f"{ORIGIN_YEAR}-01-01", LAST_VALID))
    pd.DataFrame(notes).to_csv(folder.parent / "qc.csv", index=False)
    obs.to_csv(folder.parent / "observed.csv", index_label="date")
    return obs


def average(days, valid):
    return np.where(valid, days, 0).sum(0, dtype="f8") / np.maximum(1, valid.sum(0))


def evaluate(d, joint, obs):
    year = obs.loc[f"{ORIGIN_YEAR}"].count()
    for panel in GROUPS:
        part = d[d.panel == panel]
        columns = pd.Index(sorted(part.station.unique()), name="station")
        fields = {
            k: part.pivot(index="lead", columns="station", values=k)
            .loc[:, columns]
            .to_numpy()
            for k in METHODS
        }
        y = obs.reindex(index=DATES, columns=columns).to_numpy()
        labelled = year.reindex(columns).fillna(0).to_numpy() >= (
            60 if panel == "balloon" else 180
        )
        for key, (start, end) in ENDPOINTS.items():
            sl = slice(start - 1, end)
            valid = np.isfinite(y[sl])
            truth = average(y[sl], valid)
            entry = joint.xs(
                (panel, "D1-7" if key == "week1" else key), level=["panel", "endpoint"]
            ).loc[columns]
            for mode, hist in (
                ("annual", labelled),
                ("available", np.ones(len(columns), dtype=bool)),
            ):
                mask = hist & (valid.sum(0) >= (end - start + 1) * 0.8)
                complete = hist & valid.all(0)
                for method, x in fields.items():
                    mu = average(x[sl], valid)
                    np.testing.assert_allclose(
                        mu[complete],
                        entry[method].to_numpy()[complete],
                        atol=2e-8,
                        rtol=0.0,
                    )
                    delta = mu[mask] - truth[mask]
                    row = dict(
                        panel=panel,
                        mode=mode,
                        endpoint=key,
                        method=method,
                        planned=len(columns),
                        sites=mask.sum(),
                        complete=complete.sum(),
                        rmse=np.nan,
                        bias=np.nan,
                        mae=np.nan,
                    )
                    if len(delta):
                        row.update(
                            rmse=np.sqrt((delta**2).mean()),
                            mae=np.abs(delta).mean(),
                            bias=delta.mean(),
                        )
                    for law in {"split": ["split"], "season": ["fresh", "age"]}.get(
                        method, []
                    ):
                        for level in (50, 90):
                            lo, hi = [
                                entry[f"{law}_{p}{level}"].to_numpy()[complete]
                                for p in ("lo", "hi")
                            ]
                            if len(lo) and np.isfinite(lo).all():
                                assert np.isfinite(hi).all() and np.all(lo <= hi)
                                z = truth[complete]
                                width = hi - lo
                                score = width + 2 / (1 - level / 100) * (
                                    np.maximum(lo - z, 0) + np.maximum(z - hi, 0)
                                )
                                row[f"{law}_cover{level}"] = (
                                    (z >= lo) & (z <= hi)
                                ).mean()
                                row[f"{law}_width{level}"] = width.mean()
                                row[f"{law}_is{level}"] = score.mean()
                    yield row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["audit", "fetch-and-score", "local-score"])
    p.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=3)
    p.add_argument("--snapshot", type=Path)
    args = p.parse_args()
    d, interval = issued()
    if args.step == "audit":
        print(
            "Intact prospective records",
            len(d),
            len(interval),
            "valid through",
            LAST_VALID,
        )
        return
    check_date()
    if args.step == "fetch-and-score":
        path = ROOT / "verification" / stamp().strftime("%Y%m%dT%H%M%SZ")
        path.mkdir(exist_ok=False, parents=True)
        y = get_data(d, path / "archives", args.workers)
    else:
        if args.snapshot is None:
            p.error(
                "Supply --snapshot with a previously collected verification directory"
            )
        path = args.snapshot
        y = pd.read_csv(path / "observed.csv", index_col="date", parse_dates=["date"])
    assert y.index.is_unique and set(y.columns) == set(d.station)
    for group in GROUPS:
        sites = d.loc[d.panel == group, "station"].unique()
        if y.loc[LAST_VALID, sites].notna().sum() == 0:
            raise RuntimeError(
                group + " verification pending: final date currently unobserved"
            )
    out = pd.DataFrame(evaluate(d, interval, y))
    file = path / "scores.csv"
    raw = out.to_csv(index=False, float_format="%.8f", lineterminator="\n").encode()
    if file.exists() and file.read_bytes() != raw:
        raise RuntimeError("Existing scores differ. Preserve both input snapshots.")
    if not file.exists():
        file.write_bytes(raw)
        dump(
            {
                q.name: sha(q)
                for q in [
                    MANIFEST,
                    HERE / "age_issue.json",
                    HERE / "verification_plan.json",
                    Path(__file__),
                    path / "observed.csv",
                    path / "archives.csv",
                    path / "qc.csv",
                    file,
                ]
            },
            path / "receipt.json",
        )
    print(path, sha(file), flush=True)


if __name__ == "__main__":
    main()
