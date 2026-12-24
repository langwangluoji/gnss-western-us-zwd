"""Role-separated conversion, preserving previous western and Japanese inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
import json
import numpy as np
import pandas as pd

from pacific_frame import (
    HERE,
    RAW,
    NEW,
    REGIONS,
    STOP,
    FIRST,
    PERIOD,
    timeidx,
    sites,
    sha,
    dump,
    durable,
    origins,
)
from pacific_fetch import bind, zipfile
from daily import RECENT, T0
from products import xyz, ngl_one, DIAGNOSTICS
from bank import readgeo
from observations import references as original


def guard(role):
    if role == "reference":
        return
    if role != "target":
        raise ValueError(role)
    from pacific_lock import released

    return released()


def stations(region, role):
    if region == "remote":
        if role != "reference":
            raise ValueError(role)
        return sites("remote")
    assert (
        region in REGIONS
        and role in ("target", "reference")
        and (role == "target" or region in NEW)
    )
    p = HERE / "static.csv"
    assert sha(p) == json.loads((HERE / "terrain.json").read_bytes())["output"]
    f = pd.read_csv(p, dtype={"station": str}, float_precision="round_trip")
    q = f[(f.region == region) & (f.role == role)].copy().reset_index(drop=True)
    assert q.station.tolist() == sites(region, role).station.tolist()
    q["physical_group"] = ["p_" + i for i in q.station]
    return readgeo(q, "external")


def pocket(region, role):
    return RAW / "series" / (region + "_" + role + ".npz")


def limits(role):
    return (
        (timeidx(f"{FIRST}-01-01"), timeidx("2026-01-01"))
        if role == "reference"
        else (timeidx("2017-01-01"), timeidx(STOP))
    )


def archive(reg, role, workers, ledger):
    guard(role)
    group = reg + "_" + role
    keys = [k for k in ledger if k[0] == group]
    assert keys
    p = pocket(reg, role)
    p.parent.mkdir(exist_ok=True, parents=True)
    receipt = p.with_suffix(".json")
    log = p.with_suffix(".csv")
    lo, hi = limits(role)
    if receipt.exists():
        meta = json.loads(receipt.read_bytes())
        assert meta["series"] == sha(p) and meta["qc"] == sha(log)
        df = pd.read_csv(log, dtype=str, keep_default_na=False)
        assert [
            (f.role, f.station, int(f.year), f.sha256) for f in df.itertuples()
        ] == [(*key, ledger[key]["sha256"]) for key in keys]
        print("verified", group, flush=True)
        return meta
    s = stations(reg, role)
    coords = {r.station: xyz(r.lat, r.lon, r.height) for r in s.itertuples()}
    index = {k: i for i, k in enumerate(s.station)}
    jobs = [
        (
            *k,
            coords[k[1]],
            zipfile(k) if ledger[k]["status"] == "200" else None,
            ledger[k]["sha256"],
        )
        for k in keys
    ]
    z = np.full((hi - lo, len(s)), np.nan, "f4")
    h = (
        np.full((*z.shape, len(RECENT)), np.nan, "f4")
        if role == "reference" and reg != "remote"
        else None
    )
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for j, (values, _, r, tail, _, _) in enumerate(
            pool.map(ngl_one, jobs, chunksize=3)
        ):
            key = keys[j]
            _, site, yr = key
            assert (r["role"], r["station"], r["year"], r["sha256"]) == (
                *key,
                ledger[key]["sha256"],
            )
            a = timeidx(f"{yr}-01-01") - lo
            b = min(timeidx(f"{yr + 1}-01-01"), hi) - lo
            assert 0 <= a < b <= hi - lo and len(values) >= b - a
            z[a:b, index[site]] = values[: b - a]
            if h is not None:
                h[a:b, index[site]] = tail[: b - a]
            r["used_days"] = int(np.isfinite(values[: b - a]).sum())
            rows.append(r)
            if not j % 150 or j + 1 == len(jobs):
                print(group, j + 1, len(jobs), flush=True)
    df = pd.DataFrame(rows)
    assert np.isfinite(z).sum() == df.used_days.sum()
    df.to_csv(log, index=False, lineterminator="\n")
    entry = dict(names=s.station.values.astype(str), z=z, start=lo)
    if h is not None:
        entry["recent"] = h
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **entry)
    os.replace(tmp, p)
    stats = dict(
        role=role,
        region=reg,
        first=lo,
        stop=hi,
        archives=int(df.archive.sum()),
        days=int(np.isfinite(z).sum()),
        shape=list(z.shape),
        series=sha(p),
        qc=sha(log),
    )
    dump(stats, receipt)
    return stats


def convert(role, workers):
    guard(role)
    rec = bind(role, False)
    groups = (*NEW, "remote") if role == "reference" else REGIONS
    results = {}
    tables = []
    for k in groups:
        results[k] = archive(k, role, workers, rec)
        a = pd.read_csv(pocket(k, role).with_suffix(".csv"), dtype={"station": str})
        tables.append(
            a.groupby(["role", "year"])[["archive", *DIAGNOSTICS, "used_days"]]
            .sum()
            .reset_index()
        )
    path = HERE / (role + "_inputs.json")
    if path.exists():
        assert results == json.loads(path.read_bytes())
    else:
        dump(results, path)
    durable(
        HERE / (role + "_qc.csv"),
        pd.concat(tables, ignore_index=True)
        .to_csv(index=False, lineterminator="\n")
        .encode(),
    )


@lru_cache(maxsize=10)
def read(reg, role):
    guard(role)
    a = pocket(reg, role)
    meta = json.loads((HERE / (role + "_inputs.json")).read_bytes())[reg]
    assert meta["series"] == sha(a) and meta["role"] == role
    with np.load(a, allow_pickle=False) as f:
        data = dict(f)
    assert np.array_equal(data["names"], stations(reg, role).station)
    low, high = limits(role)
    assert int(data["start"]) == low and len(data["z"]) == high - low
    for v in data.values():
        v.setflags(write=False)
    return data


def regional(reg, end):
    assert reg in REGIONS and 0 < end <= timeidx("2026-01-01")
    if reg in NEW:
        r = stations(reg, "reference")
        u = read(reg, "reference")
        z, h = u["z"][:end], u["recent"][:end]
    else:
        r, z, h = original(reg, (T0 + pd.Timedelta(days=end)).strftime("%Y-%m-%d"))
    assert len(z) == end and not set(r.station) & set(sites(role="target").station)
    return r, z, h


def remote(end):
    assert 0 < end <= timeidx("2026-01-01")
    return stations("remote", "reference"), read("remote", "reference")["z"][:end]


def network(reg, y, index=None, ids=None):
    assert y in PERIOD
    days = origins(y)
    cut = int(days[0])
    if index is not None:
        assert 0 <= index < len(days)
        days = days[index : index + 1]
    r, z, h = regional(reg, int(days[-1]) + 1)
    q = stations(reg, "target")
    if ids is not None:
        q = q.iloc[ids].copy().reset_index(drop=True)
    assert not set(q.station) & set(r.station)
    return z, h, r, q, days, cut


def observations(reg, y):
    guard("target")
    assert reg in REGIONS and y in PERIOD
    f = read(reg, "target")
    o = origins(y)
    a = int(o[0]) - int(f["start"])
    b = int(o[-1]) + 91 - int(f["start"])
    assert 0 <= a < b <= len(f["z"])
    return f["z"][a:b].astype(float)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=("target", "reference"))
    p.add_argument("--workers", type=int, choices=range(1, 8), default=5)
    args = p.parse_args()
    convert(args.role, args.workers)
