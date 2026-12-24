"""Separately cached reference history, issue stream, and embargoed evaluation series."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from retrieve import ledger, zip_path
from transfer_setup import (
    BASE,
    FIRST,
    HERE,
    LAYOUTS,
    PRIOR,
    REGIONS,
    ROOT,
    YEARS,
    dump,
    fixed,
    schedule,
    sha,
    stations,
)
from bank import readgeo
from daily import RECENT, timeidx
from products import DIAGNOSTICS, destinations, ngl_one, xyz

CACHE = ROOT / "series"
PHASES = ("history", "stream", "target")


def frame(reg, role):
    assert reg in REGIONS and role in ("reference", "target", "sonde")
    if role == "reference" and reg == "west":
        return readgeo(
            stations("train").iloc[LAYOUTS[FIRST]].reset_index(drop=True), "train"
        )
    if role == "sonde":
        assert reg != "west"
        u = pd.read_csv(HERE / "sonde_geometry.csv")
    else:
        path = HERE / "geometry.csv"
        assert sha(path) == json.loads((HERE / "geography.json").read_bytes())["output"]
        u = pd.read_csv(path, float_precision="round_trip")
        u = u[u.role == role].copy()
    u = u[u.region == reg].reset_index(drop=True)
    assert len(u) > 0 and u.station.is_unique
    if role != "sonde":
        assert u.station.tolist() == fixed(reg, role).station.tolist()
    # Unique keys for newly registered points. West uses its older integer groups.
    u["physical_group"] = [f"new_{s}" for s in u.station]
    return readgeo(u, "external")


def yearrange(reg, phase):
    assert reg in REGIONS and phase in PHASES
    if phase == "history":
        return tuple(range(PRIOR[reg], YEARS[0]))
    return YEARS


def keys(phase):
    role = "target" if phase == "target" else "reference"
    return [k for k in schedule(role) if k[2] in yearrange(k[0].split("_")[0], phase)]


def cache(reg, phase):
    assert phase in PHASES and reg in REGIONS
    return CACHE / f"{reg}_{phase}.npz"


def confirm(phase):
    if phase == "target":
        from embargo import require_release

        require_release()


def build(reg, phase, manifest, workers=4):
    confirm(phase)
    fname = cache(reg, phase)
    log = fname.with_suffix(".csv")
    identity = fname.with_suffix(".json")
    role = "target" if phase == "target" else "reference"
    if identity.exists():
        data = json.loads(identity.read_bytes())
        assert sha(fname) == data["series"] and sha(log) == data["log"]
        print("verified", reg, phase, flush=True)
        return
    f = frame(reg, role)
    yrs = yearrange(reg, phase)
    start = timeidx(f"{min(yrs)}-01-01")
    end = timeidx(f"{max(yrs) + 1}-01-01")
    z = np.full((end - start, len(f)), np.nan, dtype="f4")
    h = (
        np.full((*z.shape, len(RECENT)), np.nan, dtype="f4")
        if role == "reference"
        else None
    )
    jobs = []
    for y in yrs:
        for s in f.itertuples():
            key = (f"{reg}_{role}", s.station, y)
            row = manifest[key]
            path = zip_path(key) if row["status"] == "200" else None
            point = xyz(s.lat, s.lon, s.height)
            jobs.append((key[0], s.station, y, point, path, row["sha256"]))
    records = []
    with ProcessPoolExecutor(max_workers=workers) as exe:
        for i, (d, _, row, tail, _, _) in enumerate(
            exe.map(ngl_one, jobs, chunksize=3)
        ):
            j = i % len(f)
            a = timeidx(f"{row['year']}-01-01") - start
            assert (
                row["station"] == f.station.iloc[j] and yrs[i // len(f)] == row["year"]
            )
            z[a : a + len(d), j] = d
            if h is not None:
                h[a : a + len(d), j] = tail
            records.append(row)
            if j == len(f) - 1:
                print(
                    phase,
                    reg,
                    row["year"],
                    int(np.isfinite(z[a : a + len(d)]).sum()),
                    flush=True,
                )
    d = pd.DataFrame(records)
    arg = dict(z=z, start=start, names=f.station.values.astype(str))
    if h is not None:
        arg["recent"] = h
    tmp = fname.with_suffix(".tmp.npz")
    np.savez(tmp, **arg)
    assert np.isfinite(z).sum() == d.available.sum()
    os.replace(tmp, fname)
    d.to_csv(log, index=False)
    dump(
        dict(
            series=sha(fname),
            log=sha(log),
            archives=int(d.archive.sum()),
            days=int(d.available.sum()),
            start=start,
            end=end,
        ),
        identity,
    )


def materialize(phase, workers):
    confirm(phase)
    CACHE.mkdir(exist_ok=True, parents=True)
    manifest = ledger()
    present = keys(phase)
    missing = [
        k
        for k in present
        if k not in manifest or manifest[k]["status"] not in ("200", "404")
    ]
    if missing:
        raise RuntimeError(
            f"Download incomplete: {len(missing)} unresolved. First: {missing[:1]}"
        )
    # Pre-flight check against the archived register. No silent replacement of a frame.
    path = HERE / f"{phase}_sources.csv"
    rows = pd.DataFrame([manifest[k] for k in present])
    raw = rows.to_csv(index=False, lineterminator="\n")
    if path.exists() and path.read_text() != raw:
        raise RuntimeError("Changed source table")
    if not path.exists():
        path.write_bytes(raw.encode())
    receipt = {}
    qc = []
    for reg in REGIONS if phase == "target" else REGIONS[1:]:
        build(reg, phase, manifest, workers)
        name = cache(reg, phase)
        receipt[reg] = json.loads(name.with_suffix(".json").read_bytes())
        d = pd.read_csv(name.with_suffix(".csv"))
        d = d.groupby(["role", "year"])[["archive", *DIAGNOSTICS]].sum().reset_index()
        qc.append(d)
    pd.concat(qc).to_csv(HERE / f"{phase}_qc.csv", index=False)
    dump(receipt, HERE / f"{phase}_inputs.json")


@lru_cache(maxsize=10)
def verified_reference(reg, phase):
    assert phase in ("history", "stream")
    if reg == "west":
        tag = {"history": "prior", "stream": "references"}[phase]
        dest = destinations(tag)[0]
        ref = pd.read_csv(BASE / "digests_references.csv").set_index("tag")
        expected = ref.loc[tag, "archive"]
    else:
        dest = cache(reg, phase)
        expected = json.loads((HERE / f"{phase}_inputs.json").read_bytes())[reg][
            "series"
        ]
    assert sha(dest) == expected
    return dest


def references(reg, last_date):
    """Return a hard prefix, exclusive of last_date. No path to evaluated station data."""
    assert reg in REGIONS
    stop = timeidx(last_date)
    assert 0 < stop <= timeidx("2026-01-01")
    sites = frame(reg, "reference")
    z = np.full((stop, len(sites)), np.nan, dtype="f4")
    tail = np.full((*z.shape, len(RECENT)), np.nan, dtype="f4")
    for part in ("history", "stream"):
        if part == "stream" and stop <= timeidx("2017-01-01"):
            break
        with np.load(verified_reference(reg, part)) as d:
            start = int(d["start"])
            if start >= stop:
                continue
            ix = pd.Index(d["names"]).get_indexer(sites.station)
            assert (ix >= 0).all()
            end = min(start + len(d["z"]), stop)
            z[start:end] = d["z"][: end - start, ix]
            tail[start:end] = d["recent"][: end - start, ix]
    assert set(sites.station).isdisjoint(fixed(reg, "target").station)
    return sites, z, tail


def training_refs(reg):
    return references(reg, "2017-01-01")


def truth(reg, yr):
    confirm("target")
    assert yr in YEARS
    sites = frame(reg, "target")
    dest = cache(reg, "target")
    assert (
        sha(dest)
        == json.loads((HERE / "target_inputs.json").read_bytes())[reg]["series"]
    )
    with np.load(dest) as d:
        assert np.array_equal(d["names"], sites.station.values)
        k = timeidx(f"{yr}-01-01") - int(d["start"])
        end = timeidx(f"{yr + 1}-01-01") - int(d["start"])
        assert k >= 0
        return d["z"][k:end].astype("f8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phases", choices=PHASES, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    for stage in args.phases:
        materialize(stage, args.workers)
