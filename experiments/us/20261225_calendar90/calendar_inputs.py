"""Three separate archives. The verification path additionally needs a public release."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from archive_design import (
    DOMAINS,
    EXTRA,
    FIRST,
    HERE,
    RAW,
    YEARS,
    dump,
    jobs,
    sha,
    sites,
)
from public_data import PHASES, ledger, location
from bank import readgeo
from daily import RECENT, timeidx
from products import DIAGNOSTICS, ngl_one, xyz

BUILT = RAW / "series"
LAST = "2026-12-01"
ALL = (*YEARS, EXTRA)
CUT = timeidx("2017-01-01")


def annual_stop(y):
    return timeidx(LAST if y == EXTRA else f"{y + 1}-01-01")


def hours_end(y):
    assert 2009 <= y <= EXTRA
    return np.arange(timeidx(f"{y}-01-01"), annual_stop(y) - 90)


def monthday(y):
    ix = hours_end(y)
    return pd.date_range(f"{y}-01-01", periods=len(ix)).strftime("%m-%d").to_numpy()


def geometry(reg, role):
    assert reg in DOMAINS and role in ("reference", "target")
    p = HERE / "static.csv"
    assert sha(p) == json.loads((HERE / "surface.json").read_bytes())["output"]
    u = pd.read_csv(p, dtype={"station": str}, float_precision="round_trip")
    u = u[(u.region == reg) & (u.role == role)].reset_index(drop=True)
    assert u.station.tolist() == sites(reg, role).station.tolist()
    u["physical_group"] = [f"c_{name}" for name in u.station]
    return readgeo(u, "external")


def roleof(phase):
    assert phase in PHASES
    return "target" if phase == "targets" else "reference"


def need_release(phase):
    if phase == "targets":
        from release_calendar import require_release

        require_release()


def register(phase, check=False):
    """Manifest binding. Can run before release. This function only reads opaque bytes."""
    slots = list(jobs(phase))
    current = ledger()
    rows = []
    for key in slots:
        row = current.get(key)
        if row is None or row["status"] not in ("200", "404"):
            raise RuntimeError(f"Missing download status for {key}")
        p = location(key)
        if row["status"] == "404":
            assert not p.exists()
        else:
            assert (
                p.is_file()
                and p.stat().st_size == int(row["bytes"])
                and len(row["sha256"]) == 64
            )
            if check:
                assert sha(p) == row["sha256"]
        rows.append(row)
    raw = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode()
    dest = HERE / (phase + "_sources.csv")
    if dest.exists():
        assert dest.read_bytes() == raw
    else:
        dest.write_bytes(raw)
    print("bound", phase, len(slots), sha(dest), flush=True)
    return {k: current[k] for k in slots}


def cache(reg, phase):
    assert reg in DOMAINS and phase in PHASES
    return BUILT / f"{reg}_{phase}.npz"


def make(reg, phase, workers, ls=None):
    need_release(phase)
    out = cache(reg, phase)
    log = out.with_suffix(".csv")
    receipt = out.with_suffix(".json")
    role = roleof(phase)
    group = reg + "_" + role
    ls = ledger() if ls is None else ls
    slots = [k for k in jobs(phase) if k[0] == group]
    assert all(ls[key]["status"] in ("200", "404") for key in slots)
    if receipt.exists():
        meta = json.loads(receipt.read_bytes())
        assert meta["series"] == sha(out) and meta["log"] == sha(log)
        logdf = pd.read_csv(log, dtype=str, keep_default_na=False)
        assert [
            (r.role, r.station, int(r.year), r.sha256) for r in logdf.itertuples()
        ] == [(*k, ls[k]["sha256"]) for k in slots]
        print("verified series", reg, phase, flush=True)
        return meta
    out.parent.mkdir(exist_ok=True, parents=True)
    f = geometry(reg, role)
    ids = {v.station: j for j, v in enumerate(f.itertuples())}
    pos = {v.station: xyz(v.lat, v.lon, v.height) for v in f.itertuples()}
    start = timeidx(f"{FIRST}-01-01") if phase == "before" else CUT
    stop = CUT if phase == "before" else timeidx(LAST)
    z = np.full((stop - start, len(f)), np.nan, "f4")
    h = np.full((*z.shape, len(RECENT)), np.nan, "f4") if role == "reference" else None
    tasks = [
        (
            *k,
            pos[k[1]],
            location(k) if ls[k]["status"] == "200" else None,
            ls[k]["sha256"],
        )
        for k in slots
    ]
    logrows = []
    with ProcessPoolExecutor(workers) as pool:
        for ix, (d, _, row, tail, _, _) in enumerate(
            pool.map(ngl_one, tasks, chunksize=2)
        ):
            _, name, yr = slots[ix]
            assert row["station"] == name and row["year"] == yr and row["role"] == group
            a = timeidx(f"{yr}-01-01") - start
            b = annual_stop(yr) - start
            assert 0 <= a < b <= len(z) and len(d) >= b - a
            # Exclude any later values before caching, forecasting or scoring.
            z[a:b, ids[name]] = d[: b - a]
            if h is not None:
                h[a:b, ids[name]] = tail[: b - a]
            row["available_in_period"] = int(np.isfinite(d[: b - a]).sum())
            logrows.append(row)
            if ix % 100 == 0 or ix == len(slots) - 1:
                print(reg, phase, ix + 1, len(slots), flush=True)
    df = pd.DataFrame(logrows)
    assert np.isfinite(z).sum() == df.available_in_period.sum()
    df.to_csv(log, index=False)
    args = dict(z=z, start=start, names=f.station.values.astype(str))
    if h is not None:
        args["recent"] = h
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **args)
    os.replace(tmp, out)
    meta = dict(
        series=sha(out),
        log=sha(log),
        start=start,
        stop=stop,
        archives=int(df.archive.sum()),
        available=int(np.isfinite(z).sum()),
        role=role,
    )
    dump(meta, receipt)
    return meta


def ingest(phase, workers):
    need_release(phase)
    records = register(phase)
    meta = {}
    checks = []
    for reg in DOMAINS:
        meta[reg] = make(reg, phase, workers, records)
        d = pd.read_csv(cache(reg, phase).with_suffix(".csv"))
        checks.append(
            d.groupby(["role", "year"])[
                ["archive", *DIAGNOSTICS, "available_in_period"]
            ]
            .sum()
            .reset_index()
        )
    out = HERE / (phase + "_inputs.json")
    if out.exists():
        assert json.loads(out.read_bytes()) == meta
    else:
        dump(meta, out)
    pd.concat(checks).to_csv(
        HERE / (phase + "_qc.csv"), index=False, lineterminator="\n"
    )
    print(
        "QC for full ZIP; available_in_period censors 2026 on 30 November.", flush=True
    )


@lru_cache(maxsize=12)
def stored(reg, phase):
    need_release(phase)
    p = cache(reg, phase)
    meta = json.loads((HERE / (phase + "_inputs.json")).read_bytes())[reg]
    assert sha(p) == meta["series"] and meta["role"] == roleof(phase)
    with np.load(p, allow_pickle=False) as f:
        values = dict(f)
    assert len(values["z"]) == meta["stop"] - meta["start"]
    assert int(values["start"]) == meta["start"]
    for a in values.values():
        a.setflags(write=False)
    return values


def references(reg, end):
    """Provide a prefix up to but excluding index end, with NaN before the first archive."""
    assert timeidx("2006-01-01") < end <= timeidx(LAST)
    r = geometry(reg, "reference")
    z = np.full((end, len(r)), np.nan, "f4")
    h = np.full((*z.shape, len(RECENT)), np.nan, "f4")
    for phase in ["before"] if end <= CUT else ["before", "issues"]:
        src = stored(reg, phase)
        assert np.array_equal(src["names"], r.station.values)
        a = int(src["start"])
        b = min(a + len(src["z"]), end)
        z[a:b] = src["z"][: b - a]
        h[a:b] = src["recent"][: b - a]
    assert set(r.station).isdisjoint(sites(reg, "target").station)
    return r, z, h


def labels(reg, y):
    need_release("targets")
    assert y in ALL
    info = stored(reg, "targets")
    assert np.array_equal(info["names"], geometry(reg, "target").station)
    a = timeidx(f"{y}-01-01") - int(info["start"])
    b = annual_stop(y) - int(info["start"])
    assert a >= 0 and b <= len(info["z"])
    return info["z"][a:b].astype(float)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=PHASES)
    p.add_argument("--region", choices=DOMAINS)
    p.add_argument("--bind-only", action="store_true")
    p.add_argument("--workers", default=5, type=int, choices=range(1, 9))
    args = p.parse_args()
    if args.bind_only:
        register(args.phase, check=True)
    elif args.region:
        make(args.region, args.phase, args.workers)
    else:
        ingest(args.phase, args.workers)
