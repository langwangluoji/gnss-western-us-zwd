"""Join new nominal time series to fixed reference histories; keep targets separate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from bytes_only import bind, path
from daily import RECENT
from products import ngl_one, xyz
from stable_design import (
    CUT,
    END,
    ORIG,
    REGIONS,
    STORE,
    YEAR,
    F,
    H,
    destinations,
    digest,
    frame,
    load,
    read,
    references,
    table,
    write,
)


def guard(phase):
    assert phase in ("reference", "target")
    if phase == "target":
        from spatial_release import released

        return released()


def directory(phase):
    guard(phase)
    return STORE / ("reference_series" if phase == "reference" else "outcomes")


def filename(phase, reg):
    return directory(phase) / (reg + ".npz")


def describe(phase):
    return F / (phase + "_inputs.json")


def check_ref():
    key = (
        read(H / "digests_references.csv")
        .set_index("tag")
        .loc["references26", "archive"]
    )
    p = destinations("references26")[0]
    assert digest(p) == key
    return p


def reduce_phase(phase, workers):
    guard(phase)
    if describe(phase).exists():
        for reg in REGIONS:
            read_part(phase, reg)
        print("validated", phase, flush=True)
        return
    allowed = bind(phase)
    directory(phase).mkdir(parents=True, exist_ok=True)
    n = len(ORIG) if phase == "reference" else END - CUT
    meta = dict(
        source=digest(F / (phase + "_sources.csv")),
        code=digest(F / "recent_series.py"),
        product=digest(H / "products.py"),
        cut=CUT,
        stop=CUT + n,
    )
    qc = []
    for reg in REGIONS:
        f = frame(reg, phase)
        cols = dict(stations=f.station.to_numpy("U4"))
        out = filename(phase, reg)
        if reg == "west" and phase == "reference":
            p = check_ref()
            with np.load(p) as u:
                assert int(u["start"]) == CUT
                take = pd.Index(u["names"]).get_indexer(f.station)
                assert (take >= 0).all()
                cols["z"] = u["z"][:n, take]
                cols["h"] = u["recent"][:n, take]
            meta["western_source"] = digest(p)
        else:
            tasks = []
            for s in f.itertuples():
                key = (f"{reg}_{phase}", s.station, YEAR)
                rec = allowed[key]
                ok = rec["status"] == "200"
                tasks.append(
                    (
                        *key,
                        xyz(s.lat, s.lon, s.height),
                        path(key) if ok else None,
                        rec["sha256"] if ok else "",
                    )
                )
            obs = []
            sub = []
            with ProcessPoolExecutor(workers) as pool:
                for day, nh, log, tail, _, _ in pool.map(ngl_one, tasks, chunksize=3):
                    assert not log["bad_format"]
                    assert np.array_equal(np.isfinite(day), nh >= 18)
                    obs.append(day[:n])
                    if phase == "reference":
                        sub.append(tail[:n])
                    qc.append(
                        dict(
                            region=reg,
                            station=log["station"],
                            year=YEAR,
                            available_days=int(np.isfinite(day[:n]).sum()),
                            **{
                                k: log[k]
                                for k in (
                                    "archive",
                                    "present",
                                    "bad_coord",
                                    "bad_format",
                                    "valid_hours",
                                    "negative",
                                    "high",
                                    "duplicate_epochs",
                                )
                            },
                        )
                    )
            cols["z"] = np.stack(obs, axis=1)
            if phase == "reference":
                cols["h"] = np.stack(sub, axis=1)
        assert cols["z"].shape == (n, len(f))
        if phase == "reference":
            assert cols["h"].shape == (n, len(f), len(RECENT))
        assert not out.exists()
        np.savez(out, **cols)
        meta[reg] = dict(
            file=digest(out),
            nominal=len(f),
            days=n,
            valid=int(np.isfinite(cols["z"]).sum()),
        )
        print(phase, reg, meta[reg], flush=True)
    meta["qc"] = table(F / (phase + "_qc.csv"), pd.DataFrame(qc))
    write(describe(phase), meta)


@lru_cache(maxsize=6)
def read_part(phase, reg):
    guard(phase)
    p = filename(phase, reg)
    m = load(describe(phase))
    assert digest(p) == m[reg]["file"] and m["source"] == digest(
        F / (phase + "_sources.csv")
    )
    assert m["code"] == digest(F / "recent_series.py") and m["product"] == digest(
        H / "products.py"
    )
    with np.load(p) as d:
        data = dict(d)
    assert np.array_equal(data["stations"], frame(reg, phase).station)
    for v in data.values():
        v.flags.writeable = False
    return data


def stream(reg, stop):
    assert CUT < stop <= ORIG[-1] + 1
    r, z, h = references(reg, "2026-01-01")
    b = read_part("reference", reg)
    z = np.concatenate([z, b["z"][: stop - CUT]])
    h = np.concatenate([h, b["h"][: stop - CUT]])
    assert len(h) == len(z) == stop
    return r, z, h


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("reference", "target"))
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    a = ap.parse_args()
    reduce_phase(a.phase, a.workers)
