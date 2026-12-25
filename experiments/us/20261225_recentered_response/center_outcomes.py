"""Decode only after public methods and forecasts have been verified."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np

from center_frame import (
    U,
    H,
    STORE,
    PERIOD,
    REGIONS,
    HOLD,
    TARGETS,
    load,
    write,
    read,
    table,
    digest,
    query,
    origins,
)
from center_bytes import bind, path
from products import xyz, ngl_one

DEST = STORE / "outcomes"
QC = U / "outcome_qc.csv"


def key(r, y):
    return DEST / (r + "_" + str(y) + ".npz")


def guard():
    from center_lock import released

    return released()


def extract(workers):
    revision = guard()
    if TARGETS.exists():
        for y in PERIOD:
            for r in REGIONS:
                observed(r, y)
        print("Checked", revision)
        return
    found = bind()
    DEST.mkdir(exist_ok=True, parents=True)
    ledger = dict(
        revision=revision,
        source=digest(HOLD),
        script=digest(U / "center_outcomes.py"),
        parser=digest(H / "products.py"),
        files={},
    )
    qc = []
    with ProcessPoolExecutor(workers) as pool:
        for r in REGIONS:
            q = query(r)
            for y in PERIOD:
                n = len(origins(y)) + 90
                jobs = []
                for s in q.itertuples():
                    t = (r, s.station, y)
                    row = found[t]
                    p = path(t) if row["status"] == "200" else None
                    jobs.append((*t, xyz(s.lat, s.lon, s.height), p, row["sha256"]))
                z = []
                for j, (v, count, log, _, _, _) in enumerate(
                    pool.map(ngl_one, jobs, chunksize=3)
                ):
                    assert log["station"] == q.station.iloc[j]
                    assert log["bad_format"] == 0 and np.array_equal(
                        np.isfinite(v), count >= 18
                    )
                    z.append(v[:n])
                    qc.append(
                        dict(
                            region=r,
                            year=y,
                            station=log["station"],
                            days=int(np.isfinite(v[:n]).sum()),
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
                a = np.stack(z, axis=1)
                dest = key(r, y)
                temp = dest.with_suffix(".part.npz")
                np.savez(temp, z=a, stations=q.station.to_numpy("U4"))
                if dest.exists():
                    assert digest(dest) == digest(temp)
                else:
                    temp.replace(dest)
                ledger["files"][dest.name] = dict(
                    hash=digest(dest),
                    days=n,
                    sites=len(q),
                    valid=int(np.isfinite(a).sum()),
                )
                print(
                    r,
                    y,
                    int(np.isfinite(a).sum()),
                    int((np.isfinite(a).sum(0) >= 180).sum()),
                    flush=True,
                )
    v = pd.DataFrame(qc)
    assert len(v) == len(found) and not v.duplicated(["station", "year"]).any()
    ledger["qc"] = table(QC, v)
    print(write(TARGETS, ledger))


def observed(reg, y):
    revision = guard()
    v = load(TARGETS)
    assert (
        v["source"] == digest(HOLD)
        and v["revision"] == revision
        and v["qc"] == digest(QC)
    )
    assert v["script"] == digest(U / "center_outcomes.py") and v["parser"] == digest(
        H / "products.py"
    )
    p = key(reg, y)
    assert v["files"][p.name]["hash"] == digest(p)
    with np.load(p) as f:
        assert np.array_equal(f["stations"], query(reg).station)
        z = f["z"].astype("f8")
    assert z.shape == (len(origins(y)) + 90, len(query(reg)))
    return z


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    extract(parser.parse_args().workers)
