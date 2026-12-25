"""Fetch and authenticate compressed units without reading station observations."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import numpy as np
import pandas as pd
from center_frame import (
    U,
    STORE,
    INFO,
    REGIONS,
    PERIOD,
    SEED,
    SEALED,
    HOLD,
    unseen,
    sites,
    table,
    digest,
    load,
)
import acquire

LOG = STORE / "archives.csv"


def schedule():
    return [(x.region, x.station, y) for x in sites().itertuples() for y in PERIOD]


def path(key):
    r, s, y = key
    return STORE / r / f"{s}.{y}.trop.zip"


def ledger():
    if not LOG.exists():
        return {}
    with LOG.open(encoding="utf-8", newline="") as f:
        return {
            (v["region"], v["station"], int(v["year"])): v
            for v in csv.DictReader(f)
            if v.get("sha256") is not None
        }


def valid(row, key, strict):
    if row is None:
        return False
    p = path(key)
    if row["status"] == "404":
        return not p.exists()
    return (
        row["status"] == "200"
        and p.exists()
        and p.stat().st_size == int(row["bytes"])
        and (not strict or row["sha256"] == digest(p))
    )


def bind():
    d = ledger()
    out = {}
    for key in schedule():
        if not valid(d.get(key), key, True):
            raise ValueError(f"Missing or inconsistent metadata for {key}")
        out[key] = d[key]
    assert len(out) == len(schedule()) == load(INFO)["count"] * len(PERIOD)
    v = pd.DataFrame(out.values())
    print("bound", table(HOLD, v))
    print(v.groupby(["region", "status"]).size().to_dict())
    return out


def download(workers):
    unseen()
    assert not SEALED.exists()
    acquire.NG = STORE
    for r in REGIONS:
        (STORE / r).mkdir(parents=True, exist_ok=True)
    d = ledger()
    todo = [k for k in schedule() if not valid(d.get(k), k, False)]
    np.random.default_rng(SEED).shuffle(todo)
    initial = not LOG.exists()
    print("pending", len(todo), flush=True)
    with (
        LOG.open("a", encoding="utf-8", newline="") as f,
        ThreadPoolExecutor(workers) as pool,
    ):
        w = csv.writer(f)
        if initial:
            w.writerow("region station year status bytes sha256".split())
        jobs = [pool.submit(acquire.task, k) for k in todo]
        for i, p in enumerate(as_completed(jobs), 1):
            a = p.result()
            w.writerow(a)
            f.flush()
            if i % 25 == 0 or i == len(jobs) or a[3] not in (200, 404):
                print(i, a[:4], flush=True)
    bind()


if __name__ == "__main__":
    op = argparse.ArgumentParser()
    op.add_argument("step", choices=["download", "bind"])
    op.add_argument("--workers", type=int, choices=[1, 2, 3], default=2)
    a = op.parse_args()
    download(a.workers) if a.step == "download" else bind()
