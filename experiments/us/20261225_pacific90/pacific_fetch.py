"""Download only public NGL IGS20 ZIP bytes. No time series are parsed here."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
import shutil
import time
import pandas as pd
from pacific_frame import SEED, RAW, HERE, sha, jobs, durable
import acquire

PHASES = ("reference", "target")
LOCAL = RAW / "inventory.csv"


def zipfile(key):
    group, station, year = key
    return RAW / group / f"{station}.{year}.trop.zip"


def ledger():
    if not LOCAL.is_file():
        return {}
    with LOCAL.open(encoding="utf-8", newline="") as fp:
        return {
            (r["group"], r["station"], int(r["year"])): r
            for r in csv.DictReader(fp)
            if r.get("sha256") is not None
        }


def ready(row, path):
    return bool(
        row
        and (
            (row["status"] == "404" and not path.exists())
            or (
                row["status"] == "200"
                and path.is_file()
                and path.stat().st_size == int(row["bytes"])
                and len(row["sha256"]) == 64
            )
        )
    )


def bind(phase, check=True):
    assert phase in PHASES
    cur = ledger()
    selected = {}
    for key in jobs(phase):
        z = zipfile(key)
        row = cur.get(key)
        if not ready(row, z):
            raise RuntimeError(f"Check retrieval status for {key}")
        if check and row["status"] == "200":
            assert sha(z) == row["sha256"]
        selected[key] = row
    out = HERE / f"{phase}_sources.csv"
    durable(
        out,
        pd.DataFrame(selected.values())
        .to_csv(index=False, lineterminator="\n")
        .encode(),
    )
    print("Bound ZIP inventory", phase, len(selected), sha(out), flush=True)
    return selected


def download(phases, workers):
    RAW.mkdir(parents=True, exist_ok=True)
    acquire.NG = RAW
    seen = ledger()
    todo = []
    for phase in phases:
        batch = []
        for key in jobs(phase):
            path = zipfile(key)
            path.parent.mkdir(exist_ok=True, parents=True)
            if not ready(seen.get(key), path):
                batch.append(key)
        random.Random(SEED + PHASES.index(phase)).shuffle(batch)
        # Regional references are prepared only after the remote records are present.
        batch.sort(key=lambda v: (v[0] != "remote_reference", v[0]))
        print(phase, len(batch), flush=True)
        todo.extend(batch)
    if not todo:
        return
    assert len(set(todo)) == len(todo)
    if shutil.disk_usage(RAW).free < 7.0e9 + len(todo) * 3.2e6:
        raise RuntimeError("Insufficient storage.")
    start = time.monotonic()
    new = not LOCAL.exists()
    success = missing = amount = 0
    with (
        LOCAL.open("a", newline="", encoding="utf-8") as out,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        save = csv.writer(out)
        if new:
            save.writerow(["group", "station", "year", "status", "bytes", "sha256"])
        for i in range(0, len(todo), 90):
            chunk = [pool.submit(acquire.task, k) for k in todo[i : i + 90]]
            errors = 0
            for j, p in enumerate(as_completed(chunk), i + 1):
                row = p.result()
                save.writerow(row)
                out.flush()
                success += int(row[3] == 200)
                missing += int(row[3] == 404)
                errors += int(row[3] not in (200, 404))
                amount += row[4]
                if j < 4 or j % 25 == 0 or j == len(todo):
                    print(
                        j,
                        success,
                        missing,
                        round(amount / 1e6, 2),
                        round(time.monotonic() - start, 1),
                        row[:4],
                        flush=True,
                    )
            if errors >= 9:
                raise RuntimeError("Repeated failures. Check service status.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("download", "bind"))
    p.add_argument("--phases", nargs="+", default=PHASES, choices=PHASES)
    p.add_argument("--workers", type=int, default=3, choices=range(1, 4))
    a = p.parse_args()
    if a.mode == "download":
        download(a.phases, a.workers)
    else:
        for k in a.phases:
            bind(k)
