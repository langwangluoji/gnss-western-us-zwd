"""Rate-limited byte retrieval into a dedicated archive. No target values are opened."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import random
import shutil
import time

from archive_design import RAW, SEED, jobs
import acquire

INDEX = RAW / "inventory.csv"
PHASES = ("before", "issues", "targets")


def location(key):
    group, station, year = key
    return RAW / group / f"{station}.{year}.trop.zip"


def ledger():
    if not INDEX.is_file():
        return {}
    with INDEX.open("r", newline="", encoding="utf-8") as f:
        return {
            (v["group"], v["station"], int(v["year"])): v
            for v in csv.DictReader(f)
            if v["sha256"] is not None
        }


def download(phases, workers):
    RAW.mkdir(exist_ok=True, parents=True)
    acquire.NG = RAW
    prev = ledger()
    queue = []
    for i, k in enumerate(PHASES):
        if k not in phases:
            continue
        todo = []
        for slot in jobs(k):
            path = location(slot)
            path.parent.mkdir(exist_ok=True)
            if slot in prev:
                row = prev[slot]
                if row["status"] == "404":
                    assert not path.exists()
                    continue
                if (
                    row["status"] == "200"
                    and path.is_file()
                    and path.stat().st_size == int(row["bytes"])
                ):
                    continue
            todo.append(slot)
        random.Random(SEED + i).shuffle(todo)
        todo.sort(key=lambda x: x[0])
        queue.extend(todo)
        print(k, len(todo), flush=True)
    if not queue:
        return
    assert len(queue) == len(set(queue))
    if shutil.disk_usage(RAW).free < (5e9 + len(queue) * 3200000):
        raise RuntimeError(
            "Insufficient archive space. Set NGL_CALENDAR_CACHE on a larger local volume."
        )
    t = time.monotonic()
    count = size = missing = 0
    header = not INDEX.exists()
    with (
        INDEX.open("a", newline="", encoding="utf8") as f,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        out = csv.writer(f)
        if header:
            out.writerow("group station year status bytes sha256".split())
        # Bound submitted work so a throttled host can be left to recover.
        for i in range(0, len(queue), 100):
            batch = [pool.submit(acquire.task, k) for k in queue[i : i + 100]]
            errors = 0
            for j, done in enumerate(as_completed(batch), i + 1):
                row = done.result()
                out.writerow(row)
                f.flush()
                count += int(row[3] == 200)
                missing += int(row[3] == 404)
                errors += int(row[3] not in (200, 404))
                size += row[4]
                if j < 5 or j % 25 == 0 or j == len(queue):
                    print(
                        j,
                        count,
                        missing,
                        round(size * 1.0e-6, 2),
                        round(time.monotonic() - t, 2),
                        row[:4],
                        flush=True,
                    )
            if errors >= 10:
                raise RuntimeError(
                    "Multiple retrieval errors. Inspect archive service status."
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phases", nargs="+", choices=PHASES, default=PHASES)
    p.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    args = p.parse_args()
    download(args.phases, args.workers)
