"""Rate-limited public downloads. Never unpack new target archives here."""

import argparse
import csv
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from transfer_setup import ROOT, SEED, schedule
import acquire

NG = ROOT / "ngl"
LEDGER = NG / "archives.csv"


def ledger():
    if not LEDGER.exists():
        return {}
    with LEDGER.open() as g:
        return {(r["group"], r["station"], int(r["year"])): r for r in csv.DictReader(g)}


def zip_path(key):
    group, site, y = key
    return NG / group / f"{site}.{y}.trop.zip"


def download(workers):
    NG.mkdir(exist_ok=True, parents=True)
    acquire.NG = NG
    completed = ledger()
    keys = []
    for role in ["reference", "target"]:
        jobs = []
        for k in schedule(role):
            (NG / k[0]).mkdir(exist_ok=True)
            row = completed.get(k)
            if row is not None:
                if row["status"] == "404":
                    continue
                p = zip_path(k)
                if row["status"] == "200" and p.exists() and p.stat().st_size == int(row["bytes"]):
                    continue
            jobs.append(k)
        random.Random(SEED).shuffle(jobs)
        jobs.sort(key=lambda k: k[2] > 2016)
        keys.extend(jobs)
    print("pending", len(keys), "previous", len(completed), flush=True)
    first = not LEDGER.exists()
    t = time.monotonic()
    n = size = 0
    with LEDGER.open("a", newline="") as g, ThreadPoolExecutor(workers) as pool:
        writer = csv.writer(g)
        if first:
            writer.writerow("group station year status bytes sha256".split())
        jobs = [pool.submit(acquire.task, k) for k in keys]
        for i, task in enumerate(as_completed(jobs), 1):
            r = task.result()
            writer.writerow(r)
            g.flush()
            n += r[3] == 200
            size += r[4]
            if i <= 4 or i % 25 == 0 or i == len(keys):
                print(i, n, round(size / 1e6, 2), round(time.monotonic() - t, 1),
                      r[:4], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3, choices=[1, 2, 3])
    download(p.parse_args().workers)
