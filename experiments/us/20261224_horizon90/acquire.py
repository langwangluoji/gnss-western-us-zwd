"""Cache public NGL yearly archives. No labels are extracted here."""

import argparse
import csv
import json
import os
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from daily import HERE, LAYOUTS, OUT, sha, stations

PLAN = json.loads((HERE / "ngl_plan.json").read_bytes())
NG = OUT / "ngl"


def listing(role):
    if role == "references":
        return stations("train").iloc[LAYOUTS["20261210_0.2"]].station.tolist(), PLAN[
            "reference_years"
        ]
    if role == "sealed":
        return stations("test").station.tolist(), PLAN["assessment_years"]
    if role == "prior":
        return listing("references")[0], list(range(2008, 2021))
    if role == "transfer":
        with (HERE / "spatial_sites.csv").open() as g:
            return [r["station"] for r in csv.DictReader(g)], PLAN["assessment_years"]
    raise ValueError(role)


def fetch(key):
    role, s, y = key
    url = PLAN["url"].format(site=s, year=y)
    path = NG / role / url.split("/")[-1]
    if path.exists() and zipfile.is_zipfile(path):
        return [role, s, y, 200, path.stat().st_size, sha(path)]
    for i in range(3):
        tmp = path.with_suffix(".tmp")
        try:
            with requests.get(
                url,
                timeout=(12, 70),
                stream=True,
                headers={
                    "User-Agent": "GNSS-ZWD-research/1.0 (academic time series validation)"
                },
            ) as r:
                if r.status_code == 404:
                    return [role, s, y, 404, 0, ""]
                if r.status_code in (429, 503):
                    time.sleep(45 + 60 * i)
                r.raise_for_status()
                with tmp.open("wb") as g:
                    for b in r.iter_content(131072):
                        g.write(b)
                if not zipfile.is_zipfile(tmp):
                    raise ValueError("invalid ZIP")
                os.replace(tmp, path)
                return [role, s, y, 200, path.stat().st_size, sha(path)]
        except Exception as exc:
            error = type(exc).__name__ + " " + str(exc)[:90]
            time.sleep(2 + 3 * i)
    return [role, s, y, error, 0, ""]


def task(key):
    time.sleep(0.45)
    return fetch(key)


def main(extra=False, nworkers=3):
    NG.mkdir(parents=True, exist_ok=True)
    log = NG / ("additional.csv" if extra else "downloads.csv")
    keys = []
    exists = set()
    if log.exists():
        with log.open() as g:
            for r in csv.DictReader(g):
                path = NG / r["role"] / f"{r['site']}.{r['year']}.trop.zip"
                if r["status"] == "404" or (
                    r["status"] == "200"
                    and path.exists()
                    and path.stat().st_size == int(r["bytes"])
                ):
                    exists.add((r["role"], r["site"], int(r["year"])))
    for role in ["prior", "transfer"] if extra else ["references", "sealed"]:
        (NG / role).mkdir(exist_ok=True)
        ids, years = listing(role)
        todo = [(role, s, y) for y in years for s in ids if (role, s, y) not in exists]
        random.Random(20261224).shuffle(todo)
        keys.extend(todo)
    print("pending", len(keys), "cached", len(exists), flush=True)
    first = not log.exists()
    start = time.monotonic()
    n = 0
    size = 0
    with log.open("a", newline="") as g, ThreadPoolExecutor(nworkers) as pool:
        out = csv.writer(g)
        if first:
            out.writerow(["role", "site", "year", "status", "bytes", "sha256"])
        futures = [pool.submit(task, k) for k in keys]
        for i, f in enumerate(as_completed(futures), 1):
            r = f.result()
            out.writerow(r)
            g.flush()
            n += r[3] == 200
            size += r[4]
            if i % 20 == 0 or i <= 3 or i == len(keys):
                print(
                    i,
                    n,
                    round(size / 1e6, 1),
                    round(time.monotonic() - start, 1),
                    r[:4],
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    main(args.extra, args.workers)
