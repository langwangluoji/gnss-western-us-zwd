"""Transfer annual bytes only. The reference and target reductions are separate."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import argparse
import pandas as pd
from stable_design import (
    F,
    STORE,
    H,
    X,
    NAMES,
    SEALED,
    is_closed,
    planned,
    load,
    digest,
    table,
)
import acquire

LEDGER = STORE / "transfer.csv"
PHASES = ("reference", "target")


def path(key):
    group, sta, year = key
    return STORE / group / f"{sta}.{year}.trop.zip"


def ledger():
    if not LEDGER.exists():
        return {}
    with LEDGER.open("r", encoding="utf8", newline="") as f:
        return {
            (v["group"], v["station"], int(v["year"])): v
            for v in csv.DictReader(f)
            if v.get("sha256") is not None
        }


def valid(r, p, verify):
    if not r:
        return False
    if r["status"] == "404":
        return not p.exists()
    return (
        r["status"] == "200"
        and p.exists()
        and p.stat().st_size == int(r["bytes"])
        and (not verify or digest(p) == r["sha256"])
    )


def bind(phase):
    rows = ledger()
    result = {}
    for k in planned(phase):
        p = path(k)
        assert valid(rows.get(k), p, True), k
        result[k] = rows[k]
    q = pd.DataFrame(result.values())
    table(F / (phase + "_sources.csv"), q)
    print(phase, len(result), q.status.value_counts().to_dict(), flush=True)
    return result


def get(workers):
    is_closed()
    assert not SEALED.exists()
    d = load(NAMES)
    assert d["frame"] == digest(X / "sites.csv") and d["protocol"] == digest(
        F / "protocol.json"
    )
    prior = ledger()
    for k in ["reference", "target"]:
        for group, sta, year in planned(k):
            (STORE / group).mkdir(parents=True, exist_ok=True)
    new = not LEDGER.exists()
    acquire.NG = STORE
    with (
        LEDGER.open("a", encoding="utf-8", newline="") as out,
        ThreadPoolExecutor(workers) as pool,
    ):
        w = csv.writer(out)
        if new:
            w.writerow("group station year status bytes sha256".split())
        for phase in PHASES:
            keys = [
                k for k in planned(phase) if not valid(prior.get(k), path(k), False)
            ]
            print(phase, "pending", len(keys), flush=True)
            for i, p in enumerate(
                as_completed([pool.submit(acquire.task, k) for k in keys]), 1
            ):
                row = p.result()
                w.writerow(row)
                out.flush()
                if i % 20 == 0 or i == len(keys):
                    print(phase, i, row[:4], flush=True)
            bind(phase)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = p.parse_args()
    get(args.workers)
