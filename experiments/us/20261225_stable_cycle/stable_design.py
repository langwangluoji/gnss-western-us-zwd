"""Identify the exact new site/year block and reuse existing spatial roles."""

import os
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import pandas as pd

F = Path(__file__).resolve().parent
sys.path[:0] = [
    str(F.parent / v)
    for v in (
        "20261225_forecast_evidence",
        "20261225_matched_networks",
        "20261225_pacific90",
        "20261225_calendar90",
        "20261225_transfer90",
        "20261224_horizon90",
    )
]
from catalog import (
    H,
    X,
    C,
    J,
    Y,
    W,
    Z,
    G,
    A,
    BASE,
    GF,
    read,
    digest,
    load,
    table,
    write,
    stable,
    sources,
    ledgers,
)
from transfer_setup import REGIONS, fixed
from observations import frame, references
from daily import timeidx
from products import destinations

STORE = Path(os.environ.get("NGL_STABLE_HOME", A / "stable_cycle/cache"))
CUT = timeidx("2026-01-01")
END = timeidx("2026-12-01")
ORIG = np.arange(CUT, END - 90)
NAMES = F / "eligibility.json"
SEALED = F / "seal.json"
PUB = F / "release_receipt.json"
PRIVATE = STORE / "released.json"
TARGETS = F / "target_inputs.json"
SCORES = F / "evidence"
YEAR = 2026


def is_closed():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    files = [PUB, PRIVATE, TARGETS, SCORES, STORE / "outcomes", STORE / "results"]
    if any(p.exists() for p in files):
        raise RuntimeError("Time-block results already released.")


def roles():
    d = read(X / "sites.csv")
    assert (
        len(d) == 400
        and d.station.is_unique
        and digest(X / "sites.csv") == load(X / "frame.json")["stations"]
    )
    assert len(ORIG) == 244 and ORIG[-1] == timeidx("2026-09-01")
    return d


def planned(phase):
    assert phase in ("reference", "target")
    return sorted(
        [
            (k + "_" + phase, s, YEAR)
            for k in REGIONS
            if phase == "target" or k != "west"
            for s in fixed(k, phase).station.tolist()
        ]
    )


def audit():
    is_closed()
    d = roles()
    t = sources()
    requested = d[d.role == "target"]
    past = t.loc[t.station.isin(requested.station)]
    assert len(past) == 9 * 224 and past.year.max() == 2025
    assert (past.panel == "transfer").all() and all(
        k.endswith("_target") for k in past.group
    )
    assert t[(t.year == 2026) & t.station.isin(d.station)].empty
    ref = (
        read(H / "digests_references.csv")
        .set_index("tag")
        .loc["references26", "archive"]
    )
    assert digest(destinations("references26")[0]) == ref
    assert all(
        set(frame(k, "target").station).isdisjoint(frame(k, "reference").station)
        for k in REGIONS
    )
    assert len(planned("reference")) == 176 and len(planned("target")) == 224
    paths = [A / "ngl", GF / "transfer90/ngl"]
    for name in ("NGL_CALENDAR_CACHE", "NGL_PACIFIC_CACHE"):
        if os.environ.get(name):
            paths.append(Path(os.environ[name]))
    cached = set()
    for root in paths:
        if not root.exists():
            continue
        for archive in root.glob("*/*.2026.trop.zip"):
            if archive.parent.parent != STORE:
                cached.add(archive.name.split(".")[0])
    assert set(requested.station).isdisjoint(cached)
    docs = {
        p.relative_to(BASE).as_posix(): digest(p)
        for files in ledgers().values()
        for p in files
    }
    record = dict(
        caveat="Evidence from the source inventories of five related experiments and the associated cache directories. No guarantee that an observation has never appeared elsewhere. Other sites in 2026 and these sites in earlier years were examined.",
        ledgers=docs,
        protocol=digest(F / "protocol.json"),
        frame=digest(X / "sites.csv"),
        previous_records=len(past),
        historical_years=sorted(past.year.unique().astype(int).tolist()),
        targets=dict(Counter(requested.region)),
        western_reference_digest=ref,
        unseen_2026_station_ids=len(requested),
        archives_scanned=len(cached),
        origins=len(ORIG),
    )
    print(write(NAMES, record))
    print(record["targets"], record["previous_records"])


if __name__ == "__main__":
    audit()
