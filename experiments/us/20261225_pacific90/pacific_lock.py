"""Check bytes, forecast support, recorded choices and remote revision before extraction."""

import argparse
import datetime as dt
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from pacific_frame import HERE, ROOT, RAW, C, REGIONS, NEW, PERIOD, sha, dump
from pacific_fetch import bind
from pacific_inputs import pocket
from release_calendar import require_release, verify_sources
from embargo import relative
from freeze import git

SEAL = HERE / "seal.json"
RECEIPT = HERE / "release_receipt.json"
PRIVATE = ROOT / "released.json"
REPO = HERE.parents[2]


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(p):
    return json.loads(p.read_bytes())


def untouched():
    paths = [
        RECEIPT,
        PRIVATE,
        HERE / "target_inputs.json",
        HERE / "target_qc.csv",
        HERE / "evidence",
        RAW / "results",
    ]
    for k in REGIONS:
        p = pocket(k, "target")
        paths.extend([p, p.with_suffix(".json"), p.with_suffix(".csv")])
    if any(f.exists() for f in paths):
        raise RuntimeError(
            "Pacific evaluation has already been released. Preserve its files."
        )


def sources():
    require_release()
    prev = verify_sources()
    src = dict(prev["sources"])
    for q in (C / "release_receipt.json", C / "seal.json"):
        src[relative(q)] = sha(q)
    for q in sorted(HERE.iterdir()):
        if (
            q.is_file()
            and q.suffix in (".py", ".json", ".csv")
            and q not in (RECEIPT, SEAL)
        ):
            src[relative(q)] = sha(q)
    for k in [
        "protocol.json",
        "response_plan.json",
        "sites.csv",
        "static.csv",
        "issued.csv",
        "prefix.csv",
        "support.csv",
        "pacific_lock.py",
        "pacific_score.py",
        "pacific_ci.py",
        "reference_inputs.json",
        "reference_sources.csv",
        "target_sources.csv",
        "test_pacific_score.py",
    ]:
        assert relative(HERE / k) in src
    return src


def audit_sources():
    m = read(SEAL)
    for k, v in m["sources"].items():
        if sha(REPO / k) != v:
            raise RuntimeError("Changed sealed source: " + k)
    return m


def inspect():
    from pacific_issue import collect, version, METHODS, cases
    from observations import verified_reference

    inputs = {}
    for role, n in (("reference", 2752), ("target", 1600)):
        rows = bind(role, True)
        assert len(rows) == n
        ok = sum(v["status"] == "200" for v in rows.values())
        inputs[role] = dict(
            expected=n,
            present=ok,
            missing=n - ok,
            manifest=sha(HERE / (role + "_sources.csv")),
        )
    old = {}
    for k in REGIONS[:2]:
        for a in ("history", "stream"):
            old[k + "_" + a] = sha(verified_reference(k, a))
    meta = read(HERE / "reference_inputs.json")
    for k in (*NEW, "remote"):
        p = pocket(k, "reference")
        assert (
            sha(p) == meta[k]["series"] and sha(p.with_suffix(".csv")) == meta[k]["qc"]
        )
    arrays, size = collect(version(), write=False)
    z = pd.read_csv(HERE / "prefix.csv")
    assert len(z) == len(REGIONS) * len(PERIOD) * 5 * len(METHODS)
    assert np.isfinite(z.max_mm).all() and z.max_mm.max() < 0.005
    assert (z["values"] == 720).all() and not z.duplicated(
        ["region", "year", "model", "issue"]
    ).any()
    for c in cases():
        g = z[(z.region == c.region) & (z.year == c.year)]
        assert set(g.model) == set(METHODS) and set(g.issue) == {
            0,
            59,
            len(c.orig) // 2,
            len(c.orig) - 91,
            len(c.orig) - 1,
        }
    return dict(
        raw=inputs,
        prior_references=old,
        methods=list(METHODS),
        arrays=arrays,
        bytes=size,
        values_recomputed=int(z["values"].sum()),
        max_mm=float(z.max_mm.max()),
    )


def create():
    untouched()
    if SEAL.exists():
        raise RuntimeError("A seal is already present.")
    m = inspect()
    src = sources()
    untouched()
    dump(
        dict(
            utc=utc(),
            sources=src,
            manifest=m,
            requirement="Before any target series is read, verify the public commit, byte inventories, numerical checks and all forecast hashes.",
        ),
        SEAL,
    )
    assert m == audit_sources()["manifest"]
    print(m, len(src), sha(SEAL))


def remote():
    paths = [*audit_sources()["sources"], relative(SEAL)]
    branch = git("branch", "--show-current")
    head = git("rev-parse", "HEAD")
    if git("ls-remote", "origin", "refs/heads/" + branch).split()[0] != head:
        raise RuntimeError("Complete public synchronization first.")
    tracked = set(git("ls-files", "--", "experiments/us").splitlines())
    assert set(paths) <= tracked, sorted(set(paths) - tracked)
    for j in range(0, len(paths), 40):
        assert not git("diff", "HEAD", "--name-only", "--", *paths[j : j + 40])
    assert git("hash-object", relative(SEAL)) == git(
        "rev-parse", "HEAD:" + relative(SEAL)
    )
    return head, branch


@lru_cache(maxsize=1)
def check(digest):
    if digest != sha(SEAL):
        raise ValueError("Inconsistent digest")
    audit_sources()


def released():
    if not __debug__ or not all(p.exists() for p in (PRIVATE, RECEIPT, SEAL)):
        raise RuntimeError("Pacific target records are closed.")
    meta = read(RECEIPT)
    if meta != read(PRIVATE) or meta["seal"] != sha(SEAL):
        raise RuntimeError("Missing valid public release")
    check(meta["seal"])
    return meta["commit"]


def release():
    if PRIVATE.exists():
        return released()
    untouched()
    require_release()
    head, branch = remote()
    doc = audit_sources()
    assert inspect() == doc["manifest"]
    assert remote() == (head, branch)
    untouched()
    m = dict(
        commit=head,
        branch=branch,
        seal=sha(SEAL),
        utc=utc(),
        files=len(doc["sources"]),
        arrays=doc["manifest"]["arrays"],
    )
    dump(m, RECEIPT)
    dump(m, PRIVATE)
    print(m)
    return released()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("create", "release", "audit"))
    k = p.parse_args().action
    if k == "create":
        create()
    elif k == "release":
        print(release())
    else:
        print(released())
        assert inspect() == audit_sources()["manifest"]
        print("Pacific inventory and sealed forecast digests verified.")
