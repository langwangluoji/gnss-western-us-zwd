"""Bind correction, inputs, forecasts and scoring code before decoding outcomes."""

import argparse
from functools import lru_cache
import numpy as np
import pandas as pd

from center_frame import (
    BASE,
    U,
    H,
    X,
    Y,
    Z,
    F,
    REGIONS,
    PERIOD,
    STORE,
    PUB,
    PRIVATE,
    HOLD,
    INFO,
    NAMES,
    STATIC,
    SEALED,
    TARGETS,
    SCORES,
    read,
    write,
    table,
    load,
    query,
    frame,
    origins,
    unseen,
    digest,
)
from center_bytes import bind
from spatial_release import audited as previous, released as parent, git, rel, utc


def binding():
    parent()
    sources = dict(previous()["sources"])

    def add(p, v=None):
        m = digest(p)
        assert v is None or m == v
        assert sources.setdefault(rel(p), m) == m

    for k, v in load(INFO)["source"].items():
        add(BASE / k, v)
    for p in [
        F / "seal.json",
        F / "release_receipt.json",
        X / "geography.json",
        X / "terrain.py",
        Z / "attributions.py",
        Z / "station_sources.csv",
        Z / "associations/record.json",
    ]:
        add(p)
    for p in U.iterdir():
        if (
            p.is_file()
            and p.suffix in (".py", ".csv", ".json")
            and p not in (SEALED, PUB, TARGETS, U / "outcome_qc.csv")
        ):
            add(p)
    required = [
        "center_frame.py",
        "center_citations.py",
        "center_bytes.py",
        "center_engine.py",
        "center_score.py",
        "center_memory.py",
        "center_folds.py",
        "center_issue.py",
        "center_fit.py",
        "center_lock.py",
        "center_outcomes.py",
        "test_center_model.py",
        "test_center_score.py",
        "forecast_files.csv",
        "cutoffs.csv",
        "earlier.csv",
        "citations.csv",
        "validation.csv",
        "estimation.json",
        "inference.json",
        "sample.json",
        "design.json",
        "geometry.csv",
        "sites.csv",
        "target_sources.csv",
        "pseudo.csv",
        "coefficients.json",
        "fold_moments.csv",
    ]
    assert all(rel(U / q) in sources for q in required)
    return sources


def inspect_sources():
    m = load(SEALED)
    for p, expected in m["sources"].items():
        if digest(BASE / p) != expected:
            raise RuntimeError("Source differs from registered bytes: " + p)
    return m


def cases():
    from center_folds import YEARS, LEDGER, sources, path
    from center_fit import parameters, STATS, fit
    from center_issue import OLD, LIST, PREFIX, METHODS, inspect, source
    from recent_series import read_part
    from stable_issue import material as old

    parent()
    z = read(LEDGER)
    assert len(z) == 108 and set(z.year) == set(YEARS) and z.zero_error.max() < 1e-10
    assert z.replay_error_mm.max() < 0.005 and z.feature_delta.max() < 5e-5
    for (reg, y), t in z.groupby(["region", "year"]):
        p = path(reg, y)
        m = load(p.with_suffix(".json"))
        assert set(t.fold) == {0, 1, 2, 3}
        assert (
            set(t.sha256) == {digest(p)}
            and m["code"] == sources()
            and m["digest"] == digest(p)
        )
    estimates = parameters()
    for y in PERIOD:
        np.testing.assert_allclose(
            estimates[y], fit(read(STATS), y), atol=1e-8, rtol=0.0
        )
    rows = []
    c = read(PREFIX)
    h = read(OLD)
    assert set(h.model) == {"S", "L", "G", "split", "persistence"}
    assert not h.duplicated(["region", "year", "model"]).any()
    assert not c.duplicated(["region", "year", "model", "issue"]).any()
    assert len(c) == len(REGIONS) * len(PERIOD) * len(METHODS) * 5 and set(
        c.model
    ) == set(METHODS)
    assert c.max_mm.max() < 0.005 and c.features.max() < 5e-5 and h.max_mm.max() < 0.005
    assert len(h) == len(PERIOD) * len(REGIONS) * 5
    total = 0
    catalog = read(U / "citations.csv")
    assert (
        set(catalog.station) == set(read(NAMES).station) and catalog.station.is_unique
    )
    for r in REGIONS:
        old(r)
        read_part("reference", r)
        q = query(r)
        assert set(q.station).isdisjoint(frame(r, "reference").station)
        total += len(q)
        for y in PERIOD:
            g = c[(c.region == r) & (c.year == y)]
            assert set(g.issue) == {0, 59, 126, 190, len(origins(y)) - 1}
            assert set(g["values"]) == {len(q) * 90}
            rows.extend(inspect((r, y)))
    # Reproduce issue order: year, registered region order, filename.
    rows.sort(key=lambda x: (x["year"], REGIONS.index(x["region"]), x["name"]))
    q = pd.DataFrame(rows)
    assert len(q) == len(REGIONS) * len(PERIOD) * (2 + len(METHODS))
    assert q.zero.max() < 1.0e-10
    assert table(LIST, q) == digest(LIST)
    archives = q.name.str.endswith(".npy")
    return dict(
        queries=total,
        matrices=int(archives.sum()),
        daily_values=int(
            (q.loc[archives, "targets"] * q.loc[archives, "origins"]).sum()
        )
        * 90,
        checked_values=int(c["values"].sum()),
        max_prefix_mm=float(c.max_mm.max()),
        old_values=int(h["values"].sum()),
        old_max_mm=float(h.max_mm.max()),
        max_reference_centering_error=float(q.zero.max()),
        files=digest(LIST),
        dependencies=source(),
    )


def inspect_all():
    prior = cases()
    t = bind()
    assert len(t) == len(PERIOD) * prior["queries"]
    record = read(HOLD)
    assert not record.duplicated(["station", "year"]).any() and set(record.status) <= {
        200,
        404,
    }
    ok = sum(v["status"] == "200" for v in t.values())
    return dict(
        **prior, requests=len(t), received=ok, missing=len(t) - ok, hash=digest(HOLD)
    )


def create():
    unseen()
    assert not SEALED.exists()
    summary = inspect_all()
    files = binding()
    unseen()
    print(
        write(
            SEALED,
            dict(
                utc=utc(),
                forecasts=summary,
                sources=files,
                scope="Fresh stations in the same three weather regions. Remote verification required before extracting the reserved series.",
            ),
        )
    )
    assert inspect_sources()["forecasts"] == summary
    print(len(files), {k: v for k, v in summary.items() if k != "dependencies"})


def remote():
    branch = git("branch", "--show-current")
    head = git("rev-parse", "HEAD")
    if (
        not branch
        or git("ls-remote", "origin", "refs/heads/" + branch).split()[0] != head
    ):
        raise RuntimeError("The local branch is not synchronized.")
    files = [*inspect_sources()["sources"], rel(SEALED)]
    listing = git("ls-tree", "-r", head, "--", "experiments/us").splitlines()
    reference = {
        line.split("\t", 1)[1]: line.split("\t", 1)[0].split()[-1]
        for line in listing
        if "\t" in line
    }
    assert set(files) <= set(reference), set(files) - set(reference)
    for i in range(0, len(files), 40):
        group = files[i : i + 40]
        assert git("hash-object", "--", *group).splitlines() == [
            reference[v] for v in group
        ]
    return head, branch


@lru_cache(1)
def check(k):
    assert digest(SEALED) == k
    inspect_sources()


def released():
    if not __debug__ or not all(p.is_file() for p in (PUB, PRIVATE, SEALED)):
        raise RuntimeError("A verified release is required for new station outcomes.")
    r = load(PUB)
    if load(PRIVATE) != r or r["seal"] != digest(SEALED):
        raise RuntimeError("Different release records.")
    check(r["seal"])
    return r["commit"]


def release():
    if PRIVATE.exists():
        return released()
    unseen()
    revision, branch = remote()
    m = inspect_sources()
    assert m["sources"] == binding()
    assert inspect_all() == m["forecasts"]
    assert remote() == (revision, branch)
    unseen()
    receipt = dict(
        commit=revision,
        branch=branch,
        utc=utc(),
        files=len(m["sources"]),
        matrices=m["forecasts"]["matrices"],
        seal=digest(SEALED),
    )
    write(PUB, receipt)
    write(PRIVATE, receipt)
    print(receipt, flush=True)
    return released()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks required")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step", choices=["forecast", "precheck", "create", "release", "audit"]
    )
    step = parser.parse_args().step
    if step == "forecast":
        unseen()
        print({k: v for k, v in cases().items() if k != "dependencies"})
    if step == "precheck":
        unseen()
        print(len(binding()), inspect_all()["matrices"])
        unseen()
    if step == "create":
        create()
    if step == "release":
        print(release())
    if step == "audit":
        print(released())
        assert inspect_all() == inspect_sources()["forecasts"]
        print("All hashes and inputs verified.")
