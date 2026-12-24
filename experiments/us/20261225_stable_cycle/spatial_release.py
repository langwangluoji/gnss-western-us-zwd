"""Public checkpoint and source integrity for the new station–time block only."""

import argparse
import datetime as dt
from functools import lru_cache
import subprocess
import numpy as np

from stable_design import (
    BASE,
    F,
    H,
    X,
    C,
    J,
    Y,
    W,
    Z,
    REGIONS,
    STORE,
    YEAR,
    ORIG,
    PUB,
    PRIVATE,
    TARGETS,
    SCORES,
    SEALED,
    NAMES,
    load,
    write,
    read,
    digest,
    is_closed,
    roles,
)
from bytes_only import bind
from freeze import git, require_seal


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def rel(p):
    return p.relative_to(BASE).as_posix()


def untouched():
    is_closed()
    assert not (F / "target_qc.csv").exists()
    for r in REGIONS:
        assert not (STORE / "outcomes" / (r + ".npz")).exists()


def source_files():
    from embargo import require_release as first
    from release_calendar import require_release as second
    from pacific_lock import released as third
    from networks import locked

    require_seal()
    first()
    second()
    third()
    out = {}

    def extend(items):
        for k, v in items.items():
            assert k.startswith("experiments/us/") and digest(BASE / k) == v, k
            assert out.setdefault(k, v) == v, k

    for p, key in [(H, "sha256"), (X, "hashes"), (C, "sources"), (J, "sources")]:
        extend(load(p / "seal.json")[key])
        extend(
            {rel(p / k): digest(p / k) for k in ["seal.json", "release_receipt.json"]}
        )
    for a in ("calendar", "pacific"):
        lock = W / a / "projection/lock.json"
        extend(load(lock)["files"])
        extend({rel(lock): digest(lock)})
    m = load(Y / "anomalies/inputs.json")
    assert m["network_binding"] == locked(False)
    extend(load(Y / "binding.json")["sources"])
    extend({rel(Y / "anomalies" / k): v for k, v in m["prespecified_checks"].items()})
    extend(load(NAMES)["ledgers"])
    files = [
        Y / "binding.json",
        Y / "anomalies/inputs.json",
        Z / "catalog.py",
        X / "target_inputs.json",
    ]
    files.extend(
        v
        for v in F.iterdir()
        if v.is_file()
        and v.suffix in (".py", ".json", ".csv")
        and v not in [SEALED, PUB, TARGETS, F / "target_qc.csv"]
    )
    extend({rel(p): digest(p) for p in files})
    for k in [
        "recent_series.py",
        "verify_stable.py",
        "verify_changes.py",
        "test_cycles.py",
        "test_stable_score.py",
        "spatial_release.py",
        "cycle_fit.py",
        "change_fit.py",
        "stable_issue.py",
        "crossfit.py",
        "reference_sources.csv",
        "target_sources.csv",
        "files.csv",
        "prefix.csv",
        "historical.csv",
        "protocol.json",
        "evaluation.json",
        "estimation.json",
        "cycle_parameters.json",
        "change_parameters.json",
    ]:
        assert rel(F / k) in out
    return out


def inspect():
    from recent_series import read_part, check_ref
    from crossfit import ARCHIVE, data, pocket, YEARS, MODES, version
    from cycle_fit import PARAMETERS, parameters
    from change_fit import OUT, estimate
    from stable_issue import inventory, METHODS, TESTS, AUDIT, material

    inputs = {}
    roles()
    assert digest(check_ref()) == load(NAMES)["western_reference_digest"]
    assert load(NAMES)["protocol"] == digest(F / "protocol.json")
    for phase, count in (("reference", 176), ("target", 224)):
        files = bind(phase)
        assert len(files) == count
        inputs[phase] = dict(
            requested=count, present=sum(q["status"] == "200" for q in files.values())
        )
    assert digest(F / "reference_qc.csv") == load(F / "reference_inputs.json")["qc"]
    for r in REGIONS:
        d = read_part("reference", r)
        assert len(d["z"]) == len(ORIG)
    hist = read(ARCHIVE)
    assert len(hist) == len(REGIONS) * len(YEARS) * len(MODES) == 54
    assert not hist.duplicated(["region", "year", "mode"]).any()
    assert hist.query("mode=='query'").labels.sum() == 0 and hist.max_mm.max() < 0.005
    for a in hist.itertuples():
        key = a.region, a.year, a.mode
        f = data(*key)
        meta = load(pocket(*key).with_suffix(".json"))
        assert meta["summary"]["sha256"] == a.sha256 and len(f["S"]) == a.rows
        if a.mode == "query":
            assert set(meta["numerical"]) == {"season", "twelve", "near_location"}
            assert max(meta["numerical"].values()) < 0.005
    parameters(YEAR)
    estimate()
    for p, fields in [
        (
            PARAMETERS,
            {"support": "cycle_support", "forward_before_clipping": "cycle_forward"},
        ),
        (
            OUT,
            {
                "forward": "change_forward",
                "response": "change_coefficients",
                "training": "change_support",
            },
        ),
    ]:
        doc = load(p)
        assert all(doc[k] == digest(F / (v + ".csv")) for k, v in fields.items())
    t = inventory()
    z = read(AUDIT)
    files = t[t.name.str.endswith(".npy")]
    assert len(files) == len(REGIONS) * len(METHODS) == 54
    key = ["region", "model", "issue"]
    assert len(z) == len(REGIONS) * len(METHODS) * len(TESTS)
    assert (
        not z.duplicated(key).any()
        and np.isfinite(z.max_mm).all()
        and z.max_mm.max() < 0.005
    )
    for r in REGIONS:
        q = z[z.region == r]
        d, m = material(r)
        assert set(q.issue) == set(TESTS) and set(q.model) == set(METHODS)
        assert (q["values"] == 90 * len(m["names"])).all()
        assert len(m["origins"]) == 244 and set(m["names"]).isdisjoint(m["planned"])
    return dict(
        raw=inputs,
        prior=version(),
        trajectories=int((files.targets * files.starts).sum()),
        arrays=len(files),
        methods=list(METHODS),
        history_summaries=len(hist),
        old_replay_max_mm=float(hist.max_mm.max()),
        recomputed=int(z["values"].sum()),
        prefix_max_mm=float(z.max_mm.max()),
    )


def audited():
    m = load(SEALED)
    for f, h in m["sources"].items():
        if digest(BASE / f) != h:
            raise ValueError("Source mismatch: " + f)
    return m


def create():
    untouched()
    assert not SEALED.exists()
    meta = inspect()
    s = source_files()
    untouched()
    result = write(
        SEALED,
        dict(
            sources=s,
            forecast=meta,
            utc=utc(),
            purpose="Year 2026 at the three transfer networks. Target archives hashed only. Verify public revision before reading their contents.",
        ),
    )
    assert audited()["forecast"] == meta
    print(result, len(s), meta["recomputed"], meta["prefix_max_mm"], flush=True)


def remote():
    branch = git("branch", "--show-current")
    head = git("rev-parse", "HEAD")
    assert (
        branch and git("ls-remote", "origin", "refs/heads/" + branch).split()[0] == head
    )
    paths = [*audited()["sources"], rel(SEALED)]
    tree = git("ls-tree", "-r", head, "--", "experiments/us").splitlines()
    objects = {
        k.split("\t", 1)[1]: k.split("\t", 1)[0].split()[-1] for k in tree if "\t" in k
    }
    assert set(paths) <= set(objects), sorted(set(paths) - set(objects))
    for j in range(0, len(paths), 40):
        group = paths[j : j + 40]
        found = git("hash-object", "--", *group).splitlines()
        assert found == [objects[k] for k in group], group
    return head, branch


@lru_cache(1)
def check(record):
    assert record == digest(SEALED)
    audited()


def released():
    if not __debug__ or not all(p.is_file() for p in [PRIVATE, PUB, SEALED]):
        raise RuntimeError(
            "No release of observations at the reserved stations in 2026."
        )
    m = load(PUB)
    if m != load(PRIVATE) or m["seal"] != digest(SEALED):
        raise RuntimeError("The public and local records must match.")
    check(m["seal"])
    return m["commit"]


def release():
    if PRIVATE.exists():
        return released()
    untouched()
    head, branch = remote()
    doc = audited()
    assert doc["sources"] == source_files() and doc["forecast"] == inspect()
    assert remote() == (head, branch)
    untouched()
    m = dict(
        commit=head,
        branch=branch,
        utc=utc(),
        files=len(doc["sources"]),
        seal=digest(SEALED),
        arrays=doc["forecast"]["arrays"],
    )
    write(PUB, m)
    write(PRIVATE, m)
    print(m)
    return released()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("create", "release", "audit", "precheck"))
    a = ap.parse_args().step
    if a == "precheck":
        untouched()
        print(len(source_files()), inspect()["arrays"])
        untouched()
    elif a == "create":
        create()
    elif a == "release":
        print(release())
    else:
        print(released())
        assert audited()["forecast"] == inspect()
        print("Source and array hashes agree.")
