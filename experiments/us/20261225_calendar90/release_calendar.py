"""Record the dated public lock before opening any of the third-study target ZIPs."""

import argparse
import datetime as dt
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from archive_design import HERE, DOMAINS, H, X, RAW, ROOT, sha, dump
from calendar_inputs import cache, register
from issue_set import trials, METHODS, GROUP
from public_data import PHASES
from freeze import git, require_seal
from embargo import require_release as earlier, relative
from casework import complete

SEAL = HERE / "seal.json"
RECEIPT = HERE / "release_receipt.json"
PRIVATE = ROOT / "released.json"
REPO = HERE.parents[2]


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(p):
    return json.loads(p.read_bytes())


def unseen():
    forbidden = [
        PRIVATE,
        RECEIPT,
        RAW / "results",
        HERE / "targets_inputs.json",
        HERE / "targets_qc.csv",
        HERE / "evidence",
    ]
    for reg in DOMAINS:
        p = cache(reg, "targets")
        forbidden.extend([p, p.with_suffix(".csv"), p.with_suffix(".json")])
    if any(p.exists() for p in forbidden):
        raise RuntimeError(
            "Held-out records already released. Preserve the original freeze."
        )


def inputs():
    summary = {}
    for phase in PHASES:
        rows = register(phase, check=True)
        n = sum(int(row["status"] == "200") for row in rows.values())
        summary[phase] = dict(
            expected=len(rows),
            present=n,
            missing=len(rows) - n,
            sha256=sha(HERE / f"{phase}_sources.csv"),
        )
        if phase != "targets":
            receipt = read(HERE / f"{phase}_inputs.json")
            for reg in DOMAINS:
                f = cache(reg, phase)
                assert (
                    sha(f) == receipt[reg]["series"]
                    and sha(f.with_suffix(".csv")) == receipt[reg]["log"]
                )
    assert [summary[k]["expected"] for k in PHASES] == [3090, 3200, 2240]
    return summary


def outputs():
    from contrast_issue import confirm
    from make_issues import code
    from choose_calendar import read as decision
    from calibration_folds import checked, HISTORY
    from regional_law import get, sample_path, output

    decision()
    for r in DOMAINS:
        for y in HISTORY:
            checked(r, y)
    forecast = pd.read_csv(HERE / "issued.csv")
    prefix = pd.read_csv(HERE / "prefix_check.csv")
    assert len(forecast) == len(trials()) * (len(METHODS) + 1)
    assert not prefix.duplicated(["region", "year", "issue", "model"]).any()
    assert len(prefix) == len(trials()) * 4 * len(METHODS)
    assert np.isfinite(prefix.max_mm).all() and prefix.max_mm.max() < 0.005
    assert (prefix["values"] == 720).all()
    version = code()
    for c in trials():
        assert complete(c, GROUP, version)
        f = c.manifest()
        df = forecast[(forecast.region == c.region) & (forecast.year == c.year)]
        assert f["last_record"] == int(c.orig[-1]) and f["cut"] == int(c.orig[0])
        assert sorted(f["methods"]) == sorted(METHODS)
        assert {r.file: r.sha256 for r in df.itertuples()} == {
            k: v["sha256"] for k, v in f["arrays"].items()
        }
        assert df.manifest.unique().tolist() == [sha(c.path / (GROUP + ".json"))]
        expected = {0, 59, len(c.orig) // 2, len(c.orig) - 1}
        checks = prefix[(prefix.region == c.region) & (prefix.year == c.year)]
        assert set(checks.issue) == expected and set(checks.model) == set(METHODS)
        assert np.array_equal(c.info()["names"], c.query().station)
        get(c)
    laws = pd.read_csv(HERE / "law_grids.csv")
    assert laws.file.tolist() == [output(c).name for c in trials()]
    earlier_forecasts = pd.read_csv(HERE / "law_sources.csv")
    assert len(earlier_forecasts) == 4 * 13
    for row in earlier_forecasts.itertuples():
        assert sha(sample_path(row.region, row.year)) == row.sha256
    return dict(
        point_files=len(forecast),
        supplementary=confirm(),
        point_bytes=int(forecast.bytes.sum()),
        regional_laws=len(laws),
        law_banks=len(earlier_forecasts),
        single_issue_values=int(prefix["values"].sum()),
        max_mm=float(prefix.max_mm.max()),
        methods=list(METHODS),
        cases=len(trials()),
    )


def sources():
    expected = [
        "protocol.json",
        "development.json",
        "uncertainty_plan.json",
        "evaluation.json",
        "decision.json",
        "contrast_plan.json",
        "contrast_score.py",
        "contrast_state.py",
        "contrast_fit.json",
        "contrast_arrays.csv",
        "contrast_prefix.csv",
        "score_calendar.py",
        "paired_calendar.py",
        "contributions.py",
        "score_uncertainty.py",
        "test_score_calendar.py",
        "make_issues.py",
        "regional_law.py",
        "issued.csv",
        "prefix_check.csv",
        "law_grids.csv",
        "law_sources.csv",
        "targets_sources.csv",
        "before_inputs.json",
        "issues_inputs.json",
        "static.csv",
        "assignments.csv",
    ]
    assert all((HERE / name).exists() for name in expected)
    files = [
        p
        for p in HERE.iterdir()
        if p.is_file()
        and p.suffix in [".json", ".csv", ".py"]
        and p not in (SEAL, RECEIPT)
    ]
    for base in (H, X):
        files.extend(sorted(base.glob("*.py")))
        files.extend([base / "release_receipt.json", base / "seal.json"])
    files.extend([X / "carry_selection.json", X / "rank_law_fit.json"])
    return {relative(p): sha(p) for p in files}


def verify_sources():
    doc = read(SEAL)
    for k, v in doc["sources"].items():
        if sha(REPO / k) != v:
            raise ValueError("Changed registered source: " + k)
    return doc


def create():
    assert not SEAL.exists()
    require_seal()
    earlier()
    unseen()
    raw = inputs()
    files = outputs()
    unseen()
    doc = dict(
        closed_utc=utc(),
        sources=sources(),
        inputs=raw,
        outputs=files,
        purpose="All 2240 target-year requests are byte manifests only. Eligible observations can be parsed after comparison with the public remote revision containing this document and every registered file.",
    )
    dump(doc, SEAL)
    assert verify_sources() == doc
    print(doc["inputs"], doc["outputs"], len(doc["sources"]), sha(SEAL), flush=True)


@lru_cache(maxsize=1)
def validate(digest):
    assert digest == sha(SEAL)
    verify_sources()


def require_release():
    if not __debug__ or not all(p.is_file() for p in (SEAL, RECEIPT, PRIVATE)):
        raise RuntimeError("Calendar verification streams remain closed")
    m = read(PRIVATE)
    if m != read(RECEIPT) or m["seal_sha256"] != sha(SEAL):
        raise RuntimeError("Missing matching public verification receipt")
    validate(m["seal_sha256"])
    return m["commit"]


def remote_check():
    branch = git("branch", "--show-current")
    head = git("rev-parse", "HEAD")
    if git("ls-remote", "origin", "refs/heads/" + branch).split()[0] != head:
        raise RuntimeError("Push and verify the public freeze before release.")
    paths = list(verify_sources()["sources"]) + [relative(SEAL)]
    tracked = set(
        git("ls-files", "--", relative(HERE), relative(H), relative(X)).splitlines()
    )
    assert set(paths) <= tracked, sorted(set(paths) - tracked)
    for i in range(0, len(paths), 45):
        assert not git("diff", "HEAD", "--name-only", "--", *paths[i : i + 45])
    assert git("hash-object", relative(SEAL)) == git(
        "rev-parse", "HEAD:" + relative(SEAL)
    )
    return branch, head


def release():
    if PRIVATE.exists():
        return require_release()
    unseen()
    require_seal()
    earlier()
    doc = verify_sources()
    branch, head = remote_check()
    assert inputs() == doc["inputs"] and outputs() == doc["outputs"]
    assert remote_check() == (branch, head)
    unseen()
    d = dict(
        commit=head,
        branch=branch,
        utc=utc(),
        seal_sha256=sha(SEAL),
        checked_files=len(doc["sources"]),
        point_files=doc["outputs"]["point_files"],
        law_files=doc["outputs"]["regional_laws"],
    )
    dump(d, RECEIPT)
    dump(d, PRIVATE)
    print(d, flush=True)
    return require_release()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["create", "release", "audit", "inventory"])
    a = p.parse_args()
    if a.action == "create":
        create()
    elif a.action == "release":
        print(release())
    elif a.action == "inventory":
        print(inputs())
    else:
        print(require_release(), flush=True)
        doc = verify_sources()
        assert inputs() == doc["inputs"] and outputs() == doc["outputs"]
        print("Verified the complete issued and archived panels.")
