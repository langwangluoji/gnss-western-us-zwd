"""Document two independent releases without opening the new verification streams.

The public freeze precedes opening the new GNSS and radiosonde records. These checks
are guards against accidental leakage, not access control over files on a personal PC.
"""

import argparse
import datetime as dt
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from transfer_setup import ROOT, BASE, HERE, REGIONS, YEARS, dump, sha
from observations import cache, keys, verified_reference
from retrieve import ledger, zip_path
from casework import frames, record
from freeze import git, require_seal

SEAL = HERE / "seal.json"
RECEIPT = HERE / "release_receipt.json"
MARKER = ROOT / "released.json"
ARCHIVE = HERE / "target_sources.csv"
REPO = HERE.parents[2]


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def relative(p):
    return Path(p).resolve().relative_to(REPO).as_posix()


def read(p):
    return json.loads(p.read_bytes())


def status_unseen():
    found = [cache(k, "target") for k in REGIONS]
    found += [
        ROOT / "observed_sondes",
        ROOT / "scoring",
        HERE / "target_inputs.json",
        HERE / "evidence",
    ]
    if MARKER.exists() or RECEIPT.exists() or any(p.exists() for p in found):
        raise RuntimeError(
            "Evaluation artifacts exist. Preserve this result and never backdate the freeze."
        )


def sources(verify):
    """All target archives are checked as byte streams. Verification never parses them."""
    meta = ledger()
    checks = {}
    for phase in ["history", "stream", "target"]:
        frame = keys(phase)
        assert all(k in meta and meta[k]["status"] in ("200", "404") for k in frame)
        table = pd.DataFrame([meta[k] for k in frame])
        fname = HERE / (phase + "_sources.csv")
        raw = table.to_csv(index=False, lineterminator="\n")
        if not fname.exists():
            if phase != "target" or SEAL.exists():
                raise FileNotFoundError(fname)
            fname.write_bytes(raw.encode("utf8"))
        if fname.read_text(encoding="utf8") != raw:
            raise RuntimeError("Source frame changed " + fname.name)
        if verify:
            for k in frame:
                row = meta[k]
                p = zip_path(k)
                if row["status"] == "200":
                    assert (
                        p.stat().st_size == int(row["bytes"])
                        and sha(p) == row["sha256"]
                    )
                else:
                    assert not p.is_file()
        checks[phase] = dict(
            expected=len(frame),
            downloaded=int(table.status.eq("200").sum()),
            absent=int(table.status.eq("404").sum()),
        )
    assert sum(v["expected"] for v in checks.values()) == 6064
    assert checks["target"]["expected"] == 2016
    local = pd.read_csv(HERE / "provided_profiles.csv")
    extra = pd.read_csv(HERE / "igra_sources.csv")
    assert len(extra) == 23 and len(local) == 60
    if verify:
        for r in local.itertuples():
            p = Path("data/data") / str(r.year) / (r.station + "_met")
            assert p.stat().st_size == r.bytes and sha(p) == r.sha256
        for r in extra.itertuples():
            p = ROOT / "igra" / (r.station + "-data.txt.zip")
            assert p.stat().st_size == r.bytes and sha(p) == r.sha256
        for reg in REGIONS:
            for tag in ["history", "stream"]:
                verified_reference(reg, tag)
    return dict(ngl=checks, igra=len(extra), local=len(local))


def verify_stage(stage, version, check):
    table = pd.read_csv(HERE / (stage + "_forecast.csv"))
    index = frames() if stage != "radius" else frames(roles=["target"])
    expected = 0
    files = 0
    total = 0
    for c in index:
        m = record(c, stage)
        assert m["case"] == c.path.name and m["phase"] == stage and m["code"] == version
        f = table[(table.panel == c.key) & (table.year == c.year)]
        assert len(f) == len(m["arrays"]) and len(f) > 0
        assert f.manifest.eq(sha(c.path / (stage + ".json"))).all()
        recorded = {t.sha256: t.bytes for t in f.itertuples()}
        if stage != "radius":
            assert set(f.file) == set(m["arrays"])
        for file, details in m["arrays"].items():
            p = c.path / file
            assert recorded[details["sha256"]] == details["bytes"]
            assert p.stat().st_size == details["bytes"]
            if check and sha(p) != details["sha256"]:
                raise ValueError(f"Numerical output changed: {p.name}")
            total += details["bytes"]
            files += 1
        if stage == "core":
            assert set(c.info()["refs"]).isdisjoint(c.info()["names"])
            assert m["last_history"] == m["last"] == int(c.orig[-1])
        expected += 1
    assert files == len(table)
    test = pd.read_csv(HERE / (stage + "_cutoff.csv"))
    assert len(index) == test.groupby(["panel", "year"]).ngroups
    assert test.max_mm.lt(0.005).all()
    return dict(
        frames=expected,
        arrays=files,
        bytes=total,
        cutoff_checks=int(test["values"].sum()),
        max_replay_mm=float(test.max_mm.max()),
    )


def outputs(check=True):
    from originals import code as core
    from second_paths import code as response
    from radius import version as radius
    from adjusted import versions as timing
    from memory_estimate import path as location_path
    from time_response import decision
    from temporal_law import load
    from age_effect import inventory as age_inventory
    from refit import selection
    from fit_responses import NETWORK

    law, ranks = load()
    assert len(law) == 2 and len(ranks) == 13
    age = age_inventory()
    pd.testing.assert_frame_equal(age, pd.read_csv(HERE / "age_inputs.csv"))
    assert len(age) == len(REGIONS) * len(YEARS) * 5
    plans = {
        "core": core(),
        "response": response(),
        "radius": radius(),
        "timing": timing(),
    }
    for row in pd.read_csv(HERE / "memory_transfer.csv").itertuples():
        assert sha(location_path(row.region, row.year, row.panel)) == row.sha256
    decision()
    summaries = {k: verify_stage(k, v, check) for k, v in plans.items()}
    weights = pd.read_csv(HERE / "fit_runs.csv")
    assert len(weights) == 76 and (weights.last_year <= 2016).all()
    assert weights.model.is_unique and weights.steps.eq(10000).all()
    for w in weights.itertuples():
        p = NETWORK / (w.model + ".pt")
        assert sha(p) == w.sha256
    d = selection()
    return dict(
        summaries=summaries,
        models=len(weights),
        templates=len(ranks),
        age_transforms=int(age["values"].sum()),
        methods={k: d[k] for k in ["near", "long", "cycle", "selected"]},
    )


def files():
    main = [
        p
        for p in HERE.iterdir()
        if p.suffix in (".json", ".py", ".csv")
        and p not in (RECEIPT, SEAL)
        and not p.name.startswith("target_inputs")
        and p.name != "target_qc.csv"
    ]
    prior = list(BASE.glob("*.py"))
    prior.extend(BASE / "audit" / k for k in ["reintegrate.py", "column_plan.json"])
    prior.extend(
        BASE / k
        for k in [
            "seal.json",
            "release_receipt.json",
            "layouts.json",
            "digests_references.csv",
            "inference_plan.json",
            "forecast_plan.json",
        ]
    )
    prior.append(BASE.parent / "20261224_sonde19" / "profiles19.py")
    return {relative(p): sha(p) for p in sorted(main + prior)}


def build():
    require_seal()
    status_unseen()
    assert not SEAL.exists()
    for file in [
        "evaluation_plan.json",
        "distribution_plan.json",
        "protocol.json",
        "issuance_plan.json",
        "transfer_scores.py",
        "transfer_ci.py",
        "weather_diagnostics.py",
        "audit_neighbours.py",
        "out_profiles.py",
        "law_check.py",
        "age_plan.json",
        "age_inputs.csv",
        "age_effect.py",
        "carry_selection.json",
        "rank_law_fit.json",
        "refit_schedule.json",
        "radius_plan.json",
    ]:
        assert (HERE / file).is_file(), file
    src = sources(True)
    print(src, flush=True)
    results = outputs()
    print(results, flush=True)
    content = files()
    doc = dict(
        protocol="Retrospective external follow-up to the western study. New target observations still closed.",
        timestamp=utc(),
        baseline=git("rev-parse", "HEAD"),
        groups=list(REGIONS),
        years=list(YEARS),
        west_seen="Previous western weather and product records were used for design. Only the new sites are spatially withheld.",
        primary="Seasonal minus original two-seed GRU RMSE for the day 31-90 mean. Simultaneous two-region rule.",
        sources=src,
        outputs=results,
        hashes=content,
    )
    status_unseen()
    dump(doc, SEAL)
    print("registered", len(content), sha(SEAL), flush=True)


def verify_sources():
    doc = read(SEAL)
    for name, key in doc["hashes"].items():
        if key != sha(REPO / name):
            raise ValueError(f"Source modified: {name}")
    return doc


def release():
    if MARKER.exists():
        return require_release()
    status_unseen()
    require_seal()
    doc = verify_sources()
    branch = git("branch", "--show-current")
    revision = git("rev-parse", "HEAD")
    remote = git("ls-remote", "origin", "refs/heads/" + branch).split()[0]
    if remote != revision:
        raise RuntimeError("Forecast seal is not yet at the remote head.")
    paths = list(doc["hashes"]) + [relative(SEAL)]
    tracked = set(
        git(
            "ls-files",
            "--",
            relative(HERE),
            relative(BASE),
            relative(BASE.parent / "20261224_sonde19"),
        ).splitlines()
    )
    assert set(paths) <= tracked, sorted(set(paths) - tracked)
    for i in range(0, len(paths), 60):
        if git("diff", "HEAD", "--name-only", "--", *paths[i : i + 60]):
            raise RuntimeError("Source not committed")
    assert git("hash-object", relative(SEAL)) == git(
        "rev-parse", "HEAD:" + relative(SEAL)
    )
    if sources(True) != doc["sources"] or outputs() != doc["outputs"]:
        raise RuntimeError("Sealed numerical contents changed.")
    status_unseen()
    marker = dict(
        commit=revision,
        branch=branch,
        seal_sha256=sha(SEAL),
        utc=utc(),
        sealed_arrays=sum(x["arrays"] for x in doc["outputs"]["summaries"].values()),
        prechecked_sources=len(doc["hashes"]),
    )
    dump(marker, RECEIPT)
    dump(marker, MARKER)
    print(marker, flush=True)
    return require_release()


@lru_cache(maxsize=1)
def checked_hash(identity):
    if sha(SEAL) != identity:
        raise RuntimeError("Changed protocol")
    verify_sources()
    return True


def require_release():
    if not MARKER.is_file() or not RECEIPT.is_file() or not SEAL.is_file():
        raise RuntimeError("External confirmation records remain sealed")
    m = read(MARKER)
    if m != read(RECEIPT) or sha(SEAL) != m["seal_sha256"]:
        raise RuntimeError("Missing matching evidence of release")
    checked_hash(m["seal_sha256"])
    return m["commit"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["inventory", "create", "release", "audit"])
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    if a.phase == "create":
        build()
    elif a.phase == "release":
        release()
    elif a.phase == "inventory":
        print(sources(True))
    else:
        print(require_release(), flush=True)
        assert (
            sources(True) == read(SEAL)["sources"]
            and outputs() == read(SEAL)["outputs"]
        )
        print("Verified all archived inputs and predictions")
