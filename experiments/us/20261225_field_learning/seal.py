"""Immutable link between the data split, inference and the scoring programs.

Run --audit for an inventory while training is still active. A release requires
a complete seal in a verified remote commit. Verification checks the recorded
code and predictions again. This module never decompresses target files.
"""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import subprocess
import sys
import numpy as np
import pandas as pd
import scipy

from catalog import (
    ADAPTERS,
    ALL,
    COMBINED,
    COLUMNS,
    FIXED,
    MAIN,
    MOTION,
    PATHS,
    PRED,
    SEEDS,
    TRAINED,
    fit_directory,
    contrasts,
)
from domain import H, ROOT, HERE, GF, WORK, STORE, digest, dump, inputs, read
from geostatistics import FILE
from ties import BASE as ALT

SEAL = HERE / "evaluation_seal.json"
TARGET = STORE / "verification"
BRANCH = "codex/data-compaction-20261127"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf8").strip()


def remote():
    name = git("branch", "--show-current")
    if name != BRANCH:
        raise ValueError("Unexpected working branch")
    head = git("rev-parse", "HEAD")
    ref = git("ls-remote", "origin", "refs/heads/" + name).split()[0]
    if ref != head:
        raise RuntimeError("Local and remote commits differ.")
    return head


def public_files():
    data = [
        x for x in HERE.iterdir() if x.suffix in (".py", ".csv", ".json") and x != SEAL
    ]
    data.extend(
        H / k
        for k in (
            "daily.py",
            "products.py",
            "acquire.py",
            "layouts.json",
            "ngl_plan.json",
        )
    )
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(data)}


def compressed():
    frame = pd.read_csv(
        HERE / "query_files.csv", dtype={"station": str}, keep_default_na=False
    )
    table = pd.read_csv(HERE / "queries.csv", dtype={"station": str})
    assert len(frame) == 300 and not frame.duplicated(["station", "year"]).any()
    assert set(frame.year) == {2025, 2026}
    assert set(table.station) == set(frame.station)
    assert (frame.status == 200).sum() == 296
    assert (frame.status == 404).sum() == 4
    total = 0
    for row in frame.itertuples():
        path = STORE / "unopened" / f"{row.station}.{row.year}.trop.zip"
        if row.status == 200:
            assert path.stat().st_size == row.bytes and digest(path) == row.sha256
            total += row.bytes
        else:
            assert not path.exists()
    return dict(
        received=296, absent=4, bytes=total, manifest=digest(HERE / "query_files.csv")
    )


def check_hash(path, key):
    if digest(path) != key:
        raise ValueError("Artifact changed: " + path.name)


@lru_cache(maxsize=None)
def lock_inputs(path):
    record = read(path)
    assert record["steps"] == 26000 and tuple(record["seeds"]) == SEEDS
    for name, value in record["inputs"].items():
        source = WORK / "core/wet_field.py" if name == "export_sha256" else ROOT / name
        check_hash(source, value)
    return digest(path)


def weight_path(tag, seed):
    if tag == "cnn":
        return GF / f"v57_frozen/cnn_{seed}.pt"
    if tag in ADAPTERS:
        return GF / f"v58_transfer/{tag}/cnn_{seed}.pt"
    if tag in ("continued", "merged", *MOTION):
        return GF / f"v56_transport/control_{seed}/final.pt"
    return fit_directory(tag, seed) / "final.pt"


def tree_weights(seed, entry):
    folder = fit_directory("trees", seed)
    rec = read(folder / "receipt.json")
    lock = folder / "lock.json"
    check_hash(lock, rec["lock"])
    assert rec["weights"] == entry["weights"] and rec["seed"] == seed
    info = read(lock)
    for f, sha in info["files"].items():
        check_hash(HERE / f, sha)
    for f, sha in info["data"].items():
        check_hash(GF / "data_v1" / f, sha)
    check_hash(GF / f"refinement_v4_backbone/samples_{seed}.npz", info["sampler"])
    assert len(rec["weights"]) == 7 and len(info["features"]) == 108
    for f, sha in rec["weights"].items():
        check_hash(folder / f, sha)
    check_hash(folder / "errors.npz", entry["dev"])
    return rec


def receipt(tag, seed, shape, core, reference):
    path = PRED / f"{tag}_{seed}.npz"
    entry = read(path.with_suffix(".json"))
    assert entry["seed"] == seed and entry["model"] == tag and entry["shape"] == shape
    assert entry["packed"] == reference
    check_hash(path, entry["data"])
    if tag in COLUMNS:
        code = "column_issue.py"
        check_hash(HERE / "column.py", entry["implementation"])
    elif tag in PATHS:
        code = "extra_issue.py"
        check_hash(HERE / "pathway.py", entry["pathway"])
    elif tag == "trees":
        code = "trees.py"
    elif tag == "merged":
        code = "ties.py"
    elif tag in MOTION:
        code = "motion.py"
    else:
        code = "predict.py"
    check_hash(HERE / code, entry["code"])
    for key in ("predict", "common"):
        if key in entry:
            check_hash(HERE / "predict.py", entry[key])
    rec = {}
    if tag == "trees":
        rec = tree_weights(seed, entry)
    else:
        assert entry["core"] == core
        check_hash(weight_path(tag, seed), entry["weights"])
    if tag in TRAINED:
        base = fit_directory(tag, seed)
        rec = read(base / "receipt.json")
        assert rec["lock"] == lock_inputs(base.parent / "lock.json")
        assert rec["steps"] == 26000 and rec["seed"] == seed and rec["arm"] == tag
        assert rec["weights"] == entry["weights"]
        check_hash(base / "log.jsonl", rec["curve"])
        check_hash(base / "errors.npz", rec["dev"])
    if tag == "111":
        assert (
            entry["weights"] == rec["archive_weights"] and rec["replay_max_mm"] == 0.0
        )
    with np.load(path) as pkt:
        assert list(pkt["p"].shape) == shape and np.isfinite(pkt["p"]).all()
        if tag == "continued":
            for k in ("s", "f", "r"):
                x = pkt[k]
                assert (
                    list(x.shape) == shape + ([16] if k == "f" else [])
                    and np.isfinite(x).all()
                )
            assert pkt["s"].min() > 0 and np.abs(pkt["r"]).max() < 1.0
            assert np.sum(pkt["f"].astype(float) ** 2, -1).max() < 0.901
    return dict(entry=entry, receipt=digest(path.with_suffix(".json")), training=rec)


def fixed(core, reference):
    geostat = read(FILE.with_suffix(".json"))
    check_hash(FILE, geostat["data"])
    check_hash(HERE / "geostatistics.py", geostat["code"])
    ties = read(HERE / "tie_audit.json")
    assert ties["baseline"] == geostat["data"] and ties["packed"] == reference
    check_hash(ALT, ties["alternatives"])
    check_hash(HERE / "tie_choices.csv", ties["choice_sha"])
    check_hash(HERE / "ties.py", ties["source"])
    remove = STORE / "removal/plan.npz"
    plan = read(remove.with_suffix(".json"))
    assert plan["packed"] == reference and plan["baseline"] == geostat["data"]
    check_hash(remove, plan["data"])
    check_hash(HERE / "removal.py", plan["code"])
    details = read(HERE / "removal_audit.json")["comparisons"]
    cache = read(HERE / "pair_cache.json")
    for row in cache:
        seed = row["seed"]
        check_hash(STORE / f"pair_correlations/{seed}.npy", row["data"])
        check_hash(PRED / f"continued_{seed}.npz", row["forecast"])
        check_hash(HERE / "forecast_pairs.py", row["code"])
        check_hash(HERE / "likelihood_fit.json", row["model"])
        assert row["reference"] == reference
    assert {row["seed"] for row in cache} == set(SEEDS)
    for seed in SEEDS:
        path = STORE / f"removal_fp32/continued_{seed}.npz"
        check = read(path.with_suffix(".json"))
        assert check == details[str(seed)] and check["core"] == core
        check_hash(path, check["data"])
        check_hash(weight_path("continued", seed), check["weights"])
    return dict(
        geostatistics=geostat,
        alternatives=ties["alternatives"],
        removal=plan,
        removal_audit=digest(HERE / "removal_audit.json"),
        pairs=digest(HERE / "pair_cache.json"),
    )


def assemble(audit=False):
    if not __debug__:
        raise RuntimeError("Enable all verification checks.")
    lock_inputs.cache_clear()
    sample = inputs()
    core = digest(WORK / "core/wet_field.py")
    reference = digest(STORE / "references.npz")
    shape = [len(sample["ts"]), len(sample["q"]), 7]
    assert shape == [2676, 150, 7] and len(sample["g"]) == 182
    assert len(set(ALL)) == len(ALL) == 56 and len(MAIN) == 44
    assert len(COMBINED) == 4 and len(FIXED) == 8
    summary = fixed(core, reference)
    from regional_port import evidence
    import inductive_port
    import route_scores
    import coherence_issue
    import query_scores
    import map_record
    import thin_scores
    import condition_scores
    import next_hour_scores
    import update_scale
    import acquisition_scores
    import snapshot_scores
    import information
    import distill_issue
    import margin_cal
    import lag_fit
    import spectral_fit
    import local_direction_fit
    import lead_order_issue
    import replicate_scores
    import sector_scores
    import velocity_age
    import reflection_support

    summary["regional"] = evidence(inventory=audit)
    summary["inductive"] = inductive_port.evidence(inventory=audit)
    summary["routing"] = route_scores.evidence(inventory=audit)
    summary["coherence"] = coherence_issue.evidence(inventory=audit)
    summary["query_graph"] = query_scores.evidence(inventory=audit)
    summary["illustrations"] = map_record.evidence(inventory=audit)
    summary["thinning"] = thin_scores.evidence(inventory=audit)
    summary["conditioning"] = condition_scores.evidence(inventory=audit)
    summary["next_hour"] = next_hour_scores.evidence(inventory=audit)
    summary["update_scale"] = update_scale.evidence(inventory=audit)
    summary["acquisition"] = acquisition_scores.evidence(inventory=audit)
    summary["snapshot"] = snapshot_scores.evidence(inventory=audit)
    summary["information"] = information.evidence(inventory=audit)
    summary["distill"] = distill_issue.evidence(inventory=audit)
    summary["margins"] = margin_cal.evidence(inventory=audit)
    summary["lag"] = lag_fit.evidence(inventory=audit)
    summary["spectral"] = spectral_fit.evidence(inventory=audit)
    summary["local_direction"] = local_direction_fit.evidence(inventory=audit)
    summary["lead_order"] = lead_order_issue.evidence(inventory=audit)
    summary["replication"] = replicate_scores.evidence(inventory=audit)
    summary["sector_transfer"] = sector_scores.evidence(inventory=audit)
    summary["velocity_age"] = velocity_age.evidence(inventory=audit)
    summary["reflection"] = reflection_support.evidence(inventory=audit)
    log = []
    waiting = []
    for tag in MAIN:
        for seed in SEEDS:
            key = f"{tag}_{seed}"
            if audit and not (PRED / f"{key}.json").is_file():
                waiting.append(key)
                continue
            record = receipt(tag, seed, shape, core, reference)
            log.append(record)
    if not audit:
        assert len(log) == 88 and not waiting
    print(
        "validated",
        len(log),
        "model files and",
        len(FIXED),
        "controls; missing",
        len(waiting),
        flush=True,
    )
    return dict(
        core=core,
        reference=reference,
        shape=shape,
        programs=public_files(),
        sites=compressed(),
        fixed=summary,
        models=list(ALL),
        contrasts=[list(p) for p in contrasts()],
        entries=log,
        environment=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
        ),
    )


def issue():
    if TARGET.exists() or SEAL.exists():
        raise RuntimeError("Already sealed or opened")
    journal = assemble()
    git_path = HERE.relative_to(ROOT).as_posix()
    if git("status", "--porcelain", "--", git_path, H.relative_to(ROOT).as_posix()):
        raise ValueError("Publish the implementation before the seal")
    head = remote()
    dump(SEAL, dict(time_utc=utc_now(), source_head=head, content=journal))
    print(SEAL.name, digest(SEAL))


def require_published():
    if not SEAL.is_file() or not __debug__:
        raise RuntimeError("No complete evaluation manifest.")
    record = read(SEAL)
    if record["content"] != assemble():
        raise ValueError("Data, predictions or scoring implementation changed")
    rel = SEAL.relative_to(ROOT).as_posix()
    if git("status", "--porcelain", "--", HERE.relative_to(ROOT).as_posix()):
        raise RuntimeError("Uncommitted comparison files.")
    head = remote()
    commit = git("log", "-1", "--format=%H", "--", rel)
    if not commit or git("rev-parse", f"{commit}^") != record["source_head"]:
        raise ValueError("Source provenance mismatch")
    if git("show", f"{commit}:{rel}") != SEAL.read_text(encoding="utf8").strip():
        raise ValueError("Committed and local seals differ")
    return dict(seal=digest(SEAL), commit=commit, verified_head=head, checked=utc_now())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audit", action="store_true")
    if p.parse_args().audit:
        assemble(audit=True)
    else:
        issue()
