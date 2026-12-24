"""Bind the point forecasts, law parameters, input receipts and executable verification plan."""

import argparse
import json
import subprocess
from functools import lru_cache

import numpy as np
import pandas as pd
from daily import HERE, OUT, dump, sha, stations, timeidx
from recent2026 import METHODS
from spec import PROB, RANDOM
from verification import all_cases, save_table

SEAL = HERE / "seal.json"
DIGESTS = HERE / "frozen_outputs.csv"
MARKER = OUT / "released.json"
HISTORY = HERE.parent / "20261224_sonde19"
LEGACY = ("profiles19.py", "infer19.py", "baseline19.py", "fetch.py", "geometry19.py")
MANDATORY = (
    "design",
    "ngl_plan",
    "extra_plan",
    "development",
    "selection_plan",
    "forecast_plan",
    "extension_plan",
    "extension2026",
    "hourly_plan",
    "probability_plan",
    "replication_plan",
    "direct_plan",
    "inference_plan",
    "calibration",
    "hourly_archive",
    "replica_input",
    "replica_archive",
    "attention_runs",
    "tree_runs",
    "competitors_archive",
    "refinement_plan",
    "terrain_selection",
    "memory_selection",
    "refined_archive",
    "dependence_plan",
    "dependence_fit",
    "local_plan",
    "local_archive",
    "quarter_plan",
    "quarter_archive",
    "layouts",
    "terrain_check",
    "zenodo_summary",
)
CODE = (
    "verification",
    "validate_laws",
    "validate_hourly",
    "products",
    "soundings",
    "recent2026",
    "diagnostics",
    "resampling",
    "strata",
    "calendar_test",
    "receipts",
    "probability",
    "replica",
    "tree",
    "attention",
    "competitors",
    "refined",
    "terrain_cycle",
    "memory_response",
    "dependence",
    "validate_dependence",
    "local_pair",
    "cutoff_audit",
    "quarters",
    "bridge",
    "freeze",
)


def git(*args):
    return subprocess.check_output(["git", *args]).decode("utf-8").strip()


def relative(p):
    return p.resolve().relative_to(HERE.parents[2]).as_posix()


def receipt(p):
    return json.loads(p.read_bytes())


def required_inputs():
    for k in MANDATORY:
        assert (HERE / (k + ".json")).is_file(), k
    for k in CODE:
        assert (HERE / (k + ".py")).is_file(), k
    for k in (
        "input_ngl",
        "input_replay",
        "input_igra",
        "station_citations",
        "qc_references",
        "digests_references",
        "calibration",
        "competitor_dev",
        "terrain_cycle_risk",
        "memory_risk",
        "temporal_lags",
        "cutoff_audit",
        "station_geometry",
        "spatial_sites",
        "sonde_sites",
        "adaptive_runs",
    ):
        assert (HERE / (k + ".csv")).is_file(), k
    assert len(pd.read_csv(HERE / "input_ngl.csv")) == 5068
    audit = pd.read_csv(HERE / "cutoff_audit.csv")
    assert set(audit.year) == {2022, 2023, 2024, 2025}
    assert set(audit.region) == {"original", "additional", "balloon"}
    assert set(audit.group) == {"forecasts", "competitors", "refined", "replica"}
    assert (audit.max_mm < 0.005).all() and (audit.leads == 90).all()
    assert len(pd.read_csv(HERE / "input_igra.csv")) == 19
    assert len(pd.read_csv(HERE / "input_replay.csv")) == 222
    assert set(pd.read_csv(HERE / "input_replay.csv").station) == set(
        stations("test").station
    )


def verify_outputs():
    files = []

    def record(p, key, digest=None):
        h = sha(p)
        if digest and digest != h:
            raise ValueError(f"Changed {key}: {p.name}")
        files.append(
            dict(
                relative=p.relative_to(OUT).as_posix(),
                role=key,
                bytes=p.stat().st_size,
                sha256=h,
            )
        )

    src = receipt(HERE / "calibration.json")
    for name, digest in src["model"].items():
        if sha(HERE / (name + ".py")) != digest:
            raise ValueError(f"A forecast source changed: {name}")
    assert {v["model"] for v in src["parameters"]} == set(PROB)
    for v in src["parameters"]:
        record(
            OUT / "distribution" / (v["model"] + ".npz"), "distribution", v["sha256"]
        )
    joint = receipt(HERE / "dependence_fit.json")
    assert joint["source"] == sha(HERE / "dependence.py")
    assert joint["calibration"] == sha(HERE / "calibration.json")
    assert joint["plan"] == sha(HERE / "dependence_plan.json")
    record(OUT / "distribution/temporal_ranks.npz", "distribution", joint["sha256"])
    for path in ("local_daily.csv", "local_nominal.csv", "local_profiles.csv"):
        record(OUT / "soundings" / path, "local")
    pairs = receipt(HERE / "local_archive.json")
    quarters = receipt(HERE / "quarter_archive.json")
    assert quarters["source"] == sha(HERE / "quarters.py")
    assert (
        quarters["plan"] == sha(HERE / "quarter_plan.json")
        and len(quarters["files"]) == 26
    )
    for rec in quarters["files"]:
        assert rec["replay_max_mm"] < 0.005 and rec["origins"] == 90
        p = OUT / "quarters" / rec["region"] / (rec["model"] + ".npy")
        record(p, "year_end", rec["sha256"])
        a = np.load(p, mmap_mode="r")
        assert a.shape == (90, rec["n"], 90) and np.isfinite(a).all() and a.min() >= 0
        del a
    assert pairs["code"] == sha(HERE / "local_pair.py") and pairs["plan"] == sha(
        HERE / "local_plan.json"
    )
    assert len(pairs["files"]) == 18
    for entry in pairs["files"]:
        year = entry["year"]
        assert entry["fit_through"] == min(2016, year - 1)
        assert ("split" in entry["models"]) == (year >= 2017)
        p = OUT / "local_pairs" / entry["file"]
        record(p, "paired", entry["sha256"])
        with np.load(p) as d:
            assert set(d["names"]).isdisjoint(d["refs"])
            for name in entry["models"]:
                assert (
                    d[name].shape == (len(d["origins"]), 10, 90)
                    and np.isfinite(d[name]).all()
                )
    for record0 in pd.read_csv(HERE / "local_input.csv").itertuples():
        assert (
            sha(
                HERE.parents[2]
                / "data/data"
                / str(record0.year)
                / (record0.station + "_met")
            )
            == record0.sha256
        )
    terrain = receipt(HERE / "terrain_selection.json")
    assert terrain["code"] == sha(HERE / "terrain_cycle.py")
    assert terrain["source"] == sha(OUT.parent / "dem_v1/station_terrain.csv")
    memory = receipt(HERE / "memory_selection.json")
    assert terrain["fit"] == memory["calendar"]
    assert memory["source"] == sha(HERE / "memory_response.py")
    assert memory["plan"] == terrain["plan"] == sha(HERE / "refinement_plan.json")
    record(OUT / "terrain_cycle/response.npz", "fitted", memory["weights"])
    refined = receipt(HERE / "refined_archive.json")
    assert refined["selection"] == sha(HERE / "memory_selection.json")
    proposals = {"fixed_mix", "terrain", "terrain_fast", "free"}
    if memory["selected"] is not None:
        proposals.add("terrain_memory")
    for cas in all_cases():
        if cas.name in ("original", "additional", "balloon") and cas.year < 2026:
            used = [f for f in refined["files"] if f["case"] == cas.path.name]
            assert {f["name"] for f in used} == proposals
            for item in used:
                target = OUT / "refined" / cas.path.name / (item["name"] + ".npy")
                record(target, "refined", item["sha256"])
                a = np.load(target, mmap_mode="r")
                assert (
                    a.shape == cas.read("season").shape
                    and np.isfinite(a).all()
                    and a.min() >= 0
                )
                del a
    for f in pd.read_csv(HERE / "digests_references.csv").itertuples():
        record(OUT / "series" / (f.tag + ".npz"), "references", f.archive)
        record(OUT / "series" / (f.tag + "_input.csv"), "reference_log", f.log)
    record(
        OUT / "srtm_strata.csv",
        "strata",
        receipt(HERE / "terrain_check.json")["sha256"],
    )
    hourly = receipt(HERE / "hourly_archive.json")
    assert sha(OUT / "series/references.npz") == hourly["source"]
    for seed, h in hourly["seeds"].items():
        assert (
            sha(OUT.parent / "v56_transport" / ("control_" + str(seed)) / "final.pt")
            == h
        )
    assert len(hourly["files"]) == 9 and hourly["replay_max_mm"] <= 0.004
    for x in hourly["files"]:
        record(OUT / "hourly" / x["path"], "hourly", x["sha256"])
    for item in pd.read_csv(HERE / "adaptive_runs.csv").itertuples():
        record(OUT / "adaptive" / (item.model + ".pt"), "fitted", item.sha256)
    for label in ("replica", "competitors"):
        manifest = receipt(HERE / (label + "_archive.json"))
        required = (
            {"attention", "tree"}
            if label == "competitors"
            else {"ngl_ridge", "ngl_linear"}
        )
        if (
            label == "replica"
            and receipt(HERE / "replica_input.json")["samples"] >= 50000
        ):
            required.add("ngl_split")
        for case in all_cases():
            if case.name in ("original", "additional") and case.year < 2026:
                names = [
                    x["name"] for x in manifest["files"] if x["case"] == case.path.name
                ]
                assert set(names) == required
                for name in names:
                    a = np.load(
                        OUT / label / case.path.name / (name + ".npy"), mmap_mode="r"
                    )
                    assert (
                        a.shape == case.read("season").shape
                        and np.isfinite(a).all()
                        and a.min() >= 0
                    )
                    del a
        for f in manifest["files"]:
            record(OUT / label / f["case"] / (f["name"] + ".npy"), label, f["sha256"])
    for item in receipt(HERE / "replica_archive.json")["weights"]:
        record(
            OUT / "replica" / ("replica_" + str(item["seed"]) + ".pt"),
            "fitted",
            item["sha256"],
        )
    for r in receipt(HERE / "attention_runs.json"):
        record(
            OUT / "attention" / ("token_" + str(r["seed"]) + ".pt"),
            "fitted",
            r["sha256"],
        )
    for r in receipt(HERE / "tree_runs.json")["trees"]:
        record(OUT / "trees" / f"lead{r['lead']:02}.ubj", "fitted", r["sha256"])
    cases = []
    for p in all_cases():
        path = p.path / "manifest.json"
        m = receipt(path)
        record(path, "case")
        meta = p.info()
        assert "labels" not in meta
        assert np.array_equal(meta["names"], p.query().station)
        assert set(meta["names"]).isdisjoint(meta["refs"])
        assert set(meta["planned"]).isdisjoint(stations("test").station)
        assert m["source"] == src["model"]
        assert m["case"] == p.name and m["year"] == p.year and m["layout"] == p.key
        assert int(meta["cut"]) == m["cut"] == timeidx(f"{p.year}-01-01")
        end = (
            timeidx("2026-12-01") if p.year == 2026 else timeidx(f"{p.year + 1}-01-01")
        )
        o = np.arange(m["cut"], end if p.full else end - 90)
        np.testing.assert_array_equal(meta["origins"], o)
        shape = [len(o), len(meta["names"]), 90]
        assert m["shape"] == shape
        methods = set(METHODS if p.year == 2026 else p.methods)
        if p.year < 2026 and p.name != "local":
            methods |= {"hole", "hole_season"}
            if p.name == "original":
                methods.update(f"random{k}" for k in range(RANDOM))
        assert methods == set(m["variants"])
        assert {f["name"] for f in m["files"]} == {"meta.npz"} | {
            k + ".npy" for k in methods
        }
        for item in m["files"]:
            record(p.path / item["name"], "daily", item["sha256"])
            if item["name"].endswith(".npy"):
                a = np.load(p.path / item["name"], mmap_mode="r")
                assert list(a.shape) == shape and np.isfinite(a).all() and a.min() >= 0
                del a
        cases.append(
            {
                k: m[k]
                for k in (
                    "case",
                    "product",
                    "year",
                    "layout",
                    "refs",
                    "min_active",
                    "median_active",
                    "shape",
                    "variants",
                )
            }
        )
        print(p.path.name, "predictions verified", len(methods), flush=True)
    frame = pd.DataFrame(files).sort_values("relative")
    assert frame.relative.is_unique
    return frame, cases


def create():
    if SEAL.exists() or MARKER.exists():
        raise RuntimeError("Retain the existing forecast record")
    assert not any(
        (OUT / "series" / (s + ".npz")).exists()
        for s in ("sealed", "transfer", "cas_test", "sealed26", "transfer26")
    )
    assert not (OUT / "soundings/igra_profiles.csv").exists()
    required_inputs()
    files, cases = verify_outputs()
    save_table(files, "frozen_outputs", HERE)
    hashes = {}
    for path in sorted(
        [
            *HERE.glob("*.py"),
            *HERE.glob("*.json"),
            *HERE.glob("*.csv"),
            *(HISTORY / s for s in LEGACY),
        ]
    ):
        if path == SEAL:
            continue
        hashes[relative(path)] = sha(path)
    report = dict(
        utc=pd.Timestamp.now(tz="UTC").isoformat(),
        stage="Before first numeric extraction of assessment outcomes for this protocol",
        authority="User-approved local GNSS and sounding experiment. Legacy 2021 has been seen before. The new NGL cohorts share calendar years.",
        scope="Post-selection fitted parameters, forecasts and evaluation code, before opening target values. No digital timestamp guarantee.",
        base=git("rev-parse", "HEAD"),
        cases=cases,
        files=len(files),
        retained_bytes=int(files.bytes.sum()),
        sha256=hashes,
    )
    dump(report, SEAL)
    print(
        "Commit forecast seal, verify the remote, then authorize the local scoring pass.",
        sha(SEAL),
    )


def check_source():
    report = receipt(SEAL)
    for rel, h in report["sha256"].items():
        if sha(HERE.parents[2] / rel) != h:
            raise ValueError(f"Source changed after the forecast seal: {rel}")
    return report


def release():
    if MARKER.exists():
        require_seal()
        return
    info = check_source()
    revision = git("rev-parse", "HEAD")
    if git("rev-parse", "HEAD:" + relative(SEAL)) != git("hash-object", relative(SEAL)):
        raise RuntimeError("Use the committed forecast record")
    for f in info["sha256"]:
        if git("rev-parse", "HEAD:" + f) != git("hash-object", f):
            raise RuntimeError(f"Snapshot not committed: {f}")
    for r in pd.read_csv(DIGESTS).itertuples():
        p = OUT / r.relative
        if p.stat().st_size != r.bytes or sha(p) != r.sha256:
            raise ValueError("Frozen numerical output changed " + r.relative)
    from receipts import archives, check_file

    for entry in archives():
        check_file(entry)
    from soundings import archive

    for r in pd.read_csv(HERE / "input_igra.csv").itertuples():
        assert sha(archive(r.site)) == r.sha256
    from daily import RAW

    for r in pd.read_csv(HERE / "input_replay.csv").itertuples():
        assert sha(RAW / (r.station.lower() + ".pwv.gz")) == r.raw_sha256
    for r in pd.read_csv(HERE / "local_input.csv").itertuples():
        assert (
            sha(HERE.parents[2] / "data/data" / str(r.year) / (r.station + "_met"))
            == r.sha256
        )
    proof = dict(
        seal_sha256=sha(SEAL),
        commit=revision,
        utc=pd.Timestamp.now(tz="UTC").isoformat(),
        checked=info["files"],
    )
    dump(proof, HERE / "release_receipt.json")
    dump(proof, MARKER)
    print("Checked", proof, flush=True)


@lru_cache(maxsize=1)
def require_seal():
    if not SEAL.is_file() or not MARKER.is_file():
        raise RuntimeError("The evaluation stream is still closed")
    marker = receipt(MARKER)
    if sha(SEAL) != marker["seal_sha256"] or marker != receipt(
        HERE / "release_receipt.json"
    ):
        raise RuntimeError("The activation and forecast record disagree")
    check_source()
    return marker["commit"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["create", "release", "audit"])
    action = p.parse_args().step
    if action == "create":
        create()
    elif action == "release":
        release()
    else:
        print(require_seal())
