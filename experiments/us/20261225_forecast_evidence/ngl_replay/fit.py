"""Replay the predeclared NGL refit. Leave the historical project untouched."""

import argparse
import csv
import platform
from pathlib import Path
from inputs import H, WORK, check, read, save, setup, sha, utc


def run(work, device):
    import numpy as np
    import replica as r
    import torch
    from products import destinations

    torch.set_num_threads(3)
    refs = read(work / "references.json")
    for row in refs["series"]:
        check(sha(destinations(row["role"])[0]) == row["digest"], row["role"])
    check(not (work / "targets.json").exists(), "Use the reference-only stage")
    check(not list(work.glob("observed_*.npz")), "No target cache during fitting")
    check(not r.PATH.exists(), "Use a fresh refit directory")
    r.PATH.mkdir(parents=True)
    r.training()
    actual = read(work / "source/replica_input.json")
    recorded = read(H / "replica_input.json")
    check(
        actual["folds"] == recorded["folds"]
        and actual["samples"] == recorded["samples"],
        "Unexpected example selection",
    )
    r.train(device)
    frozen = {
        t["relative"]: t["sha256"]
        for t in csv.DictReader(
            (H / "frozen_outputs.csv").read_text(encoding="utf-8-sig").splitlines()
        )
    }
    files = {}
    # The original predict function also checks the seasonal-only forecast.
    # Reconstruct it from the raw inputs before calling that function.
    for case in r.cases(("original", "additional")):
        z, h, ref, query, orig = r.reference_data(case)
        f = r.setup(z, h, ref, query, orig)
        case.path.mkdir(exist_ok=False, parents=True)
        path = case.path / "season.npy"
        np.save(path, np.ascontiguousarray(r.windows(f["season"]), dtype="f4"))
        files[path.as_posix()] = dict(
            digest=sha(path),
            match=sha(path) == frozen[path.relative_to(WORK).as_posix()],
        )
    r.predict()
    known = read(H / "replica_archive.json")
    trial = read(work / "source/replica_archive.json")
    expected = {(d["case"], d["name"]): d["sha256"] for d in known["files"]}
    for row in trial["files"]:
        m = row["name"]
        path = r.PATH / row["case"] / (m + ".npy")
        v = sha(path)
        check(v == row["sha256"], m)
        files[path.as_posix()] = dict(digest=v, match=v == expected[row["case"], m])
    check(len(files) == 32, "Prediction coverage")
    manifest = dict(
        utc=utc(),
        sources=sha(work / "sources.json"),
        reference_record=sha(work / "references.json"),
        device=device,
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        samples=actual["samples"],
        example_match=actual["examples"] == recorded["examples"],
        stats_match=actual["stats"] == recorded["stats"],
        files=files,
        losses={
            str(t["seed"]): [[step, loss] for step, loss, _ in t["training"]]
            for t in trial["weights"]
        },
    )
    save(work / "predictions.json", manifest)
    print("Matched files", sum(v["match"] for v in files.values()), len(files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    a = p.parse_args()
    run(setup(a.work), a.device)
