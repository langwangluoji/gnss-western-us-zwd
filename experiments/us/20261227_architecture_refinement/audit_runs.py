"""Publish only aggregate checks and member provenance, never the private checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
from scores import HERE, FIELD, WORK, GF, digest, read, dump, SEEDS

BASE = GF / "field_learning/fit"


def validate_run(directory, tag, seed, steps, lock):
    rec = read(directory / "receipt.json")
    assert (rec["arm"], rec["seed"], rec["steps"], rec["lock"]) == (tag, seed, steps, lock)
    for key, name in (("weights", "final.pt"), ("curve", "log.jsonl"), ("dev", "errors.npz")):
        assert digest(directory / name) == rec[key]
    log = [json.loads(line) for line in (directory / "log.jsonl").read_text().splitlines()]
    assert [l["step"] for l in log] == list(range(1000, steps+1, 1000))
    assert np.isfinite([l["score"] for l in log]).all()
    assert log[-1]["score"] == rec["monitor"]
    return rec, log[0]


def check(phase, complete):
    from direction import core_sha256
    lockfile = WORK / f"lock_{phase}.json"
    lock = read(lockfile)
    expected = read(HERE / ("design.json" if phase == "A" else "local_plan.json"))
    tags = expected["A"]["arms"] if phase == "A" else expected["arms"]
    assert list(lock["checks"]) == tags and lock["seeds"] == list(SEEDS)
    replay = read(WORK / "replay.json")
    assert digest(HERE / "replay.py") == replay["script"]
    assert replay["inputs"] == read(BASE / "lock.json")["inputs"]
    assert all(digest(Path(k)) == v for k, v in replay["inputs"].items())
    assert [c["seed"] for c in replay["controls"] if c["exact"] and c["max_mm"] == 0] == list(SEEDS)
    for c in replay["controls"]:
        folder = BASE / f"111_{c['seed']}"
        assert c["weights"] == digest(folder / "final.pt")
        assert c["errors"] == digest(folder / "errors.npz")
    sources = dict(lock["sources"])
    assert sources.pop("export") == core_sha256
    assert sources.pop("replay") == digest(WORK / "replay.json")
    assert sources.pop("portable") == digest(FIELD / "portable.py")
    assert all(digest(HERE / k) == v for k, v in sources.items())
    monitor = json.loads((BASE / "111_17/log.jsonl").read_text().splitlines()[0])
    assert monitor["step"] == 1000
    for filename in ("replay.json", lockfile.name):
        dump(HERE / filename, read(WORK / filename))
    records = []
    for tag in tags:
        rec, first = validate_run(WORK / "pilot" / f"{tag}_17", tag, 17, 1000, digest(lockfile))
        delta = np.subtract(rec["monitor"], monitor["score"])
        records.append(dict(**rec, delta_0_6=delta.tolist(), passed=bool(delta.max() <= 1.0)))
    prereg = dict(pilots=records, reference=monitor["score"], lock=digest(lockfile),
                  scoring={k: digest(HERE / k) for k in ("scores.py", "contrasts.py")})
    dump(HERE / f"pilot_{phase}.json", prereg)
    if complete:
        fits = {}
        for rec in records:
            if not rec["passed"]:
                continue
            for seed in SEEDS:
                key = f"{rec['arm']}_{seed}"
                fits[key], start = validate_run(WORK / key, rec["arm"], seed, 26000, digest(lockfile))
                if seed == 17:
                    assert start["score"] == rec["monitor"]
        out = HERE / f"results_{phase}"
        for name, field in (("scores.json", "errors"), ("contrast_checks.json", "inputs")):
            evidence = read(out / name)[field]
            assert set(evidence) == set(fits) | {"111_17", "111_42"}
            for key, r in fits.items():
                assert evidence[key] == r["dev"]
        dump(out / "members.json", fits)
    print(phase, "complete" if complete else "pilot", [(r["arm"], r["passed"]) for r in records])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["A", "B"])
    p.add_argument("--complete", action="store_true")
    args = p.parse_args()
    check(args.phase, args.complete)
