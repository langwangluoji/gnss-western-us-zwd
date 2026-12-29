"""Verify the completed study count without counting GNSS pilot prefixes twice."""

import argparse
from itertools import product
import json
from world import HERE, OUT, sha, lock

ARCH = ("111", "attention")
SEEDS = (17, 42)
DEST = HERE / "execution.json"


def load(path):
    return json.loads(path.read_bytes())


def gnss(scores, private):
    rows = []
    records = scores["receipts"]
    if private:
        from transfer import bind

        replay, _ = bind()
        schedules = replay.verify_replay()
        plans = {s: replay.tr.schedule(s, replay.N) for s in SEEDS}
        assert all(replay.plan_hash(plans[s]) == schedules[s] for s in SEEDS)
        prefix = replay.plan_hash([p[:1000] for p in plans[17]])
    for net, arm, seed in product(ARCH, ("U", "S"), SEEDS):
        name = f"{net}_{arm}_{seed}"
        root = OUT / "real" / name
        entry = records[name]
        assert entry["seed"] == seed and entry["arm"] == f"{net}_{arm}"
        assert entry["steps"] == 26000
        if private:
            rec = load(root / "receipt.json")
            assert rec["schedule"] == schedules[seed]
            assert entry == {k: rec[k] for k in entry}
            paths = {
                "weights": "final.pt",
                "dev": "errors.npz",
                "checkpoint": "last.pt",
                "curve": "log.jsonl",
            }
            assert all(sha(root / p) == rec[k] for k, p in paths.items())
            lines = (root / "log.jsonl").read_bytes()
            assert [json.loads(line)["step"] for line in lines.splitlines()] == list(
                range(1000, 26001, 1000)
            )
            sec = rec["last_session_s"]
            peak = rec["peak_allocated"]
            assert rec["resumed_from"] == (1000 if seed == 17 else 0)
            pilot = None
            if rec["resumed_from"]:
                start = root.parent / "pilot" / name
                pilot = sha(start / "receipt.json")
                init = load(start / "receipt.json")
                assert init["steps"] == rec["resumed_from"]
                assert lines.startswith((start / "log.jsonl").read_bytes())
                assert init["schedule"] == prefix
                assert all(
                    init[k] == rec[k] for k in ("arm", "seed", "initial", "lock")
                )
                assert all(sha(start / p) == init[k] for k, p in paths.items())
                sec += init["last_session_s"]
                peak = max(peak, init["peak_allocated"])
            rows.append(
                dict(
                    name=name,
                    seconds=round(sec, 6),
                    peak=peak,
                    receipt=sha(root / "receipt.json"),
                    pilot=pilot,
                    weights=entry["weights"],
                )
            )
    if not private:
        rows = load(DEST)["gnss"]
        expected = {f"{b}_{a}_{s}" for b, a, s in product(ARCH, ("S", "U"), SEEDS)}
        assert {x["name"] for x in rows} == expected and len(rows) == len(expected)
        for x in rows:
            assert x["weights"] == records[x["name"]]["weights"]
            assert x["seconds"] > 0 and (x["pilot"] is not None) == x["name"].endswith(
                "_17"
            )
    return rows


def inventory(private):
    paths = [
        "synthetic/runs.json",
        "matched/runs.json",
        "pair_read_results/runs.json",
        "real_results/scores.json",
    ]
    m, matched, pairs, scores = (load(HERE / f) for f in paths)
    assert m == [
        {k: v for k, v in r.items() if k != "law"} for r in matched if r["law"] == "M"
    ]
    real = gnss(scores, private)
    stages = {
        "gnss": dict(
            fits=8,
            updates=208000,
            seconds=round(sum(x["seconds"] for x in real), 6),
            peak_bytes=max(x["peak"] for x in real),
        )
    }
    orig = ("native", "signed", "unsigned")
    for name, collection, arms, root in (
        ("M", m, orig, OUT),
        ("G", [r for r in matched if r["law"] == "G"], orig, OUT / "matched"),
        (
            "asynchronous",
            pairs,
            ("native", "rectangle", "pair_U", "pair_S"),
            OUT / "pair_read",
        ),
    ):
        expected = set(product(ARCH, arms, SEEDS))
        assert {(v["backbone"], v["arm"], v["seed"]) for v in collection} == expected
        assert len(collection) == len(expected)
        for v in collection:
            assert v["steps"] == v["updates"] == 8000 and v["batch"] == 4
            if private:
                key = f"{v['backbone']}_{v['arm']}_{v['seed']}"
                loc = root / "synthetic" / key
                assert (
                    sha(loc / "last.pt") == v["checkpoint"]
                    and sha(loc / "lock.json") == v["lock"]
                )
        stages[name] = dict(
            fits=len(collection),
            updates=8000 * len(collection),
            seconds=round(sum(v["measured_seconds"] for v in collection), 6),
            peak_bytes=max(v["peak_bytes"] for v in collection),
            max_checkpoint_C=max(v["max_temp"] for v in collection),
        )
    assert sum(x["updates"] for x in stages.values()) == 528000
    assert sum(x["fits"] for x in stages.values()) == 48
    result = dict(
        sources={f: sha(HERE / f) for f in paths + ["fit_inventory.py"]},
        stages=stages,
        gnss=real,
        seconds=round(sum(x["seconds"] for x in stages.values()), 6),
        scope="Full fits only. Four archived GNSS native replays and six three-coefficient gate fits are separate. "
        "Trainer times include GNSS pilot prefixes once. Data generation, separate evaluations and reporting are outside these times.",
    )
    if private:
        lock(DEST, result)
    else:
        assert result == load(DEST)
    print(stages)
    print(
        "Verified 48 full fits, 528000 updates and",
        result["seconds"],
        "recorded seconds",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--private",
        action="store_true",
        help="Also check the original weights and training logs",
    )
    inventory(p.parse_args().private)
