"""Hash and replay four existing controls, read-only, on the 2019 dev grid.

Run from repository root on the workstation holding the registered fit/dev
archive. For simulated data import real_models instead, never this module.
"""

import sys
from pathlib import Path

from real_models import HERE, PARENT, BACKBONES, make, core_sha256

if not __debug__:
    raise RuntimeError("Protocol checks require Python without -O")

REFINEMENT = HERE.parent / "20261227_architecture_refinement"
sys.path.insert(0, str(REFINEMENT))
import replay as history  # noqa: E402
from replay import SEEDS, N, j, np, t, tr, read, sha, write, plan_hash  # noqa: E402

DEST = j.root / "attention_field" / "real"
OLD = j.root / "field_learning"
REPLAY = DEST / "replay.json"


def original(backbone, seed):
    assert backbone in BACKBONES and seed in SEEDS
    return OLD / ("fit" if backbone == "111" else "attention") / f"{backbone}_{seed}"


def validate_archive(folder, expected_steps, lock):
    record = read(folder / "receipt.json")
    assert record["steps"] == expected_steps and record["lock"] == lock
    for key, filename in (
        ("dev", "errors.npz"),
        ("weights", "final.pt"),
        ("curve", "log.jsonl"),
    ):
        assert record[key] == sha(folder / filename), (folder, key)
    return record


def sources():
    # The previous replay checks the 908 fit codes / 891 groups, the
    # disjoint dev groups, calendar and three nested layouts per density.
    inputs = history.inputs()
    for name in ("attention_train.py", "attention_model.py"):
        f = PARENT / name
        inputs[f.relative_to(Path.cwd()).as_posix()] = sha(f)
    assert inputs == read(OLD / "attention/lock.json")["inputs"]
    return dict(
        inputs=inputs,
        gpu=t.cuda.get_device_name(),
        torch=str(t.__version__),
        replay_script=sha(Path(__file__)),
        historical_replay=sha(REFINEMENT / "replay.py"),
        portable=sha(PARENT / "portable.py"),
        core=core_sha256,
    )


def control_info(backbone, seed):
    folder = original(backbone, seed)
    record = validate_archive(folder, N, sha(folder.parent / "lock.json"))
    assert record["arm"] == backbone and record["seed"] == seed
    return dict(
        backbone=backbone,
        seed=seed,
        weights=record["weights"],
        errors=record["dev"],
        curve=record["curve"],
        receipt=sha(folder / "receipt.json"),
    )


@t.no_grad()
def replay():
    DEST.mkdir(parents=True, exist_ok=True)
    data = sources()
    controls = []
    for seed in SEEDS:
        plan = tr.schedule(seed, N)
        assert plan[2].shape == (N, 2, 64)
        assert plan[3].max().item() + 6 < 429528
        digest = plan_hash(plan)
        del plan
        for backbone in BACKBONES:
            item = control_info(backbone, seed)
            folder = original(backbone, seed)
            model = make(backbone, "base").cuda().eval()
            model.load_state_dict(
                t.load(folder / "final.pt", map_location="cpu", weights_only=True)
            )
            with np.load(folder / "errors.npz") as z:
                np.testing.assert_array_equal(z["origins"], history.orig)
                np.testing.assert_array_equal(z["layouts"], tr.layouts)
                expected = z["errors"]
            actual = j.obs.evaluate(model, full=True)
            assert actual.shape == (9, 180, 223, 7)
            np.testing.assert_array_equal(actual, expected)
            item.update(
                exact=True,
                max_mm=float(np.nanmax(abs(actual - expected))),
                schedule=digest,
                valid=np.isfinite(actual[0]).sum((0, 1)).tolist(),
                scores=[tr.macro(actual[i::3]).tolist() for i in range(3)],
            )
            controls.append(item)
            print("Replay", item, flush=True)
            del model, actual, expected
            t.cuda.empty_cache()
    data["controls"] = controls
    if REPLAY.exists():
        assert data == read(REPLAY), "Replay changed. Retain the existing evidence."
    else:
        write(REPLAY, data)


def verify_replay():
    record = read(REPLAY)
    assert all(record[k] == v for k, v in sources().items())
    controls = {(x["backbone"], x["seed"]): x for x in record["controls"]}
    digests = {}
    for seed in SEEDS:
        for backbone in BACKBONES:
            item = controls[backbone, seed]
            assert item["exact"] and item["max_mm"] == 0
            assert all(item[k] == v for k, v in control_info(backbone, seed).items())
            assert digests.setdefault(seed, item["schedule"]) == item["schedule"]
    return digests


if __name__ == "__main__":
    replay()
