"""Verify the input contract and both original final-iterate controls on CUDA."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "20261225_field_learning"
sys.path.insert(0, str(PARENT))
from experiment import OUT, SEEDS, N, j, np, t, tr, sha, write, provenance, Experiment
from run import groups, geom, hours, sp, orig, site

DEST = j.root / "architecture_refinement"
OLD = OUT / "fit"


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    current = provenance()
    locked = read(OLD / "lock.json")["inputs"]
    changed = [k for k in current.keys() | locked.keys() if current.get(k) != locked.get(k)]
    if changed:
        raise ValueError(("Historical inputs changed", changed))
    assert len(sp["fit"]) == 908 and len(set(groups[sp["fit"]])) == 891
    assert len(geom["dev_ids"]) == 223
    assert set(groups[sp["fit"]]).isdisjoint(site[s] for s in geom["dev_ids"])
    assert len(orig) == 180 and 429528 <= min(orig) and max(orig) + 6 <= hours[-1] < 438288
    assert [len(sp["layouts"][k]) for k in tr.layouts] == [91, 182, 363] * 3
    return current


def plan_hash(plan):
    h = hashlib.sha256()
    for a in plan:
        h.update(a.cpu().contiguous().numpy())
    return h.hexdigest()


@t.no_grad()
def replay(seed):
    source = OLD / f"111_{seed}"
    record = read(source / "receipt.json")
    assert record["lock"] == sha(OLD / "lock.json") and record["steps"] == N
    for key, file in (("dev", "errors.npz"), ("weights", "final.pt"), ("curve", "log.jsonl")):
        assert record[key] == sha(source / file)
        if key != "curve":
            assert record[key] == sha(j.out / f"joint_{seed}" / file)
    plan = tr.schedule(seed, N)
    assert plan[2].shape == (N, 2, 64) and plan[3].max().item() + 6 < 429528
    digest = plan_hash(plan)
    del plan
    net = Experiment("111").cuda().eval()
    net.load_state_dict(t.load(source / "final.pt", map_location="cpu", weights_only=True))
    with np.load(source / "errors.npz") as archive:
        np.testing.assert_array_equal(archive["origins"], orig)
        np.testing.assert_array_equal(archive["layouts"], tr.layouts)
        expected = archive["errors"]
    actual = j.obs.evaluate(net, full=True)
    assert actual.shape == (9, 180, 223, 7)
    np.testing.assert_array_equal(actual, expected)
    results = [tr.macro(actual[i::3]).tolist() for i in range(3)]
    return dict(seed=seed, weights=record["weights"], errors=record["dev"], schedule=digest,
                exact=True, max_mm=float(np.nanmax(abs(actual - expected))),
                valid=np.isfinite(actual[0]).sum((0, 1)).tolist(), scores=results)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    sources = inputs()
    controls = []
    for s in SEEDS:
        controls.append(replay(s))
        print(controls[-1], flush=True)
    write(DEST / "replay.json", dict(inputs=sources, torch=str(t.__version__),
          gpu=t.cuda.get_device_name(), script=sha(Path(__file__)), controls=controls))
