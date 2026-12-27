"""Secondary contrasts among three GPT3 routes on the 2019 development sample."""
from pathlib import Path

from background_models import ARCH, HERE, PREVIOUS, WORK
import scores
from domain import digest, dump, read, table
from resampling import Blocks, Macro, stats
import numpy as np
import pandas as pd


PAIRS = (("feature", "gpt3"), ("residual", "gpt3"), ("residual", "feature"))


def load_errors(tag, seed, ts, layouts):
    name = f"{tag}_{seed}"
    if tag == "gpt3":
        root = WORK.parent / "gpt3_field"
        rec = read(PREVIOUS / "training.json")[name]
        lock = PREVIOUS / "lock.json"
    else:
        root = WORK
        rec = read(HERE / f"training_{tag}.json")[str(seed)]
        lock = HERE / "lock.json"
    path = root / name / "errors.npz"
    if (rec["arm"], rec["seed"], rec["steps"], rec["lock"], rec["dev"]) != (
            tag, seed, 26000, digest(lock), digest(path)):
        raise ValueError(f"Invalid training receipt or error digest for {name}")
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["origins"], ts)
        np.testing.assert_array_equal(data["layouts"], layouts)
        e = data["errors"]
    if e.shape != (len(layouts), len(ts), 223, 7) or np.isinf(e).any():
        raise ValueError(f"Invalid error panel for {name}")
    return e, rec["dev"]


def member(e, used, macro):
    """Average station RMSE over the three layouts, retaining the shared draws."""
    if not (np.isfinite(e) == macro.observed[None]).all():
        raise ValueError("Different observation masks across layouts or fits")
    draws = np.stack([macro.evaluate(e[i])[:, 0, 0] for i in used])
    np.testing.assert_allclose(draws[:, 0], scores.direct(e[used]), rtol=0, atol=1e-9)
    return draws.mean(0)


def contrasts(panel):
    """Each panel is seed × draw (observed first) × endpoint, in mm."""
    result = []
    for endpoint in ("now", "future"):
        k = scores.ENDPOINTS.index(endpoint)
        changes = {f"{a}-{b}": panel[a][:, :, k] - panel[b][:, :, k] for a, b in PAIRS}
        estimates = {name: x.mean(0) for name, x in changes.items()}
        family = stats(estimates, simultaneous=list(estimates))
        for i, seed in enumerate(scores.SEEDS):
            family[f"seed{seed}"] = [changes[name][i, 0] for name in family.name]
        result.append(family.assign(endpoint=endpoint, references=182, sampling="two_way"))
    return pd.concat(result, ignore_index=True)


def main():
    source = read(ARCH / "replay.json")["inputs"]
    geometry = scores.DATA / "geometry.npz"
    for p in (geometry, scores.CONTRACT):
        assert digest(p) == source[p.relative_to(HERE.parents[2]).as_posix()]
    with np.load(geometry) as data:
        q = data["dev"]
    contract = read(scores.CONTRACT)
    ts = np.asarray(contract["origins"])
    assert len(ts) == len(np.unique(ts)) == 180 and ts.min() >= 429528 and ts.max() + 6 < 438288
    layouts = contract["split"]["layouts"]
    used = [i for i, ids in enumerate(layouts.values()) if len(ids) == 182]
    assert len(layouts) == 9 and len(used) == 3
    lock = read(HERE / "lock.json")
    previous = read(PREVIOUS / "lock.json")
    assert lock["schedule"] == previous["schedule"] and lock["calendar"] == previous["climate"]
    assert tuple(lock["seeds"]) == scores.SEEDS == (17, 42)
    blocks = Blocks(ts, q)
    old = read(PREVIOUS / "paired/scores.json")
    assert blocks.records() == old["blocks"]
    panel, hashes = {}, {}
    macro = None
    for tag in ("gpt3", "feature", "residual"):
        members = []
        for seed in scores.SEEDS:
            key = f"{tag}_{seed}"
            e, hashes[key] = load_errors(tag, seed, ts, list(layouts))
            if tag == "gpt3":
                assert hashes[key] == old["errors"][key]
            if macro is None:
                mask = np.isfinite(e[0])
                support = read(scores.FIELD / "development_statistics.json")
                np.testing.assert_array_equal(mask.sum((0, 1)), support["mask"])
                np.testing.assert_array_equal(mask.any(0).sum(0), support["eligible"])
                macro = Macro(blocks, mask, 1)
            members.append(member(e, used, macro))
        panel[tag] = np.stack(members)
    result = contrasts(panel)
    path = HERE / "secondary.csv"
    table(path, result)
    dump(HERE / "secondary.json", dict(
        program=digest(Path(__file__)), errors=hashes, blocks=blocks.records(),
        layouts=[list(layouts)[i] for i in used], table=digest(path),
        intervals="Two-way paired max-|t| 95% intervals for three contrasts per endpoint. "
                  "Future averages the six lead-specific station RMSEs. Units are mm.",
    ))
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
