"""Seal and score the inductive graph control separately from the primary panel."""

import numpy as np
import pandas as pd

from domain import HERE, ROOT, STORE, WORK, digest, read, table
from resampling import Blocks, Macro, stats, ratio, time_sum, DRAWS, differences
from catalog import means, SEEDS

FOLDER = HERE / "inductive_kriging"
LOCAL = WORK / "kriging_ig"
METHODS = ("raw", "lift")
OTHERS = ("111", "attention", "kriging")


def evidence(inventory=False):
    files = sorted(p for p in FOLDER.iterdir() if p.suffix in (".py", ".json", ".csv"))
    manifest = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    if inventory and not (FOLDER / "issued.csv").is_file():
        return {"pending": ["issued.csv"]}
    records = pd.read_csv(FOLDER / "issued.csv")
    assert len(records) == 4 and set(records.method) == set(METHODS)
    source = read(FOLDER / "training_lock.json")
    assert all(digest(ROOT / k) == v for k, v in source["inputs"].items())
    refs = digest(STORE / "references.npz")
    lock = digest(FOLDER / "training_lock.json")
    assert lock == digest(LOCAL / "lock.json")
    results = pd.read_csv(FOLDER / "selection.csv")
    assert results.selected.sum() == 2
    fit = pd.read_csv(FOLDER / "fits.csv")
    assert len(fit) == 12 and not fit.duplicated(["method", "scale", "seed"]).any()
    for x in fit.itertuples():
        path = LOCAL / f"{x.method}_{x.scale}_{x.seed}"
        assert x.lock == lock and digest(path / "weights.pt") == x.weights
        assert (
            digest(path / "dev.npz") == x.valid
            and digest(path / "curve.csv") == x.curve
        )
    hashes = {}
    for method in METHODS:
        grid = results[results.method == method].sort_values(["rmse", "scale"])
        choice = int(grid.scale.iat[0])
        assert grid.selected.iat[0]
        sub = records[records.method == method].set_index("seed")
        assert set(sub.index) == set(SEEDS)
        for seed, x in sub.iterrows():
            state = LOCAL / f"{method}_{choice}_{seed}" / "weights.pt"
            assert x.scale == choice and digest(state) == x.weights
            assert x.references == refs and x.code == digest(FOLDER / "issue_ig.py")
            name = f"issued_{method}_{seed}.npz"
            hashes[name] = digest(LOCAL / name)
            assert hashes[name] == x.predictions
            with np.load(LOCAL / name) as pkt:
                assert pkt["full"].shape == pkt["third"].shape == (2676, 150)
                assert all(np.isfinite(pkt[k]).all() for k in ("full", "third"))
                np.testing.assert_array_equal(
                    pkt["order"], np.random.default_rng(251225).permutation(150)
                )
    return dict(programs=manifest, predictions=hashes)


def arrays(sample):
    for kind in METHODS:
        for seed in SEEDS:
            with np.load(LOCAL / f"issued_{kind}_{seed}.npz") as data:
                for name in ("names", "ts"):
                    np.testing.assert_array_equal(data[name], sample[name])
                for label, suffix in (("full", ""), ("third", "_third")):
                    yield "ig_" + kind + suffix, seed, data[label].astype(float)
    for key in OTHERS:
        for seed, p in means(key, None):
            yield key, seed, p[..., 0].astype(float)


def evaluate(sample, target, series, draws=DRAWS):
    ok = np.isfinite(target)
    b = Blocks(sample["ts"], sample["q"], draws=draws)
    score = Macro(b, ok[..., None], 120)
    raw = []
    estimates = {}
    for name, seed, pred in series:
        assert pred.shape == target.shape and np.isfinite(pred).all()
        err = pred - target
        ss = time_sum(np.where(ok, err**2, 0.0), b.t)
        mse = ratio(score.expand(ss[..., None]), score.count)
        v = score.reduce(np.where(score.keep, np.sqrt(mse), 0.0), None)[:, :, 0, 0]
        # Direct independent reduction and seed-specific counts at the observed sample.
        inside = ok.sum(0) >= 120
        mean = np.sqrt(np.nanmean(err[:, inside] ** 2, axis=0)).mean()
        np.testing.assert_allclose(mean, v[0], atol=1e-8)
        estimates.setdefault(name, []).append(v)
        raw.append(
            dict(
                model=name,
                seed=seed,
                sites=int(inside.sum()),
                records=int(ok[:, inside].sum()),
                now=mean,
            )
        )
    out = {k: np.mean(v, 0) for k, v in estimates.items()}
    pairs = []
    for k in ("ig_raw", "ig_lift"):
        pairs.append((k + "_third", k))
        for tag in (k, k + "_third"):
            pairs.extend([(a, tag) for a in OTHERS])
    pairs += [("ig_lift", "ig_raw"), ("ig_lift_third", "ig_raw_third")]
    effects = differences(out, pairs, False)
    tables = []
    for im, label in enumerate(("two_way", "time")):
        tables.append(
            stats({k: v[:, im] for k, v in {**out, **effects}.items()}).assign(
                sampling=label
            )
        )
    return pd.DataFrame(raw), pd.concat(tables, ignore_index=True)


def run(sample, y, folder, manifest):
    assert manifest["fixed"]["inductive"] == evidence()
    by_seed, results = evaluate(sample, y[..., 0].astype(float), arrays(sample))
    panel = pd.read_csv(folder / "means.csv", dtype={"model": str})
    compare = panel[panel.region == "all"].set_index("model")
    for k in OTHERS:
        np.testing.assert_allclose(
            results[results.name == k].estimate,
            compare.loc[k, "now"],
            atol=1e-7,
            rtol=0,
        )
    table(folder / "inductive_seed.csv", by_seed)
    table(folder / "inductive_effects.csv", results)
    print("Inductive controls checked", len(by_seed), flush=True)
