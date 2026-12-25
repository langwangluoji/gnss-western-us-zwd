"""Lead-zero factorial of query feedback and between-query graph edges.

Safety check: the query sensitivity files contain only output from frozen
networks, never station observations. A scoring driver passes labels explicitly.
"""

import numpy as np
import pandas as pd

from domain import HERE, ROOT, STORE, WORK, read, digest, table
from catalog import SEEDS, PRED
from resampling import Blocks, Macro, stats, time_sum, ratio, DRAWS, ENDPOINTS

BASE = HERE / "query_graph"
HOST = HERE / "inductive_kriging"
LOCAL = WORK / "query_graph"
ORIGINAL = WORK / "kriging_ig"
CPU = STORE / "partition"
MODES = ("separate", "no_feedback", "no_cross")
UNITS = ("raw", "lift")
TAGS = ("111", "attention")


def prediction(mode, unit, seed, refit):
    if mode == "original":
        return ORIGINAL / f"issued_{unit}_{seed}.npz"
    return (
        LOCAL
        / ("trained" if refit else "switched")
        / mode
        / f"issued_{unit}_{seed}.npz"
    )


def evidence(inventory=False):
    expected = ("training_lock.json", "predictions.csv", "query_checks.csv")
    if inventory and not all((BASE / p).is_file() for p in expected):
        return {"pending": [k for k in expected if not (BASE / k).is_file()]}
    lock = digest(BASE / "training_lock.json")
    meta = read(BASE / "training_lock.json")
    assert meta["selection"] == digest(HOST / "selection.csv")
    assert all(digest(ROOT / k) == v for k, v in meta["inputs"].items())
    assert lock == digest(LOCAL / "lock.json")
    assert meta["steps"] == 26000 and tuple(meta["seeds"]) == SEEDS
    files = {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in BASE.iterdir()
        if p.suffix in (".py", ".json", ".csv")
    }
    saved = {}
    fits = pd.read_csv(BASE / "fits.csv")
    assert len(fits) == 12 and not fits.duplicated(["mode", "method", "seed"]).any()
    source = digest(STORE / "references.npz")
    estimates = pd.read_csv(BASE / "predictions.csv")
    assert (
        len(estimates) == 24
        and not estimates.duplicated(["mode", "method", "seed", "refit"]).any()
    )
    for x in fits.itertuples():
        folder = LOCAL / x.mode / f"{x.method}_200_{x.seed}"
        assert x.lock == lock and digest(folder.parent / "lock.json") == lock
        assert x.weights == digest(folder / "weights.pt") and x.valid == digest(
            folder / "dev.npz"
        )
        assert x.curve == digest(folder / "curve.csv") and x.scale == 200
    for x in estimates.itertuples():
        assert x.mode in MODES and x.method in UNITS and x.seed in SEEDS
        parent = LOCAL / x.mode if x.refit else ORIGINAL
        assert x.weights == digest(parent / f"{x.method}_200_{x.seed}" / "weights.pt")
        assert x.driver == digest(BASE / "issue_directed.py") and x.layer == digest(
            BASE / "directed.py"
        )
        assert x.code == digest(HOST / "issue_ig.py") and x.references == source
        p = prediction(x.mode, x.method, x.seed, x.refit)
        assert x.predictions == digest(p) and x.origins == 2676 and x.sites == 150
        assert x.batch_seed == 251225 and x.scale == 200
        if x.mode == "separate":
            assert x.maximum < 0.005
        with np.load(p) as a:
            np.testing.assert_array_equal(
                a["order"], np.random.default_rng(251225).permutation(150)
            )
            assert all(
                a[name].shape == (2676, 150) and np.isfinite(a[name]).all()
                for name in ("full", "third")
            )
    for tag in TAGS:
        for seed in SEEDS:
            name = f"{tag}_{seed}"
            path = CPU / f"{name}.npz"
            record = read(path.with_suffix(".json"))
            args = record["args"]
            assert args["inputs"] == source and args["gpu"] == digest(PRED / path.name)
            assert args["code"] == digest(BASE / "partition.py") and args[
                "core"
            ] == digest(WORK / "core/wet_field.py")
            assert (
                args["infer"] == digest(HERE / "predict.py")
                and args["tag"] == tag
                and args["seed"] == seed
            )
            assert (
                record["sha"] == digest(path)
                and record["weights"] == read(PRED / f"{name}.json")["weights"]
            )
            with np.load(path) as a:
                np.testing.assert_array_equal(
                    a["order"], np.random.default_rng(251225).permutation(150)
                )
                assert all(
                    a[u].shape == (2676, 150, 7) and np.isfinite(a[u]).all()
                    for u in ("full", "third")
                )
            saved[name] = record
    return dict(programs=files, rechecks=saved)


def terms(panel):
    a = panel["original"]
    b = panel["no_cross"]
    c = panel["no_feedback"]
    d = panel["separate"]
    out = dict(
        cross_deletion=((d - c) + (b - a)) / 2,
        feedback_deletion=((d - b) + (c - a)) / 2,
        interaction=d - b - c + a,
        both_deletions=d - a,
    )
    np.testing.assert_allclose(
        out["cross_deletion"] + out["feedback_deletion"],
        out["both_deletions"],
        atol=1.0e-12,
    )
    out.update({k + "-original": panel[k] - a for k in MODES})
    return out


def zero_rmse(metric, error):
    ok = metric.observed[..., 0]
    np.testing.assert_array_equal(ok, np.isfinite(error))
    aggregate = time_sum(np.where(ok, error**2, 0.0), metric.blocks.t)
    v = np.sqrt(ratio(metric.expand(aggregate[..., None]), metric.count))
    values = metric.reduce(np.where(metric.keep, v, 0.0), None)[:, :, 0, 0]
    inside = metric.eligible[:, 0]
    direct = np.mean(np.sqrt(np.nanmean(error[:, inside] ** 2, axis=0)))
    np.testing.assert_allclose(values[0], direct, atol=1.0e-10)
    return values


def fields(path, sample):
    with np.load(path) as a:
        np.testing.assert_array_equal(sample["names"], a["names"])
        np.testing.assert_array_equal(sample["ts"], a["ts"])
        return [a[k].astype(float) for k in ("full", "third")]


def graph_scores(block, sample, target):
    metric = Macro(block, np.isfinite(target)[..., None], 120)
    cases = []
    c = []
    for unit in UNITS:
        for refit in (False, True):
            scores = {}
            for tag in ("original", *MODES):
                values = []
                for seed in SEEDS:
                    path = prediction(tag, unit, seed, refit)
                    f, g = fields(path, sample)
                    s = zero_rmse(metric, f - target)
                    t = zero_rmse(metric, g - target)
                    values.append(np.stack([s, t]))
                    cases.append(
                        dict(
                            refit=refit,
                            method=unit,
                            mode=tag,
                            seed=seed,
                            full=s[0, 0],
                            third=t[0, 0],
                            subset_change=t[0, 0] - s[0, 0],
                        )
                    )
                scores[tag] = np.mean(values, axis=0)
            for j, mode in enumerate(("two_way", "time")):
                group = {k: v[:, :, j] for k, v in scores.items()}
                group.update(terms(group))
                for label, idx in (("full", 0), ("third", 1), ("partition", None)):
                    combined = {
                        k: (v[1] - v[0] if idx is None else v[idx])
                        for k, v in group.items()
                    }
                    c.append(
                        stats(combined).assign(
                            method=unit, refit=refit, case=label, sampling=mode
                        )
                    )
    return pd.DataFrame(cases), pd.concat(c, ignore_index=True)


def anchors(block, sample, y):
    mask = np.isfinite(y)
    metric = Macro(block, mask, 120)
    detail = []
    scores = {}
    for tag in TAGS:
        for seed in SEEDS:
            with np.load(PRED / f"{tag}_{seed}.npz") as f:
                base = f["p"].astype(float)
            values = [base, *fields(CPU / f"{tag}_{seed}.npz", sample)]
            for key, v in zip(("gpu", "cpu", "third"), values):
                x = metric.evaluate(v - y)[:, :, 0, :]
                detail.append(
                    dict(
                        model=tag, mode=key, seed=seed, **dict(zip(ENDPOINTS, x[0, 0]))
                    )
                )
                scores.setdefault(tag + "_" + key, []).append(x)
    mean = {k: np.mean(v, axis=0) for k, v in scores.items()}
    for mode in ("gpu", "cpu", "third"):
        mean["contrast_" + mode] = mean["111_" + mode] - mean["attention_" + mode]
    for tag in (*TAGS, "contrast"):
        mean[tag + "_execution"] = mean[tag + "_cpu"] - mean[tag + "_gpu"]
        mean[tag + "_partition"] = mean[tag + "_third"] - mean[tag + "_cpu"]
    frames = []
    for im, m in enumerate(("two_way", "time")):
        for i, h in enumerate(ENDPOINTS):
            frames.append(
                stats({k: v[:, im, i] for k, v in mean.items()}).assign(
                    sampling=m, endpoint=h
                )
            )
    return pd.DataFrame(detail), pd.concat(frames, ignore_index=True)


def run(sample, y, folder, manifest):
    assert manifest["fixed"]["query_graph"] == evidence()
    block = Blocks(sample["ts"], sample["q"])
    assert block.draws == DRAWS
    data = y.astype(float)
    graph, change = graph_scores(block, sample, data[..., 0])
    detail, ci = anchors(block, sample, data)
    baseline = pd.read_csv(folder / "inductive_seed.csv")
    for unit in UNITS:
        for seed in SEEDS:
            row = graph[
                (graph.method == unit)
                & (graph["mode"] == "original")
                & (graph.seed == seed)
            ]
            for k, suffix in (("full", ""), ("third", "_third")):
                name = "ig_" + unit + suffix
                expected = baseline[
                    (baseline.model == name) & (baseline.seed == seed)
                ].now.item()
                np.testing.assert_allclose(row[k], expected, atol=1e-7, rtol=0)
    original = pd.read_csv(folder / "means.csv", dtype={"model": str})
    for name in TAGS:
        x = detail[(detail.model == name) & (detail["mode"] == "gpu")][ENDPOINTS].mean(
            0
        )
        old = original[(original.model == name) & (original.region == "all")][
            ENDPOINTS
        ].to_numpy()[0]
        np.testing.assert_allclose(x, old, atol=1.0e-7, rtol=0)
    for k, v in (
        ("query_graph_seed", graph),
        ("query_graph_ci", change),
        ("backend_seed", detail),
        ("backend_ci", ci),
    ):
        table(folder / f"{k}.csv", v)
    print("Checked direction, restrictions and execution changes", flush=True)
