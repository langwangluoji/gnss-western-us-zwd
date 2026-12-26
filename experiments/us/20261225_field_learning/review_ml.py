"""Re-score existing western ML systems at matched 2019 development origins on CPU.

Run from the repository root with the archived PyTorch environment and -B.
Use --write for immutable aggregate tables. No fitting or new-site outcomes.
"""

import argparse
import hashlib
import json
import os

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"

import numpy as np
import pandas as pd

from catalog import fit_directory, SEEDS
from dev_statistics import dev_data, get
from domain import HERE, ROOT, US, WORK, digest, dump, read, table
from resampling import Blocks, DRAWS, ENDPOINTS, endpoints, ratio, stats, time_sum

PLAN = HERE / "review_ml_plan.json"
ADAPTERS = ("cnn", "patch", "stgcn", "wave")
CORE = ("111", "attention", "base", "graph")
IG = ("ig", "separate", "no_feedback", "no_cross")
STEPS = 26000
REFERENCE = "111"


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def check_panel(obs, pred):
    if obs.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError("Expected a finite prediction at every scheduled query")
    return pred.astype(float) - obs.astype(float)


class StationScore:
    """Process a single lead at a time, keeping the block draws paired."""

    def __init__(self, blocks, valid):
        self.blocks = blocks
        self.valid = np.asarray(valid, dtype=bool)
        if self.valid.ndim != 3 or self.valid.shape[2] != 7:
            raise ValueError("Expected seven actual observation masks")
        self.count = time_sum(self.valid, blocks.t)

    def lead(self, error, h):
        if not np.array_equal(np.isfinite(error), self.valid[..., h]):
            raise ValueError("Model-dependent missingness")
        square = np.square(np.where(self.valid[..., h], error, 0), dtype=float)
        sums = time_sum(square, self.blocks.t)
        n = self.blocks.B @ self.count[..., h]
        per_site = np.sqrt(ratio(self.blocks.B @ sums, n))
        present = n > 0
        value = np.where(present, per_site, 0.0)
        weight = self.blocks.station
        return np.stack(
            [
                ratio((value * weight).sum(1), (present * weight).sum(1)),
                ratio(value.sum(1), present.sum(1)),
            ],
            axis=1,
        )

    def score(self, error):
        if error.shape == self.valid.shape[:2]:
            return self.lead(error, 0)[..., None]
        if error.shape != self.valid.shape:
            raise ValueError("Expected current time only or all seven leads")
        s = np.stack([self.lead(error[..., h], h) for h in range(7)], axis=-1)
        return endpoints(s)


def contrast_table(scores):
    frames = []
    for i, mode in enumerate(("two_way", "time")):
        for h, endpoint in enumerate(ENDPOINTS):
            active = {k: v[:, i, h] for k, v in scores.items() if h < v.shape[-1]}
            contrasts = {
                f"111-{k}": active[REFERENCE] - v
                for k, v in active.items()
                if k != REFERENCE
            }
            result = stats(contrasts, simultaneous=list(contrasts))
            frames.append(
                result.assign(
                    sampling=mode, endpoint=endpoint, family_size=len(contrasts)
                )
            )
    return pd.concat(frames, ignore_index=True)


def check_sources(ts, q, y, labels):
    audit = read(HERE / "sampling_audit.json")
    assert audit["group_overlap"] == 0
    assert audit["counts"] == digest(HERE / "sampling_counts.csv")
    assert audit["support"] == digest(HERE / "development_support.csv")
    for rel, sha in audit["inputs"].items():
        assert digest(ROOT / rel) == sha, rel
    base = read(WORK / "fit/lock.json")["inputs"]
    for family in ("inductive_kriging", "query_graph"):
        record = read(HERE / family / "training_lock.json")
        assert record["steps"] == STEPS and tuple(record["seeds"]) == SEEDS
        for rel, sha in record["inputs"].items():
            if rel in audit["inputs"]:
                assert sha == audit["inputs"][rel] == base[rel]
            else:
                assert digest(ROOT / rel) == sha
    counts = pd.read_csv(HERE / "sampling_counts.csv")
    used = counts.loc[counts.steps == STEPS]
    assert tuple(used.seed) == SEEDS and used.draws.eq(STEPS * 2).all()
    assert used["last"].max() < 429528 and used["first"].min() >= 403224
    assert (used[["reference_codes", "query_codes"]] == 908).all().all()
    assert (used[["ref_groups", "query_groups"]] == 891).all().all()
    assert len(ts) == 180 and q.shape[0] == 223 and len(labels) == 3
    ok = np.isfinite(y)
    assert ok.sum((0, 1)).tolist() == audit["cases"]
    assert ok.any(0).sum(0).tolist() == audit["sites"] == [211] * 7
    support = (
        pd.read_csv(HERE / "development_support.csv").set_index("layout").loc[labels]
    )
    assert support.slots.eq(182).all() and support.issues.eq(180).all()
    family = pd.read_csv(HERE / "inductive_kriging/selection.csv")
    choices = family.loc[family.selected].set_index("method").scale.to_dict()
    assert choices == {"lift": 200, "raw": 200}
    old = US / "20261218_v57_frozen"
    assert read(old / "freeze.json")["hashes"]["cnn57.py"] == digest(old / "cnn57.py")
    return dict(
        years=[2016, 2017, 2018],
        updates=STEPS,
        draws_per_fit=STEPS * 2,
        fitting_codes=908,
        physical_groups=891,
        overlap=0,
        last_label_utc_hour=int(used["last"].max()),
        audit=digest(HERE / "sampling_audit.json"),
    )


def archived(tag, seed, ts, all_labels, indices, y, weights):
    error, check = get(tag, seed, ts, all_labels)
    folder = fit_directory(tag, seed)
    if tag in ("111", "attention"):
        info = read(folder / "receipt.json")
        expected = info["weights"]
        assert info["arm"] == tag and info["seed"] == seed
    else:
        csv = pd.read_csv(US / "20261217_v48_joint/manifest.csv")
        row = csv.set_index(["arm", "seed"]).loc[(tag, seed)]
        expected = row.weights
        assert row.low_errors == check
    assert (
        json.loads((folder / "log.jsonl").read_text().splitlines()[-1])["step"] == STEPS
    )
    assert digest(folder / "final.pt") == expected
    assert np.array_equal(
        np.isfinite(error[indices]),
        np.broadcast_to(np.isfinite(y), error[indices].shape),
    )
    weights[f"{tag}_{seed}"] = dict(weights=expected, error_archive=check)
    return error[indices]


def reconstruction(tag, seed, labels, y, weights):
    mode, method = tag.rsplit("_", 1)
    root = WORK / "kriging_ig" if mode == "ig" else WORK / "query_graph" / mode
    source = HERE / ("inductive_kriging" if mode == "ig" else "query_graph")
    f = root / f"{method}_200_{seed}"
    meta = read(f / "record.json")
    assert (
        meta["lock"]
        == digest(root / "lock.json")
        == digest(source / "training_lock.json")
    )
    assert meta["seed"] == seed and meta["method"] == method and meta["scale"] == 200
    assert meta["steps"] == STEPS and meta["latest"] < 429528
    assert meta["parameters"] == 21656
    assert meta["weights"] == digest(f / "weights.pt")
    assert meta["valid"] == digest(f / "dev.npz")
    fit = pd.read_csv(source / "fits.csv")
    if mode != "ig":
        fit = fit.loc[fit["mode"] == mode]
    row = fit.set_index(["method", "scale", "seed"]).loc[(method, 200, seed)]
    assert row.weights == meta["weights"] and row.valid == meta["valid"]
    with np.load(f / "dev.npz") as data:
        p = data["p"]
    assert p.shape == (3, *y.shape[:2])
    assert [r["layout"] for r in meta["development"]] == labels
    errors = []
    for r, pred in zip(meta["development"], p):
        e = check_panel(y[..., 0], pred)
        use = np.isfinite(e).any(0)
        assert use.sum() == r["sites"] and np.isfinite(e).sum() == r["records"]
        np.testing.assert_allclose(
            np.sqrt(np.nanmean(e[:, use] ** 2, 0)).mean(), r["rmse"], atol=1e-9, rtol=0
        )
        errors.append(e)
    weights[f"{tag}_{seed}"] = dict(
        weights=meta["weights"], prediction_archive=meta["valid"]
    )
    return np.stack(errors)


def compact(tag, seed, ts, q, labels, y, predict, weights, params):
    if tag != "cnn":
        old = pd.read_csv(US / "20261218_v58_transfer/weights.csv").set_index("model")
        assert old.loc[f"{tag}/cnn_{seed}.pt", "steps"] == STEPS
    model, sha = predict.load(tag, seed, device="cpu")
    assert sum(p.numel() for p in model.parameters()) == params[tag]
    errors, hashes = [], {}
    for i, (layout, sample) in enumerate(predict.development()):
        assert labels[i] == layout and sample["g"].shape == (182, 8)
        np.testing.assert_array_equal(sample["ts"], ts)
        np.testing.assert_array_equal(sample["q"], q)
        assert (
            set(sample) == {"g", "q", "z", "ts", "start"}
            and sample["z"].shape[1] == 182
        )
        p = predict.infer(model, tag, sample, device="cpu")[0]
        errors.append(check_panel(y, p))
        hashes[layout] = fingerprint(p)
    assert len(errors) == len(labels)
    weights[f"{tag}_{seed}"] = dict(weights=sha, float32_predictions=hashes)
    return np.stack(errors)


def run(write=False):
    import predict
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = read(PLAN)
    assert tuple(plan["all_leads"]) == CORE + ADAPTERS
    assert tuple(plan["current_only"]) == tuple(
        f"{m}_{u}" for m in IG for u in ("raw", "lift")
    )
    ts, q, y, all_labels = dev_data()
    indices = [i for i, k in enumerate(all_labels) if k.endswith("_0.2")]
    labels = [all_labels[i] for i in indices]
    training = check_sources(ts, q, y, labels)
    blocks = Blocks(ts, q)
    assert blocks.records() == read(HERE / "development_statistics.json")["blocks"]
    metric = StationScore(blocks, np.isfinite(y))
    profiles = pd.read_csv(HERE / "network_profiles.csv", dtype={"model": str})
    params = profiles.set_index("model").allocated.to_dict()
    weights, results, members, means = {}, {}, [], []
    for tag in plan["all_leads"] + plan["current_only"]:
        draws = []
        for seed in SEEDS:
            if tag in CORE:
                errors = archived(tag, seed, ts, all_labels, indices, y, weights)
            elif tag in ADAPTERS:
                errors = compact(tag, seed, ts, q, labels, y, predict, weights, params)
            else:
                errors = reconstruction(tag, seed, labels, y, weights)
                params[tag] = 21656
            for layout, error in zip(labels, errors, strict=True):
                score = metric.score(error)
                draws.append(score)
                members.append(
                    dict(
                        model=tag,
                        seed=seed,
                        layout=layout,
                        **dict(zip(ENDPOINTS, score[0, 0])),
                    )
                )
        assert len(draws) == 6
        results[tag] = np.mean(draws, axis=0)
        value = results[tag][0, 0]
        means.append(
            dict(model=tag, parameters=int(params[tag]), **dict(zip(ENDPOINTS, value)))
        )
        print(tag, np.round(value, 4), flush=True)
    ci = contrast_table(results)
    assert ci.valid_draws.eq(DRAWS).all()
    old = pd.read_csv(HERE / "development_ci.csv").set_index(
        ["name", "sampling", "endpoint"]
    )
    for item in ci.itertuples():
        key = (item.name, item.sampling, item.endpoint)
        if item.name[4:] in CORE and item.endpoint in ("now", "h6", "future"):
            prior = old.loc[key]
            np.testing.assert_allclose(
                [item.estimate, item.lo, item.hi],
                [prior.estimate, prior.lo, prior.hi],
                atol=1e-9,
                rtol=0,
            )
    if write:
        outputs = {}
        for suffix, frame in (
            ("members", pd.DataFrame(members)),
            ("means", pd.DataFrame(means)),
            ("ci", ci),
        ):
            path = HERE / f"review_ml_{suffix}.csv"
            table(path, frame)
            outputs[path.name] = digest(path)
        sources = [
            PLAN,
            HERE / "review_ml.py",
            HERE / "predict.py",
            HERE / "dev_statistics.py",
            HERE / "resampling.py",
            HERE / "network_profiles.csv",
            HERE / "portable.py",
            US / "20261218_v57_frozen/cnn57.py",
            US / "20261218_v58_transfer/compare58.py",
        ]
        dump(
            HERE / "review_ml_record.json",
            dict(
                training=training,
                year=2019,
                reference_slots=182,
                layouts=labels,
                origins=len(ts),
                registered=len(q),
                seeds=SEEDS,
                valid=np.isfinite(y).sum((0, 1)).tolist(),
                sites=np.isfinite(y).any(0).sum(0).tolist(),
                blocks=blocks.records(),
                device="cpu",
                threads=torch.get_num_threads(),
                torch=str(torch.__version__),
                numpy=np.__version__,
                pandas=pd.__version__,
                sources={f.relative_to(ROOT).as_posix(): digest(f) for f in sources},
                fits=weights,
                outputs=outputs,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
