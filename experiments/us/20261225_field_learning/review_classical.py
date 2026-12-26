"""Matched instantaneous controls for the 2019 development sample.

Run with OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=OMP_NUM_THREADS=1.
python -B experiments/us/20261225_field_learning/review_classical.py --write

No fitting or new-location data. Use the issue bin only in each geometric
control and reuse the archived 26,000-step graph errors at that same bin.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from dev_statistics import dev_data, get
from domain import GF, HERE, ROOT, WORK, digest, dump, read, table
from geostatistics import MODELS, audit, solve
from resampling import Blocks, DRAWS, Macro, ratio, stats, time_sum


COUNTS = (91, 182, 363)
SEEDS = (17, 42)
FAMILY = ("kriging", "kriging_raw", "idw", "idw_raw")
DATA = GF / "data_v1"
CONTRACT = GF / "tongji_v3/formal_01/contract.json"


def check_inputs():
    """Check local training/development file identity against the graph lock."""
    lock = read(WORK / "fit/lock.json")["inputs"]
    sources = {}
    for p in (
        CONTRACT,
        *(
            DATA / f
            for f in ("geometry.npz", "train.npy", "dev.npy", "hours.npy", "split.csv")
        ),
    ):
        k = p.relative_to(ROOT).as_posix()
        a = digest(p)
        if a != lock[k]:
            raise ValueError(f"Graph input no longer matches the training record: {k}")
        sources[k] = a
    return sources


def score(errors, macro):
    """Lead zero only. The same blocked samples apply to all layout/fit scores."""
    observed = macro.observed[:, :, 0]
    if errors.shape != observed.shape or not np.array_equal(
        np.isfinite(errors), observed
    ):
        raise ValueError("Development mask mismatch")
    ss = np.square(np.where(observed, errors, 0), dtype=np.float64)
    # Keep a singleton lead axis for the common eligibility and weight code.
    per_block = time_sum(ss[:, :, None], macro.blocks.t)
    station = np.sqrt(ratio(macro.expand(per_block), macro.count))
    result = macro.reduce(np.where(macro.keep, station, 0), None)[:, :, 0, 0]
    direct = np.sqrt(
        ss.sum(0)[macro.eligible[:, 0]] / observed.sum(0)[macro.eligible[:, 0]]
    )
    np.testing.assert_allclose(result[0], direct.mean(), rtol=0, atol=1e-10)
    return result


def compare(scores, n):
    """Graph minus each control, with the four specified simultaneous comparisons."""
    out = []
    for j, method in enumerate(("two_way", "time")):
        differences = {k: scores["111"][:, j] - scores[k][:, j] for k in MODELS}
        tests = stats(differences, list(FAMILY) if n == 182 and j == 0 else None)
        out.append(
            tests.rename(columns={"name": "control"}).assign(
                references=n, sampling=method, first="111", endpoint="now"
            )
        )
    return pd.concat(out, ignore_index=True)


def run(write=False):
    inputs = check_inputs()
    controls = read(HERE / "development_statistics.json")
    original = pd.read_csv(HERE / "development_detail.csv", dtype={"model": str})
    original = original.loc[original.model == "111"].set_index(["layout", "seed"])
    support = pd.read_csv(HERE / "development_support.csv").set_index("layout")
    split = read(CONTRACT)["split"]
    issues, q, y, layouts = dev_data()
    truth = y[..., 0].astype(float)
    assert len(issues) == 180 and len(layouts) == 9 and len(q) == 223
    assert issues.min() >= 429528 and issues.max() < 438288
    assert np.isfinite(truth).sum() == controls["mask"][0] == 33214
    blocks = Blocks(issues, q, draws=DRAWS)
    assert blocks.records() == controls["blocks"]
    macro = Macro(blocks, np.isfinite(truth[:, :, None]), 1)
    assert macro.eligible.sum() == controls["eligible"][0] == 211
    graph = {}
    for seed in SEEDS:
        errors, sha = get("111", seed, issues, layouts)
        assert sha == controls["inputs"][f"111_{seed}"]
        graph[seed] = errors[..., 0].copy()
        inputs[f"111_{seed}_errors"] = sha
        del errors
    with np.load(DATA / "geometry.npz") as g:
        terrain = g["train"].astype(float)
    hours = np.load(DATA / "hours.npy")
    idx = issues - int(hours[0])
    np.testing.assert_array_equal(hours[idx], issues)
    train = np.load(DATA / "train.npy", mmap_mode="r")
    scores = defaultdict(list)
    detail = []
    audit_error = []
    for i, layout in enumerate(layouts):
        ref = np.asarray(split["layouts"][layout])
        n = len(ref)
        assert n in COUNTS and n == len(np.unique(ref)) == support.loc[layout, "slots"]
        assert set(ref).issubset(split["fit"])
        # Only the current reference ZWD channel enters solve. Truth is used below.
        obs = train[idx[:, None], ref, 0].astype(float)
        assert np.isfinite(obs).sum(1).min() >= 24 and not np.isinf(obs).any()
        expected = support.loc[layout, ["reports_min", "reports_median", "reports_max"]]
        np.testing.assert_array_equal(
            np.quantile(np.isfinite(obs).sum(1), (0, 0.5, 1)), expected
        )
        g = terrain[ref]
        predictions, _ = solve(g, q.astype(float), obs)
        audit_error.append(audit(g, q.astype(float), obs, predictions))
        for model in ("111", *MODELS):
            for seed in SEEDS if model == "111" else (None,):
                err = graph[seed][i] if seed is not None else predictions[model] - truth
                result = score(err, macro)
                if seed is not None:
                    np.testing.assert_allclose(
                        result[0, 0],
                        original.loc[(layout, seed), "now"],
                        rtol=0,
                        atol=1e-9,
                    )
                scores[n, model].append(result)
                detail.append(
                    dict(
                        layout=layout,
                        references=n,
                        model=model,
                        seed=seed if seed is not None else "fixed",
                        now=result[0, 0],
                    )
                )
        print("Checked", layout, flush=True)
    summary, intervals = [], []
    for n in COUNTS:
        paired = {}
        for model in ("111", *MODELS):
            fits = scores[n, model]
            assert len(fits) == (6 if model == "111" else 3)
            paired[model] = np.mean(fits, axis=0)
            summary.append(
                dict(
                    references=n,
                    model=model,
                    now=paired[model][0, 0],
                    layouts=3,
                    seeds=2 if model == "111" else 0,
                    issues=len(issues),
                    sites=int(macro.eligible.sum()),
                    records=int(macro.observed.sum()),
                )
            )
        intervals.append(compare(paired, n))
    frames = dict(
        detail=pd.DataFrame(detail),
        means=pd.DataFrame(summary),
        ci=pd.concat(intervals, ignore_index=True),
    )
    print(frames["means"].to_string(index=False))
    print(
        frames["ci"]
        .query("references == 182 and sampling == 'two_way'")
        .to_string(index=False)
    )
    if write:
        manifest = dict(
            sample="Retrospective development, CAS_AIR 2019, lead zero, millimetres.",
            controls="geostatistics.solve as published, with the original distance ordering. "
            "All current references for IDW, 24 nearest for ordinary kriging. "
            "Raw means no lift. Other estimates use the 2.2 km exponential lift.",
            graph="Archived 111 after 26,000 updates. Two overlapping 336 h windows.",
            metric="Station-macro RMSE for each fit and layout, then unweighted mean. "
            "Controls deterministic, one estimate per layout.",
            comparison="111 minus control in mm. Negative favours the graph. "
            "Pointwise paired percentile intervals at 95% for all entries. "
            "Separate exploratory simultaneous 95% intervals for the four "
            "IDW and kriging contrasts at 182 references, two-way only. "
            "No adjustment across other experiments or post-selection.",
            family=list(FAMILY),
            blocks=blocks.records(),
            augmented_system_max_error_mm=float(max(audit_error)),
            inputs=inputs,
            code_and_checks={
                f: digest(HERE / f)
                for f in (
                    Path(__file__).name,
                    "test_review_classical.py",
                    "catalog.py",
                    "geostatistics.py",
                    "dev_statistics.py",
                    "domain.py",
                    "resampling.py",
                    "development_statistics.json",
                    "development_support.csv",
                    "development_detail.csv",
                )
            },
            software=dict(
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__
            ),
            outputs={},
        )
        for name, frame in frames.items():
            path = HERE / f"review_classical_{name}.csv"
            table(path, frame)
            manifest["outputs"][path.name] = digest(path)
        dump(HERE / "review_classical_check.json", manifest)
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
