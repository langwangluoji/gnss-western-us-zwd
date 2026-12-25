"""Paired 2019 development results. Keep fitted seeds and masks separate."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd

from domain import HERE, STORE, GF, read, table, dump, digest
from resampling import (
    Blocks,
    Macro,
    endpoints,
    ENDPOINTS,
    DRAWS,
    stats,
    differences,
    ratio,
)
from catalog import DEVS, SEEDS, TRAINED, fit_directory, contrasts


def dev_data():
    contract = read(GF / "tongji_v3/formal_01/contract.json")
    data = GF / "data_v1"
    ts = np.asarray(contract["origins"])
    origin = int(np.load(data / "hours.npy")[0])
    assert ts.min() >= 429528 and ts.max() + 6 < 438288 and len(ts) == 180
    geometry = np.load(data / "geometry.npz")
    q = geometry["dev"]
    metadata = pd.read_csv(data / "split.csv", dtype={"station": str})
    for role in ("train", "dev"):
        rows = metadata[metadata.role == role]
        np.testing.assert_array_equal(geometry[role + "_ids"], rows.station.values)
        np.testing.assert_allclose(
            geometry[role][:, :2] * 1e6, rows[["x", "y"]].values, rtol=1e-6, atol=0.15
        )
    assert set(metadata.loc[metadata.role == "dev", "physical_group"]).isdisjoint(
        metadata.loc[metadata.role == "train", "physical_group"].iloc[
            contract["split"]["fit"]
        ]
    )
    truth = np.load(data / "dev.npy", mmap_mode="r")[
        ts[:, None] - origin + np.arange(7), :, 0
    ].transpose(0, 2, 1)
    return ts, q, truth, list(contract["split"]["layouts"])


def get(name, seed, ts, labels):
    f = fit_directory(name, seed) / "errors.npz"
    sha = digest(f)
    if name in TRAINED:
        record = read(f.with_name("receipt.json"))
        assert record["steps"] == 26000 and sha == record["dev"]
        assert record["lock"] == digest(f.parent.parent / "lock.json")
        if name == "111":
            assert (
                record["replay_max_mm"] == 0
                and record["weights"] == record["archive_weights"]
            )
    if name == "trees":
        assert sha == read(STORE / f"predicted/trees_{seed}.json")["dev"]
    with np.load(f) as v:
        e = v["errors"]
        np.testing.assert_array_equal(v["origins"], ts)
        np.testing.assert_array_equal(v["layouts"], labels)
        assert e.shape == (9, 180, 223, 7)
    return e, sha


def direct(a):
    valid = np.isfinite(a)
    ss = np.nansum(np.square(a, dtype=np.float64), axis=1)
    rmse = np.sqrt(ratio(ss, valid.sum(1)))
    return endpoints(np.nanmean(rmse, axis=1))


def evaluate(names, draws, write):
    ts, q, y, labels = dev_data()
    observed = np.isfinite(y)
    block = Blocks(ts, q, draws=draws)
    macro = Macro(block, observed, 1)
    density = np.array([int(round(float(k.split("_")[-1]) * 100)) for k in labels])
    used = np.flatnonzero(density == 20)
    metrics = []
    results = {}
    compact = []
    hashes = {}
    begin = monotonic()
    for name in names:
        values = []
        checks = []
        for seed in SEEDS:
            error, h = get(name, seed, ts, labels)
            hashes[f"{name}_{seed}"] = h
            assert (np.isfinite(error) == observed[None]).all()
            means = direct(error)
            for layout, d, row in zip(labels, density, means):
                metrics.append(
                    dict(
                        model=name,
                        layout=layout,
                        density=d,
                        seed=seed,
                        **dict(zip(ENDPOINTS, row)),
                    )
                )
            for ix in used:
                checks.append(macro.evaluate(error[ix])[:, :, 0, :])
            values.append(means)
        scores = np.stack(values)
        b = np.mean(checks, axis=0)
        np.testing.assert_allclose(
            b[0, 0], scores[:, used, :].mean((0, 1)), atol=1e-9, rtol=0
        )
        results[name] = b
        for d in (10, 20, 40):
            a = scores[:, density == d].mean(1)
            row = a.mean(0)
            compact.append(
                dict(
                    model=name,
                    density=d,
                    **dict(zip(ENDPOINTS, row)),
                    now17=a[0, 0],
                    now42=a[1, 0],
                    future17=a[0, -1],
                    future42=a[1, -1],
                )
            )
        print(
            name,
            np.round(b[0, 0, [0, 6, 7]], 4),
            round(monotonic() - begin, 1),
            flush=True,
        )
    change = differences(results, contrasts())
    confidence = []
    if change:
        for mode, m in enumerate(("two_way", "time")):
            for k in [0, 6, 7]:
                confidence.append(
                    stats({n: a[:, mode, k] for n, a in change.items()}).assign(
                        sampling=m, endpoint=ENDPOINTS[k], density=20
                    )
                )
    df = pd.DataFrame(compact)
    diffs = []
    for d, group in df.groupby("density"):
        raw = {
            row.model: np.array([getattr(row, k) for k in ENDPOINTS])
            for row in group.itertuples()
        }
        for name, v in differences(raw, contrasts()).items():
            diffs.append(dict(name=name, density=d, **dict(zip(ENDPOINTS, v))))
    if write:
        assert draws == DRAWS and names == DEVS
        table(HERE / "development_detail.csv", pd.DataFrame(metrics))
        table(HERE / "development_means.csv", df)
        table(HERE / "development_differences.csv", pd.DataFrame(diffs))
        table(HERE / "development_ci.csv", pd.concat(confidence, ignore_index=True))
        dump(
            HERE / "development_statistics.json",
            dict(
                mask=observed.sum((0, 1)).tolist(),
                eligible=macro.eligible.sum(0).tolist(),
                inputs=hashes,
                blocks=block.records(),
            ),
        )
    if confidence:
        print(
            confidence[0][["name", "estimate", "lo", "hi"]]
            .head(8)
            .to_string(index=False)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        evaluate(("111", "110", "attention", "base", "graph"), 128, False)
    else:
        evaluate(DEVS, DRAWS, True)
