"""Prepare unconditional increment diagnostics without opening any verifying records."""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.spatial.distance import pdist

from domain import HERE, STORE, inputs, digest, dump, read
from catalog import SEEDS, PRED
from assess_law import build, fitted_ml, BASE
from field_law import laws, pair

ROOT = STORE / "pair_correlations"
METHODS = (
    "neural",
    "stationary",
    "mixture",
    "stationary_innovation",
    "innovation",
    "local_ml",
    "support_ml",
    "broad_ml",
    "field_ml",
)
LEADS = (0, 6)


def geometry(q):
    left, right = np.triu_indices(len(q), 1)
    d = pdist(q[:, :2].astype(float)) * 1000
    gap = 3000 * np.abs(q[left, 2].astype(float) - q[right, 2].astype(float))
    assert d.min() > 0 and d.max() <= 5000
    return left, right, d, gap


def same_time(rep, h):
    lower, spatial, factors = rep
    if spatial is None:
        assert factors is not None
        f = factors[:, h]
        matrix = f @ f.T
        np.fill_diagonal(matrix, 1.0)
    elif h == 0:
        matrix = spatial[0]
    else:
        u = lower[:, h].T
        matrix = np.einsum("ki,kj,kij->ij", u, u, spatial, optimize=True)
    np.testing.assert_allclose(np.diag(matrix), 1.0, atol=1.0e-11, rtol=1.0e-11)
    return matrix


def prepare(sample, forecast, output, subset=None):
    q = sample["q"].astype(float)
    g = sample["g"].astype(float)
    obs = np.isfinite(sample["z"][sample["ts"] - int(sample["start"])])
    lookup = build(g, q, obs, fitted_ml())
    a, b, _, _ = geometry(q)
    with np.load(forecast) as p:
        f, r = p["f"], p["r"]
    assert f.shape[:-1] == r.shape == (len(obs), len(q), 7)
    idx = np.arange(len(obs)) if subset is None else np.asarray(subset)
    shape = (len(idx), len(LEADS), len(METHODS), len(a))
    if output is None:
        series = np.empty(shape, dtype="f4")
    else:
        series = np.lib.format.open_memmap(output, mode="w+", dtype="f4", shape=shape)
    worst = 0.0
    t = monotonic()
    for n, i in enumerate(idx):
        fi, ri = f[i].astype(float), r[i].astype(float)
        models = laws(fi, ri, lookup(i), BASE["temporal_1"])
        for j, h in enumerate(LEADS):
            for k, name in enumerate(METHODS):
                rep = models[name]
                matrix = same_time(rep, h)
                val = matrix[a, b]
                assert np.max(np.abs(val)) < 1.0
                series[n, j, k] = val
                if n < 3 or (n + 1) % 200 == 0:
                    direct = pair(rep[0], a, h, b, h, *rep[1:])
                    np.testing.assert_allclose(val, direct, atol=1.0e-12, rtol=1.0e-12)
                    worst = max(worst, float(np.max(np.abs(series[n, j, k] - direct))))
        if (n + 1) % 400 == 0:
            print(n + 1, round(monotonic() - t, 2), flush=True)
    if output is not None:
        series.flush()
    assert worst < 5.0e-8
    return dict(shape=shape, max_error=worst)


def cached(seed):
    path = ROOT / f"{seed}.npy"
    rec = read(path.with_suffix(".json"))
    assert digest(path) == rec["data"]
    assert digest(PRED / f"continued_{seed}.npz") == rec["forecast"]
    assert tuple(rec["methods"]) == METHODS
    return np.load(path, mmap_mode="r")


def run(smoke):
    assert not (STORE / "verification").exists()
    sample = inputs()
    ROOT.mkdir(exist_ok=True, parents=True)
    manifest = []
    for seed in SEEDS:
        path = ROOT / f"{seed}.npy"
        receipt = path.with_suffix(".json")
        source = PRED / f"continued_{seed}.npz"
        assert digest(source) == read(source.with_suffix(".json"))["data"]
        if smoke:
            print(
                prepare(
                    sample,
                    source,
                    None,
                    [0, 1, 2, 100, 200, 550, 700, 1180, 2390, 2660],
                )
            )
            continue
        if not receipt.is_file():
            partial = path.with_suffix(".partial.npy")
            info = prepare(sample, source, partial)
            if path.exists():
                assert digest(path) == digest(partial)
            partial.replace(path)
            dump(
                receipt,
                dict(
                    **info,
                    methods=METHODS,
                    seed=seed,
                    data=digest(path),
                    forecast=digest(source),
                    code=digest(Path(__file__)),
                    reference=read(HERE / "reference_snapshot.json")["packed"],
                    model=digest(HERE / "likelihood_fit.json"),
                ),
            )
        rec = read(receipt)
        assert rec["code"] == digest(Path(__file__))
        assert list(cached(seed).shape) == rec["shape"]
        manifest.append(rec)
        print(seed, rec["data"], rec["max_error"], flush=True)
    if not smoke:
        dump(HERE / "pair_cache.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
