"""Gradient-boosted kriging residuals from contemporaneous and historical references.

The training sampler and exclusions are shared with the graph. A separate tree
ensemble predicts each horizon. No target-site measurements enter any feature.
"""

import argparse
from time import monotonic
import numpy as np
import xgboost as xgb

from domain import HERE, STORE, GF, dump, read, digest, inputs
from geostatistics import spatial_inputs, FILE
from ties import top, policy

HOME = STORE / "trees"
BASE = GF / "data_v1"
PLAN = GF / "tongji_v3/formal_01/contract.json"
NDRAWS = 52000
SEEDS = (17, 42)
NTHREADS = 4
ROUNDS = 300
TYPES = ("level", "dx", "dy", "height", "km")
LAGS = (1, 3, 6, 12, 24, 48, 72, 168, 336)
WINDOWS = (6, 24, 72, 168, 336)
FEATURES = (
    [
        "kriging",
        "raw_kriging",
        "kriging_sd",
        "support",
        "sin_hour",
        "cos_hour",
        "sin_year",
        "cos_year",
    ]
    + ["x", "y", "alt", "slope_e", "slope_n", "rough", "dheight", "coast"]
    + [f"nn{k}_{t}" for k in range(1, 5) for t in TYPES]
    + [
        f"radius{k}_{v}"
        for k in (25, 75, 175)
        for v in ("wet", "raw", "sd", "x", "y", "z", "sx", "sy", "sz", "count")
    ]
    + [f"lag{k}_{m}" for k in LAGS for m in ("change", "spread", "present")]
    + [f"hist{k}_{m}" for k in WINDOWS for m in ("change", "spread", "present")]
)


def params(seed):
    return dict(
        objective="reg:squarederror",
        tree_method="hist",
        device="cpu",
        seed=seed,
        nthread=NTHREADS,
        learning_rate=0.065,
        max_depth=8,
        max_bin=256,
        min_child_weight=48,
        reg_lambda=12,
        subsample=0.8,
        colsample_bytree=0.85,
    )


class Mapping:
    def __init__(self, sites, queries):
        self.g = sites.astype(float)
        self.q = queries.astype(float)
        self.cov, self.d, self.height, self.lift = spatial_inputs(self.g, self.q)

    def features(self, z, idx, sites, query, hour, preference=None):
        """idx is the last supplied observation row. Positive future lags are impossible."""
        sites = sites[np.isfinite(z[idx, sites])]
        n = min(24, len(sites))
        if n == 0:
            return None
        dx = self.d[query[:, None], sites]
        take = top(dx, n, preference)
        ids = sites[take]
        km = np.take_along_axis(dx, take, axis=1)
        k = np.exp(-km / 250)
        system = self.cov[ids[:, :, None], ids[:, None, :]]
        sol = np.linalg.solve(system, np.stack([k, np.ones_like(k)], -1))
        a, b = sol[..., 0], sol[..., 1]
        adjust = (1 - a.sum(1, keepdims=True)) / b.sum(1, keepdims=True)
        w = a + b * adjust
        scale = self.lift[query[:, None], ids]
        current = z[idx, sites].astype(float)
        value = current[take]
        corrected = value * scale
        kg = (w * corrected).sum(1)
        raw = (w * value).sum(1)
        sd = np.sqrt(np.maximum(0, 1 - (w * k).sum(1) + adjust[:, 0]))
        q = self.q[query]
        delta = self.g[ids, :3] - q[:, None, :3]
        x = delta[..., 0] * 1000
        y = delta[..., 1] * 1000
        altitude = delta[..., 2] * 3
        cyc = np.array(
            [
                f((hour % p) * (2 * np.pi / p))
                for p in (24, 8766)
                for f in (np.sin, np.cos)
            ]
        )
        res = [kg, raw, sd, np.full(len(q), len(sites)), np.tile(cyc, (len(q), 1)), q]
        for j in range(4):
            if j < n:
                res.extend([a[:, j] for a in (corrected, x, y, altitude, km)])
            else:
                res.append(np.full((len(q), 5), np.nan))
        for radius in (25, 75, 175):
            mass = 1 / (1 + (km / radius) ** 2) ** 1.7
            mass /= mass.sum(1, keepdims=True)
            mean = (mass * corrected).sum(1)
            diff = corrected - mean[:, None]
            dev = mass * diff
            res.extend([mean, (mass * value).sum(1), np.sqrt((dev * diff).sum(1))])
            res.extend([(mass * v).sum(1) for v in (x, y, altitude)])
            res.extend([(dev * v).sum(1) for v in (x, y, altitude)])
            res.append(1 / (mass * mass).sum(1))
            if radius == 75:
                local = mass
        # Histories are gathered only for the allowed, currently measured sites.
        hist = z[max(0, idx - 336) : idx + 1, sites].astype(float)
        raw_lag = np.full((len(LAGS), len(sites)), np.nan)
        good = np.array(LAGS) < len(hist)
        raw_lag[good] = hist[-1 - np.array(LAGS)[good]]
        delta_lag = current - raw_lag
        absolute = np.where(np.isfinite(delta_lag), delta_lag, 0)
        present = np.isfinite(delta_lag)
        support = (local * present[:, take]).sum(2)
        first = (local * absolute[:, take] * scale).sum(2)
        second = (local * (absolute[:, take] * scale) ** 2).sum(2)
        avg = first / np.maximum(support, 1e-8)
        var = second / np.maximum(support, 1e-8) - avg * avg
        res.append(
            np.stack([avg, np.sqrt(np.maximum(0, var)), support], axis=-1)
            .transpose(1, 0, 2)
            .reshape(len(q), -1)
        )
        prior = hist[:-1][::-1]
        periods = np.minimum(np.array(WINDOWS), len(prior))
        count = np.isfinite(prior).cumsum(axis=0)[periods - 1]
        sums = np.nan_to_num(prior, nan=0.0).cumsum(axis=0)[periods - 1]
        squares = np.nan_to_num(prior**2, nan=0.0).cumsum(axis=0)[periods - 1]
        priorm = sums / np.maximum(1, count)
        priorsd = np.sqrt(np.maximum(0, squares / np.maximum(1, count) - priorm**2))
        coverage = count / np.asarray(WINDOWS)[:, None]
        hist_weight = local * (count[:, take] > 0)
        hist_weight /= np.maximum(1e-8, hist_weight.sum(2, keepdims=True))
        diffs = (hist_weight * (current - priorm)[:, take] * scale).sum(2)
        spread = (hist_weight * priorsd[:, take] * scale).sum(2)
        avail = (local * coverage[:, take]).sum(2)
        res.append(
            np.stack([diffs, spread, avail], axis=-1)
            .transpose(1, 0, 2)
            .reshape(len(q), -1)
        )
        features = np.column_stack(res).astype("f4")
        assert (
            features.shape == (len(q), len(FEATURES))
            and np.isfinite(features[:, 0]).all()
        )
        return features


def training_data(seed, limit=NDRAWS):
    pack = np.load(BASE / "geometry.npz")
    g = pack["train"]
    groups = pack["train_groups"]
    z = np.load(BASE / "train.npy", mmap_mode="r")[:, :, 0]
    start = int(np.load(BASE / "hours.npy")[0])
    sampler = GF / f"refinement_v4_backbone/samples_{seed}.npz"
    fit = read(PLAN)["split"]["fit"]
    with np.load(sampler) as arr:
        ctx, q, ts, hole, hq = [
            arr[k][:limit]
            for k in ("context", "query", "issues", "hole_apply", "hole_query")
        ]
    assert (
        len(q) == limit
        and q.shape[1] == 64
        and ts.min() >= start + 167
        and ts.max() + 6 < 429528
    )
    assert np.isin(q, fit).all() and np.isin(ctx.nonzero()[1], fit).all()
    mapping = Mapping(g, g)
    x = np.empty((limit * 64, len(FEATURES)), dtype="f4")
    y = np.empty((limit * 64, 7), dtype="f4")
    n = 0
    skipped = 0
    progress = monotonic()
    for i, hour in enumerate(ts):
        c = np.flatnonzero(ctx[i])
        if hole[i]:
            keep = np.linalg.norm(g[c, :2] - g[q[i, hq[i]], :2], axis=1) >= 0.1
            if keep.any():
                c = c[keep]
        assert not np.isin(groups[q[i]], groups[c]).any()
        index = int(hour) - start
        row = mapping.features(z, index, c, q[i], hour)
        if row is None:
            skipped += 1
            continue
        x[n : n + 64] = row
        y[n : n + 64] = z[index : index + 7, q[i]].T - row[:, :1]
        n += 64
        if (i + 1) % 5000 == 0:
            print("features", seed, i + 1, round(monotonic() - progress, 2), flush=True)
    return (
        x[:n],
        y[:n],
        dict(
            seed=seed,
            n=n,
            skipped=skipped,
            hours=[int(ts.min()), int(ts.max())],
            sampler=digest(sampler),
            counts=np.isfinite(y[:n]).sum(0).tolist(),
        ),
    )


def evaluation_data(z, g, q, ts, start, ties=None):
    mapping = Mapping(g, q)
    sites = np.arange(len(g))
    queries = np.arange(len(q))
    return np.stack(
        [
            mapping.features(
                z,
                tick - int(start),
                sites,
                queries,
                int(tick),
                None if ties is None else ties[i],
            )
            for i, tick in enumerate(ts)
        ]
    )


def test():
    sample = inputs()
    a = dict((k, sample[k]) for k in ("z", "g", "q", "ts", "start"))
    a["ts"] = a["ts"][::71]
    selected = policy(len(sample["ts"]), len(sample["q"]))[::71]
    x = evaluation_data(**a, ties=selected)
    with np.load(FILE) as f:
        np.testing.assert_allclose(x[..., 0], f["kriging"][::71], atol=2e-5, rtol=2e-6)
    m = Mapping(a["g"], a["q"])
    idx = int(a["ts"][0] - a["start"])
    obs = a["z"].copy()
    obs[idx + 1 :] = 851.0
    xx = m.features(
        obs,
        idx,
        np.arange(len(a["g"])),
        np.arange(len(a["q"])),
        a["ts"][0],
        selected[0],
    )
    np.testing.assert_array_equal(x[0], xx)
    for seed in SEEDS:
        train, y, r = training_data(seed, 32)
        p = xgb.QuantileDMatrix(train, label=np.nan_to_num(y[:, 0]), nthread=NTHREADS)
        p.set_weight(np.isfinite(y[:, 0]).astype(float))
        b = xgb.train(params(seed), p, num_boost_round=2)
        assert np.isfinite(b.inplace_predict(train)).all()
        print("test", train.shape, r["counts"], flush=True)


def fit(seed):
    directory = HOME / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    lock = dict(
        files={
            name: digest(HERE / name)
            for name in (
                "trees.py",
                "domain.py",
                "geostatistics.py",
                "ties.py",
                "tie_choices.csv",
                "additional_controls.json",
            )
        },
        features=FEATURES,
        config=params(seed),
        sampler=digest(GF / f"refinement_v4_backbone/samples_{seed}.npz"),
        data={
            name: digest(BASE / name)
            for name in ("geometry.npz", "hours.npy", "train.npy")
        },
        draws=NDRAWS,
        rounds=ROUNDS,
        version=xgb.__version__,
    )
    dump(directory / "lock.json", lock)
    if (directory / "receipt.json").exists():
        return
    x, y, info = training_data(seed)
    print("fit", info, flush=True)
    train = xgb.QuantileDMatrix(x, nthread=NTHREADS, max_bin=256)
    del x
    weights = {}
    for lead in range(7):
        tic = monotonic()
        path = directory / f"tree_{lead}.ubj"
        if not path.exists():
            train.set_label(np.nan_to_num(y[:, lead]))
            train.set_weight(np.isfinite(y[:, lead]).astype("f4"))
            model = xgb.train(params(seed), train, num_boost_round=ROUNDS)
            tmp = path.with_name(f"partial_{lead}.ubj")
            model.save_model(tmp)
            tmp.replace(path)
        verify = xgb.Booster()
        verify.load_model(path)
        assert verify.num_boosted_rounds() == ROUNDS
        weights[path.name] = digest(path)
        print(
            seed, lead, weights[path.name][:12], round(monotonic() - tic, 2), flush=True
        )
    dump(
        directory / "receipt.json",
        dict(lock=digest(directory / "lock.json"), **info, weights=weights),
    )


def issue():
    sample = inputs()
    assert not (STORE / "verification").exists()
    packed = read(HERE / "reference_snapshot.json")["packed"]
    evaluation = evaluation_data(
        **{k: sample[k] for k in ("z", "g", "q", "ts", "start")},
        ties=policy(len(sample["ts"]), len(sample["q"])),
    )
    with np.load(FILE) as f:
        np.testing.assert_allclose(
            evaluation[..., 0], f["kriging"], atol=2e-5, rtol=2e-6
        )
    geom = np.load(BASE / "geometry.npz")
    data = np.load(BASE / "train.npy", mmap_mode="r")[:, :, 0]
    start = int(np.load(BASE / "hours.npy")[0])
    cfg = read(PLAN)
    ts = np.asarray(cfg["origins"])
    labels = np.load(BASE / "dev.npy", mmap_mode="r")[
        ts[:, None] + np.arange(7) - start, :, 0
    ].transpose(0, 2, 1)
    layouts = cfg["split"]["layouts"]
    dev = np.stack(
        [
            evaluation_data(data[:, ids], geom["train"][ids], geom["dev"], ts, start)
            for ids in layouts.values()
        ]
    )
    for seed in SEEDS:
        folder = HOME / str(seed)
        record = read(folder / "receipt.json")
        assert record["lock"] == digest(folder / "lock.json")
        assert read(folder / "lock.json")["files"]["trees.py"] == digest(
            HERE / "trees.py"
        )

        def apply(features):
            matrix = features.reshape(-1, len(FEATURES))
            results = []
            for k in range(7):
                name = f"tree_{k}.ubj"
                assert digest(folder / name) == record["weights"][name]
                model = xgb.Booster()
                model.load_model(folder / name)
                model.set_param({"nthread": NTHREADS})
                results.append(model.inplace_predict(matrix) + matrix[:, 0])
            return np.stack(results, -1).reshape(*features.shape[:-1], 7)

        pred = apply(evaluation)
        err = apply(dev) - labels[None]
        assert np.isfinite(pred).all() and np.isfinite(err).any()
        dest = STORE / f"predicted/trees_{seed}.npz"
        dfile = folder / "errors.npz"
        if not dest.exists():
            np.savez(dest, p=pred)
        if not dfile.exists():
            np.savez(dfile, errors=err, origins=ts, layouts=np.asarray(list(layouts)))
        np.testing.assert_array_equal(np.load(dest)["p"], pred)
        np.testing.assert_array_equal(np.load(dfile)["errors"], err)
        meta = dict(
            seed=seed,
            model="trees",
            code=digest(HERE / "trees.py"),
            weights=record["weights"],
            dev=digest(dfile),
            shape=list(pred.shape),
            data=digest(dest),
            packed=packed,
        )
        dump(dest.with_suffix(".json"), meta)
        print("issued", seed, meta["data"][:16], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["check", "fit", "issue", "all"])
    args = parser.parse_args()
    if args.task in ("fit", "check", "all"):
        test()
    if args.task in ("fit", "all"):
        for s in SEEDS:
            fit(s)
    if args.task in ("issue", "all"):
        issue()
