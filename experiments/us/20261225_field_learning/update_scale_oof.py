"""Previous-hour predictions at groups of masked references in 2024 only."""

import argparse
from time import monotonic
import numpy as np

from domain import HERE, STORE, digest, read, dump, utc
from thinning import arrays, open_plan
from margin_folds import check, original, mask, BEGIN, REF, SOURCE, SEEDS, labels
from next_hour import SOURCES, SCALE, same_lag, different_lags, assimilate
from assess_law import fitted_ml
from spectral_fit import parameters

BANK = STORE / "update_scale"
PLAN = HERE / "update_scale_plan.json"
MODES = ("prior", "neural", "field", "spectral", "fresh")


def metadata():
    old = check()
    names = (
        *SOURCES,
        "update_scale_oof.py",
        "margin_folds.py",
        "regional/western_inputs.py",
        "regional/western_reference_folds.csv",
        "regional/frames.py",
        "update_scale_plan.json",
    )
    return dict(
        source=digest(SOURCE),
        packets=digest(REF),
        forecast=list(MODES),
        weights=old["weights"],
        sources={k: digest(HERE / k) for k in names},
        core=old["core"],
        series=old["series"],
    )


def path(seed, fold):
    return BANK / "pseudo_query" / f"fold_{fold}_s{seed}.npz"


def row_indices(data, g, group, times, fold, ix, ids):
    assert np.all(group[ids] == fold)
    assert not np.isfinite(data["z"][:, ids]).any()
    assert np.array_equal(times[ix], data["ts"])
    assert np.array_equal(g[ids].astype("f4"), data["q"])
    assert data["ts"][0] >= utc("2024-01-01")
    assert data["ts"][-1] + 6 < utc("2025-01-01")
    assert data["ts"][0] - 336 >= BEGIN == data["start"]


def one(data, model, old, ix, ids, seed, fit, x):
    from next_hour_issue import forward

    times = np.arange(len(ix))
    position = data["ts"] - BEGIN
    current = data["z"][position].astype(float)
    prior_mask = np.isfinite(data["z"][position - 1])
    assert not np.isfinite(current[:, ids]).any()
    assert not prior_mask[:, ids].any()
    g, q = data["g"].astype(float), data["q"].astype(float)
    n = len(q)
    assert np.isfinite(current).sum(1).min() >= 24
    p, s, f, r = forward(model, data, times, "prior")
    mu = p.astype(float)
    sd = s * SCALE
    dst = np.zeros((len(MODES), len(ix), len(ids), 6), dtype=float)
    dst[0] = mu[:, :n, 1:]
    m = old[np.ix_(ix, ids)][:, :, :6]
    # Archive comparison uses an independent contiguous 337-bin implementation.
    replay, _ = forward(model, data, times, "fresh")
    gap = float(np.max(abs(m - replay[:, :, :6])))
    assert gap < 0.001
    dst[-1] = m
    sync = same_lag(g, q, fit)
    asym = different_lags(q, g, np.array(fit["field_ml"]), x)
    for t in range(len(ix)):
        record = assimilate(
            mu[t],
            sd[t],
            f[t].astype(float),
            r[t].astype(float),
            current[t],
            sync(prior_mask[t]),
            asym,
        )
        for name, estimate, _ in record:
            if name in MODES:
                dst[MODES.index(name), t] = estimate
    u = (current - mu[:, n:, 1]) / sd[:, n:, 1]
    assert np.isfinite(dst).all() and np.array_equal(
        np.isfinite(u), np.isfinite(current)
    )
    assert (np.abs(dst).sum((1, 2, 3)) > 0).all()
    return dict(pred=dst, ix=ix, ids=ids, ts=data["ts"], scaled=u), gap


def compute(args):
    from predict import load

    open_plan()
    meta = metadata()
    g, z, group, ts = original()
    assert len(g) == 182 and len(ts) == 366 and set(group) == set(range(8))
    fit = fitted_ml()
    x = parameters()["full"]
    with np.load(REF) as old:
        np.testing.assert_array_equal(old["ts"], ts)
        p = old["p"]
        np.testing.assert_array_equal(
            np.where(np.isfinite(p[0]), labels(z, ts, BEGIN), np.nan), old["y"]
        )
    for seed in args.seeds:
        model, sha = load("continued", seed, "cpu")
        assert sha == meta["weights"][str(seed)]
        for fold in range(8):
            tic = monotonic()
            dest = path(seed, fold)
            label = dest.with_suffix(".json")
            if label.exists() and not args.smoke:
                saved = read(label)
                assert saved["metadata"] == meta and saved["sha"] == digest(dest)
                continue
            d, ix, ids = mask(g, z, group, ts, fold)
            if args.smoke:
                ix = ix[:8]
                d = dict(d, ts=d["ts"][:8])
            row_indices(d, g, group, ts, fold, ix, ids)
            values, delta = one(d, model, p[SEEDS.index(seed)], ix, ids, seed, fit, x)
            print(
                seed,
                fold,
                len(ix),
                len(ids),
                round(monotonic() - tic, 3),
                delta,
                flush=True,
            )
            if args.smoke:
                return
            dump(
                label,
                dict(
                    seed=seed,
                    fold=fold,
                    metadata=meta,
                    replay_mm=delta,
                    sha=arrays(dest, **values),
                ),
            )


def training():
    meta = metadata()
    g, z, group, ts = original()
    with np.load(REF) as old:
        p = old["p"]
        y = old["y"][:, :, :6]
    bank = np.full((len(SEEDS), len(MODES), *y.shape), np.nan)
    entries = []
    records = []
    for i, seed in enumerate(SEEDS):
        for fold in range(8):
            dest = path(seed, fold)
            label = dest.with_suffix(".json")
            item = read(label)
            assert (
                item["metadata"] == meta
                and item["seed"] == seed
                and item["fold"] == fold
            )
            assert item["sha"] == digest(dest) and item["replay_mm"] < 0.001
            d, ix, ids = mask(g, z, group, ts, fold)
            row_indices(d, g, group, ts, fold, ix, ids)
            select = np.ix_(ix, ids)
            with np.load(dest) as replay:
                for key, t in (("ix", ix), ("ids", ids), ("ts", ts[ix])):
                    np.testing.assert_array_equal(replay[key], t)
                values = replay["pred"]
                assert np.isfinite(values).all()
                np.testing.assert_array_equal(values[-1], p[i][select][:, :, :6])
                for j, row in enumerate(values):
                    bank[i, j][select] = row
                u = replay["scaled"]
                ok = np.isfinite(d["z"][ts[ix] - BEGIN])
                np.testing.assert_array_equal(ok, np.isfinite(u))
                entries.append(u[ok])
            records.append(
                dict(
                    seed=seed,
                    fold=fold,
                    file=item["sha"],
                    receipt=digest(label),
                    replay_mm=item["replay_mm"],
                )
            )
    valid = np.isfinite(y) & (np.isfinite(y).sum(0) >= 60)[None]
    assert np.isfinite(bank[:, :, valid]).all()
    return np.where(valid, y, np.nan), bank, np.concatenate(entries), records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    compute(parser.parse_args())
