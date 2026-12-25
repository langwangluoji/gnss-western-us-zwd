"""Construct and verify a frozen set of budgeted new-report decisions on CPU."""

import argparse
import time

import numpy as np
import torch as t

from acquisition import PLAN, BASE, BUDGET, LABELS, K, path, select, decode
from conditioning import layout, field_prior, condition, SCALE, MODES
from condition_issue import forward
from condition_scores import path as existing
from assess_law import fitted_ml
from domain import HERE, STORE, WORK, read, dump, digest, inputs
from predict import load
import thinning


def rank_actions(g, q, ids, first, active, available, sd, phi, rank):
    """Freeze the orders before passing the new readings to the decoder."""
    n = len(q)
    mats = field_prior(g[first], np.vstack([q, g[ids]]), active, fitted_ml())
    rng = np.random.default_rng(BASE + rank)
    choices = []
    for i, mask in enumerate(available):
        loc = np.flatnonzero(mask)
        here = g[first][active[i]]
        idx = np.r_[np.arange(n), n + loc]
        x = phi[i, idx]
        neural = x @ x.T
        np.fill_diagonal(neural, 1)
        broad, field = mats(i)[:, idx][:, :, idx]
        order = select(
            q[:, :2],
            here[:, :2],
            g[ids[loc], :2],
            sd[i, :n],
            neural,
            broad,
            field,
            rng,
        )
        choices.append(loc[order])
    return np.stack(choices), mats


def process(data, model, seed, rank, name, ix, first, ids):
    n = len(data["q"])
    g = data["g"].astype(float)
    q = data["q"].astype(float)
    raw = data["z"]
    now = data["ts"][ix] - data["start"]
    active = np.isfinite(raw[now[:, None], np.flatnonzero(first)])
    available = np.isfinite(raw[now[:, None], ids])
    assert active.sum(1).min() >= 24 and available.sum(1).min() >= K
    # Even the model never receives the new values for the ranking.
    mask = np.full_like(raw, np.nan)
    mask[:, first] = raw[:, first]
    prior = dict(data, z=mask)
    mean, sd, phi, _ = forward(model, prior, ix, first, ids, "prior")
    sparse = thinning.HOME / name / "cpu" / f"continued_{seed}.npz"
    assert read(sparse.with_suffix(".json"))["values"] == digest(sparse)
    with np.load(sparse) as f:
        for arr, key in ((mean, "p"), (sd, "s")):
            target = f[key][: len(ix)]
            assert np.max(np.abs(arr[:, :n] - target)) < 0.001
            arr[:, :n] = target
    mean = mean[:, :, 0].astype(float)
    sd = sd[:, :, 0].astype(float) * SCALE[0]
    phi = phi[:, :, 0].astype(float)
    choices, mats = rank_actions(g, q, ids, first, active, available, sd, phi, rank)
    rows = np.arange(len(ix))
    assert available[rows[:, None, None], choices].all()
    original = existing(name, seed)
    assert digest(original) == read(original.with_suffix(".json"))["file"]
    with np.load(original) as packet:
        previous = packet["forecast"][:, :, : len(ix), :, 0]
        np.testing.assert_array_equal(packet["nxt"], ids)
        np.testing.assert_array_equal(packet["ix"][: len(ix)], ix)
    np.testing.assert_array_equal(previous[0, 0], mean[:, :n])
    np.testing.assert_array_equal(previous[0, 1], sd[:, :n])
    all_sites = previous[MODES.index("field")]
    new = raw[now[:, None], ids].astype(float)
    out = []
    errors = []
    for i, sel in enumerate(choices):
        field = mats(i)[1]
        step = decode(
            mean[i, :n],
            sd[i, :n],
            field,
            sel,
            new[i],
            mean[i, n:],
            sd[i, n:],
        )
        # All-report endpoint is independently recomputed from this same prior.
        measured = np.flatnonzero(available[i])
        pos = n + measured
        z = (new[i, measured] - mean[i, pos]) / sd[i, pos]
        mov, ratio = condition(field[np.ix_(pos, pos)], field[:n, pos], z)
        full = np.stack([mean[i, :n] + sd[i, :n] * mov, sd[i, :n] * ratio])
        errors.append(np.abs(full - all_sites[:, i]).max())
        assert (step[:, 0, 1] <= sd[i, :n] + 1e-10).all()
        assert (step[:, -1, 1] >= full[1] - 1e-10).all()
        out.append(step)
    out = np.stack(out, axis=3)
    assert out.shape == (len(LABELS), len(BUDGET), 2, len(ix), n)
    assert np.isfinite(out).all() and out[:, :, 1].min() > 0
    assert np.max(np.diff(out[:, :, 1], axis=1)) <= 1e-10
    assert max(errors) < 1e-8, max(errors)
    diagnostics = dict(
        sparse=digest(sparse),
        original=digest(original),
        maximum_all_error_mm=float(max(errors)),
        min_available=int(available.sum(1).min()),
        max_available=int(available.sum(1).max()),
    )
    prior_var = np.square(sd[:, :n]).mean()
    print(
        name,
        seed,
        "pre-outcome mean variance reductions at eight",
        np.round(prior_var - np.square(out[:, 2, 1]).mean((1, 2)), 3),
        "endpoints",
        diagnostics["maximum_all_error_mm"],
        flush=True,
    )
    values = dict(
        ix=ix, first=first, ids=ids, selected=choices.astype("int16"), forecast=out
    )
    return values, diagnostics


def launch(seeds, smoke):
    thinning.open_plan()
    thinning.check()
    data = inputs()
    for seed in seeds:
        model, weights = load("continued", seed, "cpu")
        for rank, (name, ix, first, ids) in enumerate(layout(data)):
            dest = path(name, seed)
            receipt = dest.with_suffix(".json")
            info = dict(
                seed=seed,
                layout=name,
                rank=rank,
                rule=digest(PLAN),
                weights=weights,
                core=digest(WORK / "core/wet_field.py"),
                reference=digest(STORE / "references.npz"),
                source={
                    f: digest(HERE / f)
                    for f in (
                        "acquisition.py",
                        "acquisition_issue.py",
                        "conditioning.py",
                        "condition_issue.py",
                        "conditioning_plan.json",
                        "predict.py",
                        "thinning.py",
                        "likelihood.py",
                        "dependence.py",
                        "dependence_fit.json",
                        "likelihood_fit.json",
                        "regional/western_reference_folds.csv",
                    )
                },
                torch=str(t.__version__),
                backend="cpu",
            )
            if not smoke and receipt.is_file():
                check = read(receipt)
                assert all(check[k] == v for k, v in info.items())
                assert digest(dest) == check["file"]
                continue
            if smoke:
                ix = ix[:19]
            tic = time.monotonic()
            arrays, checks = process(data, model, seed, rank, name, ix, first, ids)
            print(name, seed, "time", round(time.monotonic() - tic, 2), flush=True)
            if smoke:
                return
            sha = thinning.arrays(dest, **arrays)
            dump(receipt, {**info, "file": sha, "diagnostics": checks})
            del arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=(17, 42), default=(17, 42)
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    launch(args.seeds, args.smoke)
