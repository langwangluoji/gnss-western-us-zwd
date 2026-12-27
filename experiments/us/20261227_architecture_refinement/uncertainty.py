"""Matched seven-hour Gaussian laws for one frozen architecture on 2019 data."""

import argparse
import hashlib
from pathlib import Path

from scores import HERE, FIELD, DATA, CONTRACT, SEEDS, WORK, errors, digest, read, table, dump
from contrasts import DISTANCES, OLD, panel
from resampling import Blocks, time_sum, stats, ratio
from field_law import trajectory, score_parts, mean_variance
import numpy as np
import pandas as pd
from scipy.special import ndtr

PLAN = HERE / "uncertainty_plan.json"
LAWS = ("sites", "neural")
METRICS = ("crps", "nll", "cover90", "width90")


def gaussian(e, sd):
    if not np.isfinite(sd).all() or np.any(sd <= 0):
        raise ValueError("Expected positive standard deviations")
    z = e / sd
    crps = e * (2 * ndtr(z) - 1) + sd * (np.sqrt(2) * np.exp(-z**2 / 2) - 1) / np.sqrt(np.pi)
    nll = np.log(sd) + .5 * (z**2 + np.log(2 * np.pi))
    half = 1.6448536269514722 * sd
    return np.stack((crps, nll, np.abs(e) <= half, 2 * half), axis=-1)


def whole(e, s, r, f):
    """One complete [site, lead] panel. Preserve each full station covariance block."""
    shared = f @ f.swapaxes(-1, -2)
    local = trajectory(f, r, local=True)
    complete = local + shared
    np.testing.assert_allclose(complete.diagonal(axis1=1, axis2=2), 1., atol=1e-12, rtol=0)
    reps = [(np.linalg.cholesky(complete), None), (np.linalg.cholesky(local), f)]
    out = []
    for chol, factors in reps:
        nll = score_parts(np.zeros_like(e), e, s, chol, features=factors)[0]
        sd = np.sqrt(mean_variance(s, chol, features=factors))
        out.append(np.r_[nll, gaussian(e.mean(0)[[0, 6]], sd[[0, 6]]).ravel()])
    return np.stack(out)


def pooled(x, valid, block, weights, zone):
    """Pool valid scores per time block and spatial cell before crossed resampling."""
    values = np.concatenate([np.where(valid[..., None], x, 0.), valid[..., None]], axis=-1)
    cube = np.zeros((weights.shape[1], len(block.time), values.shape[-1]))
    np.add.at(cube, zone, time_sum(values, block.t).swapaxes(0, 1))
    sums = np.einsum("dt,stk,ds->dk", block.B, cube, weights, optimize=True)
    return ratio(sums[:, :-1], sums[:, -1:])


def difference(e, s, f, i, j, a, b):
    """Only distinct sites. The independent-site arm has zero cross-covariance."""
    err = e[:, i, a] - e[:, j, b]
    sa, sb = s[:, i, a], s[:, j, b]
    var = sa**2 + sb**2
    corr = np.einsum("tpk,tpk->tp", f[:, i, a], f[:, j, b])
    return gaussian(err, np.sqrt(var)), gaussian(err, np.sqrt(var - 2 * sa * sb * corr))


def score(block, q, valid, e, s, r, f):
    """Return per-law observed scores and matched draws, with single-member counts."""
    result, counts = {}, {}

    def add(label, n, rows, metrics=METRICS):
        for k, key in enumerate(metrics):
            result[f"{label}.{key}"] = np.stack([row[:, k] for row in rows])
            counts[f"{label}.{key}"] = int(n)

    joint = np.stack([whole(e[t, m], s[t, m], r[t, m], f[t, m]) for t, m in enumerate(valid)])
    draws = np.stack([block.series(x, np.ones_like(x)) for x in joint.swapaxes(0, 1)])
    add("field", len(valid), draws[:, :, :1], ("nll",))
    for offset, h in [(1, 0), (5, 6)]:
        add(f"mean_h{h}", len(valid), draws[:, :, offset:offset + 4])
        point = pooled(gaussian(e[..., h], s[..., h]), valid, block, block.A, block.s)
        add(f"site_h{h}", valid.sum(), (point, point))

    u, v = np.triu_indices(len(q), 1)
    distance = 1000 * np.linalg.norm(q[u, :2] - q[v, :2], axis=1)
    for lo, hi in DISTANCES:
        keep = (distance > lo) & (distance <= hi)
        for a, b in ((0, 0), (6, 6), (0, 6)):
            i, j = u[keep], v[keep]
            if a != b:
                i, j = np.r_[i, j], np.r_[j, i]
            use = valid[:, i] & valid[:, j]
            mult, zone = block.pair_weights(q, i, j, "midpoint")
            values = difference(e, s, f, i, j, a, b)
            add(f"pair_{lo}_{hi}km_h{a}_h{b}", use.sum(),
                [pooled(x, use, block, mult, zone) for x in values])
    return result, counts


def summarize(results, counts, primary):
    means = {k: np.mean([member[k] for member in results], axis=0) for k in counts}
    delta = {k: v[1] - v[0] for k, v in means.items()}
    family = [k for k in primary if np.nanstd(delta[k][1:]) > 0]
    ci = stats(delta, simultaneous=family)
    ci["primary"] = ci.name.isin(primary)
    ci["n"] = ci.name.map(counts)
    for idx, law in enumerate(LAWS):
        ci[law] = [means[k][idx, 0] for k in ci.name]
        ci[f"{law}_gap90"] = (ci[law] - .90).where(ci.name.str.endswith(".cover90"))
    return ci


def predict(model, ts, ids):
    """The archived batch length and all 223 original queries, with no query history."""
    import torch as t

    hours = np.load(DATA / "hours.npy")
    assert hours[0] <= ts.min() - 336 and ts.max() + 6 <= hours[-1] < 438288
    assert np.all(np.diff(hours) == 1) and ts.min() >= 429528
    z = np.load(DATA / "train.npy", mmap_mode="r")
    with np.load(DATA / "geometry.npz") as g:
        refs, query = g["train"][ids], g["dev"]
    device = next(model.parameters()).device
    g, q = [t.as_tensor(a, device=device, dtype=t.float32).expand(6, -1, -1)
            for a in (refs, query)]
    active = t.ones(g.shape[:2], dtype=t.bool, device=device)
    pieces = []
    with t.no_grad():
        for batch in ts.reshape(-1, 6):
            ix = batch[:, None, None] - hours[0] + np.arange(-336, 1)
            x = t.as_tensor(z[ix, ids[None, :, None], 0], dtype=t.float32, device=device)
            p, _, (s, r, f) = model(x, g, q, active, t.as_tensor(batch, device=device))
            pieces.append([v.cpu().numpy() for v in (45 * p + 80, s, r, f)])
    return tuple(np.concatenate(v) for v in zip(*pieces))


def run(tag, out):
    from validate_field import build, BASE, ARMS
    from local_read import ARMS as LOCAL
    import torch as t

    if tag not in ("111", *ARMS, *LOCAL):
        raise ValueError("Specify one selected 26k architecture")
    if not (out.resolve().is_relative_to(WORK.resolve()) or out.resolve().is_relative_to(HERE)):
        raise ValueError("Choose a new study output directory")
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = True
    ts, q, y, labels, keep, valid, density = panel()
    stamp = hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes()
                                   for a in (ts, q, keep, valid, y))).hexdigest()
    assert stamp == read(OLD / "spatial/inputs.json")["panel"]
    assert (len(ts), len(q), valid.sum()) == (180, 177, 29698)
    split = read(CONTRACT)["split"]
    block = Blocks(ts, q)
    rows, results, inputs = [], [], {}
    for seed in SEEDS:
        key = f"{tag}_{seed}"
        rec = read((BASE if tag == "111" else WORK) / key / "receipt.json")
        assert (rec["arm"], rec["seed"], rec["steps"]) == (tag, seed, 26000)
        if tag != "111":
            phase = "A" if tag in ARMS else "B"
            assert rec == read(HERE / f"results_{phase}/members.json")[key]
        archive, sha = errors(tag, seed, ts, labels, np.isfinite(y))
        assert sha == rec["dev"]
        inputs[key] = dict(weights=rec["weights"], errors=sha, lock=rec["lock"])
        model = build(tag, seed)
        for idx in np.flatnonzero(density == 182):
            name = labels[idx]
            ids = np.asarray(split["layouts"][name])
            assert len(np.unique(ids)) == len(ids) == 182 and np.isin(ids, split["fit"]).all()
            mu, s, r, f = predict(model, ts, ids)
            assert mu.shape == s.shape == r.shape == y.shape and f.shape == (*y.shape, 16)
            assert all(np.isfinite(x).all() for x in (mu, s, r, f)) and s.min() > 0
            e = mu - y.astype(np.float32)
            np.testing.assert_array_equal(e, archive[idx])
            res, n = score(block, q, valid, *(x[:, keep].astype(float) for x in (e, s, r, f)))
            if results:
                assert counts == n
            counts = n
            results.append(res)
            for i, law in enumerate(LAWS):
                rows.append(dict(seed=seed, layout=name, law=law, **{k: v[i, 0] for k, v in res.items()}))
            print(key, name, "exact replay", flush=True)
        del model
    assert len(results) == 6
    summary = summarize(results, counts, read(PLAN)["primary"])
    table(out / "uncertainty_members.csv", pd.DataFrame(rows))
    table(out / "uncertainty.csv", summary)
    dump(out / "uncertainty.json", dict(
        architecture=tag, plan=digest(PLAN), program=digest(Path(__file__)), inputs=inputs,
        panel=stamp, stations=len(q), issues=len(ts), trajectories=int(valid.sum()),
        exact_replays=len(results), blocks=block.records(), contrast="neural minus sites",
        torch=str(t.__version__), gpu=t.cuda.get_device_name(),
        sources={p.name: digest(p) for p in [HERE / "validate_field.py", HERE / "scores.py",
                 OLD / "spatial/paired.py", FIELD / "field_law.py", FIELD / "innovations.py",
                 FIELD / "resampling.py"]},
        tables={k: digest(out / k) for k in ("uncertainty.csv", "uncertainty_members.csv")}))
    print(summary.loc[summary.primary].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.tag, args.out)
