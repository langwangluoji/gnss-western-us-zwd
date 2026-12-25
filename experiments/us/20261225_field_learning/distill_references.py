"""Reissue sparse 2024 references for independent teacher and student inputs.

Call with 'check' before 'predict'. Only the fixed western reference network
is loaded here, with no hourly verification series for the new sites.
"""

import sys
from time import monotonic
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import margin_folds as mf
import thinning as thin
from domain import HERE, STORE, dump, digest, table, read, utc

HOME = STORE / "distillation"
PLAN = HERE / "distillation_plan.json"
SOURCE = HERE / "distillation_replay.json"
SUMMARY = HERE / "distillation_networks.csv"
SEEDS = mf.SEEDS
N = 3
FOLDS = 8
assert tuple(SEEDS) == (17, 42)


def layouts(g, group, fold):
    source = np.flatnonzero(group != fold)
    d = cdist(g[source, :2].astype(float), g[source, :2].astype(float))
    rng = np.random.default_rng(26081225 + fold)
    out = {}
    for j in range(N):
        p = rng.permutation(len(source))
        for typ, order in zip(thin.TYPES, (p, thin.order(d, p))):
            for k in thin.SIZES:
                mask = np.zeros(len(group), dtype=bool)
                mask[source[order[:k]]] = True
                assert mask.sum() == k and not mask[group == fold].any()
                out[typ, k, j] = mask
            assert (out[typ, 48, j] <= out[typ, 96, j]).all()
    return out


def task(g, z, group, ts, fold):
    assert ts.min() >= utc("2024-01-01") and ts.max() + 6 < utc("2025-01-01")
    active = np.isfinite(z[ts - mf.BEGIN])
    target = np.flatnonzero(group == fold)
    choices = layouts(g, group, fold)
    n = np.stack([active[:, a].sum(1) for a in choices.values()])
    ix = np.flatnonzero(n.min(0) >= 24)
    assert len(ix) >= 60 and len(target) > 0
    return ix, target, choices, n


def masked(g, z, ts, use, ix, query):
    assert not use[query].any()
    buf = z.copy()
    buf[:, ~use] = np.nan
    assert not np.isfinite(buf[:, query]).any()
    assert np.isfinite(buf[ts[ix] - mf.BEGIN]).sum(1).min() >= 24
    return dict(
        g=g.astype("f4"), z=buf, q=g[query].astype("f4"), ts=ts[ix], start=mf.BEGIN
    )


def path(fold, seed):
    return HOME / f"fold{fold}_{seed}.npz"


def provenance():
    return {
        x.name: digest(x)
        for x in [
            PLAN,
            mf.SOURCE,
            HERE / "distill_references.py",
            HERE / "thinning.py",
            HERE / "predict.py",
            HERE / "domain.py",
            HERE / "margin_folds.py",
        ]
    }


def arrays(key):
    p = path(*key)
    rec = read(p.with_suffix(".json"))
    assert rec["packet"] == digest(p)
    assert rec["files"] == provenance()
    return np.load(p)


def verify():
    info = read(SOURCE)
    original = mf.check()
    assert info["files"] == provenance()
    assert digest(SUMMARY) == info["summary"]
    assert info["weights"] == original["weights"]
    g, z, group, ts = mf.original()
    for f in range(FOLDS):
        ix, ids, pool, n = task(g, z, group, ts, f)
        for seed in SEEDS:
            key = path(f, seed).with_suffix(".json")
            assert digest(key) == info["members"][key.name]
            with arrays((f, seed)) as a:
                for k, b in dict(
                    ids=ids, ix=ix, mask=np.stack(list(pool.values()))
                ).items():
                    np.testing.assert_array_equal(a[k], b)
                shape = (len(pool), len(ix), len(ids))
                assert a["p"].shape == a["s"].shape == (*shape, 7)
                assert a["gap"].shape == (*shape, 2)
                assert a["s"].min() > 0
                for b in ("s", "p", "gap"):
                    assert np.isfinite(a[b]).all()
    return info


def predict(smoke):
    from predict import infer, load

    thin.open_plan()
    source = mf.check()
    g, z, group, ts = mf.original()
    assert len(g) == 182 and len(ts) == 366
    with np.load(mf.REF) as a:
        np.testing.assert_array_equal(ts, a["ts"])
    cases = []
    meta = {}
    for f in range(FOLDS):
        ix, ids, pool, n = task(g, z, group, ts, f)
        for (policy, size, j), values in zip(pool, n):
            cases.append(
                dict(
                    fold=f,
                    layout=policy,
                    slots=size,
                    trial=j,
                    queries=len(ids),
                    eligible=len(ix),
                    excluded=int((values < 24).sum()),
                    minimum=values[ix].min(),
                    mean=values[ix].mean(),
                    maximum=values[ix].max(),
                )
            )
    print(
        pd.DataFrame(cases).groupby("fold")[["eligible", "minimum", "queries"]].min(),
        flush=True,
    )
    for seed in SEEDS:
        model, sha = load("continued", seed, "cpu")
        assert sha == source["weights"][str(seed)]
        for f in range(FOLDS):
            start = monotonic()
            ix, ids, pool, n = task(g, z, group, ts, f)
            dest = path(f, seed)
            key = dest.with_suffix(".json")
            if not smoke and key.exists():
                with arrays((f, seed)) as a:
                    np.testing.assert_array_equal(ix, a["ix"])
                meta[key.name] = digest(key)
                continue
            p, s, gap = [], [], []
            if smoke:
                ix = ix[:4]
            for (typ, k, trial), use in pool.items():
                if smoke and trial > 0:
                    continue
                data = masked(g, z, ts, use, ix, ids)

                def prediction(a):
                    vals = infer(model, "continued", a, bsize=4, device="cpu", law=True)
                    assert vals[0].shape == (len(ix), len(ids), 7) and vals[1].min() > 0
                    return vals[:2]

                y, w = prediction(data)
                if smoke:
                    corrupted = z.copy()
                    corrupted[:, ids] = 683.0
                    other = masked(g, corrupted, ts, use, ix, ids)
                    assert np.array_equal(other["z"], data["z"], equal_nan=True)
                    x, v = prediction(other)
                    np.testing.assert_array_equal(y, x)
                    np.testing.assert_array_equal(w, v)
                p.append(y)
                s.append(w)
                gap.append(mf.field(data))
                print(
                    "view",
                    seed,
                    f,
                    typ,
                    k,
                    trial,
                    len(ix),
                    round(monotonic() - start, 1),
                    flush=True,
                )
            if smoke:
                assert len(p) == 4
                return
            h = thin.arrays(
                dest,
                ix=ix,
                ids=ids,
                p=np.stack(p),
                s=np.stack(s),
                gap=np.stack(gap),
                mask=np.stack(list(pool.values())),
            )
            dump(
                key, dict(packet=h, files=provenance(), fold=f, seed=seed, weights=sha)
            )
            meta[key.name] = digest(key)
    table(SUMMARY, pd.DataFrame(cases))
    dump(
        SOURCE,
        dict(
            members=meta,
            summary=digest(SUMMARY),
            files=provenance(),
            weights=source["weights"],
            backend="cpu",
            batch=4,
        ),
    )
    verify()
    print("Verified", len(cases) * 2, "views", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        predict(True)
    elif sys.argv[1:] == ["predict"]:
        predict(False)
    else:
        raise SystemExit("Select check or predict.")
