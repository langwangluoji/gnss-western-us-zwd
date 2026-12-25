"""Continued graph at held western reference receivers in 2024 only."""

from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
from domain import HERE, WORK, STORE, HIST, digest, dump, table, inputs, read, utc
from thinning import arrays, open_plan

K = HERE / "regional"
sys.path.append(str(K))
from western_inputs import original, BEGIN, mask
from frames import labels

HOME = STORE / "margin"
REF = HOME / "out_of_fold.npz"
SOURCE = HERE / "margin_references.json"
PLAN = HERE / "margin_plan.json"
SEEDS = (17, 42)


def coordinates(g, q, valid):
    from scipy.spatial.distance import cdist

    distance = cdist(q[:, :2], g[:, :2]) * 1000.0
    dz = (q[:, None, 2] - g[None, :, 2]) * 3.0
    masks, ix = np.unique(valid, axis=0, return_inverse=True)
    assert masks.any(1).all()
    keep = np.arange(len(q))
    groups = []
    for m in masks:
        closest = np.argmin(np.where(m[None], distance, np.inf), axis=1)
        groups.append(np.column_stack([distance[keep, closest], dz[keep, closest]]))
    return np.stack(groups)[ix.ravel()]


def field(data):
    valid = np.isfinite(data["z"][data["ts"] - int(data["start"])])
    return coordinates(data["g"].astype(float), data["q"].astype(float), valid)


def hashes():
    paths = [
        HERE / k
        for k in (
            "margin_plan.json",
            "margin_folds.py",
            "thinning.py",
            "predict.py",
            "dependence_fit.json",
            "domain.py",
        )
    ]
    paths += [
        K / k
        for k in (
            "western_inputs.py",
            "western_reference_folds.csv",
            "frames.py",
            "wide.py",
        )
    ]
    return {p.relative_to(HERE).as_posix(): digest(p) for p in paths}


def compute(smoke=False):
    from predict import load, infer

    open_plan()
    g, z, group, ts = original()
    if smoke:
        ts = ts[:8]
    y = labels(z, ts, BEGIN)
    assert ts.max() + 6 < utc("2025-01-01") and ts.min() >= utc("2024-01-01")
    assert len(g) == 182 and set(group) == set(range(8))
    meta = np.full((*y.shape[:2], 2), np.nan)
    p = np.full((2, *y.shape), np.nan, dtype="f4")
    s = np.full_like(p, np.nan)
    keys = {}
    for si, seed in enumerate(SEEDS):
        model, sha = load("continued", seed, "cpu")
        keys[str(seed)] = sha
        for fold in range(8):
            t0 = time.monotonic()
            data, ix, ids = mask(g, z, group, ts, fold)
            assert (
                np.array_equal(group[ids], np.full(len(ids), fold))
                and not np.isfinite(data["z"][:, ids]).any()
            )
            assert data["ts"][-1] < utc("2025-01-01")
            assert len(ids) and len(ix)
            value = infer(model, "continued", data, law=True, bsize=4, device="cpu")
            assert value[0].shape == (len(ix), len(ids), 7) and value[1].min() > 0
            select = np.ix_(ix, ids)
            assert not np.isfinite(p[si][select]).any()
            p[si][select] = value[0]
            s[si][select] = value[1]
            if not si:
                meta[select] = field(data)
            print(
                seed,
                fold,
                len(ix),
                len(ids),
                round(time.monotonic() - t0, 2),
                flush=True,
            )
    ok = np.isfinite(p[0])
    assert np.array_equal(np.isfinite(p[1]), ok) and np.array_equal(
        np.isfinite(p), np.isfinite(s)
    )
    assert np.array_equal(ok.all(-1), np.isfinite(meta).all(-1))
    y = np.where(ok, y, np.nan)
    if smoke:
        return
    counts = np.isfinite(y).sum(0)
    assert (counts >= 60).any(0).all()
    sha = arrays(REF, y=y, p=p, s=s, gap=meta, ts=ts)
    dump(
        SOURCE,
        dict(
            inputs=hashes(),
            weights=keys,
            output=sha,
            series=digest(HIST / "series/references.npz"),
            core=digest(WORK / "core/wet_field.py"),
            sites=(counts >= 60).sum(0).tolist(),
            records=np.where(counts >= 60, counts, 0).sum(0).tolist(),
            folds=np.bincount(group).tolist(),
            origins=len(ts),
            backend="cpu",
            batch=4,
        ),
    )


def check():
    r = read(SOURCE)
    assert hashes() == r["inputs"]
    assert (
        digest(REF) == r["output"] and digest(WORK / "core/wet_field.py") == r["core"]
    )
    assert digest(HIST / "series/references.npz") == r["series"]
    for s in SEEDS:
        assert (
            r["weights"][str(s)]
            == read(STORE / f"predicted/continued_{s}.json")["weights"]
        )
    return r


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        compute(True)
    elif sys.argv[1:] == ["predict"]:
        compute(False)
    else:
        raise SystemExit("Choose smoke or predict")
