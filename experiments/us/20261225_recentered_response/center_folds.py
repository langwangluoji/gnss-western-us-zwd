"""Create pre-2026 predictors at spatially separated pseudo-targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from center_frame import (
    U,
    F,
    STORE,
    REGIONS,
    SEALED,
    load,
    read,
    digest,
    table,
    write,
    unseen,
)
from center_engine import Engine, net, fingerprint, whole, year_orig
from center_memory import compare
from crossfit import fold_ids, YEARS, data
from compare import windows

OUTPUT = STORE / "reference_folds"
LEDGER = U / "pseudo.csv"
FIELDS = (
    "S",
    "L",
    "offset_L",
    "center_L",
    "G",
    "offset_G",
    "center_G",
    "mean_L",
    "mean_G",
)


@lru_cache(1)
def engine():
    return Engine("cpu")


def path(reg, y):
    return OUTPUT / f"{reg}_{y}.npz"


def sources():
    return {**fingerprint(), "pseudo": digest(U / "center_folds.py")}


def compute(item):
    reg, y = item
    p = path(reg, y)
    info = p.with_suffix(".json")
    if info.exists():
        result = load(info)
        assert result["code"] == sources() and result["digest"] == digest(p)
        return result["summary"]
    r, _, _ = whole(reg, y)
    old = data(reg, y, "train")
    assert np.array_equal(r.station, old["stations"])
    fold = fold_ids(reg, r)
    assert np.array_equal(fold, old["fold"])
    n, m = len(year_orig(y)), len(r)
    rows = []
    out = {
        k: np.full((n, m, 7 if k.endswith("L") else 90), np.nan, dtype="f4")
        for k in FIELDS
    }
    for j in range(4):
        d = net(reg, y, "train", fold=j)
        delta = compare(net(reg, y, "train", idx=17, fold=j))
        v, f, a = engine().calculate(d)
        ix = fold == j
        assert np.array_equal(f["stations"], r.station[ix])
        for key in FIELDS:
            assert v[key].shape == out[key][:, ix].shape
            out[key][:, ix] = v[key]
        errs = [
            np.max(abs(v["S"] - windows(old["S"])[:, ix])),
            np.max(abs(np.maximum(0.0, v["L"]) - old["early"][:, ix])),
        ]
        assert max(errs) < 0.005
        rows.append(
            dict(
                region=reg,
                year=int(y),
                fold=j,
                feature_delta=max(delta.values()),
                replay_error_mm=float(max(errs)),
                **a,
            )
        )
    assert all(np.isfinite(t).all() for t in out.values())
    tmp = p.with_suffix(".part.npz")
    np.savez(tmp, **out, stations=r.station.to_numpy("U4"), fold=fold)
    tmp.replace(p)
    doc = dict(summary=rows, digest=digest(p), code=sources())
    write(info, doc)
    return rows


def prediction(reg, y):
    p = path(reg, y)
    meta = load(p.with_suffix(".json"))
    assert meta["code"] == sources() and meta["digest"] == digest(p)
    with np.load(p) as a:
        d = dict(a)
    _, z, _ = whole(reg, y)
    y0 = year_orig(y)[0]
    # Read pseudo-target observations only after all forecasts are generated.
    ref = data(reg, y, "train")
    assert set(d) == set(FIELDS) | {"stations", "fold"}
    assert np.array_equal(ref["obs"], z[y0:], equal_nan=True)
    assert np.array_equal(ref["stations"], d["stations"])
    return d, z[y0:].astype(float)


def run(workers):
    if not LEDGER.exists():
        unseen()
        assert not SEALED.exists()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for sel in pool.map(compute, [(r, y) for y in YEARS for r in REGIONS]):
            r, y = sel[0]["region"], sel[0]["year"]
            print(r, y, max(t["replay_error_mm"] for t in sel), flush=True)
            h = digest(path(r, y))
            rows.extend([dict(**d, sha256=h) for d in sel])
    cols = "region year fold refs n days min_den min_dates zero_error feature_delta replay_error_mm sha256".split()
    t = pd.DataFrame(rows)[cols]
    assert len(t) == 108 and (t.groupby("year").n.sum() == 358).all()
    print(table(LEDGER, t), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    run(ap.parse_args().workers)
