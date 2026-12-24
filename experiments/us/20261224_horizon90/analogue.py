"""Causal analogue and trailing seasonal baselines using only reference histories."""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from background import evaluation_set, mapped, seasonals, weights
from bank import kernels
from compare import assess, windows
from daily import HERE, LAYOUTS
from filters import BASE_KEYS, EARLY, eval_subset
from season import YEAR, annual
from state import DEV, FIT, MODEL_BACKGROUND, get


def basis(z, r, q, cut, orig):
    geom, degree = MODEL_BACKGROUND
    ok, b, v = seasonals(z[:cut], cut, degree)
    t = np.arange(orig[-1] + 1)
    a = (z[: len(t), ok] - annual(t, degree) @ b.T) / np.sqrt(
        np.clip(annual(t, 2) @ v.T, 100.0, 6400.0)
    )
    w, _ = kernels(q, r[ok])
    W = w[:, [0, 1, 3, 4], :].reshape(-1, ok.sum()).T
    den = np.isfinite(a).astype("f4") @ W
    val = np.nan_to_num(a).astype("f4") @ W
    v = np.divide(val, den, out=np.zeros_like(val), where=den >= 0.03).reshape(
        len(t), len(q), 4
    )
    coverage = den.reshape(v.shape)
    return v, coverage, ok, b


def weighted_climate(z, r, q, cut, days, ok, base, tau):
    geometry, degree = MODEL_BACKGROUND
    X = annual(np.arange(cut), degree)
    past = z[:cut, ok]
    age = (cut - 1 - np.arange(cut)) / YEAR
    d = np.exp(-age / tau)
    m = np.isfinite(past).astype(float) * d[:, None]
    known = np.nan_to_num(past) * d[:, None]
    A = (m.T @ (X[:, :, None] * X[:, None, :]).reshape(len(X), -1)).reshape(
        -1, X.shape[1], X.shape[1]
    )
    b = known.T @ X
    # Shrink toward the all-history coefficients when weighted records are sparse.
    penalty = 90.0
    bet = np.linalg.solve(
        A + np.eye(X.shape[1]) * penalty, (b + penalty * base)[..., None]
    )[:, :, 0]
    w = weights(r[ok], q, geometry)
    return mapped(annual(days, degree) @ bet.T, r[ok], q, geometry, w).astype("f4")


def mean_past(v, width):
    a = np.concatenate([np.zeros_like(v[:1]), np.cumsum(v, axis=0, dtype="f8")], axis=0)
    y = a[1:] - a[np.maximum(0, np.arange(1, len(a)) - width)]
    return (y / width).astype("f4")


def neighbours(f, v, coverage):
    """Kernel smoothing over previous same-season issues, and its date-matched control."""
    origin = f["orig"]
    # Use at most 12 earlier seasons. No candidate endpoint is later than the current issue.
    offsets = np.array(
        [
            int(np.rint(YEAR * k)) + j
            for k in range(1, 13)
            for j in (-21, -14, -7, 0, 7, 14, 21)
            if int(f["cut"]) - int(np.rint(YEAR * k)) - j >= 364
        ]
    )
    assert offsets.min() > 90
    index = origin[:, None] - offsets[None]
    assert np.all(index + 90 < origin[:, None])
    a = v[:, :, 0]
    b = v[:, :, 1]
    c = v[:, :, 2]
    d = v[:, :, 3]
    fast = np.stack([a, b, d, 0.7 * (a - mean_past(a, 3)), mean_past(b, 7)], -1)
    slow = np.stack(
        [
            mean_past(b, 30) * 2,
            mean_past(c, 30) * 2,
            mean_past(b, 90) * 3,
            mean_past(c, 90) * 3,
            mean_past(c, 365) * 5,
        ],
        -1,
    )
    good = coverage[:, :, 1] >= 0.03
    u = np.lib.stride_tricks.sliding_window_view(b[1:], 90, axis=0)
    valid = np.lib.stride_tricks.sliding_window_view(good[1:], 90, axis=0)
    frac = mean_past(good.astype("f4"), 90)
    out = []
    for i in range(0, b.shape[1], 8):
        sl = slice(i, i + 8)
        eligible = good[index, sl] & (frac[index, sl] >= 0.6)

        def d2(state):
            return (
                np.square(state[index, sl, :] - state[origin, sl, :][:, None]).sum(-1)
            ).astype("f4")

        df = d2(fast)
        ds = d2(slow)
        w = np.stack(
            [
                np.ones_like(ds),
                np.exp(-df),
                np.exp(-ds * 0.5),
                np.exp(-0.5 * df - 0.25 * ds),
            ],
            -1,
        )
        w *= eligible[..., None]
        den = np.einsum(
            "nksf,nksh->nsfh", w, valid[index, sl, :].astype("f4"), optimize=False
        )
        num = np.einsum("nksf,nksh->nsfh", w, u[index, sl, :], optimize=False)
        part = np.divide(num, den, out=np.zeros_like(num), where=den > 1.0e-5)
        out.append(part)
    return np.concatenate(out, axis=1)


def controls(f, z, r, q, quick=False):
    c = windows(f["mu"])
    s = windows(f["scale"])
    orig = f["orig"]
    cut = int(f["cut"])
    v, coverage, ok, beta = basis(z, r, q, cut, orig)
    assert (r[ok].station.values == f["refs"]).all()
    days = np.arange(orig[0], orig[-1] + 91)
    for tau in (4.0,) if quick else (2.0, 4.0, 8.0, 16.0):
        mu = weighted_climate(z, r, q, cut, days, ok, beta, tau)
        yield f"tau{int(tau)}", windows(mu)
    a = neighbours(f, v, coverage)
    yield "date_matched", np.maximum(0.0, c + s * a[:, :, 0])
    for k, name in [(1, "fast"), (2, "slow"), (3, "combined")]:
        yield "analogue_" + name, np.maximum(0.0, c + s * a[:, :, k])
        if not quick:
            yield "contrast_" + name, np.maximum(0.0, c + s * (a[:, :, k] - a[:, :, 0]))


def score(job):
    yr, key = job
    stride = 4 if yr in FIT else 1
    f = eval_subset(get(yr, key), stride)
    z, r, q, _ = evaluation_set(yr, key)
    q = q.iloc[::stride].reset_index(drop=True)
    assert (q.station.to_numpy() == f["stations"]).all()
    rows = [dict(year=yr, layout=key, name="seasonal", **assess(f, windows(f["mu"])))]
    for k, p in controls(f, z, r, q):
        rows.append(dict(year=yr, layout=key, name=k, **assess(f, p)))
    return rows


def main():
    rows = []
    t0 = time.monotonic()
    with ProcessPoolExecutor(3) as pool:
        for part in pool.map(score, [(y, k) for y in EARLY + DEV for k in LAYOUTS]):
            rows.extend(part)
            print(
                part[0]["year"],
                part[0]["layout"],
                round(time.monotonic() - t0, 1),
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "analogue_dev.csv", index=False, float_format="%.7f")
    print(df.groupby("name")[BASE_KEYS].mean().round(3).to_string())


if __name__ == "__main__":
    main()
