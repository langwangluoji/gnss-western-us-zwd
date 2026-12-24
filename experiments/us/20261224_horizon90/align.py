"""Compare historical reference climatologies estimated over common year spans."""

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
from separation import LEADS, stored
from state import DEV, FIT, MODEL_BACKGROUND, get


def config():
    # A small static set of spans, spatial kernels, harmonic orders and dampings.
    return {
        f"span{years}_k{k}_h{order}_w{int(100 * a)}": (years, k, order, a)
        for years in (6, 12, 20)
        for k in (0, 1, 2)
        for order in (0, 1, 2, 4)
        for a in (0.5, 1.0)
        if (k == 1 and (a == 1.0 or order in (1, 4)))
        or (a == 1.0 and order == 1 and years == 6)
    }


def fill(z, r, channel):
    """Estimate missing standardized residuals from the observed neighbours only."""
    w = kernels(r, r)[0][:, channel].astype(float)
    np.fill_diagonal(w, 0)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    seen = np.isfinite(z)
    den = seen.astype(float) @ w.T
    nbr = np.nan_to_num(z) @ w.T
    nbr = np.divide(nbr, den, out=np.zeros_like(nbr), where=den >= 0.03)
    # This is a reconstruction of the pre-year archive, never a rewriting of live records.
    return np.where(seen, z, nbr), (den >= 0.03) | seen


def inputs(z, r, cut):
    name, order = MODEL_BACKGROUND
    ok, b, v = seasonals(z[:cut], cut, order)
    stop = np.arange(cut)
    mu = annual(stop, order) @ b.T
    sig = np.sqrt(np.clip(annual(stop, 2) @ v.T, 100.0, 6400.0))
    return r[ok], b, v, (z[:cut, ok] - mu) / sig


def adjustments(a, seen, cut, span, order):
    start = max(0, cut - round(YEAR * span))
    x = annual(np.arange(start, cut), order)
    u = x.shape[1]
    h = seen[start:].astype(float)
    M = (h.T @ (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)).reshape(-1, u, u)
    b = (np.where(h, a[start:], 0.0).T @ x)[..., None]
    reg = np.diag(np.r_[10, np.repeat(100.0, 2 * order)])
    return np.linalg.solve(M + reg, b)[..., 0]


def aligned(f, z, r, q, variants):
    cut = int(f["cut"])
    ref, coef, var, x = inputs(z[:cut], r, cut)
    assert (ref.station.values == f["refs"]).all()
    days = np.arange(f["orig"][0], f["orig"][-1] + 91)
    geom, degree = MODEL_BACKGROUND
    W = weights(ref, q, geom)
    mu = annual(days, degree) @ coef.T
    scale = np.sqrt(np.clip(annual(days, 2) @ var.T, 100.0, 6400.0))
    for k in sorted(set(c[1] for c in variants.values())):
        a, seen = fill(x, ref, k)
        for name, (span, chan, order, alpha) in variants.items():
            if chan != k:
                continue
            b = adjustments(a, seen, cut, span, order)
            shift = annual(days, order) @ b.T
            u = mapped(mu + alpha * scale * shift, ref, q, geom, W)
            yield name, u.astype("f4"), b, alpha


def evaluate(job):
    yr, key = job
    thin = 4 if yr in FIT else 1
    f = eval_subset(get(yr, key), thin)
    f.update({k: d[:, ::thin] for k, d in stored(yr, key).items()})
    z, r, q, _ = evaluation_set(yr, key)
    q = q.iloc[::thin].reset_index(drop=True)
    rows = []

    def row(k, s):
        return dict(year=yr, layout=key, name=k, **assess(f, windows(s)))

    for v in ("mu", "season", "twelve"):
        rows.append(row(v, f[v]))
    for name, c, _, _ in aligned(f, z, r, q, config()):
        rows.append(row(name, c))
        if name.endswith("w100"):
            rows.append(row("mid_" + name, 0.5 * (c + f["season"])))
    return rows


def summarize(df, ref, filename):
    v = df.groupby(["name", "year"])[BASE_KEYS].mean()
    rel = np.log(v.div(v.xs(ref, level="name"), level="year"))
    out = v.groupby("name").mean()
    a = rel[LEADS].mean(axis=1)
    out["score"] = a.groupby("name").mean()
    for where, years in [("early", EARLY), ("later", DEV)]:
        out[where] = (
            a[a.index.get_level_values("year").isin(years)].groupby("name").mean()
        )
    out["wins"] = (a < 0).groupby("name").sum()
    out["passes"] = (
        (out.early < 0) & (out.later < 0) & (out["D31-90"] <= out.at[ref, "D31-90"])
    )
    out = out.sort_values("score")
    out.to_csv(HERE / (filename + "_risk.csv"), float_format="%.8f")
    print(
        out.drop(columns=["D1", "D2-7", "D8-14"]).head(8).round(5).to_string(),
        flush=True,
    )
    print("pass", out.index[out.passes].tolist(), flush=True)


if __name__ == "__main__":
    rows = []
    t = time.monotonic()
    with ProcessPoolExecutor(3) as pool:
        for block in pool.map(evaluate, [(y, k) for y in EARLY + DEV for k in LAYOUTS]):
            rows.extend(block)
            print(
                block[0]["year"],
                block[0]["layout"],
                round(time.monotonic() - t, 1),
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "alignment_dev.csv", index=False, float_format="%.7f")
    summarize(df, "season", "alignment")
