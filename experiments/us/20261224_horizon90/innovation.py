"""Dynamic departures from a common six-year reference climatology. No query histories."""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from align import aligned, config, summarize
from background import evaluation_set
from bank import kernels
from compare import assess, windows
from daily import HERE, LAYOUTS, OUT, sha
from filters import EARLY, direct, eval_subset, pooled
from season import annual
from separation import compose, fast_linear, fit_slow
from state import DEV, FIT, get

ALIGN = "span6_k0_h1_w100"
DIR = OUT / "innovation"
SPANS = ((0, 6), (0, 29), (0, 89), (90, 364), (0, 364))


def aligned_cycle(f, z, r, q):
    name, c, b, a = next(aligned(f, z, r, q, {ALIGN: config()[ALIGN]}))
    assert name == ALIGN and a == 1
    return c, b


def histories(f, z, r, q, b, shift=0):
    """Standardized residuals around the aligned climate, ending at issue minus shift."""
    from background import seasonals

    cut = int(f["cut"])
    good, coef, var = seasonals(z[:cut], cut, 4)
    ref = r[good].reset_index(drop=True)
    assert np.array_equal(ref.station.values, f["refs"]) and shift >= 0
    end = f["orig"][-1] + 1 - shift
    first = f["orig"][0] - 364 - shift
    t = np.arange(first, end)
    assert first >= 0
    mu = annual(t, 4) @ coef.T
    s = np.sqrt(np.clip(annual(t, 2) @ var.T, 100.0, 6400.0))
    u = (z[first:end, good] - mu) / s - annual(t, 1) @ b.T
    w = kernels(q, ref)[0][:, [0, 1, 3, 4]].reshape(-1, len(ref)).T
    numer = np.nan_to_num(u).astype("f4") @ w
    den = np.isfinite(u).astype("f4") @ w
    v = np.divide(numer, den, out=np.zeros_like(numer), where=den >= 1.0e-6)
    p = np.arange(364, len(t))
    valid = np.vstack([np.zeros((1, v.shape[-1])), np.cumsum(den >= 1.0e-6, axis=0)])
    prefix = np.vstack([np.zeros((1, v.shape[-1])), np.cumsum(v, axis=0, dtype=float)])
    cols = []
    for start, stop in SPANS:
        n = valid[p + 1 - start] - valid[p - stop]
        num = prefix[p + 1 - start] - prefix[p - stop]
        x = np.divide(
            num, n, out=np.zeros_like(num), where=n >= 0.5 * (stop - start + 1)
        ).reshape(len(p), len(q), 4)
        cols += [x[..., 0] - x[..., 2], x[..., 2], x[..., 3] - x[..., 2]]
    phase = annual(f["orig"], 1)
    # Seasonal interactions are functions of the issue date and observation histories.
    for j in (3, 4, 6, 7):
        cols += [cols[j] * phase[:, i, None] for i in (1, 2)]
    return np.stack(cols, axis=-1).astype("f4")


def family(st):
    groups = {
        "week": [0, 1],
        "month": [3, 4],
        "quarter": [6, 7],
        "old": [9, 10],
        "year": [12, 13],
        "near": [3],
        "region": [4],
        "terrain": [5, 4],
        "medium": [3, 4, 6, 7],
        "all": [3, 4, 6, 7, 9, 10],
        "local": [0, 3, 6, 9],
        "clock": [3, 4, *range(15, 19)],
        "clock_quarter": [6, 7, *range(19, 23)],
    }
    out = {"zero": fit_slow(st, [])}
    for name, ix in groups.items():
        out[name] = fit_slow(st, ix)
        if name in ["month", "all", "quarter", "year", "near", "clock"]:
            out[name + "_smooth"] = fit_slow(st, ix, profile="smooth")
            out[name + "_ridge"] = fit_slow(st, ix, penalty=0.1)
    return out


def prep(job):
    yr, key = job
    f = get(yr, key)
    z, r, q, _ = evaluation_set(yr, key)
    c, b = aligned_cycle(f, z, r, q)
    x = histories(f, z, r, q, b)
    assert np.isfinite(x).all()
    p = DIR / f"{yr}_{key}.npz"
    stats = {}
    if yr in FIT:
        y = windows(f["labels"])
        ok = np.isfinite(y).all(-1)
        X = x[ok].astype(float)
        Y = ((y[ok] - windows(c)[ok]) / windows(f["scale"])[ok]).astype(float)
        stats = dict(A=X.T @ X, B=X.T @ Y, n=len(X))
    np.savez(p, season=c, x=x, **stats)
    return [yr, key, sha(p)]


def sufficient(years):
    rows = []
    for y in years:
        for k in LAYOUTS:
            with np.load(DIR / f"{y}_{k}.npz") as v:
                rows.append((v["A"], v["B"], int(v["n"])))
    a, b, n = [sum(p) for p in zip(*rows)]
    return a / n, b / n, n


def verify(yr):
    years = [y for y in FIT if y < yr]
    estimates = family(sufficient(years))
    coef = direct(pooled(years), end=1)
    rows = []
    for key in LAYOUTS:
        step = 4 if yr in FIT else 1
        f = eval_subset(get(yr, key), step)
        with np.load(DIR / f"{yr}_{key}.npz") as d:
            f["season"] = d["season"][:, ::step]
            x = d["x"][:, ::step]
        h = fast_linear(f, coef)
        rows.append(
            dict(year=yr, layout=key, name="aligned", **assess(f, windows(f["season"])))
        )
        for name, b in estimates.items():
            pred = compose(f, h, x @ b.astype("f4"))
            rows.append(dict(year=yr, layout=key, name=name, **assess(f, pred)))
    return rows


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    t = time.monotonic()
    items = []
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for item in pool.map(prep, [(y, k) for y in FIT + DEV for k in LAYOUTS]):
            print(*item[:2], round(time.monotonic() - t, 2), flush=True)
            items.append(item)
        pd.DataFrame(items, columns=["year", "layout", "sha256"]).to_csv(
            HERE / "innovation_digests.csv", index=False
        )
        for block in pool.map(verify, EARLY + DEV):
            rows.extend(block)
            print(
                "verification",
                block[0]["year"],
                round(time.monotonic() - t, 2),
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "innovation_dev.csv", index=False, float_format="%.7f")
    check = pd.read_csv(HERE / "alignment_dev.csv").query("name==@ALIGN")
    for k in ["D1", "D30", "D90", "D31-90"]:
        actual = df[df.name == "aligned"][k].to_numpy()
        np.testing.assert_allclose(actual, check[k].to_numpy(), atol=4e-6)
    summarize(df, "zero", "innovation")
