"""Learn regularized spatial and temporal response functions by forward year folds."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from bank import LAGS, NCHAN
from compare import assess, windows
from daily import HERE, LAYOUTS, OUT, sha
from scipy.linalg import solve
from state import DEV, FIT, get

STATS = OUT / "moments"
BINS = np.array([b - a + 1 for a, b in LAGS], dtype="f4")
CLOCK = np.arange(1, 91, dtype=float)
EARLY = list(range(2011, 2017))
BASE_KEYS = ["D1", "D2-7", "D8-14", "D30", "D90", "D1-30", "D1-90", "D31-90"]


def components(f, mask=None):
    """All features have origin by station leading axes, with no target history."""
    n, m = f["bank"].shape[:2]
    a = f["bank"]
    t = f["tail"]
    geo = np.broadcast_to(f["coords"][None], (n, m, f["coords"].shape[1]))
    dense = f["density"]
    aux = f["aux"]
    if mask is not None:
        a, t, geo, dense, aux = (x[mask] for x in (a, t, geo, dense, aux))
    dims = a.shape[:-2]

    def flatten(x):
        return x.reshape(*dims, -1)

    today = a[..., 0, :]
    last = t[..., 1, :]
    year = (a * BINS[:, None]).sum(-2) / 365.0
    days90 = (a[..., :8, :] * BINS[:8, None]).sum(-2) / 90.0
    # Only geometry, observed support and actual reference anomalies enter interactions.
    u = np.stack(
        [
            today[..., 0],
            today[..., 1] - today[..., 0],
            today[..., 4] - today[..., 0],
            today[..., 6] - today[..., 7],
            today[..., 8] - today[..., 9],
            today[..., 0] - a[..., 1, 0],
            last[..., 0],
            last[..., 1],
            last[..., 6] - last[..., 7],
            last[..., 8] - last[..., 9],
        ],
        -1,
    )
    ground = np.stack(
        [
            (geo[..., 0] - 0.85) / 0.8,
            geo[..., 3] - 1.25,
            (geo[..., 4] - 1.1) * 3,
            geo[..., 5] * 7,
            geo[..., 6] * 7,
            geo[..., 7] * 3,
        ],
        -1,
    )
    den = np.stack(
        [
            (aux[..., 5] - 1.0) * 2,
            (aux[..., 0] - 0.9) * 3,
            dense[..., 0] - 2.0,
            dense[..., 1] * 2,
            (dense[..., 2] - 0.45) * 2,
            dense[..., 3] - 2,
        ],
        -1,
    )
    syn = np.stack(
        [
            today[..., 0],
            today[..., 1] - today[..., 0],
            last[..., 0],
            today[..., 6] - today[..., 7],
            today[..., 8] - today[..., 9],
        ],
        -1,
    )

    def mod(z):
        return flatten(u[..., None, :] * np.clip(z[..., :, None], -2.5, 2.5)).astype(
            "f4"
        )

    return dict(
        day=flatten(a),
        hour=flatten(t),
        annual=year,
        quarter=days90,
        land=mod(ground),
        network=mod(den),
        weather=mod(syn),
    )


def vector(parts):
    return np.concatenate(list(parts.values()), axis=-1)


def mapping(parts):
    i = 0
    sel = {}
    for name, x in parts.items():
        sel[name] = np.arange(i, i + x.shape[-1])
        i += x.shape[-1]
    return sel


def moments(yr):
    assert yr in FIT
    target = STATS / f"{yr}.npz"
    n = 0
    for key in LAYOUTS:
        d = get(yr, key)
        y = windows(d["labels"])
        ok = np.isfinite(y).all(-1)
        parts = components(d, ok)
        X = vector(parts).astype("f8")
        Y = ((y[ok] - windows(d["mu"])[ok]) / windows(d["scale"])[ok]).astype("f8")
        assert np.isfinite(X).all() and np.isfinite(Y).all()
        xtx = X.T @ X
        xty = X.T @ Y
        if n == 0:
            A = xtx
            B = xty
        else:
            A += xtx
            B += xty
        n += len(Y)
    np.savez(target, A=A, B=B, n=n, **mapping(parts))
    return [yr, n, len(A), sha(target)]


def pooled(years=FIT):
    a = []
    b = []
    n = 0
    for yr in years:
        with np.load(STATS / f"{yr}.npz") as d:
            a.append(d["A"])
            b.append(d["B"])
            n += int(d["n"])
            idx = {k: d[k] for k in d if k not in ("A", "B", "n")}
    return dict(A=sum(a) / n, B=sum(b) / n, n=n, **idx)


def fit(st, cols, penalty):
    ix = np.concatenate(cols)
    pen = np.concatenate([np.full(len(c), v) for c, v in zip(cols, penalty)])
    assert len(ix) == len(pen) and len(ix) == len(np.unique(ix))
    X = st["A"][np.ix_(ix, ix)]
    Y = st["B"][ix]
    coef = np.zeros_like(st["B"])
    coef[ix] = solve(X + np.diag(pen), Y, assume_a="pos")
    return coef


def indices(st, ndirection=True):
    n = NCHAN if ndirection else 6
    day = st["day"].reshape(-1, NCHAN)[:, :n]
    hour = st["hour"].reshape(-1, NCHAN)[:, :n]
    return day, hour


def direct(
    st,
    begin=0,
    end=10,
    hours=True,
    directions=True,
    penalty=0.015,
    interactions=None,
    hpen=0.005,
):
    day, hour = indices(st, directions)
    cols = [day[begin:end].ravel()]
    reg = [penalty]
    if hours:
        cols.append(hour.ravel())
        reg.append(hpen)
    if interactions:
        for k, v in interactions.items():
            cols.append(st[k])
            reg.append(v)
    return fit(st, cols, reg)


def background_correction(st, kind, penalty=0.015, directions=True):
    # These regressions see no subdaily fields and never encode target observations.
    if kind == "none":
        return np.zeros_like(st["B"])
    if kind == "scalar":
        return fit(st, [st["annual"][:1]], [0.0])
    if kind == "annual":
        return fit(st, [st["annual"]], [0.01])
    if kind == "quarter":
        return fit(st, [st["quarter"]], [0.01])
    if kind == "local":
        return fit(st, [st["day"].reshape(-1, NCHAN)[4:, 0]], [0.01])
    return direct(
        st, begin=int(kind), hours=False, directions=directions, penalty=penalty
    )


def separated(allcoef, slow, days=4.0, offset=1.0, smooth=True, slow_weight=1.0):
    # Smoothly return to a slow response after the first day. Preserve exact lead 1.
    tail = slow[:, 7:].mean(1, keepdims=True) if smooth else slow
    w = np.exp(-np.maximum(0.0, CLOCK - offset) / days)
    return w * allcoef + (1.0 - w) * slow_weight * tail


def models(st):
    scalar = fit(st, [st["day"][:1]], [0.0])
    slow = background_correction(st, "4")
    long = direct(st, hours=False)
    full = direct(st)
    week = direct(st, end=4)
    fast = direct(st, end=4, hours=False)
    base = separated(full, slow)
    models = {
        "local_regression": scalar,
        "damped_daily": scalar * np.exp(-np.maximum(0, CLOCK - 2) / 5),
        "week_daily": fast,
        "annual_daily": long,
        "hour_week": week,
        "hour_annual": full,
        "split": base,
        "no_hour": separated(long, slow),
        "no_slow": separated(week, np.zeros_like(week)),
        "no_direction": separated(
            direct(st, directions=False),
            background_correction(st, "4", directions=False),
        ),
        "slow_only": separated(slow, slow),
        "no_smoothing": separated(full, slow, smooth=False),
    }
    for d in [2, 7, 14]:
        models[f"decay_{d}"] = separated(full, slow, days=d)
    for w in [0, 0.25, 0.5, 0.75]:
        models[f"shrink_{w}"] = separated(full, slow, slow_weight=w)
    for k in ["scalar", "annual", "quarter", "local", "5", "6", "7", "8"]:
        b = background_correction(st, k)
        models[f"memory_{k}"] = separated(full, b)
        if k in ("scalar", "annual"):
            models[k + "_baseline"] = np.broadcast_to(
                b[:, 7:].mean(1, keepdims=True), b.shape
            )
    for k in ["land", "network", "weather", "both", "all"]:
        mods = {"both": ["land", "network"], "all": ["land", "network", "weather"]}.get(
            k, [k]
        )
        models[k] = separated(direct(st, interactions={n: 0.07 for n in mods}), slow)
    for p in [0.001, 0.005, 0.05, 0.15]:
        models[f"ridge_{p}"] = separated(
            direct(st, penalty=p, hpen=p / 3.0),
            background_correction(st, "4", penalty=p),
        )
    return models


def prediction(f, x, beta):
    ix = np.any(beta != 0, axis=1)
    c = windows(f["mu"])
    if not ix.any():
        return c.copy()
    # Contiguous arrays give consistent BLAS behavior on Windows.
    z = np.ascontiguousarray(x[..., ix]) @ np.ascontiguousarray(beta[ix], dtype="f4")
    return np.maximum(0.0, c + z * windows(f["scale"]))


def eval_subset(f, thin):
    len(f["stations"])
    if thin == 1:
        return f
    return {
        k: (
            v[:, ::thin]
            if k in ("bank", "tail", "aux", "density", "mu", "scale", "labels")
            else v[::thin]
            if k in ("coords", "stations")
            else v
        )
        for k, v in f.items()
    }


def prequential(yr):
    cutoff = min(yr, 2017)
    stat = pooled([y for y in FIT if y < cutoff])
    rows = []
    models0 = models(stat)
    sample = 4 if yr in FIT else 1
    for key in LAYOUTS:
        f = eval_subset(get(yr, key), sample)
        x = vector(components(f))
        for name, b in dict(seasonal=np.zeros_like(stat["B"]), **models0).items():
            p = prediction(f, x, b)
            summary = assess(f, p)
            rows.append(
                dict(
                    year=yr,
                    layout=key,
                    stride=sample,
                    name=name,
                    nfit=stat["n"],
                    **summary,
                )
            )
    return rows


def screen():
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for res in pool.map(prequential, EARLY + DEV):
            rows.extend(res)
            print("validation", res[0]["year"], len(res), flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(HERE / "filter_dev.csv", index=False, float_format="%.6f")
    summary(f)


def summary(f):
    g = f.groupby(["year", "name"])[BASE_KEYS].mean()
    baseline = g.xs("seasonal", level="name")
    rel = np.log(g.div(baseline, level="year"))
    groups = dict(
        short=["D1", "D2-7"], days=["D30", "D90"], periods=["D1-30", "D1-90", "D31-90"]
    )
    stats = pd.DataFrame({k: rel[v].mean(axis=1) for k, v in groups.items()})
    stats["risk"] = stats.mean(1)
    m = stats.groupby("name").mean()
    m["sd"] = stats.risk.groupby("name").std()
    m["dev"] = stats.loc[DEV, :].risk.groupby("name").mean()
    m["pre"] = stats.loc[EARLY, :].risk.groupby("name").mean()
    print(m.sort_values("risk").round(5).to_string())
    m.to_csv(HERE / "filter_risk.csv", float_format="%.7f")


if __name__ == "__main__":
    STATS.mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(moments, FIT):
            print("moments", r[:3], flush=True)
            rows.append(r)
    pd.DataFrame(rows, columns=["year", "n", "columns", "sha256"]).to_csv(
        HERE / "moment_inputs.csv", index=False
    )
    screen()
