"""Variogram sensitivity after a boundary selection on reference-only data."""

from concurrent.futures import ProcessPoolExecutor
import time
from itertools import product
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from frames import (
    BASE,
    LOCAL,
    REGIONS,
    START,
    HERE,
    utc,
    context,
    reference,
    save,
    timetable,
    timeline,
    table,
    digest,
    read,
    cartesian,
)
from domain import HIST, inputs, STORE
from products import properties
from local_kriging import (
    GRID,
    RANGES,
    NUGGETS,
    HEIGHTS,
    select_residuals,
    HERE as KERNELS,
)
from geostatistics import spatial_inputs, FILE

LENGTHS = (1.4, 1.8, 2.2, 2.7, 3.2, 4.0, 6.0, np.inf)
EXP = [("exponential", r) for r in (*RANGES, 1400, 3000)]
MAT = [("matern32", r) for r in RANGES]
POW = [("power", p) for p in (0.5, 0.8, 1.0, 1.2, 1.5)]
ERROR = (1.0e-4, 0.01, 0.04, 0.16)
DEST = LOCAL / "wide"


def raw(d, kind, arg):
    if kind == "power":
        return (d / 100) ** arg
    if kind == "matern32":
        a = d * np.sqrt(3) / arg
        return 1.0 - (1.0 + a) * np.exp(-a)
    assert kind == "exponential"
    return -np.expm1(-d / arg)


def menu():
    old = [
        ("exponential", r, n / raw(100.0, "exponential", r), HEIGHTS)
        for r, n in product(RANGES, NUGGETS)
    ]
    new = [
        (kind, arg, n, LENGTHS) for (kind, arg), n in product(EXP + MAT + POW, ERROR)
    ]
    return old + new


def candidates():
    result = []
    for i, (kind, arg, n, heights) in enumerate(menu()):
        for h in heights:
            result.append(
                dict(
                    kind=kind,
                    parameter=arg,
                    nugget_at_100=n,
                    height_km=h,
                    original=i < 15,
                )
            )
    return pd.DataFrame(result)


def ordinary(distances, between, kind, arg, nugget):
    """Semivariogram form up to an irrelevant multiple of the all-ones matrix."""
    norm = raw(100.0, kind, arg)
    g = raw(between, kind, arg) / norm
    r = raw(distances, kind, arg) / norm
    a = np.ones((len(g), 25, 25))
    a[:, :24, :24] = g - nugget * np.eye(24)
    a[:, 24, 24] = 0
    rhs = np.ones((len(g), 25, 1))
    rhs[:, :24, 0] = r
    w = np.linalg.solve(a, rhs)[:, :24, 0]
    assert np.max(abs(w.sum(-1) - 1)) < 1.0e-9
    return w


def sweep(g, q, x, parameters):
    """Factor each actual site-neighbour set once per covariance."""
    _, dx, height, _ = spatial_inputs(g, q)
    sep = cdist(g[:, :2], g[:, :2]) * 1.0e3
    shape = (len(x), len(q))
    patterns, inverse = np.unique(np.isfinite(x), axis=0, return_inverse=True)
    rows = []
    for ok in patterns:
        assert ok.sum() >= 24
        ids = np.flatnonzero(ok)[dx[:, ok].argsort(1)[:, :24]]
        rows.append(np.column_stack([np.arange(len(q)), ids]))
    unique, group = np.unique(np.vstack(rows), axis=0, return_inverse=True)
    membership = group.reshape(len(patterns), len(q))[inverse.ravel()]
    width = sum(len(p[-1]) for p in parameters)
    out = np.zeros((*shape, width))
    # For duplicate hourly masks aggregate only indices, retaining every wet delay.
    order = membership.ravel().argsort()
    labels = membership.ravel()[order]
    for a in range(0, len(unique), 768):
        u = unique[a : a + 768]
        site, ids = u[:, 0], u[:, 1:]
        rel = height[site[:, None], ids] / 1000.0
        d = dx[site[:, None], ids]
        pair = sep[ids[:, :, None], ids[:, None, :]]
        lo, hi = np.searchsorted(labels, [a, a + len(u)])
        keys = order[lo:hi]
        dest, site = np.divmod(keys, len(q))
        local = labels[lo:hi] - a
        val = x[dest[:, None], ids[local]]
        assert np.isfinite(val).all()
        lifts = {}
        i = 0
        for kind, arg, n, heights in parameters:
            if heights not in lifts:
                lifts[heights] = np.exp(
                    np.clip(rel[:, :, None] / np.array(heights), -1, 1)
                )
            w = ordinary(d, pair, kind, arg, n)
            # Bound the gathered tensor for common network configurations.
            j = i + len(heights)
            for start in range(0, len(dest), 5000):
                b = slice(start, start + 5000)
                ix = local[b]
                out[dest[b], site[b], i:j] = np.einsum(
                    "nc,ncl->nl", val[b] * w[ix], lifts[heights][ix]
                )
            i = j
        assert i == width
    return out


def west_calibrate():
    sample = inputs()
    history = HIST / "series/references.npz"
    assert digest(history) == read(HERE / "reference_snapshot.json")["first_product"]
    z = properties("references")
    np.testing.assert_array_equal(z.station, sample["refs"])
    xyz = cartesian(z)
    _, groups = connected_components(cdist(xyz, xyz) < 5.0, directed=False)
    rng = np.random.default_rng(251245)
    folds = (rng.permutation(max(groups) + 1) % 8)[groups]
    ts = timetable(utc("2024-01-01"), utc("2025-01-01"))
    with np.load(history) as inp:
        np.testing.assert_array_equal(inp["names"], z.station)
        hours = inp["hourly"].transpose(0, 2, 1).reshape(-1, len(z))
        obs = hours[ts - utc("2021-01-01")].astype(float)
    groups = pd.DataFrame(dict(station=z.station, group=groups, fold=folds))
    table(BASE / "western_reference_folds.csv", groups)
    return sample["g"].astype(float), obs, folds


def calibration(region):
    if region == "west":
        g, obs, folds = west_calibrate()
    else:
        from frames import folds as split

        src, _, z = reference(region)
        folds = split(region)
        g = context(region)[0]["g"].astype(float)
        obs = z[timeline("2021") - START].astype(float)
        assert len(src) == g.shape[0]
    settings = candidates()
    trial = np.full((*obs.shape, len(settings)), np.nan)
    held = np.full(obs.shape, np.nan)
    for i in range(8):
        ids = np.flatnonzero(folds == i)
        obs_in = obs.copy()
        obs_in[:, ids] = np.nan
        ix = np.flatnonzero(np.isfinite(obs_in).sum(-1) >= 24)
        trial[np.ix_(ix, ids)] = sweep(g, g[ids], obs_in[ix], menu())
        held[np.ix_(ix, ids)] = obs[np.ix_(ix, ids)]
    error, n, k = select_residuals(trial, held)
    if region != "west":
        previous = pd.read_csv(BASE / "kriging_screen.csv")
        target = previous.loc[previous.region == region, "score"]
        np.testing.assert_allclose(error[: len(GRID)], target, atol=1.0e-8, rtol=0)
    ix0 = int(error[: len(GRID)].argmin())
    ix1 = int(error.argmin())
    return settings.assign(
        region=region,
        score=error,
        sites=n,
        observations=k,
        narrow=settings.index == ix0,
        wide=settings.index == ix1,
    )


def spec(row):
    return (
        row.kind,
        float(row.parameter),
        float(row.nugget_at_100),
        (float(row.height_km),),
    )


def estimator(region):
    start = time.monotonic()
    f = DEST / f"{region}.npz"
    if region == "west":
        sample = inputs()
        check = FILE
    else:
        sample = context(region)[0]
        check = KERNELS / f"{region}.npz"
    q, g = [sample[k].astype(float) for k in ("q", "g")]
    x = sample["z"][sample["ts"] - int(sample["start"])].astype(float)
    settings = calibration(region)
    original = settings.query("original and parameter==250 and height_km==2.2").iloc[1]
    np.testing.assert_allclose(
        original.nugget_at_100 * raw(100.0, "exponential", 250), 0.01
    )
    selected = [
        original,
        settings[settings.narrow].iloc[0],
        settings[settings.wide].iloc[0],
    ]
    pred = sweep(g, q, x, [spec(row) for row in selected])
    with np.load(check) as known:
        mismatch = np.max(np.abs(pred[:, :, 0] - known["kriging"]))
        assert mismatch < 1.0e-7, mismatch
        if region != "west":
            np.testing.assert_allclose(
                pred[:, :, 1], known["local"], rtol=0, atol=1.0e-7
            )
    sha = save(f, ts=sample["ts"], local=pred[..., 1], wide=pred[..., 2])
    print(
        region,
        round(time.monotonic() - start, 1),
        [round(t.score, 4) for t in selected],
        spec(selected[-1]),
        flush=True,
    )
    info = dict(
        region=region,
        forecasts=sha,
        original=digest(check),
        replay_max_mm=mismatch,
        program=digest(BASE / "wide.py"),
        grid_rows=len(settings),
        issues=len(x),
        targets=len(q),
    )
    return settings, info


if __name__ == "__main__":
    if (STORE / "verification").exists() or (LOCAL / "target").exists():
        raise RuntimeError("Already opened")
    with ProcessPoolExecutor(max_workers=3) as executor:
        logs, records = zip(*executor.map(estimator, ("west", *REGIONS)))
    table(BASE / "wide_screen.csv", pd.concat(logs, ignore_index=True))
    table(BASE / "wide_index.csv", pd.DataFrame(records))
