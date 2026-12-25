"""Fit local kriging settings to 2021 reference folds, without target series."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from frames import (
    BASE,
    LOCAL,
    REGIONS,
    START,
    FIRST,
    context,
    reference,
    timeline,
    labels,
    table,
    save,
    digest,
)
from geostatistics import spatial_inputs, solve

RANGES = (75, 150, 250, 400, 700)
NUGGETS = (0.002, 0.01, 0.05)
HEIGHTS = (1.4, 2.2, 3.2, np.inf)
GRID = list(product(RANGES, NUGGETS, HEIGHTS))
DEFAULT = (250, 0.01, 2.2)
HERE = LOCAL / "kriging"


def parameters(g, q, values, ranges=RANGES, nuggets=NUGGETS, heights=HEIGHTS):
    """Ordinary kriging for each requested covariance. Output ends with the grid axes."""
    _, dx, h, _ = spatial_inputs(g, q)
    sep = np.linalg.norm(g[:, None, :2] - g[None, :, :2], axis=-1) * 1e3
    groups, inverse = np.unique(np.isfinite(values), axis=0, return_inverse=True)
    out = np.full(
        (len(values), len(q), len(ranges), len(nuggets), len(heights)), np.nan
    )
    lifted = np.exp(
        np.clip(h[None, :, :] / (1e3 * np.asarray(heights)[:, None, None]), -1, 1)
    )
    for b, ok in enumerate(groups):
        if ok.sum() < 24:
            raise ValueError("Too few active references")
        rows = np.flatnonzero(inverse.ravel() == b)
        ids = np.flatnonzero(ok)[dx[:, ok].argsort(1)[:, :24]]
        d = np.take_along_axis(dx, ids, axis=-1)
        between = sep[ids[:, :, None], ids[:, None, :]]
        y = values[rows][:, ids]
        for i, length in enumerate(ranges):
            rq = np.exp(-d / length)
            corr = np.exp(-between / length)
            rhs = np.stack([rq, np.ones_like(rq)], -1)
            for j, nugget in enumerate(nuggets):
                sys = corr + nugget * np.eye(24)
                temp = np.linalg.solve(sys, rhs)
                v, u = temp[:, :, 0], temp[:, :, 1]
                w = v + u * ((1 - v.sum(-1, keepdims=True)) / u.sum(-1, keepdims=True))
                assert np.abs(w.sum(-1) - 1).max() < 1e-9
                factors = np.take_along_axis(lifted, ids[None], axis=-1)
                out[rows, :, i, j, :] = np.einsum("nmj,hmj->nmh", y * w[None], factors)
    assert np.isfinite(out).all()
    return out.reshape(len(out), len(q), -1)


def calibration_cases(r):
    """Re-observe only 2021 folds which were hidden in constructing the forecasts."""
    g, _, z = reference(r)
    ts = timeline("2021")
    obs = labels(z[: FIRST - START], ts, START)
    allow = np.zeros(obs.shape[:2], dtype=bool)
    for fold in range(8):
        _, ix, ids = context(r, fold)
        allow[np.ix_(ix, ids)] = True
    assert (np.isfinite(obs).sum((1, 2)) > 0).any()
    return np.where(allow[..., None], obs, np.nan)


def select_residuals(p, y):
    """RMSE at each station before averaging over stations."""
    assert p.shape[:2] == y.shape
    obs = np.isfinite(y)
    assert np.isfinite(p[obs]).all()
    n = obs.sum(0)
    sites = n >= 60
    assert sites.any()
    sq = np.where(obs[..., None], (p - y[..., None]) ** 2, 0).sum(0)
    risk = np.sqrt(sq[sites] / n[sites, None]).mean(0)
    return risk, int(sites.sum()), int(n[sites].sum())


def empirical(reg):
    ref, _, _ = reference(reg)
    cv = np.full((len(timeline("2021")), len(ref), len(GRID)), np.nan)
    for fold in range(8):
        data, ix, ids = context(reg, fold)
        x = data["z"][data["ts"] - START].astype(float)
        g, q = data["g"].astype(float), data["q"].astype(float)
        assert not np.isfinite(x[:, ids]).any()
        cv[np.ix_(ix, ids)] = parameters(g, q, x)
    y = calibration_cases(reg)[:, :, 0]
    errors, n, nobs = select_residuals(cv, y)
    best = int(np.argmin(errors))
    length, nugget, height = GRID[best]
    grid = pd.DataFrame(GRID, columns=["range_km", "nugget", "height_km"])
    grid = grid.assign(
        region=reg,
        score=errors,
        chosen=np.arange(len(errors)) == best,
        sites=n,
        records=nobs,
    )
    sample, ix, ids = context(reg)
    obs = sample["z"][sample["ts"] - START].astype(float)
    g, q = sample["g"].astype(float), sample["q"].astype(float)
    fixed, attributes = solve(g, q, obs)
    check = parameters(g, q, obs, [250], [0.01], [2.2, np.inf])
    for i, k in enumerate(("kriging", "kriging_raw")):
        np.testing.assert_allclose(fixed[k], check[:, :, i], rtol=1e-9, atol=1e-8)
    new = parameters(g, q, obs, [length], [nugget], [height])[:, :, 0]
    f = HERE / (reg + ".npz")
    sha = save(
        f,
        ts=sample["ts"],
        cv=cv[:, :, best],
        local=new,
        nearest_km=attributes["km"],
        inside=attributes["interior"],
        **fixed,
    )
    print(
        reg,
        n,
        nobs,
        "local",
        GRID[best],
        float(errors[best]),
        "fixed",
        float(errors[GRID.index(DEFAULT)]),
        flush=True,
    )
    record = dict(
        region=reg,
        data=sha,
        ref=digest(LOCAL / "reference" / (reg + ".npz")),
        issues=len(ix),
        sites=len(ids),
        minimum=int(np.isfinite(obs).sum(1).min()),
        active_median=float(np.median(np.isfinite(obs).sum(1))),
        distance_median_km=float(np.median(attributes["km"])),
        interior=float(attributes["interior"].mean()),
    )
    return grid, record


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        tables, manifest = zip(*pool.map(empirical, REGIONS))
    table(BASE / "kriging_screen.csv", pd.concat(tables, ignore_index=True))
    table(BASE / "kriging_index.csv", pd.DataFrame(manifest))
