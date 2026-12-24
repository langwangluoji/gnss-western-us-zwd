"""Estimate pre-year seasonal surfaces under alternative elevation and relief laws.

All conditional interpolation weights depend solely on a reference network,
its pre-year fitted field and the query/static coordinates. No target history.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from align import inputs, adjustments, fill, summarize
from background import design, evaluation_set
from compare import assess, windows
from daily import GF, OUT, HERE, LAYOUTS, dump, sha
from filters import EARLY, eval_subset
from innovation import DIR
from season import YEAR, annual, xy
from state import DEV, FIT, get

FINE = GF / "dem_v1/station_terrain.csv"
EXTRA = OUT / "srtm_strata.csv"
STORE = OUT / "terrain_cycle"
NAMES = ("aligned", "height_trend", "relief", "varying", "lapse", "ridge_land")
ALL = (*NAMES, "stack", "season_stack")


@lru_cache(maxsize=1)
def fine_data():
    a = pd.read_csv(FINE)
    d = pd.DataFrame(
        dict(
            station=a.station,
            fraction=a.fraction_5,
            relief=a.relief_5,
            slope=np.hypot(a.east_5, a.north_5),
        )
    )
    b = pd.concat([d, pd.read_csv(EXTRA)], ignore_index=True)
    assert b.station.is_unique
    frac = b.fraction.to_numpy() >= 0.5
    # Centered neutral effects when less than half the neighbourhood is observed.
    b["rel"] = np.where(frac, np.log1p(b.relief / 100) - 0.70, 0)
    b["tilt"] = np.where(frac, np.log1p(b.slope / 0.025) - 0.65, 0)
    assert np.isfinite(b[["rel", "tilt"]].to_numpy()).all()
    return b.set_index("station")


def factors(s):
    z = design(s, "hxycrg")
    h, x, y, c = z[:, 1:5].T
    f = fine_data().loc[s.station]
    local = np.c_[z[:, 5:7], s.slope_e / 0.15, s.slope_n / 0.15, f.rel, f.tilt]
    return z, np.c_[h * x, h * y, h * (c - 1.5), h * h / 2], local


def covariance(a, b, name):
    d = cdist(xy(a), xy(b))
    u, _, la = factors(a)
    v, _, lb = factors(b)
    h, g = u[:, 1] - 1, v[:, 1] - 1
    dh = np.abs(np.subtract.outer(h, g))
    dc = np.abs(np.subtract.outer(u[:, 4], v[:, 4]))
    if name in ("aligned", "height_trend"):
        return np.exp(-d / 250 - 0.5 * dh - 0.3 * dc)
    if name == "lapse":
        return np.exp(-d / 300 - 0.2 * dh - 0.25 * dc)
    # Each summand is a positive-semidefinite kernel. The second component
    # allows neighbours to share the height response independently of level.
    if name == "relief":
        return np.exp(-d / 300 - 0.2 * dh - 0.22 * dc) + 0.065 * (la @ lb.T)
    broad = np.exp(-d / 360 - 0.24 * dc - 0.14 * dh)
    height = np.exp(-d / 550) * np.outer(h, g)
    if name == "varying":
        return broad + 0.42 * height
    if name == "ridge_land":
        return broad + 0.42 * height + 0.065 * (la @ lb.T) * np.exp(-d / 700)
    raise ValueError(name)


def trend(s, name):
    z, interactions, _ = factors(s)
    return np.column_stack((z, interactions)) if name == "height_trend" else z


def linear_maps(ref, q, name, group_out=True):
    """Universal kriging and leave-location-out linear maps on a fixed input field."""
    a, b = trend(ref, name), trend(q, name)
    n = len(ref)
    k = covariance(ref, ref, name) + 0.05 * np.eye(n)
    ki = cho_solve(cho_factor(k), np.eye(n))
    ka = ki @ a
    reg = np.repeat(1e-8, a.shape[1])
    if name == "height_trend":
        reg[7:] = 0.3
    v = cho_solve(cho_factor(a.T @ ka + np.diag(reg)), ka.T)
    p = ki - ka @ v
    w = covariance(q, ref, name) @ p + b @ v
    if not group_out:
        return w, None
    # Block deletion also removes station-code aliases within the same group.
    groups = np.asarray(ref.physical_group)
    loo = -p / np.diag(p)[:, None]
    np.fill_diagonal(loo, 0)
    for g in np.unique(groups, return_counts=True)[0]:
        j = np.flatnonzero(groups == g)
        if len(j) > 1:
            loo[j] = -np.linalg.solve(p[np.ix_(j, j)], p[j])
            loo[np.ix_(j, j)] = 0
    return w, loo


def map_values(s, ref, q, name, w):
    if name == "lapse":
        # Fixed e-folding height of 2.8 km as a vertical normalization prior.
        a = np.exp(ref.height.to_numpy() / 2800)
        b = np.exp(-q.height.to_numpy() / 2800)
        return np.maximum(4.0, ((s * a) @ w.T) * b)
    return np.maximum(2.0, np.sqrt(np.maximum(4.0, s)) @ w.T) ** 2


def simplex(errors, importance):
    # Residuals are in mm. A one mm^2 ridge favours diffuse weights.
    n = errors.shape[-1]
    cov = np.einsum("tqi,tqj,t->ij", errors, errors, importance, optimize=True)
    cov /= importance.sum() * errors.shape[1]
    cov += np.eye(n)
    solution = minimize(
        lambda w: float(w @ cov @ w),
        np.ones(n) / n,
        jac=lambda w: 2 * cov @ w,
        method="SLSQP",
        constraints=[
            dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones_like(w))
        ],
        bounds=[(0.0, 1.0)] * n,
        options=dict(ftol=1.0e-10, maxiter=200),
    )
    if not solution.success or abs(solution.x.sum() - 1) > 1e-6:
        raise RuntimeError(solution.message)
    return solution.x / solution.x.sum()


def compose_calendar(z, r, q, orig, cut, only=None):
    assert cut <= orig[0]
    ref, coef, var, x = inputs(z[:cut], r, cut)
    assert set(q.station).isdisjoint(ref.station)
    if "physical_group" in q:
        assert set(q.physical_group).isdisjoint(ref.physical_group)
    a, valid = fill(x, ref, 0)
    b = adjustments(a, valid, cut, 6, 1)

    def field(t):
        mu = annual(t, 4) @ coef.T
        scale = np.sqrt(np.clip(annual(t, 2) @ var.T, 100.0, 6400.0))
        return mu + scale * (annual(t, 1) @ b.T)

    t = np.arange(orig[0], orig[-1] + 91)
    cv = only not in NAMES
    grid = cut + (np.arange(24) + 0.5) * YEAR / 24
    anchor = field(grid)
    base = field(t)
    results = {}
    errors = []
    for name in NAMES:
        if cv or name == only:
            w, loo = linear_maps(ref, q, name, cv)
            results[name] = map_values(base, ref, q, name, w).astype("f4")
            if cv:
                errors.append(map_values(anchor, ref, ref, name, loo) - anchor)
    weights = {}
    if cv:
        errs = np.stack(errors, -1)
        values = np.stack(list(results.values()), -1)
        weights["stack"] = simplex(errs, np.ones(len(grid)))
        results["stack"] = (values @ weights["stack"]).astype("f4")

        def gauss(t):
            return np.exp(2 * (np.cos((t[:, None] - grid) * 2 * np.pi / YEAR) - 1))

        local = np.stack([simplex(errs, u) for u in gauss(grid)])
        smooth = gauss(t)
        weights["season_stack"] = local
        u = (smooth / smooth.sum(1, keepdims=True)) @ local
        results["season_stack"] = np.einsum("tqg,tg->tq", values, u).astype("f4")
    return results, weights


def evaluate(job):
    yr, key = job
    z, r, q, _ = evaluation_set(yr, key)
    stride = 4 if yr in FIT else 1
    f = eval_subset(get(yr, key), stride)
    q = q.iloc[::stride].reset_index(drop=True)
    assert np.array_equal(q.station, f["stations"])
    forecast, w = compose_calendar(z, r, q, f["orig"], int(f["cut"]))
    with np.load(DIR / f"{yr}_{key}.npz") as d:
        np.testing.assert_allclose(
            d["season"][:, ::stride], forecast["aligned"], atol=2.0e-5
        )
    rows = [
        dict(year=yr, layout=key, name=k, **assess(f, windows(s)))
        for k, s in forecast.items()
    ]
    ww = [
        dict(year=yr, layout=key, kind=k, phase=j, **dict(zip(NAMES, row)))
        for k, x in w.items()
        for j, row in enumerate(np.atleast_2d(x))
    ]
    return rows, ww


def screen():
    t = time.monotonic()
    STORE.mkdir(exist_ok=True)
    rows, ww = [], []
    with ProcessPoolExecutor(3) as pool:
        for a, w in pool.map(evaluate, [(y, k) for y in EARLY + DEV for k in LAYOUTS]):
            rows.extend(a)
            ww.extend(w)
            print(
                a[0]["year"], a[0]["layout"], round(time.monotonic() - t, 1), flush=True
            )
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "terrain_cycle_dev.csv", index=False, float_format="%.8f")
    pd.DataFrame(ww).to_csv(
        HERE / "terrain_weights.csv", index=False, float_format="%.8f"
    )
    summarize(df, "aligned", "terrain_cycle")
    s = pd.read_csv(HERE / "terrain_cycle_risk.csv")
    ok = s.loc[s.passes & (s.name != "aligned")]
    selected = ok.iloc[0]["name"] if len(ok) else "aligned"
    dump(
        dict(
            fit=selected,
            source=sha(FINE),
            extra=sha(EXTRA),
            code=sha(HERE / "terrain_cycle.py"),
            plan=sha(HERE / "refinement_plan.json"),
            risk=sha(HERE / "terrain_cycle_risk.csv"),
        ),
        HERE / "terrain_selection.json",
    )
    print("selected", selected)


if __name__ == "__main__":
    screen()
