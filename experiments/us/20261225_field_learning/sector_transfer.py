"""Cross training sector with source sector using western reference data only.

The natural mask has no input from the excluded sector. The matched mask
shares reporting times across the two sectors, never their observations.
"""

from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from domain import (
    HERE,
    STORE,
    WORK,
    GF,
    ROOT,
    read,
    table,
    dump,
    digest,
    inputs,
    frame,
    utc,
)
from geostatistics import solve, audit, spatial_inputs
from thinning import arrays, open_plan, sample
from catalog import SEEDS

HOME = STORE / "sector_transfer"
PLAN = HERE / "sector_transfer_plan.json"
AMEND = HERE / "sector_transfer_support_plan.json"
REG = HERE / "sector_transfer_inputs.json"
ISSUE = HERE / "sector_transfer_issued.csv"
ALIGN = HERE / "sector_transfer_pairs.csv"
SUPPORT = HERE / "sector_transfer_support.csv"
BANDS = ("north", "south")
MODES = ("natural", "paired")
FITS = (
    "111",
    "101",
    "full_relative",
    "attention",
    *(f"{a}_{b}" for a, b in product(("mixed", *BANDS), ("absolute", "relative"))),
)
BASE = ("kriging", "idw")
POOLS = tuple(product(BANDS, SEEDS))
LAYOUTS = tuple(f"{a}_{b}" for a, b in product(MODES, BANDS))


def assignment(ref):
    n = np.flatnonzero(ref.lat >= 38.25)
    s = np.flatnonzero(ref.lat <= 37.25)
    g = ref[["lon", "height", "coast_km"]].to_numpy(float) / np.array(
        [3.0, 1000.0, 250.0]
    )
    w = cdist(g[n], g[s], "sqeuclidean")
    i, j = linear_sum_assignment(w)
    assert np.array_equal(i, np.arange(len(n))) and len(np.unique(j)) == len(n)
    return n, s, s[j], w[i, j]


def select(data, ref):
    """All time indices are fixed independently of reporting and delay."""
    n, s, b, _ = assignment(ref)
    ix = 4 * np.arange(669) + np.random.default_rng(25091225).integers(0, 4, 669)
    assert np.array_equal(ref.station, data["refs"]) and len(data["ts"]) == 2676
    both = np.isfinite(data["z"][:, n]) & np.isfinite(data["z"][:, b])
    out = {}
    for name, keep in zip(LAYOUTS, (n, s, n, b)):
        z = data["z"][:, keep].copy()
        if name.startswith("paired_"):
            z[~both] = np.nan
        ts = data["ts"][ix]
        assert np.min(np.isfinite(z[ts - data["start"]]).sum(1)) >= 24
        out[name] = dict(
            g=data["g"][keep], q=data["q"], z=z, ts=ts, start=data["start"], keep=keep
        )
    np.testing.assert_array_equal(
        np.isfinite(out["paired_north"]["z"]), np.isfinite(out["paired_south"]["z"])
    )
    return ix, out


def basis(hours):
    d = (np.asarray(hours, dtype=float) - utc("2016-01-01")) / 24
    a = 2 * np.pi * d[..., None] * np.array([1 / 365.25, 2 / 365.25, 1.0])
    return np.concatenate([np.ones_like(a[..., :1]), np.sin(a), np.cos(a)], -1)


def regress(hours, y):
    x = basis(hours)
    months = (
        pd.DatetimeIndex(np.asarray(hours).astype("datetime64[h]")).month.to_numpy() - 1
    )
    keep = []
    beta = []
    checks = []
    for i, row in enumerate(y.T):
        valid = np.isfinite(row)
        if np.bincount(months[valid], minlength=12).min() < 168:
            continue
        a = x[valid]
        b = row[valid].astype(float)
        coef, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        if rank < x.shape[-1]:
            continue
        other = np.linalg.solve(a.T @ a, a.T @ b)
        checks.append(float(np.max(abs(coef - other))))
        np.testing.assert_allclose(other, coef, rtol=1e-7, atol=1e-7)
        keep.append(i)
        beta.append(coef)
    if not keep:
        raise ValueError("No estimable seasonal curve")
    return np.array(keep), np.stack(beta), max(checks)


def project(h, beta, base):
    fac = np.exp(np.clip((base[None, :] - h[:, None]) / 2200.0, -1, 1))
    return fac @ beta / len(base)


def fit_pools():
    from sector_development import verify_pools

    source = GF / "data_v1"
    loc = WORK / "geography"
    lock = read(loc / "lock.json")
    files = {}
    for k in ("train.npy", "hours.npy", "split.csv", "geometry.npz"):
        path = source / k
        files[k] = digest(path)
        assert files[k] == lock["inputs"][path.relative_to(ROOT).as_posix()]
    all_sites = pd.read_csv(source / "split.csv", dtype={"station": str})
    fit = all_sites[all_sites.role == "train"].reset_index(drop=True)
    with np.load(source / "geometry.npz") as geo:
        np.testing.assert_array_equal(geo["train_ids"], fit.station)
    h = np.load(source / "hours.npy")
    hours = np.arange(utc("2016-01-01"), utc("2019-01-01"))
    np.testing.assert_array_equal(h[: len(hours)], hours)
    z = np.load(source / "train.npy", mmap_mode="r")[: len(hours), :, 0]
    bank = {}
    info = {}
    for seed in SEEDS:
        verify_pools(seed, all_sites)
    for side, seed in POOLS:
        p = loc / f"pool_{side}_{seed}.json"
        names = read(p)["stations"]
        idx = pd.Index(fit.station).get_indexer(names)
        assert len(idx) == 360 and np.min(idx) >= 0 and len(set(idx)) == len(idx)
        subset = fit.iloc[idx]
        assert (
            subset.lat.min() >= 38.25 if side == "north" else subset.lat.max() <= 37.25
        )
        y = z[:, idx]
        index, beta, audit_error = regress(hours, y)
        key = f"{side}_{seed}"
        height = subset.height.to_numpy()[index]
        cond = [
            float(np.linalg.cond(basis(hours[np.isfinite(y[:, k])]))) for k in index
        ]
        out = HOME / f"monthly_{key}.npz"
        sha = arrays(out, beta=beta, height=height, index=idx[index])
        bank[key] = beta, height
        info[key] = dict(
            pool=digest(p),
            coefficients=sha,
            used=len(index),
            weeks_only=int((np.isfinite(y).sum(0) >= 168).sum()),
            max_condition=max(cond),
            omitted=360 - len(index),
            counts=int(np.isfinite(y[:, index]).sum()),
            check=audit_error,
        )
        print("harmonics", key, info[key]["used"], audit_error, flush=True)
    return bank, dict(
        rows=len(hours),
        first=int(hours[0]),
        last=int(hours[-1]),
        files=files,
        fits=info,
    )


def simple_operator(g, q, z):
    """A fixed linear transfer for each pattern of available current reports."""
    cov, dist, _, lift = spatial_inputs(g, q)
    mask = np.isfinite(z)
    patterns, inv = np.unique(mask, axis=0, return_inverse=True)
    entries = []
    err = 0.0
    for k, ok in enumerate(patterns):
        ii = np.flatnonzero(inv.ravel() == k)
        idx = np.flatnonzero(ok)[dist[:, ok].argsort(1)[:, :24]]
        dx = np.take_along_axis(dist, idx, axis=1)
        matrix = cov[idx[:, :, None], idx[:, None, :]]
        rhs = np.exp(-dx / 250)
        weight = np.linalg.solve(matrix, rhs[..., None])[..., 0]
        for j in (0, len(q) // 2, len(q) - 1):
            a = np.linalg.cholesky(matrix[j])
            other = np.linalg.solve(a.T, np.linalg.solve(a, rhs[j]))
            err = max(err, float(np.abs(weight[j] - other).max()))
        entries.append((ii, idx, weight * np.take_along_axis(lift, idx, axis=1)))
    assert err < 1e-10

    def apply(residual):
        v = np.empty((len(z), len(q)))
        for ii, idx, w in entries:
            v[ii] = np.sum(residual[ii][:, idx] * w, axis=-1)
        assert np.isfinite(v).all()
        return v

    return apply, err


def classical(data, bank):
    g, q = data["g"].astype(float), data["q"].astype(float)
    ts = data["ts"]
    z = data["z"][ts - data["start"]].astype(float)
    result, meta = solve(g, q, z)
    err = audit(g, q, z, result)
    residual, check = simple_operator(g, q, z)
    t = basis(ts[:, None] + np.arange(7))
    forecasts = {k: result[k] for k in BASE}
    for key, (beta, h) in bank.items():
        bq = project(q[:, 2] * 3000, beta, h)
        bg = project(g[:, 2] * 3000, beta, h)
        seasonal = np.einsum("thk,qk->tqh", t, bq, optimize=True)
        current = t[:, 0] @ bg.T
        delta = residual(z - current)
        forecasts["harmonic_" + key] = seasonal
        forecasts["residual_" + key] = seasonal + delta[:, :, None]
    assert all(np.isfinite(a).all() for a in forecasts.values())
    return (
        dict(
            **forecasts,
            km=meta["km"],
            count=np.isfinite(z).sum(-1),
            interior=meta["interior"],
        ),
        err,
        check,
    )


def support(layout, pack, north):
    count = pack["count"]
    for band, mask in zip(BANDS, (north, ~north)):
        d = pack["km"][:, mask]
        yield dict(
            layout=layout,
            queries=band,
            cases=d.size,
            minimum=count.min(),
            median=np.median(count),
            maximum=count.max(),
            km_min=d.min(),
            km_median=np.median(d),
            km_max=d.max(),
            below300=(d <= 300).mean(),
            over600=(d > 600).mean(),
            interior=pack["interior"][:, mask].mean(),
        )


def generate():
    open_plan()
    a = inputs()
    ref, queries = frame()
    ix, layouts = select(a, ref)
    np.testing.assert_array_equal(ix, sample(a)[0])
    n, s, b, w = assignment(ref)
    assert (len(n), len(s)) == (76, 80)
    table(ALIGN, pd.DataFrame(dict(north=a["refs"][n], south=a["refs"][b], cost=w)))
    bank, doc = fit_pools()
    sha = {}
    rows = []
    for layout, data in layouts.items():
        pack, err, simple_err = classical(data, bank)
        path = HOME / layout / "geometry.npz"
        sha[layout] = dict(
            data=arrays(path, **pack, ix=ix, keep=data["keep"]),
            ordinary=err,
            simple=simple_err,
        )
        rows.extend(support(layout, pack, queries.lat.to_numpy() >= 37.75))
    table(SUPPORT, pd.DataFrame(rows))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    dump(
        REG,
        dict(
            design=digest(PLAN),
            amendment=digest(AMEND),
            builder=digest(__file__),
            inputs=digest(STORE / "references.npz"),
            geometry=digest(HERE / "geostatistics.py"),
            pairs=digest(ALIGN),
            support=digest(SUPPORT),
            seasons=doc,
            packets=sha,
        ),
    )


def check():
    rec = read(REG)
    assert rec["amendment"] == digest(AMEND)
    assert rec["design"] == digest(PLAN) and rec["builder"] == digest(__file__)
    assert rec["inputs"] == digest(STORE / "references.npz") and rec[
        "geometry"
    ] == digest(HERE / "geostatistics.py")
    assert rec["pairs"] == digest(ALIGN) and rec["support"] == digest(SUPPORT)
    for name, row in rec["seasons"]["fits"].items():
        assert digest(HOME / f"monthly_{name}.npz") == row["coefficients"]
        assert digest(WORK / f"geography/pool_{name}.json") == row["pool"]
    for name, row in rec["packets"].items():
        assert digest(HOME / name / "geometry.npz") == row["data"]
    return rec


if __name__ == "__main__":
    generate()
    check()
