"""Build reference-only multiscale histories. The function state() takes no labels."""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from background import apply, evaluation_set, mapped, seasonals, weights
from bank import NCHAN, history, kernels, readgeo, static
from daily import HERE, LAYOUTS, OUT, RECENT, sha, stations, timeidx
from products import FIRST, destinations
from season import annual

MODEL_BACKGROUND = ("orography", 4)
PREP = OUT / "states"
FIT = list(range(2006, 2017))
DEV = [2017, 2018]
CAL = 2019


def source(product, key, end_year):
    """History from the fixed list of reference stations, never from the target lists."""
    if key not in LAYOUTS:
        raise ValueError(key)
    if product == "ngl" and key != FIRST:
        raise ValueError("other NGL layouts not declared")
    r = readgeo(stations("train").iloc[LAYOUTS[key]].reset_index(drop=True), "train")
    if product not in ("cas", "ngl"):
        raise ValueError(product)
    assert set(r.physical_group).isdisjoint(stations("test").physical_group)
    end = timeidx(f"{end_year + 1}-01-01")
    if product == "cas":
        assert end_year <= 2021
    else:
        assert 2022 <= end_year <= 2025
    z = np.full((end, len(r)), np.nan, dtype="f4")
    tail = np.full((*z.shape, len(RECENT)), np.nan, dtype="f4")
    for name in ["cas_hourly"] if product == "cas" else ["prior", "references"]:
        path, _ = destinations(name)
        with np.load(path) as d:
            ix = pd.Index(d["names"]).get_indexer(r.station)
            assert (ix >= 0).all()
            a = int(d["start"])
            b = min(a + len(d["z"]), end)
            z[a:b] = d["z"][: b - a, ix]
            tail[a:b] = d["recent"][: b - a, ix]
    return r, z, tail


def calendar(yr, complete=False):
    begin = timeidx(f"{yr}-01-01")
    end = timeidx(f"{yr + 1}-01-01")
    return np.arange(begin, end if complete else end - 90)


def state(
    z,
    recent,
    r,
    q,
    orig,
    cut,
    background=MODEL_BACKGROUND,
    checks=True,
    extras=False,
    displacement=0,
):
    """One row per issue. Times before cut fit the seasonal background.
    Day t includes only nominal hours 00 to 23. No recurrence crosses an issue.
    """
    assert np.all(np.diff(orig) == 1) and orig[0] >= 364
    assert cut <= orig[0] and len(z) > orig[-1] and z.shape == recent.shape[:2]
    assert z.shape[1] == len(r) and set(q.station).isdisjoint(r.station)
    if "physical_group" in q:
        assert set(q.physical_group).isdisjoint(r.physical_group)
    first = orig[0] - 364
    end = orig[-1] + 1
    # A matched-calendar placebo can replay the earlier observation history
    # against the current calendar. All preprocessing at displacement zero is unchanged.
    assert isinstance(displacement, int) and 0 <= displacement <= first
    issued = orig - displacement
    assert not (extras and displacement)
    days = np.arange(first, end + 90)
    geom, degree = background
    good, mu, scale, qmu, qs = apply(z[:cut], r, q, days, cut, degree, geom)
    ref = r[good].reset_index(drop=True)
    assert len(ref) >= 10
    normalized = (
        z[first - displacement : end - displacement, good] - mu[:-90]
    ) / scale[:-90]
    bank, aux = history(normalized, q, ref, orig - first)
    weight, km = kernels(q, ref)
    W = weight.reshape(-1, len(ref)).T
    # Deviations of the most recent hours from the full issue-day reference mean.
    residual = (recent[issued][:, good] - z[issued][:, good, None]) / scale[
        364:-90, :, None
    ]
    tail = []
    for v in residual.transpose(2, 0, 1):
        valid = np.isfinite(v).astype("f4") @ W
        raw = np.nan_to_num(v).astype("f4") @ W
        tail.append(
            np.divide(raw, valid, out=np.zeros_like(raw), where=valid >= 1.0e-6)
        )
    atm = (
        np.stack(tail, axis=1)
        .reshape(len(orig), len(tail), len(q), NCHAN)
        .transpose(0, 2, 1, 3)
        .copy()
    )
    curr = np.isfinite(z[issued][:, good])
    density = []
    for j in range(len(orig)):
        ix = curr[j]
        if not ix.any():
            density.append(np.zeros((len(q), 4)))
            continue
        a = weight[:, 0, ix].astype("f8")
        a = a / np.maximum(1.0e-16, a.sum(1, keepdims=True))
        dh = (ref.height.values[None, ix] - q.height.values[:, None]) / 1000
        density.append(
            np.column_stack(
                [
                    np.log(np.maximum(1.0, 1.0 / np.maximum(1.0e-6, (a * a).sum(1)))),
                    (dh * a).sum(1),
                    (np.abs(dh) * a).sum(1),
                    np.log1p((km[:, ix] < 100.0).sum(1)),
                ]
            )
        )
    out = dict(
        bank=bank,
        tail=atm,
        aux=aux,
        mu=qmu[364:].astype("f4"),
        scale=qs[364:].astype("f4"),
        orig=orig,
        coords=static(q),
        stations=q.station.to_numpy(dtype=str),
        density=np.array(density, dtype="f4"),
        refs=ref.station.to_numpy(dtype=str),
        cut=np.int64(cut),
        ref_count=curr.sum(1).astype("i2"),
    )
    if extras:
        # Matched day of previous year: the furthest read is t+90-365+15 < t.
        match = np.arange(orig[0] + 1, orig[-1] + 91) - 365
        assert match[-1] + 15 < orig[-1]
        b = match[0] - 15
        xdays = np.arange(b, match[-1] + 16)
        # The same seasonal fit must be used even for incomplete years.
        ok, coef, variance = seasonals(z[:cut], cut, degree)
        assert np.array_equal(ok, good)
        xx = (z[b : match[-1] + 16, good] - annual(xdays, degree) @ coef.T) / np.sqrt(
            np.clip(annual(xdays, 2) @ variance.T, 100.0, 6400.0)
        )
        m = np.isfinite(xx).astype("f4") @ weight[:, 0].T
        value = np.nan_to_num(xx).astype("f4") @ weight[:, 0].T
        slow = np.divide(value, m, out=np.zeros_like(value), where=m >= 1.0e-6)
        out["lastyear"] = (
            np.lib.stride_tricks.sliding_window_view(slow, 31, axis=0).mean(-1).copy()
        )
        for variant in ("distance_only", "height_lapse", "original"):
            w = weights(ref, q, variant)
            out[variant] = mapped(mu[364:], ref, q, variant, w).astype("f4")
    if checks:
        assert out["mu"].shape == (len(orig) + 90, len(q))
        for name in ("aux", "tail", "bank", "mu", "scale", "coords", "density"):
            assert np.isfinite(out[name]).all(), name
        assert not np.shares_memory(z, out["mu"])
    return out


def make(yr, key):
    p = PREP / f"{yr}_{key}.npz"
    origin = calendar(yr)
    r, z, recent = source("cas", key, yr)
    z0, r0, q, y = evaluation_set(yr, key)
    np.testing.assert_array_equal(z, z0[: len(z)])
    assert (r.station == r0.station).all()
    f = state(z, recent, r, q, origin, origin[0], extras=(yr >= 2017))
    assert y.shape == f["mu"].shape
    np.savez(p, **f, labels=y)
    return [
        yr,
        key,
        len(origin),
        len(f["refs"]),
        len(q),
        int(np.isfinite(y).sum()),
        int(f["ref_count"].min()),
        int(np.median(f["ref_count"])),
        sha(p),
    ]


def get(yr, key):
    if yr not in FIT + DEV + [CAL]:
        raise ValueError(yr)
    with np.load(PREP / f"{yr}_{key}.npz") as d:
        return dict(d)


def task(job):
    return make(*job)


if __name__ == "__main__":
    PREP.mkdir(exist_ok=True)
    rows = []
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(
            task, [(yr, k) for yr in FIT + DEV + [CAL] for k in LAYOUTS]
        ):
            print(result[:-1], round(time.monotonic() - t0, 2), flush=True)
            rows.append(result)
    pd.DataFrame(
        rows,
        columns="year layout origins refs targets observations min_refs median_refs sha256".split(),
    ).to_csv(HERE / "states.csv", index=False)
