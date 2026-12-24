"""Causal reference-only seasonal residuals at multiscale, directional kernels."""

import time

import numpy as np
import pandas as pd
from daily import HERE, LAYOUTS, OUT, sha, stations, timeidx
from season import (
    annual,
    candidates,
    devpool,
    fit_cycle,
    geo,
    ref_ids,
    trainpool,
    transfer,
    xy,
)

PHASE = 8
LAGS = [
    (0, 0),
    (1, 1),
    (2, 3),
    (4, 6),
    (7, 13),
    (14, 29),
    (30, 59),
    (60, 89),
    (90, 179),
    (180, 364),
]
KERNELS = [
    "local",
    "meso",
    "broad",
    "regional",
    "terrain",
    "narrow",
    "west",
    "east",
    "north",
    "south",
    "sw",
    "nw",
    "se",
    "ne",
]
NCHAN = len(KERNELS)
BPATH = OUT / "bank"
CONFIG = candidates()["uk3d"]


def context(z, rf, q, day, cutoff, degree=PHASE):
    # For development/transfer, the calendar surface is estimated exactly once through 2016.
    good, coef, _ = fit_cycle(z[:cutoff], degree)
    ref = rf.iloc[good].reset_index(drop=True)
    assert good.sum() >= 10
    A = annual(day, degree)
    mu = A @ coef.T
    w = transfer(ref, q, CONFIG)
    cq = np.maximum(4, mu @ w.T)
    # Re-estimate residual variance as a smoothed seasonal second moment.
    seasons = annual(np.arange(cutoff), 2)
    past = z[:cutoff, good]
    m = np.isfinite(past).astype(float)
    x = np.nan_to_num(past - annual(np.arange(cutoff), degree) @ coef.T)
    covariance = m.T @ (seasons[:, :, None] * seasons[:, None, :]).reshape(cutoff, -1)
    var = np.linalg.solve(
        covariance.reshape(-1, 5, 5) + np.diag([0.1, 100, 100, 100, 100]),
        ((x * x).T @ seasons)[:, :, None],
    )[:, :, 0]
    sig = np.sqrt(np.clip(annual(day, 2) @ var.T, 100, 6400))
    sq = np.clip(np.exp(np.log(sig) @ w.T), 10, 80)
    return good, mu, sig, cq, sq


def static(q):
    a = geo(q, "trend")[:, 1:]
    return np.c_[
        a, np.log1p(q.rough.values / 200), q.slope_e, q.slope_n, q.dheight
    ].astype("f4")


def readgeo(frame, role):
    f = frame.copy()
    if role in ("train", "dev", "test"):
        st = stations(role)
        p = pd.Index(st.station).get_indexer(f.station)
        assert (p >= 0).all()
        gg = st.iloc[p][
            ["sx", "sy", "sz", "slope_e", "slope_n", "rough500", "dheight", "coast500"]
        ].to_numpy(dtype="f4")
    else:
        gg = f[
            ["sx", "sy", "sz", "slope_e", "slope_n", "rough500", "dheight", "coast500"]
        ].values
    f["rough"] = gg[:, 5] * 500
    f["slope_e"] = gg[:, 3]
    f["slope_n"] = gg[:, 4]
    f["dheight"] = gg[:, 6]
    return f


def kernels(q, r):
    d = xy(r)[None, :, :] - xy(q)[:, None, :]
    h = np.abs(q.height.values[:, None] - r.height.values[None, :]) / 1000
    c = np.abs(
        np.log1p(q.coast_km.values[:, None] / 40)
        - np.log1p(r.coast_km.values[None, :] / 40)
    )
    km = np.linalg.norm(d, axis=2)
    weights = [-km / L for L in (35.0, 110.0, 280.0, 650.0)]
    weights.extend([-km / 80.0 - h * 1.2 - 0.75 * c, -km / 18.0 - 0.45 * h])
    for u, v in [(-1, 0), (1, 0), (0, 1), (0, -1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
        shifted = d - np.array([u, v]) * 240 / np.hypot(u, v)
        weights.append(-np.linalg.norm(shifted, axis=2) / 95)
    w = np.stack(weights, axis=1)
    assert w.shape[1] == NCHAN
    z = np.exp(w - w.max(-1, keepdims=True)).astype("f4")
    return z / z.sum(-1, keepdims=True), km


def history(x, q, ref, orig):
    # x has already been restricted to observations through the last origin.
    weight, km = kernels(q, ref)
    observed = np.isfinite(x).astype("f4")
    # Each day and kernel renormalizes for missing reference records.
    w = weight.reshape(-1, len(ref)).T
    valid = observed @ w
    state = np.nan_to_num(x).astype("f4") @ w
    state = np.divide(state, valid, out=np.zeros_like(valid), where=valid >= 1.0e-6)

    def prefix(v):
        return np.vstack((np.zeros((1, v.shape[1])), np.cumsum(v, axis=0, dtype="f8")))

    ss = prefix(state)
    result = []
    pos = orig
    assert pos.min() >= 364 and pos.max() < len(x)
    for a, b in LAGS:
        result.append(
            ((ss[pos - a + 1] - ss[pos - b]) / (b - a + 1))
            .astype("f4")
            .reshape(len(pos), len(q), NCHAN)
        )
    hist = np.stack(result, axis=2)
    support = valid[pos].reshape(len(pos), len(q), NCHAN)[:, :, [0, 2, 4, 6, 7]]
    closest = np.array(
        [np.min(np.where(observed[j] > 0, km, np.inf), axis=1) for j in pos]
    )
    logkm = np.log1p(np.minimum(closest, 2000) / 30)
    return hist, np.concatenate([support, logkm[:, :, None]], -1).astype("f4")


def inputs(z, rf, q, orig, cutoff):
    start = int(orig[0] - 364)
    end = int(orig[-1]) + 1
    assert len(z) >= end and cutoff <= orig[0] and start >= 0
    good, c, sig, cq, sq = context(
        z[:cutoff], rf, q, np.arange(start, end + 90), cutoff
    )
    hist = (z[start:end, good] - c[:-90]) / sig[:-90]
    feats, support = history(hist, q, rf.iloc[good], orig - start)
    return dict(
        bank=feats,
        aux=support,
        mu=cq[364:].astype("f4"),
        scale=sq[364:].astype("f4"),
        ref_index=np.flatnonzero(good),
        orig=orig,
        coords=static(q),
        stations=q.station.values.astype(str),
    )


def origins(yr):
    return np.arange(timeidx(f"{yr}-01-01"), timeidx(f"{yr + 1}-01-01") - 90)


def make(yr, k, role):
    frame, z = trainpool()
    ref = ref_ids(k)
    rf = frame.iloc[ref].reset_index(drop=True)
    if role == "train":
        assert yr < 2017
        mask = ~frame.physical_group.isin(rf.physical_group)
        q = readgeo(frame[mask].reset_index(drop=True), "train")
        labels = z[:, mask]
    else:
        assert role == "dev" and yr in (2017, 2018, 2019)
        q, labels = devpool()
        q = readgeo(q, role)
    assert set(q.physical_group).isdisjoint(rf.physical_group)
    boundary = timeidx(f"{yr}-01-01")
    end = timeidx(f"{yr + 1}-01-01")
    orig = origins(yr)
    cutoff = min(timeidx("2017-01-01"), boundary)
    use = labels[boundary:end].astype("f4")
    if role == "train":
        keep = np.isfinite(use).sum(0) >= 60
        q = q[keep].reset_index(drop=True)
        use = use[:, keep]
    d = inputs(z[:, ref], rf, q, orig, cutoff)
    assert d["mu"].shape == use.shape and np.isfinite(d["bank"]).all()
    dest = BPATH / f"{role}_{yr}_{k}.npz"
    np.savez(dest, **d, labels=use)
    return [
        role,
        yr,
        k,
        len(orig),
        len(d["ref_index"]),
        len(q),
        int(np.isfinite(use).sum()),
        sha(dest),
    ]


def once():
    BPATH.mkdir(exist_ok=True)
    rows = []
    for yr in [2017, 2018, 2019, *range(2006, 2017)]:
        start = time.monotonic()
        for k in LAYOUTS:
            rows.append(make(yr, k, "dev" if yr >= 2017 else "train"))
        print(rows[-1][:-1], round(time.monotonic() - start, 1), flush=True)
    pd.DataFrame(
        rows,
        columns="role year layout origins reference_climate_sites queries valid_days sha256".split(),
    ).to_csv(HERE / "bank.csv", index=False)


if __name__ == "__main__":
    once()
