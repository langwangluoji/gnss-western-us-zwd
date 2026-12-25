"""Normalize old reference observations at the present year's cutoff.

The replay is a covariate library computed on 1 January. It contains no verification
outcomes. At an actual issue we retain the operational state and graph extractors.
"""

import numpy as np
from center_frame import REGIONS
from background import apply
from bank import kernels, history, static, NCHAN
from season import YEAR
from learn_data import K, NREF, SIGNAL
from state import MODEL_BACKGROUND
from neural import features
from casework import prepare
from learn_data import local

N = int(round(6 * YEAR))


def neighborhood(znow, departure, km, xy, q, r):
    # The same 24 edges and six signals as the transfer experiment.
    n, m = znow.shape
    assert m >= K and m <= NREF
    i = np.argsort(km, axis=1, kind="stable")[:, :K]
    j = np.arange(len(q))[:, None]
    delta = xy[i] - np.asarray(q[["x", "y"]].values, dtype=float)[:, None] / 1000.0
    h = (r.height.values[i] - q.height.values[:, None]) / 1000.0

    def relative(k, w):
        return np.log1p(r[k].values[i] / w) - np.log1p(q[k].values[:, None] / w)

    coast = relative("coast_km", 50)
    relief = relative("rough", 200)
    s = r.dheight.values[i] - q.dheight.values[:, None]
    coords = np.stack(
        [
            delta[..., 0] / 150,
            delta[..., 1] / 150,
            np.log1p(km[j, i] / 35),
            h,
            abs(h),
            coast,
            relief,
            s,
        ],
        axis=2,
    ).astype("f4")
    u = np.zeros((n - 1, NREF, len(SIGNAL)), dtype="f4")
    u[:, :m, 0] = np.isfinite(znow[1:])
    u[:, :m, 1] = np.nan_to_num(znow[1:])
    u[:, :m, 2:6] = np.nan_to_num(departure)
    u[:, :m, 6] = np.nan_to_num(znow[:-1])
    u[:, :m, 7] = np.isfinite(departure).mean(-1)
    u[:, :m, 8] = np.isfinite(znow[:-1])
    return dict(values=u, coords=coords, ids=i.astype("i2"))


def assemble(z, h, r, q, o, cut):
    """For the donor library train the normalization through cut−1, fixed at cut."""
    from season import xy

    assert set(q.station).isdisjoint(r.station)
    assert set(q.physical_group).isdisjoint(r.physical_group)
    assert len(z) == len(h) == o[-1] + 1 and np.all(np.diff(o) == 1) and o[0] >= 365
    assert (o[-1] + 1 == cut and o[0] < cut) or (o[0] >= cut)
    t0 = o[0] - 364
    days = np.arange(t0, len(z) + 90)
    kind, degree = MODEL_BACKGROUND
    ok, mu, sd, mq, sq = apply(z[:cut], r, q, days, cut, degree, kind)
    ref = r[ok].reset_index(drop=True)
    normalized = (z[t0:, ok] - mu[:-90]) / sd[:-90]
    temporal, aux = history(normalized, q, ref, o - t0)
    weights, km = kernels(q, ref)
    W = weights.reshape(-1, len(ref)).T
    dh = (h[o][:, ok] - z[o][:, ok, None]) / sd[364:-90, :, None]
    dev = []
    for col in dh.transpose(2, 0, 1):
        den = np.isfinite(col).astype("f4") @ W
        num = np.nan_to_num(col).astype("f4") @ W
        dev.append(np.divide(num, den, out=np.zeros_like(num), where=den >= 1e-6))
    now = np.isfinite(z[o][:, ok])
    dens = np.zeros((len(o), len(q), 4), dtype="f4")
    hd = (ref.height.values[None] - q.height.values[:, None]) / 1000.0
    for day, seen in enumerate(now):
        if not seen.any():
            continue
        v = weights[:, 0, seen].astype(float)
        v /= np.maximum(v.sum(1, keepdims=True), 1e-16)
        dens[day, :, 0] = np.log(
            np.maximum(1.0, 1.0 / np.maximum(1e-6, (v * v).sum(1)))
        )
        dens[day, :, 1] = (v * hd[:, seen]).sum(1)
        dens[day, :, 2] = (v * abs(hd[:, seen])).sum(1)
        dens[day, :, 3] = np.log1p((km[:, seen] < 100).sum(1))
    f = dict(
        bank=temporal,
        aux=aux,
        coords=static(q),
        tail=np.stack(dev, axis=1)
        .reshape(len(o), 4, len(q), NCHAN)
        .transpose(0, 2, 1, 3)
        .copy(),
        density=dens,
        mu=mq[364:].astype("f4"),
        scale=sq[364:].astype("f4"),
        orig=o,
        refs=ref.station.to_numpy(),
        stations=q.station.to_numpy(),
        cut=cut,
        ref_count=now.sum(1).astype("i2"),
    )
    graph = neighborhood(normalized[363:], dh, km, xy(ref), q, ref)
    return f, graph


def library(z, h, r, q, cut):
    assert len(z) == len(h) == cut
    o = np.arange(cut - N, cut)
    return assemble(z, h, r, q, o, cut)


def compare(net):
    """Rebuild contemporary features with both extractors, outside of fitting."""
    z, h, r, q, o, cut = net
    a = prepare(net)
    b = local(a, z, h, r, q)
    x, g = assemble(z, h, r, q, o, cut)
    check = {}
    for left, right in [(a, x), (b, g)]:
        for k, v in right.items():
            w = left[k]
            if np.asarray(w).dtype.kind in ("i", "U", "O"):
                np.testing.assert_array_equal(v, w)
            else:
                check[k] = float(np.max(np.abs(v - w)))
    check["features"] = float(np.max(np.abs(features(x) - features(a))))
    assert max(check.values()) < 5.0e-5, check
    return check


def slot(days):
    return np.rint(np.mod(days / YEAR, 1.0) * 366).astype(np.int32) % 366


def phase_weights(orig):
    angle = orig[:, None] / YEAR - np.arange(366) / 366.0
    a = YEAR * (angle - np.rint(angle)) / 45.0
    return np.exp(-0.5 * a**2)


def first_moments(old, mask, responses):
    """Sums by phase bin. The 366 slots are not normalized until issue."""
    assert old.ndim == 1 and len(old) == len(mask)
    ids = slot(old)

    def margin(v):
        z = np.zeros((366, *v.shape[1:]), float)
        np.add.at(z, ids, v)
        return z

    sums = dict()
    for k, x in responses.items():
        assert x.shape[:2] == mask.shape and np.isfinite(x).all()
        sums[k] = margin(np.where(mask[..., None], x, 0.0))
    return margin(mask.astype("i4")), sums


def smooth(orig, counts, sums):
    w = phase_weights(orig)
    den = w @ counts
    assert den.min() >= 10, den.min()

    def apply_one(x):
        return (w @ x.reshape(366, -1)).reshape(len(orig), *x.shape[1:]) / den[
            ..., None
        ]

    return {k: apply_one(x) for k, x in sums.items()}, den


def verify_zero(old, o, ok, p, means):
    """Independent weighted deviations, checked on every lead and site."""
    sel = np.unique([0, len(o) // 2, len(o) - 1])
    w = phase_weights(o[sel])[:, slot(old)]
    errors = []
    for j, t in enumerate(sel):
        m = w[j, :, None] * ok
        m = m / m.sum(0)
        for k, x in p.items():
            # The phase estimate depends on the query through the available dates.
            a = np.einsum("ij,ijk->jk", m, x.astype(float), optimize=True)
            errors.append(np.max(np.abs(a - means[k][t])))
    assert max(errors) < 1e-10
    return float(max(errors))
