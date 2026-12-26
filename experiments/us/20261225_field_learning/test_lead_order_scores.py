"""Deliberately propagated synthetic fields and paired block weights."""

import numpy as np
from resampling import Blocks
from orientation import pairs
import lead_order as lead
from lead_order_scores import summary, estimates, totals, valid


def test_blocks():
    rng = np.random.default_rng(88471)
    # 16 clusters of 4 sites, 35-120 km spacings, with different reporting rates.
    n = 64
    q = np.zeros((n, 8))
    q[:, 0] = np.repeat(np.arange(n // 4) * 0.4, 4)
    q[:, 1] = np.tile(np.array([0.0, 0.03, 0.07, 0.12]), n // 4)
    i, j, d, r = pairs(q)
    ts = np.arange(245) * 24
    b = Blocks(ts, q, draws=192)
    x = rng.normal(size=(len(ts), n, 7))
    pulse = rng.normal(size=(len(ts), n // 4))
    for index in range(4):
        x[:, index::4, (index + 1) :] += 3 * pulse[..., None]
    x[rng.random(size=x.shape) < 0.037] = np.nan
    x[:9, 7:] = np.nan
    x[:130, 10] = np.nan
    ok = valid(x)
    assert not ok[:9].any() and not ok[:, 10].any()
    mask = ok[:, i] & ok[:, j]
    parts = []
    direct = 0
    for k in range(2):
        v = rng.normal(size=(*x.shape[:2], 2, 2))
        v[:, :, 0, 1] += 1.6
        c = lead.directions(
            i, j, d, v, np.zeros((len(ts), 2)), np.roll(np.arange(len(ts)), 77)
        )
        p = rng.normal(size=x.shape)
        f = rng.normal(size=(*mask.shape, 2, len(lead.PREDICTIONS)))
        f[..., 0] = lead.determinant(p, i, j)[0]
        z = totals(x, ok, p, i, j, c, f, b)
        parts.append(z)
        u = x[:, :, 3] - x[:, :, 0]
        w = x[:, :, 6] - x[:, :, 3]
        obs = (u[:, i] * w[:, j] - u[:, j] * w[:, i]) / 2
        E = (u[:, i] ** 2 + u[:, j] ** 2 + w[:, i] ** 2 + w[:, j] ** 2) / 4
        direct = direct + 0.5 * (obs * c[..., 0])[mask].sum() / E[mask].sum()
    frame, members = summary({"q": q}, parts, b)
    assert sorted(frame.loc[frame.sim_lo.notna(), "name"]) == sorted(lead.FAMILY)
    heading = frame[
        (frame.name == "current") & (frame.window == "touching") & (frame.band == "all")
    ]
    assert len(heading) == 3 and heading.records.eq(mask.sum()).all()
    np.testing.assert_allclose(heading.estimate, direct)
    assert direct > 0 and len(members) == 16
    for k in (0, 1):
        # Compare a nontrivial replicate with direct integer counts.
        weights, index = b.pair_weights(q, i, j, "midpoint")
        ix = 71
        weight = b.B[ix, b.t, None] * weights[ix, index] * mask
        prod = (
            b.B[ix][:, None, None]
            * weights[ix, index][None, :, None]
            * parts[k][:, :, 0]
        ).sum((0, 1))
        result = estimates(prod[None])
        np.testing.assert_allclose(
            np.nansum(E * weight) / weight.sum(), result["energy"]
        )
        np.testing.assert_allclose(
            np.nansum(obs * weight) / weight.sum(), result["observed"]
        )
