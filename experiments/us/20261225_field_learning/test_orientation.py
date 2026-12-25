"""Against direct enumeration, geographic order changes and the spectral model."""

import numpy as np
from orientation import axes, pairs, products, totals, local_products, summaries
from resampling import Blocks
from spectral import basis, lift, PAIR
from spectral_fit import parameters
from lag_fit import weights


def design():
    rng = np.random.default_rng(505)
    n = 29
    ts = np.arange(157) * 24
    q = rng.normal(scale=0.17, size=(n, 8))
    z = rng.normal(size=(len(ts), n, 7, 2))
    mask = rng.uniform(size=z.shape[:2]) > 0.22
    u = rng.normal(size=(len(ts), 2))
    u /= np.linalg.norm(u, axis=1)[:, None]
    return ts, q, z, mask, u, np.roll(np.arange(len(ts)), 7)


def test_signs_and_invariance():
    ts, q, z, ok, u, perm = design()
    i, j, d, r = pairs(q)
    assert (r > 0).all() and (r <= 150).all()
    signs = axes(d, u, perm)
    a, b = products(z, i, j, 1, 2)
    c, f = products(z, j, i, 1, 2)
    np.testing.assert_allclose(a, c)
    np.testing.assert_allclose(b, -f)
    for k, entry in axes(-d, u, perm).items():
        np.testing.assert_allclose(signs[k] * b, entry * f)
    assert np.all((np.abs(signs["north"]) + np.abs(signs["east"])) == 1)
    table = local_products(z, ok)
    assert len(table) == 28
    ref = table[(table["first"] == 1) & (table["second"] == 4)].iloc[0]
    np.testing.assert_allclose(ref.observed, (z[ok][:, 1] * z[ok][:, 4]).mean())


def test_against_direct_enumeration():
    ts, q, z, mask, u, perm = design()
    b = Blocks(ts, q, draws=128)
    fits = parameters()
    fixed = lift(fits["full"], "full")
    spatial, raw = totals(b, q, z, mask, u, perm, fixed, fits["state"])
    obs, ci, sim = summaries(b, spatial, raw)
    assert sim.sim_hi.notna().sum() == 4
    i, j, d, r = pairs(q)
    A = basis(q, weights())
    ref = obs[
        (obs.axis == "east") & (obs.lag == "1to2") & (obs.lo == 0) & (obs.hi == 150)
    ].iloc[0]
    data = []
    h = PAIR.index((1, 2))
    for a, c, delta in zip(i, j, d):
        if abs(delta[0]) < abs(delta[1]):
            continue
        if delta[0] < 0:
            a, c = c, a
        for t in np.flatnonzero(mask[:, a] & mask[:, c]):
            full = fixed[h] @ A[h, :, a, c]
            theta = lift(fits["state"], "state", u[t])[h]
            value = theta @ A[h, :, a, c]
            data.append(
                [
                    (z[t, a, 1] * z[t, c, 2]).mean(),
                    (z[t, a, 2] * z[t, c, 1]).mean(),
                    full,
                    value,
                ]
            )
    assert len(data) == ref.records
    np.testing.assert_allclose(
        [
            ref.observed_forward,
            ref.observed_backward,
            ref.fixed_forward,
            ref.state_forward,
        ],
        np.mean(data, axis=0),
        atol=1e-12,
    )
    for direction in ("adaptive", "east", "north", "shuffled"):
        x = obs[
            (obs.axis == direction) & (obs.lag == "1") & (obs.hi == 150) & (obs.lo == 0)
        ].iloc[0]
        np.testing.assert_allclose(
            x.observed_odd, sim[sim.name == direction].estimate.item()
        )
        group = obs[
            (obs.axis == direction) & (obs.lag == "1") & (obs.hi - obs.lo == 50)
        ]
        np.testing.assert_allclose(
            x.observed_odd, np.average(group.observed_odd, weights=group.records)
        )
        assert x.records == group.records.sum()


def test_shuffling_retains_the_same_pairs():
    ts, q, z, mask, u, perm = design()
    b = Blocks(ts, q, draws=128)
    p = parameters()
    _, raw = totals(b, q, z, mask, u, perm, lift(p["full"], "full"), p["state"])
    for label in ["1", "4", "6", "1to2"]:
        static = raw[label, "north", 0, 150] + raw[label, "east", 0, 150]
        adaptive = raw[label, "adaptive", 0, 150]
        placebo = raw[label, "shuffled", 0, 150]
        for v in [static, placebo]:
            for index in [0, 1, 2, 4, 6]:
                np.testing.assert_allclose(
                    v[..., index], adaptive[..., index], atol=1e-10
                )
