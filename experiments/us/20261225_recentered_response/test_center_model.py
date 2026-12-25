"""Analytic and replay checks, independent of held-out station observations."""

import numpy as np
import pandas as pd
import pytest

from center_frame import (
    U,
    STORE,
    REGIONS,
    PERIOD,
    PUB,
    INFO,
    load,
    sites,
    query,
    frame,
    origins,
    timeidx,
)
from center_memory import (
    compare,
    first_moments,
    smooth,
    slot,
    phase_weights,
    verify_zero,
)
from center_engine import net, version, fingerprint, transform, alternatives
from center_fit import optimum, fit, record, PRESET, PRIORS, LAMBDA
from compare import windows


def test_frame():
    s = sites()
    assert len(s) == s.station.nunique() == 152 and s.past_km.min() > 5.0
    for r in REGIONS:
        q = query(r)
        assert len(q) in (24, 64) and set(q.station).isdisjoint(
            frame(r, "reference").station
        )
    for y in PERIOD:
        assert origins(y)[0] == timeidx(f"{y}-01-01")
        assert origins(y)[-1] + 90 == timeidx(
            f"{y}-12-31" if y < 2026 else "2026-11-30"
        )


@pytest.mark.skipif(
    not (STORE.parent / "stable_cycle").exists(), reason="requires local reference data"
)
def test_parent_unchanged():
    before = dict(version())
    u = fingerprint()
    assert version() == before and u is not version() and len(u) > len(before)


def test_slots():
    day = np.arange(8000, 10191)
    mask = np.ones((len(day), 5), bool)
    mask[::2, 1] = False
    mask[:1000, 2] = False
    x = np.random.default_rng(314).normal(size=(*mask.shape, 6))
    o = np.arange(10191, 10197)
    m, n = smooth(o, *first_moments(day, mask, dict(x=x)))
    assert verify_zero(day, o, mask, dict(x=x), m) < 1e-12
    for i, d in enumerate(o):
        w = np.exp(
            -0.5
            * ((((d / 365.2425 - slot(day) / 366 + 0.5) % 1) - 0.5) * 365.2425 / 45.0)
            ** 2
        )
        for j in range(5):
            k = w * mask[:, j]
            np.testing.assert_allclose(
                m["x"][i, j], k @ x[:, j] / k.sum(), atol=1.0e-10
            )
    with pytest.raises(AssertionError):
        smooth(o, *first_moments(day, np.zeros_like(mask), dict(x=x)))


def mock():
    rng = np.random.default_rng(19)
    f = dict(
        mu=rng.uniform(45, 70, (144, 4)),
        scale=rng.uniform(10, 20, (144, 4)),
        season=rng.uniform(80, 115, (144, 4)),
    )
    x = {k: rng.normal(size=(54, 4, n)) for k, n in [("G", 90), ("L", 7)]}
    b = {k: rng.normal(size=v.shape) for k, v in x.items()}
    return f, x, b


def test_constant_response():
    f, x, b = mock()
    a = transform(f, x, b)
    u = {k: np.linspace(-0.4, 0.4, v.shape[-1]) for k, v in x.items()}
    v = transform(
        f, {k: z + u[k] for k, z in x.items()}, {k: z + u[k] for k, z in b.items()}
    )
    for k in ("G", "L"):
        np.testing.assert_allclose(a["center_" + k], v["center_" + k], atol=1e-5)
        assert not np.allclose(a[k], v[k])
    d = transform(f, b, b)
    np.testing.assert_allclose(d["center_L"], windows(f["season"])[..., :7], atol=1e-5)
    np.testing.assert_allclose(d["center_G"], windows(f["season"]), atol=1e-5)


def test_limits():
    f, x, b = mock()
    d = transform(f, x, b)
    a = alternatives(d, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(a["blend"], a["L"], atol=1e-5)
    a = alternatives(d, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(a["blend_L"], a["center_L"], atol=1e-5)
    np.testing.assert_allclose(a["blend"][..., 7:], a["center_G"][..., 7:], atol=1e-5)


@pytest.mark.parametrize("prior", [0.0, 1.0])
def test_ridge(prior):
    k = np.linspace(0, 1, 1001)
    for xy in [-0.4, 0.0, 0.3, 1.0, 1.2, 10.0]:
        v = optimum(1.0, xy, prior)

        def score(x):
            return x * x - 2 * xy * x + LAMBDA * (x - prior) ** 2

        assert 0.0 <= v <= 1.0 and score(v) <= score(k).min() + 1e-10
    assert optimum(0, 0, prior) == prior


def test_exclude_future():
    rows = pd.DataFrame(
        [
            dict(year=y, region=r, endpoint=e, xy=0.2, x2=1.0)
            for y in range(2017, 2026)
            for r in REGIONS
            for e in PRESET
        ]
    )
    expect = fit(rows, 2020)
    rows.loc[rows.year >= 2020, "xy"] = 100.0
    assert fit(rows, 2020) == expect and fit(rows, 2026) != expect


def test_issue_coverage():
    obs = np.ones((365, 4))
    obs[1:51, 0] = np.nan
    obs[100:, 3] = np.nan
    p = windows(np.zeros_like(obs))
    d = dict(S=p, center_G=2 + p)
    v = record(d, obs, 1)
    assert v["sites"] == 3 and v["xy"] == 2.0 and v["x2"] == 4.0
    assert 30 * 3 < v["starts"] < 275 * 3


@pytest.mark.skipif(
    not (STORE.parent / "stable_cycle").exists(), reason="needs reference files"
)
def test_same_current_features():
    for r in REGIONS:
        a = net(r, 2026, "new", idx=137)
        assert len(a[0]) == a[4][-1] + 1
        assert max(compare(a).values()) < 1e-5
