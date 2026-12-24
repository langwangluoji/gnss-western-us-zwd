"""Harmonic projection, leakage barriers, weighted fitting and masks."""

import numpy as np
import pytest
from scipy.optimize import check_grad

from stable_design import F, ORIG, REGIONS, STORE, PUB, roles, CUT, frame
from recent_series import stream, guard
from crossfit import fold_ids, data, year_size
from cycle_fit import (
    split,
    repeat,
    corrected,
    moments,
    loss,
    statistic,
    parameters,
    calendar,
)
from change_fit import (
    annual_center,
    center,
    subsets,
    DIM,
    endpoint,
    moment,
    solve,
    estimate,
)


def test_dates():
    d = roles()
    assert len(ORIG) == 244 and ORIG[0] == CUT and ORIG[-1] - CUT == 243
    assert (d.role == "target").sum() == 224
    for k in REGIONS:
        r = frame(k, "reference")
        q = frame(k, "target")
        assert set(r.station).isdisjoint(q.station)
        f = fold_ids(k, r)
        assert set(f) == set(range(4))


def test_leap_day():
    a = np.arange(365)[:, None].astype(float)
    assert np.array_equal(repeat(a, 2017), a)
    y = repeat(a, 2024)
    assert y.shape == (366, 1)
    assert np.array_equal(y[[58, 59, 60, 365], 0], [58, 58.5, 59, 364])


def test_orthogonal():
    rng = np.random.default_rng(7)
    for n, y in ((365, 2019), (366, 2020)):
        base = rng.normal(60, 3, (n, 4))
        d = {k: rng.normal(50, 5, (n, 4)) for k in ("S", "T", "M")}
        a = split(base, d, y)
        for j, key in enumerate(d):
            v, c = corrected(base, a, [np.eye(3)[j]])
            assert c == 0
            np.testing.assert_allclose(v, d[key], atol=1e-12)
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            np.testing.assert_allclose(
                (a[..., i, :] * a[..., j, :]).mean(0), 0, atol=1e-10
            )
        np.testing.assert_allclose(a[..., 1:, :].mean(0), 0, atol=1e-10)


@pytest.mark.parametrize("size", [3, 9])
def test_gradients(size):
    g = np.random.default_rng(431)
    x = g.normal(size=(27, 8, 10))
    m = x.transpose(0, 2, 1) @ x
    p = np.ones(len(m)) / len(m)
    f = lambda b: loss(b, m, p)[0]
    grad = lambda b: loss(b, m, p)[1]
    assert check_grad(f, grad, np.full(size, 0.22)) < 2e-6


def test_center():
    x = np.arange(DIM * 3, dtype=float).reshape(1, 3, DIM)
    u = {k: np.broadcast_to(x, (year_size(k) - 90, 3, DIM)) for k in (2017, 2018, 2020)}
    a = annual_center(u)
    np.testing.assert_allclose(center(u[2017], a, 2017), 0, atol=2e-6)


def test_pair_moment():
    x = np.ones((8, 3, DIM))
    x[:, 0] = 2
    ok = np.ones((8, 3), dtype=bool)
    ok[1:, 2] = False
    y = x[:, :, 1]
    m = moment(x, ok, y)
    np.testing.assert_allclose(m, 2.0, atol=1e-10)
    assert moment(x, ~np.ones_like(ok), y) is None


def test_ridge():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(40, 4, DIM))
    y = x[:, :, 0]
    t = moment(x, np.ones_like(y, dtype=bool), y)
    rows = [(dict(region=r, loss="paired", endpoint="D8-30"), t) for r in REGIONS]
    got = solve(rows, "paired", "D8-30", 0.1)
    u = x.reshape(-1, DIM)
    ref = np.linalg.lstsq(
        np.vstack([u, np.eye(DIM) * np.sqrt(0.1 * len(u))]),
        np.r_[y.ravel(), np.zeros(DIM)],
        rcond=None,
    )[0]
    np.testing.assert_allclose(got, ref, rtol=1e-11)


def test_paired_masks():
    def make(y):
        n = year_size(y) - 90
        return dict(
            V=np.ones((n, 2, 90), dtype=bool),
            X=np.ones((n, 2, DIM)) * 3,
            y=np.full((n, 2, 90), 5.0),
        )

    a, b = make(2017), make(2020)
    a["V"][:, 0, 7:12] = False
    x, n, c = subsets(a, (b, 2017, 2020))
    assert len(x) == 216 and not np.any(x) and not np.any(c)
    sel, resp = endpoint(n, c, "D8-30")
    assert not sel[:, 0].any() and sel[:, 1].all() and not np.any(resp)


@pytest.mark.skipif(
    not (STORE / "histories").exists(), reason="requires local training files"
)
def test_moments_against_explicit():
    for r in REGIONS:
        base = data(r, 2017, "train")
        for y in (2021, 2024, 2025):
            h = data(r, y, "train")
            x, n = calendar(y, h, base, parameters(y))
            assert n == 0
            obs = h["obs"]
            explicit = lambda x: np.lib.stride_tricks.sliding_window_view(
                x[1:], 90, axis=0
            )[..., 30:]
            cnt = explicit(np.isfinite(obs)).sum(-1)
            valid = cnt >= 48
            use = (valid.sum(0) >= 30) & (np.isfinite(obs).sum(0) >= 180)
            e = np.nansum(explicit(x - obs), -1) / np.maximum(cnt, 1)
            v = np.sqrt(np.where(valid, e**2, 0).sum(0)[use] / valid.sum(0)[use])
            mat, fold, cases = moments(y, h, base)
            pred = statistic(parameters(y)["separate"]["weights"], mat)[0]
            np.testing.assert_allclose(pred, v, atol=1.0e-9, rtol=0)
    assert set(estimate()) == {"ordinary", "paired"}


@pytest.mark.skipif(
    not (F / "reference_inputs.json").exists()
    or not (STORE / "reference_series").exists(),
    reason="requires reference files",
)
def test_reference_history():
    r, z, h = stream("west", CUT + 13)
    assert len(z) == len(h) == CUT + 13
    with pytest.raises(AssertionError):
        stream("west", ORIG[-1] + 2)


@pytest.mark.skipif(PUB.exists(), reason="pre-release access refusal only")
def test_labels_sealed():
    if not (F / "spatial_release.py").exists():
        pytest.skip("release module not built")
    with pytest.raises(RuntimeError):
        guard("target")
