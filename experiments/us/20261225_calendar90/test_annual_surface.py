"""Model, time cut and scoring checks, requiring geometry but no held-out series."""

import numpy as np
import pytest

from calendar_inputs import geometry, hours_end
from calendar_inputs import timeidx
from casework import prepare
from calibration_folds import assignments
from annual_surface import build, covariance, bandwidth, reduce_transfer, geography
from reference_update import signals, combine, extend, averages
from choose_calendar import simplex, roll, window, calendar_fit, design, slopes, PERIODS
from compare import windows


def fixture():
    r = geometry("france", "reference")
    g = assignments("france")
    q = r[g == 1].reset_index(drop=True)
    r = r[g != 1].reset_index(drop=True)
    orig = hours_end(2012)[:40]
    cut = int(orig[0])
    rng = np.random.default_rng(233)
    n = orig[-1] + 1
    t = np.arange(n)
    z = (
        110
        - 35 * np.cos(t[:, None] * (2 * np.pi / 365.2425))
        + rng.normal(0, 12, (n, 1))
        + rng.normal(0, 7, (n, len(r)))
    )
    z[: timeidx("2006-01-01")] = np.nan
    z[rng.random(z.shape) < 0.07] = np.nan
    z[cut + 7, :] = np.nan
    h = z[..., None] + rng.normal(0.0, 1.0, (*z.shape, 4))
    return z.astype("f4"), h.astype("f4"), r, q, orig, cut


def test_covariance_and_terrain():
    for k in ("plains", "france", "iberia", "nordic"):
        r = geometry(k, "reference")
        q = geometry(k, "target")
        u = bandwidth(q, r)
        assert np.all((u >= 65) & (u <= 500)) and np.ptp(u) > 1.0
        for vary in [True, False]:
            K = covariance(r, r, r, vary)
            np.testing.assert_allclose(np.diag(K), 1.0)
            np.testing.assert_allclose(K, K.T, atol=1.0e-8)
            assert np.linalg.eigvalsh(K).min() > 0
            w = geography(r, q, vary)
            np.testing.assert_allclose(w.sum(1), 1.0, atol=1.0e-6)
            mu = 100.0 * np.exp(-r.height.to_numpy()[None, :] / 2700.0)
            test = reduce_transfer(mu, r, q, w)
            np.testing.assert_allclose(
                test, 100.0 * np.exp(-q.height.to_numpy()[None, :] / 2700.0), atol=0.001
            )


def test_single_issue_equals_prefix():
    z, h, r, q, o, cut = fixture()
    s = build(z[:cut], r, q, o, cut)
    f = prepare((z, h, r, q, o, cut))
    for k in ("season", "twelve", "scale"):
        np.testing.assert_allclose(
            f[k], s.scale if k == "scale" else s.choices[k], atol=0.0001
        )
    with pytest.raises(AssertionError):
        build(z, r, q, o, cut)
    with pytest.raises(AssertionError):
        build(z[:cut], r, r, o, cut)
    for i in (0, 7, 35):
        sub = build(z[:cut], r, q, o[i : i + 1], cut)
        np.testing.assert_allclose(sub.stack(), s.stack()[i : i + 91], atol=0.0001)
        for dt in (0, 365, 1460):
            batch = signals(z, s, q, dt)
            one = signals(z[: o[i] + 1], sub, q, dt)
            for name in batch:
                np.testing.assert_allclose(one[name][0], batch[name][i], atol=0.000001)


def test_year_boundary_and_windows():
    z, h, r, q, o, cut = fixture()
    s = build(z[:cut], r, q, o, cut)
    w = np.full(s.stack().shape[-1], 1.0 / s.stack().shape[-1])
    c = combine(s, w)
    x = signals(z, s, q)
    a = z.copy()
    a[:cut] = np.nan
    now = signals(a, s, q)
    for name in x:
        np.testing.assert_array_equal(x[name], now[name])
    fake = np.full((*x["adaptive"].shape[:2], 7), 42.0, dtype="f4")
    b = np.full((3, 6), 0.025)
    dyn = extend(c, s.scale, x["adaptive"], b, fake)
    late = extend(c, s.scale, x["adaptive"], b)
    np.testing.assert_array_equal(dyn[..., :7], fake)
    np.testing.assert_array_equal(late[..., :7], windows(c)[..., :7])
    np.testing.assert_array_equal(dyn[..., 7:], late[..., 7:])
    np.testing.assert_array_equal(extend(c, s.scale, x["adaptive"], b * 0), windows(c))


def test_update_filter():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(45, 12))
    x[5:11] = np.nan
    w = np.full((3, 12), 1.0 / 12)
    out = averages(x, w)
    for j, tau in enumerate([5, 30, 90]):
        for t in [0, 8, 15, 44]:
            wt = np.exp(-np.arange(t, -1, -1)[:, None] / tau) * w[0]
            den = np.sum(np.isfinite(x[: t + 1]) * wt)
            val = np.nansum(x[: t + 1] * wt) / (den + 0.1 * tau)
            np.testing.assert_allclose(out[t, :, j], val, atol=1.0e-9)
    assert (averages(x * np.nan, w) == 0.0).all()


def test_selection_and_missing_support():
    rng = np.random.default_rng(17)
    y = rng.normal(120, 15, (365, 9))
    p = rng.normal(size=(365, 9, 3)) + y[..., None]
    p[..., 1:] += 20.0
    y[10:60, 1] = np.nan
    y[:250, 0] = np.nan
    known = np.isfinite(y)
    data = dict(labels=y, table=p, sd=np.full_like(y, 20.0))
    for name in ("adaptive", "fixed", "regional", "local"):
        data[name] = rng.normal(size=(275, 9, 6))
    v = {}
    for lo, hi in PERIODS:
        out = roll(p, known, lo, hi)
        expected = np.nansum(
            np.where(
                np.isfinite(windows(y)[..., lo - 1 : hi, None]),
                np.stack(
                    [windows(p[..., k])[..., lo - 1 : hi] for k in range(3)], axis=-1
                ),
                0.0,
            ),
            axis=2,
        )
        np.testing.assert_allclose(out, expected, atol=1.0e-8)
        m = window(data, lo, hi)
        assert not m.keep[:, 0].any() and m.keep[:, 2:].all()
        assert np.isclose(m.w.sum(), 1.0)
        v[lo, hi] = m
    w = calendar_fit([v])
    assert w[0] > 0.98
    a = design([v], w)
    beta = np.asarray(slopes(a, 0.2)["adaptive"])
    assert beta.shape == (3, 6) and np.isfinite(beta).all()
    np.testing.assert_allclose(simplex(np.eye(5)), 0.2, atol=0.00001)
