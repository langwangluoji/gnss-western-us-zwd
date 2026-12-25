import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import lognorm
import pytest

from positive_law import (
    marginal,
    intervals,
    setup,
    cross,
    clipped_cross,
    phi,
    METHODS,
)


def integral(f, a, b):
    return quad(f, a, b, epsabs=1.0e-11, epsrel=1.0e-11, limit=360)[0]


def test_crps_cdf_integrals():
    for m, s in [(2.0, 4.0), (20.0, 7.0), (65.0, 12.0)]:
        cfg = setup(m, s)

        def F(x):
            return ndtr((x - m) / s)

        law = lognorm(cfg["log_sd"], scale=np.exp(cfg["log_location"]))
        np.testing.assert_allclose(law.stats("mv"), [m, s * s], atol=1.0e-10)
        y = np.array([0.0, 1.0, 2.2, 4.0, 30.0, 70.0, 95.0])
        _, pred = marginal(y, m, s)
        for i, v in enumerate(y):
            neg = integral(lambda x: F(x) ** 2, -np.inf, 0)
            pos = integral(lambda x: F(x) ** 2, 0, v) + integral(
                lambda x: (1 - F(x)) ** 2, v, np.inf
            )
            alt = integral(lambda x: law.cdf(x) ** 2, 0, v) + integral(
                lambda x: law.sf(x) ** 2, v, np.inf
            )
            np.testing.assert_allclose(
                [pred[k]["crps"][i] for k in METHODS],
                [neg + pos, pos, alt],
                rtol=1.0e-10,
                atol=1.0e-10,
            )
            np.testing.assert_allclose(cfg["gain"], neg, atol=1.0e-11)
        a = intervals(m, s, cfg)
        np.testing.assert_allclose(a["lognormal"], law.ppf([0.05, 0.95]), atol=1.0e-11)
        assert a["clipped"][0] >= 0


def test_clipped_univariate_and_self():
    rng = np.random.default_rng(733)
    m = rng.uniform(0.1, 135, 32)
    s = rng.uniform(1, 30, 32)
    cfg = setup(m, s)
    for i, (u, v) in enumerate(zip(m, s)):
        mean = integral(lambda x: (u + v * x) * phi(x), max(-u / v, -14.0), 14.0)
        variance = (
            integral(
                lambda x: ((u + v * x) - mean) ** 2 * phi(x), max(-u / v, -14.0), 14.0
            )
            + ndtr(-u / v) * mean**2
        )
        np.testing.assert_allclose(
            [u + cfg["shift"][i], cfg["variance"][i]], [mean, variance], atol=1.0e-10
        )
    law = cross(m, s, m, s, np.ones_like(m), order=64)
    for key in METHODS:
        np.testing.assert_allclose(
            law[key]["correlation"], 1, atol=1.0e-11, rtol=1.0e-11
        )
        np.testing.assert_allclose(law[key]["semivariance"], 0, atol=1.0e-10)
        np.testing.assert_allclose(
            cross(m, s, m, s, np.zeros(len(s)))[key]["covariance"], 0, atol=1.0e-13
        )


def test_clipped_pair_against_conditional_normal():
    for a, b in [(0.07, 0.8), (0.32, 0.36), (1.3, 2.7), (1.5, 0.1), (3.4, 5.0)]:
        for r in (-0.995, -0.72, 0.0, 0.36, 0.78, 0.995):
            t = np.sqrt(1 - r * r)

            def mean(x):
                return x * ndtr(x) + phi(x)

            v = integral(
                lambda x: (x + a) * phi(x) * t * mean((b + r * x) / t), -a, np.inf
            ) - mean(a) * mean(b)
            np.testing.assert_allclose(clipped_cross(a, b, r, 64), v, atol=1.0e-10)
    rho = np.linspace(-1, 1, 111)
    out = clipped_cross(0.0, 0.0, rho, 48)
    known = (np.sqrt(1 - rho * rho) - 1 + rho * (np.pi / 2 + np.arcsin(rho))) / (
        2 * np.pi
    )
    np.testing.assert_allclose(out, known, atol=1.0e-14)


def test_positive_moments_covariance_restriction_and_domain():
    rng = np.random.default_rng(1)
    m = rng.uniform(1, 100, 23)
    s = rng.uniform(5, 35, 23)
    x = rng.normal(size=(len(s), 12))
    x /= np.linalg.norm(x, axis=1)[:, None]
    r = x @ x.T
    np.fill_diagonal(r, 1)
    full = cross(m[:, None], s[:, None], m, s, r, 48)
    index = [7, 0, 6, 3, 9, 8]
    a, b = m[index], s[index]
    sub = cross(a[:, None], b[:, None], a, b, r[np.ix_(index, index)], 48)
    for key in METHODS:
        f = full[key]["covariance"]
        assert np.linalg.eigvalsh(f).min() > -1.0e-9
        np.testing.assert_allclose(sub[key]["covariance"], f[np.ix_(index, index)])
    with pytest.raises(ValueError):
        setup(np.array([4.0, 0]), s[:2])
    with pytest.raises(ValueError):
        marginal(np.array([-1.0]), 2.0, 3.0)


def test_positive_scores_observation_mask_and_members():
    from positive_scores import estimates, summaries, pair_rows, STORED, MEASURES
    from resampling import Blocks

    rng = np.random.default_rng(412)
    ts = np.arange(17) * 24 * 7
    q = rng.normal(0, 0.04, (14, 8))
    b = Blocks(ts, q, draws=96)
    y = np.maximum(0, rng.normal(21, 10, (17, 14, 7)))
    y[:7, 2, :] = np.nan
    y[-6:, 3, 0] = np.nan
    m = rng.uniform(1, 43, y.shape)
    s = rng.uniform(3, 14, y.shape)
    z = np.full((17, 2, len(STORED), 91), 0.25, dtype=np.float32)
    data = list(pair_rows(q, y, m, s, z))
    for h in [0, 6]:
        n = 0
        values = []
        for i in range(len(q)):
            for j in range(i):
                if np.linalg.norm(q[i, :2] - q[j, :2]) <= 0.15:
                    val = 0.5 * (y[:, i, h] - y[:, j, h]) ** 2
                    n += np.isfinite(val).sum()
                    values.extend(val)
        part = [v for v in data if v["subset"] == "all" and v["lead"] == h]
        assert len(part) == 3 and all(v["n"] == n for v in part)
        np.testing.assert_allclose(
            [v["observed_gamma"] for v in part], np.nanmean(values)
        )
        raw, draws = estimates(y[..., h], m[..., h], s[..., h], b)
        row = next(r for r in raw if r["subset"] == "all" and r["law"] == "lognormal")
        error = y[..., h] - m[..., h]
        np.testing.assert_allclose(row["rmse"], np.sqrt(np.nanmean(error**2)))
        frame = summaries(h, [draws, draws])
        assert len(frame) == 5 * len(MEASURES)
        unchanged = frame[
            frame.name.eq("clipped-gaussian") & frame.metric.str.contains("brier|cover")
        ]
        np.testing.assert_allclose(unchanged.estimate, 0)
