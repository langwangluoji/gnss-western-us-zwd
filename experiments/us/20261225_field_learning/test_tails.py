"""Multivariate and univariate proper scores from independent SciPy routines."""

import numpy as np
from scipy.integrate import quad
from scipy.stats import multivariate_t, t
from tails import nll, crps_student, standard, quantile, cdf, estimate


def test_logscore():
    rng = np.random.default_rng(711)
    for d in (1, 7, 33):
        A = rng.normal(size=(d, d))
        S = A @ A.T + 2 * np.eye(d)
        x = rng.standard_normal(d)
        for nu in (2.2, 4.73, 32.0, 1000.0):
            score = (
                nll(x @ np.linalg.solve(S, x) / d, d, nu)
                + 0.5 * np.linalg.slogdet(S)[1] / d
            )
            ref = -multivariate_t.logpdf(x, np.zeros(d), S * (nu - 2) / nu, nu) / d
            np.testing.assert_allclose(score, ref, rtol=1.0e-10, atol=2.0e-10)


def test_marginal():
    for nu in (2.06, 5.7, 32.0, 380.0, 10000.0):
        for z, s in ((0.0, 2.0), (-3.1, 1.5)):
            f = t(nu, loc=z, scale=s * standard(nu))
            ref = quad(lambda x: (f.cdf(x) - float(x > 0)) ** 2, -np.inf, np.inf)[0]
            np.testing.assert_allclose(crps_student(z, s, nu), ref, rtol=1.0e-8)
        np.testing.assert_allclose(cdf(quantile(0.975, nu), nu), 0.975, rtol=1.0e-9)
    rng = np.random.default_rng(4299)
    nu = 5
    x = rng.standard_t(nu, size=40000) * standard(nu)
    result = estimate(x * x, 1)
    assert 4.5 < result["nu"] < 5.5 and result["gain"] > 0


def test_tail_reports():
    from distribution import assess, field_distributions
    from resampling import Blocks
    from tails import parameters
    from test_increments import toy
    from scipy.stats import norm
    import pandas as pd

    ts, q, p, y, s = toy()
    block = Blocks(ts, q, draws=99)
    paths = {17: (p, s), 42: (p + 2.0, s)}
    params = parameters()
    summary = assess(y, paths, block, params, {})
    cdf0 = summary["tail_cdf"].query("lead==0 and mm==100 and model=='gaussian'")
    p0 = p[:, :, 0]
    s0 = s[:, :, 0]
    a = y[:, :, 0]
    mask = np.isfinite(a)
    actual = ((a[mask]) <= 100).mean()
    np.testing.assert_allclose(cdf0.observed.item(), actual)
    pgt = np.stack([1 - norm.cdf(100, v[0][:, :, 0], s0) for v in paths.values()])
    np.testing.assert_allclose(cdf0.predictive.item(), 1 - pgt[:, mask].mean())
    risk = summary["tails_marginal"].query(
        "lead==0 and metric=='brier100' and sampling=='two_way' and name=='gaussian'"
    )
    np.testing.assert_allclose(
        risk.estimate.item(), ((pgt[:, mask] - (a[mask] > 100)) ** 2).mean()
    )
    r = summary["tail_reliability"].query(
        "lead==0 and threshold==100 and model=='gaussian'"
    )
    assert r.seed_records.sum() == 2 * mask.sum()
    np.testing.assert_allclose(
        r.squared_loss.sum() / r.seed_records.sum(), risk.estimate.item()
    )
    frame = pd.DataFrame(
        [
            dict(
                group="network",
                model="field_ml",
                idx=i,
                seed=seed,
                sites=11,
                nll=nll(0.9, 77, np.inf) + 1,
                quadratic=0.9,
                log_scale=1,
            )
            for i in range(len(ts))
            for seed in (17, 42)
        ]
    )
    f = field_distributions(frame, block, params)
    np.testing.assert_allclose(
        f.query("name=='gaussian'").estimate.item(), frame.nll.mean()
    )
