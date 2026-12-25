"""Full score pipeline using synthetic sites and missing masks only."""

import numpy as np
from domain import utc
from joint_validation import evaluate
from law_intervals import pooled, abs_gaussian, crps
from scipy.stats import norm
from scipy.integrate import quad


def artificial(root, length=16, n=24):
    rng = np.random.default_rng(287)
    q = rng.normal(0, 0.14, (n, 8))
    g = rng.normal(0, 0.22, (28, 8))
    q[1::2, :2] += np.array([0.1, 0.1])
    lat = 37.75 + np.tile([-2.0, 2.0], n // 2)
    start = utc("2025-01-01")
    dates = start + np.arange(length) * 24
    z = rng.uniform(0, 135, (24 * length, len(g)))
    z[rng.random(z.shape) < 0.05] = np.nan
    sample = dict(ts=dates, g=g, q=q, z=z, start=start)
    shape = (len(dates), n, 7)
    y = 100 + rng.standard_normal(shape) * 10
    y[0, :] = np.nan
    y[1, 3:, 0] = np.nan
    y[2:5, 0:4, :] = np.nan
    y[rng.random(y.shape) < 0.01] = np.nan
    paths = {}
    for seed in (17, 42):
        f = rng.normal(size=(*shape, 16))
        f *= np.sqrt(0.80 / (1 + (f**2).sum(-1, keepdims=True)))
        paths[seed] = root / f"{seed}.npz"
        np.savez(
            paths[seed],
            p=100 + rng.normal(size=shape),
            s=8 + rng.random(shape),
            f=f,
            r=0.85 * rng.random(shape),
        )
    return sample, y, lat, paths


def test_sampling_and_law(tmp_path):
    sample, y, lat, fc = artificial(tmp_path)
    out = evaluate(sample, y, lat, fc, tmp_path / "cache", draws=100)
    f = out["field"].query("group=='network'").set_index("model")
    assert (f.issues_per_fit == len(y) - 2).all()
    np.testing.assert_allclose(
        out["field_ci"]
        .query("group=='network' and metric=='nll' and name=='field_ml-neural'")
        .estimate.item(),
        f.loc["field_ml", "nll"] - f.loc["neural", "nll"],
        atol=1e-12,
    )
    d = out["pair"].query("group=='time'").set_index("model")
    np.testing.assert_allclose(
        d.loc["field_ml", "nll"], d.loc["neural", "nll"], atol=1e-10
    )
    assert (
        d.loc["field_ml", "pairs_per_fit"] == np.isfinite(y[:, :, [0, 6]]).all(-1).sum()
    )
    np.testing.assert_allclose(
        np.ptp(
            out["marginal_ci"]
            .query("name=='scaled' and metric=='coverage90' and lead==0")
            .estimate.values
        ),
        0.0,
        atol=1e-12,
    )
    expected = []
    for file in fc.values():
        with np.load(file) as packet:
            p = packet["p"][:, :, 3]
            s = packet["s"][:, :, 3]
            expected.append(np.nanmean(norm.logpdf(y[:, :, 3], loc=p, scale=s)))
    row = out["marginal_ci"].query(
        "name=='original' and metric=='nll' and lead==3 and sampling=='two_way'"
    )
    np.testing.assert_allclose(row.estimate.item(), -np.mean(expected), atol=1e-12)


def test_folding_and_crps():
    for mu, s in [(0.0, 1.0), (-4.0, 0.5), (1.7, 2.6)]:
        folded = quad(lambda x: abs(x) * norm.pdf(x, mu, s), -np.inf, np.inf)[0]
        np.testing.assert_allclose(abs_gaussian(mu, s), folded, rtol=1e-10)
        ref = quad(lambda x: (norm.cdf(x, mu, s) - (x > 0)) ** 2, -np.inf, np.inf)[0]
        np.testing.assert_allclose(crps(mu, s), ref, rtol=1e-10)


def test_product_resampling():
    rng = np.random.default_rng(543)
    sums = rng.normal(size=(11, 8, 9))
    a = rng.integers(0, 4, size=(377, 11))
    b = rng.integers(0, 4, size=(377, 8))
    np.testing.assert_allclose(
        pooled(sums, a, b), np.einsum("dt,ds,tsk->dk", a, b, sums), atol=1e-11
    )
