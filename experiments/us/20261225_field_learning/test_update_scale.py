import numpy as np
from scipy.optimize import minimize_scalar
from conditioning import condition
from update_scale import fit, adjust, project, MODES, TAGS, SEEDS, PROJECTION
from update_scale_scores import analyse, FAMILY, pooled
from resampling import Blocks, Macro


def example():
    rng = np.random.default_rng(43611)
    y = rng.normal(80.0, 22.0, (130, 22, 6))
    a0 = y[None] + rng.normal(0, 5, (2, *y.shape))
    bank = {"prior": a0}
    for tag, v in zip(PROJECTION, (0.2, -0.6, 0.8, 1.4)):
        bank[tag] = a0 + v * (y[None] - a0) + rng.normal(0, 0.42, a0.shape)
    y[rng.random(y.shape) < 0.06] = np.nan
    y[:77, 0, 1:] = np.nan
    u = rng.normal(0, 0.71, (215,))
    return y, np.stack([bank[k] for k in MODES], axis=1), u


def test_clipped_regression():
    y, base, u = example()
    report, development = fit(y, base, u)
    assert report["gamma"] == np.sqrt((u * u).mean())
    assert np.all(np.array(report["alpha"]["neural"]) == 2.0)
    assert np.all(np.array(report["alpha"]["field"]) == 0.0)
    original = {tag: base[:, j] for j, tag in enumerate(MODES)}
    results = adjust(original, report)
    for key in PROJECTION + ("combined",):
        if key == "combined":
            a, b = original["fresh"], results["fit_spectral"]
            maximum = 1.0
        else:
            a, b = original["prior"], original[key]
            maximum = 2.0
        for k, coef in enumerate(project(y, a, b, maximum)):

            def score(v):
                return np.nanmean(
                    ((1 - v) * a[..., k] + v * b[..., k] - y[..., k]) ** 2
                )

            opt = minimize_scalar(score, method="bounded", bounds=(0.0, maximum))
            assert score(coef) <= opt.fun + 1e-12
    for name in TAGS:
        expected = np.sqrt(np.nanmean((results[name] - y) ** 2, axis=(0, 1, 2)))
        np.testing.assert_allclose(
            development.loc[development.model == name, "pooled_rmse"], expected
        )


def test_direct_rescaled_covariance():
    rng = np.random.default_rng(28190)
    a = rng.normal(size=(17, 5))
    C = a @ a.T + np.eye(17)
    times = np.sqrt(np.diag(C))
    K = C / np.outer(times, times)
    x = rng.normal(size=8)
    shift, sd = condition(K[9:, 9:], K[:9, 9:], x / times[9:])
    for gamma in (0.52, 0.93, 1.6):
        s = times.copy()
        s[9:] *= gamma
        M = K * np.outer(s, s)
        P = M[:9, 9:] @ np.linalg.inv(M[9:, 9:])
        np.testing.assert_allclose(P @ x, times[:9] * shift / gamma, atol=1e-11)
        np.testing.assert_allclose(
            np.diag(M[:9, :9] - P @ M[9:, :9]), (times[:9] * sd) ** 2, atol=1e-11
        )


def test_balanced_panels():
    rng = np.random.default_rng(90441)
    y, base, u = example()
    ts = np.arange(len(y)) * 24
    q = rng.normal(0, 0.33, (y.shape[1], 8))
    valid = Blocks(ts, q, draws=128)
    macro = Macro(valid, np.isfinite(y), 60)
    error = base[1, 1] - y
    stats = pooled(macro, error)
    for j in (0, 1, 77, 127):
        w = valid.B[j, valid.t, None] * valid.station[j]
        for k in range(6):
            use = np.isfinite(error[..., k]) & macro.eligible[:, k]
            truth = np.average(error[..., k][use] ** 2, weights=w[use])
            np.testing.assert_allclose(stats[j, k], truth, rtol=0, atol=1e-11)

    def loader(seed):
        z = np.random.default_rng(seed)
        return {tag: z.normal(80, 8, y.shape) for tag in TAGS}

    rows, values = analyse(dict(ts=ts, q=q), y, np.arange(len(y)), loader, 128, 30, 60)
    assert len(rows) == len(SEEDS) * len(TAGS) * 2
    a = values[values.sim_lo.notna()]
    assert len(a) == 8 and a.metric.eq("macro_rmse").all()
    assert set(a.lead + ":" + a.model) == set(FAMILY)
    direct = rows[(rows.metric == "pooled_mse") & (rows.model == "spectral")].now.mean()
    d = values[
        (values.metric == "pooled_mse")
        & (values.model == "spectral")
        & (values.lead == "now")
    ]
    np.testing.assert_allclose(d.estimate, direct)
