"""Independent checks of the covariance inversion and the conditional response."""

from types import SimpleNamespace
import numpy as np
import pytest

from cubic import right
from posterior_integral import energies
from response_geometry import conditional_blocks, for_rule, ratios
from training_moments import decompose, estimated_blocks, filters, invert
from world import VELOCITY, MEAN, layout, blocks


def test_population_parameters_and_blocks():
    a = np.sqrt(3) * 18 / 85
    d1, d2 = [400 * (1 - (1 + j * a) * np.exp(-j * (a + 1 / 12))) for j in (1, 2)]
    est = invert(400, d1, d2, d1 + 9)
    np.testing.assert_allclose(
        [est[k] for k in ("length", "lifetime", "noise_variance")],
        [85, 12, 9],
        atol=1e-10,
    )
    g = layout(511, "open", "spread")
    c, b, t = [
        sum(x) / 2 for x in zip(blocks(g, VELOCITY), blocks(g, -VELOCITY), strict=True)
    ]
    cf, bf = estimated_blocks(g, SimpleNamespace(variance=400, **est))
    np.testing.assert_allclose(cf, c, atol=1e-10)
    np.testing.assert_allclose(bf, b, atol=1e-10)
    lin = right(b, c)
    for _, output, v in filters():
        r = decompose(c, b, t, lin, right(bf, cf), MEAN, v)
        assert abs(r["above_linear"]) < 1e-20
        z = decompose(c, b, t, lin, lin * 0, MEAN + 3, v)
        assert z["intercept"] == (9 if output == "point" else 0)
        assert z["weights"] > 0


def test_failed_inversion():
    with pytest.raises(ValueError, match="ordering"):
        invert(10, 3, 6, 2)
    with pytest.raises(ValueError, match="range"):
        invert(10, 3, 4, 5)
    with pytest.raises(ValueError, match="lifetime"):
        invert(10, 1, 6, 2)


def test_response_ratio_and_zero():
    v = ratios([1, 4, 4, 4], [0, 4, 1, 4], [0, 4, 2, -4])
    np.testing.assert_equal(v["fraction"], [0, 1, 0.75, -3])
    assert np.isnan(v["c"][0])
    np.testing.assert_equal(v["projection"][1:], np.ones(3))
    with pytest.raises(ValueError):
        ratios(1, 1, 1.1)


def small_problem():
    rnd = np.random.default_rng(791236)
    a = [rnd.standard_normal((7, 7)) for _ in (1, -1)]
    law = [u @ u.T + np.eye(7) for u in a]
    cs = [t[2:, 2:] for t in law]
    bs = [t[:2, 2:] for t in law]
    ts = [t[:2, :2] for t in law]
    idx = np.array([True, False, True, False, True])
    return cs, bs, ts, idx


def test_gaussian_and_shared_only():
    cs, bs, ts, idx = small_problem()
    lin = right(sum(bs), sum(cs))
    for gaussian in (True, False):
        x = [[sum(a) / 2] * 2 for a in (cs, bs, ts)] if gaussian else (cs, bs, ts)
        cov, full = conditional_blocks(*x, idx)
        both = for_rule(cov, full, lin, np.eye(2))
        shared = for_rule(cov, full, lin * idx, np.eye(2))
        assert both["information"] > 1e-5
        np.testing.assert_allclose(
            [shared["useful"], shared["response"]], 0, atol=1e-12
        )
        if gaussian:
            np.testing.assert_allclose(
                [both["useful"], both["response"], both["alignment"]],
                both["information"],
                atol=1e-12,
            )
        else:
            assert both["useful"] < both["information"]


def test_condition_each_linear_target_separately():
    cs, bs, ts, idx = small_problem()
    f = right(sum(bs), sum(cs)) + 0.1
    t = np.array([[1.0, -1.0]])
    cov, full = conditional_blocks(cs, bs, ts, idx)
    stats = for_rule(cov, full, f, t)

    # Construct each scalar target before computing the posterior. This also
    # checks the target-report cross terms in the joint conditional covariance.
    def scalar_risk(a, b):
        u, v = a * t, b * t @ f
        s = [c[idx][:, idx] for c in cs]
        d = [(u @ g + v @ c)[:, idx] for g, c in zip(bs, cs, strict=True)]
        var = (
            sum(
                u @ x @ u.T + v @ c @ v.T + 2 * u @ g @ v.T
                for x, c, g in zip(ts, cs, bs, strict=True)
            )
            / 2
        )
        z, w, _ = energies(s, d)
        return (
            var - 0.5 * right(sum(d), sum(s)) @ sum(d).T - (z * (1 - w)) @ z.T
        ).item()

    np.testing.assert_allclose(stats["shared"], scalar_risk(1, 0), atol=1e-12)
    np.testing.assert_allclose(stats["response"], scalar_risk(0, 1), atol=1e-12)
    np.testing.assert_allclose(
        stats["useful"], scalar_risk(1, 0) - scalar_risk(1, -1), atol=1e-12
    )
