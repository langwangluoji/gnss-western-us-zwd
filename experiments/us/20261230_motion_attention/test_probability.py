import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from uncertainty import normal, mixture, quantile, analytic, conditional_geometry
from world import layout


def test_cdf_and_crps():
    d = np.array([-2.0, 0.0, 7.0])
    e = np.array([-1.0, 0.5, 2.0])
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([2.0, 2.0, 4.0])
    bounds = tuple(quantile(p, d, a, b) for p in (0.05, 0.95))
    metrics = mixture(e, d, a, b, bounds)
    for p, x in zip((0.05, 0.95), bounds):
        np.testing.assert_allclose(
            0.5 * (ndtr((x - d) / np.sqrt(a)) + ndtr((x + d) / np.sqrt(b))),
            p,
            atol=1.0e-9,
        )
    for j in range(3):

        def cdf(x):
            return 0.5 * (
                ndtr((x - d[j]) / np.sqrt(a[j])) + ndtr((x + d[j]) / np.sqrt(b[j]))
            )

        loss = (
            quad(lambda u: cdf(u) ** 2, -np.inf, e[j])[0]
            + quad(lambda u: (1 - cdf(u)) ** 2, e[j], np.inf)[0]
        )
        np.testing.assert_allclose(loss, metrics["crps"][j], atol=1.0e-8)
    for key, values in normal(e, a).items():
        np.testing.assert_allclose(metrics[key][1], values[1])


def test_all_projections():
    for h in (0, 6):
        w, half, a, b, v, u = conditional_geometry(layout(605, "line", "block"), h)
        np.testing.assert_allclose(v, 0.5 * (a + b) + u, atol=1e-8)
        expected = analytic(0.5 * (a + b), u)
        assert expected[0, 3] < 0 < expected[1, 3]
        np.testing.assert_allclose(expected[:, [0, 1, 8]], 0.0, atol=1e-10)
