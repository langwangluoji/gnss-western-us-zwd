import numpy as np
import pandas as pd
from layer_pairs import match, floor_error, pool


def test_matching_uses_only_estimates():
    stamp = pd.date_range("2019-01-01", periods=110, freq="12h")
    obs = pd.DataFrame(
        dict(
            nominal=stamp,
            station=["A", "A", "B", "B", "D"] * 22,
            hour=np.arange(110) * 12,
            layer=np.arange(110),
        )
    )
    x = np.random.default_rng(124).uniform(10, 17, len(obs))
    i, j, t, s = match(obs, x, 1.0)
    obs.layer = 0.0
    a, b, month, site = match(obs, x, 1.0)
    assert np.max(x[j] - x[i]) <= 1 and np.min(x[j] - x[i]) >= 0
    np.testing.assert_array_equal(a, i)
    np.testing.assert_array_equal(b, j)
    np.testing.assert_array_equal(t, month)
    np.testing.assert_array_equal(s, site)
    z = x[j] - x[i]
    values, frame = pool(t, s, dict(foo=z), 64)
    assert abs(np.sqrt(np.mean(z * z)) - values["foo"][0]) < 1.0e-10
    assert len(frame) == len(np.unique(s))


def test_optimistic_bound():
    x = np.linspace(-3, 4, 101)
    y = 4 * np.sin(x)
    loss = floor_error(x, y)
    minimum = np.min(
        np.abs(y[None] - x[None] * np.linspace(0, 1, 2001)[:, None]), axis=0
    )
    assert np.all(loss <= minimum + 1.0e-12)
    np.testing.assert_allclose(loss, minimum, atol=0.0011)
