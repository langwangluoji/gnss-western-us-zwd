"""Reference-only tests. Exact finite conditional examples and matched weighting."""

from itertools import product

import numpy as np
import pytest

from information import Pool, complete, terms, vector
from information_issue import variance
from resampling import Blocks


def test_conditional_means():
    d, f, e = np.array(list(product((-2.0, 2.0), (-3.0, 3.0), (-4.0, 4.0)))).T
    y = 81 + d + f + e
    predicted = [np.full_like(y, 81.0), 81 + d, 81 + d + f]
    v = (29.0, 25.0, 16.0)
    chain = [(x, {"": np.full_like(x, s)}) for x, s in zip(predicted, v)]
    a = complete({k: np.mean(v) for k, v in terms(chain, y).items()})
    for name in ["df", "de", "fe", "residual01", "residual12", "residual02"]:
        assert a[name] == 0
    assert a["gain02"] == a["movement02"] == 13.0
    # Paired update 2 overshoots; the first and final residuals are dependent.
    chain[-1] = (predicted[2] + 0.75 * d, {})
    chain = [(x, {}) for x, v in chain]
    b = complete({k: np.mean(v) for k, v in terms(chain, y).items()})
    assert b["de"] == -3 and b["df"] == 3 and b["cross01"] == 0
    np.testing.assert_allclose(b["gain02"], 13 - 2.25)
    assert b["gain12"] < b["movement12"]


def test_separate_precision():
    rng = np.random.default_rng(944)
    h = rng.normal(size=(18, 12))
    c = h @ h.T + 1e-4 * np.eye(len(h))
    sd = np.sqrt(c.diagonal())
    i, j = np.triu_indices(len(h), 1)
    r = c[i, j] / (sd[i] * sd[j])
    b = np.eye(len(h))[i] - np.eye(len(h))[j]
    np.testing.assert_allclose(variance(sd, i, j, r), (b @ c @ b.T).diagonal())
    with pytest.raises(ValueError):
        variance(sd, i, j, np.ones_like(r))
    with pytest.raises(ValueError):
        variance(-sd, i, j, r)


@pytest.mark.parametrize("kind", ["level0", "level6", "increment0"])
def test_mask_and_weights(kind):
    rng = np.random.default_rng(401)
    q = rng.uniform(-0.5, 0.5, (9, 8))
    left, right = np.triu_indices(len(q), 1)
    ts = np.arange(140) * 24
    block = Blocks(ts, q, draws=31)
    m = rng.normal(size=(len(ts), len(q), 7))
    y = m.copy()
    y[rng.random(y.shape) < 0.4] = np.nan
    z = vector(y, kind, left, right)
    pred = vector(m, kind, left, right)
    match = Pool(block, kind, q, left, right, z)
    got = match.avg({"p": match.add(pred**2)})["p"]
    expected = []
    if kind == "increment0":
        weights, sq = block.pair_weights(q, left, right, "midpoint")
    else:
        weights, sq = block.A, block.s
    for t, a in zip(block.B, weights):
        weight = (t[block.t, None] * a[None, sq]) * np.isfinite(z)
        expected.append(
            np.nansum(weight * z * z) / weight.sum() if weight.sum() else np.nan
        )
    np.testing.assert_allclose(got, expected, equal_nan=True)
    mismatch = pred.copy()
    mismatch[np.isfinite(z)] = np.nan
    with pytest.raises(ValueError):
        match.add(mismatch)
