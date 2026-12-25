"""Small CPU checks for the sensitivity study. Run with PyTorch."""

import numpy as np
import torch as t
from jacobian_common import (
    PATHS,
    score_differential,
    decompose,
    response,
    check_summary,
)


def test_route():
    t.manual_seed(35)
    s = t.randn(5, 7, 8, 64, dtype=t.float64, requires_grad=True)
    mask = t.rand(5, 1, 1, 64) < 0.25
    values = t.randn(5, 1, 64, dtype=t.float64) * 24.0 + 70.0
    w = s.masked_fill(mask, -1.0e4).softmax(-1)
    level = (w * values[:, :, None]).sum(-1).mean(-1)
    expected = t.autograd.grad(level.sum(), s)[0]
    t.testing.assert_close(
        score_differential(w, values), expected, atol=1.0e-13, rtol=1.0e-13
    )
    t.testing.assert_close(
        score_differential(w, values + 25.0), expected, atol=1.0e-13, rtol=1.0e-13
    )
    t.testing.assert_close(
        expected.sum(-1),
        t.zeros_like(level[..., None].expand_as(expected[..., 0])),
        atol=1.0e-13,
        rtol=0,
    )
    assert expected.masked_select(mask).count_nonzero() == 0


def test_projection():
    x = t.zeros(2, 3, 337, requires_grad=True, dtype=t.float64)
    obs = x[:, 1, -1]
    a = x[:, 0, -185]
    y = obs + a
    parts = {k: 0.0 * obs for k in PATHS}
    parts.update(direct=3 * obs, query=-2 * obs, update=a)
    j, mismatch = decompose(y, x, parts)
    assert mismatch == 0.0
    km = t.tensor([[125, 32, 60], [175, 44, 70]])
    d = response(j, km)
    assert check_summary(d) == 0
    np.testing.assert_array_equal(
        d[:, :, 0], np.tile([1.5, 0, -1, 0, 0, 0, 0.5, -1, 0.5, 1], (2, 1))
    )
    np.testing.assert_array_equal(d[:, -1, 5], [32, 44])
    np.testing.assert_array_equal(d[:, -1, 6], [125, 175])
    np.testing.assert_array_equal(d[:, -1, 7:11], np.full((2, 4), 0.5))
    assert not np.isfinite(d[:, 1, 5]).any()
    assert np.all(d[:, 2, 4] == 1)


if __name__ == "__main__":
    test_route()
    test_projection()
    print("Softmax derivatives and signed projection verified")
