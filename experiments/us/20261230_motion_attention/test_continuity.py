import numpy as np
import torch
from continuity import fixture, check_support


def test_membership_exchange():
    for k in (16, 64):
        for j in range(12):
            x, g, q, active, issue = fixture(k, j)
            assert x.shape == (2, 96, 337) and x.isfinite().all() and active.all()
            assert (
                torch.equal(x[0, :2], x[1, :2].flip(0))
                and (issue == 415000 + 24 * j).all()
            )
            check_support(g, q, k)


def test_truncated_normalized_read():
    # Continuous input Y(x)=80+10x on stations -1,0,1 with k=2.
    sites = np.arange(-1.0, 2.0)
    signal = 80.0 + 10.0 * sites

    def score(q, taper):
        d = np.abs(sites - q)
        idx = d.argsort()[:2]
        w = np.exp(-d[idx])
        if taper:
            w *= np.maximum(1 - d[idx] / np.max(d), 0) ** 2
        return w @ signal[idx] / w.sum()

    def jump(q, taper):
        return score(q, taper) - score(-q, taper)

    np.testing.assert_allclose(jump(1.0e-8, False), 20 / (1 + np.e), atol=1e-6)
    assert abs(jump(1.0e-5, True)) < abs(jump(1.0e-3, True)) * 0.001
    assert score(0, True) == 80
