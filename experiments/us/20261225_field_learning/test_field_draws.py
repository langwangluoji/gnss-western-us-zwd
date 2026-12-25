"""Basis-vector propagation gives exact covariances including unequal-time pairs."""

import numpy as np
from field_draws import sample
from innovations import trajectory
from field_law import dense
from coherence import adjust


def test_draw_covariances():
    rng = np.random.default_rng(1207)
    n, h, k = 9, 7, 16
    f = rng.uniform(-0.2, 0.2, (n, h, k))
    r = rng.uniform(0.12, 0.91, (n, h))
    b = np.linspace(0.45, 0.92, h)
    p = rng.uniform(0.1, 0.97, (n, h))
    S = b[:, None, None] * np.exp(
        -np.abs(np.subtract.outer(np.arange(n), np.arange(n))) / 6
    ) + (1 - b)[:, None, None] * np.eye(n)
    z = np.eye(n * h + k)
    samples = sample(f, r, S, p, b, z[: n * h].reshape(h, n, -1), z[n * h :])
    L = np.linalg.cholesky(trajectory(f, r))
    local = np.linalg.cholesky(trajectory(f, r, local=True))
    expected = dict(
        neural=dense(local, features=f),
        independent=dense(L),
        field_ml=dense(L, S),
        combined=dense(L, adjust(S, p.T, b)),
    )
    for name, values in samples.items():
        a = values.reshape(n * h, -1)
        np.testing.assert_allclose(a @ a.T, expected[name], atol=1.0e-12, rtol=1.0e-12)
    assert np.allclose(np.diag(expected["combined"]), 1.0)
