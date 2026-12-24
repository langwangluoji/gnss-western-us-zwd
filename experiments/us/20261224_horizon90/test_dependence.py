"""Numerical checks of trajectory scoring against direct sums."""

import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist
from dependence import LAGS, template
from validate_dependence import ensemble_scores, measure, EPS, averaged


def test_finite_measure_scores():
    rng = np.random.default_rng(26)
    x = np.maximum(0, rng.normal(8, 30, (3, 199, 90)))
    y = np.maximum(0, rng.normal(8, 30, (3, 90)))
    v = ensemble_scores(torch.from_numpy(x), torch.from_numpy(y)).numpy()
    for i, (a, b) in enumerate(zip(x, y)):
        d = cdist(a, a)
        s = (np.linalg.norm(a - b, axis=1).mean() - d.mean() / 2) / np.sqrt(90)
        z = np.mean(
            [
                np.mean(
                    (
                        np.sqrt(abs(a[:, lag:] - a[:, :-lag])).mean(0)
                        - np.sqrt(abs(b[lag:] - b[:-lag]))
                    )
                    ** 2
                )
                for lag in LAGS
            ]
        )
        u, t = a[:, 30:].mean(1), b[30:].mean()
        reference = abs(u - t).mean() - np.abs(np.subtract.outer(u, u)).mean() / 2
        np.testing.assert_allclose(
            v[i, [0, 1, EPS.index("D31-90_crps")]], [s, z, reference], rtol=1e-10
        )
    w = x[:, :1].repeat(199, axis=1)
    score = ensemble_scores(torch.from_numpy(w), torch.from_numpy(y)).numpy()
    np.testing.assert_allclose(
        score[:, 0], np.sqrt(((w[:, 0] - y) ** 2).mean(1)), atol=1.0e-6
    )


def test_joint_score_and_mask():
    rng = np.random.default_rng(128)
    mu, s, y = [rng.random((9, 90)) * 48 for _ in range(3)]
    q = np.sort(rng.standard_normal((90, 199)), axis=1)
    index = template(rng.standard_normal((800, 90)), [132])
    a = measure(mu, s, y, index, {"q": q}, batch=7)
    b = measure(mu, s, y, index, {"q": q}, batch=4)
    mask = np.array([[0, 1, 1], [0, 1, 0], [1, 1, 1], [1, 1, 1]], bool)
    for k, score in a.items():
        np.testing.assert_allclose(score, b[k], atol=4.0e-4)
        jj = np.nonzero(mask)[1]
        allmean = np.mean([score[jj == j].mean(0) for j in range(3)], axis=0)
        np.testing.assert_allclose(averaged(score, mask), allmean, atol=1.0e-10)
    if not torch.cuda.is_available():
        pytest.skip("No CUDA device for the paired comparison")
    v = measure(mu, s, y, index, {"q": q}, device="cuda", batch=6)
    for k in v:
        np.testing.assert_allclose(v[k], a[k], atol=0.0005, rtol=1e-5)
