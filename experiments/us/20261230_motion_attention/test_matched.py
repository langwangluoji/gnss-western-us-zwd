import importlib.util
import numpy as np
import pandas as pd
from scipy.linalg import cholesky

from matched_field import joint, gaussian, gaussian_training
from matched_score import compare
from matched_evaluate import performance
from world import HERE, training_cases, layout, draw, MEAN
from split_reference import indices, rotate

# The historical field package has an unrelated persistence.py.
spec = importlib.util.spec_from_file_location(
    "lag_persistence", HERE / "persistence.py"
)
persistence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(persistence)
pair_evidence = persistence.pair_evidence


def test_common_innovations_and_full_covariance():
    for name in ("line", "open"):
        g = layout(114, name, "spread")
        seed = [75215, 114]
        a = draw(g, seed, 8)
        z = gaussian(g, seed, 8)
        rng = np.random.default_rng(seed)
        rng.choice([-1, 1])
        rng.integers(410000, 430000, 4, dtype=np.int64)
        raw = rng.standard_normal((8, 264))
        gauss = (joint(g, -1) + joint(g, 1)) * 0.5
        obs = raw @ cholesky(gauss, lower=True).T
        np.testing.assert_allclose(
            obs[:, 208:], z.target.reshape(8, 56) - MEAN, atol=1e-8
        )
        np.testing.assert_array_equal(
            (obs[:, :208].reshape(8, 16, 13) + MEAN).astype("f4")[:, g.mask],
            z.obs[:, g.mask],
        )
        np.testing.assert_array_equal(a.issue, z.issue)
        if name == "line":
            np.testing.assert_array_equal(a.obs, z.obs)
            assert np.linalg.norm(a.target - z.target) > 1
        else:
            assert np.linalg.norm(a.obs[:, g.mask] - z.obs[:, g.mask]) > 1


def test_training_streams():
    g, m = next(training_cases(17))
    h, z = next(gaussian_training(17))
    np.testing.assert_array_equal(g.xy, h.xy)
    np.testing.assert_array_equal(g.mask, h.mask)
    np.testing.assert_array_equal(m.issue, z.issue)
    assert len(m.obs) == len(z.obs)


def test_algebra_and_bootstrap():
    rng = np.random.default_rng(52376)
    x = rng.normal(size=(8, 4, 6, 7))
    r = {"Gpost": x, "Glinear": x, "Gtruth": x + 2}
    out = performance(x + 3, r, "G", lambda y: y, 0)
    np.testing.assert_allclose(out["actual"], 1.0)
    np.testing.assert_allclose(out["departure"], 9.0)
    assert not out["twice_alignment"].any()
    rows = []
    for k in range(24):
        for b in ("attention", "111"):
            for z in (17, 42):
                for f in ("M", "G"):
                    for arm in ("signed", "unsigned"):
                        delta = -2 if arm == "signed" and f == "M" else 0
                        rows.append(
                            dict(
                                backbone=b,
                                seed=z,
                                template=k,
                                arm=arm,
                                fit=f,
                                excess=8 + delta + rng.normal(0, 0.2),
                            )
                        )
    result = compare(pd.DataFrame(rows))
    assert result.loc[result.law.isin(["M", "M-G"]), "supported"].all()


def test_reference_groups_and_time_reversal():
    rng = np.random.default_rng(913)
    groups = np.repeat(np.arange(50), 2)
    xy = rng.normal(size=(100, 2)) * 100
    q = rng.normal(size=(10, 2)) * 100
    x = rng.normal(size=(100, 26))
    x[::2, -1] = np.nan
    chosen = indices(x[:, -13:], xy, groups, q)
    assert (chosen % 2 == 1).all()
    assert all(len(np.unique(groups[i])) == 32 for i in chosen)
    a = pair_evidence(x[chosen], xy[chosen])
    b = pair_evidence(x[chosen][..., ::-1].copy(), xy[chosen])
    np.testing.assert_allclose(a, -b[::-1], atol=1e-11)
    months = np.repeat([1, 2], 6)
    p = rotate(months)
    assert (months[p] == months).all() and (p != np.arange(len(p))).all()
