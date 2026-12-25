import numpy as np
import pytest

import error_weight as op
import error_weight_score as scoring
import projection_scores as previous


def test_pair_loss_cartesian_gradient_and_mask_normalisation():
    # Duplicated locations, zero degree, disconnected graph and missing labels.
    g = np.zeros((6, 8), dtype="f4")
    g[:, 0] = [0, 0, 0.05, 0.38, 0.50, 0.85]
    w = op.weights(g)
    assert w[0, 1] == 0 and w[0, 2] == 0.5
    rng = np.random.default_rng(3002)
    x = rng.normal(size=(7, len(g)))
    valid = rng.random(x.shape) > 0.31
    valid[0] = False
    valid[-1] = valid[-2]
    K = op.curvature(w, valid)
    assert np.allclose(K.sum(-1), valid)
    err = x.copy()
    err[~valid] = np.nan
    point, inc = op.direct(w, err, valid)
    assert np.einsum("ki,kij,kj", x, K, x) / valid.sum() == pytest.approx(
        point + 0.25 * inc
    )
    u = rng.normal(size=x.shape)

    def func(p):
        a, b = op.direct(w, p, valid)
        return a + 0.25 * b

    grad = 2 * np.einsum("kij,kj->ki", K, x) / valid.sum()
    assert (func(x + 1e-4 * u) - func(x - 1e-4 * u)) / 2e-4 == pytest.approx(
        (grad * u).sum(), abs=1e-10
    )
    d = op.draw(w[None], valid[None])
    assert d["distinct"] < 7 and d["n"] == valid.sum()
    spec = np.linalg.eigvalsh(K).ravel()
    np.testing.assert_allclose(d["spectrum"], spec[spec > 0.5], atol=1e-12)
    np.testing.assert_allclose(K.diagonal(axis1=-2, axis2=-1)[valid], d["diagonal"])
    assert np.mean(d["spectrum"]) == pytest.approx(1.5)


def test_empty_floor_and_multiple_components():
    w = np.zeros((5, 5))
    w[3, 4] = w[4, 3] = 0.1
    good = np.zeros((2, 7, 5), dtype=bool)
    good[1, 2] = True
    d = op.draw(np.stack([w, w]), good)
    np.testing.assert_allclose(d["mass"], [0, 0.2])
    np.testing.assert_allclose(d["trace"], [0, 5.5])
    np.testing.assert_allclose(d["spectrum"], [1] * 4 + [1.5])
    assert (op.bins(d["spectrum"]) == [0, 0, 0, 0, 1]).all()
    assert np.array_equal(op.bins([1, 1.4, 1.5, 1.5001, 2, 2.2]), [0, 1, 1, 2, 2, 3])
    with pytest.raises(ValueError):
        op.bins([0.9])


def test_equal_lead_expansion_and_graph_permutation():
    rng = np.random.default_rng(1773)
    g = rng.normal(size=(25, 8)) * 0.1
    w = op.weights(g)
    err = rng.normal(size=(25, 4, 2, 7))
    d, s, _ = scoring.decompose(err, w, *scoring.basis(w))
    assert d.shape == (4, 2, 3, 3, 5)
    assert s[0].sum() == pytest.approx(2)
    assert s[1].sum() == pytest.approx(3)
    for m in range(4):
        for j in range(2):
            r = err[:, m, j].T
            a, b = op.direct(w, r, np.ones_like(r, bool))
            np.testing.assert_allclose(d[m, j, 2, :, -1], [a, 0.25 * b, a + 0.25 * b])
    p = rng.permutation(len(g))
    other = op.weights(g[p])
    r, _, _ = scoring.decompose(err[p], other, *scoring.basis(other))
    np.testing.assert_allclose(d, r, atol=2e-12)


def test_mask_matched_decomposition_on_existing_projection():
    rng = np.random.default_rng(8232)
    g = rng.normal(size=(30, 8)) * 0.25
    t = 23 * 24 * np.arange(35)
    y = rng.uniform(2, 150, (len(t), len(g), 7))
    valid = rng.random(y.shape) > 0.03
    valid[:, 2] = False
    valid[2:4] = False
    y[~valid] = np.nan
    p = rng.uniform(3, 147, (4, 2, *y.shape))
    basic = {"111": p[0]}
    members = {
        (tag, seed, "new"): v[..., [0, 6]]
        for tag, data in basic.items()
        for seed, v in enumerate(data)
    }
    known = previous.evaluate(t, g, y, members, minimum=3)
    exp = previous.compact(t, g, known, draws=100)[0]["loss"]
    bundle = scoring.measure(g, y, p, minimum=3)
    res, detail, info = scoring.compact(t, g, bundle, draws=100)
    assert info["n"] == 33 and info["n"] == info["projection_n"]
    assert info["draws"] == 100 and len(detail) == 90
    assert scoring.compare(res, exp) < 1e-8
    allc = res.query("term=='combined' and mode=='all' and lead=='0'").set_index("name")
    assert allc.loc["remove_with_composite", "estimate"] == pytest.approx(
        allc.loc["no_increment", "estimate"] - allc.loc["111", "estimate"]
    )
    with pytest.raises(ValueError):
        scoring.measure(g, y, p, minimum=200)
