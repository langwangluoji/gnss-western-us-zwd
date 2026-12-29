"""Sanity checks of the analytic read constraints, on CPU."""

import numpy as np
from ambiguity import cue_corr
from capacity import cartesian, hermite
from axis_labels import comparison


def test_integration_and_forbidden_checkerboard():
    for axis in (0, 1):
        rhos = [cue_corr(axis, s) for s in (1, -1)]
        x = hermite(*rhos, 128)
        y = cartesian(*rhos, 190)
        np.testing.assert_allclose(list(x.values()), list(y.values()), atol=2e-6)
        np.testing.assert_allclose(x["full"] + x["parity"], x["magnitude"], atol=2.0e-6)
        assert (x["parity"] > 0) == (axis == 0)


def test_local_softmax_parity_bound():
    # At fixed |x| and |y| each token can contribute arbitrary local logits and values.
    rng = np.random.default_rng(5392)
    n = 4096
    u, v, w, z = rng.normal(size=(4, n, 2))
    p, q = np.exp(u), np.exp(v)
    a = (p * w)[:, :, None] + (q * z)[:, None, :]
    normal = p[:, :, None] + q[:, None, :]
    for sign in (1, -1):
        f = np.tanh(sign * a / normal)
        same = f[:, [0, 1], [0, 1]]
        opposite = f[:, [0, 1], [1, 0]]
        assert (same.max(-1) >= opposite.min(-1)).all()
        assert (opposite.max(-1) >= same.min(-1)).all()
        plus, minus = rng.normal(size=(2, n, 1))
        prob = rng.uniform(size=(n, 1))
        loss = (prob * (same - plus) ** 2 + (1 - prob) * (opposite - minus) ** 2).mean(
            -1
        )
        bound = 0.5 * prob * (1 - prob) * (plus - minus) ** 2
        assert (loss + 1e-12 >= bound[:, 0]).all()


def test_axis_label_identity():
    rng = np.random.default_rng(52)
    u, p, s, q = rng.normal(size=(4, 101))
    base = comparison(u, p, s, q)
    rev = comparison(u - 2 * p, -p, s, q)
    np.testing.assert_allclose(rev["unsigned"], base["U_swapped"])
    for k in ("signed", "U0", "S0", "label_average", "adjusted"):
        np.testing.assert_allclose(base[k], rev[k])
