import numpy as np
from conditional_replay import parameters, redraw
from innovation_score import components
from world import layout, draw


def test_conditional_schur():
    w, c = parameters(np.array([[2.0, 1.0], [1.0, 3.0]]), [0], [1])
    np.testing.assert_allclose(w, [[0.5]])
    np.testing.assert_allclose(c * c, [[2.5]])


def test_conditioned_replica():
    g = layout(201, "open", "block")
    other = layout(201, "open", "spread")
    x = draw(g, [44], 16).obs
    joint = np.where(other.mask, x, np.nan)
    z, _, _ = redraw(201, "open", joint)
    common = g.mask & other.mask
    np.testing.assert_array_equal(z[0, :, common], z[1, :, common])
    np.testing.assert_array_equal(z[0][:, common], x[:, common])
    assert not np.array_equal(z[0][:, g.mask & ~other.mask], x[:, g.mask & ~other.mask])


def test_exclusive_signal():
    rng = np.random.default_rng(845)
    m1, m2, b = rng.normal(size=(3, 9, 128, 8))
    ideal = components(m1, m2, m1, m2, b)
    np.testing.assert_allclose(ideal["information"], ideal["useful"])
    assert (ideal["missed"] == 0).all() and (ideal["common"] == 0).all()
    blank = components(b, b, m1, m2, b)
    assert (blank["response"] == 0).all() and (blank["useful"] == 0).all()
    bad = components(-m1, -m2, m1, m2, b)
    np.testing.assert_allclose(bad["useful"], -3 * bad["information"])
