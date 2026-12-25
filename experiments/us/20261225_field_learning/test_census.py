"""Independent check of the batched exclusion used by the draw census."""

import numpy as np
from training_census import apply


def test_reference_cut():
    rng = np.random.default_rng(73)
    c = rng.uniform(size=(118, 65)) < 0.6
    q = rng.integers(0, 126, size=(118, 4))
    j = rng.integers(0, 4, len(q))
    hole = rng.uniform(size=len(q)) < 0.6
    xy = rng.uniform(-0.22, 0.22, size=(126, 2)).astype("f4")
    # An entirely covered network must be retained.
    c[0] = False
    c[0, 1] = True
    hole[0] = True
    q[0] = 1
    want = c.copy()
    for i in range(len(q)):
        if hole[i]:
            source = np.flatnonzero(c[i])
            r = np.linalg.norm(xy[source] - xy[q[i, j[i]]], axis=1)
            if (r >= 0.1).any():
                want[i, source[r < 0.1]] = False
    np.testing.assert_array_equal(want, apply(c, q, j, hole, xy))
