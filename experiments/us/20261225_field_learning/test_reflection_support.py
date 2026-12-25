"""Checks on a common reporting screen and exact nested support."""

import numpy as np
from resampling import Blocks, Macro
from reflection_support import Matched, acceptable, analyse


def test_screen():
    x = np.array([[0, 700], [5, 250], [600, 100], [10, np.nan]], float)
    ref = np.array([[0, 700], [2, 210], [700, 100], [9, 720]], float)
    # Reflection is unphysical on two rows. The missing slot is never used.
    np.testing.assert_array_equal(acceptable(x, ref), [True, False, False, True])


def test_restriction_does_not_move_dates():
    rng = np.random.default_rng(917)
    n, t = 55, 87
    b = Blocks(np.arange(t) * 24, rng.normal(size=(n, 8)), days=7, draws=100)
    truth = rng.normal(size=(t, n, 7))
    truth[rng.random(truth.shape) < 0.08] = np.nan
    truth[:, 0] = np.nan
    truth[:70, 3] = np.nan
    use = np.arange(t) % 3 != 2
    common = np.isfinite(truth[use]).sum(0) >= 20
    pred = rng.normal(size=truth.shape)
    for keep in (np.ones(t, bool), use):
        filtered = np.where(keep[:, None, None], truth, np.nan)
        ref = Macro(b, np.isfinite(filtered), 20, common)
        out = ref.evaluate(pred - filtered)
        for k in (0, 6):
            alternate = Matched(b, truth[..., k], common[:, k], keep)
            np.testing.assert_allclose(
                alternate.score(pred[..., k]), out[:, 0, 0, k], atol=1e-12
            )

    def fake(layout, seed):
        noise = rng.normal(size=truth.shape)
        return (
            {
                k: x * noise
                for k, x in zip(
                    ("prior", "current", "field", "odd", "centred"),
                    (0, 0.1, 0.2, 0.3, 0.4),
                )
            },
            None,
            None,
        )

    count, table = analyse(b, truth, use, np.ones((n, 7), bool), fake, 20)
    assert len(table) == 112 and table.estimate.notna().all()
    assert count.stations.nunique() == 1 and count.stations.iloc[0] == n - 2
    assert count.issues.min() == use.sum()
