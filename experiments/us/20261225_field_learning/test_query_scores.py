import numpy as np
from query_scores import terms, zero_rmse
from resampling import Macro, Blocks


def test_row_and_column_effects():
    a = terms(dict(original=1.0, no_cross=4.0, no_feedback=8.0, separate=10.0))
    assert a["interaction"] == -1.0
    assert a["cross_deletion"] == 2.5 and a["feedback_deletion"] == 6.5


def test_station_error_resampling():
    rng = np.random.default_rng(9182)
    n = 325
    t = np.arange(n) * 12
    loc = rng.normal(size=(13, 8))
    x = rng.normal(size=(n, len(loc), 7))
    x[:225, 0] = np.nan
    x[::4, 5] = np.nan
    blocks = Blocks(t, loc, draws=255)
    ref = Macro(blocks, np.isfinite(x), 120)
    partial = Macro(blocks, np.isfinite(x)[..., :1], 120)
    np.testing.assert_allclose(
        zero_rmse(partial, x[..., 0]), ref.evaluate(x)[:, :, 0, 0], atol=1e-12
    )
