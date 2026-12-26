"""Small, synthetic tests of paired station estimates and family scopes."""

import numpy as np
from review_ml import Blocks, StationScore, check_panel, contrast_table
from resampling import Macro


def example():
    rng = np.random.default_rng(300)
    ts = 430000 + np.arange(10) * 24 * 7
    q = np.array([[0.1, 0.1], [0.12, 0.13], [0.52, 0.53], [0.5, -0.7]])
    error = rng.normal(size=(len(ts), len(q), 7))
    error[:7, 1] = np.nan
    error[1::2, 0, 1:3] = np.nan
    error[:, 3, 0] = np.nan
    return Blocks(ts, q, draws=40), error


def test_paired_station_macro():
    block, e = example()
    valid = np.isfinite(e)
    scorer = StationScore(block, valid)
    full = scorer.score(e)
    reference = Macro(block, valid, 1).evaluate(e)[:, :, 0]
    np.testing.assert_allclose(full, reference, rtol=1e-12)
    np.testing.assert_allclose(full[..., 0:1], scorer.score(e[..., 0]))
    np.testing.assert_allclose(full[..., -1], full[..., 1:7].mean(-1))
    for r in (0, 2, 7):
        times = np.repeat(np.arange(len(e)), block.B[r, block.t].astype(int))
        for mode in (0, 1):
            weights = block.station[r] if mode == 0 else np.ones(e.shape[1])
            station = []
            for j, w in enumerate(weights):
                keep = valid[times, j, 0]
                if keep.any():
                    station += [np.sqrt(np.mean(e[times[keep], j, 0] ** 2))] * int(w)
            if station:
                np.testing.assert_allclose(full[r, mode, 0], np.mean(station))


def test_common_support():
    block, e = example()
    scorer = StationScore(block, np.isfinite(e))
    changed = e.copy()
    changed[0, 0, 0] = np.nan
    with np.testing.assert_raises(ValueError):
        scorer.score(changed)
    with np.testing.assert_raises(ValueError):
        check_panel(e, changed)
    with np.testing.assert_raises(ValueError):
        check_panel(e, np.zeros(e.shape[:2]))


def test_contrasts_are_differences_of_scores():
    rng = np.random.default_rng(3)
    full = rng.uniform(1, 2, size=(41, 2, 8))
    panel = {"111": full, "cnn": full * 2, "ig": full[..., :1] * 3}
    data = contrast_table(panel)
    assert data.shape[0] == 2 * (8 + 1)
    assert data.loc[data.endpoint == "now", "family_size"].eq(2).all()
    assert data.loc[data.endpoint != "now", "family_size"].eq(1).all()
    assert set(data.loc[data.name.eq("111-ig"), "endpoint"]) == {"now"}
    assert data.valid_draws.eq(40).all()
    assert data.estimate.lt(0).all()
    x = data.query("sampling == 'two_way' and endpoint == 'now'").set_index("name")
    np.testing.assert_allclose(x.loc["111-ig", "estimate"], -2 * full[0, 0, 0])
    assert x.critical.nunique() == 1
