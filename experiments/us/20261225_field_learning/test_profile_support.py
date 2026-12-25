import numpy as np
import pytest

from domain import utc
from profile_support import combine, measures, site_matrix
from vertical_score import ByStation, METHODS


def test_paired_resampling_with_small_station_counts():
    rng = np.random.default_rng(28)
    h = utc("2022-01-01") + np.arange(365) * 24
    ids = rng.integers(1, 7, len(h))
    ids[1] = 0
    e = rng.normal(size=(2, len(h)))
    engine = ByStation(h, ids, 2022, draws=230)
    v = site_matrix(engine, e)
    assert np.isnan(v[:, 0]).sum() > 0
    for i in range(0, len(v), 5):
        for j in range(7):
            idx = np.flatnonzero(ids == j)
            sub = np.repeat(idx, engine.weights[i, idx // 14].astype(int))
            if not len(sub):
                assert np.isnan(v[i, j])
            else:
                np.testing.assert_allclose(
                    v[i, j], np.sqrt((e[:, sub] ** 2).mean(1)).mean()
                )
    w = rng.multinomial(7, np.ones(7) / 7, size=len(v))
    w[0] = 1
    val = combine(v, w)
    for i in range(len(v)):
        raw = np.repeat(v[i], w[i])
        np.testing.assert_allclose(val[i], np.nanmean(raw))
    t = {key: v.copy() + 0.01 * j for j, key in enumerate(METHODS)}
    table = measures(t, w).set_index("name")
    np.testing.assert_allclose(table.loc["111-kriging", "estimate"], 0.01)
    np.testing.assert_allclose(table.loc["column_adaptive-column_fixed", "lo"], 0.01)
    t["111"][0, 3] = np.nan
    with pytest.raises(ValueError):
        measures(t, w)
