"""Run these synthetic checks from the project root."""

from types import SimpleNamespace

import numpy as np
import pytest

from horizon import (
    SPAN,
    band_values,
    moments,
    remove_site_means,
    truncate,
    window_support,
)


def test_cutoff_and_windows():
    split = np.arange(1, 91, dtype=float)
    season = np.full(90, 100.0)
    mask = np.ones(90, dtype=bool)
    mask[0] = False
    k3 = truncate(split, season, 3)
    k7 = truncate(split, season, 7)
    assert np.all(k3[:3] == split[:3]) and np.all(k3[3:] == 100)
    assert np.all(k7[:7] == split[:7]) and np.all(k7[7:] == 100)
    assert np.array_equal(truncate(split, season, 0), season)
    assert np.array_equal(truncate(split, season, 90), split)
    with pytest.raises(ValueError):
        truncate(split, season, 91)
    a = dict(zip(SPAN, band_values(k3, mask)))
    b = dict(zip(SPAN, band_values(k7, mask)))
    assert a["D4-7"] == 100 and b["D4-7"] == 5.5
    assert a["D8-37"] == b["D8-37"] == 100
    assert a["D1-30"] == (2 + 3 + 27 * 100) / 29
    assert b["D1-30"] == (sum(range(2, 8)) + 23 * 100) / 29


@pytest.mark.parametrize("sonde,issues,days", [(True, 10, 60), (False, 30, 180)])
def test_endpoint_thresholds(sonde, issues, days):
    valid = np.ones((issues, 3, 90), dtype=bool)
    valid[:, 0, 7:13] = False
    valid[:, 1, 7:14] = False
    valid[0, 0, 3] = False
    p = SimpleNamespace(
        case=SimpleNamespace(soundings=sonde),
        valid=valid,
        nobs=np.array([days, days, days - 1]),
    )
    keep = window_support(p)
    # At 80 percent D8-37 is eligible. Losing one of four days at a
    # single issue brings D4-7 below the issue-count cutoff for site 0.
    assert keep[:, :, list(SPAN).index("D8-37")].all(0).tolist() == [True, False, False]
    assert keep[:, :, list(SPAN).index("D4-7")].all(0).tolist() == [False, True, False]


def test_projection_on_changing_network():
    valid = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=bool)
    g = np.array([1, 1, 2, 2])
    a = np.arange(36).reshape(4, 3, 3).astype(float)
    a = np.where(valid[..., None], a, 0)
    centered = remove_site_means(a, valid, g)
    for k in np.unique(g):
        np.testing.assert_allclose(centered[g == k].sum(0), 0)
    assert not centered[~valid].any()
    parts = moments(*np.moveaxis(centered, -1, 0), valid)
    net = np.vstack(
        [
            np.repeat(b[ok].mean(0, keepdims=True), ok.sum(), 0)
            for b, ok in zip(centered, valid)
        ]
    )
    z = centered[valid]
    np.testing.assert_allclose(parts["all"], z.T @ z / len(z))
    np.testing.assert_allclose(parts["network"], net.T @ net / len(z))
    np.testing.assert_allclose(parts["contrast"], (z - net).T @ (z - net) / len(z))
