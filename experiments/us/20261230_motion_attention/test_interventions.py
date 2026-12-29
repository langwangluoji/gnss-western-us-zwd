"""CPU-only regression checks for the frozen, observed-case decomposition."""

import numpy as np
import pytest
from real_diagnostics import intervene, decompose, macro


def test_useful_component():
    # A perfect prediction uses odd, deletion should cost its energy.
    p = np.tile([1.0, 2.0, -3.0], (4, 1))
    q = p * 0.25
    e = np.zeros_like(p)
    e[0, 0] = np.nan
    group = np.sign(p)
    group[:, 2] = 0
    group[1:, 0] = -1
    rows = list(intervene(e, p, q, group))
    assert len(rows) == 16 and rows[0]["n"] == 11
    for a, b, even, both in np.reshape(rows, (4, 4)):
        assert a["mse_delta_mm2"] == pytest.approx(a["odd_energy_mm2"])
        assert b["mse_delta_mm2"] == pytest.approx(4 * a["mse_delta_mm2"])
        assert even["after"] == pytest.approx(0.25 * a["after"])
        assert both["after"] == pytest.approx(1.25 * a["after"])
    assert macro(np.array([[np.nan, 3.0, 0.0], [np.nan, 3.0, 4.0]])) == pytest.approx(
        (2, (3 + np.sqrt(8)) / 2)
    )


def test_changing_backbone():
    rng = np.random.default_rng(123)
    group = np.tile([-1, 0, 1], (50, 1))
    u = rng.normal(size=(3, 50, 3))
    s = rng.normal(size=(3, 50, 3))
    u[0, 1, 2] = s[0, 1, 2] = np.nan
    rows = list(decompose(u, s, group))
    assert {a["group"]: a["n"] for a in rows} == {
        "all": 149,
        "agree": 49,
        "intermediate": 50,
        "oppose": 50,
    }
    inverse = list(decompose(s, u, group))
    for a, b in zip(rows, inverse):
        for metric in ("mse_delta_mm2", "odd", "even", "rest"):
            assert a[metric] == pytest.approx(-b[metric])
    s[0, 1, 2] = 1
    with pytest.raises(AssertionError):
        list(decompose(u, s, group))
