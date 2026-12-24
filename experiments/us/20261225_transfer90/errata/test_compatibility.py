"""Integration outputs must retain their meaning in the post-release collector."""

import pandas as pd
import numpy as np
import pytest
from types import SimpleNamespace
import compatibility as a


def test_joined_levels_remain_local():
    z = pd.DataFrame(
        dict(
            status=["pass", "height"],
            levels_x=[75, 54],
            levels_y=[8, np.nan],
            comparable=[5, np.nan],
        )
    )
    q = a.columns_local(z)
    assert q.levels.iloc[0] == 8 and q.igra_levels.iloc[0] == 75
    assert list(z.columns) == ["status", "levels_x", "levels_y", "comparable"]
    with pytest.raises(AssertionError):
        a.columns_local(z.assign(levels_y=1))


def test_empty_panels_never_count_as_successes(monkeypatch):
    c = SimpleNamespace(soundings=True, year=2017, key="japan_sonde")
    p = SimpleNamespace(
        keep=lambda mode="standard": np.zeros((2, 3, 4), bool),
        year_days=365,
        n=275,
        names=["a", "b", "c"],
        nobs=np.array([3, 0, 2]),
    )
    monkeypatch.setattr(a.transfer_scores, "TestPanel", lambda *_: p)
    tables, counts = a.empty(c)
    assert all(q.empty for q in tables) and len(counts) == 10
    assert all(
        j["observations"] == 5 and j["sites_d31_90"] == 0 and j["eligible"] == 0
        for j in counts
    )
    p.keep = lambda mode="standard": np.ones((2, 3, 4), bool)
    with pytest.raises(AssertionError):
        a.empty(c)
