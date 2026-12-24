from types import SimpleNamespace
import numpy as np
import pandas as pd
import sparse


def test_exact_delta():
    assert sparse.checked()


def test_partial_panel(monkeypatch):
    c = SimpleNamespace(
        soundings=True, year=2023, key="demo", path=SimpleNamespace(name="demo")
    )
    p = SimpleNamespace(
        keep=lambda mode="standard": np.full((2, 3, 14), mode == "any"),
        year_days=365,
        n=275,
        names=["a", "b", "c"],
        nobs=np.array([3, 0, 2]),
    )
    monkeypatch.setattr(sparse, "TestPanel", lambda *_: p)
    z = pd.DataFrame([dict(metric=1.0)])
    monkeypatch.setattr(sparse, "tabulate", lambda *args: ([z], [], []))
    (a, b, w), counts = sparse.process(c)
    pd.testing.assert_frame_equal(a, z)
    assert b.empty and w.empty
    assert len(counts) == len(sparse.SAMPLES)
    assert counts[0]["observations"] == 5
    assert counts[0]["eligible"] == 0
