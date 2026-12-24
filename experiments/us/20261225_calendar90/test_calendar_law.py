"""Reference-only tests for the point and probability branches."""

import numpy as np
import pytest

import regional_law as law
from issue_set import METHODS
from annual_surface import CALENDARS
from reference_update import BLOCKS
from test_annual_surface import fixture
from compare import windows
from casework import prepare


def test_law_weights_avoid_larger_sites_and_years(monkeypatch):
    calls = []

    def history(reg, y):
        calls.append(y)
        assert y < 2017
        n = y - 2012
        ids = np.repeat([0, 1], [3, n])
        z = np.tile((ids + y)[:, None], (1, len(law.WINDOWS)))
        return dict(ids=ids, group=ids, z=z)

    monkeypatch.setattr(law, "stored", history)
    m = law.sample(["france"], 2017)
    assert len(calls) == 4 and max(calls) == 2016
    assert m["years"] == 4 and m["sites"] == 2
    assert np.isclose(m["w"] @ m["z"][:, 0], 2015.0)
    assert np.all(np.diff(law.grid(m), axis=1) >= 0.0)
    b, ok = law.mix(m, law.sample(["france"], 2017, 1))
    assert not ok and b is m
    u, ok = law.mix(m, {**m, "sites": 8})
    assert ok and np.isclose(u["w"].sum(), 1.0) and len(u["z"]) == 2 * len(m["z"])


def test_complete_mask_and_labels():
    a = np.ones((365, 6))
    a[200, 0] = np.nan
    a[:260, 1] = np.nan
    f = law.complete(a)
    assert (
        f.shape == (275, 6)
        and f[:, 0].sum() == 185
        and f[:, 1].sum() == 0
        and f[:, 2:].all()
    )
    assert law.classify([70, 75, 76, 77], [149, 151, 150, 200]).tolist() == [0, 1, 2, 3]
    assert {"D1", "D30", "D90", "D1-30", "D1-90", "D31-90"} <= set(law.WINDOWS)


def test_prior_weights_with_synthetic_prefix():
    torch = pytest.importorskip("torch")
    from make_issues import Engine
    from neural import NET
    from fit_responses import path

    if (
        not (NET / "gru_48_17_10000.pt").is_file()
        or not path("pooled", 2016, "location", 17).is_file()
    ):
        pytest.skip("Only used where the previous three-seed archive is available")
    torch.set_num_threads(2)
    n = len(CALENDARS)
    params = dict(
        calendar=[1.0 / n] * n,
        response={
            k: np.full((3, 6 if k in ("fixed", "adaptive") else 3), 0.017).tolist()
            for k in BLOCKS
        },
    )
    m = Engine(params=params)
    net = fixture()
    f = prepare(net)
    full = {k: windows(p) if p.ndim == 2 else p for k, p in m.paths(net, f)}
    assert sorted(full) == sorted(METHODS)
    z, h, r, q, o, b = net
    i = 17
    ids = [0, 5, 12, 18]
    net2 = (
        z[: o[i] + 1],
        h[: o[i] + 1],
        r,
        q.iloc[ids].reset_index(drop=True),
        o[i : i + 1],
        b,
    )
    f2 = prepare(net2)
    single = {k: windows(p) if p.ndim == 2 else p for k, p in m.paths(net2, f2)}
    err = {k: float(np.abs(full[k][i, ids] - single[k][0]).max()) for k in METHODS}
    assert max(err.values()) < 0.005
