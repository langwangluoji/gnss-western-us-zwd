"""Archived pre-2017 reference observations, real frozen weights, and synthetic remote fields."""

import numpy as np
from pacific_frame import timeidx
from pacific_inputs import stations, regional
from pacific_issue import Engine, prepare, parameters, paths, METHODS, windows, RULES


def test_cross_year_archive():
    import torch

    torch.set_num_threads(2)
    end = timeidx("2017-01-01")
    cut = timeidx("2016-01-01")
    o = np.arange(end - 9, end)
    r, z, h = regional("west", end)
    q = stations("west", "target").iloc[:6].copy()
    g = stations("remote", "reference")
    rng = np.random.default_rng(98)
    # Construct the remote signal independently of every held-out observation.
    m = rng.normal(220.0, 25.0, (len(z), len(g)))
    net = (z, h, r, q, o, cut)
    f = prepare(net)
    coef, summary = parameters(net, m, g, 2016)
    assert summary["estimated"] and summary["label_end"] == cut - 1
    engine = Engine()

    def run(n, frame, a, ids=None):
        result = {}
        for k, v in paths(engine, n, frame, a, g, 2016, coef, ids):
            result[k] = windows(v) if v.ndim == 2 else v
        assert sorted(result) == sorted(METHODS)
        assert all(
            np.isfinite(v).all() and v.min() >= 0 and v.shape[-1] == 90
            for v in result.values()
        )
        return result

    full = run(net, f, m)
    assert full["calendar"].shape == (9, 6, 90)
    ids = np.array([1, 3, 5])
    for i in [0, 8]:
        stop = o[i] + 1
        single = (
            z[:stop],
            h[:stop],
            r,
            q.iloc[ids].reset_index(drop=True),
            o[i : i + 1],
            cut,
        )
        d = run(single, prepare(single), m[:stop], ids)
        for k in METHODS:
            np.testing.assert_allclose(d[k][0], full[k][i, ids], rtol=0, atol=0.0005)
    new = m.copy()
    # 2016 has 366 days. The final 365-day donor still includes 1 January.
    assert o[-1] - 365 == cut
    new[o[-1] - 365 + 1 :] += 45.0
    altered = run(net, f, new)
    for k in (
        "regional",
        "delayed",
        "split",
        "calendar",
        "early",
        "persistence",
        "gru",
    ):
        np.testing.assert_array_equal(altered[k], full[k])
    new[cut] += 45.0
    leap = run(net, f, new)
    np.testing.assert_array_equal(leap["delayed"][:-1], full["delayed"][:-1])
    assert not np.array_equal(leap["delayed"][-1], full["delayed"][-1])
    for k in RULES:
        np.testing.assert_array_equal(full[k][..., :7], full["early"][..., :7])
    assert not np.array_equal(altered["extended"][..., 30:], full["extended"][..., 30:])
