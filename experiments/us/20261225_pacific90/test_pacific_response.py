import numpy as np
import pandas as pd
import pytest

from pacific_frame import PACIFIC, timeidx
from pacific_signal import Segment, block, samples, running, responses, aggregate, boxes
from pacific_response import fit, predict, extend, balance, features


def fake(n=18):
    rng = np.random.default_rng(828)
    t = timeidx("2011-01-01")

    def data(j):
        x = rng.normal(size=j) * 1e5
        return pd.DataFrame(
            dict(
                station=[f"R{i}" for i in range(j)],
                x=x,
                y=rng.normal(size=j) * 1e5,
                height=np.abs(rng.normal(size=j)) * 500,
                coast_km=rng.uniform(0, 250, size=j),
                rough=rng.uniform(0, 400, size=j),
            )
        )

    f = data(n + 4)
    r = f.iloc[:n].copy().reset_index(drop=True)
    q = f.iloc[n:].copy().reset_index(drop=True)
    v = pd.DataFrame(dict(station=[f"S{i}" for i in range(5)], box=list(PACIFIC)))
    z = 75 + rng.normal(size=(t, n)) * 18
    m = 180 + rng.normal(size=(t, 5)) * 30
    z[rng.random(z.shape) < 0.1] = np.nan
    m[rng.random(m.shape) < 0.1] = np.nan
    return z, r, q, m, v


def test_shrinkage_and_coverage():
    y = np.array(
        [[2.0, np.nan], [np.nan, np.nan], [np.nan, np.nan], [np.nan, 1.0], [3.0, 4.0]]
    )
    np.testing.assert_allclose(
        running(y, 4, np.array([3, 4])), [[1.0, 0.5], [1.5, 2.5]]
    )
    w = np.array([[0.98, 0.02], [0.5, 0.5]])
    c, v = aggregate(y, w)
    assert v[3, 0] == 1.0 and c[4, 0] == 3.5 and np.isnan(v[1]).all()
    u = np.arange(91.0)[:, None]
    # A forecast after day 0 uses 8–14, 15–30, 31–60 and 61–90 exactly.
    np.testing.assert_allclose(
        responses(u, np.ones((1, 1))), [[[11.0, 22.5, 45.5, 75.5]]]
    )
    u[8:10] = np.nan
    assert np.isnan(responses(u, np.ones((1, 1)))[0, 0, 0])
    assert (
        boxes(np.empty((92, 0)), np.array([], dtype=str), np.array([90])) == 0.0
    ).all()


def test_prefix_and_time_boundary():
    z, r, q, m, g = fake()
    start = timeidx("2010-01-01")
    o = np.arange(start, len(z))
    hist = samples(z[:start], r, q, m[:start], g, 2005, 2010)
    full = block(z, r, q, m, g, 2010, o, False)
    coef, summary = fit(hist, len(q))
    assert summary["label_end"] == start - 1 and summary["years"] == 5
    a, b, d = predict(full, coef)
    assert np.std(a) > 0 and np.std(b) > 0 and np.std(d - b) > 0
    for j in [0, 59, 160, len(o) - 1]:
        end = o[j] + 1
        one = block(
            z[:end],
            r,
            q.iloc[[1, 3]].reset_index(drop=True),
            m[:end],
            g,
            2010,
            o[j : j + 1],
            False,
        )
        for u, v in zip((a, b, d), predict(one, coef, ids=[1, 3])):
            np.testing.assert_allclose(u[j, [1, 3]], v[0], atol=2.0e-10, rtol=0)
    with pytest.raises(AssertionError):
        block(z, r, q, m, g, 2010, o[0:1], False)
    # At fixed seasonal estimates an alteration of tomorrow's data leaves today unchanged.
    z0 = z.copy()
    z0[start + 1 :] += 220.0
    m0 = m.copy()
    m0[start + 1 :] -= 160.0
    altered = block(z0, r, q, m0, g, 2010, o, False)
    assert np.array_equal(altered.local[0], full.local[0])
    assert np.array_equal(altered.remote[0], full.remote[0])
    assert np.nanmax(abs(altered.local[-1] - full.local[-1])) > 1


def test_synthetic_increment_and_donor():
    # Purely constructed remote information has an effect only on the extended model.
    rng = np.random.default_rng(232)
    hist = []
    for j in range(7):
        o = np.arange(1000 + j * 365, 1000 + (j + 1) * 365)
        x = rng.normal(size=(len(o), 2, 6))
        u = rng.normal(size=(len(o), 10))
        c = 0.7 * x[:, :, 0] + 1.2 * u[:, 0:1]
        y = np.repeat(c[..., None], 4, axis=2)
        v = Segment(o, x, u, -u, y, 16, 5)
        if j < 6:
            hist.append((2004 + j, v))
        else:
            v.outcome = None
    p, meta = fit(hist, 2)
    assert meta["estimated"]
    r, t, b = predict(v, p)
    mse = lambda a: np.mean((y - a) ** 2)
    assert mse(r + t) < mse(r) < mse(r + b)
    first = np.full((365, 2, 90), 100.0)
    sd = np.ones_like(first)
    ext = extend("extended", first, sd, (r, t, b))
    assert np.array_equal(ext[..., :7], first[..., :7])
    np.testing.assert_allclose(ext[..., 30] - 100, r[..., 2] + t[..., 2])
    np.testing.assert_allclose(ext[..., 89] - 100, r[..., 3] + t[..., 3])
    zero, report = fit(hist[:1], 2)
    assert not report["estimated"] and zero == {}
    assert np.array_equal(extend("delayed", first, sd, predict(v, zero)), first)
    assert extend("twice", first, sd, (r, t - 500, b)).min() == 0.0


def test_nuisance_and_empty_features():
    rng = np.random.default_rng(1)
    day = np.arange(730)
    x = rng.normal(size=(len(day), 1, 6))
    u = np.ones((len(day), 10))
    a = features(u, day)
    seg = Segment(day, x, u, u, np.repeat(a[:, :1, None], 4, axis=-1), 15, 5)
    one, two = np.split(day, 2)

    def take(ix):
        return Segment(ix, x[ix], u[ix], u[ix], seg.outcome[ix], 15, 5)

    p, _ = fit([(2005, take(one)), (2006, take(two))], 1)
    assert np.max(abs(p["0_b"])) < 1.0e-8
    assert np.max(abs(p["0_a"])) < 1.0e-9
    w = balance(np.array([1, 1, 2]))
    np.testing.assert_allclose(w, [0.25, 0.25, 0.5])
