import numpy as np
import pandas as pd
import pytest
from sounding_contrasts import matched, contrasts, PairWeights, metrics, utc


def test_exact_hours_and_cycles():
    hours = np.array([23, 23, 23, 46, 47, 47, 47, 47])
    cycles = np.array([24, 24, 24, 48, 48, 48, 48, 47])
    site = np.array([2, 0, 1, 3, 1, 2, 0, 4])
    minute = np.array([30, 12, 25, 55, 35, 18, 20, 10])
    flag = np.array([0, 0, 0, 0, 0, 1, 0, 0])
    same, day = matched(hours, cycles, site, minute, flag)
    assert len(same) == 6 and len(day) == 3
    assert sorted(zip(day.site0, day.site1)) == [(0, 1), (0, 2), (1, 2)]
    a, b = matched(hours, cycles, site, minute, flag, True)
    assert len(a) == 3 and len(b) == 1
    z = np.array([10.0, 12.0, 13.0, 5.0, 15.0, 14.0, 13.0, 1.0])
    np.testing.assert_array_equal(contrasts(b, z), [-1.0])
    for u in (day, b):
        shift = site**3 + np.sin(hours)
        np.testing.assert_allclose(
            contrasts(u, z + shift), contrasts(u, z), atol=1e-13, rtol=0
        )
    with pytest.raises(ValueError):
        matched(hours, cycles, site * 0, minute, flag)


def test_endpoint_product_agrees_with_direct_count():
    rng = np.random.default_rng(30907)
    n = 9
    ts = utc("2022-01-01") + np.arange(0, 1440, 12)
    df = pd.MultiIndex.from_product([ts, range(n)]).to_frame(index=False)
    take = rng.random(len(df)) > 0.08
    t = df.loc[take, 0].to_numpy()
    s = df.loc[take, 1].to_numpy()
    pairs = matched(t, t, s, np.zeros_like(s), np.zeros_like(s))[1]
    error = rng.normal(0, 12, (3, len(pairs)))
    p = PairWeights(pairs, 2022, draws=90)
    time, cross, jack, small = p.score(error)
    for j in (0, 1, 13, 45, 83):
        for v, w in (
            (time, p.B[j, p.time]),
            (cross, p.B[j, p.time] * p.node[j, pairs.site0] * p.node[j, pairs.site1]),
        ):
            avg = np.mean([np.sqrt(np.average(x * x, weights=w)) for x in error])
            np.testing.assert_allclose(avg, v[j], rtol=0, atol=1e-12)
    for i, loc in enumerate(p.sites):
        keep = (pairs.site0 != loc) & (pairs.site1 != loc)
        np.testing.assert_allclose(
            jack[i], np.sqrt(np.mean(error[:, keep] ** 2, axis=1)).mean()
        )
    values = []
    for _, x in pairs.groupby(["site0", "site1"]):
        if len(x) >= 30:
            values.append(np.sqrt((error[:, x.index] ** 2).mean(1)).mean())
    np.testing.assert_allclose(small, values)
    v = rng.normal(size=len(pairs))
    d = metrics(v, np.stack([2 * v, v]))
    assert abs(d["cosine"] - 1) < 1e-12
    np.testing.assert_allclose(d["product"], -np.mean(v**2))
