"""Western two-sector coverage and harmonic controls, using artificial records."""

import numpy as np
import pandas as pd
from sector_transfer import assignment, select, basis, regress, project, simple_operator
from geostatistics import spatial_inputs


def artificial():
    rng = np.random.default_rng(111)
    a = np.arange(87)
    ref = pd.DataFrame(
        dict(
            station=a,
            lat=np.repeat([36.0, 37.5, 39.0], [39, 12, 36]),
            lon=rng.uniform(-124, -111, len(a)),
            height=rng.uniform(0, 2100, len(a)),
            coast_km=rng.uniform(0, 900, len(a)),
        )
    )
    ts = np.arange(2676) + 336
    z = rng.normal(size=(ts[-1] + 1, len(a)))
    z[:, ::10] = np.nan
    return ref, dict(
        g=rng.normal(size=(len(a), 8)),
        q=rng.normal(size=(15, 8)),
        z=z,
        ts=ts,
        start=0,
        refs=a,
    )


def test_assignment_and_blindness():
    ref, s = artificial()
    n, v, b, c = assignment(ref)
    assert len(n) == len(b) == len(c) == 36 and len(v) == 39 and set(b) <= set(v)
    assert not set(v) & set(n)
    ix, x = select(s, ref)
    assert len(ix) == 669
    for side, excluded in (("north", ref.lat < 38.25), ("south", ref.lat > 37.25)):
        z = s["z"].copy()
        z[:, excluded] = z[:, excluded] * 8 - 90
        result = select(dict(s, z=z), ref)[1]
        for mode in ("natural", "paired"):
            k = mode + "_" + side
            np.testing.assert_array_equal(result[k]["z"], x[k]["z"])
        z[:, excluded] = np.nan_to_num(z[:, excluded])
        again = select(dict(s, z=z), ref)[1]
        np.testing.assert_array_equal(
            again["natural_" + side]["z"], x["natural_" + side]["z"]
        )
    for side, loc in zip(("north", "south"), (n, b)):
        p = x[f"paired_{side}"]["z"]
        np.testing.assert_array_equal(
            np.isfinite(p), np.isfinite(s["z"][:, n]) & np.isfinite(s["z"][:, b])
        )
        np.testing.assert_array_equal(p[np.isfinite(p)], s["z"][:, loc][np.isfinite(p)])
    np.testing.assert_array_equal(x["natural_north"]["z"], s["z"][:, n])
    np.testing.assert_array_equal(x["natural_south"]["z"], s["z"][:, v])


def test_seasonal_fit_and_transfer():
    t = np.arange(403224, 429528)
    coef = np.arange(21).reshape(7, 3) * 0.02
    y = basis(t) @ coef
    y[::17, 1] = np.nan
    y[453:, 2] = np.nan
    ix, b, err = regress(t, y)
    np.testing.assert_array_equal(ix, [0, 1])
    np.testing.assert_allclose(coef[:, :2].T, b, atol=1e-10)
    assert err < 1e-9
    for h0 in [0, 300, 4200]:
        h = np.array([200, 900])
        expected = np.mean(
            [b[j] * np.exp(max(-1, min(1, (h[j] - h0) / 2200))) for j in (0, 1)], 0
        )
        np.testing.assert_allclose(project(np.array([h0]), b, h)[0], expected)
    np.testing.assert_allclose(basis(t), basis(t + 4 * 8766), atol=5e-11)


def test_simple_kriging_with_height_and_masks():
    rng = np.random.default_rng(1026)
    g = rng.normal(size=(32, 8))
    q = rng.normal(size=(6, 8))
    q[-1, :2] = 100
    z = rng.normal(size=(7, len(g)))
    z[1::2, :4] = np.nan
    op, err = simple_operator(g, q, z)
    assert err < 1e-9
    actual = op(z)
    np.testing.assert_array_equal(op(z * 0), 0)
    cov, dx, _, lift = spatial_inputs(g, q)
    for i in range(len(z)):
        for j in range(len(q)):
            valid = np.flatnonzero(np.isfinite(z[i]))
            idx = valid[np.argsort(dx[j, valid])[:24]]
            zpred = lift[j, idx] * z[i, idx]
            expected = np.exp(-dx[j, idx] / 250) @ np.linalg.solve(
                cov[np.ix_(idx, idx)], zpred
            )
            np.testing.assert_allclose(actual[i, j], expected, atol=1e-11)
    assert np.max(abs(actual[:, -1])) < 1e-180
