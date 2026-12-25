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


def test_pair_routing_and_cells():
    from sector_scores import tag_for, stitch, designs, related, FAMILY, MODES

    assert len(set(designs())) == 30
    # Opposite fit and opposite reference histories. No same-sector path.
    assert tag_for("absolute:11", "north") == ("south", "south_absolute")
    assert tag_for("relative:10", "south") == ("south", "north_relative")
    assert tag_for("absolute:01", "south") == ("north", "south_absolute")
    assert tag_for("residual:11", "north") == ("south", "residual_south")
    assert tag_for("residual:10", "south") == ("south", "residual_north")
    assert tag_for("111:01", "north") == ("south", "111")
    a = np.array([False, True, True, False])
    v = stitch(
        "relative:01",
        a,
        lambda s, t: np.full(
            (2, 4, 7), int(s == "north") * 10 + int(t == "north_relative")
        ),
    )
    np.testing.assert_array_equal(v[0, :, 0], [10, 1, 1, 10])
    values = {k: np.ones(3) for k in designs()}
    for key, level in zip(("00", "01", "10", "11"), (10.0, 14.0, 11.0, 18.0)):
        values["absolute:" + key] = np.full(3, level)
    d = related({m: values for m in MODES})
    assert len(set(FAMILY)) == 8
    for k, x in zip(
        ("training", "observation", "interaction", "joint"), (1.0, 4.0, 3.0, 8.0)
    ):
        np.testing.assert_array_equal(d["paired:absolute:" + k], x)


def test_matched_scores():
    from resampling import Blocks, Macro
    from sector_scores import evaluate, stitch

    ts = np.arange(200) * 24
    rng = np.random.default_rng(821)
    n = 60
    north = np.arange(n) % 2 == 1
    lat = np.where(north, 44.0, 35.0)
    q = rng.uniform(-1, 1, (n, 8))
    y = rng.normal(size=(len(ts), n, 7))
    y[rng.random(size=y.shape) < 0.2] = np.nan
    y[:, 3] = np.nan
    y[:190, 4] = np.nan
    macro = Macro(Blocks(ts, q, draws=125), np.isfinite(y), 30)

    def loader(mode, seed):
        def get(src, tag):
            salt = sum(
                (i + 1) * ord(v) for i, v in enumerate(mode + ":" + src + ":" + tag)
            )
            r = np.random.default_rng([salt, seed])
            if tag == "km":
                return r.uniform(150, 1200, size=y.shape[:2])
            return r.normal(size=y.shape)

        return get

    d = evaluate(macro, y, lat, loader)
    assert len(d["means"]) == 180 and len(d["fits"]) == 336
    assert d["ci"].sim_lo.notna().sum() == 8
    for m in ("natural", "paired"):
        for key in ("absolute:11", "relative:00", "residual:11"):
            for seed in (17, 42):
                row = d["fits"].query(
                    "mode==@m and seed==@seed and model==@key and region=='all'"
                )
                p = stitch(key, north, loader(m, seed))
                loss = (p - y) ** 2
                direct = np.sqrt(
                    np.nanmean(loss[:, macro.eligible[:, 0], 0], axis=0)
                ).mean()
                np.testing.assert_allclose(row["now"].item(), direct, atol=1e-12)
