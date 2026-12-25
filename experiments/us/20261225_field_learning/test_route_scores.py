import numpy as np
from route_scores import contrasts, evaluate, KEYS, FAMILY


def test_route_components():
    z = contrasts(dict(zip(KEYS, [10.0, 7.0, 9.0, 8.5, 9.5, 8.0])))
    np.testing.assert_allclose([z[k] for k in FAMILY], [-1.25, -1.75, -0.5])
    assert z["query_by_node"] == -0.5
    assert z["query_with_both"] == -1.0


def test_paired_routing_scores():
    ts = np.arange(320) * 12
    rng = np.random.default_rng(4201)
    q = rng.normal(size=(12, 8))
    y = rng.normal(size=(len(ts), len(q), 7))
    y[:250, 0] = np.nan
    y[::6, 2] = np.nan
    values = [
        (k, seed, "x", rng.normal(size=y.shape) - y) for k in KEYS for seed in (17, 42)
    ]
    records, res = evaluate(ts, q, y, values, 120, 128)
    x = res[(res.sampling == "two_way") & (res.endpoint == "now")].set_index("name")
    assert set(x[x.sim_lo.notna()].index) == set(FAMILY)
    assert (x.min_sites == 11).all()
    np.testing.assert_allclose(
        x.loc["101", "estimate"],
        np.mean(
            [
                np.mean(np.sqrt(np.nanmean(v[:, 1:, 0] ** 2, axis=0)))
                for k, _, _, v in values
                if k == "101"
            ]
        ),
    )
    np.testing.assert_allclose(
        x.estimate, records.groupby("model").now.mean().loc[x.index], atol=1e-12
    )
