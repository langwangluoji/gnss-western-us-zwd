"""Analytic gates and paired statistics against an independently constructed joint law."""

import numpy as np
import pandas as pd
from coherence_issue import calculate, NAMES
from coherence_score import intervals, one, METHODS, FAMILY
from assess_law import full
from innovations import trajectory
from resampling import Blocks


def test_matching_dense_and_permuted():
    rng = np.random.default_rng(8)
    n = 13
    features = rng.normal(size=(4, n, 2))
    sd = rng.uniform(2, 25, (4, n, 7))
    b = rng.uniform(0.5, 0.93, 7)
    models = {k: rng.normal(size=(7, 4)) for k in NAMES[:-1]}
    models["combined"][:, 1:3] = 0
    shift = np.array([1, 2, 3, 0])
    cases = calculate(features, sd, b, models, shift)
    np.testing.assert_allclose(cases["shuffled"], cases["combined"][shift])
    y, mu = rng.normal(size=(2, n, 7))
    f = rng.normal(size=(n, 7, 16)) * 0.04
    r = rng.uniform(0.01, 0.95, size=(n, 7))
    a = rng.normal(size=(7, n, n + 5))
    a /= np.linalg.norm(a, axis=2, keepdims=True)
    S = 0.5 * (a @ a.transpose(0, 2, 1) + np.eye(n))
    h = np.linalg.cholesky(trajectory(f, r))
    params = {
        key: S
        for key in (
            "stationary",
            "mixture",
            "conditioned",
            "stationary_innovation",
            "innovation",
            "fixed_geometry",
            "field_ml",
        )
    }
    expected = full(
        y,
        mu,
        sd[0],
        f,
        r,
        params,
        None,
        np.ones(n, bool),
        "test",
        ["field_ml"],
        check=True,
    )[0]
    found = one(y, mu, sd[0], h, S, audit=True)
    for col in set(found) & set(expected):
        np.testing.assert_allclose(found[col], expected[col], atol=1.0e-10)
    np.testing.assert_allclose(
        found["nll"], np.mean([found["factor" + str(i)] for i in range(7)])
    )


def test_bootstrap_time_matching():
    rng = np.random.default_rng(4)
    ts = np.arange(177) * 48
    b = Blocks(ts, rng.normal(size=(13, 8)), draws=128)
    index = np.delete(np.arange(len(ts)), [4, 21])
    values = rng.normal(size=(len(index), 2, len(METHODS)))
    df = pd.DataFrame(
        [
            dict(
                group="network", idx=i, model=tag, seed=s, sites=13, nll=values[a, j, k]
            )
            for a, i in enumerate(index)
            for j, s in enumerate((17, 42))
            for k, tag in enumerate(METHODS)
        ]
    )
    out = intervals(df, b)
    z = out[out.metric == "nll"].set_index("name")
    assert set(z.index[z.sim_hi.notna()]) == set(FAMILY)
    diff = values[:, :, 3].mean(1) - values[:, :, 0].mean(1)
    direct = np.average(
        np.broadcast_to(diff, (len(b.B), len(diff))), axis=1, weights=b.B[:, b.t[index]]
    )
    np.testing.assert_allclose(
        z.loc[FAMILY[0], ["estimate", "lo", "hi"]].to_numpy(float),
        np.r_[direct[0], np.quantile(direct[1:], [0.025, 0.975])],
        atol=1.0e-11,
    )
