"""Exact Gaussian projection under sparse information and reference-only masks."""

import numpy as np
from distill_references import layouts, masked, mf
from distill_fit import train, fit, gram, moments, objective, cal
from scipy.optimize import check_grad


def test_sigma_points_and_gradients():
    rng = np.random.default_rng(924)
    m = rng.normal(size=97)
    s = rng.uniform(1.0, 6.0, size=len(m))
    M = m + rng.normal(size=len(m))
    S = s * rng.uniform(0.4, 1.0, size=len(m))
    z, r = moments(m, s, M, S)
    B = rng.dirichlet(np.ones(4), len(s))
    for shift in [True, False]:
        x = np.r_[
            rng.uniform(0.6, 1.6, size=4), rng.uniform(-0.2, 0.2, size=4 * int(shift))
        ]
        H = gram(B, z, r, shift)
        v, g = objective(x, B, H)
        vd, gd = cal.objective(x, np.tile(B, (2, 1)), np.r_[z - r, z + r], shift)
        np.testing.assert_allclose((v, *g), (vd, *gd), atol=1e-12, rtol=1e-12)
        err = check_grad(
            lambda a: objective(a, B, H)[0], lambda a: objective(a, B, H)[1], x
        )
        assert err < 1.0e-6


def test_population_projection():
    # Two possible rich conditional means, each has forecast variance 9.
    # Averaging the richer conditional laws gives mean 82 and variance 25.
    m = np.repeat(80.0, 2)
    s = np.repeat(6.0, 2)
    z, r = moments(m, s, np.array([78.0, 86.0]), np.repeat(3.0, 2))
    B = np.ones((2, 1))
    cfg = fit(B, z, r, ridge=0)
    mu, sd = cal.transform(m, s, B, cfg)
    np.testing.assert_allclose(mu, 82.0, atol=1.0e-7, rtol=0.0)
    np.testing.assert_allclose(sd, 5.0, atol=1.0e-7, rtol=0.0)
    reduced = fit(B, z, np.zeros(2), ridge=0)
    np.testing.assert_allclose(
        cal.transform(m, s, B, reduced)[1], 4.0, atol=1e-7, rtol=0.0
    )


def test_reference_allocation():
    rng = np.random.default_rng(38)
    g = rng.normal(size=(182, 8))
    group = np.arange(len(g)) % 8
    pool = layouts(g, group, 3)
    assert len(pool) == 12
    z = rng.normal(size=(412, len(g)))
    ts = mf.BEGIN + np.arange(336, 411, 6)
    for key, use in pool.items():
        ids = np.flatnonzero(group == 3)
        data = masked(g, z, ts, use, np.arange(len(ts)), ids)
        assert not np.isfinite(data["z"][:, ids]).any()
        assert np.isfinite(data["z"]).sum(1).max() == key[1]
        assert not np.isfinite(data["z"][:, ~use]).any()
        np.testing.assert_array_equal(data["z"][:, use], z[:, use])


def test_label_independence():
    rng = np.random.default_rng(552)
    n = 600
    m = rng.uniform(20, 150, size=n)
    s = rng.uniform(1.0, 25.0, size=n)
    M = m + rng.normal(size=n) * s * 0.4
    S = s * rng.uniform(0.5, 1.0, size=n)
    y = M + S * rng.normal(size=n)
    matrix = np.column_stack(
        [m, s, rng.uniform(1, 200, size=n), rng.normal(size=n), M, S, y]
    )
    initial = {"inverse": [1.0], "shift": [0.0]}
    a, _ = train(matrix, initial)
    matrix[::3, -1] = np.nan
    matrix[1::3, -1] += 15.0
    b, _ = train(matrix, initial)
    for key in ("soft_global", "soft", "soft_scale", "teacher_mean"):
        assert a[key] == b[key] and a[key]["gap_nats"] < 1e-5
    assert a["supervised"] != b["supervised"]
    assert a["soft_matched"] != b["soft_matched"]


def test_paired_intervals_by_layout_and_fit():
    from distill_scores import Blocks, Support, METHODS, panel, report, metrics

    rng = np.random.default_rng(22931)
    q = rng.uniform(-0.6, 0.6, (12, 8))
    ts = np.arange(0, 24 * 185, 24)
    y = rng.uniform(10.0, 50.0, (len(ts), len(q), 7))
    y[rng.random(y.shape) < 0.15] = np.nan
    b = Blocks(ts, q, draws=128)
    allow = np.ones(y.shape[1:], bool)
    allow[1] = False
    ref = Support(b, y, allow)
    collected = []

    def loader(name, seed):
        for tag in METHODS:
            m = rng.uniform(13.0, 58.0, size=y.shape)
            s = rng.uniform(3.0, 6.0, size=y.shape)
            if tag == "soft":
                scores = metrics(y, m, s)
                ok = ref.valid[..., 0]
                collected.append(
                    (
                        scores["squared"][..., 0][ok].mean() ** 0.5,
                        scores["crps"][..., 0][ok].mean(),
                    )
                )
            yield tag, (m, s)

    results = {}
    for policy in ("random", "spread"):
        for n in (48, 96):
            collected.clear()
            out = panel(policy, n, ref, y, loader)
            results[policy, n] = out
            expected = np.mean(collected, axis=0)
            observed = [out[k, "soft"][0, 0] for k in ("rmse", "crps")]
            np.testing.assert_allclose(observed, expected)
    full = report(results, ref.count[0])
    simultaneous = full[full.sim_lo.notna()]
    assert len(simultaneous) == 4
    assert set(simultaneous.metric) == {"nll"} and set(simultaneous.method) == {
        "soft-original"
    }
    assert set(simultaneous.lead) == {0}


def test_applied_transform_consistency():
    from distill_issue import ADAPTED, apply

    rng = np.random.default_rng(467)
    m = rng.normal(size=(4, 17, 7))
    s = rng.uniform(1.0, 3.0, size=m.shape)
    gap = rng.uniform(0.0, 1.0, m.shape[:-1] + (2,))

    def model(key):
        n = 1 if key == "soft_global" else 16
        shift = (
            np.zeros(n)
            if key in ("soft_global", "soft_scale")
            else rng.uniform(-1.0, 1.0, n)
        )
        return dict(inverse=rng.uniform(0.4, 2.5, n), shift=shift)

    models = [{k: model(k) for k in ADAPTED} for _ in range(7)]
    all_sites = apply(m, s, gap, models)
    split = apply(m[:, ::3], s[:, ::3], gap[:, ::3], models)
    for k in ADAPTED:
        np.testing.assert_allclose(all_sites[k][:, ::3], split[k])
        assert all_sites[k][..., 1].min() > 0.0
