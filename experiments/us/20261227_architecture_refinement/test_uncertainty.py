"""Dense Gaussian and direct resampling checks, with a synthetic CPU reader."""

from contextlib import nullcontext
import numpy as np
import pytest
import uncertainty as u


def fixture(t, n, seed=17):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(t, n, 7)) * 5
    s = rng.uniform(1, 8, e.shape)
    r = rng.uniform(.2, .95, e.shape)
    f = rng.normal(size=(*e.shape, 16))
    f *= np.sqrt(.9 / (1 + (f**2).sum(-1, keepdims=True)))
    return e, s, r, f


def test_scalar_gaussian():
    expected = [(np.sqrt(2) - 1) / np.sqrt(np.pi), .5 * np.log(2 * np.pi), 1, 3.2897072539029444]
    np.testing.assert_allclose(u.gaussian(np.array(0.), np.array(1.)), expected)
    np.testing.assert_allclose(u.gaussian(np.array(-2.), 3.), u.gaussian(np.array(2.), 3.))
    with pytest.raises(ValueError):
        u.gaussian(np.array(1.), 0.)


def test_whole_matches_dense_and_preserves_trajectories():
    e, s, r, f = (x[0] for x in fixture(1, 5))
    result = u.whole(e, s, r, f)
    # Independent dense assembly of the seven-hour site blocks and shared terms.
    features = f.reshape(-1, 16)
    corr = features @ features.T
    rem = np.sqrt(1 - (f**2).sum(-1))
    for i in range(len(e)):
        for h in range(7):
            for k in range(7):
                ar = np.prod(r[i, min(h, k) + 1:max(h, k) + 1])
                corr[7*i + h, 7*i + k] += rem[i, h] * rem[i, k] * ar
    same = np.kron(np.eye(len(e)), np.ones((7, 7)))
    for row, matrix in zip(result, [corr * same, corr]):
        np.testing.assert_allclose(matrix.diagonal(), 1.)
        cov = matrix * np.outer(s.ravel(), s.ravel())
        assert np.linalg.eigvalsh(cov).min() > 0
        quad = e.ravel() @ np.linalg.solve(cov, e.ravel())
        expected = .5 * (np.log(2*np.pi) + (np.linalg.slogdet(cov)[1] + quad) / e.size)
        np.testing.assert_allclose(row[0], expected, atol=1e-12)
        sd = np.array([np.sqrt(cov[h::7, h::7].mean()) for h in [0, 6]])
        np.testing.assert_allclose(row[1:], u.gaussian(e.mean(0)[[0, 6]], sd).ravel())
    r[:, 0] = .05
    np.testing.assert_allclose(u.whole(e, s, r, f), result)


def test_cross_time_difference_has_two_directions():
    e, s, r, f = fixture(4, 2)
    i, j = np.array([0, 1]), np.array([1, 0])
    sites, neural = u.difference(e, s, f, i, j, 0, 6)
    for k in (0, 1):
        a = s[:, k, 0]
        b = s[:, 1-k, 6]
        err = e[:, k, 0] - e[:, 1-k, 6]
        rho = (f[:, k, 0] * f[:, 1-k, 6]).sum(-1)
        np.testing.assert_allclose(sites[:, k], u.gaussian(err, np.hypot(a, b)))
        np.testing.assert_allclose(neural[:, k], u.gaussian(err, np.sqrt(a*a + b*b - 2*a*b*rho)))


def test_pooled_crossed_weights_and_mask():
    q = np.array([[.01, 0], [.2, 0], [.23, 0], [.59, 0]])
    block = u.Blocks([0, 2, 336, 340], q, draws=31)
    i, j = np.triu_indices(len(q), 1)
    mult, zone = block.pair_weights(q, i, j, "midpoint")
    x = np.arange(4*len(i)*2, dtype=float).reshape(4, len(i), 2)
    x[1, 1] = np.nan
    valid = np.isfinite(x[..., 0])
    w = block.B[:, block.t, None] * mult[:, None, zone] * valid
    expected = np.einsum("dti,tij->dj", w, np.nan_to_num(x)) / w.sum((1, 2))[:, None]
    np.testing.assert_allclose(u.pooled(x, valid, block, mult, zone), expected)


def test_counts_and_paired_table():
    q = np.array([[0., 0], [.01, 0], [.05, 0], [.145, 0]])
    ts = 336 * np.arange(10)
    valid = np.ones((len(ts), len(q)), bool)
    valid[1, 0] = False
    block = u.Blocks(ts, q, draws=81)
    rows = []
    for seed in (17, 42):
        e, s, r, f = fixture(len(ts), len(q), seed)
        e[~valid] = np.nan
        draws, counts = u.score(block, q, valid, e, s, r, f)
        assert counts["site_h0.crps"] == 39
        assert counts["pair_0_25km_h0_h6.nll"] == 18
        assert counts["pair_0_25km_h6_h6.nll"] == 9
        assert counts["mean_h0.width90"] == counts["field.nll"] == 10
        rows.append(draws)
    ci = u.summarize(rows, counts, u.read(u.PLAN)["primary"])
    assert ci.primary.sum() == 2 and (ci.valid_draws == 81).all()
    assert (ci[ci.name.str.startswith("site_")].estimate == 0).all()
    assert ci.loc[ci.primary, "critical"].nunique() == 1
    np.testing.assert_allclose(ci.estimate, ci.neural - ci.sites)


def test_only_reference_zwd_through_cutoff(monkeypatch):
    import torch as t

    hours = np.arange(429528 - 336, 429528 + 18)
    ts = hours[336:348]
    raw = np.full((len(hours), 4, 3), 9999., dtype=np.float32)
    raw[:, :, 0] = np.arange(len(hours))[:, None] + np.arange(4) * 1000
    geo = dict(train=np.ones((4, 8)), dev=np.ones((3, 8)))
    arrays = {"hours.npy": hours, "geometry.npz": nullcontext(geo), "train.npy": raw}
    monkeypatch.setattr(u.np, "load", lambda path, **kwargs: arrays[path.name])

    class Stub(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = t.nn.Parameter(t.zeros(1, device="cpu"))

        def forward(self, x, g, q, active, issue):
            assert x.shape == (6, 2, 337) and q.shape == (6, 3, 8)
            assert active.all() and not t.is_grad_enabled()
            index = issue[:, None, None] - hours[0] + t.arange(-336, 1, device="cpu")
            expected = index + t.tensor([3000, 1000], device="cpu")[:, None]
            t.testing.assert_close(x, expected.float())
            p = x[:, 0, -1, None, None].expand(-1, 3, 7)
            return p, None, (p + 1, p + 2, p[..., None].expand(-1, -1, -1, 16))

    p, s, r, f = u.predict(Stub(), ts, np.array([3, 1]))
    assert p.shape == s.shape == r.shape == (12, 3, 7) and f.shape == (*r.shape, 16)
    np.testing.assert_array_equal(p, 45 * (s - 1) + 80)
