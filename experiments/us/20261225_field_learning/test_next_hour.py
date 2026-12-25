"""Next-hour conditioning tests with no verification observations."""

from scipy.linalg import block_diag
import numpy as np
import pytest

from assess_law import fitted_ml
from field_law import dense
from innovations import trajectory
from likelihood import matrices, atoms, combine
from next_hour import history, same_lag, different_lags, blocks, assimilate, ANALYTIC
from spectral import basis, covariance
from spectral_fit import parameters


def test_clock_aligned_rows():
    rng = np.random.default_rng(3012)
    z = rng.normal(size=(701, 33))
    z[rng.random(z.shape) < 0.15] = np.nan
    test = np.array([336, 398, 507, 700])
    prev, advance, fresh = [history(z, test, k) for k in ("prior", "clock", "fresh")]
    assert np.isnan(prev[:, :, 0]).all() and np.isnan(advance[:, :, -1]).all()
    np.testing.assert_array_equal(prev[:, :, 1:], advance[:, :, :-1])
    np.testing.assert_array_equal(fresh[:, :, :-1], advance[:, :, :-1])
    for j, hour in enumerate(test):
        np.testing.assert_array_equal(fresh[j], z[hour - 336 : hour + 1].T)
        alt = z.copy()
        alt[: hour - 336] = -1e5
        alt[hour + 1 :] = 1e4
        np.testing.assert_array_equal(fresh[j], history(alt, [hour], "fresh")[0])
        alt[hour] = 2e4
        np.testing.assert_array_equal(prev[j], history(alt, [hour], "prior")[0])
        np.testing.assert_array_equal(advance[j], history(alt, [hour], "clock")[0])
    with pytest.raises(ValueError):
        history(z, [335], "prior")


def test_second_output_on_colocated_references():
    rng = np.random.default_rng(47723)
    g = rng.uniform(-0.41, 0.25, (13, 8))
    g[0] = g[3]
    q = rng.uniform(-0.28, 0.28, (7, 8))
    u = np.vstack([q, g])
    n, total = len(q), len(u)
    active = rng.random(len(g)) > 0.2
    active[:4] = True
    y = rng.normal(83, 20, len(g))
    y[[2, 4, 7]] = np.nan
    keep = np.isfinite(y)
    fit = fitted_ml()
    w = np.asarray(fit["field_ml"])
    x = parameters()["full"]
    f = rng.normal(0.0, 0.14, (total, 7, 6))
    rho = rng.uniform(-0.22, 0.76, (total, 7))
    mean = rng.normal(82, 10, (total, 7))
    sd = rng.uniform(3, 13, (total, 7))
    same = same_lag(g, q, fit)(active)
    different = different_lags(q, g, w, x)
    target = np.arange(7 * n).reshape(n, 7)[:, 1:].ravel()
    chosen = (n + np.flatnonzero(keep)) * 7 + 1
    forecast = {
        k: (a, b) for k, a, b in assimilate(mean, sd, f, rho, y, same, different)
    }
    assert tuple(forecast) == ANALYTIC
    s = combine(atoms(matrices(g, u), active), fit)
    L = np.linalg.cholesky(trajectory(f, rho))
    mix = block_diag(*L)
    for tag, corr, cross in blocks(f, rho, keep, same, different):
        if tag == "neural":
            K = dense(np.linalg.cholesky(trajectory(f, rho, local=True)), None, f)
        elif tag in ("broad", "field"):
            K = dense(L, s[tag + "_ml"])
        else:
            b = basis(u, w)
            coef = x if tag == "spectral" else x * [1, -1, -1]
            S = covariance(s["field_ml"], b, coef)
            pos = np.arange(len(S)).reshape(7, total).T.ravel()
            K = mix @ S[np.ix_(pos, pos)] @ mix.T
        assert np.linalg.eigvalsh(K).min() > 0.0
        np.testing.assert_allclose(corr, K[np.ix_(chosen, chosen)], rtol=0, atol=5e-14)
        np.testing.assert_allclose(
            cross.reshape(len(target), -1),
            K[np.ix_(target, chosen)],
            rtol=0,
            atol=5e-14,
        )
        C = K * np.outer(sd.ravel(), sd.ravel())
        cr = C[np.ix_(target, chosen)]
        gain = cr @ np.linalg.inv(C[np.ix_(chosen, chosen)])
        true_mean = mean.ravel()[target] + gain @ (y[keep] - mean.ravel()[chosen])
        true_sd = np.sqrt(np.diag(C[np.ix_(target, target)] - gain @ cr.T))
        p, t = forecast[tag]
        np.testing.assert_allclose(p.ravel(), true_mean, rtol=0, atol=2e-11)
        np.testing.assert_allclose(t.ravel(), true_sd, rtol=0, atol=2e-11)
        assert np.all(t > 0) and np.all(t <= sd[:n, 1:])
    assert np.max(abs(forecast["spectral"][0] - forecast["reverse"][0])) > 1e-4
    for ref in (np.full_like(y, np.nan), mean[n:, 1]):
        for tag, p, t in assimilate(mean, sd, f, rho, ref, same, different):
            np.testing.assert_array_equal(p, mean[:n, 1:])
            if np.isnan(ref).all():
                np.testing.assert_array_equal(t, sd[:n, 1:])
    perm = rng.permutation(len(g))
    order = np.r_[np.arange(n), n + perm]
    a = same_lag(g[perm], q, fit)(active[perm])
    b = different_lags(q, g[perm], w, x)
    for tag, p, t in assimilate(
        mean[order], sd[order], f[order], rho[order], y[perm], a, b
    ):
        np.testing.assert_allclose((p, t), forecast[tag], rtol=0, atol=1e-11)


def test_fixed_verification_scores():
    from next_hour_scores import analyse, FAMILY, MODES, SEEDS
    from resampling import Blocks, Macro

    rng = np.random.default_rng(22137)
    t = np.arange(365) * 24 + 108
    ix = np.arange(0, 365, 2)
    q = rng.uniform(-0.7, 0.7, (25, 8))
    truth = rng.normal(78, 10, (len(t), len(q), 7))
    truth[rng.random(truth.shape) < 0.15] = np.nan
    truth[:310, 3] = np.nan
    truth[ix[:165], 7, 1] = np.nan
    truth[:, 2, 6] = np.nan

    def synthetic(seed):
        g = np.random.default_rng(seed)
        return np.stack(
            [
                g.normal(75, 13, (len(MODES), len(ix), len(q), 6)),
                g.uniform(3, 17, (len(MODES), len(ix), len(q), 6)),
            ],
            axis=1,
        )

    rep = 128
    a, b, c = analyse(dict(q=q, ts=t), truth, ix, synthetic, draws=rep)
    simultaneous = b[b.sim_lo.notna()]
    assert set(simultaneous.lead + ":" + simultaneous.model) == set(FAMILY)
    assert len(simultaneous) == 12 and len(a) == len(SEEDS) * len(MODES)
    y = truth[ix]
    macro = Macro(
        Blocks(t[ix], q, draws=rep, anchor=t[0]),
        np.isfinite(y),
        30,
        np.isfinite(truth).sum(0) >= 120,
    )
    for seed in SEEDS:
        packets = synthetic(seed)
        for tag, (p, s) in zip(MODES, packets):
            err = np.concatenate([p, np.ones((*p.shape[:2], 1))], axis=2) - y
            expected = macro.evaluate(err)[0, 0, 0, :6]
            row = a[(a.model == tag) & (a.seed == seed)].iloc[0]
            np.testing.assert_allclose(
                row.loc["now":"h5"].to_numpy(float), expected, rtol=0, atol=1e-13
            )
            np.testing.assert_allclose(row.future5, expected[1:].mean(), atol=1e-13)
    for ep, k in (("now", 0), ("h5", 5)):
        target = y[:, :, k]
        mask = np.isfinite(target) & macro.eligible[None, :, k]
        for m, tag in enumerate(MODES):
            risks = []
            for seed in SEEDS:
                f = synthetic(seed)
                risks.append(
                    (
                        (target[mask] - f[0, 0, ..., k][mask]) ** 2
                        - (target[mask] - f[m, 0, ..., k][mask]) ** 2
                    ).mean()
                )
            df = c[(c.model == tag) & (c.lead == ep)]
            assert df.n.eq(mask.sum()).all()
            np.testing.assert_allclose(
                df.loc[df.name == "gain", "estimate"],
                np.mean(risks),
                rtol=0,
                atol=1e-11,
            )
