"""Independent direct enumeration of small paired spatial and lag diagnostics."""

import numpy as np
from domain import utc
from forecast_pairs import geometry, METHODS
from increments import evaluate, spatial, moments, matches, center
from moment_intervals import evaluation


def toy():
    rng = np.random.default_rng(204)
    n = 16
    ts = utc("2025-01-01") + np.arange(104) * 6
    q = rng.normal(size=(n, 8))
    q[:, :2] *= 0.24
    q[:2, :2] = [[-0.2, 0], [-0.194, 0.001]]
    q[2:4, :2] = [[0.4, 0.1], [0.28, 0.04]]
    p = 80 + rng.normal(0, 8, (len(ts), n, 7))
    y = p + rng.normal(0, 7, p.shape)
    y[1, 3] = np.nan
    y[15:, 0] = np.nan
    y[27, 1:9] = np.nan
    y[3::4, 3, 3] = np.nan
    s = rng.uniform(3, 9, p.shape)
    return ts, q, p, y, s


def test_matrix_and_lags():
    ts, q, p, y, s = toy()
    a, b, d, gap = geometry(q)
    z = y[:, :, 0]
    np.testing.assert_allclose(spatial(z, a, b), moments(z[:, a], z[:, b]), rtol=1e-12)
    for scheme in ("station", "station_month"):
        np.testing.assert_allclose(
            np.nanmean(center(y, ts, scheme), axis=0), 0, atol=1e-12
        )
    i, j = matches(ts, 12)
    np.testing.assert_array_equal(i, np.arange(len(ts) - 2))
    np.testing.assert_array_equal(j, i + 2)
    obs = y[:, :, 6]
    take = d <= 150
    dy = (obs[:, a] - obs[:, b])[:, take]
    dm = (p[:, a, 6] - p[:, b, 6])[:, take]
    results = evaluate(ts, q, y, p)
    near = results.query("center=='raw' and h==6 and band=='near'").iloc[0]
    np.testing.assert_allclose(near.observed_gamma, 0.5 * np.nanmean(dy**2))
    np.testing.assert_allclose(
        near.projection, np.nanmean(dm * (dy - dm)), atol=1.0e-10
    )
    np.testing.assert_allclose(near.increment_rmse, np.sqrt(np.nanmean((dm - dy) ** 2)))
    first, second = obs[:, a[take]], obs[:, b[take]]
    valid = np.isfinite(dy)
    left = first[valid]
    right = second[valid]
    direct = np.corrcoef(np.r_[left, right], np.r_[right, left])[0, 1]
    np.testing.assert_allclose(near.observed_corr, direct)
    rolled = results.query("center=='raw' and design=='rolling' and lag==12").iloc[0]
    np.testing.assert_allclose(
        rolled.observed_gamma, 0.5 * np.nanmean((z[2:] - z[:-2]) ** 2)
    )


def test_mixture():
    ts, q, p, y, s = toy()
    a, b, d, gap = geometry(q)
    corr = np.full((len(ts), 2, len(METHODS), len(a)), 0.38)
    time = np.broadcast_to(0.65 ** np.arange(7), p.shape)
    pack = p, s, corr, time
    result = evaluation(dict(ts=ts, q=q), y, [(17, pack), (42, pack)], draws=48)
    near = result.query("band=='near' and h==0").set_index("name").estimate
    mask = d <= 150
    a, b = a[mask], b[mask]
    valid = np.isfinite(y[:, a, 0]) & np.isfinite(y[:, b, 0])
    xa, xb = p[:, a, 0][valid], p[:, b, 0][valid]
    sa, sb = s[:, a, 0][valid], s[:, b, 0][valid]
    expect = 0.5 * np.mean((xa - xb) ** 2 + sa**2 + sb**2 - 2 * sa * sb * 0.38)
    mean = np.mean(np.r_[xa, xb])
    second = np.mean(np.r_[xa**2 + sa**2, xb**2 + sb**2])
    actual = (np.mean(xa * xb + 0.38 * sa * sb) - mean**2) / (second - mean**2)
    np.testing.assert_allclose(near["field_ml_gamma"], expect)
    np.testing.assert_allclose(near["field_ml_corr"], actual)
    np.testing.assert_allclose(
        near["field_ml_gap"], near["field_ml_var_gap"] - near["projection"]
    )
    match = result.query("band=='station' and h==5").set_index("name").estimate
    np.testing.assert_allclose(match.neural_conditional, 0.65**5)
