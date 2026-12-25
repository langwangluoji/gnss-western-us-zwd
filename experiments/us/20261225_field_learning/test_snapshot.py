"""Projection, signed gain, missingness and parity checks on artificial reports."""

import numpy as np
import pytest

from snapshot import assemble, design, describe_reports, reports, risk, split


def test_report_masks_parity_and_out_of_range():
    b = np.array([[40, 50, 60], [100, 40, 300]], np.float32)
    x = np.array([[np.nan, 60, 160], [100, 100, np.nan]], np.float32)
    centre, reflected = reports(x, b)
    np.testing.assert_array_equal(centre, np.where(np.isfinite(x), b, np.nan))
    np.testing.assert_array_equal(reflected, [[np.nan, 40, -40], [100, -20, np.nan]])
    np.testing.assert_array_equal(reports(reflected, b)[1], x)
    assert describe_reports(centre)["affected"] == 0
    d = describe_reports(reflected)
    assert d["below"] == d["affected"] == d["outside"] == 2 and d["available"] == 4
    x[0] = np.nan
    with pytest.raises(ValueError):
        reports(x, b)


def test_parity_and_projection():
    rng = np.random.default_rng(515)
    d = (23, 6, 7)
    m = rng.normal(size=d)
    x = rng.normal(size=d) + 1.1
    a = rng.normal(size=d)
    y = 3 + 0.8 * a + x + rng.normal(size=d)
    y[2] = np.nan
    ctr = m + a
    slope = 0.6 * x
    curve = -0.82 * x**2
    pos, neg = ctr + slope + curve, ctr - slope + curve
    mu, parts = assemble(m, pos, m + slope, ctr, neg)
    np.testing.assert_allclose(parts["offset"], a, atol=1e-12)
    np.testing.assert_allclose(parts["odd"], slope, atol=1e-12)
    np.testing.assert_allclose(parts["curve"], curve, atol=1e-12)
    np.testing.assert_allclose(mu["odd"], m + slope, atol=1e-12)
    np.testing.assert_allclose(mu["centred"], m + slope + curve, atol=1e-12)
    rev = split(m, neg, ctr, pos)
    np.testing.assert_allclose(rev["odd"], -parts["odd"])
    np.testing.assert_allclose(rev["curve"], parts["curve"])
    # At each reflection pair the projection is least-squares optimal
    # against the update function, not against the unknown atmosphere.
    q = rng.normal(size=d)
    w = rng.random(size=d)

    def score(h):
        return np.sum(w * ((pos - m - h) ** 2 + (neg - m + h) ** 2) / 2)

    np.testing.assert_allclose(score(q) - score(slope), np.sum(w * (q - slope) ** 2))
    r = risk(y, mu, parts)
    direct = (y - m) ** 2 - (y - pos) ** 2
    np.testing.assert_allclose(
        sum(r["share_" + k] for k in parts), direct, atol=1.0e-10
    )
    des = design(mu, parts, {"prior": np.full(d, 4.0)})
    np.testing.assert_allclose(des["variance_prior"], 16)
    np.testing.assert_allclose(des["sq_to_field_odd"], 0, atol=1.0e-16)
    np.testing.assert_allclose(des["ms_odd"], np.mean(slope**2, (0, 1)))


def test_affine_limits():
    m = np.arange(48.0).reshape(8, 6)
    u = np.linspace(0.1, 2, 48).reshape(8, 6)
    for a in (0.0, 3.2):
        for scale in (1.0, 0.0):
            z = u * scale
            pred, p = assemble(m, m + a + z, m + z, m + a, m + a - z)
            for key in ("odd", "centred"):
                np.testing.assert_allclose(pred[key], m + z, atol=1.0e-13)
            np.testing.assert_allclose(p["curve"], 0, atol=1.0e-13)
    with pytest.raises(ValueError):
        split(m, m.T, m, m)
