"""Input windows, radial vector exchange and signs for the lag comparison."""

import numpy as np
import pytest
from velocity_age import section, physical, interchange, contrasts


def test_windows():
    raw = np.arange(-336, 1)
    seen = []
    for key in "CD":
        i, j, k = section(key)
        x = raw[i:j]
        assert len(x) == 313 and x[-1] == -k
        assert np.array_equal(x, np.arange(-312, 1) - k)
        seen.extend(x.tolist())
    assert set(seen) == set(raw)
    with pytest.raises(KeyError):
        section("A")


def test_angular_split():
    rng = np.random.default_rng(25)
    a, b = rng.normal(size=(2, 181, 7, 2))
    a[:5] = 0
    b[4:9] = 0
    c = interchange(a, b)
    d = interchange(physical(a), physical(b))
    np.testing.assert_allclose(physical(c), d, atol=5e-13)
    np.testing.assert_allclose(
        np.linalg.norm(d, axis=-1), np.linalg.norm(physical(b), axis=-1)
    )
    np.testing.assert_array_equal(c[:5], b[:5])
    np.testing.assert_allclose(interchange(a, a), a)
    np.testing.assert_allclose(a[..., 0] * c[..., 1], a[..., 1] * c[..., 0], atol=1e-12)
    assert np.all((a * c).sum(-1) >= 0)


def test_additive_scores():
    base = np.arange(10, dtype=float)
    r = contrasts(dict(F=base + 1, CC=base, CD=base + 3, DC=base + 5, DD=base + 8))
    for k, v in dict(
        total=8, direction=5, speed=3, interaction=0, shortened=-1
    ).items():
        np.testing.assert_allclose(r[k], v)


def test_interaction():
    a = contrasts(dict(F=0.0, CC=1.0, CD=2.0, DC=4.0, DD=8.0))
    assert a["total"] == 7 and a["direction"] == 4.5 and a["speed"] == 2.5
    assert a["interaction"] == 3
    for key, other in [("speed", "direction"), ("direction", "speed")]:
        suffix = "_" + other
        assert (
            a[key + "_if_old" + suffix] - a[key + "_if_current" + suffix]
            == a["interaction"]
        )
