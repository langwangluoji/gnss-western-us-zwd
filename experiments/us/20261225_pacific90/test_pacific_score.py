import numpy as np
import pytest
from pacific_frame import PERIOD, RAW
from pacific_issue import Case, METHODS
from pacific_lock import SEAL
from pacific_inputs import observations, guard
from pacific_ci import timeline, contiguous_one, sample, TESTS
from pacific_score import attribution, processing
from verification import Panel


class Mock(Panel):
    def __init__(self, year):
        c = Case("japan", year)
        rng = np.random.default_rng(17)
        n = len(c.orig)
        y = np.tile(np.array([75.0, 100.0, 125.0]), (n + 90, 1))
        y[18:23, 0] = np.nan
        y[:300, 2] = np.nan
        self.predictions = {}
        for i, m in enumerate(METHODS):
            v = np.tile(np.asarray([75.0, 100.0, 125.0])[None, :, None], (n, 1, 90))
            self.predictions[m] = v + rng.normal(0, 1, size=v.shape) + i
        frame = dict(names=np.array(["Q1", "Q2", "Q3"]), origins=c.orig)
        super().__init__(c, length="full", synthetic=(frame, {}, y))

    @property
    def methods(self):
        return METHODS

    def pred(self, k):
        return self.predictions[k]


def test_full_year():
    p = Mock(2020)
    assert p.n == 366 and p.yday.shape == (366, 3, 90)
    assert p.keep()[:, 2].sum() == 0
    out, count = processing(p)
    assert count["sites"] == 2 and count["records"] == 732
    assert out[1].stop.max() == 90 and len(out[2]) == 90 * len(METHODS)
    u = attribution(p)
    assert len(u) == 25
    np.testing.assert_allclose(u.cross - u.cost, u.mse_gain, atol=1.0e-7)


def test_global_draws():
    w = timeline(123)
    assert np.array_equal(np.concatenate(w, axis=1).sum(1), np.full(123, 3287))
    assert len(w) == len(PERIOD)
    p = Mock(2022)
    v = np.ones((2, p.n))
    v[1] = 0
    m, obs = contiguous_one(p, v, TESTS)
    assert np.array_equal(m, np.array([[1.0], [0.0]]))
    a, b = sample(p, TESTS, "cpu", 90, False, reps=12)
    np.testing.assert_allclose(a, obs[0], atol=1.0e-10)
    assert b.shape == (12, 2) and np.isfinite(b).all()
    assert np.all(a < 0)


def test_target_gate():
    if SEAL.exists():
        pytest.skip("Authenticated pre-release test only.")
    with pytest.raises(RuntimeError, match="closed"):
        observations("west", 2017)
    with pytest.raises(RuntimeError, match="closed"):
        guard("target")
    with pytest.raises(ValueError):
        guard("raw")
    assert not (RAW / "results").exists()
