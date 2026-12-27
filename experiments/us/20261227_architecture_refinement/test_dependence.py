from residual_pairs import within
import numpy as np


def test_pair_months():
    days = np.arange(21.)
    months = days // 7
    x = np.stack([days, days + months*100, -days])
    a = np.stack([x.T, -x.T])
    a[:, :2, 1] = np.nan
    r,n = within(a, np.array([0,0]), np.array([1,2]), months)
    np.testing.assert_allclose(r, [[1,-1],[1,-1]])
    np.testing.assert_array_equal(n,[14,21])
