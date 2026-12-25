import numpy as np
import pandas as pd
from profile_example import choose


def test_nominal_hour_and_interval():
    table = pd.DataFrame(
        dict(
            nominal=pd.date_range("2019-05-01", periods=8),
            station=["S"] * 8,
            hour=np.arange(8) * 24,
            integral=[51, 50, 30, 31, 80, 81, 34, 39],
            igra500=[12.0, 11.2, 3.0, 5.0, 9.0, 4.0, 7.0, 10.0],
        )
    )
    ids, summary, (x, y) = choose(table, np.arange(8) + 10.0)
    assert ids == [2, 3]
    assert summary["paired"] == 4 and summary["both"] == 3
    assert summary["larger_than_column_gap"] == 2
    assert summary["outside_feasible_interval"] == 2
    np.testing.assert_allclose(summary["rms_lower_bound_mm"], np.sqrt(26 / 3))
    np.testing.assert_array_equal(x, [-1, 1, 1])
    np.testing.assert_allclose(y, [-0.8, 2, -5])
