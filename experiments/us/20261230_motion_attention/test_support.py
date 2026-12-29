import numpy as np
from asynchronous import schedules
from reference_support import count, enumerate_lags


def test_visible_rectangles():
    for mask in [
        *schedules(955, 2).values(),
        *schedules(955, 3).values(),
        np.ones((16, 13), bool),
        np.random.default_rng(25).random((16, 13)) < 0.6,
    ]:
        direct = enumerate_lags(mask)
        vector = count(mask)
        assert all(vector[k] == v for k, v in direct.items())
    full = count(np.ones((16, 13), bool))
    assert full["retained"] == 1 and full["rectangles"] == 120 * (12 + 10 + 7)
    two = count(schedules(955, 2)["grouped"])
    assert two["rectangles"] == 24 and two["eligible"] == 0
    three = count(schedules(955, 3)["staggered"])
    assert three["products"] > 0 and three["retained"] == 0
