"""A finite exact law and the separate role of an unrestricted network pass."""

import numpy as np
import pytest

from conditioning import MODES
from conditioning_design import describe


def test_finite_calibration():
    # Prior SD 5, two equiprobable posterior mean shifts ±3 with SD 4.
    x = np.zeros((len(MODES), 2, 2, 1, 1))
    x[:, 1] = 5
    i = MODES.index("field")
    x[i, 0, :, 0, 0] = [-3, 3]
    x[i, 1] = 4
    x[MODES.index("current"), 1, :, 0, 0] = [6, 4]
    out = {r["method"]: r for r in describe(x)}
    assert out["field"]["movement"] == out["field"]["variance_drop"] == 9
    assert out["field"]["mean_change"] == out["field"]["movement_minus_drop"] == 0
    assert out["current"]["fraction_increased"] == 0.5
    assert out["current"]["variance_drop"] == -1
    assert out["field"]["distance2_to_current"] == 9
    x[i, 1] = 5.01
    with pytest.raises(ArithmeticError):
        list(describe(x))
    x[i, 1] = np.nan
    with pytest.raises(ValueError):
        list(describe(x))
