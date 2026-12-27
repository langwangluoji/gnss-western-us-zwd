"""Public checks of day rollover, matching, old state import and decision boundaries."""
import numpy as np
import pytest
import torch as t
from climate import START, Seasonal
from evaluate import standalone
from diagnostics import transfer
from headroom import nested
from verify_gpt3 import decision


def test_near_midnight():
    q = np.zeros((2, 8))
    truth = np.zeros((1, 2, 7))
    truth[0, 1] = np.nan
    table = np.array([[1., 100.], [2., 200.]])
    day = np.arange(48) // 24
    result = standalone((q, table, day), np.array([START + 22]), q, truth).iloc[0]
    assert result.n == result.sites == 1
    np.testing.assert_equal([result.now, result.h1, result.h2, result.h6], [1., 1., 2., 2.])
    assert result.future == 11/6
    with pytest.raises(AssertionError):
        standalone((q, table, day), np.array([START + 42]), q, truth)


def test_transfer():
    model = Seasonal(None)
    saved = model.state_dict()
    prior = {k:v for k, v in saved.items() if k != "strength"}
    assert transfer(model, prior, True).gain().item() == 0
    with pytest.raises(ValueError):
        transfer(model, prior, False)
    with pytest.raises(ValueError):
        transfer(model, {**prior, "extra": t.tensor(0.)}, True)
    prior.pop(next(iter(prior)))
    with pytest.raises(ValueError):
        transfer(model, prior, True)


def test_unmatched_layout_rejected():
    layouts = {f"{k}_{n}": list(range(n)) for k in range(3) for n in (91,182,363)}
    assert len(nested(layouts)) == 3
    layouts["2_91"][0] = 500
    with pytest.raises(AssertionError):
        nested(layouts)


def test_selection():
    assert decision(-.1, [-.05,-.15], -.00001, .05)
    assert not decision(-.099, [-.05,-.148], -.00001, .05)
    assert not decision(-.1, [0.,-.2], -.01, 0)
    assert not decision(-.1, [-.05,-.15], 0, 0)
    assert not decision(-.1, [-.05,-.15], -.01, .05001)
    with pytest.raises(AssertionError):
        decision(-.1, [-.05,-.15], np.nan, .01)
