"""GRU counterfactuals at unchanged weather dates and normalization."""

import itertools

import numpy as np

import transfer_setup  # noqa: F401  (import path for the frozen implementation)
from compare import windows
from state import state

LAGS = (365, 730, 1095, 1460, 1825)
SUBSETS = tuple(range(8))
GROUPS = ("issue", "days1_29", "days30_364")


def switch(f, alt, mask):
    """Context is not swapped. Bit 0, 1, 2 selects the corresponding current block."""
    assert mask in SUBSETS
    if mask == 7:
        return f
    assert np.array_equal(f["orig"], alt["orig"])
    segments = [(0, 1), (1, 6), (6, 10)]
    pieces = [
        (f if mask & 2**k else alt)["bank"][:, :, a:b]
        for k, (a, b) in enumerate(segments)
    ]
    return {
        **f,
        "bank": np.concatenate(pieces, axis=2),
        "tail": (f if mask & 1 else alt)["tail"],
    }


def weights():
    mat = np.zeros((3, 8))
    for order in itertools.permutations(range(3)):
        subset = 0
        for j in order:
            mat[j, subset] += 1.0 / 6
            subset += 2**j
            mat[j, subset] -= 1.0 / 6
    assert np.allclose(mat.sum(0), [1, 0, 0, 0, 0, 0, 0, -1])
    return mat


def member(model, f):
    assert "labels" not in f
    z = model.ensemble(f, "gru")
    return np.maximum(0.0, windows(f["mu"]) + windows(f["scale"]) * z)


def alternatives(f, z, recent, r, q, steps=LAGS):
    """No access to any outcomes. The oldest input is 2189 days before issue."""
    for delta in steps:
        alt = state(z, recent, r, q, f["orig"], int(f["cut"]), displacement=delta)
        for k in ["orig", "refs", "mu", "scale", "stations"]:
            np.testing.assert_array_equal(f[k], alt[k])
        yield delta, alt


def compact(model, f, z, recent, r, q):
    zero = {**f, "bank": np.zeros_like(f["bank"]), "tail": np.zeros_like(f["tail"])}
    yield "gru_zero", member(model, zero)
    prior = []
    for lag, alt in alternatives(f, z, recent, r, q):
        pred = member(model, switch(f, alt, 0))
        prior.append(pred)
        if lag == LAGS[0]:
            yield "gru_prev", pred
    yield "gru_history", np.mean(prior, axis=0, dtype="f8").astype("f4")
