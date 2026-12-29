"""Checks of orthogonal spatial summaries and paired contrasts, without checkpoints."""

import numpy as np
import pandas as pd

from paired_gain import MEANS, OUT, csv, estimates, expand, project


def test_partition_for_cross_products():
    rng = np.random.default_rng(2467)
    a, b = rng.normal(size=(2, 15, 8))
    forms = {
        k: (project(a, k) * project(b, k)).mean(-1)
        for k in ("point", "mean", "centered", "between", "pair")
    }
    np.testing.assert_allclose(forms["point"], forms["mean"] + forms["centered"])
    np.testing.assert_allclose(forms["centered"], forms["between"] + forms["pair"] / 4)
    flat = np.broadcast_to(a[:, 0:1], a.shape)
    for key in ("centered", "between", "pair"):
        np.testing.assert_allclose(project(flat, key), 0, atol=1e-15)
    opposite = np.tile([1.0, -1.0], 4)
    assert project(opposite, "mean")[0] == 0
    np.testing.assert_array_equal(project(opposite, "between"), 0)
    np.testing.assert_array_equal(project(opposite, "pair"), 2)


def test_complete_reconstruction_and_reversal():
    x = expand(csv("innovation/units.csv"), csv(MEANS.name))
    result = estimates(x)
    pd.testing.assert_frame_equal(result, csv(OUT.name), rtol=0, atol=1e-11)
    # A swap negates all contrasts against U, before interval construction.
    x.arm = x.arm.replace({"signed": "unsigned", "unsigned": "signed"})
    swapped = estimates(x)
    use = result.control == "unsigned"
    cols = ["estimate", "block", "spread", "seed17", "seed42"]
    np.testing.assert_allclose(
        result.loc[use, cols], -swapped.loc[use, cols], atol=1e-11
    )
    # Independently reproduce the joint band by resampling templates directly.
    raw = csv("innovation/units.csv")
    old = expand(raw, csv(MEANS.name))
    base = ["template", "backbone", "output", "h"]
    w = (
        old.groupby(base + ["arm"])[
            ["common", "excess", "useful", "alignment", "response"]
        ]
        .mean()
        .unstack()
    )
    signs = dict(
        gain=("excess", -1),
        conditional_mean=("common", -1),
        response_gain=("useful", 1),
        alignment_gain=("alignment", 2),
        energy_cost=("response", 1),
    )
    y = []
    for row in result.itertuples():
        c, k = signs[row.term]
        pane = w.xs((row.backbone, row.output, row.h), level=base[1:])
        y.append(k * (pane[c].signed - pane[c][row.control]).values)
    values = np.stack(y, 1)
    draws = np.random.default_rng(811091).integers(24, size=(4096, 24))
    diff = values[draws].mean(1) - values.mean(0)
    se = diff.std(axis=0, ddof=1)
    half = se * np.quantile(np.max(abs(diff) / se, axis=1), 0.95)
    np.testing.assert_allclose(result.estimate, values.mean(0), atol=1e-12)
    np.testing.assert_allclose(result.sim_hi - result.estimate, half, atol=1e-11)
    np.testing.assert_allclose(result.estimate - result.sim_lo, half, atol=1e-11)
