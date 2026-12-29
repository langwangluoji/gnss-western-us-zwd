from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import block_diag
from asynchronous import schedules, rectangles, assess, posterior
from world import layout, draw


def test_margins_and_rectangles():
    for k in range(700, 724):
        for n in [2, 3]:
            grouped, staggered = schedules(k, n).values()
            assert rectangles(grouped)["all_rectangles"] == 24 * (n * (n - 1) // 2)
            assert rectangles(staggered)["all_rectangles"] == 0
            assert np.all(grouped.sum(1) == n)
            assert (grouped & staggered).sum() >= 16
            assert np.max(grouped.sum(0)) == 4


@pytest.mark.parametrize("n", [2, 3])
def test_scores_and_nulls(n):
    base = layout(610, "open", "block")
    gs = [replace(base, mask=m) for m in schedules(610, n).values()]
    for j, g in enumerate(gs):
        y = draw(g, [811], 80)
        r, _ = assess(g, y, n)
        assert r["raw_gain"] > 0 and r["raw_accuracy"] > 0.5
        if j or n == 2:
            assert r["evidence_rms"] < 1e-12
        else:
            assert r["evidence_rms"] > 1e-7
        z = np.zeros(2)
        v, _ = assess(g, draw(g, [999], 80, z), n, z)
        assert v["raw_gain"] < 1e-18 and v["demeaned_gain"] < 1e-18
        moved = replace(g, q=g.q + [10, 0])
        q, _ = assess(moved, y, n)
        assert q["raw_accuracy"] == r["raw_accuracy"] and q["raw_gain"] != r["raw_gain"]


def test_projection_condition():
    # The third coordinate is independent of the target and sign.
    parts = [
        (
            block_diag([[1, s * 0.35], [s * 0.35, 1]], 1.0),
            np.array([[s * 0.15, 0.1, 0]]),
        )
        for s in (1, -1)
    ]
    y = np.random.default_rng(900).normal(size=(80, 3))
    eye = np.eye(3)
    p, _, m = posterior(parts, y, eye)
    full = np.vstack(m)
    assert np.linalg.matrix_rank(full) == 2 and not full[:, 2].any()
    for T, ok in [(eye[:2], True), (eye[1:], False)]:
        compressed = posterior(parts, y, T)[0]
        assert np.allclose(p, compressed) == ok
        assert np.allclose(full, full @ T.T @ T) == ok
