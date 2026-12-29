"""A non-mixture Gaussian law matching the full joint covariance, target included."""

import json
from itertools import product

import numpy as np
from scipy.linalg import cholesky

from world import (
    CASES,
    HERE,
    MEAN,
    OUT,
    VELOCITY,
    Sample,
    blocks,
    conditional,
    draw,
    filter_from,
    layout,
    reports,
    sha,
    training_cases,
)

BASE = OUT / "matched"
DESIGN = json.loads((HERE / "matched_design.json").read_bytes())


def joint(grid, sign):
    c, b, u = blocks(grid, VELOCITY * sign, visible=False)
    return np.block([[c, b.T], [b, u]])


def gaussian(grid, seed, n):
    # Keep clocks and base normal draws exactly paired with world.draw.
    rng = np.random.default_rng(seed)
    rng.choice([-1, 1])
    issue = np.repeat(rng.integers(410000, 430000, (n + 1) // 2, dtype=np.int64), 2)[:n]
    z = rng.standard_normal((n, 264))
    root = cholesky(0.5 * (joint(grid, 1) + joint(grid, -1)), lower=True)
    y = z @ root.T
    x = np.where(grid.mask, y[:, :208].reshape(n, 16, 13) + MEAN, np.nan)
    return Sample(
        x.astype("f4"),
        y[:, 208:].reshape(n, 8, 7) + MEAN,
        np.zeros(n, dtype=int),
        issue,
    )


def gaussian_training(seed, monitor=False):
    for j, (g, original) in enumerate(training_cases(seed, monitor)):
        batch = gaussian(g, [39591, seed, int(monitor), j], len(original.obs))
        np.testing.assert_array_equal(original.issue, batch.issue)
        np.testing.assert_array_equal(np.isfinite(original.obs), np.isfinite(batch.obs))
        yield g, batch


def matched_cases():
    for template, (geo, gap) in product(range(500, 524), CASES):
        g = layout(template, geo, gap)
        seed = [49015, template]
        m = draw(g, seed, 128)
        z = gaussian(g, seed, 128)
        np.testing.assert_array_equal(z.issue, m.issue)
        np.testing.assert_array_equal(np.isfinite(z.obs), np.isfinite(m.obs))
        _, _, _, post, linear, _, _, common = conditional(g, m.obs)
        # Independent construction from the visible marginal of the full joint.
        plus, minus = joint(g, 1), joint(g, -1)
        avg = (plus + minus) * 0.5
        mask = np.r_[g.mask.ravel(), np.ones(56, dtype=bool)]
        sub = avg[mask][:, mask]
        gaussian_opt = filter_from(sub[:-56, :-56], sub[-56:, :-56], sub[-56:, -56:])
        np.testing.assert_allclose(common.weights, gaussian_opt.weights, atol=1.0e-9)
        gp = gaussian_opt.mean(reports(g, z.obs))
        yield (template, geo, gap), g, ((m, post, linear), (z, gp, gp))


def fit_source(parent):
    return {
        **parent,
        **{
            n: sha(HERE / n)
            for n in ("matched_design.json", "matched_train.py", "matched_field.py")
        },
    }


def record(backbone, arm, seed):
    """Independent validation of the covariance-matched terminal model."""
    from fit_motion import STEPS, source

    folder = BASE / "synthetic" / f"{backbone}_{arm}_{seed}"
    spec = json.loads((folder / "lock.json").read_bytes())
    rec = json.loads((folder / "receipt.json").read_bytes())
    assert (spec["backbone"], spec["arm"], spec["seed"]) == (backbone, arm, seed)
    assert spec["source"] == fit_source(source())
    assert sha(folder / "lock.json") == rec["lock"]
    assert sha(folder / "last.pt") == rec["checkpoint"] and rec["updates"] == STEPS
    return folder, {**spec, **rec}
