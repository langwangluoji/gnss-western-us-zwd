"""Check the algebra and independently resample the post hoc four-cell contrast."""

import numpy as np

from law_transfer import BACKBONES, UNITS, contrasts, csv, summary


def test_additive_and_interacting_laws():
    # MM, MG, GM, GG: effects of training, evaluation, then both together.
    for cells, fit, evaluation, cross in [
        ((7, 7, 2, 2), 5, 0, 0),
        ((7, 2, 7, 2), 0, 5, 0),
        ((4, -4, -4, 4), 0, 0, 16),
        ((1, 3, -2, 7), -0.5, -5.5, 7),
    ]:
        d = contrasts(*cells)
        assert d["training_average"] == fit
        assert d["evaluation_average"] == evaluation
        assert d["interaction"] == cross
        assert fit + evaluation == cells[0] - cells[3]


def test_template_pairing_and_bands():
    units = csv(UNITS.name).sample(frac=1, random_state=54)
    table = summary(units).set_index(["backbone", "term"])
    arrays = []
    for b in BACKBONES:
        wide = units[units.backbone == b].pivot(
            index=["template", "seed"], columns=["fit", "test"], values="difference"
        )
        values = contrasts(*[wide[x, y] for x, y in ("MM", "MG", "GM", "GG")])
        arrays.extend(
            [v.groupby("template").mean().to_numpy() for v in values.values()]
        )
    x = np.stack(arrays, axis=1)
    indices = np.random.default_rng(931722).integers(len(x), size=(4096, len(x)))
    reps = x[indices].mean(axis=1)
    spread = reps.std(axis=0, ddof=1)
    m = x.mean(axis=0)
    q = np.quantile(np.abs((reps - m) / spread).max(axis=1), 0.95)
    np.testing.assert_allclose(
        table[["estimate", "sim_lo", "sim_hi"]],
        np.array([m, m - q * spread, m + q * spread]).T,
        rtol=0,
        atol=1e-11,
    )
