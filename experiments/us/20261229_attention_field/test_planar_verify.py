"""Small CPU tests of the independent planar verifier. No artifacts required."""

import unittest

import planar_verify as v
import numpy as np
from planar_field import condition


class Verification(unittest.TestCase):
    def test_independent_oracle(self):
        bank = v.draw(np.random.default_rng(817), 4)
        grid = v.layout(81, "thin", "contiguous")
        sample = v.observe(grid, bank, 135, 18)
        check = v.oracle(grid, sample.obs, sample.direction)
        original = condition(grid, sample.obs, sample.direction)
        for k, x in (("conditional", original.mean), ("probabilities", original.direction_prob),
                     ("direction_known", original.known_direction),
                     ("point_variance", original.point_variance),
                     ("pair_variance", original.pair_variance)):
            v.close(check[k], x, k)
        v.close(check["conditional"], v.oracle(grid, sample.obs,
                np.zeros_like(sample.direction))["conditional"], "direction isolation")
        sample.obs[:, grid.mask] = np.nan
        with self.assertRaisesRegex(ValueError, "support"):
            v.oracle(grid, sample.obs, sample.direction)

    def test_factorial_contrasts(self):
        # Transformer: negative point, two discordant seeds on differences.
        # Graph: positive point and negative differences.
        x = np.zeros((2, 3, 2, 2, 4, 8, 2, 2, 5))
        x[..., 0, 0] = -3.
        x[..., 0, 0, 1:] = -4.
        x[..., 1, 0, 1:] = 1.
        x[..., 1, 0] = 1.
        x[..., 1, 1:] = -2.
        x[:, 2, 1, 0, ..., 1, 1] += 6
        x *= np.linspace(.8, 1.2, 8).reshape(1, 1, 1, 1, 1, 8, 1, 1, 1)
        main, secondary = v.inference(x)
        self.assertEqual((len(main), len(secondary)), (6, 32))
        np.testing.assert_allclose([a["delta_mse"] for a in main.values()],
                                   [-3, -1.5, 1, -1.875, -4, .375])
        self.assertEqual([a["support_benefit"] for a in main.values()],
                         [1, 0, 0, 1, "", ""])
        self.assertLess(main["attention_D-C", "difference"]["simultaneous_high"], 0)
        self.assertGreater(main["111_D-C", "point"]["simultaneous_low"], 0)
        self.assertAlmostEqual(secondary["cluster", "111", 60, 20]["interaction"], 6.)
        self.assertAlmostEqual(secondary["thin", "111", 60, 20]["interaction"], 0.)

    def test_reject_corrupt_or_missing_rows(self):
        row = dict(contrast="attention_D-C", endpoint="point", delta_mse="-2.1")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            v.Audit({"primary": [row, row]})
        check = v.Audit({"primary": [row]})
        with self.assertRaisesRegex(ValueError, "unchecked"):
            check.finish()
        with self.assertRaisesRegex(ValueError, "delta_mse"):
            check.compare("primary", ("attention_D-C", "point"), delta_mse=2.1)


if __name__ == "__main__":
    unittest.main()
