"""Synthetic and published-table checks. No local error archives are required."""

import csv
import unittest

import numpy as np

from cross_seed import paired_products
from overlap import HERE, SOURCE, decompose, issue_weights, pooled


class OverlapTests(unittest.TestCase):
    def test_issue_weight_and_cosine(self):
        valid = np.array([[True, False, False], [True, True, True]])
        g = np.array([[1, np.nan, np.nan], [2, 2, 2]])[..., None]
        q = np.array([[2, np.nan, np.nan], [-1, -1, -1]])[..., None]
        errors = [np.zeros_like(g), g, q, g + q]
        terms, _ = decompose(errors, valid, False)
        stats = pooled(np.array([[0.5, 0.5], [1, 0]]), terms[:, 0])
        np.testing.assert_allclose(stats[:, [0, 1, 2, -1]], [[0, 0, 0, 0], [4, 4, 0, 1]])
        np.testing.assert_allclose(decompose(errors, valid, True)[0], 0)

    def test_nonadditive(self):
        a = np.array([1, -1]).reshape(1, 2, 1)
        terms, _ = decompose([a, 2*a, 3*a, 0*a], np.ones((1, 2), bool), True)
        np.testing.assert_allclose(terms[0, 0, :7], [-12, 4, -16, 1, 4, 16, -32])

    def test_cross_seed_within_height(self):
        g = np.array([[1., 2.], [3., 4.]])[..., None, None, None, None]
        q = np.array([[5., 6.], [7., 8.]])[..., None, None, None, None]
        a = g * 5
        result = paired_products([a, a+g, a+q], np.ones((1, 1), bool), False)
        np.testing.assert_allclose(result[..., 0].squeeze(), [[6, 10], [24, 28]])
        np.testing.assert_allclose(result[..., 2].squeeze(), [[36, 25], [64, 49]])

    def test_time_blocks(self):
        info = dict(days=14, draws=20, seed=123, issues_per_time_block=[2, 1])
        weights = issue_weights(np.array([1, 24*13, 24*14]), info)
        np.testing.assert_allclose(weights[0], 1/3)
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_array_equal(weights[:, 0], weights[:, 1])

    def test_public_tables(self):
        with (SOURCE / "development_projection_effects.csv").open() as f:
            source = {(r["direction"], r["lead"]): r for r in csv.DictReader(f)
                      if r["name"] == "GQ"}
        for name, n in (("summary", 36), ("cross_seed", 12)):
            groups = {}
            with (HERE / (name + ".csv")).open() as f:
                for row in csv.DictReader(f):
                    key = (row["direction"], row["lead"], row["H"], row.get("seed", "cross"))
                    groups.setdefault(key, {})[row["term"]] = float(row["estimate"])
                    if key[2:] == ("both", "both") and row["term"] == "interaction":
                        for col in ("estimate", "lo", "hi"):
                            self.assertAlmostEqual(float(row[col]), float(source[key[:2]][col]), 8)
            self.assertEqual(len(groups), n)
            for key, x in groups.items():
                if name == "summary":
                    dot = x["twice_gq"] / 2
                    self.assertAlmostEqual(x["interaction"], 2*dot + x["joint_minus_additive"], 8)
                    self.assertAlmostEqual(x["joint_minus_additive"], x["d2"] + x["twice_additive_d"], 8)
                else:
                    dot = x["gq"]
                    for term in ("g2", "q2"):
                        self.assertAlmostEqual(x[term], same[(*key[:3], "both")][term], 8)
                self.assertAlmostEqual(x["cosine"], dot / np.sqrt(x["g2"] * x["q2"]), 9)
            if name == "summary":
                same = groups


if __name__ == "__main__":
    unittest.main()
