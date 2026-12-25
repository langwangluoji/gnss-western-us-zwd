"""These checks require the tracked files only. Run with Python or pytest."""

import tempfile
import unittest
from pathlib import Path

import reproduce as audit


class Arithmetic(unittest.TestCase):
    def test_western(self):
        d = audit.western()
        self.assertEqual(d["daily_horizon"], 3)
        self.assertEqual(d["prefix_values"], 2296530)
        self.assertEqual(d["endpoints"]["D1-30"]["starts"], 195481)
        self.assertAlmostEqual(d["endpoints"]["D1-90"]["gain"], 0.1069681, 6)
        self.assertLess(d["endpoints"]["D31-90"]["interval"][0], 0)
        self.assertGreater(d["endpoints"]["D31-90"]["interval"][1], 0)

    def test_transfer(self):
        x = audit.networks()
        self.assertEqual(x["targets"], 608)
        self.assertEqual(x["regions"]["D1-90"]["positive_years"], 8)
        self.assertEqual(x["pacific"]["D1-90"]["positive_years"], 9)
        self.assertLess(max(x["late_gru"].values()), 0)
        r = audit.robustness()
        self.assertAlmostEqual(r["changes"]["D1-30"]["net_skill"], -0.014554, 5)

    def test_profiles_and_distributions(self):
        p = audit.profiles()
        self.assertEqual(p["accepted"], 32262)
        self.assertEqual(p["paired_launches"], 28086)
        self.assertAlmostEqual(p["western"]["D1-30"]["gain"], 0.442, 3)
        d = audit.dependence()
        self.assertEqual(d["count"], 152412)
        self.assertLess(d["coverage"]["shuffled"]["D1-90"], 0.50)
        self.assertGreater(d["coverage"]["historical"]["D1-90"], 0.85)

    def test_provenance(self):
        s = audit.snapshot()
        self.assertEqual(len(s["releases"]), 6)
        self.assertEqual(s["distinct_files"], 468)
        a = audit.records()
        self.assertEqual(a["prospective"]["sites"], 341)
        self.assertEqual(a["dois_with_product"], 347)

    def test_fail_closed(self):
        self.assertEqual(audit.consecutive([True, False, True]), 1)
        with self.assertRaises(audit.Disagreement):
            audit.close(float("nan"), 0, "num")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            f = p / "example"
            f.write_bytes(b"zero")
            h = audit.digest(b"zero")
            self.assertEqual(audit.checked_file(f, h, 4), 4)
            f.write_bytes(b"five")
            with self.assertRaises(audit.Disagreement):
                audit.checked_file(f, h, 4)
            f.write_bytes(b"hello\n")
            audit.text_digest(f, audit.digest(b"hello\r\n"))
            with self.assertRaises(audit.Disagreement):
                audit.text_digest(f, audit.digest(b"world\r\n"))
            with self.assertRaises(audit.Disagreement):
                audit.safe_path(p, "../file")


if __name__ == "__main__":
    unittest.main()
