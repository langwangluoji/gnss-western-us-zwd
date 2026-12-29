"""CPU-only checks on synthetic observations. No historical environments."""

import unittest

import numpy as np
import torch as t

from read_intervention import capture, combine, predict, summarize, temporal_rows
from real_models import BACKBONES, make
from test_real_models import inputs


class TestInterventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.set_num_threads(2)

    @t.no_grad()
    def test_same_weights(self):
        args = inputs()
        for b in BACKBONES:
            net = make(b, "D").eval()
            branch = net.history_read
            branch.gate.normal_(0, 0.15)
            initial = {k: v.clone() for k, v in net.state_dict().items()}
            base = make(b, "base").eval()
            base.load_state_dict({k: initial[k] for k in base.state_dict()})
            shared = make(b, "C").eval()
            shared.load_state_dict(initial)
            a = predict(net, args)
            c = predict(shared, args)
            self.assertEqual(set(c), {"normal", "zero_gate"})
            t.testing.assert_close(a["remove_condition"], c["normal"], atol=0, rtol=0)
            t.testing.assert_close(
                a["zero_gate"], base(*args)[0] * 45 + 80, atol=0, rtol=0
            )
            t.testing.assert_close(c["zero_gate"], a["zero_gate"], atol=0, rtol=0)
            valid = t.ones_like(a["normal"], dtype=t.bool)
            valid[:, 0] = False
            rows = temporal_rows(capture(net, args, a, valid))
            for row in rows:
                self.assertGreater(row["mean_tv"], 0)
                self.assertGreater(row["scalar_rms_mm"], 0)
                self.assertGreater(row["prediction_rms_mm"], 0)
                self.assertGreater(
                    row["explicit_rms_mm"], row["cache_discrepancy_rms_mm"]
                )
            self.assertEqual(rows[0]["records"], 16)
            self.assertEqual(rows[1]["records"], 96)
            with self.assertRaises(AssertionError):
                capture(
                    net,
                    args,
                    dict(a, remove_condition=a["remove_condition"] + 2),
                    valid,
                )
            self.assertFalse(branch.capture)
            self.assertFalse(hasattr(branch, "last_weights"))
            self.assertEqual(branch.variant, "D")
            t.testing.assert_close(initial, net.state_dict(), rtol=0, atol=0)

    @t.no_grad()
    def test_blocked_output(self):
        net = make("attention", "D").eval()
        args = inputs()
        result = predict(net, args)
        valid = t.ones_like(result["normal"], dtype=t.bool)
        row = temporal_rows(capture(net, args, result, valid))[0]
        self.assertGreater(row["mean_tv"], 0)
        self.assertGreater(row["scalar_rms_mm"], 0)
        self.assertEqual(row["prediction_rms_mm"], 0)
        self.assertEqual(row["explicit_rms_mm"], 0)
        self.assertEqual(row["cache_discrepancy_rms_mm"], 0)

    def test_macro_support(self):
        y = np.zeros((1, 2, 3, 7))
        y[:, :, 2] = np.nan
        y[:, 1, 1] = np.nan
        z = np.ones_like(y)
        z[:, :, 1] = 3
        z[:, :, 2] = 1e6
        pred = dict(normal=z, zero_gate=z + 1)
        first = summarize(z - y, y, pred, 2.0)
        second = summarize(z - y, y, dict(normal=z, zero_gate=z + 3), 4.0)
        for row in combine(first, second):
            self.assertEqual(row["gate_norm"], 3)
            self.assertEqual(row["normal_mm"], 2)
            self.assertEqual(row["changed_mm"], 4)
            self.assertEqual(row["delta_rmse_mm"], 2)
            self.assertAlmostEqual(row["prediction_rms_mm"], np.sqrt(5))
        with self.assertRaises(AssertionError):
            summarize(z - y + 1, y, pred, 2.0)


if __name__ == "__main__":
    unittest.main()
