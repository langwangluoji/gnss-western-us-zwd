"""CPU checks of paired starts, checkpoint recovery and the timing control."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch as t

import real_cost as cost
import real_train as fit
from real_models import BACKBONES, HERE, make
from test_real_models import inputs


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.set_num_threads(2)

    def test_pairing(self):
        for b in BACKBONES:
            one = fit.paired_start(b, 17)
            two = fit.paired_start(b, 42)
            self.assertNotEqual(one["augmented"], two["augmented"])
            self.assertEqual(fit.paired_start(b, 17), one)

    def test_pilot_resume(self):
        root = HERE.parents[2] / "artifacts/ground_field_v2/attention_field/real"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            dest = Path(tmp)
            arm = "111_C"
            part = dest / "pilot" / f"{arm}_17"
            part.mkdir(parents=True)
            (part / "done").touch()
            (part / "errors.npz").touch()
            (part / "log.jsonl").write_bytes(b'{"step": 1000}\n')
            state = dict(
                variant=arm, step=1000, net={}, opt={"lr": 0.001}, wait=0, best=6.0
            )
            t.save(state, part / "last.pt")
            record = dict(
                checkpoint=sha(part / "last.pt"), curve=sha(part / "log.jsonl")
            )
            trainer = SimpleNamespace(
                macro=lambda x: x, evaluate=lambda net: np.arange(7)
            )
            r = SimpleNamespace(DEST=dest, sha=sha, tr=trainer)
            folder = dest / part.name
            fit.resume_pilot(r, part.parent, arm, record)
            self.assertEqual(
                {p.name for p in folder.iterdir()}, {"log.jsonl", "last.pt"}
            )
            self.assertEqual(fit.resume_step(r, folder, arm, 26000), 1000)
            self.assertEqual(sha(folder / "last.pt"), record["checkpoint"])
            state["step"] = 2000
            t.save(state, folder / "last.pt")
            with (folder / "log.jsonl").open("ab") as f:
                f.write(b'{"step": 20')
            fit.resume_pilot(r, part.parent, arm, record)
            with patch.object(fit, "make_arm") as model:
                for _ in range(2):
                    self.assertEqual(fit.resume_step(r, folder, arm, 26000), 2000)
                model.assert_called_once_with(arm)
            rows = fit.curve(folder)
            self.assertEqual([x["step"] for x in rows], [1000, 2000])
            self.assertEqual(rows[-1]["score"], [0, 6])
            with (folder / "log.jsonl").open("a") as f:
                print(json.dumps(rows[-1]), file=f)
            with self.assertRaises(AssertionError):
                fit.resume_step(r, folder, arm, 26000)

    @t.no_grad()
    def test_repeated_cost_control(self):
        for seed in (17, 42):
            for i in range(4):
                self.assertEqual(
                    {cost.order(seed, j)[i] for j in range(4)}, set(cost.VARIANTS)
                )
        x, g, q, active, h = [a[:1] for a in inputs(max(cost.QUERIES))]
        for b in BACKBONES:
            net = make(b, "C")
            net.history_read.gate.normal_(0, 0.2)
            for n in cost.QUERIES:
                args = x, g, q[:, :n], active, h
                net.history_read.repeat_shared = False
                before = net(*args)
                self.assertEqual(before[0].shape, (1, n, 7))
                net.history_read.repeat_shared = True
                t.testing.assert_close(net(*args), before, atol=2e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
