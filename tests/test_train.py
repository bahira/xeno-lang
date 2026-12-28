#!/usr/bin/env python3
"""Training on the autodiff tape: examples/train_mlp.xl actually learns.

Builds and runs the example, parses the loss it prints, and asserts the final
loss is at least halved. A training loop that runs but does not reduce the loss
is the failure this catches (the forward alone would still print a number).

Run: python tests/test_train.py
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class TrainMLP(unittest.TestCase):
    def test_loss_halves(self):
        with tempfile.TemporaryDirectory(prefix="xl_train_mlp_") as td:
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "examples", "build.py"), "train_mlp", "--out", td],
                capture_output=True, text=True, cwd=ROOT,
            )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        m = re.search(r"train_mlp: loss ([\d.eE+-]+) -> ([\d.eE+-]+)", r.stdout)
        self.assertIsNotNone(m, r.stdout)
        first, last = float(m.group(1)), float(m.group(2))
        self.assertLess(last, 0.5 * first,
                        f"training did not halve the loss: {first} -> {last}")

    def test_spear_fast_loss_drops(self):
        with tempfile.TemporaryDirectory(prefix="xl_train_spear_") as td:
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "examples", "build.py"), "train_spear_fast", "--out", td],
                capture_output=True, text=True, cwd=ROOT,
            )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        m = re.search(r"train_spear_fast: loss ([\d.eE+-]+) -> ([\d.eE+-]+)", r.stdout)
        self.assertIsNotNone(m, r.stdout)
        first, last = float(m.group(1)), float(m.group(2))
        self.assertLess(last, 0.1 * first,
                        f"spear_fast training did not drop loss >= 10x: {first} -> {last}")


if __name__ == "__main__":
    unittest.main()
