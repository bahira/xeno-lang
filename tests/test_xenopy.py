#!/usr/bin/env python3
"""Round-trip and error-bound tests for lib/xenopy.py (the XENO codec binding).

The 9-bit block format is lossy by design. The documented bound is
err <= 2^(e-4) per weight, e = frexp exponent of its block's largest weight
(lib/xeno.xl, lib/xenopy.py) - about 1/8 of the block max. These tests check
that bound (and exactness for zeros), not bit equality.
Run: python tests/test_xenopy.py
"""
import os
import sys
import unittest

try:
    import numpy as np
except ImportError:
    import pytest
    np = pytest.importorskip("numpy")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from lib import xenopy  # noqa: E402


def block_bound(x, b=8):
    """2^(e-4) per block, e = frexp exponent of the block max."""
    x = np.asarray(x, np.float32).ravel()
    if x.size == 0:
        return np.zeros(0, np.float32)
    pad = (-x.size) % b
    xb = np.concatenate([x, np.zeros(pad, np.float32)]).reshape(-1, b)
    m = np.abs(xb).max(axis=1)
    _, e = np.frexp(m.astype(np.float32))
    return np.repeat(np.ldexp(np.ones_like(m), (e - 4).astype(np.int32)), b)[: x.size]


class TestXenoPy(unittest.TestCase):
    def roundtrip(self, x):
        x = np.asarray(x, np.float32)
        back = xenopy.decode(xenopy.encode(x), x.size)
        err = np.abs(back - x)
        bound = block_bound(x)
        detail = "" if err.size == 0 else f"max err {err.max()} > bound {bound.max()}"
        self.assertTrue(np.all(err <= bound), detail)
        return back, err, bound

    def test_sizes(self):
        rng = np.random.default_rng(0)
        for n in (0, 1, 7, 8, 32767, 32768, 65536):
            x = rng.standard_normal(n).astype(np.float32) * 3
            back, err, bound = self.roundtrip(x)
            self.assertEqual(back.shape, (n,))
            self.assertEqual(len(xenopy.encode(x)), max(1, -(-n // xenopy.N)) * xenopy.ENC_N)

    def test_zeros_exact(self):
        x = np.zeros(32768, np.float32)
        back, _, _ = self.roundtrip(x)
        self.assertTrue(np.all(back == 0))

    def test_error_is_real(self):
        # the codec is lossy: a dense random block must not round-trip exactly
        x = np.random.default_rng(1).standard_normal(32768).astype(np.float32)
        _, err, _ = self.roundtrip(x)
        self.assertGreater(err.max(), 0)

    def test_block_boundary(self):
        # one huge weight sets the block max for its 8-weight block only
        x = np.ones(32, np.float32) * 1e-3
        x[8] = 1.0
        _, err, bound = self.roundtrip(x)
        self.assertTrue(np.all(err[8:16] <= bound[8:16]))

    def test_long_tail_under_block_max(self):
        # a weight more than 7 octaves below the block max clamps at delta 7:
        # it decodes near the smallest representable level, inside the bound
        x = np.full(8, 1.0, np.float32)
        x[0] = 1e-6
        back, err, bound = self.roundtrip(x)
        self.assertGreater(back[0], 0.0)
        self.assertLessEqual(err[0], bound[0])

    def test_dynamic_range(self):
        # adversarial magnitudes: every weight inside its block's bound
        rng = np.random.default_rng(7)
        x = (rng.standard_normal(32768) * 10.0 ** rng.uniform(-6, 6, 32768)).astype(np.float32)
        x[::8] = (10.0 ** rng.uniform(-2, 2, 4096)).astype(np.float32)
        self.roundtrip(x)

    def test_rejects_non_finite(self):
        for bad in (np.inf, -np.inf, np.nan):
            x = np.ones(16, np.float32)
            x[3] = bad
            with self.assertRaises(ValueError):
                xenopy.encode(x)

    def test_decode_rejects_bad_length(self):
        with self.assertRaises(ValueError):
            xenopy.decode(b"\0" * (xenopy.ENC_N + 1), 1)

    def test_decode_rejects_too_many_values(self):
        with self.assertRaises(ValueError):
            xenopy.decode(xenopy.encode(np.zeros(32768, np.float32)), 32769)


if __name__ == "__main__":
    unittest.main(verbosity=2)
