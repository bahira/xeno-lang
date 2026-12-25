#!/usr/bin/env python3
"""Tests for lib/xpv4py.py: the Python binding must match an exact numpy top-k.

Run: python tests/test_xpv4py.py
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

from lib import xpv4py  # noqa: E402


def exact_topk(keys, queries, k):
    scores = queries @ keys.T                      # (M, N)
    idx = np.argsort(-scores, axis=1)[:, :k]
    return idx, np.take_along_axis(scores, idx, axis=1)


class TestXpv4Py(unittest.TestCase):
    def test_exact_parity_clustered(self):
        rng = np.random.default_rng(7)
        centers = rng.standard_normal((20, 64)).astype(np.float32) * 3
        keys = centers[rng.integers(0, 20, 1280)] + 0.05 * rng.standard_normal((1280, 64)).astype(np.float32)
        queries = centers[rng.integers(0, 20, 16)] + 0.05 * rng.standard_normal((16, 64)).astype(np.float32)
        idx, score = xpv4py.search(keys, queries, k=8, pages=20)
        ref_idx, ref_score = exact_topk(keys, queries, 8)
        self.assertEqual(idx.shape, (16, 8))
        # indices exactly, scores within the proven f32 rounding bound
        np.testing.assert_array_equal(idx, ref_idx)
        np.testing.assert_allclose(score, ref_score, rtol=1e-4, atol=1e-4)

    def test_non_multiple_rows(self):
        rng = np.random.default_rng(3)
        keys = rng.standard_normal((130, 32)).astype(np.float32)
        queries = rng.standard_normal((5, 32)).astype(np.float32)
        idx, _ = xpv4py.search(keys, queries, k=4)
        ref_idx, _ = exact_topk(keys, queries, 4)
        np.testing.assert_array_equal(idx, ref_idx)

    def test_explicit_order(self):
        rng = np.random.default_rng(11)
        keys = rng.standard_normal((256, 16)).astype(np.float32)
        queries = rng.standard_normal((6, 16)).astype(np.float32)
        idx, _ = xpv4py.Index(keys, k=5, pages=4, order=np.arange(256)).search(queries)
        ref_idx, _ = exact_topk(keys, queries, 5)
        np.testing.assert_array_equal(idx, ref_idx)  # identity order still exact


if __name__ == "__main__":
    unittest.main(verbosity=2)
