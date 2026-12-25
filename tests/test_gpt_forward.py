#!/usr/bin/env python3
"""Full prefill and incremental KV-cache parity for the XL tiny GPT."""
import os
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    import pytest
    np = pytest.importorskip("numpy")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

SEQ, D, HEADS, HD, FF, VOCAB, LAYERS = 8, 32, 2, 16, 64, 32, 2
EMB = VOCAB * D
POS = EMB
BASE = POS + SEQ * D
LAYER_W = D + 4 * D * D + D + 2 * D * FF + FF * D
NORM = BASE + LAYERS * LAYER_W
LM = NORM + D
WT = LM + VOCAB * D


def make_weights():
    i = np.arange(WT, dtype=np.float32)
    return np.sin(i * np.float32(0.017)) * np.float32(0.3)


def reference(w, tokens):
    n_tokens = len(tokens)
    h = np.stack([
        w[tokens[s] * D:(tokens[s] + 1) * D]
        + w[POS + s * D:POS + (s + 1) * D]
        for s in range(n_tokens)
    ])

    def rmsnorm(x, goff):
        rs = np.sqrt((x * x).sum(axis=-1, keepdims=True) / D + 1e-6)
        return x / rs * w[goff:goff + D]

    def matvec(off, x, rows, cols):
        return (w[off:off + rows * cols].reshape(rows, cols) @ x.T).T

    for layer in range(LAYERS):
        b = BASE + layer * LAYER_W
        qoff = b + D
        koff = qoff + D * D
        voff = koff + D * D
        ooff = voff + D * D
        r2 = ooff + D * D
        goff = r2 + D
        uoff = goff + D * FF
        doff = uoff + D * FF

        n = rmsnorm(h, b)
        q = matvec(qoff, n, D, D)
        k = matvec(koff, n, D, D)
        v = matvec(voff, n, D, D)
        a = np.zeros_like(q)
        for hh in range(HEADS):
            ho = hh * HD
            scores = q[:, ho:ho + HD] @ k[:, ho:ho + HD].T * (1.0 / np.sqrt(HD))
            scores[np.triu_indices(n_tokens, 1)] = -np.inf
            scores -= scores.max(axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=1, keepdims=True)
            a[:, ho:ho + HD] = probs @ v[:, ho:ho + HD]

        h = h + matvec(ooff, a, D, D)
        n2 = rmsnorm(h, r2)
        gate = matvec(goff, n2, FF, D)
        up = matvec(uoff, n2, FF, D)
        gate = gate / (1.0 + np.exp(-gate)) * up
        h = h + matvec(doff, gate, D, FF)

    hn = rmsnorm(h[-1], NORM)
    return w[LM:LM + VOCAB * D].reshape(VOCAB, D) @ hn


class TestGptForward(unittest.TestCase):
    def test_prefill_and_kv_decode_match_numpy(self):
        src_path = os.path.join(ROOT, "examples", "tiny_gpt.xl")
        with open(src_path, encoding="utf-8") as fh:
            code, manifest = xlc.compile_source(fh.read())

        self.assertEqual([m["name"] for m in manifest], ["forward", "decode"])
        self.assertEqual([a["name"] for a in manifest[0]["args"]],
                         ["logits", "tokens", "length", "w", "k_cache", "v_cache"])
        self.assertEqual([a["name"] for a in manifest[1]["args"]],
                         ["logits", "token", "pos", "w", "k_cache", "v_cache"])

        driver = r"""
#include <stdio.h>
#include <math.h>
#include <string.h>
#include "out.c"
int main(void) {
  static float w[WT];
  static size_t tokens[SEQ];
  static float pkc[LAYERS][SEQ][D], pvc[LAYERS][SEQ][D];
  static float dkc[LAYERS][SEQ][D], dvc[LAYERS][SEQ][D];
  for (int i = 0; i < WT; ++i) w[i] = sinf((float)i * 0.017f) * 0.3f;
  for (int s = 0; s < SEQ; ++s) tokens[s] = (size_t)((s * 7 + 3) % VOCAB);

  for (size_t length = 1; length <= SEQ; ++length) {
    float prefill[VOCAB], decode[VOCAB];
    xl_forward(prefill, tokens, length, w, &pkc[0][0][0], &pvc[0][0][0]);
    memset(dkc, 0, sizeof(dkc));
    memset(dvc, 0, sizeof(dvc));
    for (size_t pos = 0; pos < length; ++pos)
      xl_decode(decode, tokens[pos], pos, w, &dkc[0][0][0], &dvc[0][0][0]);

    printf("P %zu", length);
    for (int v = 0; v < VOCAB; ++v) printf(" %.9g", prefill[v]);
    printf("\nD %zu", length);
    for (int v = 0; v < VOCAB; ++v) printf(" %.9g", decode[v]);
    printf("\n");

    if (length < SEQ) {
      float next[VOCAB];
      xl_decode(next, tokens[length], length, w, &pkc[0][0][0], &pvc[0][0][0]);
      printf("N %zu", length + 1);
      for (int v = 0; v < VOCAB; ++v) printf(" %.9g", next[v]);
      printf("\n");
    }
  }
  return 0;
}
"""
        with tempfile.TemporaryDirectory() as d:
            c_path = os.path.join(d, "out.c")
            drv = os.path.join(d, "drv.c")
            exe = os.path.join(d, "drv.exe" if os.name == "nt" else "drv")
            with open(c_path, "w", encoding="utf-8") as fh:
                fh.write(code)
            with open(drv, "w", encoding="utf-8") as fh:
                fh.write(driver)
            cmd = ["gcc", "-O2", "-std=c11", "-I", os.path.join(ROOT, "runtime"),
                   f"-DWT={WT}", f"-DSEQ={SEQ}", f"-DVOCAB={VOCAB}",
                   f"-DLAYERS={LAYERS}", f"-DD={D}", drv, "-lm", "-o", exe]
            built = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stderr)
            rows = {}
            for line in ran.stdout.splitlines():
                parts = line.split()
                rows[(parts[0], int(parts[1]))] = np.asarray(parts[2:], dtype=np.float64)

        w = make_weights().astype(np.float64)
        tokens = [(s * 7 + 3) % VOCAB for s in range(SEQ)]
        for length in range(1, SEQ + 1):
            ref = reference(w, tokens[:length])
            prefill = rows[("P", length)]
            decode = rows[("D", length)]
            scale = max(1.0, float(np.abs(ref).max()))
            self.assertLess(float(np.abs(prefill - ref).max()), 1e-3 * scale,
                            f"prefill mismatch at prefix {length}")
            self.assertLess(float(np.abs(decode - ref).max()), 1e-3 * scale,
                            f"cached decode mismatch at prefix {length}")
            self.assertEqual(int(np.argmax(prefill)), int(np.argmax(ref)))
            self.assertEqual(int(np.argmax(decode)), int(np.argmax(ref)))
            self.assertFalse(np.any(np.isnan(prefill)))
            self.assertFalse(np.any(np.isnan(decode)))
            if length < SEQ:
                next_ref = reference(w, tokens[:length + 1])
                next_logits = rows[("N", length + 1)]
                next_scale = max(1.0, float(np.abs(next_ref).max()))
                self.assertLess(float(np.abs(next_logits - next_ref).max()), 1e-3 * next_scale,
                                f"prefill cache continuation mismatch at prefix {length + 1}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
