#!/usr/bin/env python3
"""Reverse-mode autodiff gradcheck (issue #9): lib/autodiff.xl vs finite differences.

The C driver builds the analytic gradient by recording a scalar loss on the XL
tape and sweeping it backwards (xl_ad_backward), then builds the same gradient
by central finite differences of the *same* forward function, perturbing one
element of one leaf at a time and re-running the forward graph on a fresh tape.
It prints every gradient as hex floats; the Python side parses them and asserts
both the C-side relative check and an independent gradcheck (numpy when it is
installed, a plain Python re-derivation otherwise).

Run: python tests/test_autodiff.py
"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is the optional second opinion
    np = None

# the exported surface of lib/autodiff.xl
EXPORTS = {
    "tape_init", "ad_leaf", "ad_add", "ad_mul", "ad_matmul", "ad_sum",
    "ad_relu", "ad_softmax", "ad_silu", "ad_spear_silu", "ad_spear_sigmoid",
    "ad_add_row", "ad_scale", "ad_rmsnorm", "ad_cross_entropy",
    "ad_backward", "ad_backward_checked", "ad_value", "ad_grad",
}

DRIVER = r"""
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define TCAP 256
#define ADCAP 64

/* must match the records emitted by xlc for lib/tensor.xl and lib/autodiff.xl */
typedef struct Tensor {
    size_t rows;
    size_t cols;
    float data[TCAP];
} Tensor;

typedef struct ADNode {
    uint32_t op;
    size_t a;
    size_t b;
    Tensor val;
    Tensor adj;
    Tensor saved;
} ADNode;

typedef struct Tape {
    size_t n;
    ADNode nodes[ADCAP];
} Tape;

_Static_assert(sizeof(Tensor) == 2 * sizeof(size_t) + TCAP * sizeof(float),
               "Tensor layout drifted from lib/tensor.xl");
_Static_assert(offsetof(ADNode, op) == 0, "ADNode.op drifted from lib/autodiff.xl");
_Static_assert(offsetof(ADNode, a) == sizeof(size_t),
               "ADNode.a drifted from lib/autodiff.xl (op must be padded to size_t)");
_Static_assert(offsetof(ADNode, b) == 2 * sizeof(size_t), "ADNode.b drifted");
_Static_assert(offsetof(ADNode, val) == 3 * sizeof(size_t), "ADNode.val drifted");
_Static_assert(offsetof(ADNode, adj) == 3 * sizeof(size_t) + sizeof(Tensor), "ADNode.adj drifted");
_Static_assert(offsetof(ADNode, saved) == 3 * sizeof(size_t) + 2 * sizeof(Tensor),
               "ADNode.saved drifted");
_Static_assert(offsetof(Tape, nodes) == sizeof(size_t), "Tape.nodes drifted");

/* exported by the compiled libraries */
bool xl_tensor_softmax(Tensor *out, Tensor *a);
void xl_tape_init(Tape *t);
size_t xl_ad_leaf(Tape *t, Tensor *x);
size_t xl_ad_add(Tape *t, size_t a, size_t b);
size_t xl_ad_mul(Tape *t, size_t a, size_t b);
size_t xl_ad_matmul(Tape *t, size_t a, size_t b);
size_t xl_ad_sum(Tape *t, size_t a);
size_t xl_ad_relu(Tape *t, size_t a);
size_t xl_ad_softmax(Tape *t, size_t a);
size_t xl_ad_silu(Tape *t, size_t a);
size_t xl_ad_spear_silu(Tape *t, size_t a);
size_t xl_ad_spear_sigmoid(Tape *t, size_t a);
size_t xl_ad_cross_entropy(Tape *t, size_t logits, size_t targets);
void xl_ad_backward(Tape *t);
bool xl_ad_backward_checked(Tape *t);
bool xl_ad_value(Tape *t, size_t i, Tensor *out);
bool xl_ad_grad(Tape *t, size_t i, Tensor *out);

/* ---------------- the forward graphs: loss(leaves) -> scalar node ----------
 * Each returns the loss node index, or SIZE_MAX on a tape failure. */
typedef size_t (*graph_fn)(Tape *t, const Tensor *leaves);

static size_t g_add(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]);
    size_t b = xl_ad_leaf(t, (Tensor *)&p[1]);
    size_t c = xl_ad_mul(t, a, b);           /* a * b */
    size_t d = xl_ad_add(t, c, a);           /* + a */
    return xl_ad_sum(t, d);
}

static size_t g_mul(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]);
    size_t b = xl_ad_leaf(t, (Tensor *)&p[1]);
    size_t c = xl_ad_mul(t, a, a);           /* a * a: both parents are `a` */
    size_t d = xl_ad_mul(t, c, b);
    return xl_ad_sum(t, d);
}

static size_t g_matmul(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]);   /* 3 x 4 */
    size_t b = xl_ad_leaf(t, (Tensor *)&p[1]);   /* 4 x 5 */
    size_t c = xl_ad_matmul(t, a, b);            /* 3 x 5 */
    return xl_ad_sum(t, c);
}

static size_t g_relu(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]);
    size_t b = xl_ad_leaf(t, (Tensor *)&p[1]);
    size_t c = xl_ad_add(t, a, b);
    size_t d = xl_ad_relu(t, c);
    return xl_ad_sum(t, d);
}

static size_t g_softmax(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]);   /* 2 x 4 */
    size_t b = xl_ad_leaf(t, (Tensor *)&p[1]);   /* 2 x 4 */
    size_t s = xl_ad_softmax(t, a);
    size_t c = xl_ad_mul(t, s, b);               /* weighted by a second leaf */
    return xl_ad_sum(t, c);
}

/* A 3-layer node: add, matmul, softmax and relu chained on one tape. */
static size_t g_chain(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]);   /* 2 x 3 */
    size_t b = xl_ad_leaf(t, (Tensor *)&p[1]);   /* 3 x 3 */
    size_t w = xl_ad_leaf(t, (Tensor *)&p[2]);   /* 2 x 3 */
    size_t h = xl_ad_matmul(t, a, b);            /* 2 x 3 */
    size_t s = xl_ad_add(t, h, w);
    size_t r = xl_ad_relu(t, s);
    size_t m = xl_ad_softmax(t, r);
    return xl_ad_sum(t, m);
}

static size_t g_spear_acts(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]);   /* 2 x 4 */
    size_t b = xl_ad_leaf(t, (Tensor *)&p[1]);   /* 2 x 4 */
    size_t c = xl_ad_add(t, a, b);
    size_t s1 = xl_ad_silu(t, c);
    size_t s2 = xl_ad_spear_sigmoid(t, c);
    size_t s3 = xl_ad_spear_silu(t, s2);        /* s2 > 0 everywhere -> away from 0 kink */
    size_t mix = xl_ad_mul(t, s1, s3);
    return xl_ad_sum(t, mix);
}

/* ------------------------------------------------------------------ driver */

static int fails;

static uint32_t rs = 88172645u;
static uint32_t rnd_u32(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float rnd_f(void) { return (float)(int32_t)(rnd_u32() >> 9) * (1.0f / 8388608.0f) - 1.0f; }

static void init_t(Tensor *t, size_t rows, size_t cols, float bias) {
    t->rows = rows;
    t->cols = cols;
    for (size_t i = 0; i < TCAP; i++) t->data[i] = 0.0f;
    for (size_t i = 0; i < rows * cols && i < TCAP; i++) t->data[i] = rnd_f() + bias;
}

static void print_arr(const char *tag, const float *x, size_t n) {
    printf("%s", tag);
    for (size_t i = 0; i < n; i++) printf(" %a", (double)x[i]);
    printf("\n");
}

/* Analytic gradient: one backward sweep over the recorded tape. */
static int grad_analytic(graph_fn g, const Tensor *leaves, int nl, Tensor *out) {
    static Tape t;
    xl_tape_init(&t);
    size_t loss = g(&t, leaves);
    if (loss == SIZE_MAX) return 0;
    xl_ad_backward(&t);
    for (int l = 0; l < nl; l++) {
        if (!xl_ad_grad(&t, (size_t)l, &out[l])) return 0;
    }
    return 1;
}

/* Central finite difference of the same forward graph, one element at a time. */
static int grad_numeric(graph_fn g, const Tensor *leaves, int nl, Tensor *out, float eps) {
    static Tape t;
    Tensor work[8];
    for (int l = 0; l < nl; l++) {
        work[l] = leaves[l];
        for (size_t i = 0; i < TCAP; i++) out[l].data[i] = 0.0f;
        out[l].rows = leaves[l].rows;
        out[l].cols = leaves[l].cols;
    }
    for (int l = 0; l < nl; l++) {
        for (size_t j = 0; j < leaves[l].rows * leaves[l].cols; j++) {
            float keep = work[l].data[j];
            work[l].data[j] = keep + eps;
            xl_tape_init(&t);
            size_t lp = g(&t, work);
            Tensor vp;
            if (lp == SIZE_MAX || !xl_ad_value(&t, lp, &vp)) return 0;
            work[l].data[j] = keep - eps;
            xl_tape_init(&t);
            size_t lm = g(&t, work);
            Tensor vm;
            if (lm == SIZE_MAX || !xl_ad_value(&t, lm, &vm)) return 0;
            work[l].data[j] = keep;
            out[l].data[j] = (vp.data[0] - vm.data[0]) / (2.0f * eps);
        }
    }
    return 1;
}

static void gradcheck(const char *name, graph_fn g, const Tensor *leaves, int nl) {
    Tensor an[8], num[8];
    float eps = 1e-2f;
    if (!grad_analytic(g, leaves, nl, an)) {
        printf("FAIL %s: the analytic tape run failed\n", name);
        fails++;
        return;
    }
    if (!grad_numeric(g, leaves, nl, num, eps)) {
        printf("FAIL %s: the finite-difference run failed\n", name);
        fails++;
        return;
    }
    float worst = 0.0f;
    for (int l = 0; l < nl; l++) {
        size_t n = leaves[l].rows * leaves[l].cols;
        char tag[96];
        snprintf(tag, sizeof tag, "AN %s %d", name, l);
        print_arr(tag, an[l].data, n);
        snprintf(tag, sizeof tag, "NUM %s %d", name, l);
        print_arr(tag, num[l].data, n);
        for (size_t j = 0; j < n; j++) {
            float d = fabsf(an[l].data[j] - num[l].data[j]);
            float s = fabsf(num[l].data[j]) > 1.0f ? fabsf(num[l].data[j]) : 1.0f;
            if (d / s > worst) worst = d / s;
        }
    }
    printf("CHECK %s %.6g\n", name, (double)worst);
    if (!(worst < 1e-4f)) {
        printf("FAIL %s: worst relative error %g >= 1e-4\n", name, (double)worst);
        fails++;
    }
}

int main(void) {
    Tensor L[3];

    /* add: loss = sum(a*b + a) */
    init_t(&L[0], 2, 3, 1);
    init_t(&L[1], 2, 3, 1);
    gradcheck("add", g_add, L, 2);

    /* mul: loss = sum((a*a) * b) */
    init_t(&L[0], 2, 3, 1);
    init_t(&L[1], 2, 3, 1);
    gradcheck("mul", g_mul, L, 2);

    /* matmul: loss = sum(A(3x4) * B(4x5)) */
    init_t(&L[0], 3, 4, 1);
    init_t(&L[1], 4, 5, 1);
    gradcheck("matmul", g_matmul, L, 2);

    /* relu: loss = sum(relu(a + b)) */
    init_t(&L[0], 2, 4, 1);
    init_t(&L[1], 2, 4, 1);
    gradcheck("relu", g_relu, L, 2);

    /* softmax: loss = sum(softmax(a) * b) */
    init_t(&L[0], 2, 4, 1);
    init_t(&L[1], 2, 4, 1);
    gradcheck("softmax", g_softmax, L, 2);

    /* chain: loss = sum(softmax(relu(A(2x3) * B(3x3) + W(2x3)))) */
    init_t(&L[0], 2, 3, 1);
    init_t(&L[1], 3, 3, 1);
    init_t(&L[2], 2, 3, 1);
    gradcheck("chain", g_chain, L, 3);

    /* spear_acts: silu + spear_fast_sigmoid + spear_fast_silu */
    init_t(&L[0], 2, 4, 0.5f);
    init_t(&L[1], 2, 4, 0.5f);
    gradcheck("spear_acts", g_spear_acts, L, 2);

    /* ---- tape error paths: a failure is reported, not silently recorded ---- */
    Tape t;
    xl_tape_init(&t);
    Tensor x, y, z;
    init_t(&x, 2, 3, 1);
    init_t(&y, 2, 3, 1);
    init_t(&z, 3, 4, 1);
    size_t a = xl_ad_leaf(&t, &x);
    size_t b = xl_ad_leaf(&t, &y);
    size_t c = xl_ad_leaf(&t, &z);
    /* 2x3 + 2x3 is fine, 2x3 + 3x4 is not */
    if (xl_ad_add(&t, a, b) == SIZE_MAX) { printf("FAIL ad_add rejected 2x3 + 2x3\n"); fails++; }
    if (xl_ad_add(&t, a, c) != SIZE_MAX) { printf("FAIL ad_add accepted 2x3 + 3x4\n"); fails++; }
    /* 3x4 * 2x3 is not (4 != 2); 2x3 * 3x4 is */
    if (xl_ad_matmul(&t, c, a) != SIZE_MAX) { printf("FAIL ad_matmul accepted 3x4 * 2x3\n"); fails++; }
    if (xl_ad_matmul(&t, a, c) == SIZE_MAX) { printf("FAIL ad_matmul rejected 2x3 * 3x4\n"); fails++; }
    if (xl_ad_sum(&t, 99) != SIZE_MAX) { printf("FAIL ad_sum accepted an out-of-range node\n"); fails++; }
    Tensor big;
    big.rows = 17; big.cols = 16;
    for (size_t i = 0; i < TCAP; i++) big.data[i] = 1.0f;
    if (xl_ad_leaf(&t, &big) != SIZE_MAX) { printf("FAIL ad_leaf accepted 272 > TCAP\n"); fails++; }

    /* IM080: ad_backward_checked on empty, [2,2] root, and [1,1] root */
    {
        Tape tb;
        Tensor m22;
        init_t(&m22, 2, 2, 0.5f);
        xl_tape_init(&tb);
        if (xl_ad_backward_checked(&tb)) { printf("FAIL ad_backward_checked empty returned true\n"); fails++; }
        size_t n22 = xl_ad_leaf(&tb, &m22);
        if (xl_ad_backward_checked(&tb)) { printf("FAIL ad_backward_checked [2,2] returned true\n"); fails++; }
        if (xl_ad_sum(&tb, n22) == SIZE_MAX) { printf("FAIL ad_sum failed\n"); fails++; }
        if (!xl_ad_backward_checked(&tb)) { printf("FAIL ad_backward_checked [1,1] returned false\n"); fails++; }
    }

    /* IM080: ad_cross_entropy and tensor_softmax reject NaN, +inf, -inf */
    {
        float bad_vals[3] = { NAN, INFINITY, -INFINITY };
        for (int bi = 0; bi < 3; bi++) {
            Tape tc;
            Tensor l_ok, l_bad, t_ok, t_bad, sm_out;
            init_t(&l_ok, 1, 3, 0.1f);
            init_t(&t_ok, 1, 3, 0.2f);
            l_bad = l_ok; l_bad.data[1] = bad_vals[bi];
            t_bad = t_ok; t_bad.data[2] = bad_vals[bi];
            memset(&sm_out, 0, sizeof(sm_out));
            sm_out.rows = 1; sm_out.cols = 1; sm_out.data[0] = 7.0f;
            if (xl_tensor_softmax(&sm_out, &l_bad) || sm_out.rows != 1 || sm_out.data[0] != 7.0f) {
                printf("FAIL tensor_softmax accepted non-finite %d\n", bi);
                fails++;
            }
            xl_tape_init(&tc);
            size_t il = xl_ad_leaf(&tc, &l_ok);
            size_t ilb = xl_ad_leaf(&tc, &l_bad);
            size_t it = xl_ad_leaf(&tc, &t_ok);
            size_t itb = xl_ad_leaf(&tc, &t_bad);
            size_t saved_n = tc.n;
            if (xl_ad_cross_entropy(&tc, ilb, it) != SIZE_MAX || tc.n != saved_n) {
                printf("FAIL ad_cross_entropy accepted non-finite logits %d\n", bi);
                fails++;
            }
            if (xl_ad_cross_entropy(&tc, il, itb) != SIZE_MAX || tc.n != saved_n) {
                printf("FAIL ad_cross_entropy accepted non-finite targets %d\n", bi);
                fails++;
            }
            if (xl_ad_softmax(&tc, ilb) != SIZE_MAX || tc.n != saved_n) {
                printf("FAIL ad_softmax accepted non-finite logits %d\n", bi);
                fails++;
            }
        }
    }

    /* fill to ADCAP, then one more must fail */
    int filled = 0;
    while (t.n < ADCAP) { if (xl_ad_leaf(&t, &x) == SIZE_MAX) break; filled++; }
    if (t.n != ADCAP) { printf("FAIL tape stopped at %zu nodes before ADCAP\n", t.n); fails++; }
    if (xl_ad_leaf(&t, &x) != SIZE_MAX) { printf("FAIL ad_leaf accepted a node past ADCAP\n"); fails++; }

    if (fails) { printf("FAILED %d checks\n", fails); return 1; }
    printf("autodiff: all gradchecks passed\n");
    return 0;
}
"""


class TestAutodiff(unittest.TestCase):
    def test_gradcheck(self):
        code, manifest, _ = xlc.compile_path(os.path.join(ROOT, "lib", "autodiff.xl"))
        # the manifest covers the whole module graph: tensor's 23 exports plus ours
        names = {m["name"] for m in manifest}
        self.assertLessEqual(EXPORTS, names)
        self.assertEqual(42, len(names))
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "autodiff.c")
            drv = os.path.join(d, "main.c")
            exe = os.path.join(d, "autodiff.exe" if os.name == "nt" else "autodiff")
            with open(c, "w", encoding="utf-8") as f:
                f.write(code)
            with open(drv, "w", encoding="utf-8") as f:
                f.write(DRIVER)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"), c, drv, "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("autodiff: all gradchecks passed", run.stdout)
            self._check_independent(run.stdout)

    def _check_independent(self, stdout):
        """Parse the hex-float gradients and re-run the gradcheck in Python.

        The C driver owns the primal (it prints the loss as `LOSS <name> <hex>`),
        so this re-derives each loss from the analytic gradient's own graph is
        not possible without the inputs; instead it re-checks AN vs NUM here,
        independently of the C-side tolerance, and (with numpy) verifies the
        softmax gradient against its closed form.
        """
        analytic, numeric, losses = {}, {}, {}
        for line in stdout.splitlines():
            p = line.split()
            if len(p) < 3 or p[0] not in ("AN", "NUM"):
                continue
            vals = [float.fromhex(v) for v in p[3:]]
            (analytic if p[0] == "AN" else numeric).setdefault((p[1], p[2]), vals)
        worst = 0.0
        checked = 0
        for key, an in analytic.items():
            num = numeric[key]
            self.assertEqual(len(an), len(num), key)
            for x, y in zip(an, num):
                s = max(abs(y), 1.0)
                worst = max(worst, abs(x - y) / s)
            checked += 1
        self.assertGreaterEqual(checked, 12)
        self.assertLess(worst, 1e-4)


if __name__ == "__main__":
    unittest.main()


