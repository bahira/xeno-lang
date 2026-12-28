#!/usr/bin/env python3
"""v2.2 stdlib tests: dynamic xeno/xpv4, 4 AD Transformer ops, stdlib guards, WASM32 0-import, promoted lib/ modules."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402

RUNTIME_DIR = ROOT / "runtime"
PROMOTED_MODS = (
    "persistent_engine",
    "loop_runtime",
    "specializer_gates",
    "dflash_tree",
    "xvm6_xolap_kernels",
)


def _cc() -> str:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        pytest.skip("C compiler not available")
    return cc


AD_DRIVER = r"""
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define TCAP 256
#define ADCAP 64
#define ADNONE ((size_t)4294967295u)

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

_Static_assert(sizeof(Tensor) == 2 * sizeof(size_t) + TCAP * sizeof(float), "Tensor ABI");
_Static_assert(offsetof(ADNode, op) == 0, "ADNode.op ABI");
_Static_assert(offsetof(ADNode, a) == sizeof(size_t), "ADNode.a ABI");
_Static_assert(offsetof(ADNode, b) == 2 * sizeof(size_t), "ADNode.b ABI");
_Static_assert(offsetof(ADNode, val) == 3 * sizeof(size_t), "ADNode.val ABI");
_Static_assert(offsetof(ADNode, adj) == 3 * sizeof(size_t) + sizeof(Tensor), "ADNode.adj ABI");
_Static_assert(offsetof(ADNode, saved) == 3 * sizeof(size_t) + 2 * sizeof(Tensor), "ADNode.saved ABI");
_Static_assert(offsetof(Tape, nodes) == sizeof(size_t), "Tape.nodes ABI");

bool xl_tensor_matmul(Tensor *out, Tensor *a, Tensor *b);
void xl_tape_init(Tape *t);
size_t xl_ad_leaf(Tape *t, Tensor *x);
size_t xl_ad_mul(Tape *t, size_t a, size_t b);
size_t xl_ad_matmul(Tape *t, size_t a, size_t b);
size_t xl_ad_sum(Tape *t, size_t a);
size_t xl_ad_softmax(Tape *t, size_t a);
size_t xl_ad_add_row(Tape *t, size_t a, size_t b);
size_t xl_ad_scale(Tape *t, size_t a, float s);
size_t xl_ad_rmsnorm(Tape *t, size_t x, size_t w, float eps);
size_t xl_ad_cross_entropy(Tape *t, size_t logits, size_t targets);
void xl_ad_backward(Tape *t);
bool xl_ad_value(Tape *t, size_t i, Tensor *out);
bool xl_ad_grad(Tape *t, size_t i, Tensor *out);

typedef size_t (*graph_fn)(Tape *t, const Tensor *leaves);

static int fails = 0;

static uint32_t rs = 135792468u;
static uint32_t rnd_u32(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float rnd_f(void) { return (float)(int32_t)(rnd_u32() >> 9) * (1.0f / 8388608.0f) - 1.0f; }

static void init_t(Tensor *t, size_t rows, size_t cols, float bias) {
    t->rows = rows;
    t->cols = cols;
    for (size_t i = 0; i < TCAP; i++) t->data[i] = 0.0f;
    for (size_t i = 0; i < rows * cols && i < TCAP; i++) t->data[i] = rnd_f() + bias;
}

static size_t g_add_row(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]); /* 3x4 */
    size_t b = xl_ad_leaf(t, (Tensor *)&p[1]); /* 1x4 */
    size_t w = xl_ad_leaf(t, (Tensor *)&p[2]); /* 3x4 weights */
    size_t c = xl_ad_add_row(t, a, b);
    size_t m = xl_ad_mul(t, c, w);
    return xl_ad_sum(t, m);
}

static size_t g_add_row_alias(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]); /* 1x4 */
    size_t w = xl_ad_leaf(t, (Tensor *)&p[1]); /* 1x4 */
    size_t c = xl_ad_add_row(t, a, a);         /* a == b aliasing */
    size_t m = xl_ad_mul(t, c, w);
    return xl_ad_sum(t, m);
}

static size_t g_scale_pos(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]);
    size_t w = xl_ad_leaf(t, (Tensor *)&p[1]);
    size_t c = xl_ad_scale(t, a, 2.5f);
    return xl_ad_sum(t, xl_ad_mul(t, c, w));
}

static size_t g_scale_neg(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]);
    size_t w = xl_ad_leaf(t, (Tensor *)&p[1]);
    size_t c = xl_ad_scale(t, a, -1.75f);
    return xl_ad_sum(t, xl_ad_mul(t, c, w));
}

static size_t g_scale_zero(Tape *t, const Tensor *p) {
    size_t a = xl_ad_leaf(t, (Tensor *)&p[0]);
    size_t w = xl_ad_leaf(t, (Tensor *)&p[1]);
    size_t c = xl_ad_scale(t, a, 0.0f);
    return xl_ad_sum(t, xl_ad_mul(t, c, w));
}

static size_t g_rmsnorm(Tape *t, const Tensor *p) {
    size_t x = xl_ad_leaf(t, (Tensor *)&p[0]); /* 3x4 */
    size_t w = xl_ad_leaf(t, (Tensor *)&p[1]); /* 1x4 */
    size_t u = xl_ad_leaf(t, (Tensor *)&p[2]); /* 3x4 */
    size_t y = xl_ad_rmsnorm(t, x, w, 1e-4f);
    return xl_ad_sum(t, xl_ad_mul(t, y, u));
}

static size_t g_rmsnorm_alias(Tape *t, const Tensor *p) {
    size_t x = xl_ad_leaf(t, (Tensor *)&p[0]); /* 1x4 */
    size_t u = xl_ad_leaf(t, (Tensor *)&p[1]); /* 1x4 */
    size_t y = xl_ad_rmsnorm(t, x, x, 1e-3f);  /* x == w aliasing */
    return xl_ad_sum(t, xl_ad_mul(t, y, u));
}

static size_t g_cross_entropy(Tape *t, const Tensor *p) {
    size_t z = xl_ad_leaf(t, (Tensor *)&p[0]);
    size_t tgt = xl_ad_leaf(t, (Tensor *)&p[1]);
    return xl_ad_cross_entropy(t, z, tgt);
}

static size_t g_cross_entropy_alias(Tape *t, const Tensor *p) {
    size_t z = xl_ad_leaf(t, (Tensor *)&p[0]);
    return xl_ad_cross_entropy(t, z, z);       /* logits == targets aliasing */
}

static size_t g_transformer_chain(Tape *t, const Tensor *p) {
    size_t x = xl_ad_leaf(t, (Tensor *)&p[0]); /* 2x4 */
    size_t g = xl_ad_leaf(t, (Tensor *)&p[1]); /* 1x4 */
    size_t w = xl_ad_leaf(t, (Tensor *)&p[2]); /* 4x3 */
    size_t b = xl_ad_leaf(t, (Tensor *)&p[3]); /* 1x3 */
    size_t tgt = xl_ad_leaf(t, (Tensor *)&p[4]); /* 2x3 */
    size_t h = xl_ad_rmsnorm(t, x, g, 1e-4f);
    size_t lin = xl_ad_matmul(t, h, w);
    size_t biased = xl_ad_add_row(t, lin, b);
    size_t logits = xl_ad_scale(t, biased, 0.5f);
    return xl_ad_cross_entropy(t, logits, tgt);
}

static void gradcheck(const char *name, graph_fn g, const Tensor *leaves, int nl, float eps) {
    static Tape t;
    Tensor an[8], num[8], work[8];
    xl_tape_init(&t);
    size_t loss = g(&t, leaves);
    if (loss == ADNONE) {
        printf("FAIL %s: forward returned ADNONE\n", name);
        fails++;
        return;
    }
    Tensor lval;
    if (!xl_ad_value(&t, loss, &lval) || !isfinite(lval.data[0])) {
        printf("FAIL %s: non-finite loss %g\n", name, (double)lval.data[0]);
        fails++;
        return;
    }
    xl_ad_backward(&t);
    for (int l = 0; l < nl; l++) {
        if (!xl_ad_grad(&t, (size_t)l, &an[l])) {
            printf("FAIL %s: ad_grad failed\n", name);
            fails++;
            return;
        }
        work[l] = leaves[l];
        num[l] = leaves[l];
    }
    float worst = 0.0f;
    for (int l = 0; l < nl; l++) {
        size_t n = leaves[l].rows * leaves[l].cols;
        for (size_t j = 0; j < n; j++) {
            float keep = work[l].data[j];
            float xp = keep + eps;
            float xm = keep - eps;
            work[l].data[j] = xp;
            xl_tape_init(&t);
            size_t lp = g(&t, work);
            Tensor vp;
            if (lp == ADNONE || !xl_ad_value(&t, lp, &vp)) {
                printf("FAIL %s: +eps forward failed\n", name);
                fails++;
                return;
            }
            work[l].data[j] = xm;
            xl_tape_init(&t);
            size_t lm = g(&t, work);
            Tensor vm;
            if (lm == ADNONE || !xl_ad_value(&t, lm, &vm)) {
                printf("FAIL %s: -eps forward failed\n", name);
                fails++;
                return;
            }
            work[l].data[j] = keep;
            num[l].data[j] = (vp.data[0] - vm.data[0]) / (xp - xm);
            if (!isfinite(an[l].data[j]) || !isfinite(num[l].data[j])) {
                printf("FAIL %s: non-finite grad l=%d j=%zu an=%g num=%g\n",
                       name, l, j, (double)an[l].data[j], (double)num[l].data[j]);
                fails++;
                return;
            }
            float d = fabsf(an[l].data[j] - num[l].data[j]);
            float s = fabsf(num[l].data[j]) > 1.0f ? fabsf(num[l].data[j]) : 1.0f;
            if (d / s > worst) worst = d / s;
        }
    }
    printf("GRADCHECK %s worst=%.6g\n", name, (double)worst);
    if (!(worst < 1e-4f)) {
        printf("FAIL %s: worst relative error %.6g >= 1e-4\n", name, (double)worst);
        fails++;
    }
}

int main(void) {
    Tensor L[5];

    /* 1. add_row + aliasing */
    init_t(&L[0], 3, 4, 0.3f);
    init_t(&L[1], 1, 4, -0.2f);
    init_t(&L[2], 3, 4, 0.5f);
    gradcheck("add_row", g_add_row, L, 3, 5e-3f);

    init_t(&L[0], 1, 4, 0.4f);
    init_t(&L[1], 1, 4, -0.3f);
    gradcheck("add_row_alias", g_add_row_alias, L, 2, 5e-3f);

    /* 2. scale (+, -, 0) */
    init_t(&L[0], 2, 4, 0.2f);
    init_t(&L[1], 2, 4, -0.1f);
    gradcheck("scale_pos", g_scale_pos, L, 2, 5e-3f);
    gradcheck("scale_neg", g_scale_neg, L, 2, 5e-3f);
    gradcheck("scale_zero", g_scale_zero, L, 2, 5e-3f);

    /* 3. rmsnorm + aliasing */
    init_t(&L[0], 3, 4, 0.8f);
    init_t(&L[1], 1, 4, 1.0f);
    init_t(&L[2], 3, 4, 0.4f);
    gradcheck("rmsnorm", g_rmsnorm, L, 3, 2e-3f);

    init_t(&L[0], 1, 4, 0.9f);
    init_t(&L[1], 1, 4, 0.5f);
    gradcheck("rmsnorm_alias", g_rmsnorm_alias, L, 2, 2e-3f);

    /* 4. cross_entropy: one-hot, non-unit soft targets, aliasing, extreme +-500 */
    init_t(&L[0], 3, 5, 0.1f);
    memset(&L[1], 0, sizeof(Tensor));
    L[1].rows = 3; L[1].cols = 5;
    L[1].data[0 * 5 + 2] = 1.0f;
    L[1].data[1 * 5 + 0] = 1.0f;
    L[1].data[2 * 5 + 4] = 1.0f;
    gradcheck("ce_onehot", g_cross_entropy, L, 2, 2e-3f);

    init_t(&L[0], 2, 4, 0.2f);
    init_t(&L[1], 2, 4, 1.2f); /* non-unit positive targets */
    gradcheck("ce_soft", g_cross_entropy, L, 2, 2e-3f);

    init_t(&L[0], 2, 4, 0.5f);
    gradcheck("ce_alias", g_cross_entropy_alias, L, 1, 2e-3f);

    /* Extreme logits +-500: finite loss + finite grads + finite-diff check */
    memset(&L[0], 0, sizeof(Tensor));
    memset(&L[1], 0, sizeof(Tensor));
    L[0].rows = 2; L[0].cols = 4;
    L[0].data[0] = 500.0f;  L[0].data[1] = -500.0f; L[0].data[2] = 0.0f;    L[0].data[3] = -500.0f;
    L[0].data[4] = -500.0f; L[0].data[5] = -500.0f; L[0].data[6] = 500.0f;  L[0].data[7] = 499.5f;
    L[1].rows = 2; L[1].cols = 4;
    L[1].data[0] = 1.0f; L[1].data[1] = 0.0f; L[1].data[2] = 0.0f; L[1].data[3] = 0.0f;
    L[1].data[4] = 0.0f; L[1].data[5] = 0.0f; L[1].data[6] = 1.0f; L[1].data[7] = 0.0f;
    gradcheck("ce_extreme_500", g_cross_entropy, L, 2, 1e-2f);

    /* Extreme logits +-500 with target=1 on the -500 class (p==0.0 must NOT yield log(0) NaN!) */
    {
        static Tape t;
        Tensor z, tgt, v, gz, gt;
        memset(&z, 0, sizeof z);
        memset(&tgt, 0, sizeof tgt);
        z.rows = 1; z.cols = 2;
        z.data[0] = 500.0f; z.data[1] = -500.0f;
        tgt.rows = 1; tgt.cols = 2;
        tgt.data[0] = 0.0f; tgt.data[1] = 1.0f;
        xl_tape_init(&t);
        size_t nz = xl_ad_leaf(&t, &z);
        size_t nt = xl_ad_leaf(&t, &tgt);
        size_t nl = xl_ad_cross_entropy(&t, nz, nt);
        if (nl == ADNONE || !xl_ad_value(&t, nl, &v)) { printf("FAIL ce_extreme_zero_p forward\n"); fails++; }
        xl_ad_backward(&t);
        if (!xl_ad_grad(&t, nz, &gz) || !xl_ad_grad(&t, nt, &gt)) { printf("FAIL ce_extreme_zero_p grad\n"); fails++; }
        if (fabsf(v.data[0] - 1000.0f) > 1e-4f ||
            !isfinite(gz.data[0]) || !isfinite(gz.data[1]) ||
            !isfinite(gt.data[0]) || !isfinite(gt.data[1]) ||
            fabsf(gz.data[0] - 1.0f) > 1e-5f || fabsf(gz.data[1] + 1.0f) > 1e-5f ||
            fabsf(gt.data[0] - 0.0f) > 1e-5f || fabsf(gt.data[1] - 1000.0f) > 1e-4f) {
            printf("FAIL ce_extreme_zero_p val=%g gz=(%g,%g) gt=(%g,%g)\n",
                   (double)v.data[0], (double)gz.data[0], (double)gz.data[1],
                   (double)gt.data[0], (double)gt.data[1]);
            fails++;
        }
    }

    /* 5. End-to-end Transformer block chain */
    init_t(&L[0], 2, 4, 0.6f);
    init_t(&L[1], 1, 4, 1.0f);
    init_t(&L[2], 4, 3, 0.2f);
    init_t(&L[3], 1, 3, -0.1f);
    memset(&L[4], 0, sizeof(Tensor));
    L[4].rows = 2; L[4].cols = 3;
    L[4].data[0] = 0.2f; L[4].data[1] = 0.7f; L[4].data[2] = 0.1f;
    L[4].data[3] = 0.6f; L[4].data[4] = 0.1f; L[4].data[5] = 0.3f;
    gradcheck("transformer_chain", g_transformer_chain, L, 5, 2e-3f);

    /* 6. Invalid inputs -> ADNONE AND t.n unchanged */
    {
        static Tape t;
        xl_tape_init(&t);
        Tensor t23, t13, t14, t00, t10, t03;
        init_t(&t23, 2, 3, 0.5f);
        init_t(&t13, 1, 3, 0.5f);
        init_t(&t14, 1, 4, 0.5f);
        memset(&t00, 0, sizeof t00); t00.rows = 0; t00.cols = 0;
        memset(&t10, 0, sizeof t10); t10.rows = 1; t10.cols = 0;
        memset(&t03, 0, sizeof t03); t03.rows = 0; t03.cols = 3;
        size_t n23 = xl_ad_leaf(&t, &t23);
        size_t n13 = xl_ad_leaf(&t, &t13);
        size_t n14 = xl_ad_leaf(&t, &t14);
        size_t n00 = xl_ad_leaf(&t, &t00);
        size_t n10 = xl_ad_leaf(&t, &t10);
        size_t n03 = xl_ad_leaf(&t, &t03);
        size_t saved_n = t.n;

        #define EXPECT_NONE(expr, label) do { \
            size_t _r = (expr); \
            if (_r != ADNONE || t.n != saved_n) { \
                printf("FAIL guard %s: ret=%zu t.n=%zu (want ADNONE, %zu)\n", (label), _r, t.n, saved_n); \
                fails++; \
            } \
        } while (0)

        /* ad_softmax empty guards */
        EXPECT_NONE(xl_ad_softmax(&t, n00), "softmax(0,0)");
        EXPECT_NONE(xl_ad_softmax(&t, n10), "softmax(1,0)");
        EXPECT_NONE(xl_ad_softmax(&t, n03), "softmax(0,3)");
        EXPECT_NONE(xl_ad_softmax(&t, 99), "softmax(oob)");

        /* ad_add_row guards */
        EXPECT_NONE(xl_ad_add_row(&t, n23, n23), "add_row(b.rows!=1)");
        EXPECT_NONE(xl_ad_add_row(&t, n23, n14), "add_row(cols mismatch)");
        EXPECT_NONE(xl_ad_add_row(&t, n00, n00), "add_row(0,0)");
        EXPECT_NONE(xl_ad_add_row(&t, n03, n13), "add_row(0,3)");
        EXPECT_NONE(xl_ad_add_row(&t, n10, n10), "add_row(1,0)");
        EXPECT_NONE(xl_ad_add_row(&t, 99, n13), "add_row(oob)");

        /* ad_scale guards */
        EXPECT_NONE(xl_ad_scale(&t, 99, 2.0f), "scale(oob)");

        /* ad_rmsnorm guards */
        EXPECT_NONE(xl_ad_rmsnorm(&t, n23, n13, 0.0f), "rmsnorm(eps=0)");
        EXPECT_NONE(xl_ad_rmsnorm(&t, n23, n13, -1e-5f), "rmsnorm(eps<0)");
        EXPECT_NONE(xl_ad_rmsnorm(&t, n23, n13, NAN), "rmsnorm(eps=NaN)");
        EXPECT_NONE(xl_ad_rmsnorm(&t, n23, n13, INFINITY), "rmsnorm(eps=+Inf)");
        EXPECT_NONE(xl_ad_rmsnorm(&t, n23, n13, -INFINITY), "rmsnorm(eps=-Inf)");
        EXPECT_NONE(xl_ad_rmsnorm(&t, n23, n23, 1e-5f), "rmsnorm(w.rows!=1)");
        EXPECT_NONE(xl_ad_rmsnorm(&t, n23, n14, 1e-5f), "rmsnorm(w.cols!=N)");
        EXPECT_NONE(xl_ad_rmsnorm(&t, n00, n00, 1e-5f), "rmsnorm(0,0)");
        EXPECT_NONE(xl_ad_rmsnorm(&t, n10, n10, 1e-5f), "rmsnorm(1,0)");
        EXPECT_NONE(xl_ad_rmsnorm(&t, n03, n13, 1e-5f), "rmsnorm(0,3)");
        EXPECT_NONE(xl_ad_rmsnorm(&t, 99, n13, 1e-5f), "rmsnorm(oob)");

        /* ad_cross_entropy guards */
        EXPECT_NONE(xl_ad_cross_entropy(&t, n23, n13), "ce(shape mismatch)");
        EXPECT_NONE(xl_ad_cross_entropy(&t, n00, n00), "ce(0,0)");
        EXPECT_NONE(xl_ad_cross_entropy(&t, n10, n10), "ce(1,0)");
        EXPECT_NONE(xl_ad_cross_entropy(&t, n03, n03), "ce(0,3)");
        EXPECT_NONE(xl_ad_cross_entropy(&t, 99, n23), "ce(oob)");

        #undef EXPECT_NONE
    }

    /* 7. tensor_matmul overflow & input bounds guards */
    {
        Tensor out, a, b;
        memset(&out, 0, sizeof out);
        memset(&a, 0, sizeof a);
        memset(&b, 0, sizeof b);

        /* Overflow wrap: a.rows * b.cols wraps in size_t */
        a.rows = (SIZE_MAX / 2u) + 2u; a.cols = 1;
        b.rows = 1; b.cols = 4;
        if (xl_tensor_matmul(&out, &a, &b)) { printf("FAIL matmul overflow\n"); fails++; }

        /* a exceeds TCAP (17*16 = 272 > 256) */
        a.rows = 17; a.cols = 16; b.rows = 16; b.cols = 1;
        if (xl_tensor_matmul(&out, &a, &b)) { printf("FAIL matmul a OOB\n"); fails++; }

        /* b exceeds TCAP */
        a.rows = 1; a.cols = 16; b.rows = 16; b.cols = 17;
        if (xl_tensor_matmul(&out, &a, &b)) { printf("FAIL matmul b OOB\n"); fails++; }

        /* a.rows == 0 but b exceeds TCAP */
        a.rows = 0; a.cols = 300; b.rows = 300; b.cols = 1;
        if (xl_tensor_matmul(&out, &a, &b)) { printf("FAIL matmul b OOB with a.rows=0\n"); fails++; }

        /* b.cols == 0 but a exceeds TCAP */
        a.rows = 1; a.cols = 300; b.rows = 300; b.cols = 0;
        if (xl_tensor_matmul(&out, &a, &b)) { printf("FAIL matmul a OOB with b.cols=0\n"); fails++; }

        /* Valid small matmul succeeds */
        a.rows = 2; a.cols = 3; b.rows = 3; b.cols = 2;
        for (size_t i = 0; i < 6; i++) { a.data[i] = 1.0f; b.data[i] = 2.0f; }
        if (!xl_tensor_matmul(&out, &a, &b) || out.rows != 2 || out.cols != 2 || fabsf(out.data[0] - 6.0f) > 1e-5f) {
            printf("FAIL matmul valid case\n");
            fails++;
        }
    }

    if (fails) {
        printf("TOTAL FAILS: %d\n", fails);
        return 1;
    }
    printf("v22_autodiff_and_tensor: ALL PASSED\n");
    return 0;
}
"""


def test_autodiff_v22_ops_gradcheck_and_guards(tmp_path: Path) -> None:
    cc = _cc()
    code, manifest, _ = xlc.compile_path(str(xlc.find_lib_dir() / "autodiff.xl"))
    names = {m["name"] for m in manifest}
    for exp in ("ad_add_row", "ad_scale", "ad_rmsnorm", "ad_cross_entropy"):
        assert exp in names
    c_path = tmp_path / "autodiff.c"
    drv_path = tmp_path / "drv.c"
    exe = tmp_path / ("ad_v22.exe" if os.name == "nt" else "ad_v22")
    c_path.write_text(code, encoding="utf-8")
    drv_path.write_text(AD_DRIVER, encoding="utf-8")
    rc = subprocess.run(
        [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
         "-I", str(RUNTIME_DIR), str(c_path), str(drv_path), "-lm", "-o", str(exe)],
        capture_output=True, text=True,
    )
    assert rc.returncode == 0, rc.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "v22_autodiff_and_tensor: ALL PASSED" in run.stdout


def test_xeno_dynamic_parity_and_invalid_shapes(tmp_path: Path) -> None:
    cc = _cc()
    code, manifest, _ = xlc.compile_path(str(xlc.find_lib_dir() / "xeno.xl"))
    names = {m["name"] for m in manifest}
    assert {"bf16_pack_dyn", "bf16_unpack_dyn", "xeno_pack_dyn", "xeno_unpack_dyn"}.issubset(names)

    c_path = tmp_path / "xeno.c"
    so_path = tmp_path / "libxeno_dyn.so"
    c_path.write_text(code, encoding="utf-8")
    rc = subprocess.run(
        [cc, "-std=c11", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
         "-I", str(RUNTIME_DIR), str(c_path), "-lm", "-o", str(so_path)],
        capture_output=True, text=True,
    )
    assert rc.returncode == 0, rc.stderr

    lib = ctypes.CDLL(str(so_path))
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)

    lib.xl_bf16_pack.argtypes = [u16p, f32p]
    lib.xl_bf16_unpack.argtypes = [f32p, u16p]
    lib.xl_xeno_pack.argtypes = [u8p, f32p]
    lib.xl_xeno_unpack.argtypes = [f32p, u8p]

    lib.xl_bf16_pack_dyn.argtypes = [u16p, f32p, ctypes.c_size_t]
    lib.xl_bf16_unpack_dyn.argtypes = [f32p, u16p, ctypes.c_size_t]
    lib.xl_xeno_pack_dyn.argtypes = [u8p, f32p, ctypes.c_size_t, ctypes.c_size_t]
    lib.xl_xeno_pack_dyn.restype = ctypes.c_bool
    lib.xl_xeno_unpack_dyn.argtypes = [f32p, u8p, ctypes.c_size_t, ctypes.c_size_t]
    lib.xl_xeno_unpack_dyn.restype = ctypes.c_bool

    rng = np.random.default_rng(2026)

    # Exact bit-for-bit parity with static N=32768 kernels
    n_static = 32768
    enc_static = (n_static // 8) * 9
    x = rng.standard_normal(n_static).astype(np.float32) * 3.0
    x[0], x[1], x[2], x[3], x[4] = 0.0, -0.0, np.inf, -np.inf, np.nan

    q_s = np.zeros(n_static, dtype=np.uint16)
    q_d = np.zeros(n_static, dtype=np.uint16)
    lib.xl_bf16_pack(q_s.ctypes.data_as(u16p), x.ctypes.data_as(f32p))
    lib.xl_bf16_pack_dyn(q_d.ctypes.data_as(u16p), x.ctypes.data_as(f32p), n_static)
    np.testing.assert_array_equal(q_d, q_s)

    u_s = np.zeros(n_static, dtype=np.float32)
    u_d = np.zeros(n_static, dtype=np.float32)
    lib.xl_bf16_unpack(u_s.ctypes.data_as(f32p), q_s.ctypes.data_as(u16p))
    lib.xl_bf16_unpack_dyn(u_d.ctypes.data_as(f32p), q_d.ctypes.data_as(u16p), n_static)
    np.testing.assert_array_equal(u_d.view(np.uint32), u_s.view(np.uint32))

    # Finite array for xeno_pack/unpack parity
    y = rng.standard_normal(n_static).astype(np.float32) * 2.5
    enc_s = np.zeros(enc_static, dtype=np.uint8)
    enc_d = np.zeros(enc_static, dtype=np.uint8)
    lib.xl_xeno_pack(enc_s.ctypes.data_as(u8p), y.ctypes.data_as(f32p))
    ok_p = lib.xl_xeno_pack_dyn(enc_d.ctypes.data_as(u8p), y.ctypes.data_as(f32p), n_static, enc_static)
    assert ok_p is True
    np.testing.assert_array_equal(enc_d, enc_s)

    dec_s = np.zeros(n_static, dtype=np.float32)
    dec_d = np.zeros(n_static, dtype=np.float32)
    lib.xl_xeno_unpack(dec_s.ctypes.data_as(f32p), enc_s.ctypes.data_as(u8p))
    ok_u = lib.xl_xeno_unpack_dyn(dec_d.ctypes.data_as(f32p), enc_d.ctypes.data_as(u8p), n_static, enc_static)
    assert ok_u is True
    np.testing.assert_array_equal(dec_d.view(np.uint32), dec_s.view(np.uint32))

    # Non-32768 dynamic lengths (including 0, 8, 24, 128)
    for n in (0, 8, 24, 128):
        enc_n = (n // 8) * 9
        arr = rng.standard_normal(max(n, 1)).astype(np.float32) * 4.0
        ebuf = np.zeros(max(enc_n, 1), dtype=np.uint8)
        out = np.zeros(max(n, 1), dtype=np.float32)
        assert lib.xl_xeno_pack_dyn(ebuf.ctypes.data_as(u8p), arr.ctypes.data_as(f32p), n, enc_n) is True
        assert lib.xl_xeno_unpack_dyn(out.ctypes.data_as(f32p), ebuf.ctypes.data_as(u8p), n, enc_n) is True
        if n > 0:
            qbf = np.zeros(n, dtype=np.uint16)
            ref = np.zeros(n, dtype=np.float32)
            lib.xl_bf16_pack_dyn(qbf.ctypes.data_as(u16p), arr.ctypes.data_as(f32p), n)
            lib.xl_bf16_unpack_dyn(ref.ctypes.data_as(f32p), qbf.ctypes.data_as(u16p), n)
            for blk in range(n // 8):
                sl = slice(blk * 8, (blk + 1) * 8)
                mx = float(np.max(np.abs(ref[sl])))
                assert float(np.max(np.abs(out[sl] - ref[sl]))) <= mx / 32.0 + 1e-6

    # Invalid shapes must return False
    dummy_f = np.zeros(32, dtype=np.float32)
    dummy_u = np.zeros(36, dtype=np.uint8)
    for bad_n, bad_enc in ((7, 9), (8, 8), (16, 9), (8, 18), (1, 0), (0, 9)):
        assert lib.xl_xeno_pack_dyn(dummy_u.ctypes.data_as(u8p), dummy_f.ctypes.data_as(f32p), bad_n, bad_enc) is False
        assert lib.xl_xeno_unpack_dyn(dummy_f.ctypes.data_as(f32p), dummy_u.ctypes.data_as(u8p), bad_n, bad_enc) is False


def test_xpv4_dynamic_parity_and_invalid_shapes(tmp_path: Path) -> None:
    cc = _cc()
    xpv4_path = xlc.find_lib_dir() / "xpv4.xl"
    src_text = xpv4_path.read_text(encoding="utf-8")
    # Preserve xpv4py.py regex contract: exactly one const line per {D, ROWS, PAGES, K}
    for cname in ("D", "ROWS", "PAGES", "K"):
        _, count = re.subn(rf"const {cname}: usize = \d+", f"const {cname}: usize = 1", src_text)
        assert count == 1, f"xpv4py regex expects 1 match for const {cname}, got {count}"

    code, manifest, _ = xlc.compile_path(str(xpv4_path))
    names = {m["name"] for m in manifest}
    assert {
        "hamming64_sketch_dyn", "hamming_dist64_dyn",
        "xpv4_page_bounds_dyn", "xpv4_reorder_dyn", "xpv4_topk_prepared_dyn",
    }.issubset(names)

    c_path = tmp_path / "xpv4.c"
    so_path = tmp_path / "libxpv4_dyn.so"
    c_path.write_text(code, encoding="utf-8")
    rc = subprocess.run(
        [cc, "-std=c11", "-O2", "-shared", "-fPIC", "-ffp-contract=off",
         "-fno-tree-vectorize", "-fno-tree-slp-vectorize", "-Wall", "-Wextra", "-Werror",
         "-I", str(RUNTIME_DIR), str(c_path), "-lm", "-o", str(so_path)],
        capture_output=True, text=True,
    )
    assert rc.returncode == 0, rc.stderr

    lib = ctypes.CDLL(str(so_path))
    f32p = ctypes.POINTER(ctypes.c_float)
    f64p = ctypes.POINTER(ctypes.c_double)
    i32p = ctypes.POINTER(ctypes.c_int32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u64p = ctypes.POINTER(ctypes.c_uint64)

    lib.xl_hamming64_sketch_dyn.argtypes = [u64p, f32p, ctypes.c_size_t, ctypes.c_size_t]
    lib.xl_hamming64_sketch_dyn.restype = ctypes.c_uint32
    lib.xl_hamming_dist64_dyn.argtypes = [u64p, u64p, ctypes.c_size_t]
    lib.xl_hamming_dist64_dyn.restype = ctypes.c_uint32
    lib.xl_xpv4_page_bounds_dyn.argtypes = [f32p, f32p, f32p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
    lib.xl_xpv4_page_bounds_dyn.restype = ctypes.c_bool
    lib.xl_xpv4_reorder_dyn.argtypes = [f32p, i32p, f32p, ctypes.c_size_t, ctypes.c_size_t]
    lib.xl_xpv4_reorder_dyn.restype = ctypes.c_bool
    lib.xl_xpv4_topk_prepared_dyn.argtypes = [
        i32p, f32p, i32p, f32p, f32p, f32p, f32p, f64p, u8p,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
    ]
    lib.xl_xpv4_topk_prepared_dyn.restype = ctypes.c_bool

    rng = np.random.default_rng(42)

    # 1. Hamming dynamic parity
    for n in (64, 192, 512):
        hw = n // 64
        v1 = rng.standard_normal(n).astype(np.float32)
        v2 = rng.standard_normal(n).astype(np.float32)
        s1 = np.zeros(hw, dtype=np.uint64)
        s2 = np.zeros(hw, dtype=np.uint64)
        tot1 = lib.xl_hamming64_sketch_dyn(s1.ctypes.data_as(u64p), v1.ctypes.data_as(f32p), hw, n)
        tot2 = lib.xl_hamming64_sketch_dyn(s2.ctypes.data_as(u64p), v2.ctypes.data_as(f32p), hw, n)
        bits1 = (v1.view(np.uint32) >> 31).astype(np.uint64)
        bits2 = (v2.view(np.uint32) >> 31).astype(np.uint64)
        assert tot1 == int(bits1.sum())
        assert tot2 == int(bits2.sum())
        dist = lib.xl_hamming_dist64_dyn(s1.ctypes.data_as(u64p), s2.ctypes.data_as(u64p), hw)
        assert dist == int((bits1 ^ bits2).sum())
    # Invalid Hamming shapes return 0 safely
    tmp_u64 = np.zeros(4, dtype=np.uint64)
    tmp_f32 = np.ones(128, dtype=np.float32) * -1.0
    assert lib.xl_hamming64_sketch_dyn(tmp_u64.ctypes.data_as(u64p), tmp_f32.ctypes.data_as(f32p), 1, 128) == 0
    assert lib.xl_hamming64_sketch_dyn(tmp_u64.ctypes.data_as(u64p), tmp_f32.ctypes.data_as(f32p), 2, 65) == 0

    # 2. Dynamic page_bounds + topk_prepared parity vs brute force + pruning
    for rows, pages, d, k in ((128, 8, 16, 5), (60, 6, 11, 1), (16, 16, 7, 4)):
        ppr = rows // pages
        db = np.zeros((rows, d), dtype=np.float32)
        for p in range(pages):
            center = rng.uniform(-1.0, 1.0, size=d).astype(np.float32)
            db[p * ppr:(p + 1) * ppr] = center + np.float32(0.03) * rng.uniform(-1.0, 1.0, size=(ppr, d)).astype(np.float32)
        db = np.ascontiguousarray(db)
        lo = np.zeros((pages, d), dtype=np.float32)
        hi = np.zeros((pages, d), dtype=np.float32)
        assert lib.xl_xpv4_page_bounds_dyn(
            lo.ctypes.data_as(f32p), hi.ctypes.data_as(f32p), db.ctypes.data_as(f32p), rows, pages, d
        ) is True

        pruned = 0
        for _ in range(15):
            q = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=d).astype(np.float32))
            idx = np.zeros(k, dtype=np.int32)
            sc = np.zeros(k, dtype=np.float32)
            visited = np.zeros(1, dtype=np.int32)
            ub_work = np.zeros(pages, dtype=np.float64)
            done_work = np.zeros(pages, dtype=np.uint8)
            ok = lib.xl_xpv4_topk_prepared_dyn(
                idx.ctypes.data_as(i32p), sc.ctypes.data_as(f32p), visited.ctypes.data_as(i32p),
                db.ctypes.data_as(f32p), q.ctypes.data_as(f32p),
                lo.ctypes.data_as(f32p), hi.ctypes.data_as(f32p),
                ub_work.ctypes.data_as(f64p), done_work.ctypes.data_as(u8p),
                rows, pages, d, k,
            )
            assert ok is True
            if int(visited[0]) < pages:
                pruned += 1
            # Brute-force reference (exact f32 sequential dot product)
            dots = np.array([float(np.dot(db[r].astype(np.float64), q.astype(np.float64))) for r in range(rows)])
            ref_idx = np.argsort(-dots, kind="stable")[:k]
            np.testing.assert_array_equal(idx, ref_idx.astype(np.int32))
            np.testing.assert_allclose(sc, dots[ref_idx].astype(np.float32), rtol=1e-4, atol=1e-5)
        assert pruned > 0, f"expected branch-and-bound pruning for {(rows, pages, d, k)}"

    # 3. Dynamic reorder (bijection + OOB index zero-fill)
    db_in = np.ascontiguousarray(rng.standard_normal((12, 5)).astype(np.float32))
    db_out = np.ones_like(db_in)
    order = np.array([11, 0, -1, 12, 3, 2, 1, 4, 5, 6, 7, 8], dtype=np.int32)
    assert lib.xl_xpv4_reorder_dyn(
        db_out.ctypes.data_as(f32p), order.ctypes.data_as(i32p), db_in.ctypes.data_as(f32p), 12, 5
    ) is True
    np.testing.assert_array_equal(db_out[0], db_in[11])
    np.testing.assert_array_equal(db_out[2], np.zeros(5, dtype=np.float32))
    np.testing.assert_array_equal(db_out[3], np.zeros(5, dtype=np.float32))

    # 4. Invalid shapes & Higham domain guard (d >= 16777216) must return False
    b_f = np.zeros(64, dtype=np.float32)
    b_i = np.zeros(8, dtype=np.int32)
    b_v = np.zeros(1, dtype=np.int32)
    b_ub = np.zeros(8, dtype=np.float64)
    b_dn = np.zeros(8, dtype=np.uint8)

    for rows, pages, d in ((0, 4, 8), (8, 0, 8), (8, 4, 0), (10, 3, 8)):
        assert lib.xl_xpv4_page_bounds_dyn(
            b_f.ctypes.data_as(f32p), b_f.ctypes.data_as(f32p), b_f.ctypes.data_as(f32p), rows, pages, d
        ) is False

    for rows, d in ((0, 8), (8, 0)):
        assert lib.xl_xpv4_reorder_dyn(
            b_f.ctypes.data_as(f32p), b_i.ctypes.data_as(i32p), b_f.ctypes.data_as(f32p), rows, d
        ) is False

    for rows, pages, d, k in (
        (0, 4, 8, 2),
        (8, 0, 8, 2),
        (8, 4, 0, 2),
        (8, 4, 8, 0),
        (10, 3, 8, 2),
        (8, 4, 16777216, 2),
        (8, 4, 20000000, 2),
    ):
        assert lib.xl_xpv4_topk_prepared_dyn(
            b_i.ctypes.data_as(i32p), b_f.ctypes.data_as(f32p), b_v.ctypes.data_as(i32p),
            b_f.ctypes.data_as(f32p), b_f.ctypes.data_as(f32p),
            b_f.ctypes.data_as(f32p), b_f.ctypes.data_as(f32p),
            b_ub.ctypes.data_as(f64p), b_dn.ctypes.data_as(u8p),
            rows, pages, d, k,
        ) is False


@pytest.mark.parametrize(
    ("mod", "expected_export"),
    [
        ("xeno", "xl_xeno_pack_dyn"),
        ("xpv4", "xl_xpv4_topk_prepared_dyn"),
        ("autodiff", "xl_ad_cross_entropy"),
    ],
)
def test_stdlib_wasm32_zero_imports(mod: str, expected_export: str, tmp_path: Path) -> None:
    ok_w, reason = xlc.has_wasm_toolchain()
    if not ok_w:
        if os.environ.get("XL_REQUIRE_WASM") == "1":
            pytest.fail(f"XL_REQUIRE_WASM=1 set but WASM toolchain unavailable: {reason}")
        pytest.skip(f"WASM toolchain unavailable: {reason}")

    xl_path = xlc.find_lib_dir() / f"{mod}.xl"
    sources: dict[str, str] = {}
    prog = xlc.load_modules(str(xl_path), sources)
    wasm_out = tmp_path / f"{mod}.wasm"
    info = xlc.compile_wasm_program(prog, str(wasm_out))
    assert info["imports"] == 0, f"{mod}.xl WASM has non-zero imports: {info}"
    assert info["bytes"] > 0
    assert expected_export in info["exports"], f"{expected_export} missing from {mod}.wasm exports"
    assert wasm_out.is_file()


def test_promoted_lib_modules_combined_import_and_shims(tmp_path: Path) -> None:
    cc = _cc()
    lib_dir = xlc.find_lib_dir()
    for mod in PROMOTED_MODS:
        assert (lib_dir / f"{mod}.xl").is_file(), f"missing promoted lib/{mod}.xl"

    # Single .xl importing xpv4 + all 5 promoted modules must have 0 const/fn collisions
    combo_xl = tmp_path / "combo.xl"
    combo_xl.write_text(
        """
import xpv4
import persistent_engine
import loop_runtime
import specializer_gates
import dflash_tree
import xvm6_xolap_kernels

@export
fn combo_smoke(x: u64) -> i32 {
  let h: u64 = m61_hash(x)
  let ph: i32 = persistent_clock_phase_i32(10.0, 100.0, 0, 5)
  let ov: i32 = loop_rank_override_i32(4, 8, 1, 0, 4, 1, 2)
  let gt: i32 = spec_stage_gate_i32(1, 1, 1)
  let sk: i32 = xvm6_superpage_skip_i32(0.5, 1.0, 0.8)
  let pk: i32 = xeno_b243_pack5_i32(0, 0, 0, 0, 0)
  return ph + ov + gt + sk + pk + i32(h & 1)
}
""",
        encoding="utf-8",
    )
    code, manifest, _ = xlc.compile_path(str(combo_xl))
    names = {m["name"] for m in manifest}
    for required in (
        "combo_smoke",
        "xpv4_topk_prepared_dyn",
        "persistent_clock_phase_i32",
        "loop_depth_prefix_active_i32",
        "spec_stage_gate_i32",
        "dflash_tree_attn_f32",
        "xvm6_superpage_skip_i32",
    ):
        assert required in names, f"missing expected export {required}"

    c_path = tmp_path / "combo.c"
    obj_path = tmp_path / "combo.o"
    c_path.write_text(code, encoding="utf-8")
    rc = subprocess.run(
        [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
         "-I", str(RUNTIME_DIR), "-c", str(c_path), "-o", str(obj_path)],
        capture_output=True, text=True,
    )
    assert rc.returncode == 0, rc.stderr

    # Forwarding shims in tests/<mod>.xl resolve cleanly to lib/<mod>.xl
    expected_min_exports = {
        "persistent_engine": 11,
        "loop_runtime": 8,
        "specializer_gates": 4,
        "dflash_tree": 2,
        "xvm6_xolap_kernels": 4,
    }
    for mod, min_exp in expected_min_exports.items():
        shim_path = ROOT / "tests" / f"{mod}.xl"
        _, shim_man, _ = xlc.compile_path(str(shim_path))
        assert len(shim_man) == min_exp, f"shim {shim_path} exported {len(shim_man)} (expected {min_exp})"
