#!/usr/bin/env python3
"""Tensor stdlib tests (issue #8): lib/tensor.xl against naive C references.

The C driver holds an independent reference implementation of every op (no
bench/cref.c) and fails on any mismatch. The driver also prints each XL result
as hex floats; the numpy part of the test re-derives those values with numpy,
which is the issue's acceptance line. numpy is optional (skipped if missing).

Run: python tests/test_tensor.py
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
except ImportError:  # pragma: no cover - numpy is the optional numpy-parity part
    np = None

# lib/tensor.xl: 10 record ops + 13 shape entries.
EXPORTS = {
    "tensor_init", "tensor_add", "tensor_mul", "tensor_scale", "tensor_relu",
    "tensor_sum", "tensor_max", "tensor_mean", "tensor_matmul", "tensor_softmax",
    "add8", "add32", "mul8", "scale8", "relu8", "sum8", "sum32", "max8",
    "mean8", "softmax8", "addrow", "addcol", "matmul",
}

DRIVER = r"""
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define TCAP 256

/* must match the record emitted by xlc for lib/tensor.xl */
typedef struct Tensor {
    size_t rows;
    size_t cols;
    float data[TCAP];
} Tensor;

_Static_assert(sizeof(Tensor) == 2 * sizeof(size_t) + TCAP * sizeof(float),
               "Tensor layout drifted from lib/tensor.xl");

/* exported by the compiled library */
bool xl_tensor_init(Tensor *t, size_t rows, size_t cols);
bool xl_tensor_add(Tensor *out, Tensor *a, Tensor *b);
bool xl_tensor_mul(Tensor *out, Tensor *a, Tensor *b);
bool xl_tensor_scale(Tensor *out, Tensor *a, float s);
bool xl_tensor_relu(Tensor *out, Tensor *a);
float xl_tensor_sum(Tensor *t);
float xl_tensor_max(Tensor *t);
float xl_tensor_mean(Tensor *t);
bool xl_tensor_matmul(Tensor *out, Tensor *a, Tensor *b);
bool xl_tensor_softmax(Tensor *out, Tensor *a);
void xl_add8(float *out, float *a, float *b);
void xl_add32(float *out, float *a, float *b);
void xl_mul8(float *out, float *a, float *b);
void xl_scale8(float *out, float *a, float s);
void xl_relu8(float *out, float *a);
float xl_sum8(float *x);
float xl_sum32(float *x);
float xl_max8(float *x);
float xl_mean8(float *x);
void xl_softmax8(float *out, float *x);
void xl_addrow(float *out, float *a, float *b);
void xl_addcol(float *out, float *a, float *b);
void xl_matmul(float *out, float *a, float *b);

static int fails;

static void check(const char *name, const float *got, const float *want, int n, float tol) {
    float worst = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(got[i] - want[i]);
        float s = fabsf(want[i]) > 1.0f ? fabsf(want[i]) : 1.0f;
        if (d / s > worst) worst = d / s;
    }
    printf("CHECK %s %.3g\n", name, (double)worst);
    if (!(worst <= tol)) {
        printf("FAIL %s: worst %g > tolerance %g\n", name, (double)worst, (double)tol);
        fails++;
    }
}

static void print_arr(const char *tag, const float *x, int n) {
    printf("%s", tag);
    for (int i = 0; i < n; i++) printf(" %a", (double)x[i]);
    printf("\n");
}

static uint32_t rs = 2463534242u;
static uint32_t rnd_u32(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float rnd_f(void) { return (float)(int32_t)(rnd_u32() >> 9) * (1.0f / 8388608.0f) - 1.0f; }

/* ---- naive references, written independently of lib/tensor.xl ---- */
static void ref_add(float *o, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) o[i] = a[i] + b[i];
}
static void ref_mul(float *o, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) o[i] = a[i] * b[i];
}
static void ref_scale(float *o, const float *a, float s, int n) {
    for (int i = 0; i < n; i++) o[i] = a[i] * s;
}
static void ref_relu(float *o, const float *a, int n) {
    for (int i = 0; i < n; i++) o[i] = a[i] > 0.0f ? a[i] : 0.0f;
}
static float ref_sum(const float *x, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)x[i];
    return (float)s;
}
static float ref_max(const float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    return m;
}
static float ref_mean(const float *x, int n) { return ref_sum(x, n) / (float)n; }
static void ref_softmax(float *o, const float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    double s = 0.0;
    for (int i = 0; i < n; i++) { o[i] = expf(x[i] - m); s += (double)o[i]; }
    for (int i = 0; i < n; i++) o[i] /= (float)s;
}
static void ref_addrow(float *o, const float *a, const float *b, int m, int n) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) o[i * n + j] = a[i * n + j] + b[j];
}
static void ref_addcol(float *o, const float *a, const float *b, int m, int n) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) o[i * n + j] = a[i * n + j] + b[i];
}
static void ref_matmul(float *o, const float *a, const float *b, int M, int K, int N) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += (double)a[i * K + k] * (double)b[k * N + j];
            o[i * N + j] = (float)acc;
        }
}

int main(void) {
    float a[32], b[32], got[32], want[32];
    for (int i = 0; i < 32; i++) { a[i] = rnd_f(); b[i] = rnd_f(); }

    /* ---- elementwise: one generic definition, instantiated at 8 and 32 ---- */
    xl_add8(got, a, b);
    ref_add(want, a, b, 8);
    check("add8", got, want, 8, 0.0f);
    print_arr("IN add8", a, 8); print_arr("IN add8", b, 8); print_arr("OUT add8", got, 8);

    xl_add32(got, a, b);
    ref_add(want, a, b, 32);
    check("add32", got, want, 32, 0.0f);

    xl_mul8(got, a, b);
    ref_mul(want, a, b, 8);
    check("mul8", got, want, 8, 0.0f);
    print_arr("IN mul8", a, 8); print_arr("IN mul8", b, 8); print_arr("OUT mul8", got, 8);

    float k = -1.5f;
    xl_scale8(got, a, k);
    ref_scale(want, a, k, 8);
    check("scale8", got, want, 8, 0.0f);
    print_arr("IN scale8", a, 8); print_arr("IN scale8", &k, 1); print_arr("OUT scale8", got, 8);

    xl_relu8(got, a);
    ref_relu(want, a, 8);
    check("relu8", got, want, 8, 0.0f);
    print_arr("IN relu8", a, 8); print_arr("OUT relu8", got, 8);

    /* ---- reductions ---- */
    got[0] = xl_sum8(a);
    want[0] = ref_sum(a, 8);
    check("sum8", got, want, 1, 0.0f);
    print_arr("IN sum8", a, 8); print_arr("OUT sum8", got, 1);

    got[0] = xl_sum32(a);
    want[0] = ref_sum(a, 32);
    check("sum32", got, want, 1, 0.0f);

    got[0] = xl_max8(a);
    want[0] = ref_max(a, 8);
    check("max8", got, want, 1, 0.0f);
    print_arr("IN max8", a, 8); print_arr("OUT max8", got, 1);

    got[0] = xl_mean8(a);
    want[0] = ref_mean(a, 8);
    check("mean8", got, want, 1, 1e-6f);
    print_arr("IN mean8", a, 8); print_arr("OUT mean8", got, 1);

    /* ---- softmax ---- */
    xl_softmax8(got, a);
    ref_softmax(want, a, 8);
    check("softmax8", got, want, 8, 1e-6f);
    print_arr("IN softmax8", a, 8); print_arr("OUT softmax8", got, 8);

    /* ---- broadcast, 2-D ---- */
    float m34[12], v4[4], v3[3], got12[12], want12[12];
    for (int i = 0; i < 12; i++) m34[i] = rnd_f();
    for (int i = 0; i < 4; i++) v4[i] = rnd_f();
    for (int i = 0; i < 3; i++) v3[i] = rnd_f();

    xl_addrow(got12, m34, v4);
    ref_addrow(want12, m34, v4, 3, 4);
    check("addrow", got12, want12, 12, 0.0f);
    print_arr("IN addrow", m34, 12); print_arr("IN addrow", v4, 4); print_arr("OUT addrow", got12, 12);

    xl_addcol(got12, m34, v3);
    ref_addcol(want12, m34, v3, 3, 4);
    check("addcol", got12, want12, 12, 0.0f);
    print_arr("IN addcol", m34, 12); print_arr("IN addcol", v3, 3); print_arr("OUT addcol", got12, 12);

    /* ---- generic matmul 3x4 * 4x5 ---- */
    float b45[20], got15[15], want15[15];
    for (int i = 0; i < 20; i++) b45[i] = rnd_f();
    xl_matmul(got15, m34, b45);
    ref_matmul(want15, m34, b45, 3, 4, 5);
    check("matmul", got15, want15, 15, 1e-6f);
    print_arr("IN matmul", m34, 12); print_arr("IN matmul", b45, 20); print_arr("OUT matmul", got15, 15);

    /* ---- Tensor record: elementwise, shape propagation, reductions ---- */
    Tensor ta, tb, tc, bad;
    if (!xl_tensor_init(&ta, 2, 4) || !xl_tensor_init(&tb, 2, 4) || !xl_tensor_init(&bad, 4, 2)) {
        printf("FAIL tensor_init rejected a valid shape\n"); fails++;
    }
    for (int i = 0; i < 8; i++) { ta.data[i] = rnd_f(); tb.data[i] = rnd_f(); }

    if (!xl_tensor_add(&tc, &ta, &tb)) { printf("FAIL tensor_add rejected equal shapes\n"); fails++; }
    ref_add(want, ta.data, tb.data, 8);
    check("tensor_add", tc.data, want, 8, 0.0f);
    if (tc.rows != 2 || tc.cols != 4) { printf("FAIL tensor_add did not propagate the shape\n"); fails++; }
    print_arr("IN tensor_add", ta.data, 8); print_arr("IN tensor_add", tb.data, 8);
    print_arr("OUT tensor_add", tc.data, 8);

    xl_tensor_mul(&tc, &ta, &tb);
    ref_mul(want, ta.data, tb.data, 8);
    check("tensor_mul", tc.data, want, 8, 0.0f);

    xl_tensor_scale(&tc, &ta, k);
    ref_scale(want, ta.data, k, 8);
    check("tensor_scale", tc.data, want, 8, 0.0f);

    xl_tensor_relu(&tc, &ta);
    ref_relu(want, ta.data, 8);
    check("tensor_relu", tc.data, want, 8, 0.0f);

    got[0] = xl_tensor_sum(&ta);
    want[0] = ref_sum(ta.data, 8);
    check("tensor_sum", got, want, 1, 0.0f);
    print_arr("IN tensor_sum", ta.data, 8); print_arr("OUT tensor_sum", got, 1);

    got[0] = xl_tensor_max(&ta);
    want[0] = ref_max(ta.data, 8);
    check("tensor_max", got, want, 1, 0.0f);

    got[0] = xl_tensor_mean(&ta);
    want[0] = ref_mean(ta.data, 8);
    check("tensor_mean", got, want, 1, 1e-6f);

    /* shape and capacity errors are rejected, not silently accepted */
    if (xl_tensor_add(&tc, &ta, &bad)) { printf("FAIL tensor_add accepted a shape mismatch\n"); fails++; }
    if (xl_tensor_init(&tc, 17, 16)) { printf("FAIL tensor_init accepted 272 > TCAP elements\n"); fails++; }
    if (!xl_tensor_init(&tc, 16, 16)) { printf("FAIL tensor_init rejected exactly TCAP elements\n"); fails++; }

    /* ---- Tensor record: matmul and softmax ---- */
    Tensor t1, t2, t3;
    xl_tensor_init(&t1, 3, 4);
    xl_tensor_init(&t2, 4, 5);
    for (int i = 0; i < 12; i++) t1.data[i] = rnd_f();
    for (int i = 0; i < 20; i++) t2.data[i] = rnd_f();
    if (!xl_tensor_matmul(&t3, &t1, &t2)) { printf("FAIL tensor_matmul rejected 3x4 * 4x5\n"); fails++; }
    ref_matmul(want15, t1.data, t2.data, 3, 4, 5);
    check("tensor_matmul", t3.data, want15, 15, 1e-6f);
    if (t3.rows != 3 || t3.cols != 5) { printf("FAIL tensor_matmul did not propagate the shape\n"); fails++; }
    print_arr("IN tensor_matmul", t1.data, 12); print_arr("IN tensor_matmul", t2.data, 20);
    print_arr("OUT tensor_matmul", t3.data, 15);

    Tensor s1, s2;
    xl_tensor_init(&s1, 2, 4);
    for (int i = 0; i < 8; i++) s1.data[i] = rnd_f();
    if (!xl_tensor_softmax(&s2, &s1)) { printf("FAIL tensor_softmax rejected 2x4\n"); fails++; }
    for (int r = 0; r < 2; r++) ref_softmax(want + r * 4, s1.data + r * 4, 4);
    check("tensor_softmax", s2.data, want, 8, 1e-6f);
    print_arr("IN tensor_softmax", s1.data, 8); print_arr("OUT tensor_softmax", s2.data, 8);

    Tensor mm1, mm2;
    xl_tensor_init(&mm1, 2, 4);
    xl_tensor_init(&mm2, 2, 4);
    if (xl_tensor_matmul(&tc, &mm1, &mm2)) { printf("FAIL tensor_matmul accepted 2x4 * 2x4\n"); fails++; }

    if (fails) { printf("FAILED %d checks\n", fails); return 1; }
    printf("tensor: all parity checks passed\n");
    return 0;
}
"""


def _softmax(x):
    e = np.exp(x - x.max(), dtype=np.float32)
    return (e / e.sum(dtype=np.float32)).astype(np.float32)


# tag -> function(input arrays) -> expected output array (numpy semantics)
NUMPY_REF = {
    "add8": lambda xs: xs[0] + xs[1],
    "mul8": lambda xs: xs[0] * xs[1],
    "scale8": lambda xs: xs[0] * xs[1][0],
    "relu8": lambda xs: np.maximum(xs[0], np.float32(0)),
    "sum8": lambda xs: np.array([xs[0].astype(np.float64).sum()], dtype=np.float32),
    "max8": lambda xs: np.array([xs[0].max()], dtype=np.float32),
    "mean8": lambda xs: np.array([xs[0].mean()], dtype=np.float32),
    "softmax8": lambda xs: _softmax(xs[0]),
    "addrow": lambda xs: (xs[0].reshape(3, 4) + xs[1]).reshape(-1),
    "addcol": lambda xs: (xs[0].reshape(3, 4) + xs[1][:, None]).reshape(-1),
    "matmul": lambda xs: (xs[0].reshape(3, 4) @ xs[1].reshape(4, 5)).reshape(-1),
    "tensor_add": lambda xs: xs[0] + xs[1],
    "tensor_sum": lambda xs: np.array([xs[0].astype(np.float64).sum()], dtype=np.float32),
    "tensor_matmul": lambda xs: (xs[0].reshape(3, 4) @ xs[1].reshape(4, 5)).reshape(-1),
    "tensor_softmax": lambda xs: np.stack(
        [_softmax(xs[0].reshape(2, 4)[r]) for r in range(2)]).reshape(-1),
}


class TestTensor(unittest.TestCase):
    def test_parity(self):
        code, manifest, _ = xlc.compile_path(os.path.join(ROOT, "lib", "tensor.xl"))
        self.assertEqual(EXPORTS, {m["name"] for m in manifest})
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "tensor.c")
            drv = os.path.join(d, "main.c")
            exe = os.path.join(d, "tensor.exe" if os.name == "nt" else "tensor")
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
            self.assertIn("tensor: all parity checks passed", run.stdout)
            if np is not None:
                self._check_numpy(run.stdout)

    def _check_numpy(self, stdout):
        ins, outs = {}, {}
        for line in stdout.splitlines():
            p = line.split()
            if len(p) < 2 or p[0] not in ("IN", "OUT"):
                continue
            arr = np.array([float.fromhex(v) for v in p[2:]], dtype=np.float32)
            if p[0] == "IN":
                ins.setdefault(p[1], []).append(arr)
            else:
                outs[p[1]] = arr
        checked = 0
        for tag, ref in NUMPY_REF.items():
            want = np.asarray(ref(ins[tag]), dtype=np.float32)
            np.testing.assert_allclose(outs[tag], want, rtol=1e-5, atol=1e-5,
                                       err_msg=tag)
            checked += 1
        self.assertGreaterEqual(checked, len(NUMPY_REF))


if __name__ == "__main__":
    unittest.main()
