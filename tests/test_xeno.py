#!/usr/bin/env python3
"""XENO codec tests (issue #6): lib/xeno.xl against the C reference.

Run: python tests/test_xeno.py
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

N = 32768
B = 8
ENC_N = (N // B) * (B + 1)

DRIVER = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define N 32768
#define B 8
#define NB (N / B)
#define ENC_N (NB * (B + 1))

void xl_bf16_pack(uint16_t *out, float *in);
void xl_bf16_unpack(float *out, uint16_t *in);
void xl_xeno_pack(uint8_t *enc, float *in);
void xl_xeno_unpack(float *out, uint8_t *enc);

void cref_bf16_pack_f32(uint16_t *out, float *in);
void cref_bf16_unpack_f32(float *out, uint16_t *in);
void cref_xeno_bf16_pack_unpack_f32(float *out, float *in);

static uint32_t rs = 2463534242u;
static uint32_t rnd_u32(void) {
    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
    return rs;
}
static float rnd_f(void) {
    return (float)(int32_t)(rnd_u32() >> 9) * (1.0f / 8388608.0f) - 1.0f;
}
static float rnd_gauss(void) {
    return (rnd_f() + rnd_f() + rnd_f() + rnd_f()) * 2.0f;
}

int main(void) {
    static float x[N], y[N], ref[N], out[N];
    static uint16_t q[N], qref[N];
    static uint8_t enc[ENC_N];
    int fail = 0;

    /* mixed magnitudes plus the awkward bit patterns */
    for (int i = 0; i < N; i++) x[i] = rnd_gauss();
    x[0] = 0.0f; x[1] = -0.0f; x[2] = INFINITY; x[3] = -INFINITY;
    x[4] = NAN; x[5] = 1e-40f; x[6] = 3.4028235e38f; x[7] = -1e-40f;

    /* 1. bf16 pack: bit-for-bit against the C reference */
    xl_bf16_pack(q, x);
    cref_bf16_pack_f32(qref, x);
    if (memcmp(q, qref, sizeof(q)) != 0) { printf("FAIL bf16_pack parity\n"); fail = 1; }

    /* 2. bf16 unpack parity, and the full round trip against cref's */
    xl_bf16_unpack(out, q);
    cref_bf16_unpack_f32(ref, qref);
    if (memcmp(out, ref, sizeof(out)) != 0) { printf("FAIL bf16_unpack parity\n"); fail = 1; }
    cref_xeno_bf16_pack_unpack_f32(ref, x);
    if (memcmp(out, ref, sizeof(out)) != 0) { printf("FAIL bf16 round-trip parity\n"); fail = 1; }

    /* 3. block codec: error against the bf16 decode of the same input */
    for (int i = 0; i < N; i++) y[i] = rnd_gauss();
    for (int i = 0; i < N; i += 97) y[i] = 0.0f;
    xl_bf16_pack(q, y);
    xl_bf16_unpack(ref, q);
    xl_xeno_pack(enc, y);
    xl_xeno_unpack(out, enc);

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    for (int blk = 0; blk < NB; blk++) {
        float mx = 0.0f;
        for (int j = 0; j < B; j++) {
            float a = fabsf(ref[blk * B + j]);
            if (a > mx) mx = a;
        }
        for (int j = 0; j < B; j++) {
            int i = blk * B + j;
            float d = fabsf(out[i] - ref[i]);
            if (d > worst_abs) worst_abs = d;
            if (d > mx / 32.0f) { printf("FAIL abs error %g at %d\n", d, i); fail = 1; }
            if (fabsf(ref[i]) >= mx / 16.0f && ref[i] != 0.0f) {
                float r = d / fabsf(ref[i]);
                if (r > worst_rel) worst_rel = r;
                if (r > 0.05f) { printf("FAIL rel error %g at %d\n", r, i); fail = 1; }
            }
        }
    }

    /* the ratio is measured from the real buffers, not a paper figure */
    printf("bf16 bits/weight: %.2f\n", 8.0 * sizeof(q) / N);
    printf("xeno bits/weight: %.2f\n", 8.0 * sizeof(enc) / N);
    printf("xeno worst rel error: %.4f\n", worst_rel);
    printf("xeno worst abs error: %g\n", worst_abs);
    return fail;
}
"""


class TestXenoCodec(unittest.TestCase):
    def test_codec_matches_reference(self):
        code, manifest, _ = xlc.compile_path(os.path.join(ROOT, "lib", "xeno.xl"))
        self.assertEqual(
            {m["name"] for m in manifest},
            {
                "bf16_pack", "bf16_unpack", "xeno_pack", "xeno_unpack",
                "bf16_pack_dyn", "bf16_unpack_dyn", "xeno_pack_dyn", "xeno_unpack_dyn",
            },
        )
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "xeno.c")
            drv = os.path.join(d, "main.c")
            exe = os.path.join(d, "xeno.exe" if os.name == "nt" else "xeno")
            with open(c, "w") as f:
                f.write(code)
            with open(drv, "w") as f:
                f.write(DRIVER)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"),
                 c, drv, os.path.join(ROOT, "bench", "cref.c"), "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("bf16 bits/weight: 16.00", run.stdout)
            self.assertIn("xeno bits/weight: 9.00", run.stdout)


if __name__ == "__main__":
    unittest.main()
