#!/usr/bin/env python3
"""SIMD codegen tests: guarded vector paths, @align(64) SoA structs.

Run: python tests/test_simd_codegen.py (needs gcc for the end-to-end cases)
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

GCC = shutil.which("gcc")


def compile_src(src):
    return xlc.compile_source(src)


def build(code, driver, flags, d):
    """Compile the generated C with a driver appended, return the program's stdout."""
    c = os.path.join(d, "gen.c")
    exe = os.path.join(d, "t.exe")
    # one translation unit: the driver sees the generated struct typedefs
    with open(c, "w", encoding="utf-8") as f:
        f.write(code + "\n" + driver)
    r = subprocess.run(
        ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
         "-I", os.path.join(ROOT, "runtime")] + flags + [c, "-lm", "-o", exe],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(r.stderr)
    run = subprocess.run([exe], capture_output=True, text=True)
    if run.returncode != 0:
        raise AssertionError(run.stdout + run.stderr)
    return run.stdout


@unittest.skipUnless(GCC, "gcc is required for the end-to-end cases")
class TestAlign(unittest.TestCase):
    SRC = """
@align(64)
struct Block {
  a: f32[16]
  b: i32[4]
}

@export
fn touch(p: &Block) -> f32 {
  p.a[0] = 1.0
  return p.a[0]
}
"""
    DRIVER = """
#include <stdalign.h>
#include <stdint.h>
#include <stdio.h>
#include "xl_runtime.h"
float xl_touch(Block *p);
int main(void) {
    Block b;
    printf("%zu %d %d\\n", alignof(Block), (int)(((uintptr_t)&b) % 64 == 0),
           (int)alignof(b.a));
    printf("%g\\n", (double)xl_touch(&b));
    return 0;
}
"""

    def test_align_64_soa(self):
        code, _ = compile_src(self.SRC)
        self.assertIn("__attribute__((aligned(64)))", code)
        self.assertIn("float a[16] __attribute__((aligned(64)));", code)
        with tempfile.TemporaryDirectory() as d:
            out = build(code, self.DRIVER, ["-O2"], d)
        # the whole struct and every field plane are 64-aligned
        self.assertEqual(out.splitlines()[0], "64 1 64")

    def test_align_is_a_power_of_two(self):
        with self.assertRaises(xlc.XLError) as cm:
            compile_src("@align(3)\nstruct S { a: f32 }\n")
        self.assertIn("power of two", cm.exception.msg)
        with self.assertRaises(xlc.XLError):
            compile_src("@align(0)\nstruct S { a: f32 }\n")

    def test_align_only_on_structs(self):
        with self.assertRaises(xlc.XLError) as cm:
            compile_src("@align(64)\nfn f(x: f32) -> f32 { return x }\n")
        self.assertIn("struct declarations", cm.exception.msg)

    def test_no_align_leaves_the_struct_plain(self):
        code, _ = compile_src("struct S { a: f32 }\n")
        self.assertNotIn("aligned", code)


@unittest.skipUnless(GCC, "gcc is required for the end-to-end cases")
class TestSimd(unittest.TestCase):
    SRC = """
const N: usize = 64
const COLS: usize = 16
const BLOCKS: usize = N / COLS

@export
fn pack(q: i8[N], scale: f32[BLOCKS], x: f32[N]) -> void {
  for blk in 0..BLOCKS {
    let mx: f32 = 0.0
    for i in 0..COLS {
      let av: f32 = fabs(x[blk * COLS + i])
      if av > mx { mx = av }
    }
    let s: f32 = mx / 127.0
    scale[blk] = s
    if s == 0.0 {
      for i in 0..COLS { q[blk * COLS + i] = 0 }
    } else {
      for i in 0..COLS {
        let v: i32 = clamp(i32(round(x[blk * COLS + i] / s)), -127, 127)
        q[blk * COLS + i] = i8(v)
      }
    }
  }
}

@export
fn dot(a: f32[N], b: f32[N]) -> f32 {
  let s: f32 = 0.0
  for i in 0..N { s += a[i] * b[i] }
  return s
}

@export
fn rmax(in: f32[N]) -> f32 {
  let m: f32 = -3.4028235e38
  for i in 0..N { if in[i] > m { m = in[i] } }
  return m
}
"""
    DRIVER = """
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include "xl_runtime.h"
#define N 64
#define COLS 16
#define BLOCKS (N / COLS)
void xl_pack(int8_t *q, float *scale, float *x);
float xl_dot(float *a, float *b);
float xl_rmax(float *in);
int main(void) {
    static float x[N], a[N], b[N], scale[BLOCKS];
    static int8_t q[N];
    static const float sp[8] = {0.0f, -0.0f, INFINITY, -INFINITY, NAN, 1e-40f, 0.5f, -0.5f};
    for (int i = 0; i < N; ++i) {
        /* finite values for the int pack: its cast is undefined for inf/nan */
        x[i] = (i % 5 == 0) ? 0.0f : 0.3f * (float)i - 4.0f;
        a[i] = sp[i & 7];
        b[i] = sp[(i + 2) & 7];
    }
    x[1] = -0.0f;
    x[2] = 1e-40f;
    xl_pack(q, scale, x);
    for (int i = 0; i < N; ++i) printf("q %d\\n", (int)q[i]);
    for (int i = 0; i < BLOCKS; ++i) printf("s %.9g\\n", (double)scale[i]);
    printf("dot %a\\n", (double)xl_dot(a, b));
    printf("rmax %a\\n", (double)xl_rmax(a));
    return 0;
}
"""
    AVX = ["-O2", "-mavx2", "-mfma"]
    SCALAR = ["-O2"]

    def test_guarded_code(self):
        code, _ = compile_src(self.SRC)
        self.assertIn("#if defined(__AVX2__)", code)
        self.assertIn("#elif defined(__ARM_NEON)", code)
        self.assertIn("_mm256_", code)
        self.assertIn("vmaxq_f32", code)
        # the scalar body is still there for an ISA without either path
        self.assertIn("#else", code)

    def test_vector_and_scalar_agree(self):
        code, _ = compile_src(self.SRC)
        with tempfile.TemporaryDirectory() as d:
            scalar = build(code, self.DRIVER, self.SCALAR, d)
        with tempfile.TemporaryDirectory() as d:
            avx = build(code, self.DRIVER, self.AVX, d)
        s_lines, v_lines = scalar.splitlines(), avx.splitlines()
        self.assertEqual(len(s_lines), len(v_lines))
        for s, v in zip(s_lines, v_lines):
            tag = s.split()[0]
            if tag in ("q",):
                self.assertEqual(s, v)  # int8 output must match exactly
            elif tag in ("s",):
                self.assertAlmostEqual(float(s.split()[1]), float(v.split()[1]),
                                       delta=1e-6)
            else:
                fs, fv = float.fromhex(s.split()[1]), float.fromhex(v.split()[1])
                if fs != fs or fv != fv:  # NaN
                    self.assertTrue(fs != fs and fv != fv)
                else:
                    self.assertAlmostEqual(fs, fv, delta=1e-3 * max(1.0, abs(fs)))

    def test_fallback_without_avx2(self):
        # no -mavx2: only the scalar branch is compiled, and it still builds
        code, _ = compile_src(self.SRC)
        with tempfile.TemporaryDirectory() as d:
            out = build(code, self.DRIVER, ["-O2"], d)
        self.assertIn("q ", out)


@unittest.skipUnless(GCC, "gcc is required for the end-to-end cases")
class TestStream(unittest.TestCase):
    """@stream: non-temporal (RFO-bypass) stores for write-only aligned output."""
    SRC = """
const N: usize = 64

@stream
@export
fn scale(out: f32[N], in: f32[N], k: f32) -> void {
  for i in 0..N { out[i] = in[i] * k }
}
"""
    DRIVER = """
#include <stdint.h>
#include <stdio.h>
#include "xl_runtime.h"
#define N 64
void xl_scale(float *out, float *in, float k);
int main(void) {
    static float in[N];
    static float out[N] __attribute__((aligned(32)));
    for (int i = 0; i < N; ++i) { in[i] = 0.5f * (float)i - 7.0f; out[i] = 1234.0f; }
    xl_scale(out, in, 3.0f);
    int bad = 0;
    for (int i = 0; i < N; ++i) if (out[i] != in[i] * 3.0f) bad++;
    printf("align %d bad %d\\n", (int)(((uintptr_t)out) % 32 == 0), bad);
    return 0;
}
"""
    AVX = ["-O2", "-mavx2", "-mfma"]

    def test_stream_emits_nt_stores(self):
        code, _ = compile_src(self.SRC)
        self.assertIn("_mm256_stream_ps", code)
        self.assertIn("_mm_sfence", code)

    def test_stream_results_match(self):
        code, _ = compile_src(self.SRC)
        with tempfile.TemporaryDirectory() as d:
            out = build(code, self.DRIVER, self.AVX, d)
        # output was 32-aligned and every element equals the scalar product
        self.assertEqual(out.strip(), "align 1 bad 0")

    def test_stream_without_vector_loop_has_no_fence(self):
        # no vector store -> no sfence (and so no dependency on immintrin.h)
        code, _ = compile_src("@stream\nfn f(x: f32) -> f32 { return x }\n")
        self.assertNotIn("_mm_sfence", code)
        self.assertNotIn("_mm256_stream", code)

    def test_stream_takes_no_arguments(self):
        with self.assertRaises(xlc.XLError) as cm:
            compile_src("@stream(3)\nfn f(x: f32) -> f32 { return x }\n")
        self.assertIn("no arguments", cm.exception.msg)


if __name__ == "__main__":
    unittest.main()
