#!/usr/bin/env python3
"""Compiler tests for XL v0.1. Run: python xeno-lang/tests/test_xlc.py"""
import os
import json
import platform
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

IS_X86_64 = platform.machine().lower() in ("x86_64", "amd64")

import xlc  # noqa: E402


def compile_src(src):
    return xlc.compile_source(src)


class TestXL(unittest.TestCase):
    def test_dot(self):
        code, manifest = compile_src("""
const N: usize = 8
@export
fn dot(a: f32[N], b: f32[N]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..N { acc += a[i] * b[i] }
  return acc
}
""")
        self.assertIn("float xl_dot(float *restrict a, float *restrict b)", code)
        self.assertEqual(manifest[0]["name"], "dot")
        self.assertEqual(manifest[0]["args"][0]["len"], 8)

    def test_bitwise_and_hex(self):
        code, _ = compile_src("""
@export
fn mix(x: u32, y: u32) -> u32 {
  let z: u32 = x ^ (y << 3)
  z = z & 0xFFFF
  z |= (x >> 2)
  return ~z
}
""")
        self.assertIn("0xFFFF", code)
        self.assertIn("^", code)

    def test_2d_index(self):
        code, _ = compile_src("""
const M: usize = 4
const N: usize = 8
@export
fn first(m: f32[M][N], out: f32[M]) -> void {
  for i in 0..M { out[i] = m[i, 0] }
}
""")
        self.assertIn("(m)[(i)*8 + 0]", code)

    def test_local_array_and_ternary(self):
        code, _ = compile_src("""
const N: usize = 4
@export
fn f(x: f32[N]) -> f32 {
  let t: f32[N]
  for i in 0..N { t[i] = x[i] > 0.0 ? x[i] : 0.0 }
  return t[0]
}
""")
        self.assertIn("float t[4] = {0};", code)

    def test_array_copy(self):
        code, _ = compile_src("""
const N: usize = 4
fn g(x: f32[N]) -> f32 {
  let t: f32[N] = x
  return t[0]
}
""")
        self.assertIn("memcpy(t, x, sizeof(t));", code)

    def test_shape_error(self):
        with self.assertRaises(xlc.XLError):
            compile_src("""
const N: usize = 4
fn f(a: f32[N]) -> f32 { return a[0] }
fn g(a: f32[8]) -> f32 { return f(a) }
""")

    def test_hex_literal_with_e_digit(self):
        # 0x1e is 30, not a float literal: it must not gain an 'f' suffix
        code, _ = compile_src("""
fn f() -> i32 { let a: i32 = 0x1e return a }
""")
        self.assertIn("0x1e;", code)
        self.assertNotIn("0x1ef", code)

    def test_const_eval_bitwise_and_hex(self):
        code, _ = compile_src("""
const N: usize = 1 << 4
const H: usize = 0xE
fn f(x: f32[N]) -> f32 { let t: f32[H] = 0x0 return t[0] + x[0] }
""")
        self.assertIn("float t[14]", code)

    def test_array_copy_shape_mismatch(self):
        with self.assertRaises(xlc.XLError):
            compile_src("""
const N: usize = 4
fn f(x: f32[2]) -> f32 { let t: f32[N] = x return t[0] }
""")

    def test_returns_requires_both_branches(self):
        with self.assertRaises(xlc.XLError):
            compile_src("""
fn f(x: f32) -> f32 {
  if x > 0.0 { let y: f32 = 1.0 } else { return 2.0 }
}
""")

    def test_no_traceback_on_missing_file(self):
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "xlc.py"), "nope_does_not_exist.xl",
             "-o", os.path.join(tempfile.gettempdir(), "nope.c")],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("xlc: error:", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_return_newline(self):
        # `return` alone on a line must not swallow the next expression
        code, _ = compile_src("""
fn g() { }
fn f() {
  return
  1 + 2
}
""")
        self.assertIn("return;", code)
        self.assertIn("(1 + 2);", code)

    def test_loop_semantics(self):
        with self.assertRaises(xlc.XLError):
            compile_src("fn f() { for i in 0..4 { i = 2 } }")
        with self.assertRaises(xlc.XLError):
            compile_src("fn f() { for i in 0.0..4 { } }")
        code, _ = compile_src("""
fn f(n: usize) -> usize {
  let c: usize = 0
  for i in 0..n { c += i }
  return c
}
""")
        self.assertIn("const size_t _end = (size_t)(n);", code)

    def test_unknown_attribute(self):
        with self.assertRaises(xlc.XLError):
            compile_src("@exprot fn f() -> i32 { return 1 }")

    def test_restrict_alias(self):
        with self.assertRaises(xlc.XLError):
            compile_src("""
fn g(a: f32[4], b: f32[4]) -> f32 { return a[0] + b[0] }
fn h(x: f32[4]) -> f32 { return g(x, x) }
""")
        compile_src("""
fn g(a: f32[4], b: f32[4]) -> f32 { return a[0] + b[0] }
fn h(x: f32[4], y: f32[4]) -> f32 { return g(x, y) }
""")

    def test_restrict_alias_through_view_binding(self):
        # a let-bound view does not hide that it aliases its base
        with self.assertRaises(xlc.XLError):
            compile_src("""
fn g(a: f32[4], b: f32[4]) -> f32 { return a[0] + b[0] }
fn h(x: f32[8]) -> f32 {
  let v: &f32[4] = x[0..4]
  return g(v, x[0..4])
}
""")
        # ... or the base of a nested view
        with self.assertRaises(xlc.XLError):
            compile_src("""
fn g(a: f32[4], b: f32[4]) -> f32 { return a[0] + b[0] }
fn h(x: f32[8]) -> f32 {
  let v: &f32[8] = x[0..8]
  let w: &f32[4] = v[0..4]
  return g(w, x[0..4])
}
""")
        # disjoint ranges of the same array stay legal through a binding
        compile_src("""
fn g(a: f32[4], b: f32[4]) -> f32 { return a[0] + b[0] }
fn h(x: f32[8]) -> f32 {
  let v: &f32[4] = x[0..4]
  return g(v, x[4..8])
}
""")

    def test_operator_operand_types(self):
        for src in ("fn f(a: f32, b: f32) -> f32 { return a % b }",
                    "fn f(a: f32, b: f32) -> f32 { return a & b }",
                    "fn f(a: bool, b: bool) -> bool { return a + b }"):
            with self.assertRaises(xlc.XLError):
                compile_src(src)

    def test_scalar_only_builtins(self):
        with self.assertRaises(xlc.XLError):
            compile_src("fn f(a: f32[4]) -> f32 { return min(a, a) }")

    def test_reserved_function_name(self):
        with self.assertRaises(xlc.XLError):
            compile_src("fn sqrt(x: f32) -> f32 { return x }")

    def test_void_param(self):
        with self.assertRaises(xlc.XLError):
            compile_src("fn f(x: void) { }")

    def test_call_argument_type(self):
        with self.assertRaises(xlc.XLError):
            compile_src("fn g(x: i32) -> i32 { return x }\nfn f(b: bool) -> i32 { return g(b) }")

    def test_index_normalized_to_usize(self):
        code, _ = compile_src("fn f(a: f32[4], i: i32) -> f32 { return a[i] }")
        self.assertIn("(size_t)(i)", code)

    def test_promoted_math_suffix(self):
        code, _ = compile_src("fn f(x: f32, y: f64) -> f64 { return pow(x, y) }")
        self.assertIn("pow(", code)  # not powf: one argument is f64
        code, _ = compile_src("fn f(x: f32) -> f32 { return sqrt(x) }")
        self.assertIn("sqrtf(", code)

    def test_f64_rejected_by_fast_primitive(self):
        with self.assertRaises(xlc.XLError):
            compile_src("fn f(x: f64) -> f64 { return exp_fast(x) }")

    def test_export_uses_xl_export(self):
        code, _ = compile_src("@export fn f(x: f32) -> f32 { return x }")
        self.assertIn("XL_EXPORT float xl_f(float x)", code)

    def test_const_forward_reference_and_types(self):
        code, _ = compile_src("""
const A: usize = B + 1
const B: usize = 4
const PI: f32 = 3.14159
const FLAG: bool = true
fn f() -> f32 { let t: f32[A] = 0.0 if FLAG { return t[0] + PI } return t[0] }
""")
        self.assertIn("float t[5]", code)
        self.assertIn("3.14159", code)
        self.assertIn("if (true)", code)

    def test_const_errors(self):
        with self.assertRaises(xlc.XLError):
            compile_src("const A: usize = B\nconst B: usize = A")
        with self.assertRaises(xlc.XLError):
            compile_src("const A: usize = 1\nconst A: usize = 2")
        with self.assertRaises(xlc.XLError):
            compile_src("const X: usize = 1.5\nfn f(a: f32[X]) -> f32 { return a[0] }")

    def test_array_literal(self):
        code, _ = compile_src("""
@export
fn f(x: f32[4]) -> f32 {
  let a: f32[4] = [1.0, 2.0, 3.0, 4.0]
  return a[0] + x[0]
}
""")
        self.assertIn("{1.0f, 2.0f, 3.0f, 4.0f}", code)
        with self.assertRaises(xlc.XLError):
            compile_src("@export fn f() -> f32 { let a: f32[4] = [1.0, 2.0] return a[0] }")

    def test_extern_fn(self):
        code, _ = compile_src("""
extern fn sqrtf(x: f32) -> f32
@export
fn f(x: f32) -> f32 { return sqrtf(x) }
""")
        self.assertIn("extern float sqrtf(float x);", code)
        self.assertIn("return sqrtf(x);", code)
        self.assertNotIn("xl_sqrtf", code)

    def test_math_builtins(self):
        code, _ = compile_src("fn f(x: f32) -> f32 { return trunc(x) + abs(x) }")
        self.assertIn("truncf(", code)
        self.assertIn("fabsf(", code)
        code, _ = compile_src("fn f(x: i32) -> i32 { return abs(x) }")
        self.assertIn("abs(", code)
        # G-C50: the SuperSpear primitives have f64 forms...
        code, _ = compile_src("fn f(x: f64) -> f64 { return mish(x) + huber(x) }")
        self.assertIn("xl_mish_d(", code)
        self.assertIn("xl_huber_d(", code)
        code, _ = compile_src("fn f(x: f32) -> f32 { return mish(x) }")
        self.assertIn("xl_mish(", code)
        self.assertNotIn("xl_mish_d(", code)
        # ...but the fast approximations stay f32-only
        with self.assertRaises(xlc.XLError):
            compile_src("fn f(x: f64) -> f64 { return tanh_fast(x) }")
        code, _ = compile_src(
            "fn f(x: f32, u: f32) -> f32 { return log_fast(x) + erf_fast(x) + "
            "spear_fast_silu(x) + spear_fast_swiglu(x, u) }"
        )
        self.assertIn("xl_log_fast(", code)
        self.assertIn("xl_erf_fast(", code)
        self.assertIn("xl_spear_fast_silu(", code)
        self.assertIn("xl_spear_fast_swiglu(", code)
        with self.assertRaises(xlc.XLError):
            compile_src("fn f(x: f64) -> f64 { return spear_fast_silu(x) }")

    def test_local_shadows_global_const(self):
        code, _ = compile_src("""
const N: usize = 16
@export
fn sum_n(n_val: usize) -> usize {
  let N: usize = n_val
  let acc: usize = 0
  for i in 0..N { acc += i }
  return acc
}
""")
        self.assertIn("_end = (size_t)(N)", code)
        self.assertNotIn("_end = (size_t)(16)", code)

    def test_runtime_header(self):
        # tests/test_runtime.c was never built by anything; run it here
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "rt.exe" if os.name == "nt" else "rt")
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"),
                 os.path.join(HERE, "test_runtime.c"), "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_runtime_fast_math(self):
        # the same C test under the default XL build flags (-ffast-math): the
        # strict-only assertions are compiled out, the fast-math-safe ones run
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "rtf.exe" if os.name == "nt" else "rtf")
            simd_flags = ["-mavx2", "-mfma"] if IS_X86_64 else []
            r = subprocess.run(
                ["gcc", "-std=c11", "-O3", *simd_flags, "-ffast-math",
                 "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"),
                 os.path.join(HERE, "test_runtime.c"), "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_tensor_ops_from_xl(self):
        # the runtime tensor ops called from XL through extern declarations
        src = """
extern fn xl_rt_transpose_f32(dst: f32[6], src: f32[6], rows: usize, cols: usize)
extern fn xl_rt_strided_copy_f32(dst: f32[6], src: f32[6], n: usize, ds: usize, ss: usize)
extern fn xl_rt_gather_f32(dst: f32[6], src: f32[6], idx: usize[6], n: usize)
extern fn xl_rt_acc_sum_f32(x: f32[6], n: usize) -> f32

const N: usize = 6
const R: usize = 2
const C: usize = 3

@export
fn run(a: f32[N], out: f32[N]) -> f32 {
  let t: f32[N]
  xl_rt_transpose_f32(t, a, R, C)
  let idx: usize[N] = [0, 2, 4, 1, 3, 5]
  xl_rt_gather_f32(out, t, idx, N)
  let s: f32[N]
  xl_rt_strided_copy_f32(s, out, 3, 1, 2)
  return xl_rt_acc_sum_f32(s, 3)
}
"""
        driver = """
#include <stdio.h>
float xl_run(float *a, float *out);
int main(void) {
    float a[6] = {1, 2, 3, 4, 5, 6}, out[6];
    float r = xl_run(a, out);
    /* transpose 2x3 -> {1,4,2,5,3,6}, gather -> {1,2,3,4,5,6},
       strided copy (stride 2) -> {1,3,5}, sum -> 9 */
    printf("%f %f %f %f %f %f -> %f\\n", out[0], out[1], out[2], out[3], out[4], out[5], r);
    return (r == 9.0f && out[1] == 2.0f && out[4] == 5.0f) ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "t.c")
            drv = os.path.join(d, "main.c")
            exe = os.path.join(d, "t.exe" if os.name == "nt" else "t")
            code, _ = compile_src(src)
            with open(c, "w") as f:
                f.write(code)
            with open(drv, "w") as f:
                f.write(driver)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"), c, drv, "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_libxl_build_and_link(self):
        # lib/xl.h (versioned header) + libxl.a (static archive), linked in
        tiny = r'''
#include "xl.h"
#include <stdio.h>
int main(void) {
    float a[3] = {1, 2, 3}, b[3];
    xl_rt_copy_f32(b, a, 3);
    printf("%s %u %f\n", xl_version_string(), xl_version(), b[2]);
    return (xl_version() == XL_VERSION && XL_VERSION_MAJOR == 2 && b[2] == 3.0f) ? 0 : 1;
}
'''
        with tempfile.TemporaryDirectory() as d:
            lib = subprocess.run(
                [sys.executable, os.path.join(ROOT, "lib", "build_libxl.py"),
                 "--out", d], capture_output=True, text=True)
            self.assertEqual(lib.returncode, 0, lib.stderr)
            archive = os.path.join(d, "libxl.a")
            self.assertTrue(os.path.exists(archive))
            c = os.path.join(d, "tiny.c")
            exe = os.path.join(d, "tiny.exe" if os.name == "nt" else "tiny")
            with open(c, "w") as f:
                f.write(tiny)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "lib"), c, archive, "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_tensor_ops_numpy_parity(self):
        # pad / concat / ND gather-scatter against numpy; without numpy the
        # test falls back to an independent pure-Python reference
        try:
            import numpy as np
        except ImportError:
            np = None
        driver = r'''
#include "xl_runtime.h"
#include <stdio.h>
static void show(const char *tag, const float *v, size_t n) {
    printf("%s", tag);
    for (size_t i = 0; i < n; ++i) printf(" %a", (double)v[i]);
    printf("\n");
}
int main(void) {
    float src[12];
    for (int i = 0; i < 12; ++i) src[i] = (float)(i + 1);
    float pad[30];
    xl_rt_pad_const_f32(pad, src, 3, 4, 1, 1, -1.0f);
    show("pad_const", pad, 30);
    float edge[40];
    xl_rt_pad_edge_f32(edge, src, 3, 4, 1, 2);
    show("pad_edge", edge, 40);
    float a[6] = {1, 2, 3, 4, 5, 6}, b[4] = {7, 8, 9, 10}, cat[10];
    xl_rt_concat_last_f32(cat, a, b, 2, 3, 2);
    show("concat", cat, 10);
    float cube[24];
    for (int i = 0; i < 24; ++i) cube[i] = (float)i * 0.5f;
    size_t shape[3] = {2, 3, 4};
    size_t ci[15] = {0, 0, 0, 1, 2, 3, 1, 0, 2, 0, 2, 1, 1, 1, 1};
    float g[5];
    xl_rt_gather_nd_f32(g, cube, ci, shape, 3, 5);
    show("gather_nd", g, 5);
    float sc[24];
    xl_rt_fill_f32(sc, 24, 0.0f);
    size_t si[18] = {0, 0, 0, 1, 2, 3, 1, 2, 3, 0, 2, 1, 1, 0, 0, 1, 2, 3};
    float vals[6] = {10, 20, 30, 40, 50, 60};
    xl_rt_scatter_nd_f32(sc, si, vals, shape, 3, 6);
    show("scatter_nd", sc, 24);
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "parity.c")
            exe = os.path.join(d, "parity.exe" if os.name == "nt" else "parity")
            with open(c, "w") as f:
                f.write(driver)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"), c, "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        got = {}
        for line in run.stdout.splitlines():
            tag, *vals = line.split()
            got[tag] = [float.fromhex(v) for v in vals]
        if np is not None:
            want = self._tensor_ops_reference_numpy(np)
            # the pure-Python fallback is the same reference, kept honest
            self.assertEqual(self._tensor_ops_reference_py(), want)
        else:
            want = self._tensor_ops_reference_py()
        self.assertEqual(got, want)

    @staticmethod
    def _tensor_ops_reference_numpy(np):
        src = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
        cube = (np.arange(24, dtype=np.float32) * np.float32(0.5)).reshape(2, 3, 4)
        shape = (2, 3, 4)
        coords = [(0, 0, 0), (1, 2, 3), (1, 0, 2), (0, 2, 1), (1, 1, 1)]
        s_coords = [(0, 0, 0), (1, 2, 3), (1, 2, 3), (0, 2, 1), (1, 0, 0), (1, 2, 3)]
        vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        sc = np.zeros(shape, dtype=np.float32)
        for c, v in zip(s_coords, vals):
            sc[c] = v
        return {
            "pad_const": np.pad(src, ((1, 1), (1, 1)), mode="constant",
                                constant_values=-1).reshape(-1).tolist(),
            "pad_edge": np.pad(src, ((1, 1), (2, 2)), mode="edge").reshape(-1).tolist(),
            "concat": np.concatenate(
                [np.arange(1, 7, dtype=np.float32).reshape(2, 3),
                 np.arange(7, 11, dtype=np.float32).reshape(2, 2)],
                axis=1).reshape(-1).tolist(),
            "gather_nd": cube[tuple(np.array(coords).T)].tolist(),
            "scatter_nd": sc.reshape(-1).tolist(),
        }

    @staticmethod
    def _tensor_ops_reference_py():
        # independent of numpy: same operations written out as loops
        src = [float(i + 1) for i in range(12)]
        rows, cols = 3, 4
        dr, dc, pr, pc = rows + 2, cols + 2, 1, 1
        pad_const = [-1.0] * (dr * dc)
        for r in range(rows):
            for c in range(cols):
                pad_const[(r + pr) * dc + c + pc] = src[r * cols + c]
        dr, dc, pr, pc = rows + 2, cols + 4, 1, 2
        pad_edge = []
        for r in range(dr):
            sr = min(max(r - pr, 0), rows - 1)
            for c in range(dc):
                sc = min(max(c - pc, 0), cols - 1)
                pad_edge.append(src[sr * cols + sc])
        concat = []
        for r in range(2):
            concat += src[r * 3:r * 3 + 3] + [7.0 + r * 2, 8.0 + r * 2]
        shape = (2, 3, 4)
        cube = [i * 0.5 for i in range(24)]
        coords = [(0, 0, 0), (1, 2, 3), (1, 0, 2), (0, 2, 1), (1, 1, 1)]
        s_coords = [(0, 0, 0), (1, 2, 3), (1, 2, 3), (0, 2, 1), (1, 0, 0), (1, 2, 3)]
        vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]

        def flat(idx):
            off = 0
            for i, s in zip(idx, shape):
                off = off * s + i
            return off

        scatter = [0.0] * 24
        for c, v in zip(s_coords, vals):
            scatter[flat(c)] = v
        return {
            "pad_const": pad_const,
            "pad_edge": pad_edge,
            "concat": concat,
            "gather_nd": [cube[flat(c)] for c in coords],
            "scatter_nd": scatter,
        }

    def test_error_spans(self):
        # golden output: line:col, the source line and a caret
        src = "fn f() -> i32\n{\n  return nope\n}\n"
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "e.xl")
            with open(p, "w") as f:
                f.write(src)
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "xlc.py"), p,
                 "-o", os.path.join(d, "e.c")],
                capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertEqual(r.stderr.replace("\r\n", "\n"),
                         "xlc: error: 3:10: unknown identifier 'nope'\n"
                         "    return nope\n"
                         "           ^\n")

    @unittest.skipUnless(IS_X86_64, "bench/asm_kernels.c contains x86-64 AVX2 inline assembly")
    def test_asm_subset_matches_c(self):
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "asm.exe" if os.name == "nt" else "asm")
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-mavx2", "-mfma", "-Wall", "-Wextra",
                 "-Werror", "-I", os.path.join(ROOT, "runtime"),
                 os.path.join(HERE, "test_asm.c"),
                 os.path.join(ROOT, "bench", "asm_kernels.c"),
                 os.path.join(ROOT, "bench", "cref.c"), "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_plato_kernels_match_c(self):
        # the XL Plato's Key kernels vs the C reference and the true key
        with tempfile.TemporaryDirectory() as d:
            gen = os.path.join(d, "kernels.c")
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "xlc.py"),
                 os.path.join(ROOT, "bench", "kernels.xl"), "-o", gen],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            exe = os.path.join(d, "plato.exe" if os.name == "nt" else "plato")
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"),
                 os.path.join(HERE, "test_plato.c"), gen,
                 os.path.join(ROOT, "bench", "cref.c"), "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_struct_codegen(self):
        code, _ = compile_src("""
struct Vec2 { x: f32 y: f32 }
@export
fn f(x: f32) -> f32 {
  let v: Vec2
  v.x = x
  v.y = 2.0
  return v.x + v.y
}
""")
        self.assertIn("typedef struct Vec2 {", code)
        self.assertIn("float x;", code)
        self.assertIn("Vec2 v = {0};", code)
        self.assertIn("v.x = x;", code)

    def test_struct_nested_and_array_fields(self):
        code, _ = compile_src("""
struct Vec2 { x: f32 y: f32 }
struct Particle { pos: Vec2 vel: Vec2 mass: f32 history: f32[4] }
fn f(p: Particle) -> f32 { return p.pos.x + p.history[0] }
""")
        self.assertIn("Vec2 pos;", code)
        self.assertIn("float history[4];", code)
        self.assertIn("p.pos.x", code)
        self.assertIn("(p.history)[0]", code)

    def test_struct_pass_by_value_and_return(self):
        code, _ = compile_src("""
struct Vec2 { x: f32 y: f32 }
fn make(x: f32) -> Vec2 { let v: Vec2 v.x = x return v }
fn norm2(v: Vec2) -> f32 { return v.x * v.x }
""")
        self.assertIn("static inline Vec2 xl_make(float x)", code)
        self.assertIn("static inline float xl_norm2(Vec2 v)", code)

    def test_struct_pointer_param(self):
        code, _ = compile_src("""
struct Vec2 { x: f32 y: f32 }
fn bump(p: &Vec2, d: f32) { p.x += d }
fn f() -> f32 {
  let v: Vec2
  let q: &Vec2 = &v
  bump(q, 1.0)
  q.y = 2.0
  return v.x
}
""")
        self.assertIn("Vec2 * p", code)
        self.assertIn("(p)->x += d;", code)
        self.assertIn("Vec2 * q = &(v);", code)
        self.assertIn("xl_bump(q, 1.0f);", code)
        self.assertIn("(q)->y = 2.0f;", code)

    def test_struct_array(self):
        code, _ = compile_src("""
struct P { m: f32 }
fn f(ps: P[4]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..4 { ps[i].m = ps[i].m + 1.0 acc += ps[i].m }
  let local: P[2]
  local[0].m = acc
  let pair: P[2] = [local[0], local[1]]
  return local[0].m + pair[1].m
}
""")
        self.assertIn("P *restrict ps", code)
        self.assertIn("P local[2] = {0};", code)
        self.assertIn("P pair[2] = {(local)[0], (local)[1]};", code)
        self.assertIn("(ps)[i].m", code)

    def test_struct_errors(self):
        for src in (
                # unknown field
                "struct S { x: f32 }\nfn f(s: S) -> f32 { return s.y }",
                # field access on a scalar
                "struct S { x: f32 }\nfn f(x: f32) -> f32 { return x.x }",
                # a struct is not a scalar
                "struct S { x: f32 }\nstruct T { s: S }\nfn f(t: T) -> f32 { let v: f32 = t.s return v }",
                # no compound assignment on a struct
                "struct S { x: f32 }\nfn f(s: S) { s += s }",
                # self-reference is not a complete type
                "struct S { s: S }",
                # duplicate struct name
                "struct S { x: f32 }\nstruct S { y: f32 }",
                # a struct argument does not match a pointer parameter
                "struct S { x: f32 }\nfn g(p: &S) { }\nfn f(s: S) { g(s) }",
                # no arithmetic on a struct
                "struct S { x: f32 }\nfn f(a: S, b: S) -> S { return a + b }",
                # no equality on a struct value
                "struct S { x: f32 }\nfn f(a: S, b: S) -> bool { return a == b }",
                # no scalar fill of a record array
                "struct S { x: f32 }\nfn f() -> f32 { let a: S[2] = 0.0 return a[0].x }",
                # an array literal element must match the record exactly
                "struct S { x: f32 }\nfn f(s: S) -> f32 { let a: S[2] = [s, &s] return a[0].x }",
                # no pointer arithmetic
                "struct S { x: f32 }\nfn f(p: &S, q: &S) -> &S { return p + q }",
                # no cast of a record or pointer
                "struct S { x: f32 }\nfn f(p: &S) -> f32 { return f32(p) }",
                # an empty record is not a C type
                "struct S { }",
        ):
            with self.assertRaises(xlc.XLError, msg=src):
                compile_src(src)

    def test_struct_end_to_end_gcc(self):
        src = """
struct Vec2 { x: f32 y: f32 }
fn make(x: f32, y: f32) -> Vec2 {
  let v: Vec2
  v.x = x
  v.y = y
  return v
}
fn bump(p: &Vec2, d: f32) {
  p.x += d
  p.y += d
}
@export
fn run(x: f32) -> f32 {
  let v: Vec2 = make(x, 2.0)
  bump(&v, 3.0)
  let ps: Vec2[2]
  ps[0] = v
  ps[1].x = ps[0].x * 2.0
  return ps[0].x + ps[0].y + ps[1].x
}
"""
        driver = """
#include <stdio.h>
float xl_run(float x);
int main(void) {
    float r = xl_run(1.0f); /* v=(4,5), ps[1].x=8 -> 17 */
    printf("%f\\n", r);
    return (r > 16.99f && r < 17.01f) ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "s.c")
            drv = os.path.join(d, "main.c")
            exe = os.path.join(d, "s.exe" if os.name == "nt" else "s")
            code, _ = compile_src(src)
            with open(c, "w") as f:
                f.write(code)
            with open(drv, "w") as f:
                f.write(driver)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"), c, drv, "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_heap_alloc_free_codegen(self):
        code, _ = compile_src("""
@export
fn f(n: usize) -> u8 {
  let p: &u8 = alloc(n)
  for i in 0..n { p[i] = u8(i) }
  let last: u8 = p[n - 1]
  free(p)
  return last
}
""")
        self.assertIn("uint8_t * p = ((uint8_t *)malloc((size_t)(n)));", code)
        self.assertIn("(p)[i] = ((uint8_t)(i));", code)
        self.assertIn("free((void *)(p));", code)
        # reassigning a freed pointer makes it live again
        compile_src("fn f() { let p: &u8 = alloc(4) free(p) p = alloc(4) p[0] = 1 free(p) }")

    def test_heap_errors(self):
        for src in (
                # free of a non-pointer
                "fn f() { let x: i32 = 1 free(x) }",
                # free of a pointer that did not come from alloc
                "struct S { x: f32 }\nfn f(s: S) { free(&s) }",
                # use after free
                "fn f() { let p: &u8 = alloc(4) free(p) let y: u8 = p[0] }",
                # double free is a use after free
                "fn f() { let p: &u8 = alloc(4) free(p) free(p) }",
                # a heap pointer is not a number
                "fn f(p: &u8, q: &u8) -> &u8 { return p + q }",
                # alloc needs an integer count
                "fn f() { let p: &u8 = alloc(1.5) }",
                # no pointer casts
                "fn f(p: &u8) -> u32 { return u32(p) }",
                # a heap pointer does not match a typed pointer
                "fn f() { let p: &f32 = alloc(4) }",
        ):
            with self.assertRaises(xlc.XLError, msg=src):
                compile_src(src)

    def test_str_codegen(self):
        code, _ = compile_src("""
@export
fn f(a: str, b: str) -> bool {
  let c: str = str_concat(a, b)
  let n: usize = str_len(c)
  let same: bool = c == "ab"
  let ord: i32 = str_cmp(a, b)
  str_free(c)
  return same && n == 2 && ord != 0
}
""")
        self.assertIn('xl_str c = xl_str_concat(a, b);', code)
        self.assertIn('xl_str_eq(c, xl_str_lit((const uint8_t *)"ab", 2))', code)
        self.assertIn('xl_str_lit((const uint8_t *)"ab", 2)', code)
        self.assertIn("xl_str_len(c)", code)
        self.assertIn("xl_str_cmp(a, b)", code)
        self.assertIn("xl_str_free(c);", code)

    def test_str_literal_escapes(self):
        code, _ = compile_src(r'fn f() -> str { return "a\nb\t\"q\"\\" }')
        self.assertIn(r'xl_str_lit((const uint8_t *)"a\012b\011\"q\"\\", 8)', code)
        with self.assertRaises(xlc.XLError):
            compile_src(r'fn f() -> str { return "\q" }')
        with self.assertRaises(xlc.XLError):
            compile_src('fn f() -> str { return "abc }')

    def test_str_errors(self):
        for src in (
                # a str is not a number
                "fn f(s: str) -> f32 { return s + 1.0 }",
                # a str is not indexable
                "fn f(s: str) -> i32 { return s[0] }",
                # str builtins take str
                "fn f(s: str) -> usize { return str_len(1) }",
                # wrong arity
                "fn f(s: str) -> usize { return str_len(s, s) }",
                # no ordering on str
                "fn f(a: str, b: str) -> bool { return a < b }",
                # a str is not a heap pointer
                "fn f(s: str) { free(s) }",
                # cannot take the address of a str
                "fn f(s: str) -> &str { return &s }",
                # str is not a numeric cast target
                "fn f(x: i32) -> str { return str(x) }",
                # a str is not a condition
                "fn f(s: str) { if s { } }",
                # no ternary on str
                "fn f(s: str) -> str { return s ? s : s }",
                # no unary operators on str
                "fn f(s: str) -> bool { return !s }",
                # no math builtins on str
                "fn f(s: str) -> str { return min(s, s) }",
        ):
            with self.assertRaises(xlc.XLError, msg=src):
                compile_src(src)

    def test_heap_strings_end_to_end_gcc(self):
        src = """
@export
fn run(n: usize) -> i32 {
  let p: &u8 = alloc(n)
  for i in 0..n { p[i] = u8(i) }
  let total: usize = 0
  for i in 0..n { total += usize(p[i]) }
  free(p)
  let a: str = "xeno"
  let b: str = " lang"
  let c: str = str_concat(a, b)
  let r: i32 = 0
  if c == "xeno lang" { r += 1 }
  if str_len(c) == 9 { r += 10 }
  if str_cmp(a, b) > 0 { r += 100 }
  if total == n * (n - 1) / 2 { r += 1000 }
  str_free(c)
  return r
}
"""
        driver = """
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
int32_t xl_run(size_t n);
int main(void) {
    int32_t r = xl_run(10);
    printf("%d\\n", r);
    return r == 1111 ? 0 : 1; /* 1 + 10 + 100 + 1000 */
}
"""
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "h.c")
            drv = os.path.join(d, "main.c")
            exe = os.path.join(d, "h.exe" if os.name == "nt" else "h")
            code, _ = compile_src(src)
            with open(c, "w") as f:
                f.write(code)
            with open(drv, "w") as f:
                f.write(driver)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"), c, drv, "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_end_to_end_gcc(self):
        src = """
const N: usize = 32
@export
fn dot(a: f32[N], b: f32[N]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..N { acc += a[i] * b[i] }
  return acc
}
"""
        driver = """
#include <stdio.h>
float xl_dot(float *a, float *b);
int main(void) {
    float a[32], b[32];
    for (int i = 0; i < 32; ++i) { a[i] = (float)i; b[i] = 2.0f; }
    float r = xl_dot(a, b);
    printf("%f\\n", r);
    return (r > 991.0f && r < 993.0f) ? 0 : 1; /* 2 * sum(0..31) = 992 */
}
"""
        with tempfile.TemporaryDirectory() as d:
            xl = os.path.join(d, "k.xl")
            c = os.path.join(d, "k.c")
            drv = os.path.join(d, "main.c")
            exe = os.path.join(d, "k.exe" if os.name == "nt" else "k")
            with open(xl, "w") as f:
                f.write(src)
            code, _ = compile_src(src)
            with open(c, "w") as f:
                f.write(code)
            with open(drv, "w") as f:
                f.write(driver)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"), c, drv, "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            # and the compiled kernel must actually compute the right number
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_view_slice_bounds(self):
        # empty, inverted and out-of-range slices are rejected at compile time
        for a, b in ((4, 4), (5, 2), (0, 9), (8, 8), (9, 9)):
            with self.assertRaises(xlc.XLError):
                compile_src(f"fn f(x: f32[8]) {{ let v: &f32[1] = x[{a}..{b}] }}")
        compile_src("fn f(x: f32[8]) { let v: &f32[1] = x[7..8] }")

    def test_zero_loop_lowered_to_memset(self):
        # a nest that zero-fills a whole array is one memset, like gcc's C
        for src in ("fn f(x: f32[8]) { for i in 0..8 { x[i] = 0.0 } }",
                    "fn f(x: f32[4][8]) { for r in 0..4 { for c in 0..8 { x[r, c] = 0.0 } } }",
                    "fn f(x: i32[16]) { for i in 0..16 { x[i] = 0 } }"):
            code, _ = compile_src(src)
            self.assertIn("memset", code)
        # a partial range or a non-zero value keeps the loop
        for src in ("fn f(x: f32[8]) { for i in 0..4 { x[i] = 0.0 } }",
                    "fn f(x: f32[8]) { for i in 0..8 { x[i] = 1.0 } }"):
            code, _ = compile_src(src)
            self.assertNotIn("memset", code)

    def test_view_slice_end_to_end_gcc(self):
        src = """
fn sum4(v: &f32[4]) -> f32 {
  let s: f32 = 0.0
  for i in 0..4 { s += v[i] }
  return s
}
fn first2(v: &f32[2]) -> f32 { return v[0] * 10.0 + v[1] }
fn rowsum(v: &f32[2][4]) -> f32 {
  let s: f32 = 0.0
  for i in 0..2 { for j in 0..4 { s += v[i, j] } }
  return s
}
fn scale(v: &f32[4], k: f32) {
  for i in 0..4 { v[i] = v[i] * k }
}
@export
fn g(x: f32[8]) -> f32 { return sum4(x[2..6]) + sum4(x[0..4]) }
@export
fn nested(x: f32[8]) -> f32 { return first2(x[3..7][1..3]) }
@export
fn disjoint(x: f32[8]) -> f32 { return sum4(x[0..4]) + sum4(x[4..8]) }
@export
fn rows(m: f32[4][4]) -> f32 { return rowsum(m[1..3]) }
@export
fn writeback(x: f32[8]) -> f32 {
  scale(x[2..6], 2.0)
  return x[2] + x[5]
}
@export
fn through_let(x: f32[8]) -> f32 {
  let v: &f32[4] = x[2..6]
  return sum4(v)
}
"""
        driver = """
#include <stdio.h>
float xl_g(float *x);
float xl_nested(float *x);
float xl_disjoint(float *x);
float xl_rows(float *m);
float xl_writeback(float *x);
float xl_through_let(float *x);
int main(void) {
    float x[8] = {1,2,3,4,5,6,7,8};
    float m[4][4] = {{1,2,3,4},{5,6,7,8},{9,10,11,12},{13,14,15,16}};
    int ok = xl_g(x) == 28.0f        /* (3+4+5+6) + (1+2+3+4) */
          && xl_nested(x) == 56.0f   /* x[3..7][1..3] is x[4..6]: 5*10+6 */
          && xl_disjoint(x) == 36.0f /* (1+2+3+4) + (5+6+7+8) */
          && xl_rows((float *)m) == 68.0f /* rows 1..2: 5+..+12 */
          && xl_through_let(x) == 18.0f;  /* a let-bound view of x[2..6] */
    float y[8] = {1,2,3,4,5,6,7,8};
    ok = ok && xl_writeback(y) == 18.0f && y[2] == 6.0f && y[5] == 12.0f
            && y[0] == 1.0f && y[6] == 7.0f;  /* only 2..6 was written */
    printf("%f %f %f %f %f\\n", xl_g(x), xl_nested(x), xl_disjoint(x),
           xl_rows((float *)m), xl_writeback(y));
    return ok ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "k.c")
            drv = os.path.join(d, "main.c")
            exe = os.path.join(d, "k.exe" if os.name == "nt" else "k")
            code, _ = compile_src(src)
            with open(c, "w") as f:
                f.write(code)
            with open(drv, "w") as f:
                f.write(driver)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"), c, drv, "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_view_slice_rules(self):
        # out of bounds, empty, and non-constant bounds are rejected
        for bad in ("x[6..9]", "x[3..3]", "x[i..4]"):
            with self.assertRaises(xlc.XLError):
                compile_src(f"""
fn f(v: &f32[4]) -> f32 {{ return v[0] }}
fn g(x: f32[8], i: usize) -> f32 {{ return f({bad}) }}
""")
        # overlapping slices (or a slice and its base) may not be passed to
        # two restrict parameters; disjoint ones may
        overlap = """
fn h(a: &f32[4], b: &f32[4]) -> f32 { return a[0] + b[0] }
fn g(x: f32[8]) -> f32 { return h(x[0..4], x%s) }
"""
        with self.assertRaises(xlc.XLError):
            compile_src(overlap % "[2..6]")
        with self.assertRaises(xlc.XLError):
            compile_src("""
fn h(a: f32[8], b: &f32[4]) -> f32 { return a[0] + b[0] }
fn g(x: f32[8]) -> f32 { return h(x, x[0..4]) }
""")
        compile_src(overlap % "[4..8]")  # disjoint: accepted


class TestModules(unittest.TestCase):
    """`import name` compiles a module graph into one C translation unit."""

    def compile_files(self, files, root="main.xl"):
        with tempfile.TemporaryDirectory() as d:
            for name, text in files.items():
                p = os.path.join(d, name)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(text)
            return xlc.compile_path(os.path.join(d, root))

    def test_module_import_codegen(self):
        code, manifest, _ = self.compile_files({
            "vec.xl": """
const N: usize = 4
struct Vec2 { x: f32 y: f32 }
fn scale(v: Vec2, k: f32) -> Vec2 {
  let r: Vec2
  r.x = v.x * k
  r.y = v.y * k
  return r
}
@export
fn dot(a: f32[N], b: f32[N]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..N { acc += a[i] * b[i] }
  return acc
}
""",
            "main.xl": """
import vec
@export
fn run(x: f32) -> f32 {
  let v: Vec2
  v.x = x
  v.y = 2.0
  let w: Vec2 = scale(v, 3.0)
  let a: f32[N] = [1.0, 2.0, 3.0, 4.0]
  let b: f32[N] = [4.0, 3.0, 2.0, 1.0]
  return w.x + w.y + dot(a, b)
}
""",
        })
        # the imported struct is emitted before the importer's functions
        self.assertLess(code.index("typedef struct Vec2"),
                        code.index("XL_EXPORT float xl_run("))
        self.assertIn("static inline Vec2 xl_scale(", code)
        self.assertIn("xl_dot(a, b)", code)
        by_name = {m["name"]: m for m in manifest}
        self.assertEqual(by_name["dot"]["module"], "vec")
        self.assertEqual(by_name["run"]["module"], "main")

    def test_module_diamond_import_once(self):
        code, _, _ = self.compile_files({
            "d.xl": "fn base() -> i32 { return 7 }\n",
            "b.xl": "import d\nfn b() -> i32 { return base() + 1 }\n",
            "c.xl": "import d\nfn c() -> i32 { return base() + 2 }\n",
            "main.xl": """
import b
import c
@export
fn run() -> i32 { return b() + c() }
""",
        })
        # d is imported by both b and c but emitted exactly once
        self.assertEqual(code.count("static inline int32_t xl_base(void) {"), 1)

    def test_module_missing_import(self):
        with self.assertRaises(xlc.XLError) as cm:
            self.compile_files({"main.xl": "import nope\nfn f() { }\n"})
        self.assertIn("cannot import 'nope'", cm.exception.msg)
        self.assertEqual(cm.exception.line, 1)
        self.assertTrue(cm.exception.file.endswith("main.xl"))

    def test_module_cycle(self):
        with self.assertRaises(xlc.XLError) as cm:
            self.compile_files({
                "a.xl": "import b\nfn a() { }\n",
                "b.xl": "import a\nfn b() { }\n",
            }, root="a.xl")
        self.assertIn("import cycle: a.xl -> b.xl -> a.xl", cm.exception.msg)
        with self.assertRaises(xlc.XLError) as cm:
            self.compile_files({"s.xl": "import s\nfn f() { }\n"}, root="s.xl")
        self.assertIn("import cycle: s.xl -> s.xl", cm.exception.msg)

    def test_module_duplicate_definition(self):
        with self.assertRaises(xlc.XLError) as cm:
            self.compile_files({
                "a.xl": "fn helper() -> i32 { return 1 }\n",
                "b.xl": "fn helper() -> i32 { return 2 }\n",
                "main.xl": "import a\nimport b\n@export\nfn run() -> i32 { return helper() }\n",
            })
        self.assertIn("duplicate function 'helper'", cm.exception.msg)
        self.assertIn("also defined in a.xl", cm.exception.msg)
        self.assertTrue(cm.exception.file.endswith("b.xl"))

    def test_module_import_requires_file(self):
        with self.assertRaises(xlc.XLError) as cm:
            xlc.compile_source("import vec\nfn f() { }\n")
        self.assertIn("import needs a file", cm.exception.msg)

    def test_module_end_to_end_gcc(self):
        files = {
            "math.xl": """
const N: usize = 4
@export
fn sum4(a: f32[N]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..N { acc += a[i] }
  return acc
}
""",
            "main.xl": """
import math
@export
fn run() -> f32 {
  let a: f32[N] = [1.0, 2.0, 3.0, 4.0]
  return sum4(a)
}
""",
        }
        driver = """
#include <stdio.h>
float xl_run(void);
int main(void) {
    float r = xl_run();
    printf("%f\\n", r);
    return (r > 9.99f && r < 10.01f) ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory() as d:
            for name, text in files.items():
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
            c = os.path.join(d, "out.c")
            man = os.path.join(d, "out.json")
            drv = os.path.join(d, "main.c")
            exe = os.path.join(d, "mod.exe" if os.name == "nt" else "mod")
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "xlc.py"),
                 os.path.join(d, "main.xl"), "-o", c, "--manifest", man],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(man, encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual({m["name"]: m["module"] for m in manifest},
                             {"run": "main", "sum4": "math"})
            with open(drv, "w", encoding="utf-8") as f:
                f.write(driver)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"), c, drv, "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_module_cli_error_names_file(self):
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("a.xl", "import b\nfn a() { }\n"),
                               ("b.xl", "import a\nfn b() { }\n")):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "xlc.py"),
                 os.path.join(d, "a.xl"), "-o", os.path.join(d, "a.c")],
                capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("import cycle", r.stderr)
        self.assertIn("b.xl:1:", r.stderr)


if __name__ == "__main__":
    unittest.main()
