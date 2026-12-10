#!/usr/bin/env python3
"""Compiler tests for XL v0.1. Run: python xeno-lang/tests/test_xlc.py"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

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
            r = subprocess.run(
                ["gcc", "-std=c11", "-O3", "-mavx2", "-mfma", "-ffast-math",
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


if __name__ == "__main__":
    unittest.main()
