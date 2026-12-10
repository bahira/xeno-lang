#!/usr/bin/env python3
"""Shape-generics tests for XL. Run: python tests/test_generics.py"""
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


SUM = """
fn sum<S: usize>(x: f32[S]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..S { acc += x[i] }
  return acc
}
"""


class TestShapeGenerics(unittest.TestCase):
    def test_two_instantiations_codegen(self):
        code, _ = compile_src(SUM + """
@export
fn run(a: f32[4], b: f32[8]) -> f32 { return sum(a) + sum(b) }
""")
        # one specialized C function per concrete shape, deterministic names
        self.assertIn("static inline float xl_sum__gen_S4(float *restrict x)", code)
        self.assertIn("static inline float xl_sum__gen_S8(float *restrict x)", code)
        self.assertIn("xl_sum__gen_S4(a)", code)
        self.assertIn("xl_sum__gen_S8(b)", code)
        # no unspecialized template is emitted
        self.assertNotIn("xl_sum(float", code)
        # the loop bound is the concrete dimension in each body
        self.assertIn("(size_t)(4)", code)
        self.assertIn("(size_t)(8)", code)

    def test_same_shape_is_one_specialization(self):
        code, _ = compile_src(SUM + """
fn a(x: f32[4]) -> f32 { return sum(x) }
fn b(y: f32[4]) -> f32 { return sum(y) }
""")
        self.assertEqual(code.count("xl_sum__gen_S4(float *restrict x) {"), 1)
        self.assertNotIn("xl_sum__gen_S8", code)

    def test_multidim_and_multi_arg_unification(self):
        code, _ = compile_src("""
fn trace<S: usize>(m: f32[S][S]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..S { acc += m[i, i] }
  return acc
}
fn use(a: f32[3][3]) -> f32 { return trace(a) }
""")
        self.assertIn("xl_trace__gen_S3", code)
        self.assertIn("(m)[(i)*3 + i]", code)

    def test_local_array_uses_shape_parameter(self):
        code, _ = compile_src("""
fn fill<S: usize>(x: f32[S]) -> f32 {
  let t: f32[S]
  for i in 0..S { t[i] = x[i] }
  return t[0]
}
fn use(a: f32[5]) -> f32 { return fill(a) }
""")
        self.assertIn("float t[5] = {0};", code)

    def test_shape_parameter_as_value(self):
        code, _ = compile_src("""
fn count<S: usize>(x: f32[S]) -> usize { return S }
fn use(a: f32[6]) -> usize { return count(a) }
""")
        self.assertIn("return 6;", code)

    def test_shape_mismatch_across_arguments(self):
        with self.assertRaises(xlc.XLError) as cm:
            compile_src("""
fn dot<S: usize>(a: f32[S], b: f32[S]) -> f32 { return a[0] * b[0] }
fn use(x: f32[4], y: f32[8]) -> f32 { return dot(x, y) }
""")
        self.assertIn("shape parameter S", cm.exception.msg)
        self.assertIn("agree", cm.exception.msg)

    def test_unknown_shape_parameter(self):
        with self.assertRaises(xlc.XLError) as cm:
            compile_src("fn f(x: f32[S]) -> f32 { return x[0] }")
        self.assertIn("unknown shape parameter", cm.exception.msg)

    def test_cannot_infer_shape_parameter(self):
        with self.assertRaises(xlc.XLError) as cm:
            compile_src("""
fn f<S: usize>(n: usize) -> usize { return S }
fn use() -> usize { return f(usize(3)) }
""")
        self.assertIn("cannot infer shape parameter", cm.exception.msg)

    def test_generic_parameter_must_be_bounded_by_usize(self):
        with self.assertRaises(xlc.XLError) as cm:
            compile_src("fn f<S: f32>(x: f32[S]) -> f32 { return x[0] }")
        self.assertIn("bounded by usize", cm.exception.msg)

    def test_duplicate_generic_parameter(self):
        with self.assertRaises(xlc.XLError) as cm:
            compile_src("fn f<S: usize, S: usize>(x: f32[S]) -> f32 { return x[0] }")
        self.assertIn("duplicate generic parameter", cm.exception.msg)

    def test_generic_parameter_collides_with_parameter(self):
        with self.assertRaises(xlc.XLError) as cm:
            compile_src("fn f<S: usize>(S: f32) -> f32 { return S }")
        self.assertIn("collides with a parameter", cm.exception.msg)

    def test_generic_dimension_must_be_bare_parameter(self):
        with self.assertRaises(xlc.XLError) as cm:
            compile_src("""
fn f<S: usize>(x: f32[2 * S]) -> f32 { return x[0] }
fn use(a: f32[8]) -> f32 { return f(a) }
""")
        self.assertIn("bare shape parameter", cm.exception.msg)

    def test_same_shape_recursion(self):
        code, _ = compile_src("""
fn f<S: usize>(x: f32[S]) -> f32 {
  if S > 1 { return f(x) }
  return x[0]
}
fn use(a: f32[4]) -> f32 { return f(a) }
""")
        self.assertEqual(code.count("xl_f__gen_S4"), 4)  # fwd decl, 2 calls, definition

    def test_exported_generic_manifest(self):
        _, manifest = compile_src("""
@export
fn dot<S: usize>(a: f32[S], b: f32[S]) -> f32 { return a[0] * b[0] }
fn use(x: f32[4], y: f32[4]) -> f32 { return dot(x, y) }
fn use8(x: f32[8], y: f32[8]) -> f32 { return dot(x, y) }
""")
        self.assertEqual([m["name"] for m in manifest],
                         ["dot__gen_S4", "dot__gen_S8"])
        self.assertEqual(manifest[0]["args"][0]["len"], 4)
        self.assertEqual(manifest[1]["args"][0]["len"], 8)

    def test_generic_end_to_end(self):
        code, _ = compile_src(SUM + """
@export
fn run(a: f32[4], b: f32[8]) -> f32 { return sum(a) + sum(b) }
""")
        driver = """
#include <stdio.h>
float xl_run(float *a, float *b);
int main(void) {
    float a[4] = {1, 2, 3, 4}, b[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float r = xl_run(a, b);
    return (r == 46.0f) ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "g.c")
            m = os.path.join(d, "main.c")
            exe = os.path.join(d, "g.exe" if os.name == "nt" else "g")
            with open(c, "w") as f:
                f.write(code)
            with open(m, "w") as f:
                f.write(driver)
            r = subprocess.run(
                ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"), c, m, "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
