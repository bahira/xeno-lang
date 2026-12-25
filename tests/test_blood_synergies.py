"""Tests for Blood-inspired @pure, @soa, BMC, TapeShrinker, SimDisk WAL, and C99 zero-alloc.

Runnable via plain `python tests/test_blood_synergies.py` (stdlib only, matching
xeno-lang CI) AND via `pytest -q tests/test_blood_synergies.py`.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))

import verify_suite  # noqa: E402
import xlc  # noqa: E402


class TestBloodSynergies(unittest.TestCase):
    def test_pure_valid_manifest_and_comment(self) -> None:
        src = """
fn helper_add(a: f32, b: f32) -> f32 {
  return a + b
}

@export
@pure
fn pure_kernel(x: f32, y: f32) -> f32 {
  return helper_add(x * 2.0, y)
}
"""
        code, manifest = xlc.compile_source(src)
        by_name = {m["name"]: m for m in manifest}
        self.assertTrue(by_name["pure_kernel"].get("pure"))
        self.assertIn("/* @pure: zero-io zero-alloc */", code)

    def test_pure_rejects_direct_and_transitive_impurity(self) -> None:
        bad_cases = [
            # direct print
            "@export\n@pure\nfn f(x: i32) -> i32 { print(x) return x }\n",
            # direct alloc
            "@export\n@pure\nfn f(n: usize) -> i32 { let p: &u8 = alloc(n) free(p) return 0 }\n",
            # direct extern
            "extern fn host_clock() -> f64\n@export\n@pure\nfn f() -> f64 { return host_clock() }\n",
            # transitive print via helper
            "fn h(x: i32) -> i32 { print(x) return x }\n@export\n@pure\nfn f(x: i32) -> i32 { return h(x) }\n",
            # @pure on struct
            "@pure\nstruct S { x: f32 }\n",
            # @pure with argument
            "@export\n@pure(1)\nfn f(x: i32) -> i32 { return x }\n",
        ]
        for src in bad_cases:
            with self.subTest(src=src.strip()):
                with self.assertRaises(xlc.XLError):
                    xlc.compile_source(src)

    def test_soa_valid_alignment_and_c99_compile(self) -> None:
        src = """
const N: usize = 8

@soa
struct VecDefault {
  x: f32[N],
  y: f32[N],
}

@soa(32)
struct Vec32 {
  a: i32[N],
  b: i32[N],
}

@export
@pure
fn read_sum(v: &VecDefault, w: &Vec32) -> f32 {
  return v.x[0] + v.y[0] + f32(w.a[0] + w.b[0])
}
"""
        code, _manifest = xlc.compile_source(src)
        self.assertIn("#define XL_SOA_VECDEFAULT_ROWS 8u", code)
        self.assertIn("#define XL_SOA_VECDEFAULT_ALIGN 64u", code)
        self.assertIn("#define XL_SOA_VEC32_ROWS 8u", code)
        self.assertIn("#define XL_SOA_VEC32_ALIGN 32u", code)
        self.assertIn("__attribute__((aligned(64)))", code)
        self.assertIn("__attribute__((aligned(32)))", code)

        with tempfile.TemporaryDirectory(prefix="xl_soa_") as td:
            out = Path(td)
            c_path = out / "soa_test.c"
            c_path.write_text(code, encoding="utf-8")
            drv = out / "drv.c"
            drv.write_text(
                '#include <stddef.h>\n'
                '#include "soa_test.c"\n'
                'int main(void) {\n'
                '  if (offsetof(VecDefault, x) % 64u != 0u) return 1;\n'
                '  if (offsetof(VecDefault, y) % 64u != 0u) return 2;\n'
                '  if (offsetof(Vec32, a) % 32u != 0u) return 3;\n'
                '  if (offsetof(Vec32, b) % 32u != 0u) return 4;\n'
                '  return 0;\n'
                '}\n',
                encoding="utf-8",
            )
            exe = out / "drv"
            res = subprocess.run(
                ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", str(REPO / "runtime"), "-I", str(out), str(drv), "-o", str(exe), "-lm"],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_soa_rejects_invalid_declarations(self) -> None:
        bad_cases = [
            # mismatched column lengths
            "@soa\nstruct S { x: f32[4], y: f32[8] }\n",
            # scalar field
            "@soa\nstruct S { x: f32[4], y: f32 }\n",
            # 2-D field
            "@soa\nstruct S { x: f32[2, 2], y: f32[2, 2] }\n",
            # @packed + @soa
            "@packed\n@soa\nstruct S { x: f32[4], y: f32[4] }\n",
            # @align + @soa
            "@align(32)\n@soa\nstruct S { x: f32[4], y: f32[4] }\n",
            # non-power-of-two alignment
            "@soa(48)\nstruct S { x: f32[4], y: f32[4] }\n",
            # @soa on function
            "@soa\nfn f(x: f32) -> f32 { return x }\n",
        ]
        for src in bad_cases:
            with self.subTest(src=src.strip()):
                with self.assertRaises(xlc.XLError):
                    xlc.compile_source(src)

    def test_verify_suite_all_green(self) -> None:
        report = verify_suite.run_all_checks()
        self.assertEqual(report["status"], "PASS", report)
        self.assertEqual(report["bounded_model_checker"]["clean"]["verdict"], "PROVED")
        self.assertEqual(report["bounded_model_checker"]["mutant"]["verdict"], "VIOLATED")
        self.assertEqual(
            report["bounded_model_checker"]["mutant"]["invariant"],
            "pinned_champion_immunity",
        )
        self.assertLessEqual(report["tape_shrinker"]["shrunk_len"], 4)
        self.assertTrue(report["tape_shrinker"]["replay_reproduces"])
        self.assertTrue(report["simdisk_wal"]["eio_atomic_preserved"])
        self.assertTrue(report["simdisk_wal"]["enospc_atomic_preserved"])
        self.assertEqual(report["simdisk_wal"]["torn_writes_rejected"], 12)
        self.assertEqual(report["c99_zero_alloc_and_wasm"]["hot_path_heap_allocs"], 0)
        self.assertTrue(report["c99_zero_alloc_and_wasm"]["soa_align_64_verified"])
        self.assertTrue(report["c99_zero_alloc_and_wasm"]["pure_manifest_flag"])
        self.assertTrue(report["c99_zero_alloc_and_wasm"]["wasm_zero_host_imports_src"])


if __name__ == "__main__":
    unittest.main()
