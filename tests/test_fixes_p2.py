#!/usr/bin/env python3
"""Regression tests for GPU manifest/imports, xlc OSError handling, runtime guards, and SIMD flag detection."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import xlc
import xlc_gpu


class TestPhase2Fixes(unittest.TestCase):
    def test_gpu_cli_manifest_has_kernel_signatures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wgsl = os.path.join(tmp, "demo.wgsl")
            man_p = os.path.join(tmp, "demo.json")
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "xlc_gpu.py"),
                 os.path.join(ROOT, "tools", "webgpu_demo.xl"),
                 "--target", "wgsl", "-o", wgsl, "--manifest", man_p],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(r.returncode, 0)
            with open(man_p, encoding="utf-8") as fh:
                man = json.load(fh)
            self.assertEqual(man["target"], "wgsl")
            self.assertIn("kernels", man)
            names = [k["name"] for k in man["kernels"]]
            self.assertEqual(names, ["vadd", "vscale"])
            self.assertEqual(len(man["kernels"][0]["args"]), 3)
            self.assertEqual(man["kernels"][0]["args"][0]["len"], 256)

    def test_compile_gpu_source_imports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "defs.xl"), "w", encoding="utf-8") as fh:
                fh.write("const LEN: usize = 32\n")
            main_src = (
                "import defs\n"
                "@export\n"
                "fn add1(out: f32[LEN], x: f32[LEN]) -> void {\n"
                "  for i in 0..LEN { out[i] = x[i] + 1.0 }\n"
                "}\n"
            )
            main_path = os.path.join(tmp, "main.xl")
            with open(main_path, "w", encoding="utf-8") as fh:
                fh.write(main_src)
            # Without path or source_dir, raises clear XLError
            with self.assertRaises(xlc.XLError):
                xlc_gpu.compile_gpu_source(main_src, target="wgsl")
            # With source_dir
            wgsl1, man1 = xlc_gpu.compile_gpu_source(main_src, target="wgsl", source_dir=tmp)
            self.assertIn("array<f32, 32>", wgsl1)
            self.assertEqual(man1[0]["args"][0]["len"], 32)
            # With path
            cu2, man2 = xlc_gpu.compile_gpu_source(target="cuda", path=main_path)
            self.assertIn("xl_add1", cu2)
            self.assertEqual(man2[0]["name"], "add1")

    def test_xlc_output_oserror_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_out = os.path.join(tmp, "missing_dir", "out.c")
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "xlc.py"),
                 os.path.join(ROOT, "tests", "smoke.xl"), "-o", bad_out],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 1)
            self.assertIn("xlc: error:", r.stderr)
            self.assertNotIn("Traceback", r.stderr)

    def test_default_simd_flags_env_override(self) -> None:
        old = os.environ.get("XL_AVX2")
        old512 = os.environ.get("XL_AVX512")
        allowed = (
            "-mavx2", "-mfma", "-mavx512f", "-mavx512dq", "-mavx512vl", "-mavx512bw",
        )
        try:
            os.environ["XL_AVX2"] = "0"
            self.assertEqual(xlc.default_simd_flags(), [])
            os.environ.pop("XL_AVX2", None)
            os.environ["XL_AVX512"] = "0"
            no512 = xlc.default_simd_flags()
            self.assertNotIn("-mavx512f", no512)
            for f in no512:
                self.assertIn(f, ("-mavx2", "-mfma"))
            os.environ.pop("XL_AVX512", None)
            flags = xlc.default_simd_flags()
            self.assertIsInstance(flags, list)
            for f in flags:
                self.assertIn(f, allowed)
            cf = xlc.default_c_flags(fast_math=False)
            self.assertIn("-O3", cf)
            self.assertIn("-fno-math-errno", cf)
            self.assertNotIn("-ffast-math", cf)
            cf_fast = xlc.default_c_flags(fast_math=True, openmp=True)
            self.assertIn("-ffast-math", cf_fast)
            self.assertIn("-fopenmp", cf_fast)
        finally:
            if old is None:
                os.environ.pop("XL_AVX2", None)
            else:
                os.environ["XL_AVX2"] = old
            if old512 is None:
                os.environ.pop("XL_AVX512", None)
            else:
                os.environ["XL_AVX512"] = old512

    def test_runtime_concat_overflow_and_zero_copy(self) -> None:
        code = r"""
#include <assert.h>
#include <stdint.h>
#include "xl_runtime.h"
int main(void) {
    xl_str a = { (const uint8_t *)"x", SIZE_MAX - 1, false };
    xl_str b = { (const uint8_t *)"y", 4, false };
    xl_str c = xl_str_concat(a, b);
    assert(c.data == NULL && c.len == 0 && !c.owned);
    xl_str d = { (const uint8_t *)"hi", 2, false };
    xl_str e = { (const uint8_t *)"!", 1, false };
    xl_str f = xl_str_concat(d, e);
    assert(f.owned && f.len == 3 && f.data[0] == 'h' && f.data[2] == '!');
    xl_str_free(f);
    xl_rt_copy_f32(NULL, NULL, 0);
    xl_rt_move_f32(NULL, NULL, 0);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "t.c")
            exe = os.path.join(tmp, "t")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write(code)
            subprocess.run(
                ["gcc", "-std=c11", "-O2", "-fsanitize=address,undefined",
                 "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror",
                 f"-I{os.path.join(ROOT, 'runtime')}", src, "-lm", "-o", exe],
                check=True,
            )
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
