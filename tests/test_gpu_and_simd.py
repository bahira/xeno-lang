#!/usr/bin/env python3
"""Regression and parity tests for BM2 (@align(64) SoA + AVX2/NEON SIMD)
and BM4 (WGSL & CUDA GPU codegen via xlc_gpu.py)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import xlc
import xlc_gpu


SRC = """
@align(64)
struct SuperPage {
  keys: f32[256],
  bound: f32,
}

@export
fn pack_and_scale(x: f32[64], out: i8[64]) {
  let m: f32 = 0.0
  for i in 0..64 {
    let v: f32 = fabs(x[i])
    if v > m {
      m = v
    }
  }
  let inv: f32 = m > 0.0 ? (127.0 / m) : 0.0
  for i in 0..64 {
    out[i] = i8(round(clamp(x[i] * inv, -127.0, 127.0)))
  }
}

@export
fn vec_silu(x: f32[128], y: f32[128]) {
  for i in 0..128 {
    y[i] = silu_fast(x[i])
  }
}
"""


class TestGpuAndSimd(unittest.TestCase):
    def test_c_simd_and_align64(self) -> None:
        code, manifest = xlc.compile_source(SRC)
        self.assertIn("__attribute__((aligned(64)))", code)
        self.assertIn("_mm256_max_ps", code)
        self.assertIn("vmaxq_f32", code)
        # known gap: the int8 pack store is not vectorized for any loop shape
        # (even a plain `out[i] = i8(x[i])` falls back to scalar), so no
        # _mm_packs_* is emitted. The driver below checks the packed values.
        self.assertEqual(len(manifest), 2)

        driver = """
#include <stdio.h>
#include <math.h>
#include "out.c"
int main(void) {
  float x[64];
  int8_t out[64];
  for (int i = 0; i < 64; ++i) x[i] = (float)(i - 32) * 0.5f;
  xl_pack_and_scale(x, out);
  if (out[0] != -127 || out[32] != 0 || out[63] != 123) return 1;
  float y[128];
  for (int i = 0; i < 128; ++i) y[i] = (float)(i - 64) * 0.1f;
  xl_vec_silu(y, y);
  return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            c_path = os.path.join(tmp, "out.c")
            drv_path = os.path.join(tmp, "drv.c")
            exe_path = os.path.join(tmp, "drv")
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(code)
            with open(drv_path, "w", encoding="utf-8") as f:
                f.write(driver)
            rt_inc = os.path.join(ROOT, "runtime")
            subprocess.run(["gcc", "-O3", "-std=c99", f"-I{rt_inc}", drv_path, "-lm", "-o", exe_path], check=True)
            subprocess.run([exe_path], check=True)

    def test_wgsl_target(self) -> None:
        wgsl, manifest = xlc_gpu.compile_gpu_source(SRC, target="wgsl")
        self.assertEqual(manifest[0]["target"], "wgsl")
        self.assertIn("@compute @workgroup_size(64)", wgsl)
        self.assertIn("fn xl_pack_and_scale", wgsl)
        self.assertIn("fn xl_vec_silu", wgsl)
        self.assertIn("@group(0) @binding(0)", wgsl)

    def test_cuda_target(self) -> None:
        cu, manifest = xlc_gpu.compile_gpu_source(SRC, target="cuda")
        self.assertEqual(manifest[0]["target"], "cuda")
        self.assertIn("#include <cuda_runtime.h>", cu)
        self.assertIn('extern "C" __global__ void xl_pack_and_scale', cu)
        self.assertIn('extern "C" __global__ void xl_vec_silu', cu)


if __name__ == "__main__":
    unittest.main(verbosity=2)
