#!/usr/bin/env python3
"""Regression and parity tests for BM2 (@align(64) SoA + AVX2/NEON SIMD)
and BM4 (WGSL & CUDA GPU codegen via xlc_gpu.py)."""
from __future__ import annotations

import os
import shutil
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
        # parallel mapping, not the old one-thread shader
        self.assertNotIn("if (_gid.x > 0u)", wgsl)
        self.assertIn("i = i + 64u * _nwg.x", wgsl)
        # the reduction is a workgroup tree with barriers
        self.assertIn("var<workgroup> _xl_red0: array<f32, 64>;", wgsl)
        self.assertIn("workgroupBarrier();", wgsl)
        self.assertIn("max(_xl_red0[_lid.x], _xl_red0[_lid.x + _s])", wgsl)
        # one global namespace: the two kernels' bindings do not collide
        self.assertIn("var<storage, read_write> x_0:", wgsl)
        self.assertIn("var<storage, read_write> x_1:", wgsl)
        self.assertIn("y_1[i] = xl_silu(x_1[i]);", wgsl)

    def test_wgsl_serial_fallback(self) -> None:
        src = """
@export
fn counter(n: usize[1], x: f32[64]) {
  for i in 0..64 {
    x[i] = x[i] * 2.0
    n[0] = n[0] + 1
  }
}
"""
        wgsl, _ = xlc_gpu.compile_gpu_source(src, target="wgsl")
        self.assertIn("// single-thread fallback:", wgsl)
        self.assertIn("if (_gid.x > 0u) { return; }", wgsl)

    def test_cuda_target(self) -> None:
        cu, manifest = xlc_gpu.compile_gpu_source(SRC, target="cuda")
        self.assertEqual(manifest[0]["target"], "cuda")
        self.assertIn("#include <cuda_runtime.h>", cu)
        self.assertIn('extern "C" __global__ void xl_pack_and_scale', cu)
        self.assertIn('extern "C" __global__ void xl_vec_silu', cu)
        # parallel mapping, not the old one-thread kernel
        self.assertNotIn("if (blockIdx.x != 0 || threadIdx.x != 0) return;", cu)
        self.assertIn("blockIdx.x * blockDim.x + threadIdx.x", cu)
        self.assertIn("__shared__ float _red0[1024];", cu)
        self.assertIn("__syncthreads();", cu)
        self.assertIn("fmaxf(_red0[threadIdx.x], _red0[threadIdx.x + _s])", cu)

    def test_cuda_host_launcher(self) -> None:
        cu, _ = xlc_gpu.compile_gpu_source(SRC, target="cuda", host=True)
        # one launcher per @export kernel, with the transfer/launch/free sequence
        self.assertIn("static int xl_launch_pack_and_scale(", cu)
        self.assertIn("static int xl_launch_vec_silu(", cu)
        self.assertIn("cudaMalloc(&d_out", cu)
        self.assertIn("cudaMemcpyHostToDevice", cu)
        self.assertIn("cudaMemcpyDeviceToHost", cu)
        self.assertIn("xl_vec_silu<<<dim3(", cu)
        # a kernel without --host has no launcher
        plain, _ = xlc_gpu.compile_gpu_source(SRC, target="cuda")
        self.assertNotIn("xl_launch_vec_silu", plain)

    def test_cuda_compiles_as_host_cpp(self) -> None:
        """The generated CUDA is valid C++ once the CUDA builtins are shimmed."""
        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("no g++ on this machine")
        cu, _ = xlc_gpu.compile_gpu_source(SRC, target="cuda")
        shim = r"""
#pragma once
#include <cmath>
#include <cstdint>
struct _xl_dim3 { unsigned x, y, z; };
static _xl_dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0}, blockDim{1, 1, 1}, gridDim{1, 1, 1};
#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
inline void __syncthreads() {}
"""
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "cuda_runtime.h"), "w") as f:
                f.write(shim)
            path = os.path.join(tmp, "out.cu")
            with open(path, "w") as f:
                f.write(cu)
            r = subprocess.run([gxx, "-x", "c++", "-std=c++17", "-fsyntax-only",
                                "-I", tmp, path], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_reduce2pass_cuda_and_wgsl_issue38(self) -> None:
        """2-pass cross-workgroup reduction emitters (#38) emit pass1+pass2+scratch and parse cleanly."""
        for op in ("sum", "max", "min"):
            wgsl = xlc_gpu.emit_wgsl_reduce2pass(op=op)
            self.assertIn("fn xl_reduce2pass_pass1", wgsl)
            self.assertIn("fn xl_reduce2pass_pass2", wgsl)
            self.assertIn("var<storage, read_write> scratch: array<f32>;", wgsl)
            self.assertIn("workgroupBarrier();", wgsl)

            cu = xlc_gpu.emit_cuda_reduce2pass(op=op)
            self.assertIn("xl_reduce2pass_pass1", cu)
            self.assertIn("xl_reduce2pass_pass2", cu)
            self.assertIn("__syncthreads();", cu)

        combined_cu, _ = xlc_gpu.compile_gpu_source(SRC, target="cuda", reduce2pass="sum")
        self.assertIn("xl_reduce2pass_pass1", combined_cu)
        self.assertIn("xl_reduce2pass_pass2", combined_cu)

        gxx = shutil.which("g++")
        if gxx is not None:
            shim = (
                "#pragma once\n#include <cmath>\n#include <cstdint>\n"
                "struct _d3 { unsigned x, y, z; };\n"
                "static _d3 blockIdx{0,0,0}, threadIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};\n"
                "#define __global__\n#define __restrict__\n#define __shared__ static\n"
                "inline void __syncthreads() {}\n"
            )
            with tempfile.TemporaryDirectory() as tmp:
                with open(os.path.join(tmp, "cuda_runtime.h"), "w") as f:
                    f.write(shim)
                path = os.path.join(tmp, "r2p.cu")
                with open(path, "w") as f:
                    f.write(xlc_gpu.emit_cuda_reduce2pass(op="sum"))
                r = subprocess.run([gxx, "-x", "c++", "-std=c++17", "-fsyntax-only", "-I", tmp, path],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_ternlog_cuda_and_wgsl_m3(self) -> None:
        """M3: ternlog_u32 lowers to PTX lop3.b32 in CUDA and bitwise helper in WGSL."""
        src = """
@export
fn logic_net(out: u32[64], a: u32[64], b: u32[64], c: u32[64]) -> void {
  for i in 0..64 {
    out[i] = ternlog_u32(a[i], b[i], c[i], 0x96)
  }
}
"""
        cu, _ = xlc_gpu.compile_gpu_source(src, target="cuda")
        self.assertIn("lop3.b32", cu)
        self.assertIn("xl_ternlog_u32_imm<150>", cu)
        wgsl, _ = xlc_gpu.compile_gpu_source(src, target="wgsl")
        self.assertIn("fn xl_ternlog_u32(", wgsl)
        self.assertIn("xl_ternlog_u32(u32(", wgsl)

        gxx = shutil.which("g++")
        if gxx is not None:
            shim = (
                "#pragma once\n#include <cmath>\n#include <cstdint>\n"
                "struct _d3 { unsigned x, y, z; };\n"
                "static _d3 blockIdx{0,0,0}, threadIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};\n"
                "#define __global__\n#define __device__\n#define __shared__ static\n"
                "#define __forceinline__ inline\ninline void __syncthreads() {}\n"
            )
            with tempfile.TemporaryDirectory() as tmp:
                with open(os.path.join(tmp, "cuda_runtime.h"), "w") as f:
                    f.write(shim)
                path = os.path.join(tmp, "tl.cu")
                with open(path, "w") as f:
                    f.write(cu)
                r = subprocess.run([gxx, "-x", "c++", "-std=c++17", "-fsyntax-only", "-I", tmp, path],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
