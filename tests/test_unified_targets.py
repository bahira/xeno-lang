#!/usr/bin/env python3
"""Unified single-source verification for @packed, @warp_reduce, @kulisch,
CUDA Graphs emission (--cuda-graph), and freestanding 0-import wasm32 -msimd128."""
from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import xlc
import xlc_gpu

UNIFIED_XL = os.path.join(ROOT, "tests", "unified_primitives.xl")

CUDA_SHIM = r"""
#pragma once
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#ifndef CUDART_VERSION
#define CUDART_VERSION 12040
#endif
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static dim3 blockIdx(0, 0, 0), threadIdx(0, 0, 0), blockDim(1, 1, 1), gridDim(1, 1, 1);
#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
#define __restrict__ __restrict__
inline void __syncthreads() {}
typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0 };
typedef void *cudaStream_t;
typedef void *cudaGraph_t;
typedef void *cudaGraphExec_t;
inline cudaError_t cudaMalloc(void **p, size_t) { *p = nullptr; return cudaSuccess; }
inline cudaError_t cudaFree(void *) { return cudaSuccess; }
inline cudaError_t cudaMemcpy(void *, const void *, size_t, cudaMemcpyKind) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { return cudaSuccess; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t *g) { *g = nullptr; return cudaSuccess; }
#if CUDART_VERSION >= 12000
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t *e, cudaGraph_t, unsigned long long) { *e = nullptr; return cudaSuccess; }
#else
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t *e, cudaGraph_t, void *, char *, size_t) { *e = nullptr; return cudaSuccess; }
#endif
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
"""


class TestUnifiedTargets(unittest.TestCase):
    def _compile_cpu_so(self, c_code: str, tmp: str, name: str, flags: list[str]) -> ctypes.CDLL:
        c_path = os.path.join(tmp, f"{name}.c")
        so_path = os.path.join(tmp, f"{name}.so")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(c_code)
        rt_inc = os.path.join(ROOT, "runtime")
        cmd = ["gcc", "-shared", "-fPIC", "-O3", "-std=c99", *flags, f"-I{rt_inc}", c_path, "-lm", "-o", so_path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return ctypes.CDLL(so_path)

    def test_cli_target_all_and_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            man_path = os.path.join(tmp, "manifest.json")
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "xlc.py"),
                 UNIFIED_XL, "--target", "all", "--host", "--cuda-graph",
                 "-o", out_dir, "--manifest", man_path],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            for fn in ("unified_primitives.c", "unified_primitives.wasm.c", "unified_primitives.cu"):
                self.assertTrue(os.path.exists(os.path.join(out_dir, fn)), f"missing {fn}")
            with open(man_path, encoding="utf-8") as f:
                man = json.load(f)
            self.assertIn("c", man)
            self.assertIn("wasm", man)
            self.assertIn("cuda", man)
            c_by_name = {e["name"]: e for e in man["c"]}
            self.assertEqual(c_by_name["b243_dot_f32"]["packed"], "b243")
            self.assertEqual(c_by_name["warp_kulisch_sum_f64"]["warp_reduce"], 32)
            self.assertTrue(c_by_name["warp_kulisch_sum_f64"]["kulisch"])
            self.assertEqual(c_by_name["warp16_max_f32"]["warp_reduce"], 16)
            cu_by_name = {e["name"]: e for e in man["cuda"]}
            self.assertTrue(cu_by_name["simd_axpy_clamp"]["cuda_graph"])

    def test_cpu_scalar_avx2_and_wasm32_simd128_parity(self) -> None:
        with open(UNIFIED_XL, encoding="utf-8") as f:
            src = f.read()
        c_code, _ = xlc.compile_source(src)
        self.assertIn("typedef struct __attribute__((packed)) PackedHeader", c_code)
        self.assertIn("wasm_f32x4_pmax", c_code)
        self.assertIn("xl_kulisch_fma_f64", c_code)
        self.assertIn("@warp_reduce(32)", c_code)
        self.assertIn("@warp_reduce(16)", c_code)

        # Verify sizeof(PackedHeader) == 7
        with tempfile.TemporaryDirectory() as tmp:
            drv = c_code + "\nint xl_hdr_size(void) { return (int)sizeof(PackedHeader); }\n"
            # Ubuntu 26.04 (amd64v3) gcc defaults to -march=x86-64-v3 (__AVX2__ + __FMA__),
            # so explicitly target baseline x86-64 without FP contraction for the scalar reference.
            scalar_flags = (
                ["-march=x86-64", "-ffp-contract=off"]
                if platform.machine().lower() in ("x86_64", "amd64")
                else []
            )
            lib_scalar = self._compile_cpu_so(drv, tmp, "cpu_scalar", scalar_flags)
            self.assertEqual(lib_scalar.xl_hdr_size(), 7)
            lib_native = self._compile_cpu_so(drv, tmp, "cpu_native", ["-march=native", "-ffast-math"])

            # Compile real freestanding wasm32 -msimd128 binary (0 imports)
            ok_wasm, why_wasm = xlc.has_wasm_toolchain()
            if not ok_wasm:
                if os.environ.get("XL_REQUIRE_WASM") == "1":
                    self.fail(f"XL_REQUIRE_WASM=1 but WASM toolchain unavailable: {why_wasm}")
                self.skipTest(f"WASM toolchain unavailable: {why_wasm}")
            wasm_path = os.path.join(tmp, "unified.wasm")
            winfo = xlc.compile_wasm_binary(src, wasm_path)
            self.assertEqual(winfo["imports"], 0)
            self.assertTrue(winfo["has_simd128"], "expected WASM SIMD128 (0xFD) opcodes")
            for sym in (
                "xl_wasm_alloc", "xl_wasm_reset",
                "xl_b243_pack_unpack", "xl_b243_dot_f32",
                "xl_int4_roundtrip", "xl_bf16_roundtrip_vec",
                "xl_kulisch_dot_f64", "xl_warp_kulisch_sum_f64",
                "xl_warp16_max_f32", "xl_simd_axpy_clamp", "xl_simd_axpy_silu",
            ):
                self.assertIn(sym, winfo["exports"])

            # Prepare deterministic test inputs
            trits = [((i * 7 + 3) % 3) - 1 for i in range(320)]
            x320 = [((i % 17) - 8) * 0.25 for i in range(320)]
            i4_in = [((i * 5) % 16) - 8 for i in range(64)]
            f32_64 = [((i - 32) * 0.375) for i in range(64)]
            # Catastrophic cancellation: 1e16 + 62*1.0 - 1e16 == 62.0 (naive float64 gives 0.0)
            ka = [1e16] + [1.0] * 62 + [-1e16]
            kb = [1.0] * 64
            naive = 0.0
            for a, b in zip(ka, kb):
                naive += a * b
            self.assertEqual(naive, 0.0)
            wsum = [1e16] + [1.0] * 126 + [-1e16]
            wmax = [float((i * 37) % 128 - 50) * 0.5 for i in range(128)]
            wmax[73] = 123.75
            ax = [((i % 23) - 11) * 0.4 for i in range(256)]
            ay = [((i % 19) - 9) * 0.3 for i in range(256)]

            def run_cpu(lib: ctypes.CDLL) -> dict:
                c_trits = (ctypes.c_int32 * 320)(*trits)
                c_b243_p = (ctypes.c_uint8 * 64)()
                c_b243_o = (ctypes.c_int32 * 320)()
                lib.xl_b243_pack_unpack(c_trits, c_b243_p, c_b243_o)

                c_x320 = (ctypes.c_float * 320)(*x320)
                c_bdot = (ctypes.c_float * 1)()
                lib.xl_b243_dot_f32(c_b243_p, c_x320, c_bdot)

                c_i4 = (ctypes.c_int32 * 64)(*i4_in)
                c_i4_p = (ctypes.c_uint8 * 32)()
                c_i4_o = (ctypes.c_int32 * 64)()
                lib.xl_int4_roundtrip(c_i4, c_i4_p, c_i4_o)

                c_fx = (ctypes.c_float * 64)(*f32_64)
                c_bf = (ctypes.c_uint16 * 64)()
                c_fo = (ctypes.c_float * 64)()
                lib.xl_bf16_roundtrip_vec(c_fx, c_bf, c_fo)

                c_ka = (ctypes.c_double * 64)(*ka)
                c_kb = (ctypes.c_double * 64)(*kb)
                c_ko = (ctypes.c_double * 1)()
                lib.xl_kulisch_dot_f64(c_ka, c_kb, c_ko)

                c_ws = (ctypes.c_double * 128)(*wsum)
                c_wso = (ctypes.c_double * 1)()
                lib.xl_warp_kulisch_sum_f64(c_ws, c_wso)

                c_wm = (ctypes.c_float * 128)(*wmax)
                c_wmo = (ctypes.c_float * 1)()
                lib.xl_warp16_max_f32(c_wm, c_wmo)

                c_ax = (ctypes.c_float * 256)(*ax)
                c_ay = (ctypes.c_float * 256)(*ay)
                c_ac = (ctypes.c_float * 256)()
                c_as = (ctypes.c_float * 256)()
                lib.xl_simd_axpy_clamp(c_ax, c_ay, c_ac)
                lib.xl_simd_axpy_silu(c_ax, c_ay, c_as)
                return {
                    "b243_p": list(c_b243_p),
                    "b243_o": list(c_b243_o),
                    "bdot": c_bdot[0],
                    "i4_p": list(c_i4_p),
                    "i4_o": list(c_i4_o),
                    "bf": list(c_bf),
                    "bf_o": list(c_fo),
                    "kdot": c_ko[0],
                    "wsum": c_wso[0],
                    "wmax": c_wmo[0],
                    "ac": list(c_ac),
                    "as": list(c_as),
                }

            cpu_s = run_cpu(lib_scalar)
            cpu_n = run_cpu(lib_native)

            self.assertEqual(cpu_s["b243_o"], trits)
            self.assertEqual(cpu_s["i4_o"], i4_in)
            self.assertEqual(cpu_s["kdot"], 62.0)
            self.assertEqual(cpu_n["kdot"], 62.0)
            self.assertEqual(cpu_s["wsum"], 126.0)
            self.assertEqual(cpu_n["wsum"], 126.0)
            self.assertEqual(cpu_s["wmax"], 123.75)

            # Live Node.js 22 execution of zero-import wasm32 -msimd128 binary
            node = shutil.which("node")
            self.assertIsNotNone(node, "node is required for live WASM verification")
            payload = {
                "trits": trits, "x320": x320, "i4_in": i4_in, "f32_64": f32_64,
                "ka": ka, "kb": kb, "wsum": wsum, "wmax": wmax, "ax": ax, "ay": ay,
            }
            payload_path = os.path.join(tmp, "in.json")
            with open(payload_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            runner_js = r"""
const fs = require("fs");
const bytes = fs.readFileSync(process.argv[2]);
const inp = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const mod = new WebAssembly.Module(bytes);
const imports = WebAssembly.Module.imports(mod);
if (imports.length !== 0) {
  throw new Error("Expected 0 WASM imports, got " + imports.length);
}
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports;
const mem = ex.memory;
function allocI32(arr) {
  const p = ex.xl_wasm_alloc(arr.length * 4);
  new Int32Array(mem.buffer, p, arr.length).set(arr);
  return p;
}
function allocU8(n) { return ex.xl_wasm_alloc(n); }
function allocU16(n) { return ex.xl_wasm_alloc(n * 2); }
function allocF32(arr) {
  const p = ex.xl_wasm_alloc(arr.length * 4);
  new Float32Array(mem.buffer, p, arr.length).set(arr);
  return p;
}
function allocF64(arr) {
  const p = ex.xl_wasm_alloc(arr.length * 8);
  new Float64Array(mem.buffer, p, arr.length).set(arr);
  return p;
}
ex.xl_wasm_reset();
const pTrits = allocI32(inp.trits);
const pB243P = allocU8(64);
const pB243O = allocI32(new Array(320).fill(0));
ex.xl_b243_pack_unpack(pTrits, pB243P, pB243O);

const pX320 = allocF32(inp.x320);
const pBdot = allocF32([0]);
ex.xl_b243_dot_f32(pB243P, pX320, pBdot);

const pI4 = allocI32(inp.i4_in);
const pI4P = allocU8(32);
const pI4O = allocI32(new Array(64).fill(0));
ex.xl_int4_roundtrip(pI4, pI4P, pI4O);

const pFx = allocF32(inp.f32_64);
const pBf = allocU16(64);
const pFo = allocF32(new Array(64).fill(0));
ex.xl_bf16_roundtrip_vec(pFx, pBf, pFo);

const pKa = allocF64(inp.ka);
const pKb = allocF64(inp.kb);
const pKo = allocF64([0]);
ex.xl_kulisch_dot_f64(pKa, pKb, pKo);

const pWs = allocF64(inp.wsum);
const pWso = allocF64([0]);
ex.xl_warp_kulisch_sum_f64(pWs, pWso);

const pWm = allocF32(inp.wmax);
const pWmo = allocF32([0]);
ex.xl_warp16_max_f32(pWm, pWmo);

const pAx = allocF32(inp.ax);
const pAy = allocF32(inp.ay);
const pAc = allocF32(new Array(256).fill(0));
const pAs = allocF32(new Array(256).fill(0));
ex.xl_simd_axpy_clamp(pAx, pAy, pAc);
ex.xl_simd_axpy_silu(pAx, pAy, pAs);

const out = {
  imports: imports.length,
  b243_p: Array.from(new Uint8Array(mem.buffer, pB243P, 64)),
  b243_o: Array.from(new Int32Array(mem.buffer, pB243O, 320)),
  bdot: new Float32Array(mem.buffer, pBdot, 1)[0],
  i4_p: Array.from(new Uint8Array(mem.buffer, pI4P, 32)),
  i4_o: Array.from(new Int32Array(mem.buffer, pI4O, 64)),
  bf: Array.from(new Uint16Array(mem.buffer, pBf, 64)),
  bf_o: Array.from(new Float32Array(mem.buffer, pFo, 64)),
  kdot: new Float64Array(mem.buffer, pKo, 1)[0],
  wsum: new Float64Array(mem.buffer, pWso, 1)[0],
  wmax: new Float32Array(mem.buffer, pWmo, 1)[0],
  ac: Array.from(new Float32Array(mem.buffer, pAc, 256)),
  as: Array.from(new Float32Array(mem.buffer, pAs, 256)),
};
console.log(JSON.stringify(out));
"""
            js_path = os.path.join(tmp, "run.js")
            with open(js_path, "w", encoding="utf-8") as f:
                f.write(runner_js)
            r = subprocess.run([node, js_path, wasm_path, payload_path], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            w = json.loads(r.stdout)

            self.assertEqual(w["imports"], 0)
            self.assertEqual(w["b243_p"], cpu_s["b243_p"])
            self.assertEqual(w["b243_o"], cpu_s["b243_o"])
            self.assertEqual(w["bdot"], cpu_s["bdot"])
            self.assertEqual(w["i4_p"], cpu_s["i4_p"])
            self.assertEqual(w["i4_o"], cpu_s["i4_o"])
            self.assertEqual(w["bf"], cpu_s["bf"])
            self.assertEqual(w["bf_o"], cpu_s["bf_o"])
            self.assertEqual(w["kdot"], 62.0)
            self.assertEqual(w["wsum"], 126.0)
            self.assertEqual(w["wmax"], 123.75)
            for a, b in zip(w["ac"], cpu_s["ac"]):
                self.assertEqual(a, b)
            max_silu_err = max(abs(a - b) for a, b in zip(w["as"], cpu_s["as"]))
            self.assertLess(max_silu_err, 1e-6, f"silu max err {max_silu_err}")

    def test_cuda_warp_kulisch_and_graphs_syntax(self) -> None:
        cu, man = xlc_gpu.compile_gpu_source(target="cuda", host=True, cuda_graph=True, path=UNIFIED_XL)
        for needle in (
            "__shfl_down_sync",
            "0x0000ffffu",
            "0xffffffffu",
            "xl_kulisch_fma_f64",
            "xl_kulisch_combine_f64",
            "xl_graph_simd_axpy_clamp_t",
            "xl_graph_simd_axpy_clamp_capture",
            "xl_graph_simd_axpy_clamp_replay",
            "xl_graph_simd_axpy_clamp_destroy",
            "cudaStreamBeginCapture",
            "cudaGraphInstantiate",
            "cudaGraphLaunch",
            "xl_graph_pipeline_begin",
            "xl_graph_pipeline_end",
            "xl_graph_pipeline_replay",
            "xl_graph_pipeline_destroy",
        ):
            self.assertIn(needle, cu, f"missing {needle!r} in CUDA output")
        self.assertIn("<<<dim3(", cu)
        self.assertNotIn("_acc0cc0", cu)
        self.assertIn("__shfl_down_sync(_wmask0, _acc0, _off, 16)", cu)
        self.assertIn("fmaxf(_acc0, _wv0)", cu)
        self.assertTrue(any(k.get("cuda_graph") for k in man))

        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("no g++ available")
        import re
        host_check_src = re.sub(r"<<<[^>]+>>>", "", cu)
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "cuda_runtime.h"), "w", encoding="utf-8") as f:
                f.write(CUDA_SHIM)
            cu_path = os.path.join(tmp, "unified.cu")
            with open(cu_path, "w", encoding="utf-8") as f:
                f.write(host_check_src)
            for ver_macro in ("-DCUDART_VERSION=12040", "-DCUDART_VERSION=11080"):
                r = subprocess.run(
                    [gxx, "-x", "c++", "-std=c++17", "-fsyntax-only", ver_macro, "-I", tmp, cu_path],
                    capture_output=True, text=True,
                )
                self.assertEqual(r.returncode, 0, f"{ver_macro}:\n{r.stderr}")

    def test_negative_attribute_and_wasm_import_errors(self) -> None:
        with self.assertRaises(xlc.XLError):
            xlc.compile_source('@packed @align(16) struct Bad { a: u8, b: u32 }')
        with self.assertRaises(xlc.XLError):
            xlc.compile_source('@packed("invalid_fmt") struct Bad { a: u8 }')
        with self.assertRaises(xlc.XLError):
            xlc.compile_source('@export @warp_reduce(17) fn bad(x: f32[32], out: f32[1]) { out[0] = x[0] }')
        with self.assertRaises(xlc.XLError):
            xlc.compile_wasm_source('@export fn bad() { print(1) }')


if __name__ == "__main__":
    unittest.main()
