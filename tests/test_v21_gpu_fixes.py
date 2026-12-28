"""Regression tests for v2.1 GPU CUDA/WGSL correctness fixes."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402
import xlc_gpu  # noqa: E402
from tests.test_unified_targets import CUDA_SHIM  # noqa: E402

_EXTRA_CUDA_SHIM = CUDA_SHIM + r"""
static inline long long __double_as_longlong(double x) { long long u; std::memcpy(&u, &x, 8); return u; }
static inline double __longlong_as_double(long long u) { double x; std::memcpy(&x, &u, 8); return x; }
static inline double __dadd_rn(double a, double b) { return a + b; }
static inline double __dsub_rn(double a, double b) { return a - b; }
"""


def _gxx_check(cu_src: str, extra_flags: list[str] | None = None, shim: str = _EXTRA_CUDA_SHIM) -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ unavailable")
    patched = re.sub(r"<<<[^>]+>>>", "", cu_src)
    with tempfile.TemporaryDirectory() as td:
        Path(td, "cuda_runtime.h").write_text(shim, encoding="utf-8")
        kp = Path(td, "k.cu")
        kp.write_text(patched, encoding="utf-8")
        cmd = [gxx, "-x", "c++", "-std=c++17", "-fsyntax-only", "-Wno-unknown-pragmas", f"-I{td}", str(kp)]
        if extra_flags:
            cmd[1:1] = extra_flags
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def _gxx_run(cu_src: str, driver_src: str) -> str:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ unavailable")
    patched = re.sub(r"<<<[^>]+>>>", "", cu_src)
    with tempfile.TemporaryDirectory() as td:
        Path(td, "cuda_runtime.h").write_text(_EXTRA_CUDA_SHIM, encoding="utf-8")
        Path(td, "k.hpp").write_text(patched, encoding="utf-8")
        drv = Path(td, "drv.cpp")
        exe = Path(td, "drv")
        drv.write_text('#include "k.hpp"\n' + driver_src, encoding="utf-8")
        rb = subprocess.run(
            [gxx, "-std=c++17", "-O2", "-Wno-unknown-pragmas", f"-I{td}", str(drv), "-lm", "-o", str(exe)],
            capture_output=True, text=True,
        )
        assert rb.returncode == 0, rb.stderr
        rr = subprocess.run([str(exe)], capture_output=True, text=True)
        assert rr.returncode == 0, f"stdout={rr.stdout}\nstderr={rr.stderr}"
        return rr.stdout


def test_multi_reduction_wgsl_and_auto_2pass_uniqueness_and_filtering():
    src_multi = """
    @export
    fn rsum(x: f32[256], out: f32[1]) -> void {
        let s: f32 = 0.0
        for i in 0..256 { s += x[i] }
        out[0] = s
    }
    @export
    fn rmax(x: f32[256], out: f32[1]) -> void {
        let m: f32 = x[0]
        for i in 0..256 {
            if x[i] > m { m = x[i] }
        }
        out[0] = m
    }
    @export
    fn scale_after(x: f32[64], out: f32[64]) -> void {
        for i in 0..64 { out[i] = x[i] * 2.0 }
    }
    """
    wgsl, _ = xlc_gpu.compile_gpu_source(src=src_multi, target="wgsl", auto_2pass=True, reduce2pass="sum")
    wg_vars = re.findall(r"var<workgroup>\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", wgsl)
    assert len(wg_vars) >= 5
    assert len(wg_vars) == len(set(wg_vars)), f"duplicate workgroup vars: {wg_vars}"
    assert "_xl_red0" in wg_vars and "_xl_red1" in wg_vars

    fn_names = re.findall(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", wgsl)
    assert len(fn_names) == len(set(fn_names)), f"duplicate WGSL fns: {fn_names}"
    assert "xl_rsum_2pass_pass1" in fn_names and "xl_rmax_2pass_pass1" in fn_names

    # All auto_2pass + reduce2pass global bindings must be unique (no colliding @binding or var name)
    r2p_lines = [ln for ln in wgsl.splitlines() if "@group(0) @binding(" in ln and "_2pass" in ln]
    r2p_bindings = [re.search(r"@binding\((\d+)\)", ln).group(1) for ln in r2p_lines]
    r2p_names = [re.search(r"var<[^>]+>\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", ln).group(1) for ln in r2p_lines]
    assert len(r2p_bindings) == 8 and len(r2p_bindings) == len(set(r2p_bindings)), r2p_lines
    assert len(r2p_names) == 8 and len(r2p_names) == len(set(r2p_names)), r2p_lines
    assert "if (_gid.x == 0u)" not in wgsl[wgsl.index("fn xl_scale_after"):]
    assert "][" not in wgsl

    # Multiple direct reductions in one function + non-direct a[i]*b[i] must not emit wrong x[i] kernel
    src_dot = """
    @export
    fn dot_and_sum(a: f32[256], b: f32[256], x: f32[256], out: f32[3]) -> void {
        let dot: f32 = 0.0
        for i in 0..256 { dot += a[i] * b[i] }
        let s1: f32 = 0.0
        for i in 0..256 { s1 += a[i] }
        let s2: f32 = 0.0
        for i in 0..256 { s2 += x[i] }
        out[0] = dot
        out[1] = s1
        out[2] = s2
    }
    @export
    fn dot_only(a: f32[256], b: f32[256], out: f32[1]) -> void {
        let dot: f32 = 0.0
        for i in 0..256 { dot += a[i] * b[i] }
        out[0] = dot
    }
    """
    cu_dot, _ = xlc_gpu.compile_gpu_source(src=src_dot, target="cuda", auto_2pass=True)
    wg_dot, _ = xlc_gpu.compile_gpu_source(src=src_dot, target="wgsl", auto_2pass=True)
    assert "xl_dot_and_sum_2pass_0_pass1" in cu_dot and "xl_dot_and_sum_2pass_1_pass1" in cu_dot
    assert "xl_dot_and_sum_2pass_2_pass1" not in cu_dot
    assert "xl_dot_only_2pass" not in cu_dot
    assert "xl_dot_and_sum_2pass_0_pass1" in wg_dot and "xl_dot_and_sum_2pass_1_pass1" in wg_dot
    assert "xl_dot_only_2pass" not in wg_dot
    _gxx_check(cu_dot)

    with pytest.raises(xlc.XLError, match="power of 2"):
        xlc_gpu.emit_wgsl_reduce2pass(op="sum", wg_size=48)


def test_reduce2pass_tool_files_fixed():
    wgsl_tool = (ROOT / "tools" / "reduce2pass.wgsl").read_text(encoding="utf-8")
    assert "workgroupBarrierReduce" not in wgsl_tool
    assert "var<workgroup> smem: array<f32, 256>;" in wgsl_tool
    assert wgsl_tool.count("workgroupBarrier();") >= 4
    assert "fn pass1(" in wgsl_tool and "fn pass2(" in wgsl_tool

    cu_tool = (ROOT / "tools" / "reduce2pass.cu").read_text(encoding="utf-8")
    assert "((blockDim.x + 31) >> 5)" in cu_tool
    assert "(size_t)blockIdx.x * blockDim.x + threadIdx.x" in cu_tool
    assert "(size_t)gridDim.x * blockDim.x" in cu_tool


def test_wgsl_array_copy_builtins_and_warp_reduce_error():
    src = """
    @export
    fn copy_and_math(a: f32[4], x: f32[64], u: u32[64], out: f32[64], out_u: u32[64]) -> void {
        let t: f32[4] = a
        for i in 0..64 {
            let v: f32 = x[i]
            let b: u32 = bits_f32(v)
            let rb: f32 = from_bits_f32(b)
            let pc: u32 = u32(popcount(u[i]))
            let rng: u32 = lcg_next(u[i])
            out_u[i] = pc + rng
            out[i] = t[i & 3] + rb + softplus(v) + softplus_fast(v) + log_fast(v) + erf_fast(v) + normcdf(v) + normcdf_fast(v) + sinh(v) + cosh(v)
        }
    }
    """
    wgsl, _ = xlc_gpu.compile_gpu_source(src=src, target="wgsl")
    assert "][" not in wgsl
    assert re.search(r"t\[_i\d*\] = a_0\[_i\d*\];", wgsl), wgsl
    assert "bitcast<u32>(f32(" in wgsl
    assert "bitcast<f32>(u32(" in wgsl
    assert "countOneBits(u32(" in wgsl
    assert "xl_lcg_next(u32(" in wgsl
    assert "xl_softplus(f32(" in wgsl
    assert "xl_log_fast(f32(" in wgsl
    assert "xl_erf_fast(f32(" in wgsl
    assert "xl_normcdf(f32(" in wgsl
    assert "fn xl_lcg_next(" in wgsl and "fn xl_softplus(" in wgsl and "fn xl_log_fast(" in wgsl
    assert "fn xl_erf_fast(" in wgsl and "fn xl_normcdf(" in wgsl
    assert not re.search(r"(?<!xl_)(?<!fn xl_)\b(bits_f32|from_bits_f32|popcount|lcg_next)\(", wgsl)
    assert "sinh(" in wgsl and "cosh(" in wgsl

    for wr_fn in ("warp_reduce_sum_f32", "warp_reduce_max_f32"):
        wr_src = f"@export fn wr(x: f32[32], out: f32[32]) -> void {{ for i in 0..32 {{ out[i] = {wr_fn}(x[i]) }} }}\n"
        with pytest.raises(xlc.XLError, match=wr_fn):
            xlc_gpu.compile_gpu_source(src=wr_src, target="wgsl")


def test_cuda_clamp_overloads_and_bench_kernels_syntax():
    src = """
    @export fn clamp_f32(a: f32[8], out: f32[8]) -> void { for i in 0..8 { out[i] = clamp(a[i], 0.0, 1.0) } }
    @export fn clamp_f64(a: f64[8], out: f64[8]) -> void { for i in 0..8 { out[i] = clamp(a[i], 0.0, 1.0) } }
    @export fn clamp_i32(a: i32[8], out: i32[8]) -> void { for i in 0..8 { out[i] = clamp(a[i], -5, 5) } }
    @export fn clamp_u32(a: u32[8], out: u32[8]) -> void { for i in 0..8 { out[i] = clamp(a[i], 0, 10) } }
    @export fn clamp_i64(a: i64[8], out: i64[8]) -> void { for i in 0..8 { out[i] = clamp(a[i], -10, 10) } }
    @export fn clamp_u64(a: u64[8], out: u64[8]) -> void { for i in 0..8 { out[i] = clamp(a[i], 0, 10) } }
    @export fn clamp_usize(a: usize[8], out: usize[8]) -> void { for i in 0..8 { out[i] = clamp(a[i], 0, 10) } }
    """
    cu, _ = xlc_gpu.compile_gpu_source(src=src, target="cuda")
    _gxx_check(cu)
    out = _gxx_run(
        cu,
        r"""
        #include <cassert>
        #include <cstdint>
        int main() {
          assert(xl_clamp(2.5, 0.0, 1.0) == 1.0);
          assert(xl_clamp((int64_t)-20, (int64_t)-10, (int64_t)10) == -10);
          assert(xl_clamp((uint32_t)99u, (uint32_t)0u, (uint32_t)10u) == 10u);
          assert(xl_clamp(UINT64_MAX, (uint64_t)0u, (uint64_t)10u) == 10u);
          return 0;
        }
        """,
    )
    assert out == ""

    bench_cu, man = xlc_gpu.compile_gpu_source(path=str(ROOT / "bench" / "kernels.xl"), target="cuda", skip_non_void=True)
    assert len(man) == 63
    _gxx_check(bench_cu)


def test_elementwise_2d_guards_graph_cleanup_and_host_launcher():
    src = """
    @export
    fn range_2d(a: f32[m][n], out: f32[m][n], s0: usize, e0: usize, s1: usize, e1: usize, m: usize, n: usize) -> void {
        for i in s0..e0 {
            for j in s1..e1 {
                out[i, j] = a[i, j] + 1.0
            }
        }
    }
    """
    wgsl, _ = xlc_gpu.compile_gpu_source(src=src, target="wgsl")
    cu, _ = xlc_gpu.compile_gpu_source(src=src, target="cuda", host=True, cuda_graph=True)

    # Underflow + overflow guards in both WGSL and CUDA
    assert re.search(r"if \(_e0\d* > _s0\d* && _e1\d* > _s1\d*\)", wgsl), wgsl
    assert "0xFFFFFFFFu / _nc" in wgsl
    assert re.search(r"if \(_e0\d* > _s0\d* && _e1\d* > _s1\d*\)", cu), cu
    assert "SIZE_MAX / _nc" in cu

    # CUDA Graph instantiate failure destroys graph handle (CUDART >= 12 and < 12) + destroy helper
    assert cu.count("cudaGraphDestroy(p->graph); p->graph = nullptr;") == 3
    assert cu.count("cudaGraphDestroy(g->graph); g->graph = nullptr;") == 3
    _gxx_check(cu, extra_flags=["-DCUDART_VERSION=12040"])
    _gxx_check(cu, extra_flags=["-DCUDART_VERSION=11080"])

    # host_launcher overflow guards and D->H skip for read-only param `a`
    launcher = cu[cu.index("static int xl_launch_range_2d("):cu.index("// CUDA Graphs:")]
    assert "SIZE_MAX / _d" in launcher
    assert "SIZE_MAX / sizeof(float)" in launcher
    assert "cudaMemcpy(out, d_out," in launcher
    assert "cudaMemcpy(a, d_a," not in launcher

    # Runtime check: reversed range performs 0 writes; valid range updates expected slice
    _gxx_run(
        cu,
        r"""
        #include <cassert>
        int main() {
          float a[16], out[16];
          for (int i = 0; i < 16; ++i) { a[i] = (float)i; out[i] = -1.0f; }
          xl_range_2d(a, out, 3, 1, 0, 4, 4, 4);
          for (int i = 0; i < 16; ++i) assert(out[i] == -1.0f);
          xl_range_2d(a, out, 0, 4, 3, 2, 4, 4);
          for (int i = 0; i < 16; ++i) assert(out[i] == -1.0f);
          xl_range_2d(a, out, 1, 3, 1, 3, 4, 4);
          for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
              assert(out[r * 4 + c] == ((r >= 1 && r < 3 && c >= 1 && c < 3) ? (a[r * 4 + c] + 1.0f) : -1.0f));
          return 0;
        }
        """,
    )


def test_cuda_jewels_workspace_dim_gt_512_and_mul64_dedup():
    src = """
    @export
    fn fv_all(
        C: i64[n], A: i64[n], B: i64[n],
        y: i64[n], x: i64[n],
        W: u16[n], xbf: u16[n], ybf: u64[n],
        Q: i64[n], K: i64[n], D: i64[n],
        out: i32[4], n: usize
    ) -> void {
        if n > 0 {
            out[0] = freivalds_matmul_m61(C, A, B, 1, 1, 1, 0)
            out[1] = freivalds_matvec_m61(y, A, x, 1, 1, 0)
            out[2] = freivalds_bf16_matvec_m61(W, xbf, ybf, 1, 1, 0)
            out[3] = freivalds_dist2_m61(Q, K, D, 1, 1, 1, 0)
        }
    }
    """
    cu, _ = xlc_gpu.compile_gpu_source(src=src, target="cuda")
    assert cu.count("void xl_d_mul64_128(") == 1
    assert "xl_d_mul64_128(a, b, &hi, &lo);" in cu
    assert "xl_freivalds_matmul_m61_ws(" in cu
    assert "xl_freivalds_matvec_m61_ws(" in cu
    assert "xl_freivalds_bf16_matvec_m61_ws(" in cu
    assert "xl_freivalds_dist2_m61_ws(" in cu

    _gxx_run(
        cu,
        r"""
        #include <cassert>
        #include <vector>
        #include <cstdint>
        int main() {
          // 1. matmul_m61_ws at dim 600 > 512 (m=2, k=600, n=600)
          const size_t m = 2, k = 600, n = 600;
          std::vector<int64_t> A(m * k), B(k * n), C(m * n, 0);
          for (size_t i = 0; i < m * k; ++i) A[i] = (int64_t)((i * 7) % 11) - 5;
          for (size_t i = 0; i < k * n; ++i) B[i] = (int64_t)((i * 13) % 9) - 4;
          for (size_t i = 0; i < m; ++i)
            for (size_t t = 0; t < k; ++t)
              for (size_t j = 0; j < n; ++j)
                C[i * n + j] += A[i * k + t] * B[t * n + j];
          std::vector<uint64_t> ws(n + k);
          assert(xl_freivalds_matmul_m61(C.data(), A.data(), B.data(), m, k, n, 0) == 0);
          assert(xl_freivalds_matmul_m61_ws(C.data(), A.data(), B.data(), m, k, n, 0, ws.data(), n + k - 1) == -1);
          assert(xl_freivalds_matmul_m61_ws(C.data(), A.data(), B.data(), m, k, n, 0, ws.data(), ws.size()) == 1);
          C[n + 17] += 1;
          assert(xl_freivalds_matmul_m61_ws(C.data(), A.data(), B.data(), m, k, n, 0, ws.data(), ws.size()) == 0);

          // 2. matvec_m61_ws at m=600 > 512
          std::vector<int64_t> Amv(m * 3), xmv(3), ymv(m, 0);
          const size_t mv_m = 600, mv_n = 3;
          Amv.resize(mv_m * mv_n);
          ymv.assign(mv_m, 0);
          for (size_t i = 0; i < mv_m * mv_n; ++i) Amv[i] = (int64_t)((i % 7) - 3);
          for (size_t j = 0; j < mv_n; ++j) xmv[j] = (int64_t)(j + 2);
          for (size_t i = 0; i < mv_m; ++i)
            for (size_t j = 0; j < mv_n; ++j)
              ymv[i] += Amv[i * mv_n + j] * xmv[j];
          assert(xl_freivalds_matvec_m61(ymv.data(), Amv.data(), xmv.data(), mv_m, mv_n, 0) == 0);
          assert(xl_freivalds_matvec_m61_ws(ymv.data(), Amv.data(), xmv.data(), mv_m, mv_n, 0, ws.data(), mv_m - 1) == -1);
          assert(xl_freivalds_matvec_m61_ws(ymv.data(), Amv.data(), xmv.data(), mv_m, mv_n, 0, ws.data(), mv_m) == 1);
          ymv[555] -= 1;
          assert(xl_freivalds_matvec_m61_ws(ymv.data(), Amv.data(), xmv.data(), mv_m, mv_n, 0, ws.data(), mv_m) == 0);

          // 3. bf16_matvec_m61_ws at rows=600 > 512 (using 1.0=0x3F80, 2.0=0x4000)
          const size_t rows = 600, cols = 2;
          std::vector<uint16_t> W(rows * cols, 0x3F80), xbf(cols, 0x4000);
          std::vector<uint64_t> ybf(rows, 4ULL); // 1.0*2.0 + 1.0*2.0 = 4
          assert(xl_freivalds_bf16_matvec_m61(W.data(), xbf.data(), ybf.data(), rows, cols, 0) == 0);
          assert(xl_freivalds_bf16_matvec_m61_ws(W.data(), xbf.data(), ybf.data(), rows, cols, 0, ws.data(), rows - 1) == -1);
          assert(xl_freivalds_bf16_matvec_m61_ws(W.data(), xbf.data(), ybf.data(), rows, cols, 0, ws.data(), rows) == 1);
          ybf[599] = 5ULL;
          assert(xl_freivalds_bf16_matvec_m61_ws(W.data(), xbf.data(), ybf.data(), rows, cols, 0, ws.data(), rows) == 0);

          // 4. dist2_m61_ws at dim=600 > 512
          const size_t nq = 2, nk = 2, dim = 600;
          std::vector<int64_t> Q(nq * dim), K(nk * dim), D(nq * nk, 0);
          for (size_t i = 0; i < nq * dim; ++i) Q[i] = (int64_t)(i % 5) - 2;
          for (size_t i = 0; i < nk * dim; ++i) K[i] = (int64_t)((i * 3) % 5) - 2;
          for (size_t i = 0; i < nq; ++i)
            for (size_t j = 0; j < nk; ++j)
              for (size_t d = 0; d < dim; ++d) {
                int64_t df = Q[i * dim + d] - K[j * dim + d];
                D[i * nk + j] += df * df;
              }
          assert(xl_freivalds_dist2_m61(Q.data(), K.data(), D.data(), nq, nk, dim, 0) == 0);
          assert(xl_freivalds_dist2_m61_ws(Q.data(), K.data(), D.data(), nq, nk, dim, 0, ws.data(), dim - 1) == -1);
          assert(xl_freivalds_dist2_m61_ws(Q.data(), K.data(), D.data(), nq, nk, dim, 0, ws.data(), dim) == 1);
          D[3] += 1;
          assert(xl_freivalds_dist2_m61_ws(Q.data(), K.data(), D.data(), nq, nk, dim, 0, ws.data(), dim) == 0);

          // Small dim legacy wrappers still pass/fail accurately
          int64_t a2[4] = {1,2,3,4}, b2[4] = {5,6,7,8}, c2[4] = {19,22,43,50};
          assert(xl_freivalds_matmul_m61(c2, a2, b2, 2, 2, 2, 0) == 1);
          c2[0] = 20;
          assert(xl_freivalds_matmul_m61(c2, a2, b2, 2, 2, 2, 0) == 0);
          return 0;
        }
        """,
    )
