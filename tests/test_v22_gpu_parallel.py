"""Regression tests for v2.2 GPU parallelizer unblocking, affine disjointness, WGSL helpers, host_launcher & -I forwarding."""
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


def _gxx_check(cu_src: str, extra_flags: list[str] | None = None) -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ unavailable")
    patched = re.sub(r"<<<[^>]+>>>", "", cu_src)
    with tempfile.TemporaryDirectory() as td:
        Path(td, "cuda_runtime.h").write_text(CUDA_SHIM, encoding="utf-8")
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
        Path(td, "cuda_runtime.h").write_text(CUDA_SHIM, encoding="utf-8")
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


def _extract_cuda_fn(cu_src: str, fn_name: str) -> str:
    m = re.search(rf"(?:extern \"C\" __global__|static int)\s+(?:void\s+)?{re.escape(fn_name)}\s*\(", cu_src)
    assert m is not None, f"{fn_name} not found in CUDA output"
    start = m.start()
    end = cu_src.find("\n}\n", start)
    assert end != -1, f"closing brace for {fn_name} not found"
    return cu_src[start:end + 3]


def test_stdlib_nn_and_quant_gpu_parallelization():
    # lib/nn.xl: all 7 kernels (incl. rmsnorm_f32, layernorm_f32, softmax_stable_f32, rope_half_f32) parallelized in CUDA
    cu_nn, man_nn = xlc_gpu.compile_gpu_source(
        path=str(ROOT / "lib" / "nn.xl"), target="cuda", host=True, cuda_graph=True
    )
    assert len(man_nn) == 7
    assert "single-thread fallback:" not in cu_nn, cu_nn
    for kname in ("xl_rmsnorm_f32", "xl_layernorm_f32", "xl_softmax_stable_f32", "xl_rope_half_f32"):
        body = _extract_cuda_fn(cu_nn, kname)
        assert "single-thread fallback:" not in body
        assert "blockIdx.x * blockDim.x + threadIdx.x" in body
    _gxx_check(cu_nn)

    # Runtime sanity on emitted CUDA softmax_stable_f32 & rope_half_f32 (single-thread host mock)
    _gxx_run(
        cu_nn,
        r"""
        #include <cassert>
        #include <cmath>
        int main() {
          float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
          float out[4] = {0, 0, 0, 0};
          xl_softmax_stable_f32(out, x, 4);
          float sum = out[0] + out[1] + out[2] + out[3];
          assert(std::fabs(sum - 1.0f) < 1e-5f);
          assert(out[3] > out[2] && out[2] > out[1] && out[1] > out[0]);

          float rx[6] = {1, 2, 3, 4, 5, 6};
          float ro[6] = {0};
          xl_rope_half_f32(ro, rx, 6, 2, 0, 10000.0f); // pos=0 -> identity (incl. odd tail hd=3)
          for (int i = 0; i < 6; ++i) assert(std::fabs(ro[i] - rx[i]) < 1e-5f);
          return 0;
        }
        """,
    )

    # lib/quant.xl: all 8 kernels (incl. int8_sym_quant_f32) parallelized in BOTH CUDA & WGSL
    cu_q, man_q = xlc_gpu.compile_gpu_source(
        path=str(ROOT / "lib" / "quant.xl"), target="cuda", host=True, cuda_graph=True
    )
    wg_q, man_qw = xlc_gpu.compile_gpu_source(path=str(ROOT / "lib" / "quant.xl"), target="wgsl")
    assert len(man_q) == 8 and len(man_qw) == 8
    assert "single-thread fallback:" not in cu_q, cu_q
    assert "single-thread fallback:" not in wg_q, wg_q
    # Early-return zero-fill loop inside int8_sym_quant_f32 is itself grid-stride parallel
    q_wgsl_body = wg_q[wg_q.index("fn xl_int8_sym_quant_f32"):]
    q_wgsl_body = q_wgsl_body[:q_wgsl_body.index("\n}\n") + 3]
    assert q_wgsl_body.count("+ _gid.x;") == 2, q_wgsl_body
    _gxx_check(cu_q)

    # Non-uniform early-return guards (array read or user fn call) MUST stay single-thread fallback
    non_uniform_src = """
    fn check_n(n: usize) -> usize { return n }
    @export
    fn arr_guard(out: f32[n], x: f32[n], n: usize) -> void {
      if x[0] == 0.0 { return }
      for i in 0..n { out[i] = x[i] }
    }
    @export
    fn call_guard(out: f32[n], x: f32[n], n: usize) -> void {
      if check_n(n) == 0 { return }
      for i in 0..n { out[i] = x[i] }
    }
    """
    cu_nu, _ = xlc_gpu.compile_gpu_source(src=non_uniform_src, target="cuda")
    wg_nu, _ = xlc_gpu.compile_gpu_source(src=non_uniform_src, target="wgsl")
    assert cu_nu.count("single-thread fallback:") == 2
    assert wg_nu.count("single-thread fallback:") == 2
    _gxx_check(cu_nu)


def test_affine_disjointness_parallel_and_racy_serial():
    # bench/kernels.xl: xeno_bf16_pack_unpack_f32 restored to parallel, full file g++ syntax-clean
    bench_cu, bench_man = xlc_gpu.compile_gpu_source(
        path=str(ROOT / "bench" / "kernels.xl"), target="cuda", skip_non_void=True
    )
    assert len(bench_man) == 63
    bf16_body = _extract_cuda_fn(bench_cu, "xl_xeno_bf16_pack_unpack_f32")
    assert "single-thread fallback:" not in bf16_body
    assert "blockIdx.x * blockDim.x + threadIdx.x" in bf16_body
    assert "__AVX2__" not in bench_cu
    assert "__AVX512F__" not in bench_cu
    assert "__ARM_NEON" not in bench_cu
    _gxx_check(bench_cu)
    _gxx_check(bench_cu, extra_flags=["-mavx2", "-mfma"])

    # Standalone stride-2 and bounded half-split (start==0, end<=half) parallelize in CUDA & WGSL
    safe_affine = """
    @export
    fn stride2_pair(out: f32[128], x: f32[128]) -> void {
      for i0 in 0..64 {
        let i: usize = i0 * 2
        out[i] = x[i] + 1.0
        out[i + 1] = x[i + 1] - 1.0
      }
    }
    @export
    fn half_split_1d(out: f32[n], x: f32[n], n: usize, off: usize, half: usize) -> void {
      for i in 0..half {
        out[off + i] = x[off + i] * 2.0
        out[off + i + half] = x[off + i + half] * 3.0
      }
    }
    """
    cu_ok, _ = xlc_gpu.compile_gpu_source(src=safe_affine, target="cuda")
    wg_ok, _ = xlc_gpu.compile_gpu_source(src=safe_affine, target="wgsl")
    assert "single-thread fallback:" not in cu_ok, cu_ok
    assert "single-thread fallback:" not in wg_ok, wg_ok
    _gxx_check(cu_ok)

    # Soundness guards: racy_shift, out[i,0];out[1,i], 1D shift, stride-2 collision, unproven half MUST stay serial
    racy_cases = """
    @export
    fn racy_shift(a: f32[8][8], out: f32[8][8]) -> void {
      for i in 0..7 {
        for j in 0..8 {
          out[i, j] = a[i, j]
          out[i + 1, j] = out[i, j] + 1.0
        }
      }
    }
    @export
    fn cross_write(out: f32[8][8]) -> void {
      for i in 0..8 {
        out[i, 0] = 1.0
        out[1, i] = 2.0
      }
    }
    @export
    fn racy_1d_shift(out: f32[16], x: f32[16]) -> void {
      for i in 0..15 {
        out[i] = x[i]
        out[i + 1] = x[i] + 1.0
      }
    }
    @export
    fn bad_stride2_collide(out: f32[32], x: f32[32]) -> void {
      for i in 0..15 {
        out[2 * i] = x[2 * i]
        out[2 * i + 2] = x[2 * i + 1]
      }
    }
    @export
    fn bad_half_unbounded(out: f32[n], x: f32[n], n: usize, half: usize) -> void {
      for i in 0..n {
        out[i] = x[i]
        out[i + half] = x[i]
      }
    }
    """
    cu_bad, _ = xlc_gpu.compile_gpu_source(src=racy_cases, target="cuda")
    wg_bad, _ = xlc_gpu.compile_gpu_source(src=racy_cases, target="wgsl")
    assert cu_bad.count("single-thread fallback:") == 5, cu_bad
    assert wg_bad.count("single-thread fallback:") == 5, wg_bad
    _gxx_check(cu_bad)


def test_reduction_max_min_calls_and_fused_store_reduction():
    src = """
    @export
    fn rmax_call(x: f32[256], out: f32[4]) -> void {
      let m1: f32 = x[0]
      for i in 0..256 { m1 = max(m1, x[i]) }
      let m2: f32 = x[0]
      for i in 0..256 { m2 = fmax(x[i], m2) }
      let mn1: f32 = x[0]
      for i in 0..256 { mn1 = min(mn1, x[i]) }
      let mn2: f32 = x[0]
      for i in 0..256 { mn2 = fmin(x[i], mn2) }
      out[0] = m1
      out[1] = m2
      out[2] = mn1
      out[3] = mn2
    }
    @export
    fn softmax_f32_fused(out: f32[n], x: f32[n], n: usize) -> void {
      if n == 0 { return }
      let m: f32 = x[0]
      for i in 1..n { m = fmax(m, x[i]) }
      let s: f32 = 0.0
      for i in 0..n {
        let e: f32 = exp(x[i] - m)
        out[i] = e
        s += e
      }
      let inv: f32 = 1.0 / s
      for i in 0..n { out[i] *= inv }
    }
    """
    cu, _ = xlc_gpu.compile_gpu_source(src=src, target="cuda", auto_2pass=True)
    wg, _ = xlc_gpu.compile_gpu_source(src=src, target="wgsl", auto_2pass=True)
    assert "single-thread fallback:" not in cu, cu
    assert "single-thread fallback:" not in wg, wg
    assert "fmaxf(_red0[threadIdx.x]" in cu and "fminf(_red2[threadIdx.x]" in cu
    assert "max(_xl_red0[_lid.x]" in wg and "min(_xl_red2[_lid.x]" in wg
    assert "xl_rmax_call_2pass_0_pass1" in cu and "xl_rmax_call_2pass_3_pass1" in cu
    assert "xl_rmax_call_2pass_0_pass1" in wg and "xl_rmax_call_2pass_3_pass1" in wg
    _gxx_check(cu)

    # Prefix sum, reduction reading stored array, and self-dependent acc MUST remain single-thread
    bad_red = """
    @export
    fn prefix_sum(out: f32[64], x: f32[64]) -> void {
      let s: f32 = 0.0
      for i in 0..64 {
        s += x[i]
        out[i] = s
      }
    }
    @export
    fn store_read_by_red(out: f32[64], x: f32[64], res: f32[1]) -> void {
      let s: f32 = 0.0
      for i in 0..64 {
        out[i] = exp(x[i])
        s += out[i]
      }
      res[0] = s
    }
    @export
    fn self_doubling(res: f32[1]) -> void {
      let s: f32 = 1.0
      for i in 0..8 { s += s }
      res[0] = s
    }
    """
    cu_b, _ = xlc_gpu.compile_gpu_source(src=bad_red, target="cuda")
    wg_b, _ = xlc_gpu.compile_gpu_source(src=bad_red, target="wgsl")
    assert cu_b.count("single-thread fallback:") == 3, cu_b
    assert wg_b.count("single-thread fallback:") == 3, wg_b
    _gxx_check(cu_b)


def test_wgsl_local_ptr_and_inlined_storage_helpers():
    # 1. Local-array helpers emit WGSL 1.0 ptr<function, array<T, N>>, (*a)[...], and &tmp
    local_src = """
    fn inner4(a: f32[4]) -> f32 {
      let s: f32 = 0.0
      for i in 0..4 { s += a[i] }
      return s
    }
    fn sum4(a: f32[4]) -> f32 {
      return inner4(a)
    }
    fn bump4(a: f32[4], k: f32) -> void {
      for i in 0..4 { a[i] = a[i] + k }
    }
    @export
    fn use_local(out: f32[16], x: f32[16]) -> void {
      for i in 0..16 {
        let tmp: f32[4]
        for j in 0..4 { tmp[j] = x[i] + f32(j) }
        bump4(tmp, 1.0)
        out[i] = sum4(tmp)
      }
    }
    """
    wg_loc, _ = xlc_gpu.compile_gpu_source(src=local_src, target="wgsl")
    assert "single-thread fallback:" not in wg_loc
    assert "ptr<function, array<f32, 4>>" in wg_loc
    assert "(*a)[i]" in wg_loc
    assert "xl_bump4(&tmp," in wg_loc and "xl_sum4(&tmp)" in wg_loc
    assert "xl_inner4(a)" in wg_loc  # forwarded ptr param without double &
    assert "ptr<storage" not in wg_loc

    # 2. Storage-slice void helper (softmax_row_f32) and early-return void helper (top8_insert) inline cleanly
    slice_src = """
    const COLS: usize = 16
    fn softmax_row(out: f32[COLS], inp: f32[COLS]) -> void {
      let m: f32 = inp[0]
      for c in 1..COLS { if inp[c] > m { m = inp[c] } }
      let s: f32 = 0.0
      for c in 0..COLS {
        let e: f32 = exp_fast(inp[c] - m)
        out[c] = e
        s += e
      }
      for c in 0..COLS { out[c] /= s }
    }
    fn top4_ins(bv: f32[4], v: f32) -> void {
      if !(v > bv[3]) { return }
      bv[3] = v
    }
    @export
    fn softmax_rows(out: f32[32][COLS], inp: f32[32][COLS]) -> void {
      for r in 0..32 { softmax_row(out[r], inp[r]) }
    }
    @export
    fn top4_kernel(val: f32[4], inp: f32[16]) -> void {
      for j in 0..4 { val[j] = -1e30 }
      for i in 0..16 { top4_ins(val, inp[i]) }
    }
    """
    wg_sl, _ = xlc_gpu.compile_gpu_source(src=slice_src, target="wgsl")
    assert "ptr<storage" not in wg_sl
    assert "fn xl_softmax_row(" not in wg_sl and "fn xl_top4_ins(" not in wg_sl
    sm_body = wg_sl[wg_sl.index("fn xl_softmax_rows"):wg_sl.index("fn xl_top4_kernel")]
    assert "single-thread fallback:" not in sm_body
    assert "_inl_off" in sm_body
    t4_body = wg_sl[wg_sl.index("fn xl_top4_kernel"):]
    assert "loop {" in t4_body and "break;" in t4_body

    # 3. Non-void array helper called with storage buffer MUST raise XLError (never emit invalid ptr<function>)
    bad_storage_ptr = """
    fn sum4(a: f32[4]) -> f32 {
      let s: f32 = 0.0
      for i in 0..4 { s += a[i] }
      return s
    }
    @export
    fn bad_call(out: f32[1], x: f32[4]) -> void {
      out[0] = sum4(x)
    }
    """
    with pytest.raises(xlc.XLError, match="wgsl target"):
        xlc_gpu.compile_gpu_source(src=bad_storage_ptr, target="wgsl")


def test_host_launcher_write_only_and_dynamic_blocks():
    src = """
    @export
    fn vec_silu_dyn(out: f32[n], x: f32[n], n: usize) -> void {
      for i in 0..n { out[i] = silu_fast(x[i]) }
    }
    @export
    fn axpy_rmw(y: f32[n], x: f32[n], a: f32, n: usize) -> void {
      for i in 0..n { y[i] += a * x[i] }
    }
    @export
    fn partial_then_accum(out: f32[n], n: usize) -> void {
      if n == 0 { return }
      out[0] = 1.0
      for i in 0..n { out[i] += 1.0 }
    }
    @export
    fn sum_dyn(x: f32[n], out: f32[1], n: usize) -> void {
      let s: f32 = 0.0
      for i in 0..n { s += x[i] }
      out[0] = s
    }
    """
    cu, _ = xlc_gpu.compile_gpu_source(src=src, target="cuda", host=True, cuda_graph=True)
    _gxx_check(cu)

    # Write-only `out` skips H->D cudaMemcpy, keeps D->H, and uses dynamic blocks formula
    l_silu = _extract_cuda_fn(cu, "xl_launch_vec_silu_dyn")
    assert "cudaMemcpy(d_out, out," not in l_silu, l_silu
    assert "cudaMemcpy(d_x, x," in l_silu, l_silu
    assert "cudaMemcpy(out, d_out," in l_silu, l_silu
    assert "cudaMemcpy(x, d_x," not in l_silu, l_silu
    assert "(_max_cnt + 255) / 256" in l_silu, l_silu
    assert "if (_blocks > 4096) _blocks = 4096;" in l_silu, l_silu
    assert "xl_vec_silu_dyn<<<dim3((unsigned)_blocks), dim3(256)>>>" in l_silu, l_silu

    # Read-modify-write `y` and partial-init `out` MUST keep H->D cudaMemcpy
    l_axpy = _extract_cuda_fn(cu, "xl_launch_axpy_rmw")
    assert "cudaMemcpy(d_y, y," in l_axpy and "cudaMemcpy(y, d_y," in l_axpy
    assert "cudaMemcpy(d_x, x," in l_axpy and "cudaMemcpy(x, d_x," not in l_axpy
    l_part = _extract_cuda_fn(cu, "xl_launch_partial_then_accum")
    assert "cudaMemcpy(d_out, out," in l_part and "cudaMemcpy(out, d_out," in l_part

    # Reduction launcher keeps single block dim3(1)
    l_sum = _extract_cuda_fn(cu, "xl_launch_sum_dyn")
    assert "xl_sum_dyn<<<dim3(1), dim3(256)>>>" in l_sum
    assert "cudaMemcpy(d_out, out," not in l_sum and "cudaMemcpy(out, d_out," in l_sum


def test_gpu_include_dirs_and_cli_flag():
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        inc = tdir / "inc"
        inc.mkdir()
        (inc / "helper.xl").write_text(
            "fn scale2(v: f32) -> f32 { return v * 2.0 }\n",
            encoding="utf-8",
        )
        main_src = (
            "import helper\n"
            "@export fn run_inc(out: f32[n], x: f32[n], n: usize) -> void {\n"
            "  for i in 0..n { out[i] = scale2(x[i]) }\n"
            "}\n"
        )
        main_xl = tdir / "m.xl"
        main_xl.write_text(main_src, encoding="utf-8")

        # API: path + include_dirs, and inline src + include_dirs
        cu1, m1 = xlc_gpu.compile_gpu_source(path=str(main_xl), target="cuda", include_dirs=[str(inc)])
        wg1, m2 = xlc_gpu.compile_gpu_source(path=str(main_xl), target="wgsl", include_dirs=[str(inc)])
        cu2, _ = xlc_gpu.compile_gpu_source(src=main_src, target="cuda", include_dirs=[str(inc)])
        wg2, _ = xlc_gpu.compile_gpu_source(src=main_src, target="wgsl", include_dirs=[str(inc)])
        assert m1[0]["name"] == "run_inc" and m2[0]["name"] == "run_inc"
        assert "xl_scale2(" in cu1 and "xl_scale2(" in cu2
        assert "xl_scale2(" in wg1 and "xl_scale2(" in wg2
        _gxx_check(cu1)

        # CLI: xlc_gpu.py m.xl -I inc --target cuda|wgsl -o out
        for tgt, ext in (("cuda", "cu"), ("wgsl", "wgsl")):
            out_p = tdir / f"out.{ext}"
            r = subprocess.run(
                [sys.executable, str(ROOT / "xlc_gpu.py"), str(main_xl), "-I", str(inc), "--target", tgt, "-o", str(out_p)],
                capture_output=True, text=True,
            )
            assert r.returncode == 0, r.stderr
            txt = out_p.read_text(encoding="utf-8")
            assert "xl_run_inc" in txt and "xl_scale2" in txt
            if tgt == "cuda":
                _gxx_check(txt)


def test_cuda_jewels_bare_shim_syntax():
    src = """
    @export
    fn jewels_check(a: f64[4], b: f64[4], x: f32[4], out: f64[2]) -> void {
      out[0] = kulisch92_dot_f64(a, b, 4)
      out[1] = welford_var_f32(x, 4)
    }
    """
    cu, _ = xlc_gpu.compile_gpu_source(src=src, target="cuda")
    assert "xl_d_bits_f64" in cu and "xl_d_from_bits_f64" in cu
    assert "xl_d_add_rn" in cu and "xl_d_sub_rn" in cu
    _gxx_check(cu)
