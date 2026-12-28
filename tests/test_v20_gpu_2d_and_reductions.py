"""XL v2.0 GPU backend tests: 2D parallelism, sound reductions, generics, WGSL structs/helpers, auto_2pass, strict certs."""
from __future__ import annotations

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


def _gxx_check(cu_src: str) -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ unavailable")
    import re
    patched = re.sub(r"<<<[^>]+>>>", "", cu_src)
    with tempfile.TemporaryDirectory() as td:
        Path(td, "cuda_runtime.h").write_text(CUDA_SHIM, encoding="utf-8")
        kp = Path(td, "k.cu")
        kp.write_text(patched, encoding="utf-8")
        r = subprocess.run(
            [gxx, "-x", "c++", "-std=c++17", "-fsyntax-only", f"-I{td}", str(kp)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr


def test_bench_kernels_gpu_parallelism_and_serial_guards():
    prog = xlc.load_modules(str(ROOT / "bench" / "kernels.xl"), {})
    ck = xlc.Checker(prog)
    ck.check()
    pm = xlc_gpu.ParMapper()
    pm.prog, pm.ck = prog, ck
    results: dict[str, bool] = {}
    for d in prog.decls:
        if isinstance(d, xlc.Fn) and "export" in d.attrs and not d.generics:
            params, ret = ck.fns[d.name]
            if ret.base != "void":
                continue
            ok, _ = pm._kernel_plan(d.body, {n: t for n, t in params})
            results[d.name] = ok
    par_count = sum(1 for v in results.values() if v)
    assert len(results) == 63
    assert par_count >= 50, f"expected >= 50/63 parallel, got {par_count}/63"
    # Genuinely loop-carried / race-sensitive kernels MUST remain single-thread
    for serial_k in ("layernorm_backward_f32", "radix_sort_f32", "embedding_backward_f32"):
        assert results[serial_k] is False, f"{serial_k} must stay serial"


def test_flattened_2d_grid_stride_cuda_and_wgsl():
    src = """
    @export
    fn mat_add(out: f32[16][32], a: f32[16][32], b: f32[16][32]) -> void {
        for i in 0..16 {
            for j in 0..32 {
                out[i, j] = a[i, j] + b[i, j]
            }
        }
    }
    """
    cu, _ = xlc_gpu.compile_gpu_source(src=src, target="cuda")
    wgsl, _ = xlc_gpu.compile_gpu_source(src=src, target="wgsl")
    assert "_g2d" in cu and "_nr" in cu and "_nc" in cu and "if (_nc" in cu
    assert "_g2d" in wgsl and "_nr" in wgsl and "_nc" in wgsl and "if (_nc" in wgsl
    _gxx_check(cu)


def test_nonzero_reduction_init_nonpow2_and_warp16_multiwarp():
    src = """
    @export
    fn sum_with_init(x: f32[256], out: f32[1]) -> void {
        let s: f32 = 10.0
        for i in 0..256 { s += x[i] }
        out[0] = s
    }
    @export
    fn prod_with_init(x: f32[64], out: f32[1]) -> void {
        let p: f32 = 3.0
        for i in 0..64 { p *= x[i] }
        out[0] = p
    }
    @warp_reduce(16)
    @export
    fn warp16_sum(x: f32[512], out: f32[1]) -> void {
        let s: f32 = 7.0
        for i in 0..512 { s += x[i] }
        out[0] = s
    }
    """
    cu, _ = xlc_gpu.compile_gpu_source(src=src, target="cuda", auto_2pass=True)
    wgsl, _ = xlc_gpu.compile_gpu_source(src=src, target="wgsl", auto_2pass=True)

    # Non-zero init seeds thread 0 only
    assert "threadIdx.x == 0u) ? s : (float)(0.0f)" in cu
    assert "threadIdx.x == 0u) ? p : (float)(1.0f)" in cu
    assert "select(0.0, s, _lid.x == 0u)" in wgsl
    assert "select(1.0, p, _lid.x == 0u)" in wgsl

    # Non-pow2 blockDim.x safe loop + __activemask() + multi-warp fold for width=16
    assert "(blockDim.x & (blockDim.x - 1u)) == 0u" in cu
    assert "threadIdx.x + _s < blockDim.x" in cu
    assert "__activemask()" in cu
    assert "_wi < _nwarps0; _wi += 16u" in cu

    # auto_2pass emitted per-kernel 2-pass cross-workgroup kernels
    assert "xl_sum_with_init_2pass_pass1" in cu and "xl_sum_with_init_2pass_pass2" in cu
    assert "xl_sum_with_init_2pass_pass1" in wgsl and "xl_sum_with_init_2pass_pass2" in wgsl
    _gxx_check(cu)


def test_generics_and_wgsl_structs_and_helpers_and_strict_cert_cli():
    cu_src = """
    @export
    fn scale_gen<N: usize>(out: f32[N], x: f32[N]) -> void {
        for i in 0..N { out[i] = x[i] * 2.0 }
    }
    @export
    fn call_gen(out: f32[32], x: f32[32]) -> void {
        scale_gen(out, x)
    }
    """
    wgsl_src = """
    struct Pair {
        a: f32
        b: f32
    }
    fn double_val(x: f32) -> f32 { return x * 2.0 }
    @export
    fn scale_gen<N: usize>(out: f32[N], x: f32[N]) -> void {
        for i in 0..N { out[i] = double_val(x[i]) }
    }
    @export
    fn use_struct(out: f32[16], x: f32[16]) -> void {
        for i in 0..16 {
            let p: Pair
            p.a = x[i]
            p.b = double_val(p.a)
            out[i] = p.b
        }
    }
    """
    cu, cu_man = xlc_gpu.compile_gpu_source(src=cu_src, target="cuda")
    assert "xl_scale_gen__gen_" in cu
    assert any("scale_gen__gen_" in e["name"] for e in cu_man)
    _gxx_check(cu)

    wgsl, wgsl_man = xlc_gpu.compile_gpu_source(src=wgsl_src, target="wgsl")
    assert "struct Pair" in wgsl and "fn xl_double_val" in wgsl
    assert "fn xl_use_struct" in wgsl and any(e["name"] == "use_struct" for e in wgsl_man)

    # xlc-gpu CLI must enforce require_certs=True for @certified
    with tempfile.TemporaryDirectory() as td:
        cert_xl = Path(td) / "need_cert.xl"
        cert_xl.write_text(
            '@certified("tanh")\n@export fn f(x: f32[4], y: f32[4]) -> void { for i in 0..4 { y[i] = cert_eval("tanh", x[i]) } }\n',
            encoding="utf-8",
        )
        r = subprocess.run(
            [sys.executable, str(ROOT / "xlc_gpu.py"), str(cert_xl), "--target", "wgsl", "-o", str(Path(td) / "o.wgsl")],
            capture_output=True, text=True,
        )
        assert r.returncode != 0
