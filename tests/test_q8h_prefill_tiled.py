# SPDX-License-Identifier: MIT
"""Correctness, edge-case, and throughput tests for tiled Q8H prefill GEMM kernels.

Tests both:
  1. AVX-512 VNNI tiled/factored-bias ``xl_q8h_vnni_mm_g64`` (compiled strictly with
     ``-mavx512f -mavx512bw -mavx512vl -mavx512vnni``, no ``-mavx512dq`` required)
  2. Portable AVX2 tiled ``xl_q8h_avx2_mm_g64`` (compiled with ``-mavx2 -mfma`` and
     also checked without ``-mfma``)
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import models_xl  # noqa: E402
import models_xl_q8h  # noqa: E402

_VNNI_WRAPPER_C = r"""
#include "q8h_vnni.h"

void wrap_quant_u8(uint8_t *xu, float *xs, const float *x, size_t N) {
    xl_q8h_quant_u8_g64(xu, xs, x, N);
}

void wrap_vnni_mv(float *out, const int8_t *wq, const float *ws,
                  const float *x, size_t M, size_t N) {
    xl_q8h_vnni_mv_g64(out, wq, ws, x, M, N);
}

void wrap_vnni_mm(float *out, const int8_t *wq, const float *ws,
                  const float *x, size_t M, size_t N, size_t ntok_p, size_t sp) {
    xl_q8h_vnni_mm_g64(out, wq, ws, x, M, N, ntok_p, sp);
}

/* Token-by-token xl_q8h_vnni_mv_g64 loop baseline (zero cross-token weight reuse). */
void wrap_vnni_mv_loop(float *out, const int8_t *wq, const float *ws,
                       const float *x, size_t M, size_t N, size_t ntok_p, size_t sp) {
    float *tmp = (float *)malloc(M * sizeof(float));
    if (!tmp) abort();
    for (size_t t = 0; t < ntok_p; ++t) {
        xl_q8h_vnni_mv_g64(tmp, wq, ws, x + t * N, M, N);
        for (size_t i = 0; i < M; ++i) {
            out[i * sp + t] = tmp[i];
        }
    }
    free(tmp);
}

/* Naive ntok-unreused matvec (quantizes once, reloads wq and recomputes wb for every token). */
void wrap_vnni_mm_naive(float *out, const int8_t *wq, const float *ws,
                        const float *x, size_t M, size_t N, size_t ntok_p, size_t sp) {
    if (ntok_p == 0 || M == 0 || N == 0) return;
    const size_t ng = N / 64;
    uint8_t *xu_b = (uint8_t *)malloc(ntok_p * N);
    float *xs_b = (float *)malloc(ntok_p * ng * sizeof(float));
    if (!xu_b || !xs_b) abort();
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (ntok_p >= 8)
    #endif
    for (size_t t = 0; t < ntok_p; ++t) {
        xl_q8h_quant_u8_g64(xu_b + t * N, xs_b + t * ng, x + t * N, N);
    }
    const __m512i v128 = _mm512_set1_epi8((char)128);
    const __m512i zero = _mm512_setzero_si512();
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (size_t i = 0; i < M; ++i) {
        const int8_t *wi = wq + i * N;
        const float *si = ws + i * ng;
        for (size_t t = 0; t < ntok_p; ++t) {
            const uint8_t *xt = xu_b + t * N;
            const float *xst = xs_b + t * ng;
            __m512 a = _mm512_setzero_ps();
            for (size_t g = 0; g < ng; ++g) {
                const size_t kb = g * 64;
                const __m512i xv = _mm512_loadu_si512(xt + kb);
                const __m512i wr = _mm512_loadu_si512(wi + kb);
                a = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_sub_epi32(
                        _mm512_dpbusd_epi32(zero, xv, wr),
                        _mm512_dpbusd_epi32(zero, v128, wr))),
                    _mm512_set1_ps(si[g] * xst[g]), a);
            }
            out[i * sp + t] = _mm512_reduce_add_ps(a);
        }
    }
    free(xu_b);
    free(xs_b);
}
"""

_AVX2_WRAPPER_C = r"""
#include "q8h_vnni.h"

void wrap_quant_s8(int8_t *xs8, float *xs, const float *x, size_t N) {
    xl_q8h_avx2_quant_s8_g64(xs8, xs, x, N);
}

void wrap_avx2_mv(float *out, const int8_t *wq, const float *ws,
                  const float *x, size_t M, size_t N) {
    xl_q8h_avx2_mv_g64(out, wq, ws, x, M, N);
}

void wrap_simd_mv(float *out, const int8_t *wq, const float *ws,
                  const float *x, size_t M, size_t N) {
    xl_q8h_simd_mv_g64(out, wq, ws, x, M, N);
}

void wrap_avx2_mm(float *out, const int8_t *wq, const float *ws,
                  const float *x, size_t M, size_t N, size_t ntok_p, size_t sp) {
    xl_q8h_avx2_mm_g64(out, wq, ws, x, M, N, ntok_p, sp);
}

void wrap_simd_mm(float *out, const int8_t *wq, const float *ws,
                  const float *x, size_t M, size_t N, size_t ntok_p, size_t sp) {
    xl_q8h_simd_mm_g64(out, wq, ws, x, M, N, ntok_p, sp);
}

/* Naive AVX2 unreused matvec baseline for speedup comparison. */
void wrap_avx2_mm_naive(float *out, const int8_t *wq, const float *ws,
                        const float *x, size_t M, size_t N, size_t ntok_p, size_t sp) {
    if (ntok_p == 0 || M == 0 || N == 0) return;
    const size_t ng = N / 64;
    int8_t *xs8_b = (int8_t *)malloc(ntok_p * N);
    float *xs_b = (float *)malloc(ntok_p * ng * sizeof(float));
    if (!xs8_b || !xs_b) abort();
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (ntok_p >= 8)
    #endif
    for (size_t t = 0; t < ntok_p; ++t) {
        xl_q8h_avx2_quant_s8_g64(xs8_b + t * N, xs_b + t * ng, x + t * N, N);
    }
    const __m256i ones16 = _mm256_set1_epi16(1);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (size_t i = 0; i < M; ++i) {
        const int8_t *wi = wq + i * N;
        const float *si = ws + i * ng;
        for (size_t t = 0; t < ntok_p; ++t) {
            const int8_t *xt = xs8_b + t * N;
            const float *xst = xs_b + t * ng;
            __m256 a = _mm256_setzero_ps();
            for (size_t g = 0; g < ng; ++g) {
                const size_t kb = g * 64;
                const __m256i wl = _mm256_loadu_si256((const __m256i *)(wi + kb));
                const __m256i wh = _mm256_loadu_si256((const __m256i *)(wi + kb + 32));
                const __m256i xl = _mm256_loadu_si256((const __m256i *)(xt + kb));
                const __m256i xh = _mm256_loadu_si256((const __m256i *)(xt + kb + 32));
                const __m256i d = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wl), _mm256_sign_epi8(xl, wl)), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wh), _mm256_sign_epi8(xh, wh)), ones16));
                a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(si[g] * xst[g]), a);
            }
            out[i * sp + t] = xl_q8h_avx2_hsum_ps(a);
        }
    }
    free(xs8_b);
    free(xs_b);
}
"""

_F32_P = ctypes.POINTER(ctypes.c_float)
_I8_P = ctypes.POINTER(ctypes.c_int8)
_U8_P = ctypes.POINTER(ctypes.c_uint8)
_SZ = ctypes.c_size_t


def _host_has_flag(flag: str) -> bool:
    if os.name == "nt" or sys.platform == "darwin":
        return False
    try:
        txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    for line in txt.splitlines():
        if line.startswith("flags"):
            return flag in line.split()
    return False


def _compile_lib(tmp: Path, name: str, wrapper_src: str, extra_flags: list[str]) -> ctypes.CDLL:
    (tmp / "q8h_vnni.h").write_text(models_xl_q8h._Q8H_VNNI_H, encoding="utf-8")
    src = tmp / f"{name}.c"
    src.write_text(wrapper_src, encoding="utf-8")
    lib_path = tmp / f"{name}.so"
    cmd = [
        "gcc", "-O3", "-std=c11", "-fopenmp", *extra_flags,
        "-shared", "-fPIC", "-I", str(tmp), str(src), "-lm", "-o", str(lib_path),
    ]
    subprocess.check_call(cmd)
    return ctypes.CDLL(str(lib_path))


def _ref_dequant_mm_from_s8(
    wq: np.ndarray, ws: np.ndarray, xs8: np.ndarray, xs: np.ndarray
) -> np.ndarray:
    """Reference FP32 dequantized matmul from exact quantized (wq, ws) and (xs8, xs)."""
    M, N = wq.shape
    ntok = xs8.shape[0]
    ng = N // 64
    wf = (wq.reshape(M, ng, 64).astype(np.float64) * ws[:, :, None].astype(np.float64)).reshape(M, N)
    xf = (xs8.reshape(ntok, ng, 64).astype(np.float64) * xs[:, :, None].astype(np.float64)).reshape(ntok, N)
    return (wf @ xf.T).astype(np.float32)


def _quant_s8_via_vnni(lib: ctypes.CDLL, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ntok, N = x.shape
    ng = N // 64
    xu = np.empty((ntok, N), dtype=np.uint8)
    xs = np.empty((ntok, ng), dtype=np.float32)
    for t in range(ntok):
        lib.wrap_quant_u8(
            xu[t].ctypes.data_as(_U8_P),
            xs[t].ctypes.data_as(_F32_P),
            x[t].ctypes.data_as(_F32_P),
            N,
        )
    xs8 = (xu.astype(np.int16) - 128).astype(np.int8)
    return xs8, xs


def _quant_s8_via_avx2(lib: ctypes.CDLL, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ntok, N = x.shape
    ng = N // 64
    xs8 = np.empty((ntok, N), dtype=np.int8)
    xs = np.empty((ntok, ng), dtype=np.float32)
    for t in range(ntok):
        lib.wrap_quant_s8(
            xs8[t].ctypes.data_as(_I8_P),
            xs[t].ctypes.data_as(_F32_P),
            x[t].ctypes.data_as(_F32_P),
            N,
        )
    return xs8, xs


def _check_tol(got: np.ndarray, ref: np.ndarray, label: str) -> tuple[float, float]:
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    max_abs = float(diff.max()) if diff.size else 0.0
    max_ref = float(np.abs(ref).max()) if ref.size else 0.0
    lim = max(1e-4, 1e-5 * max_ref)
    assert max_abs <= lim, (
        f"{label}: max_abs={max_abs:.3e} > tol={lim:.3e} (max|ref|={max_ref:.3e})"
    )
    return max_abs, max_ref


def _bench_ms(fn, reps: int = 15, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dt = (time.perf_counter() - t0) * 1000.0
        if dt < best:
            best = dt
    return best


@pytest.fixture(scope="module")
def vnni_lib():
    if not models_xl_q8h.host_has_avx512_vnni():
        pytest.skip("host/gcc lacks AVX-512 VNNI")
    tmp = Path(tempfile.mkdtemp(prefix="test_q8h_vnni_"))
    try:
        # Strictly omit -mavx512dq to confirm header requires only f/bw/vl/vnni.
        lib = _compile_lib(
            tmp, "vnni_tiled", _VNNI_WRAPPER_C,
            ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni"],
        )
        lib.wrap_quant_u8.argtypes = [_U8_P, _F32_P, _F32_P, _SZ]
        lib.wrap_vnni_mv.argtypes = [_F32_P, _I8_P, _F32_P, _F32_P, _SZ, _SZ]
        lib.wrap_vnni_mm.argtypes = [_F32_P, _I8_P, _F32_P, _F32_P, _SZ, _SZ, _SZ, _SZ]
        lib.wrap_vnni_mv_loop.argtypes = [_F32_P, _I8_P, _F32_P, _F32_P, _SZ, _SZ, _SZ, _SZ]
        lib.wrap_vnni_mm_naive.argtypes = [_F32_P, _I8_P, _F32_P, _F32_P, _SZ, _SZ, _SZ, _SZ]
        yield lib
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="module")
def avx2_lib():
    if not (_host_has_flag("avx2") and _host_has_flag("fma")):
        pytest.skip("host lacks AVX2+FMA")
    tmp = Path(tempfile.mkdtemp(prefix="test_q8h_avx2_"))
    try:
        lib = _compile_lib(tmp, "avx2_tiled", _AVX2_WRAPPER_C, ["-mavx2", "-mfma"])
        lib.wrap_quant_s8.argtypes = [_I8_P, _F32_P, _F32_P, _SZ]
        lib.wrap_avx2_mv.argtypes = [_F32_P, _I8_P, _F32_P, _F32_P, _SZ, _SZ]
        lib.wrap_simd_mv.argtypes = [_F32_P, _I8_P, _F32_P, _F32_P, _SZ, _SZ]
        lib.wrap_avx2_mm.argtypes = [_F32_P, _I8_P, _F32_P, _F32_P, _SZ, _SZ, _SZ, _SZ]
        lib.wrap_simd_mm.argtypes = [_F32_P, _I8_P, _F32_P, _F32_P, _SZ, _SZ, _SZ, _SZ]
        lib.wrap_avx2_mm_naive.argtypes = [_F32_P, _I8_P, _F32_P, _F32_P, _SZ, _SZ, _SZ, _SZ]
        # Verify portable AVX2-only compile without -mfma succeeds too.
        _compile_lib(tmp, "avx2_nofma", _AVX2_WRAPPER_C.split("/* Naive")[0], ["-mavx2"])
        yield lib
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _rand_inputs(M: int, N: int, ntok: int, seed: int):
    rng = np.random.default_rng(seed)
    ng = N // 64
    wq = rng.integers(-128, 128, size=(M, N), dtype=np.int8)
    ws = (rng.standard_normal((M, ng)).astype(np.float32) * 0.02)
    x = rng.standard_normal((ntok, N)).astype(np.float32)
    return wq, ws, x


@pytest.mark.parametrize("shape", [(896, 896), (4864, 896), (896, 4864)])
@pytest.mark.parametrize("ntok", [1, 3, 4, 7, 16, 33, 64, 128])
def test_vnni_tiled_parity_qwen_shapes(vnni_lib, shape: tuple[int, int], ntok: int):
    M, N = shape
    wq, ws, x = _rand_inputs(M, N, ntok, seed=1000 + M + N + ntok)
    xs8, xs = _quant_s8_via_vnni(vnni_lib, x)
    ref_fp32 = _ref_dequant_mm_from_s8(wq, ws, xs8, xs)

    out_mm = np.full((M, ntok), np.nan, dtype=np.float32)
    out_mv = np.full((M, ntok), np.nan, dtype=np.float32)
    vnni_lib.wrap_vnni_mm(
        out_mm.ctypes.data_as(_F32_P),
        wq.ctypes.data_as(_I8_P),
        ws.ctypes.data_as(_F32_P),
        x.ctypes.data_as(_F32_P),
        M, N, ntok, ntok,
    )
    vnni_lib.wrap_vnni_mv_loop(
        out_mv.ctypes.data_as(_F32_P),
        wq.ctypes.data_as(_I8_P),
        ws.ctypes.data_as(_F32_P),
        x.ctypes.data_as(_F32_P),
        M, N, ntok, ntok,
    )
    assert np.all(np.isfinite(out_mm))
    _check_tol(out_mm, ref_fp32, f"VNNI vs FP32 ({M}x{N}, ntok={ntok})")
    _check_tol(out_mm, out_mv, f"VNNI vs MV ({M}x{N}, ntok={ntok})")


@pytest.mark.parametrize("shape", [(896, 896), (4864, 896), (896, 4864)])
@pytest.mark.parametrize("ntok", [1, 3, 4, 7, 16, 33, 64, 128])
def test_avx2_tiled_parity_qwen_shapes(avx2_lib, shape: tuple[int, int], ntok: int):
    M, N = shape
    wq, ws, x = _rand_inputs(M, N, ntok, seed=2000 + M + N + ntok)
    xs8, xs = _quant_s8_via_avx2(avx2_lib, x)
    ref_fp32 = _ref_dequant_mm_from_s8(wq, ws, xs8, xs)

    out_mm = np.full((M, ntok), np.nan, dtype=np.float32)
    avx2_lib.wrap_avx2_mm(
        out_mm.ctypes.data_as(_F32_P),
        wq.ctypes.data_as(_I8_P),
        ws.ctypes.data_as(_F32_P),
        x.ctypes.data_as(_F32_P),
        M, N, ntok, ntok,
    )
    assert np.all(np.isfinite(out_mm))
    _check_tol(out_mm, ref_fp32, f"AVX2 vs FP32 ({M}x{N}, ntok={ntok})")


def test_vnni_and_avx2_cross_parity_and_tails(vnni_lib, avx2_lib):
    """Check M%4!=0, M%2!=0, ntok%4!=0, padded stride sp>ntok, ntok==0, and adversarial rows."""
    for M, N, ntok in [(1, 64, 1), (3, 128, 7), (5, 192, 67), (7, 256, 3), (13, 384, 33)]:
        wq, ws, x = _rand_inputs(M, N, ntok, seed=3000 + M * 13 + ntok)
        sp = ntok + 11
        sentinel = np.float32(-12345.0)
        out_v = np.full((M, sp), sentinel, dtype=np.float32)
        out_a = np.full((M, sp), sentinel, dtype=np.float32)
        out_mv = np.full((M, sp), sentinel, dtype=np.float32)

        vnni_lib.wrap_vnni_mm(
            out_v.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
            ws.ctypes.data_as(_F32_P), x.ctypes.data_as(_F32_P), M, N, ntok, sp,
        )
        avx2_lib.wrap_avx2_mm(
            out_a.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
            ws.ctypes.data_as(_F32_P), x.ctypes.data_as(_F32_P), M, N, ntok, sp,
        )
        vnni_lib.wrap_vnni_mv_loop(
            out_mv.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
            ws.ctypes.data_as(_F32_P), x.ctypes.data_as(_F32_P), M, N, ntok, sp,
        )
        # Padded tail columns must remain untouched.
        assert np.all(out_v[:, ntok:] == sentinel)
        assert np.all(out_a[:, ntok:] == sentinel)
        _check_tol(out_v[:, :ntok], out_mv[:, :ntok], f"VNNI tail vs MV ({M}x{N}, ntok={ntok})")
        _check_tol(out_a[:, :ntok], out_mv[:, :ntok], f"AVX2 tail vs MV ({M}x{N}, ntok={ntok})")

    # ntok == 0 and M == 0 must be safe no-ops.
    wq0, ws0, x0 = _rand_inputs(4, 64, 1, seed=42)
    out0 = np.full((4, 8), np.float32(77.0), dtype=np.float32)
    vnni_lib.wrap_vnni_mm(
        out0.ctypes.data_as(_F32_P), wq0.ctypes.data_as(_I8_P),
        ws0.ctypes.data_as(_F32_P), x0.ctypes.data_as(_F32_P), 4, 64, 0, 8,
    )
    avx2_lib.wrap_avx2_mm(
        out0.ctypes.data_as(_F32_P), wq0.ctypes.data_as(_I8_P),
        ws0.ctypes.data_as(_F32_P), x0.ctypes.data_as(_F32_P), 4, 64, 0, 8,
    )
    assert np.all(out0 == 77.0)

    # Adversarial cases:
    # 1) Constant +127 weights with alternating +1/-1 x (true dot == 0; triggers wb_exact fallback).
    # 2) Constant -128 weights with extreme +1/-1 x (tests AVX2 abs(-128)=128, zero saturation).
    # 3) All-zero x and all-zero ws.
    # 4) Extreme mixed-scale group weights.
    M, N, ntok = 16, 256, 19
    ng = N // 64
    wq_adv = np.zeros((M, N), dtype=np.int8)
    wq_adv[0:4, :] = 127
    wq_adv[4:8, :] = -128
    wq_adv[8:12, :] = np.where((np.arange(N) % 2) == 0, 127, -128).astype(np.int8)
    wq_adv[12:16, :] = 127
    ws_adv = np.full((M, ng), 0.01, dtype=np.float32)
    ws_adv[12:16, 0] = 1e3
    ws_adv[12:16, 1:] = 1e-3
    ws_adv[3, :] = 0.0

    x_adv = np.zeros((ntok, N), dtype=np.float32)
    x_adv[0, :] = 0.0
    alt = np.where((np.arange(N) % 2) == 0, 1.0, -1.0).astype(np.float32)
    x_adv[1:, :] = alt
    x_adv[2, :] = 1.0

    xs8_v, xs_v = _quant_s8_via_vnni(vnni_lib, x_adv)
    ref_adv = _ref_dequant_mm_from_s8(wq_adv, ws_adv, xs8_v, xs_v)

    out_v = np.empty((M, ntok), dtype=np.float32)
    out_a = np.empty((M, ntok), dtype=np.float32)
    out_mv = np.empty((M, ntok), dtype=np.float32)
    vnni_lib.wrap_vnni_mm(
        out_v.ctypes.data_as(_F32_P), wq_adv.ctypes.data_as(_I8_P),
        ws_adv.ctypes.data_as(_F32_P), x_adv.ctypes.data_as(_F32_P), M, N, ntok, ntok,
    )
    avx2_lib.wrap_avx2_mm(
        out_a.ctypes.data_as(_F32_P), wq_adv.ctypes.data_as(_I8_P),
        ws_adv.ctypes.data_as(_F32_P), x_adv.ctypes.data_as(_F32_P), M, N, ntok, ntok,
    )
    vnni_lib.wrap_vnni_mv_loop(
        out_mv.ctypes.data_as(_F32_P), wq_adv.ctypes.data_as(_I8_P),
        ws_adv.ctypes.data_as(_F32_P), x_adv.ctypes.data_as(_F32_P), M, N, ntok, ntok,
    )
    np.testing.assert_array_equal(out_v[0:3, 1], 0.0)
    np.testing.assert_array_equal(out_a[0:3, 1], 0.0)
    np.testing.assert_array_equal(out_v[4:8, 1], 0.0)
    np.testing.assert_array_equal(out_a[4:8, 1], 0.0)
    np.testing.assert_array_equal(out_v[:, 0], 0.0)
    np.testing.assert_array_equal(out_a[:, 0], 0.0)
    np.testing.assert_array_equal(out_v[3, :], 0.0)
    np.testing.assert_array_equal(out_a[3, :], 0.0)
    # Biased/constant rows (0:8, 12:16 incl. ws=1e3) take wb_exact fallback -> bit-exact vs mv.
    np.testing.assert_array_equal(out_v[0:8], out_mv[0:8])
    np.testing.assert_array_equal(out_v[12:16], out_mv[12:16])
    # Alternating +127/-128 rows (8:12) are near zero-mean -> factored-bias fast path (within 1 ULP).
    _check_tol(out_v[8:12], out_mv[8:12], "VNNI adversarial alternating vs MV")
    _check_tol(out_v, ref_adv, "VNNI adversarial vs FP32")
    _check_tol(out_a, ref_adv, "AVX2 adversarial vs FP32")


def test_benchmark_prefill_qwen_shapes(vnni_lib, avx2_lib):
    """Benchmark Qwen2.5-0.5B shapes at ntok=64 and ntok=128 (prints table with -s)."""
    shapes = [(896, 896), (4864, 896), (896, 4864)]
    ntoks = [64, 128]

    print("\n=== Q8H Tiled Prefill GEMM Benchmark (Qwen2.5-0.5B shapes) ===")
    print(
        f"{'Shape':<10} {'T':>4} {'max|ref|':>8} | {'VNNI mm':>8} {'GF/s':>6} {'vs mv':>6} {'vs naive':>8} {'max_abs':>9} {'rel':>8} | "
        f"{'AVX2 mm':>8} {'GF/s':>6} {'vs naive':>8} {'max_abs':>9} {'rel':>8}"
    )
    print("-" * 128)
    for M, N in shapes:
        for ntok in ntoks:
            wq, ws, x = _rand_inputs(M, N, ntok, seed=5000 + M + N + ntok)
            out_v = np.empty((M, ntok), dtype=np.float32)
            out_mv = np.empty((M, ntok), dtype=np.float32)
            out_vn = np.empty((M, ntok), dtype=np.float32)
            out_a = np.empty((M, ntok), dtype=np.float32)
            out_an = np.empty((M, ntok), dtype=np.float32)
            gflops = 2.0 * M * N * ntok * 1e-9

            t_v = _bench_ms(lambda: vnni_lib.wrap_vnni_mm(
                out_v.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
                ws.ctypes.data_as(_F32_P), x.ctypes.data_as(_F32_P), M, N, ntok, ntok
            ), reps=15, warmup=3)
            t_mv = _bench_ms(lambda: vnni_lib.wrap_vnni_mv_loop(
                out_mv.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
                ws.ctypes.data_as(_F32_P), x.ctypes.data_as(_F32_P), M, N, ntok, ntok
            ), reps=5, warmup=1)
            t_vn = _bench_ms(lambda: vnni_lib.wrap_vnni_mm_naive(
                out_vn.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
                ws.ctypes.data_as(_F32_P), x.ctypes.data_as(_F32_P), M, N, ntok, ntok
            ), reps=5, warmup=1)
            t_a = _bench_ms(lambda: avx2_lib.wrap_avx2_mm(
                out_a.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
                ws.ctypes.data_as(_F32_P), x.ctypes.data_as(_F32_P), M, N, ntok, ntok
            ), reps=15, warmup=3)
            t_an = _bench_ms(lambda: avx2_lib.wrap_avx2_mm_naive(
                out_an.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
                ws.ctypes.data_as(_F32_P), x.ctypes.data_as(_F32_P), M, N, ntok, ntok
            ), reps=5, warmup=1)

            err_v, max_ref = _check_tol(out_v, out_mv, f"bench VNNI ({M}x{N}, T={ntok})")
            err_a, _ = _check_tol(out_a, out_mv, f"bench AVX2 ({M}x{N}, T={ntok})")
            rel_v = err_v / max_ref if max_ref > 0 else 0.0
            rel_a = err_a / max_ref if max_ref > 0 else 0.0

            print(
                f"{M}x{N:<4} {ntok:>4} {max_ref:8.1f} | "
                f"{t_v:6.3f}ms {gflops/(t_v*1e-3):6.1f} {t_mv/t_v:5.2f}x {t_vn/t_v:7.2f}x {err_v:9.2e} {rel_v:8.2e} | "
                f"{t_a:6.3f}ms {gflops/(t_a*1e-3):6.1f} {t_an/t_a:7.2f}x {err_a:9.2e} {rel_a:8.2e}"
            )
            assert t_v < t_mv, f"tiled VNNI should beat mv loop ({t_v:.3f} vs {t_mv:.3f})"
            assert t_v < t_vn, f"tiled VNNI should beat naive ({t_v:.3f} vs {t_vn:.3f})"
            assert t_a < t_an, f"tiled AVX2 should beat naive ({t_a:.3f} vs {t_an:.3f})"


@pytest.mark.parametrize(
    "shape",
    [(1, 64), (3, 128), (5, 192), (17, 256), (19, 384), (896, 896), (4864, 896), (896, 4864)],
)
def test_avx2_mv_parity_and_simd_aliases(avx2_lib, shape: tuple[int, int]):
    M, N = shape
    wq, ws, x = _rand_inputs(M, N, 1, seed=7000 + M * 3 + N)
    # Force -128 weights into first row (and tail if present) to test sign/abs exactness.
    wq[0, :32] = -128
    if M > 1:
        wq[M - 1, -32:] = -128
    xs8, xs = _quant_s8_via_avx2(avx2_lib, x)
    ref_fp32 = _ref_dequant_mm_from_s8(wq, ws, xs8, xs)[:, 0]

    out_mv = np.full(M, np.nan, dtype=np.float32)
    out_smv = np.full(M, np.nan, dtype=np.float32)
    out_smm = np.full((M, 4), np.nan, dtype=np.float32)
    out_amm = np.full((M, 4), np.nan, dtype=np.float32)
    x4 = np.repeat(x, 4, axis=0)

    avx2_lib.wrap_avx2_mv(
        out_mv.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
        ws.ctypes.data_as(_F32_P), x.ctypes.data_as(_F32_P), M, N,
    )
    avx2_lib.wrap_simd_mv(
        out_smv.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
        ws.ctypes.data_as(_F32_P), x.ctypes.data_as(_F32_P), M, N,
    )
    avx2_lib.wrap_avx2_mm(
        out_amm.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
        ws.ctypes.data_as(_F32_P), x4.ctypes.data_as(_F32_P), M, N, 4, 4,
    )
    avx2_lib.wrap_simd_mm(
        out_smm.ctypes.data_as(_F32_P), wq.ctypes.data_as(_I8_P),
        ws.ctypes.data_as(_F32_P), x4.ctypes.data_as(_F32_P), M, N, 4, 4,
    )
    assert np.all(np.isfinite(out_mv))
    np.testing.assert_array_equal(out_smv, out_mv)
    np.testing.assert_array_equal(out_smm, out_amm)
    max_abs, max_ref = _check_tol(out_mv, ref_fp32, f"AVX2 mv vs FP32 ({M}x{N})")
    rel = max_abs / max_ref if max_ref > 0 else 0.0
    assert rel < 1e-5, f"AVX2 mv rel={rel:.3e} >= 1e-5 ({M}x{N})"


def test_xlq8h_avx2_selection_and_env_optout(monkeypatch):
    if not models_xl_q8h.host_has_avx2():
        pytest.skip("host/gcc lacks AVX2+FMA")
    cfg = models_xl.Config(name="avx2-sel", D=64, NH=4, NKV=2, HD=16, FF=128, V=19, NL=1, SMAX=16)
    qw = models_xl_q8h.f32_to_q8h(cfg, models_xl.random_weights(cfg, seed=29), group=64)

    m_avx = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=False, use_vnni=False, use_avx2=True)
    try:
        assert not m_avx.use_vnni and m_avx.use_avx2
        c_src = Path(os.path.join(m_avx._tmp, "model.c")).read_text(encoding="utf-8")
        assert '#include "q8h_vnni.h"' in c_src
        assert "xl_q8h_simd_mv_g64(" in c_src
        assert "xl_q8h_simd_mm_g64(" in c_src
    finally:
        m_avx.close()

    m_sc = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=False, use_vnni=False, use_avx2=False)
    try:
        assert not m_sc.use_vnni and not m_sc.use_avx2
        c_src = Path(os.path.join(m_sc._tmp, "model.c")).read_text(encoding="utf-8")
        assert "q8h_vnni.h" not in c_src
    finally:
        m_sc.close()

    # Invalid group!=64 for AVX2
    qw32 = models_xl_q8h.f32_to_q8h(cfg, models_xl.random_weights(cfg, seed=29), group=32)
    with pytest.raises(ValueError, match="use_avx2=True"):
        models_xl_q8h.XLQ8HModel(cfg, qw32, use_vnni=False, use_avx2=True)

    # Env var opt-out XL_AVX2=0
    monkeypatch.setenv("XL_AVX2", "0")
    assert not models_xl_q8h.host_has_avx2()
    with pytest.raises(RuntimeError, match="XL_AVX2=0"):
        models_xl_q8h.XLQ8HModel(cfg, qw, use_vnni=False, use_avx2=True)

    # Auto-fallback when both are None and XL_VNNI=0
    monkeypatch.setenv("XL_AVX2", "1")
    monkeypatch.setenv("XL_VNNI", "0")
    models_xl_q8h.host_has_avx512_vnni.cache_clear()
    try:
        m_auto = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=False)
        try:
            assert not m_auto.use_vnni and m_auto.use_avx2
        finally:
            m_auto.close()
    finally:
        monkeypatch.delenv("XL_VNNI", raising=False)
        models_xl_q8h.host_has_avx512_vnni.cache_clear()


def test_xlq8h_end_to_end_prefill_and_decode_parity():
    if not models_xl_q8h.host_has_avx2():
        pytest.skip("host/gcc lacks AVX2+FMA")
    cfg = models_xl.Config(
        name="avx2-e2e", D=128, NH=4, NKV=2, HD=32, FF=256, V=67, NL=2, SMAX=48, bias=True, tied=True
    )
    w_f32 = models_xl.random_weights(cfg, seed=101)
    qw = models_xl_q8h.f32_to_q8h(cfg, w_f32, group=64)
    rng = np.random.default_rng(2026)
    toks = [int(t) for t in rng.integers(0, cfg.V, size=32)]
    ngen = 8

    m_avx = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=True, threads=4, use_vnni=False, use_avx2=True)
    m_sc = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=True, threads=4, use_vnni=False, use_avx2=False)
    models_to_close = [m_avx, m_sc]
    m_vnni = None
    if models_xl_q8h.host_has_avx512_vnni():
        m_vnni = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=True, threads=4, use_vnni=True)
        models_to_close.append(m_vnni)

    try:
        lg_avx = m_avx.prefill(toks, batched=True)
        lg_sc = m_sc.prefill(toks, batched=True)
        assert lg_avx.shape == (cfg.V,) and np.all(np.isfinite(lg_avx))
        assert lg_sc.shape == (cfg.V,) and np.all(np.isfinite(lg_sc))

        # AVX2 (W8A8) vs pure-XL scalar (W8A32): dynamic int8 activation quantization matches
        # test_models_xl_parity.py:test_q8h_vnni_parity (cos > 0.9995 + exact argmax).
        a64, s64 = lg_avx.astype(np.float64), lg_sc.astype(np.float64)
        cos_as = float(np.dot(a64, s64) / (np.linalg.norm(a64) * np.linalg.norm(s64)))
        assert cos_as > 0.9995, f"AVX2 vs scalar prefill cos={cos_as:.6f} <= 0.9995"
        assert int(lg_avx.argmax()) == int(lg_sc.argmax())

        g_avx = m_avx.generate_greedy(int(lg_avx.argmax()), len(toks), ngen)
        g_sc = m_sc.generate_greedy(int(lg_sc.argmax()), len(toks), ngen)
        assert g_avx == g_sc, f"greedy mismatch AVX2 vs scalar: {g_avx} vs {g_sc}"

        if m_vnni is not None:
            lg_v = m_vnni.prefill(toks, batched=True)
            err_av = float(np.max(np.abs(lg_avx - lg_v)))
            assert err_av < 1e-3, f"AVX2 vs VNNI prefill max_abs={err_av:.3e}"
            assert int(lg_avx.argmax()) == int(lg_v.argmax())
            g_v = m_vnni.generate_greedy(int(lg_v.argmax()), len(toks), ngen)
            assert g_avx == g_v, f"greedy mismatch AVX2 vs VNNI: {g_avx} vs {g_v}"

        # Verify AVX2 batched vs sequential prefill match tightly.
        for m in models_to_close:
            m.kc.fill(0.0)
            m.vc.fill(0.0)
            m.cc.fill(0.0)
        lg_avx_seq = m_avx.prefill(toks, batched=False)
        assert float(np.max(np.abs(lg_avx - lg_avx_seq))) < 1e-4

        # Also check decode step parity directly from fresh KV cache on a single token.
        for m in models_to_close:
            m.kc.fill(0.0)
            m.vc.fill(0.0)
            m.cc.fill(0.0)
        s_avx = m_avx.step(toks[0], 0)
        s_sc = m_sc.step(toks[0], 0)
        sa64, ss64 = s_avx.astype(np.float64), s_sc.astype(np.float64)
        cos_sas = float(np.dot(sa64, ss64) / (np.linalg.norm(sa64) * np.linalg.norm(ss64)))
        assert cos_sas > 0.9995, f"AVX2 vs scalar decode cos={cos_sas:.6f} <= 0.9995"
        assert int(s_avx.argmax()) == int(s_sc.argmax())
        if m_vnni is not None:
            s_v = m_vnni.step(toks[0], 0)
            assert float(np.max(np.abs(s_avx - s_v))) < 1e-3
            assert int(s_avx.argmax()) == int(s_v.argmax())
    finally:
        for m in models_to_close:
            m.close()

