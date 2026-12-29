"""Tests for OS CSPRNG Freivalds seeding, xeno.freivalds.bf16.receipt.v1, FP_CONTRACT OFF guards, and hygiene."""
from __future__ import annotations

import ctypes
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402
from xlc_core import certs, wasm  # noqa: E402


def _compilers() -> list[str]:
    out = [c for c in ("gcc", "clang") if shutil.which(c)]
    assert out, "expected gcc or clang"
    return out


def _build_so(cc: str, code: str, tmp: Path, name: str, extra: list[str] | None = None) -> ctypes.CDLL:
    cp = tmp / f"{name}.c"
    sp = tmp / f"{name}.so"
    cp.write_text(code, encoding="utf-8")
    cmd = [
        cc, "-std=c11", "-O2", "-shared", "-fPIC",
        "-Wall", "-Wextra", "-Werror",
        *(extra or []),
        f"-I{ROOT / 'runtime'}",
        str(cp), "-lm", "-o", str(sp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"{cc} failed:\n{r.stderr}"
    return ctypes.CDLL(str(sp))


def test_os_csprng_helper_and_reset_independence():
    harness = r"""
#include "xl_runtime.h"
#include <float.h>

XL_EXPORT int test_os_csprng(uint64_t *out, const char **src) {
    return xl_fv_os_csprng_u64(out, src);
}
XL_EXPORT uint64_t test_csprng_u64(void) {
    return xl_fv_csprng_u64();
}
XL_EXPORT void test_reset_stats(void) {
    xl_reset_freivalds_stats();
}
XL_EXPORT int test_fv_f32_edge(const float *c, const float *a, const float *b, float rel_tol) {
    return xl_freivalds_verify_f32(c, a, b, 2, 2, 2, 2, rel_tol);
}
XL_EXPORT int test_fv_mm(const int64_t *c, const int64_t *a, const int64_t *b, size_t m, size_t k, size_t n, uint64_t seed) {
    return xl_freivalds_matmul_m61(c, a, b, m, k, n, seed);
}
XL_EXPORT int test_fv_mv(const int64_t *y, const int64_t *a, const int64_t *x, size_t m, size_t n, uint64_t seed) {
    return xl_freivalds_matvec_m61(y, a, x, m, n, seed);
}
XL_EXPORT int test_fv_bf16(const uint16_t *w, const uint16_t *x, const uint64_t *y, size_t r, size_t c, uint64_t seed) {
    return xl_freivalds_bf16_matvec_m61(w, x, y, r, c, seed);
}
XL_EXPORT int test_fv_conv(const int64_t *x, size_t nx, const int64_t *w, size_t nw, const int64_t *y, uint64_t seed) {
    return xl_freivalds_conv1d_m61(x, nx, w, nw, y, seed);
}
XL_EXPORT int test_fv_dist2(const int64_t *q, const int64_t *k, const int64_t *d, size_t nq, size_t nk, size_t dim, uint64_t seed) {
    return xl_freivalds_dist2_m61(q, k, d, nq, nk, dim, seed);
}
XL_EXPORT int test_rbf_boundary(void) {
    /* Exact boundary taus where exp(-x*x) == tau must not false-negative */
    static const float xs[] = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f};
    for (size_t i = 0; i < sizeof(xs) / sizeof(xs[0]); ++i) {
        float x = xs[i];
        float tau = (float)exp(-(double)x * (double)x);
        uint32_t u = xl_valuation_rbf_ucut(tau);
        if (exp(-(double)x * (double)x) >= (double)tau && !xl_valuation_rbf_keep_f32(x, u)) {
            return 0;
        }
    }
    return 1;
}
"""
    valid_sources = {
        b"linux_getrandom",
        b"posix_dev_urandom",
        b"bsd_arc4random_buf",
        b"windows_BCryptGenRandom",
    }
    with tempfile.TemporaryDirectory() as td:
        for cc in _compilers():
            lib = _build_so(cc, harness, Path(td), f"csprng_{cc}")
            lib.test_os_csprng.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_char_p)]
            lib.test_os_csprng.restype = ctypes.c_int
            lib.test_csprng_u64.restype = ctypes.c_uint64
            lib.test_fv_f32_edge.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
            lib.test_fv_f32_edge.restype = ctypes.c_int
            lib.test_fv_mm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
            lib.test_fv_mm.restype = ctypes.c_int
            lib.test_fv_mv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
            lib.test_fv_mv.restype = ctypes.c_int
            lib.test_fv_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
            lib.test_fv_bf16.restype = ctypes.c_int
            lib.test_fv_conv.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint64]
            lib.test_fv_conv.restype = ctypes.c_int
            lib.test_fv_dist2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
            lib.test_fv_dist2.restype = ctypes.c_int
            lib.test_rbf_boundary.restype = ctypes.c_int

            # OS CSPRNG active and produces distinct fresh values
            val = ctypes.c_uint64(0)
            src = ctypes.c_char_p(None)
            assert lib.test_os_csprng(ctypes.byref(val), ctypes.byref(src)) == 0
            assert src.value in valid_sources, src.value

            # Resetting stats/nonce MUST NOT make xl_fv_csprng_u64() repeat!
            samples = set()
            for _ in range(32):
                lib.test_reset_stats()
                samples.add(lib.test_csprng_u64())
            assert len(samples) == 32
            assert any(s.bit_count() >= 16 and s.bit_count() <= 48 for s in samples)

            # NaN and negative rel_tol must fail closed (never silent pass)
            a2 = (ctypes.c_float * 4)(1.0, 0.0, 0.0, 1.0)
            b2 = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
            c2 = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
            assert lib.test_fv_f32_edge(c2, a2, b2, 1e-5) == 1
            assert lib.test_fv_f32_edge(c2, a2, b2, float("nan")) == 0
            assert lib.test_fv_f32_edge(c2, a2, b2, -1.0) == 0

            # Huge opposite-signed finite float mismatch (FLT_MAX vs -FLT_MAX) must fail cleanly
            ah = (ctypes.c_float * 4)(3.0e38, 0.0, 0.0, 3.0e38)
            bh = (ctypes.c_float * 4)(1.0, 0.0, 0.0, 1.0)
            ch = (ctypes.c_float * 4)(-3.0e38, 0.0, 0.0, -3.0e38)
            assert lib.test_fv_f32_edge(ch, ah, bh, 1e-4) == 0

            # All 5 M61 verifiers: seed == 0 (CSPRNG) and seed != 0 (deterministic) pass valid / reject tamper
            ai = (ctypes.c_int64 * 4)(2, -3, 1, 5)
            bi = (ctypes.c_int64 * 4)(4, 1, -2, 3)
            ci = (ctypes.c_int64 * 4)(14, -7, -6, 16)
            for seed in (0, 0xCAFEBABE12345678):
                assert lib.test_fv_mm(ci, ai, bi, 2, 2, 2, seed) == 1
                ci[3] ^= 1
                assert lib.test_fv_mm(ci, ai, bi, 2, 2, 2, seed) == 0
                ci[3] ^= 1

            xv = (ctypes.c_int64 * 2)(3, -4)
            yv = (ctypes.c_int64 * 2)(18, -17)
            for seed in (0, 0x123456789ABCDEF0):
                assert lib.test_fv_mv(yv, ai, xv, 2, 2, seed) == 1
                yv[0] += 1
                assert lib.test_fv_mv(yv, ai, xv, 2, 2, seed) == 0
                yv[0] -= 1

            wb = (ctypes.c_uint16 * 4)(0x3F80, 0x4000, 0x4040, 0xBF80)  # [[1, 2], [3, -1]]
            xb = (ctypes.c_uint16 * 2)(0x4000, 0x3F00)                  # [2, 0.5]
            yb = (ctypes.c_uint64 * 2)(3, (1 << 61) - 1 - 5)            # Wait: 3*2 + (-1)*0.5 = 5.5
            m61 = (1 << 61) - 1
            inv2 = (m61 + 1) // 2
            yb[1] = (6 - inv2) % m61
            for seed in (0, 42):
                assert lib.test_fv_bf16(wb, xb, yb, 2, 2, seed) == 1
                yb[0] ^= 1
                assert lib.test_fv_bf16(wb, xb, yb, 2, 2, seed) == 0
                yb[0] ^= 1

            cx = (ctypes.c_int64 * 5)(1, -2, 3, 4, -5)
            cw = (ctypes.c_int64 * 3)(2, -1, 3)
            cy = (ctypes.c_int64 * 3)(13, 5, -13)
            for seed in (0, 99):
                assert lib.test_fv_conv(cx, 5, cw, 3, cy, seed) == 1
                cy[2] += 1
                assert lib.test_fv_conv(cx, 5, cw, 3, cy, seed) == 0
                cy[2] -= 1

            q = (ctypes.c_int64 * 4)(1, -3, 4, 2)
            k = (ctypes.c_int64 * 4)(-1, 2, 0, 5)
            d = (ctypes.c_int64 * 4)(29, 65, 25, 25)
            for seed in (0, 777):
                assert lib.test_fv_dist2(q, k, d, 2, 2, 2, seed) == 1
                d[1] -= 1
                assert lib.test_fv_dist2(q, k, d, 2, 2, 2, seed) == 0
                d[1] += 1

            # Valuation RBF exact boundary rounding slack
            assert lib.test_rbf_boundary() == 1


def test_macro_hygiene_and_standards_gcc_and_clang():
    src = '#include "xl_runtime.h"\nint main(void) { uint64_t x = xl_fv_csprng_u64(); return x == 0xdeadbeefULL ? 1 : 0; }\n'
    macro_flags = ["-DA=1", "-DB=1", "-DC=1", "-DD=1", "-DK=1", "-DQ=1", "-DU=1", "-DW=1"]
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "hyg.c"
        cp.write_text(src, encoding="utf-8")
        for cc in _compilers():
            for std in ("-std=c11", "-std=c99"):
                # Clang 18's own <avx512fp16intrin.h> (pulled by <immintrin.h>) uses parameter names A/B.
                hyg = macro_flags if cc == "gcc" else ["-DC=1", "-DD=1", "-DK=1", "-DQ=1", "-DU=1", "-DW=1"]
                for extra in ([], hyg, ["-ffast-math"]):
                    cmd = [cc, std, "-O2", "-Wall", "-Wextra", "-Werror"]
                    if cc == "clang" and "-ffast-math" in extra:
                        cmd.append("-Wno-nan-infinity-disabled")
                    cmd += [*extra, f"-I{ROOT / 'runtime'}", str(cp), "-lm", "-o", f"{td}/h"]
                    r = subprocess.run(cmd, capture_output=True, text=True)
                    assert r.returncode == 0, f"{cc} {std} {extra}:\n{r.stderr}"


def test_fp_contract_off_guards_and_kulisch_codegen():
    src = """
    @kulisch
    @export fn kdot(a: f64[n], b: f64[n], n: usize) -> f64 {
        let s: f64 = 0.0
        for i in 0..n { s += a[i] * b[i] }
        return s
    }
    """
    c_code, _ = xlc.compile_source(src)
    assert "#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\n#endif" in c_code
    assert "defined(__clang__) || defined(__GNUC__)" not in c_code

    rt_text = (ROOT / "runtime" / "xl_runtime.h").read_text(encoding="utf-8")
    assert "#pragma STDC FP_CONTRACT OFF" in rt_text
    assert "defined(__clang__) || defined(__GNUC__)" not in rt_text
    assert "xl_fv_csprng_u64()" in rt_text

    # emit_cert_c emits Clang-only FP_CONTRACT OFF on non-CUDA, omits on CUDA
    payload = {
        "schema": "kernelforge.bernstein_cert/1.0",
        "name": "sig",
        "domain": [-1.0, 1.0],
        "degree": 1,
        "poly_f64": [0.5, 0.25],
        "sup_bound": 0.1,
    }
    import hashlib
    payload["sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cert_c = certs.emit_cert_c([payload], cuda=False)
    cert_cu = certs.emit_cert_c([payload], cuda=True)
    assert "#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\n#endif" in cert_c
    assert "#pragma STDC FP_CONTRACT OFF" not in cert_cu

    cert_wrap = (
        '#include "xl_runtime.h"\n'
        + cert_c
        + "\nXL_EXPORT float test_sig32(float x) { return xl_cert_eval_sig_f32(x); }\n"
    )
    with tempfile.TemporaryDirectory() as td:
        for cc in _compilers():
            _build_so(cc, c_code, Path(td), f"kul_{cc}")
            lib = _build_so(cc, cert_wrap, Path(td), f"cert_{cc}")
            lib.test_sig32.argtypes = [ctypes.c_float]
            lib.test_sig32.restype = ctypes.c_float
            assert math.isclose(lib.test_sig32(0.5), 0.625, rel_tol=1e-6)


def test_wasm_zero_imports_and_native_wasm_c_csprng():
    src = """
    @export fn fv_mm(mc: i64[2][2], ma: i64[2][2], mb: i64[2][2], seed: u64) -> i32 {
        return freivalds_matmul_m61(mc, ma, mb, 2, 2, 2, seed)
    }
    @export fn fv_mv(y: i64[2], ma: i64[2][2], x: i64[2], seed: u64) -> i32 {
        return freivalds_matvec_m61(y, ma, x, 2, 2, seed)
    }
    @export fn fv_bf(mw: u16[2][2], x: u16[2], y: u64[2], seed: u64) -> i32 {
        return freivalds_bf16_matvec_m61(mw, x, y, 2, 2, seed)
    }
    @export fn fv_c1(x: i64[5], w: i64[3], y: i64[3], seed: u64) -> i32 {
        return freivalds_conv1d_m61(x, 5, w, 3, y, seed)
    }
    @export fn fv_d2(mq: i64[2][2], mk: i64[2][2], md: i64[2][2], seed: u64) -> i32 {
        return freivalds_dist2_m61(mq, mk, md, 2, 2, 2, seed)
    }
    @verify_freivalds
    @export fn gemm_f32(c: f32[2][2], a: f32[2][2], b: f32[2][2]) -> void {
        for i in 0..2 {
            for j in 0..2 {
                let s: f32 = 0.0
                for k in 0..2 { s += a[i, k] * b[k, j] }
                c[i, j] = s
            }
        }
    }
    """
    wasm_c, _ = xlc.compile_wasm_source(src)
    assert "xl_w_fv_csprng_u64()" in wasm_c
    assert "#if !defined(__wasm__)" in wasm_c
    assert "(++_xl_w_fv_nonce)" not in wasm_c
    assert wasm_c.count("xl_w_fv_csprng_u64()") >= 12

    # Native compilation of WASM-target C (macro-hygiene + strict C11 + OS CSPRNG)
    with tempfile.TemporaryDirectory() as td:
        host_extra = wasm_c + """
        int xl_host_test_w_csprng(uint64_t *out_a, uint64_t *out_b, const char **src) {
            if (xl_w_fv_os_csprng_u64(out_a, src) != 0) return -1;
            if (xl_w_fv_os_csprng_u64(out_b, 0) != 0) return -1;
            return 0;
        }
        """
        for cc in _compilers():
            cp = Path(td) / f"wc_{cc}.c"
            sp = Path(td) / f"wc_{cc}.so"
            cp.write_text(host_extra, encoding="utf-8")
            r = subprocess.run(
                [cc, "-std=c11", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                 "-Wno-attributes", "-Wno-unused-function",
                 "-DA=1", "-DB=1", "-DC=1", "-DD=1", "-DK=1", "-DQ=1", "-DU=1", "-DW=1",
                 str(cp), "-o", str(sp)],
                capture_output=True, text=True,
            )
            assert r.returncode == 0, f"{cc}:\n{r.stderr}"
            lib = ctypes.CDLL(str(sp))
            lib.xl_host_test_w_csprng.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_char_p)]
            lib.xl_host_test_w_csprng.restype = ctypes.c_int
            a, b, s = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_char_p(None)
            assert lib.xl_host_test_w_csprng(ctypes.byref(a), ctypes.byref(b), ctypes.byref(s)) == 0
            assert a.value != b.value
            assert s.value in (b"linux_getrandom", b"posix_dev_urandom", b"bsd_arc4random_buf", b"windows_BCryptGenRandom")

        ok_w, _ = xlc.has_wasm_toolchain()
        if ok_w:
            wp = Path(td) / "fv_all.wasm"
            info = xlc.compile_wasm_binary(src, str(wp))
            assert info["imports"] == 0
            v = wasm.verify_wasm_zero_imports(wp.read_bytes(), error_cls=xlc.XLError)
            assert v["imports"] == 0


def test_freivalds_bf16_receipt_v1_builder_and_validator():
    rec = certs.build_freivalds_bf16_receipt(
        [256, 512],
        trials_passed=2,
        verify_ms=2.4329,
        y_head_m61=[1, 2, 3, 4],
        commitment_sha256="a" * 64,
        sha256_self_test="PASS",
    )
    assert rec["schema"] == "xeno.freivalds.bf16.receipt.v1"
    assert rec["field_prime"] == "2^61 - 1 (2305843009213693951)"
    assert rec["soundness_error_bound"] == "<= 2^-122 (1.88e-37)"
    assert rec["csprng_source"] == "python_os_urandom"
    assert rec["challenge_protocol"] == "post_commitment_os_csprng"
    assert len(rec["challenge_seeds"]) == 2
    assert set(certs.FREIVALDS_BF16_REQUIRED_FIELDS).issubset(rec.keys())

    # Double-validation is idempotent and fresh default seeds differ across calls
    rec2 = certs.validate_freivalds_bf16_receipt(rec)
    assert rec2 == rec
    rec3 = certs.build_freivalds_bf16_receipt([256, 512], trials_passed=2, verify_ms=0.5)
    assert rec3["challenge_seeds"] != rec["challenge_seeds"]

    # High trials_passed must not underflow to "(0.00e+00)"
    rec_hi = certs.build_freivalds_bf16_receipt([8, 8], trials_passed=20, verify_ms=0.1)
    assert rec_hi["soundness_error_bound"] == "<= 2^-1220"

    # Cross-check verbatim compatibility with bahira/superspear scripts/eval-gb10-receipt.py when updated >= 1fc9fed
    gb10_script = Path("/home/antigravity/bahira/superspear/scripts/eval-gb10-receipt.py")
    if gb10_script.is_file():
        spec = importlib.util.spec_from_file_location("eval_gb10_receipt", gb10_script)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "_validate_freivalds"):
            ok_fr, msg_fr = mod._validate_freivalds(rec)
            assert ok_fr is True, msg_fr
            assert tuple(mod.REQUIRED_FREIVALDS) == certs.FREIVALDS_BF16_REQUIRED_FIELDS

    # Negative validation cases
    for bad_key in certs.FREIVALDS_BF16_REQUIRED_FIELDS:
        bad = dict(rec)
        del bad[bad_key]
        with pytest.raises(ValueError):
            certs.validate_freivalds_bf16_receipt(bad)

    bad_cases = [
        {**rec, "schema": "other.v1"},
        {**rec, "field_prime": "17"},
        {**rec, "matrix_shape": [0, 512]},
        {**rec, "matrix_shape": [256]},
        {**rec, "matrix_shape": [True, 512]},
        {**rec, "trials_passed": 1},
        {**rec, "trials_passed": True},
        {**rec, "challenge_seeds": ["0x1234"]},
        {**rec, "challenge_seeds": ["not_hex", "0x1"]},
        {**rec, "challenge_seeds": [True, 2]},
        {**rec, "soundness_error_bound": ""},
        {**rec, "verify_ms": -0.1},
        {**rec, "verify_ms": math.nan},
        {**rec, "verify_ms": math.inf},
        {**rec, "verify_ms": False},
        {**rec, "commitment_sha256": "xyz"},
        {**rec, "y_head_m61": [certs.MERSENNE61_PRIME]},
        {**rec, "y_head_m61": [-1]},
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            certs.validate_freivalds_bf16_receipt(bad)
