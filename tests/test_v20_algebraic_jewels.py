"""XL v2.0 Algebraic Jewels tests: M61 field, Freivalds M61 & >512 fallback, Kulisch92/32, Welford-Bucket, Valuation RBF, Hist-LSE."""
from __future__ import annotations

import ctypes
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402

M61 = (1 << 61) - 1


def _compile_so(c_code: str, tmp: Path, name: str) -> ctypes.CDLL:
    cc = shutil.which("gcc") or shutil.which("clang")
    assert cc is not None
    cp = tmp / f"{name}.c"
    sp = tmp / f"{name}.so"
    cp.write_text(c_code, encoding="utf-8")
    r = subprocess.run(
        [cc, "-std=c11", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'runtime'}", str(cp), "-lm", "-o", str(sp)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    return ctypes.CDLL(str(sp))


def test_m61_field_ops_c99_and_wasm():
    src = """
    @export fn m_add(a: u64, b: u64) -> u64 { return add_m61(a, b) }
    @export fn m_sub(a: u64, b: u64) -> u64 { return sub_m61(a, b) }
    @export fn m_mul(a: u64, b: u64) -> u64 { return mul_m61(a, b) }
    """
    c_code, _ = xlc.compile_source(src)
    cases = [
        (0, 0),
        (M61 - 1, 1),
        (M61 - 1, M61 - 1),
        (M61 - 2, M61 - 3),
        (0x123456789ABCDEF, 0x1FEDCBA987654321),
    ]
    with tempfile.TemporaryDirectory() as td:
        lib = _compile_so(c_code, Path(td), "m61")
        for fn in (lib.xl_m_add, lib.xl_m_sub, lib.xl_m_mul):
            fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
            fn.restype = ctypes.c_uint64
        for a, b in cases:
            assert lib.xl_m_add(a, b) == (a + b) % M61
            assert lib.xl_m_sub(a, b) == (a - b) % M61
            assert lib.xl_m_mul(a, b) == (a * b) % M61

        ok_w, _ = xlc.has_wasm_toolchain()
        if ok_w and shutil.which("node"):
            wp = Path(td) / "m61.wasm"
            info = xlc.compile_wasm_binary(src, str(wp))
            assert info["imports"] == 0
            js = (
                "import fs from 'node:fs';\n"
                f"const bytes = fs.readFileSync({str(wp)!r});\n"
                "const { instance } = await WebAssembly.instantiate(bytes, {});\n"
                "const ex = instance.exports;\n"
                f"const a = {M61 - 2}n, b = {M61 - 3}n;\n"
                "console.log(ex.xl_m_add(a,b).toString(), ex.xl_m_sub(a,b).toString(), ex.xl_m_mul(a,b).toString());\n"
            )
            nr = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True)
            assert nr.returncode == 0, nr.stderr
            got = [int(x) for x in nr.stdout.strip().split()]
            assert got == [((M61 - 2) + (M61 - 3)) % M61, 1, ((M61 - 2) * (M61 - 3)) % M61]


def test_freivalds_m61_100_forgeries_and_gt512_fallback():
    src = """
    @export
    fn fv_mm(C: i64[m][n], A: i64[m][k], B: i64[k][n], m: usize, k: usize, n: usize, seed: u64) -> i32 {
        return freivalds_matmul_m61(C, A, B, m, k, n, seed)
    }
    @export
    fn fv_mv(y: i64[m], A: i64[m][n], x: i64[n], m: usize, n: usize, seed: u64) -> i32 {
        return freivalds_matvec_m61(y, A, x, m, n, seed)
    }
    @verify_freivalds
    @export
    fn gemm_i64_checked(C: i64[8][8], A: i64[8][8], B: i64[8][8]) -> void {
        for i in 0..8 {
            for j in 0..8 {
                let s: i64 = 0
                for k in 0..8 { s += A[i, k] * B[k, j] }
                C[i, j] = s
            }
        }
    }
    """
    c_code, _ = xlc.compile_source(src)
    assert "xl_freivalds_matmul_m61" in c_code
    with tempfile.TemporaryDirectory() as td:
        # Also test xl_freivalds_verify_f32 for N=600 > 512 via small C wrapper
        extra = c_code + """
        int xl_test_fv_f32_600(const float *C, const float *A, const float *B) {
            return xl_freivalds_verify_f32(C, A, B, 2, 600, 600, 2, 1e-4f);
        }
        """
        lib = _compile_so(extra, Path(td), "fv")
        lib.xl_fv_mm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
        lib.xl_fv_mm.restype = ctypes.c_int32
        lib.xl_fv_mv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
        lib.xl_fv_mv.restype = ctypes.c_int32

        rng = random.Random(123)
        m, k, n = 8, 7, 6
        A = [rng.randint(-1000, 1000) for _ in range(m * k)]
        B = [rng.randint(-1000, 1000) for _ in range(k * n)]
        C = [sum(A[i * k + t] * B[t * n + j] for t in range(k)) for i in range(m) for j in range(n)]
        cA = (ctypes.c_int64 * len(A))(*A)
        cB = (ctypes.c_int64 * len(B))(*B)
        cC = (ctypes.c_int64 * len(C))(*C)
        assert lib.xl_fv_mm(cC, cA, cB, m, k, n, 0) == 1

        # 100/100 single-bit forgeries must be caught
        caught = 0
        for t in range(100):
            idx = t % len(C)
            bit = 1 << (t % 40)
            cC[idx] ^= bit
            if lib.xl_fv_mm(cC, cA, cB, m, k, n, 0) == 0:
                caught += 1
            cC[idx] ^= bit
        assert caught == 100

        # Matvec check
        x = [rng.randint(-50, 50) for _ in range(k)]
        y = [sum(A[i * k + j] * x[j] for j in range(k)) for i in range(m)]
        cx = (ctypes.c_int64 * k)(*x)
        cy = (ctypes.c_int64 * m)(*y)
        assert lib.xl_fv_mv(cy, cA, cx, m, k, 0) == 1
        cy[0] += 1
        assert lib.xl_fv_mv(cy, cA, cx, m, k, 0) == 0

        # N = 600 > 512 malloc fallback for BOTH m61 and f32 (2x600 * 600x600 -> rank-1 test: B=0, C=0)
        A6 = (ctypes.c_int64 * (2 * 600))(*([1] * 1200))
        B6 = (ctypes.c_int64 * (600 * 600))()
        C6 = (ctypes.c_int64 * (2 * 600))()
        assert lib.xl_fv_mm(C6, A6, B6, 2, 600, 600, 0) == 1
        C6[599] = 1
        assert lib.xl_fv_mm(C6, A6, B6, 2, 600, 600, 0) == 0

        Af = (ctypes.c_float * (2 * 600))(*([1.0] * 1200))
        Bf = (ctypes.c_float * (600 * 600))()
        Cf = (ctypes.c_float * (2 * 600))()
        lib.xl_test_fv_f32_600.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.xl_test_fv_f32_600.restype = ctypes.c_int
        assert lib.xl_test_fv_f32_600(Cf, Af, Bf) == 1
        Cf[599] = 1.0
        assert lib.xl_test_fv_f32_600(Cf, Af, Bf) == 0


def test_kulisch92_kulisch32_welford_rbf_and_hist_lse():
    src = """
    @export fn k92(a: f64[n], b: f64[n], n: usize) -> f64 { return kulisch92_dot_f64(a, b, n) }
    @export fn k32(a: f32[n], b: f32[n], n: usize) -> f32 { return kulisch32_dot_f32(a, b, n) }
    @export fn w_mean(x: f32[n], n: usize) -> f64 { return welford_mean_f32(x, n) }
    @export fn w_var(x: f32[n], n: usize) -> f64 { return welford_var_f32(x, n) }
    @export fn rbf_cut(tau: f32) -> u32 { return valuation_rbf_ucut(tau) }
    @export fn rbf_keep(x: f32, u: u32) -> i32 { return valuation_rbf_keep_f32(x, u) }
    @export fn h_lse(codes: u8[n], n: usize, lut: f32[256], beta: f64) -> f64 {
        return hist_logsumexp_u8(codes, n, lut, beta)
    }
    """
    c_code, _ = xlc.compile_source(src)
    with tempfile.TemporaryDirectory() as td:
        lib = _compile_so(c_code, Path(td), "jewels")
        lib.xl_k92.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.xl_k92.restype = ctypes.c_double
        lib.xl_k32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.xl_k32.restype = ctypes.c_float
        lib.xl_w_mean.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.xl_w_mean.restype = ctypes.c_double
        lib.xl_w_var.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.xl_w_var.restype = ctypes.c_double
        lib.xl_rbf_cut.argtypes = [ctypes.c_float]
        lib.xl_rbf_cut.restype = ctypes.c_uint32
        lib.xl_rbf_keep.argtypes = [ctypes.c_float, ctypes.c_uint32]
        lib.xl_rbf_keep.restype = ctypes.c_int32
        lib.xl_h_lse.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_double]
        lib.xl_h_lse.restype = ctypes.c_double

        # Kulisch-92: [1e308, pi, -1e308] == pi exactly (0 ULP)
        a92 = (ctypes.c_double * 3)(1e308, math.pi, -1e308)
        b92 = (ctypes.c_double * 3)(1.0, 1.0, 1.0)
        assert lib.xl_k92(a92, b92, 3) == math.pi

        # Kulisch-32: [1e20, 1.0, -1e20] == 1.0 exactly
        a32 = (ctypes.c_float * 3)(1e20, 1.0, -1e20)
        b32 = (ctypes.c_float * 3)(1.0, 1.0, 1.0)
        assert lib.xl_k32(a32, b32, 3) == 1.0

        # Zero-malloc Welford-Bucket on 1e7 +- 1
        wx = (ctypes.c_float * 1024)(*([1e7 + 1.0, 1e7 - 1.0] * 512))
        assert lib.xl_w_mean(wx, 1024) == 1e7
        assert lib.xl_w_var(wx, 1024) == 1.0

        # 0-mul Valuation RBF: 0 false negatives over 10,000 samples & prunes far tail
        tau = 1e-4
        u_cut = lib.xl_rbf_cut(tau)
        rng = random.Random(7)
        false_neg = 0
        pruned = 0
        for _ in range(10000):
            x = rng.uniform(-8.0, 8.0)
            kept = lib.xl_rbf_keep(x, u_cut)
            val = math.exp(-(x * x))
            if val >= tau and not kept:
                false_neg += 1
            if not kept:
                pruned += 1
        assert false_neg == 0
        assert pruned > 5000

        # Histogram Log-Sum-Exp C99
        lut_py = [rng.uniform(-4.0, 4.0) for _ in range(256)]
        # Match exact f32 values stored in LUT
        lut = (ctypes.c_float * 256)(*lut_py)
        codes_py = [rng.randrange(256) for _ in range(2048)]
        codes = (ctypes.c_uint8 * 2048)(*codes_py)
        beta = 1.7
        vals = [beta * float(lut[c]) for c in codes_py]
        mx = max(vals)
        ref = mx + math.log(sum(math.exp(v - mx) for v in vals))
        got = lib.xl_h_lse(codes, 2048, lut, beta)
        assert abs(got - ref) < 1e-11, (got, ref)

        # Also test valuation RBF + hist_logsumexp_u8 in freestanding WASM32 via node
        w_src = """
        @export fn rbf_cut(tau: f32) -> u32 { return valuation_rbf_ucut(tau) }
        @export fn rbf_keep(x: f32, u: u32) -> i32 { return valuation_rbf_keep_f32(x, u) }
        @export fn h_lse(codes: u8[n], n: usize, lut: f32[256], beta: f64) -> f64 {
            return hist_logsumexp_u8(codes, n, lut, beta)
        }
        """
        ok_w, _ = xlc.has_wasm_toolchain()
        if ok_w and shutil.which("node"):
            wp = Path(td) / "j.wasm"
            info = xlc.compile_wasm_binary(w_src, str(wp))
            assert info["imports"] == 0
            js = (
                "import fs from 'node:fs';\n"
                f"const bytes = fs.readFileSync({str(wp)!r});\n"
                "const { instance } = await WebAssembly.instantiate(bytes, {});\n"
                "const ex = instance.exports;\n"
                "const uc = ex.xl_rbf_cut(1e-4);\n"
                "const mem = ex.memory;\n"
                "const codesPtr = 1024, lutPtr = 2048;\n"
                "new Uint8Array(mem.buffer, codesPtr, 4).set([0, 1, 2, 0]);\n"
                "const lut = new Float32Array(mem.buffer, lutPtr, 256);\n"
                "lut.set([0.0, 1.0, 2.0]);\n"
                "const l0 = ex.xl_h_lse(codesPtr, 0, lutPtr, 1.0);\n"
                "lut[1] = NaN;\n"
                "const ln = ex.xl_h_lse(codesPtr, 4, lutPtr, 1.0);\n"
                "lut[1] = Infinity;\n"
                "const lp = ex.xl_h_lse(codesPtr, 4, lutPtr, 1.0);\n"
                "lut[0] = -Infinity; lut[1] = -Infinity; lut[2] = -Infinity;\n"
                "const lm = ex.xl_h_lse(codesPtr, 4, lutPtr, 1.0);\n"
                "lut[0] = 0.0; lut[1] = 1.0; lut[2] = 2.0;\n"
                "const lv = ex.xl_h_lse(codesPtr, 4, lutPtr, 1.0);\n"
                "const ref = Math.log(2 + Math.exp(1) + Math.exp(2));\n"
                "console.log(ex.xl_rbf_keep(0.5, uc), ex.xl_rbf_keep(6.0, uc), "
                "l0 === -Infinity, Number.isNaN(ln), lp === Infinity, lm === -Infinity, "
                "Math.abs(lv - ref) < 1e-11);\n"
            )
            nr = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True)
            assert nr.returncode == 0, nr.stderr
            assert nr.stdout.strip() == "1 0 true true true true true", nr.stdout.strip()
            # Check generated WASM preamble directly for NULL pointer & special-value guards
            from xlc_core.codegen_c import WASM_PREAMBLE
            w_test = Path(td) / "test_wasm_hlse_null.c"
            w_exe = Path(td) / "test_wasm_hlse_null"
            w_test.write_text(
                "#include <stddef.h>\n#include <stdint.h>\n#include <assert.h>\n#include <math.h>\n"
                + "\n".join(WASM_PREAMBLE)
                + "\nint main(void) { float lut[256] = {0}; uint8_t c[4] = {0}; "
                "assert(isinf(xl_hist_logsumexp_u8(NULL, 4, lut, 1.0)) && xl_hist_logsumexp_u8(NULL, 4, lut, 1.0) < 0); "
                "assert(isinf(xl_hist_logsumexp_u8(c, 4, NULL, 1.0)) && xl_hist_logsumexp_u8(c, 4, NULL, 1.0) < 0); "
                "assert(isinf(xl_hist_logsumexp_u8(c, 0, lut, 1.0)) && xl_hist_logsumexp_u8(c, 0, lut, 1.0) < 0); "
                "lut[0] = NAN; assert(isnan(xl_hist_logsumexp_u8(c, 4, lut, 1.0))); "
                "lut[0] = INFINITY; assert(isinf(xl_hist_logsumexp_u8(c, 4, lut, 1.0)) && xl_hist_logsumexp_u8(c, 4, lut, 1.0) > 0); "
                "lut[0] = -INFINITY; assert(isinf(xl_hist_logsumexp_u8(c, 4, lut, 1.0)) && xl_hist_logsumexp_u8(c, 4, lut, 1.0) < 0); "
                "return 0; }\n",
                encoding="utf-8",
            )
            cr = subprocess.run(["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Wno-unused-function", "-Werror", str(w_test), "-o", str(w_exe), "-lm"], capture_output=True, text=True)
            assert cr.returncode == 0, cr.stderr
            rr = subprocess.run([str(w_exe)], capture_output=True, text=True)
            assert rr.returncode == 0, rr.stderr
