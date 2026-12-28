"""XL v2.2 SIMD codegen & performance tests (items 1-4).

Covers:
  1. Vectorized fast-math transcendentals (exp_fast/tanh_fast/sigmoid_fast/silu_fast/gelu_fast/swiglu_fast)
     + fused store-and-sum + aliasing hazard rejection + Clang/GCC -Wall -Wextra -Werror hygiene.
  2. Compound stores (-= with fnmadd, *=, /=), non-zero loop starts, single-var argmax (ties + NaN),
     min/max/fmin/fmax reductions (including dual min+max), loop-invariant Index broadcast + alias guard,
     in-register horizontal reductions (no stack spill), clamped i8 wraparound elision (preserving i8(300)==44).
  3. Full f64 SIMD + f32->f64 widening + f64->f32 narrowing, i8 widening loads, u32 load + >> + bit-exact
     u32->f32 cast (incl. 0xFFFFFFFFu), i8*i8 madd_epi16 dot (incl. -mavx512f without -mavx512bw),
     bit-exact RNE bf16 pack (incl. +-0, +-inf, sNaN/qNaN, ties-to-even, FLT_MAX overflow, subnormals).
  4. TOP_10 #1 aligned SIMD loads for @align(64)/@soa(align=64) (and unaligned fallback for unaligned offsets),
     TOP_10 #2 multi-accumulator FMA + in-register hadd in @parallel_det, xl_freivalds_verify_f32,
     and AVX-512/AVX2 xl_box_dot_ub / xl_box_abs_lb.
  5. bench/kernels.xl explicit SIMD coverage gate (>= 66/79 direct, >= 69/79 direct+transitive).
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402
from xlc_core.codegen_c import generate_with_facts  # noqa: E402
from xlc_core.lexer import lex  # noqa: E402
from xlc_core.parser import Parser  # noqa: E402
from xlc_core.wasm import has_wasm_toolchain  # noqa: E402

GCC = shutil.which("gcc")
CLANG = shutil.which("clang")
NODE = shutil.which("node")
RT_INC = str(ROOT / "runtime")


def _cpu_flags() -> set[str]:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


CPU_FLAGS = _cpu_flags()


def _native_isa_configs() -> list[tuple[str, list[str]]]:
    cfgs: list[tuple[str, list[str]]] = [
        ("scalar", ["-std=c11", "-O2", "-mno-avx2", "-mno-avx512f"]),
    ]
    if "avx2" in CPU_FLAGS and "fma" in CPU_FLAGS:
        cfgs.append(("avx2_fma", ["-std=c11", "-O3", "-mavx2", "-mfma"]))
        cfgs.append(("avx2_fast", ["-std=c11", "-O3", "-mavx2", "-mfma", "-ffast-math"]))
    if "avx512f" in CPU_FLAGS:
        cfgs.append(("avx512f", ["-std=c11", "-O3", "-mavx512f"]))
        if "fma" in CPU_FLAGS:
            cfgs.append(("avx512f_fma", ["-std=c11", "-O3", "-mavx512f", "-mfma"]))
        if "avx512bw" in CPU_FLAGS:
            cfgs.append(("avx512bw", ["-std=c11", "-O3", "-mavx512f", "-mavx512bw", "-mfma"]))
    return cfgs


def _compile_so(c_code: str, flags: list[str], td: Path, tag: str, compiler: str = "gcc") -> ctypes.CDLL:
    cp = td / f"{tag}.c"
    sp = td / f"{tag}.so"
    cp.write_text(c_code, encoding="utf-8")
    r = subprocess.run(
        [compiler, *flags, "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
         f"-I{RT_INC}", str(cp), "-lm", "-o", str(sp)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"{compiler} {flags} failed:\n{r.stderr}"
    return ctypes.CDLL(str(sp))


# ---------------------------------------------------------------------------
# Item 1: Vectorized fast-math transcendentals + fused store-and-sum
# ---------------------------------------------------------------------------

def test_v22_fast_math_transcendentals_all_isas_and_wasm(tmp_path: Path):
    if not GCC:
        pytest.skip("gcc unavailable")
    src = """
    @export fn v_exp(out: f32[n], x: f32[n], n: usize) -> void {
        for i in 0..n { out[i] = exp_fast(x[i]) }
    }
    @export fn v_tanh(out: f32[n], x: f32[n], n: usize) -> void {
        for i in 0..n { out[i] = tanh_fast(x[i]) }
    }
    @export fn v_sigmoid(out: f32[n], x: f32[n], n: usize) -> void {
        for i in 0..n { out[i] = sigmoid_fast(x[i]) }
    }
    @export fn v_silu(out: f32[n], x: f32[n], n: usize) -> void {
        for i in 0..n { out[i] = silu_fast(x[i]) }
    }
    @export fn v_gelu(out: f32[n], x: f32[n], n: usize) -> void {
        for i in 0..n { out[i] = gelu_fast(x[i]) }
    }
    @export fn v_swiglu(out: f32[n], g: f32[n], u: f32[n], n: usize) -> void {
        for i in 0..n { out[i] = swiglu_fast(g[i], u[i]) }
    }
    @export fn v_softmax_fused(out: f32[n], x: f32[n], n: usize) -> f32 {
        let m: f32 = x[0]
        for i in 1..n { if x[i] > m { m = x[i] } }
        let s: f32 = 0.0
        for i in 0..n {
            let e: f32 = exp_fast(x[i] - m)
            out[i] = e
            s += e
        }
        for i in 0..n { out[i] /= s }
        return s
    }
    @export fn v_inplace_exp_sum(buf: f32[n], n: usize) -> f32 {
        let s: f32 = 0.0
        for i in 0..n {
            buf[i] = exp_fast(buf[i])
            s += buf[i]
        }
        return s
    }
    """
    code, _ = xlc.compile_source(src)
    for tok in (
        "xl_vexp_fast_512(", "xl_vexp_fast_256(", "xl_vexp_fast_neon(", "xl_vexp_fast_wasm128(",
        "xl_vtanh_fast_512(", "xl_vsigmoid_fast_256(", "xl_vsilu_fast_512(", "xl_vgelu_fast_256(",
    ):
        assert tok in code, f"missing {tok}"

    # Verify Clang -Wall -Wextra -Werror never triggers -Wunused-function
    if CLANG and "avx512f" in CPU_FLAGS:
        _compile_so(code, ["-std=c11", "-O3", "-mavx512f"], tmp_path, "clang_fm", compiler="clang")

    # Build test input covering [-90, 90], +-0, +-inf, subnormals, NaN, and non-multiple-of-16 tail
    grid = np.linspace(-90.0, 90.0, 361, dtype=np.float32)
    specials = np.array([
        0.0, -0.0, np.inf, -np.inf, 1e-40, -1e-40, 1e-38, -1e-38,
        -87.0, -87.5, -88.0, 88.0, 88.5, 15.0, -15.0, 15.5, -15.5,
        np.nan,
    ], dtype=np.float32)
    xs = np.concatenate([grid, specials]).astype(np.float32)
    us = np.linspace(-2.5, 2.5, len(xs), dtype=np.float32)
    n = len(xs)
    assert n % 16 != 0  # exercise scalar tail too

    def run_native(lib: ctypes.CDLL, skip_nan_inf: bool = False) -> dict[str, np.ndarray]:
        vp = ctypes.c_void_p
        sz = ctypes.c_size_t
        res: dict[str, np.ndarray] = {}
        for fn in ("v_exp", "v_tanh", "v_sigmoid", "v_silu", "v_gelu"):
            f = getattr(lib, f"xl_{fn}")
            f.argtypes = [vp, vp, sz]
            out = np.zeros(n, dtype=np.float32)
            f(out.ctypes.data, xs.ctypes.data, n)
            res[fn] = out
        f_sw = lib.xl_v_swiglu
        f_sw.argtypes = [vp, vp, vp, sz]
        out_sw = np.zeros(n, dtype=np.float32)
        f_sw(out_sw.ctypes.data, xs.ctypes.data, us.ctypes.data, n)
        res["v_swiglu"] = out_sw

        sm_in = np.linspace(-8.0, 8.0, 137, dtype=np.float32)
        sm_out = np.zeros(len(sm_in), dtype=np.float32)
        lib.xl_v_softmax_fused.argtypes = [vp, vp, sz]
        lib.xl_v_softmax_fused.restype = ctypes.c_float
        sm_s = float(lib.xl_v_softmax_fused(sm_out.ctypes.data, sm_in.ctypes.data, len(sm_in)))
        res["sm_out"] = sm_out
        res["sm_s"] = np.array([sm_s], dtype=np.float32)

        ip_buf = np.linspace(-4.0, 4.0, 73, dtype=np.float32)
        lib.xl_v_inplace_exp_sum.argtypes = [vp, sz]
        lib.xl_v_inplace_exp_sum.restype = ctypes.c_float
        ip_s = float(lib.xl_v_inplace_exp_sum(ip_buf.ctypes.data, len(ip_buf)))
        res["ip_buf"] = ip_buf
        res["ip_s"] = np.array([ip_s], dtype=np.float32)
        return res

    libs = {tag: _compile_so(code, flags, tmp_path, f"fm_{tag}") for tag, flags in _native_isa_configs()}
    ref = run_native(libs["scalar"])

    finite_mask = np.isfinite(xs)
    non_nan_mask = ~np.isnan(xs)
    nan_idx = len(xs) - 1
    assert np.isnan(ref["v_exp"][nan_idx])

    def _assert_fast_parity(
        label: str, fn: str, a: np.ndarray, b: np.ndarray, check_specials: bool, fast_math: bool = False
    ) -> None:
        m = non_nan_mask if check_specials else finite_mask
        inf_m = m & np.isinf(a)
        fin_m = m & np.isfinite(a)
        if np.any(inf_m):
            np.testing.assert_array_equal(b[inf_m], a[inf_m], err_msg=f"{label} {fn} +-inf mismatch")
        if np.any(fin_m):
            abs_err = np.abs(a[fin_m] - b[fin_m])
            if fn == "v_exp":
                denom = np.maximum(np.abs(a[fin_m]), 1e-37)
            elif fast_math and fn in ("v_gelu", "v_swiglu"):
                # -ffast-math vrcpps 1-ULP on (1 + tanh) scales by 0.5*|x|
                denom = np.maximum(np.maximum(np.abs(a[fin_m]), np.abs(xs[fin_m])), 1.0)
            else:
                denom = np.maximum(np.abs(a[fin_m]), 1.0)
            rel_err = abs_err / denom
            assert float(np.max(rel_err)) <= 1e-6, f"{label} {fn}: max_rel={np.max(rel_err)}"
        if check_specials:
            assert np.isnan(b[nan_idx]), f"{label} {fn} lost NaN"

    # Also verify scalar & SIMD exp_fast match true mathematical expf on [-87, 88] within 1e-6
    in_range = (xs >= -87.0) & (xs <= 88.0) & finite_mask
    true_exp = np.exp(xs[in_range].astype(np.float64)).astype(np.float32)
    rel_true = np.abs(ref["v_exp"][in_range] - true_exp) / np.maximum(np.abs(true_exp), 1e-37)
    assert float(np.max(rel_true)) <= 1e-6, f"scalar exp_fast vs expf: {np.max(rel_true)}"

    for tag, lib in libs.items():
        if tag == "scalar":
            continue
        got = run_native(lib)
        is_fast = "fast" in tag
        for fn in ("v_exp", "v_tanh", "v_sigmoid", "v_silu", "v_gelu", "v_swiglu"):
            _assert_fast_parity(tag, fn, ref[fn], got[fn], check_specials=not is_fast, fast_math=is_fast)
        np.testing.assert_allclose(got["sm_out"], ref["sm_out"], rtol=1e-6, atol=1e-6)
        assert math.isclose(float(got["sm_s"][0]), float(ref["sm_s"][0]), rel_tol=1e-5)
        np.testing.assert_allclose(got["ip_buf"], ref["ip_buf"], rtol=1e-6, atol=1e-6)
        assert math.isclose(float(got["ip_s"][0]), float(ref["ip_s"][0]), rel_tol=1e-5)

    # WASM32 SIMD128 (0 imports + live Node.js execution parity)
    ok_w, _ = has_wasm_toolchain()
    if ok_w and NODE:
        wp = tmp_path / "fm.wasm"
        info = xlc.compile_wasm_binary(src, str(wp))
        assert info["imports"] == 0 and info["has_simd128"] is True
        in_bits = [int(v) for v in xs.view(np.uint32)]
        js = f"""
        const fs = require("fs");
        (async () => {{
          const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({json.dumps(str(wp))}), {{}});
          const e = instance.exports;
          const bits = {json.dumps(in_bits)};
          const n = bits.length;
          const px = e.xl_wasm_alloc(n * 4);
          const po = e.xl_wasm_alloc(n * 4);
          const u32 = new Uint32Array(e.memory.buffer);
          for (let i = 0; i < n; i++) u32[px/4 + i] = bits[i];
          const res = {{}};
          for (const fn of ["v_exp", "v_tanh", "v_sigmoid", "v_silu", "v_gelu"]) {{
            e["xl_" + fn](po, px, n);
            res[fn] = Array.from(u32.subarray(po/4, po/4 + n));
          }}
          console.log(JSON.stringify(res));
        }})();
        """
        r = subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True)
        wres = json.loads(r.stdout)
        for fn in ("v_exp", "v_tanh", "v_sigmoid", "v_silu", "v_gelu"):
            wb = np.array(wres[fn], dtype=np.uint32).view(np.float32)
            _assert_fast_parity("wasm128", fn, ref[fn], wb, check_specials=True)


def test_v22_fused_store_sum_and_invariant_broadcast_alias_safety(tmp_path: Path):
    if not GCC:
        pytest.skip("gcc unavailable")
    # Loops with loop-carried / cross-index hazards MUST NOT be mis-vectorized
    src = """
    @export fn shift_read_after_write(a: f32[64], x: f32[64]) -> f32 {
        let s: f32 = 0.0
        for i in 0..63 {
            a[i] = x[i] * 2.0
            s += a[i + 1]
        }
        return s
    }
    @export fn write_invariant_base(a: f32[64]) -> void {
        for i in 0..64 {
            a[i] = a[0] + 1.0
        }
    }
    """
    code, _ = xlc.compile_source(src)
    # Neither loop may be vectorized
    assert "_mm512_" not in code and "_mm256_" not in code

    lib_s = _compile_so(code, ["-std=c11", "-O2"], tmp_path, "al_sc")
    lib_s.xl_shift_read_after_write.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib_s.xl_shift_read_after_write.restype = ctypes.c_float
    lib_s.xl_write_invariant_base.argtypes = [ctypes.c_void_p]

    a = np.arange(64, dtype=np.float32)
    x = np.ones(64, dtype=np.float32) * 5.0
    got_s = float(lib_s.xl_shift_read_after_write(a.ctypes.data, x.ctypes.data))
    assert math.isclose(got_s, float(np.arange(1, 64).sum()), rel_tol=1e-6)

    b = np.zeros(64, dtype=np.float32)
    b[0] = 3.0
    lib_s.xl_write_invariant_base(b.ctypes.data)
    # i=0 sets b[0]=4; i=1..63 read new b[0]=4 -> set 5
    assert b[0] == 4.0 and np.all(b[1:] == 5.0)


# ---------------------------------------------------------------------------
# Item 2: Compound stores, non-zero start, 1-var argmax, min/max, hadd, i8 clamp
# ---------------------------------------------------------------------------

def test_v22_compound_stores_nonzero_start_argmax_minmax_and_i8_clamp(tmp_path: Path):
    if not GCC:
        pytest.skip("gcc unavailable")
    src = """
    @export fn sgd_fnmadd(p: f32[n], g: f32[n], lr: f32, n: usize) -> void {
        for i in 0..n { p[i] -= lr * g[i] }
    }
    @export fn scale_mul_div(a: f32[n], s: f32, d: f32, n: usize) -> void {
        for i in 0..n { a[i] *= s }
        for i in 0..n { a[i] /= d }
    }
    @export fn argmax_1var(in: f32[n], n: usize) -> i32 {
        let best: usize = 0
        for i in 1..n { if in[i] > in[best] { best = i } }
        return i32(best)
    }
    @export fn dual_minmax(out: f32[2], in: f32[n], n: usize) -> void {
        let lo: f32 = in[0]
        let hi: f32 = in[0]
        for i in 1..n {
            lo = min(lo, in[i])
            hi = max(hi, in[i])
        }
        out[0] = lo
        out[1] = hi
    }
    @export fn inv_broadcast(out: f32[n], x: f32[n], gamma: f32[4], beta: f32[4], ch: usize, n: usize) -> void {
        for i in 0..n { out[i] = x[i] * gamma[ch] + beta[ch] }
    }
    @export fn i8_clamped(q: i8[n], x: f32[n], n: usize) -> void {
        for i in 0..n {
            let v: i32 = clamp(i32(round(x[i])), -127, 127)
            q[i] = i8(v)
        }
    }
    @export fn i8_unclamped(q: i8[n], x: i32[n], n: usize) -> void {
        for i in 0..n { q[i] = i8(x[i]) }
    }
    """
    code, _ = xlc.compile_source(src)
    # In-register reductions: no stack-spill float _lane[...]
    assert "float _lane" not in code
    assert "_mm512_fnmadd_ps(" in code
    assert "xl_vfnmadd_ps_256(" in code
    assert "_mm512_reduce_min_ps(" in code and "_mm512_reduce_max_ps(" in code
    assert "xl_vhmin_ps_256(" in code and "xl_vhmax_ps_256(" in code
    # Clamped i8 elides wraparound fix, while unclamped i8 keeps it
    clamped_fn = code.split("xl_i8_clamped(")[2].split("XL_EXPORT")[0]
    unclamped_fn = code.split("xl_i8_unclamped(")[2]
    assert "_mm256_cmpgt_epi32(_w, _mm256_set1_epi32(127))" not in clamped_fn
    assert "_mm256_cmpgt_epi32(_w, _mm256_set1_epi32(127))" in unclamped_fn

    libs = {tag: _compile_so(code, flags, tmp_path, f"i2_{tag}") for tag, flags in _native_isa_configs()}
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    for tag, lib in libs.items():
        if "fast" in tag:
            continue  # NaN tests require strict IEEE semantics
        lib.xl_sgd_fnmadd.argtypes = [vp, vp, ctypes.c_float, sz]
        lib.xl_scale_mul_div.argtypes = [vp, ctypes.c_float, ctypes.c_float, sz]
        lib.xl_argmax_1var.argtypes = [vp, sz]
        lib.xl_argmax_1var.restype = ctypes.c_int32
        lib.xl_dual_minmax.argtypes = [vp, vp, sz]
        lib.xl_inv_broadcast.argtypes = [vp, vp, vp, vp, sz, sz]
        lib.xl_i8_clamped.argtypes = [vp, vp, sz]
        lib.xl_i8_unclamped.argtypes = [vp, vp, sz]

        # 1. Edge sizes for compound stores & loop-invariant broadcast
        for n in (0, 1, 7, 15, 16, 17, 33, 65):
            rng = np.random.default_rng(100 + n)
            p = rng.standard_normal(max(1, n)).astype(np.float32)
            g = rng.standard_normal(max(1, n)).astype(np.float32)
            p_ref = p.copy()
            if n > 0:
                p_ref[:n] -= 0.125 * g[:n]
            lib.xl_sgd_fnmadd(p.ctypes.data, g.ctypes.data, 0.125, n)
            np.testing.assert_allclose(p, p_ref, rtol=1e-6, atol=1e-6)

            a = rng.standard_normal(max(1, n)).astype(np.float32)
            a_ref = a.copy()
            if n > 0:
                a_ref[:n] = (a_ref[:n] * 3.0) / 2.0
            lib.xl_scale_mul_div(a.ctypes.data, 3.0, 2.0, n)
            np.testing.assert_allclose(a, a_ref, rtol=1e-6, atol=1e-6)

            out = np.zeros(max(1, n), dtype=np.float32)
            gamma = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)
            beta = np.array([-0.5, 0.25, -1.0, 2.0], dtype=np.float32)
            lib.xl_inv_broadcast(out.ctypes.data, g.ctypes.data, gamma.ctypes.data, beta.ctypes.data, 2, n)
            if n > 0:
                np.testing.assert_allclose(out[:n], g[:n] * 3.5 - 1.0, rtol=1e-6, atol=1e-6)

        # 2. Single-var argmax: edge sizes, ties -> lowest index, middle NaN, leading NaN
        for n in (1, 2, 15, 16, 17, 32, 33, 64, 65, 131):
            arr = np.linspace(-10.0, 10.0, n, dtype=np.float32)
            if n >= 10:
                arr[3] = 50.0
                arr[n - 2] = 50.0  # tie -> must keep index 3
                arr[5] = np.nan    # NaN must never win
                expected = 3
            else:
                expected = n - 1
            assert int(lib.xl_argmax_1var(arr.ctypes.data, n)) == expected, (tag, n)

        # Leading NaN at arr[0]: `in[i] > NaN` is always false -> must return 0!
        arr_nan0 = np.array([np.nan] + [float(i) for i in range(1, 70)], dtype=np.float32)
        assert int(lib.xl_argmax_1var(arr_nan0.ctypes.data, len(arr_nan0))) == 0, tag

        # 3. Dual min/max with NaN and non-multiple-of-16 lengths
        arr_mm = np.linspace(-5.0, 12.0, 73, dtype=np.float32)
        arr_mm[20] = np.nan
        arr_mm[55] = -99.5
        arr_mm[68] = 123.25
        mm_out = np.zeros(2, dtype=np.float32)
        lib.xl_dual_minmax(mm_out.ctypes.data, arr_mm.ctypes.data, len(arr_mm))
        assert mm_out[0] == -99.5 and mm_out[1] == 123.25, (tag, mm_out)

        # 4. Clamped vs unclamped i8 wraparound semantics (i8(300) == 44!)
        xf = np.array([-300.0, -127.6, -127.0, -0.5, 0.0, 0.5, 127.0, 300.0] * 5 + [42.0], dtype=np.float32)
        qc = np.zeros(len(xf), dtype=np.int8)
        lib.xl_i8_clamped(qc.ctypes.data, xf.ctypes.data, len(xf))
        ref_qc = np.clip(np.trunc(xf + np.where(xf >= 0, 0.5, -0.5)), -127, 127).astype(np.int8)
        np.testing.assert_array_equal(qc, ref_qc)

        xi = np.array([300, -300, 200, -200, 128, -129, 127, -128, 0, 44, 511, -512, 1000, -1000, 255, 256, 300], dtype=np.int32)
        qu = np.zeros(len(xi), dtype=np.int8)
        lib.xl_i8_unclamped(qu.ctypes.data, xi.ctypes.data, len(xi))
        ref_qu = xi.astype(np.int8)
        assert int(qu[0]) == 44 and int(qu[2]) == -56 and int(qu[-1]) == 44
        np.testing.assert_array_equal(qu, ref_qu)


# ---------------------------------------------------------------------------
# Item 3: Full f64 SIMD + f32->f64 widening + i8/u32/madd_epi16/bf16 SIMD
# ---------------------------------------------------------------------------

def test_v22_f64_and_packed_quant_simd_all_isas_and_wasm(tmp_path: Path):
    if not GCC:
        pytest.skip("gcc unavailable")
    src = """
    @export fn f64_dot_and_axpy(y: f64[n], a: f64[n], b: f64[n], s: f64, n: usize) -> f64 {
        let acc: f64 = 0.0
        for i in 0..n { acc += a[i] * b[i] }
        for i in 0..n { y[i] -= s * a[i] }
        return acc
    }
    @export fn f32_to_f64_rms(out: f32[n], x: f32[n], g: f32[n], b: f32[n], n: usize) -> f64 {
        let ss: f64 = 0.0
        for i in 0..n {
            let v: f64 = f64(x[i])
            ss += v * v
        }
        let inv: f64 = 1.0 / sqrt(ss / f64(n) + 1e-6)
        for i in 0..n {
            out[i] = f32(f64(x[i]) * inv) * g[i] + b[i]
        }
        return ss
    }
    @export fn f64_hist_max(s: f32[4], f: f32[n], h: i32[n], b: usize, n: usize) -> f64 {
        let m: f64 = -1.0e30
        for c in 0..n {
            let v: f64 = f64(s[b]) + f64(f[c])
            let t: f64 = h[c] > 0 ? v : -1.0e30
            m = fmax(m, t)
        }
        return m
    }
    @export fn i8_dequant(out: f32[n], q: i8[n], scale: f32, n: usize) -> void {
        for i in 0..n { out[i] = f32(q[i]) * scale }
    }
    @export fn i8_dot(a: i8[n], b: i8[n], n: usize) -> i32 {
        let acc: i32 = 0
        for i in 0..n { acc += i32(a[i]) * i32(b[i]) }
        return acc
    }
    @export fn u32_conv(out_raw: f32[n], out_sh: f32[n], u: u32[n], n: usize) -> void {
        for i in 0..n {
            out_raw[i] = f32(u[i])
            out_sh[i] = f32(u[i] >> 8) * (1.0 / 16777216.0)
        }
    }
    fn bf16_rne(x: f32) -> u32 {
        let u: u32 = bits_f32(x)
        let r: u32 = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        let nan: bool = ((u & 0x7F800000) == 0x7F800000) && ((u & 0x007FFFFF) != 0)
        return nan ? ((u >> 16) | 0x0040) : r
    }
    @export fn bf16_pack_helper(out: u16[n], x: f32[n], n: usize) -> void {
        for i in 0..n { out[i] = u16(bf16_rne(x[i])) }
    }
    @export fn bf16_pack_builtin(out: u16[n], x: f32[n], n: usize) -> void {
        for i in 0..n { out[i] = f32_to_bf16(x[i]) }
    }
    """
    code, _ = xlc.compile_source(src)
    for tok in (
        "_mm512_fmadd_pd(", "_mm512_fnmadd_pd(", "xl_vfmadd_pd_256(",
        "_mm512_cvtps_pd(", "_mm256_cvtps_pd(", "_mm512_cvtpd_ps(",
        "_mm512_cvtepi8_epi32(", "_mm256_cvtepi8_epi32(",
        "defined(__AVX512F__) && defined(__AVX512BW__)", "_mm512_madd_epi16(", "_mm256_madd_epi16(",
        "wasm_i32x4_dot_i16x8(",
        "_mm512_cvtepu32_ps(", "xl_vcvtepu32_ps_256(",
        "xl_vf32_to_bf16_512(", "xl_vf32_to_bf16_256(", "xl_vf32_to_bf16_wasm128(",
    ):
        assert tok in code, f"missing {tok}"

    # Verify a fake user fn named bf16_rne with different semantics is NOT vectorized as bf16
    fake_src = """
    fn bf16_rne(x: f32) -> u32 { return x > 0.0 ? 1 : 0 }
    @export fn f(out: u16[32], x: f32[32]) -> void {
        for i in 0..32 { out[i] = u16(bf16_rne(x[i])) }
    }
    """
    fake_code, _ = xlc.compile_source(fake_src)
    assert "xl_vf32_to_bf16_" not in fake_code

    libs = {tag: _compile_so(code, flags, tmp_path, f"i3_{tag}") for tag, flags in _native_isa_configs()}
    vp, sz = ctypes.c_void_p, ctypes.c_size_t

    # Prepare bf16 edge vectors (bit-exact IEEE tests)
    bf_bits = np.array([
        0x00000000, 0x80000000,  # +0, -0
        0x7F800000, 0xFF800000,  # +inf, -inf
        0x7F800001, 0x7FC00000, 0x7FFFFFFF, 0xFFC00001,  # sNaN, qNaN, max qNaN, -qNaN
        0x3F808000, 0x3F818000, 0x3F808001, 0x3F807FFF,  # ties-to-even & neighbors
        0x7F7FFFFF, 0xFF7FFFFF,  # +-FLT_MAX -> overflow to +-inf
        0x00000001, 0x007FFFFF, 0x00800000,  # subnormals & min normal
        0xBF808000, 0xBF818000,  # negative ties-to-even
    ], dtype=np.uint32)
    bf_in = bf_bits.view(np.float32)

    def ref_bf16(u_arr: np.ndarray) -> np.ndarray:
        out = np.empty(len(u_arr), dtype=np.uint16)
        for i, v in enumerate(u_arr):
            vi = int(v)
            if (vi & 0x7F800000) == 0x7F800000 and (vi & 0x007FFFFF) != 0:
                out[i] = np.uint16((vi >> 16) | 0x0040)
            else:
                out[i] = np.uint16(((vi + 0x7FFF + ((vi >> 16) & 1)) >> 16) & 0xFFFF)
        return out

    bf_ref = ref_bf16(bf_bits)

    u32_in = np.array([
        0, 1, 255, 256, 65535, 65536, 0x7FFFFF00, 0x7FFFFFFF,
        0x80000000, 0x80000001, 0xFFFFFF7F, 0xFFFFFF80, 0xFFFFFFFF,
        0x12345678, 0x9ABCDEF0, 0xDEAD0001, 0xCAFEBABE,
    ], dtype=np.uint32)
    u32_raw_ref = u32_in.astype(np.float32)
    u32_sh_ref = (u32_in >> np.uint32(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)

    for tag, lib in libs.items():
        if "fast" in tag:
            continue
        lib.xl_f64_dot_and_axpy.argtypes = [vp, vp, vp, ctypes.c_double, sz]
        lib.xl_f64_dot_and_axpy.restype = ctypes.c_double
        lib.xl_f32_to_f64_rms.argtypes = [vp, vp, vp, vp, sz]
        lib.xl_f32_to_f64_rms.restype = ctypes.c_double
        lib.xl_f64_hist_max.argtypes = [vp, vp, vp, sz, sz]
        lib.xl_f64_hist_max.restype = ctypes.c_double
        lib.xl_i8_dequant.argtypes = [vp, vp, ctypes.c_float, sz]
        lib.xl_i8_dot.argtypes = [vp, vp, sz]
        lib.xl_i8_dot.restype = ctypes.c_int32
        lib.xl_u32_conv.argtypes = [vp, vp, vp, sz]
        lib.xl_bf16_pack_helper.argtypes = [vp, vp, sz]
        lib.xl_bf16_pack_builtin.argtypes = [vp, vp, sz]

        # f64 dot + fnmadd + f32->f64 rms + f64 hist max
        for n in (1, 3, 7, 8, 9, 17, 67):
            rng = np.random.default_rng(200 + n)
            a64 = rng.standard_normal(n).astype(np.float64)
            b64 = rng.standard_normal(n).astype(np.float64)
            y64 = rng.standard_normal(n).astype(np.float64)
            y64_ref = y64 - 0.375 * a64
            d_got = float(lib.xl_f64_dot_and_axpy(y64.ctypes.data, a64.ctypes.data, b64.ctypes.data, 0.375, n))
            assert math.isclose(d_got, float(np.dot(a64, b64)), rel_tol=1e-12, abs_tol=1e-12), (tag, n)
            np.testing.assert_allclose(y64, y64_ref, rtol=1e-13, atol=1e-13)

            xf = rng.standard_normal(n).astype(np.float32)
            gf = rng.standard_normal(n).astype(np.float32)
            bf = rng.standard_normal(n).astype(np.float32)
            of = np.zeros(n, dtype=np.float32)
            ss = float(lib.xl_f32_to_f64_rms(of.ctypes.data, xf.ctypes.data, gf.ctypes.data, bf.ctypes.data, n))
            ss_ref = float(np.sum(xf.astype(np.float64) ** 2))
            assert math.isclose(ss, ss_ref, rel_tol=1e-12, abs_tol=1e-12)
            inv = 1.0 / math.sqrt(ss_ref / n + 1e-6)
            of_ref = (xf.astype(np.float64) * inv).astype(np.float32) * gf + bf
            np.testing.assert_allclose(of, of_ref, rtol=1e-5, atol=1e-5)

            s4 = np.array([1.25, -2.5, 0.5, 3.0], dtype=np.float32)
            h_i = np.array([1 if (i % 3 == 0) else 0 for i in range(n)], dtype=np.int32)
            hm = float(lib.xl_f64_hist_max(s4.ctypes.data, xf.ctypes.data, h_i.ctypes.data, 3, n))
            hm_ref = max([float(s4[3]) + float(xf[i]) for i in range(n) if h_i[i] > 0], default=-1e30)
            assert math.isclose(hm, hm_ref, rel_tol=1e-13, abs_tol=1e-13)

        # i8 dequant & i8 dot (incl. -128 * -128 extreme products & tail sizes)
        for n in (0, 1, 7, 8, 15, 16, 31, 32, 33, 64, 65, 131):
            qa = np.array([((i * 53) % 256) - 128 for i in range(max(1, n))], dtype=np.int8)
            qb = np.array([((i * 97 + 128) % 256) - 128 for i in range(max(1, n))], dtype=np.int8)
            if n >= 4:
                qa[:4] = -128
                qb[:4] = -128
            dq = np.zeros(max(1, n), dtype=np.float32)
            lib.xl_i8_dequant(dq.ctypes.data, qa.ctypes.data, 0.25, n)
            if n > 0:
                np.testing.assert_array_equal(dq[:n], qa[:n].astype(np.float32) * np.float32(0.25))
            dot_got = int(lib.xl_i8_dot(qa.ctypes.data, qb.ctypes.data, n))
            dot_ref = int(np.sum(qa[:n].astype(np.int32) * qb[:n].astype(np.int32))) if n > 0 else 0
            assert dot_got == dot_ref, (tag, n, dot_got, dot_ref)

        # u32 -> f32 bit-exact (including 0xFFFFFFFFu!)
        oraw = np.zeros(len(u32_in), dtype=np.float32)
        osh = np.zeros(len(u32_in), dtype=np.float32)
        lib.xl_u32_conv(oraw.ctypes.data, osh.ctypes.data, u32_in.ctypes.data, len(u32_in))
        np.testing.assert_array_equal(oraw.view(np.uint32), u32_raw_ref.view(np.uint32))
        np.testing.assert_array_equal(osh.view(np.uint32), u32_sh_ref.view(np.uint32))

        # bf16 pack bit-exact (both helper & builtin)
        for fn in ("xl_bf16_pack_helper", "xl_bf16_pack_builtin"):
            out_bf = np.zeros(len(bf_in), dtype=np.uint16)
            getattr(lib, fn)(out_bf.ctypes.data, bf_in.ctypes.data, len(bf_in))
            np.testing.assert_array_equal(out_bf, bf_ref, err_msg=f"{tag} {fn}")

    # WASM32 SIMD128 live Node verification for f64, i8 dot, u32->f32, bf16 pack
    ok_w, _ = has_wasm_toolchain()
    if ok_w and NODE:
        wp = tmp_path / "i3.wasm"
        info = xlc.compile_wasm_binary(src, str(wp))
        assert info["imports"] == 0 and info["has_simd128"] is True
        js = f"""
        const fs = require("fs");
        (async () => {{
          const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({json.dumps(str(wp))}), {{}});
          const e = instance.exports;
          const bfBits = {json.dumps([int(v) for v in bf_bits])};
          const u32In = {json.dumps([int(v) for v in u32_in])};
          const pbfIn = e.xl_wasm_alloc(bfBits.length * 4);
          const pbfOut = e.xl_wasm_alloc(bfBits.length * 2);
          const puIn = e.xl_wasm_alloc(u32In.length * 4);
          const puRaw = e.xl_wasm_alloc(u32In.length * 4);
          const puSh = e.xl_wasm_alloc(u32In.length * 4);
          const pa8 = e.xl_wasm_alloc(35);
          const pb8 = e.xl_wasm_alloc(35);
          const u32 = new Uint32Array(e.memory.buffer);
          const i8 = new Int8Array(e.memory.buffer);
          for (let i = 0; i < bfBits.length; i++) u32[pbfIn/4 + i] = bfBits[i];
          for (let i = 0; i < u32In.length; i++) u32[puIn/4 + i] = u32In[i];
          for (let i = 0; i < 35; i++) {{ i8[pa8 + i] = -128; i8[pb8 + i] = -128; }}
          e.xl_bf16_pack_helper(pbfOut, pbfIn, bfBits.length);
          e.xl_u32_conv(puRaw, puSh, puIn, u32In.length);
          const i8d = e.xl_i8_dot(pa8, pb8, 35);
          const u16 = new Uint16Array(e.memory.buffer);
          const u32b = new Uint32Array(e.memory.buffer);
          console.log(JSON.stringify({{
            bf: Array.from(u16.subarray(pbfOut/2, pbfOut/2 + bfBits.length)),
            uraw: Array.from(u32b.subarray(puRaw/4, puRaw/4 + u32In.length)),
            ush: Array.from(u32b.subarray(puSh/4, puSh/4 + u32In.length)),
            i8d: i8d,
          }}));
        }})();
        """
        r = subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True)
        got_w = json.loads(r.stdout)
        assert got_w["bf"] == [int(v) for v in bf_ref]
        assert got_w["uraw"] == [int(v) for v in u32_raw_ref.view(np.uint32)]
        assert got_w["ush"] == [int(v) for v in u32_sh_ref.view(np.uint32)]
        assert got_w["i8d"] == 35 * 128 * 128


# ---------------------------------------------------------------------------
# Item 4: TOP_10 #1 aligned SIMD loads & #2 multi-acc FMA / box SIMD
# ---------------------------------------------------------------------------

def test_v22_top10_aligned_loads_and_parallel_det_and_runtime_box(tmp_path: Path):
    if not GCC:
        pytest.skip("gcc unavailable")
    src = """
    @align(64)
    struct DualBound {
        lo: f32[64]
        hi: f32[64]
    }
    @soa(64)
    struct SoaVec {
        a: f64[32]
        b: f64[32]
    }
    @align(32)
    struct HalfAligned {
        v: f32[64]
    }
    @export fn dot_aligned(d: &DualBound) -> f32 {
        let s: f32 = 0.0
        for i in 0..64 { s += d.lo[i] * d.hi[i] }
        return s
    }
    @export fn dot_unaligned_off(d: &DualBound) -> f32 {
        let s: f32 = 0.0
        for i in 0..60 { s += d.lo[i + 1] * d.hi[i] }
        return s
    }
    @export fn dot_soa_f64(p: &SoaVec) -> f64 {
        let s: f64 = 0.0
        for i in 0..32 { s += p.a[i] * p.b[i] }
        return s
    }
    @export fn sum_align32(h: &HalfAligned) -> f32 {
        let s: f32 = 0.0
        for i in 0..64 { s += h.v[i] }
        return s
    }
    @parallel_det(4)
    @export fn pdet_dot(a: f32[256], b: f32[256]) -> f32 {
        let s: f32 = 0.0
        for i in 0..256 { s += a[i] * b[i] }
        return s
    }
    """
    code, _ = xlc.compile_source(src)
    # @align(64) emits aligned loads on both AVX-512 and AVX2
    dot_al_fn = code.split("xl_dot_aligned(")[2].split("XL_EXPORT")[0]
    assert "_mm512_load_ps(" in dot_al_fn and "_mm256_load_ps(" in dot_al_fn
    # Unaligned offset `i + 1` MUST stay unaligned!
    dot_un_fn = code.split("xl_dot_unaligned_off(")[2].split("XL_EXPORT")[0]
    assert "_mm512_loadu_ps(" in dot_un_fn and "_mm256_loadu_ps(" in dot_un_fn
    # @soa(align=64) f64 emits aligned pd loads
    soa_fn = code.split("xl_dot_soa_f64(")[2].split("XL_EXPORT")[0]
    assert "_mm512_load_pd(" in soa_fn and "_mm256_load_pd(" in soa_fn
    # @align(32): aligned on AVX2 (32B), unaligned on AVX-512 (64B)!
    a32_fn = code.split("xl_sum_align32(")[2].split("XL_EXPORT")[0]
    assert "_mm256_load_ps(" in a32_fn and "_mm512_loadu_ps(" in a32_fn and "_mm512_load_ps(" not in a32_fn
    # @parallel_det shard sum uses multi-acc _svu + in-register xl_vhadd_ps_256 (no float _sl[8])
    pdet_fn = code.split("xl_pdet_dot(")[2]
    assert "_svu" in pdet_fn and "xl_vhadd_ps_256(" in pdet_fn and "float _sl" not in pdet_fn

    # Compile and execute end-to-end (including aligned loads under AVX-512F and AVX2!)
    driver = r"""
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "xl_runtime.h"
int main(void) {
    DualBound d;
    for (int i = 0; i < 64; ++i) { d.lo[i] = (float)i * 0.25f; d.hi[i] = (float)(64 - i) * 0.5f; }
    float r1 = xl_dot_aligned(&d), ref1 = 0.0f;
    for (int i = 0; i < 64; ++i) ref1 += d.lo[i] * d.hi[i];
    assert(fabsf(r1 - ref1) <= 1e-2f);

    float r2 = xl_dot_unaligned_off(&d), ref2 = 0.0f;
    for (int i = 0; i < 60; ++i) ref2 += d.lo[i + 1] * d.hi[i];
    assert(fabsf(r2 - ref2) <= 1e-2f);

    SoaVec sv;
    for (int i = 0; i < 32; ++i) { sv.a[i] = (double)i * 0.5; sv.b[i] = (double)(32 - i); }
    double r3 = xl_dot_soa_f64(&sv), ref3 = 0.0;
    for (int i = 0; i < 32; ++i) ref3 += sv.a[i] * sv.b[i];
    assert(fabs(r3 - ref3) <= 1e-9);

    HalfAligned ha;
    for (int i = 0; i < 64; ++i) ha.v[i] = (float)(i + 1);
    assert(fabsf(xl_sum_align32(&ha) - 2080.0f) <= 1e-4f);

    float pa[256], pb[256];
    for (int i = 0; i < 256; ++i) { pa[i] = (float)(i % 13) - 6.0f; pb[i] = (float)(i % 7) - 3.0f; }
    float r4 = xl_pdet_dot(pa, pb), ref4 = 0.0f;
    for (int i = 0; i < 256; ++i) ref4 += pa[i] * pb[i];
    assert(fabsf(r4 - ref4) <= 1e-3f);

    /* runtime/xl_runtime.h: xl_box_dot_ub / xl_box_abs_lb 0-false-negative + parity across dims */
    const size_t dims[] = {0, 1, 3, 4, 7, 8, 9, 15, 16, 19, 128, 257};
    for (size_t di = 0; di < sizeof(dims)/sizeof(dims[0]); ++di) {
        size_t dm = dims[di];
        float q[260], lo[260], hi[260], mid[260];
        double exact_mid = 0.0;
        for (size_t i = 0; i < dm; ++i) {
            q[i] = ((i & 1u) ? -1.0f : 1.0f) * (0.1f * (float)(i % 17 + 1));
            lo[i] = -1.25f + 0.01f * (float)(i % 11);
            hi[i] = lo[i] + 0.75f;
            mid[i] = 0.5f * (lo[i] + hi[i]);
            exact_mid += (double)q[i] * (double)mid[i];
        }
        double ub = xl_box_dot_ub(q, lo, hi, dm);
        double alb = xl_box_abs_lb(q, lo, hi, dm);
        assert(ub >= exact_mid);
        assert(fabs(exact_mid) >= alb);
        /* Strictly positive box */
        double exact_pos = 0.0;
        for (size_t i = 0; i < dm; ++i) {
            q[i] = 0.5f + 0.02f * (float)(i % 13);
            lo[i] = 1.0f; hi[i] = 2.0f;
            exact_pos += (double)q[i] * 1.5;
        }
        double ub2 = xl_box_dot_ub(q, lo, hi, dm);
        double alb2 = xl_box_abs_lb(q, lo, hi, dm);
        assert(ub2 >= exact_pos);
        assert(exact_pos >= alb2);
        if (dm > 0) assert(alb2 > 0.0);
    }

    /* xl_freivalds_verify_f32 with cols_n = 73 (exercises dual-acc + cleanup + tail) */
    float ma[4 * 73], mb[73 * 73], mc[4 * 73];
    for (int i = 0; i < 4 * 73; ++i) ma[i] = (float)((i * 7) % 19 - 9) * 0.1f;
    for (int i = 0; i < 73 * 73; ++i) mb[i] = (float)((i * 11) % 23 - 11) * 0.1f;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 73; ++c) {
            float s = 0.0f;
            for (int k = 0; k < 73; ++k) s += ma[r * 73 + k] * mb[k * 73 + c];
            mc[r * 73 + c] = s;
        }
    assert(xl_freivalds_verify_f32(mc, ma, mb, 4, 73, 73, 3, 1e-4f) == 1);
    mc[37] += 5.0f;
    assert(xl_freivalds_verify_f32(mc, ma, mb, 4, 73, 73, 3, 1e-4f) == 0);
    printf("TOP10_OK\n");
    return 0;
}
"""
    for tag, flags in _native_isa_configs():
        if "fast" in tag:
            continue
        cpath = tmp_path / f"top10_{tag}.c"
        epath = tmp_path / f"top10_{tag}"
        cpath.write_text(code + "\n" + driver, encoding="utf-8")
        r = subprocess.run(
            [GCC, *flags, "-Wall", "-Wextra", "-Werror", f"-I{RT_INC}", str(cpath), "-lm", "-o", str(epath)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, f"top10 {tag} compile failed:\n{r.stderr}"
        run = subprocess.run([str(epath)], capture_output=True, text=True, check=True)
        assert "TOP10_OK" in run.stdout


# ---------------------------------------------------------------------------
# Coverage gate on bench/kernels.xl + stdlib
# ---------------------------------------------------------------------------

def test_v22_bench_kernels_explicit_simd_coverage():
    src = (ROOT / "bench" / "kernels.xl").read_text(encoding="utf-8")
    prog = Parser(lex(src), file="bench/kernels.xl").parse()
    code, _, facts = generate_with_facts(prog, source_name="bench/kernels.xl")
    fn_by_name = {f["name"]: f for f in facts["functions"]}
    exp = [f for f in facts["functions"] if f["exported"]]
    assert len(exp) == 79
    direct_vec = {f["name"] for f in exp if f["simd"]["vectorized_loops"] > 0}
    trans_vec = {
        f["name"] for f in exp
        if f["simd"]["vectorized_loops"] > 0
        or any(fn_by_name.get(c, {}).get("simd", {}).get("vectorized_loops", 0) > 0 for c in f["transitive_calls"])
    }
    assert len(direct_vec) >= 66, f"only {len(direct_vec)}/79 direct vectorized"
    assert len(trans_vec) >= 69, f"only {len(trans_vec)}/79 direct+trans vectorized"
    # Verify all headline target kernels are now explicitly vectorized
    for name in (
        "gelu_f32", "sigmoid_f32", "tanh_f32", "silu_f32", "gelu_backward_f32",
        "softmax_f32", "logsumexp_f32", "online_softmax_f32", "cross_entropy_f32", "pareto_exp_f32",
        "softmax_scaling_small_f32", "softmax_scaling_mid_f32", "softmax_scaling_large_f32",
        "argmax_f32", "sgd_step_f32", "adamw_step_f32",
        "plato_fit_f64", "plato_transfer_f64", "decode_hist_softmax_f64",
        "int8_dequant_f32", "bf16_pack_f32", "int8_dot_i32", "dropout_f32",
    ):
        assert name in trans_vec, f"{name} not vectorized"
    # No stack-spill horizontal reduction left in bench/kernels.xl
    assert "float _lane" not in code
