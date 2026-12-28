"""XL v2.1 core soundness, runtime hygiene, and freestanding 0-import WASM32 tests."""
from __future__ import annotations

import ctypes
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
from xlc_core.checker import Checker  # noqa: E402
from xlc_core.codegen_c import generate_with_facts  # noqa: E402
from xlc_core.ir import LoopAnalyzer  # noqa: E402
from xlc_core.lexer import lex  # noqa: E402
from xlc_core.parser import Parser  # noqa: E402
from xlc_core.wasm import has_wasm_toolchain  # noqa: E402


def _parse_and_check(src: str, file: str = "unit.xl"):
    prog = Parser(lex(src), file=file).parse()
    ck = Checker(prog)
    ck.check()
    return prog, ck


# ---------------------------------------------------------------------------
# 1. LoopAnalyzer cross-write & slice-read races + transitive local_exprs
# ---------------------------------------------------------------------------

def test_loop_analyzer_rejects_racy_shift_and_cross_write_and_stale_alias():
    racy_shift = """
    @parallel_det(4)
    @export
    fn racy_shift(a: f32[8][8], out: f32[8][8]) -> void {
        for i in 0..7 {
            for j in 0..8 {
                out[i, j] = a[i, j]
                out[i + 1, j] = out[i, j] + 1.0
            }
        }
    }
    """
    prog, ck = _parse_and_check(racy_shift)
    la = LoopAnalyzer(prog, ck)
    fn = prog.decls[0]
    outer = fn.body.stmts[0]
    assert la.has_loop_carried_dep(outer) is True
    assert la.is_parallel_safe_outer(outer, set()) is False
    c_code, _ = xlc.compile_source(racy_shift)
    assert "#pragma omp" not in c_code

    cross_write = """
    @parallel_det(4)
    @export
    fn cross_write(out: f32[8][8]) -> void {
        for i in 0..8 {
            out[i, 0] = 1.0
            out[1, i] = 2.0
        }
    }
    """
    prog2, ck2 = _parse_and_check(cross_write)
    la2 = LoopAnalyzer(prog2, ck2)
    outer2 = prog2.decls[0].body.stmts[0]
    assert la2.has_loop_carried_dep(outer2) is True
    c_code2, _ = xlc.compile_source(cross_write)
    assert "#pragma omp" not in c_code2

    # Valid shared injective dim-0 writes + read in same row stay parallel-safe
    same_row = """
    @parallel_det(4)
    @export
    fn same_row(a: f32[8][4], out: f32[8][4]) -> void {
        for i in 0..8 {
            out[i, 0] = a[i, 0]
            out[i, 1] = out[i, 0] + a[i, 1]
        }
    }
    """
    prog3, ck3 = _parse_and_check(same_row)
    la3 = LoopAnalyzer(prog3, ck3)
    outer3 = prog3.decls[0].body.stmts[0]
    assert la3.has_loop_carried_dep(outer3) is False
    assert la3.is_parallel_safe_outer(outer3, set()) is True

    # Transitive invalidation of dependent aliases in local_exprs
    stale_alias = """
    @parallel_det(4)
    @export
    fn stale_alias(out: f32[16]) -> void {
        for i in 0..16 {
            let b: usize = i
            let c: usize = b
            b = 0
            out[c] = 1.0
        }
    }
    """
    prog4, ck4 = _parse_and_check(stale_alias)
    la4 = LoopAnalyzer(prog4, ck4)
    outer4 = prog4.decls[0].body.stmts[0]
    assert la4.has_loop_carried_dep(outer4) is True
    c_code4, _ = xlc.compile_source(stale_alias)
    assert "#pragma omp" not in c_code4


# ---------------------------------------------------------------------------
# 2. @parallel_det tail/fallback rewrite + --facts recording
# ---------------------------------------------------------------------------

def test_parallel_det_plus_assign_parity_and_facts():
    src = """
    @parallel_det(4)
    @export
    fn sum_left(a: f32[37]) -> f32 {
        let s: f32 = 0.0
        for i in 0..37 {
            s = s + a[i]
        }
        return s
    }

    @parallel_det(4)
    @export
    fn sum_right(a: f32[37]) -> f32 {
        let s: f32 = 0.0
        for i in 0..37 {
            s = a[i] + s
        }
        return s
    }

    @parallel_det(4)
    @export
    fn copy_rows(a: f32[8][4], out: f32[8][4]) -> void {
        for i in 0..8 {
            out[i, 0] = a[i, 0]
            out[i, 1] = a[i, 1]
        }
    }
    """
    prog = Parser(lex(src), file="pdet.xl").parse()
    c_code, _, facts = generate_with_facts(prog, source_name="pdet.xl")
    # Ensure no raw racing `s = (s +` or `s = ((a)[i] + s)` in generated shard code
    assert "s = (s +" not in c_code
    assert "+ s);" not in c_code
    # Ensure outer @parallel_det loop is recorded in --facts
    fn_map = {f["name"]: f for f in facts["functions"]}
    cr_loops = fn_map["copy_rows"]["loops"]
    assert len(cr_loops) >= 1
    assert any(lp.get("lowering") == "parallel_det_outer" for lp in cr_loops)

    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available")
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "m.c"
        sp = Path(td) / "m.so"
        cp.write_text(c_code, encoding="utf-8")
        # Test both OpenMP AVX2 and OpenMP scalar fallback (-mno-avx2 -mno-avx512f -mno-sse2)
        for tag, extra in [
            ("omp_simd", ["-fopenmp", "-mavx2", "-mfma"]),
            ("omp_default", ["-fopenmp"]),
        ]:
            sp_tag = Path(td) / f"m_{tag}.so"
            r = subprocess.run(
                [gcc, "-std=c11", "-O2", "-shared", "-fPIC", *extra, f"-I{ROOT / 'runtime'}", str(cp), "-lm", "-o", str(sp_tag)],
                capture_output=True, text=True,
            )
            assert r.returncode == 0, r.stderr
            lib = ctypes.CDLL(str(sp_tag))
            arr = (ctypes.c_float * 37)(*[float(i + 1) for i in range(37)])
            expected = sum(range(1, 38))
            lib.xl_sum_left.argtypes = [ctypes.c_void_p]
            lib.xl_sum_left.restype = ctypes.c_float
            lib.xl_sum_right.argtypes = [ctypes.c_void_p]
            lib.xl_sum_right.restype = ctypes.c_float
            assert lib.xl_sum_left(arr) == expected
            assert lib.xl_sum_right(arr) == expected
        # Also force pure `#else` fallback branch by compiling with clang/gcc without SIMD macros via #undef
        fb_code = "#undef __AVX512F__\n#undef __AVX2__\n#undef __ARM_NEON\n" + c_code
        fb_c = Path(td) / "fb.c"
        fb_so = Path(td) / "fb.so"
        fb_c.write_text(fb_code, encoding="utf-8")
        r = subprocess.run(
            [gcc, "-std=c11", "-O2", "-shared", "-fPIC", "-fopenmp", f"-I{ROOT / 'runtime'}", str(fb_c), "-lm", "-o", str(fb_so)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
        lib_fb = ctypes.CDLL(str(fb_so))
        arr = (ctypes.c_float * 37)(*[float(i + 1) for i in range(37)])
        lib_fb.xl_sum_left.restype = ctypes.c_float
        lib_fb.xl_sum_right.restype = ctypes.c_float
        assert lib_fb.xl_sum_left(arr) == sum(range(1, 38))
        assert lib_fb.xl_sum_right(arr) == sum(range(1, 38))


# ---------------------------------------------------------------------------
# 3. Checker soundness: generic restrict, loop double-free, f64 math, Slice,
#    const bounds, UINT64_MAX literal cap, eval_const, ConstDecl type mismatch
# ---------------------------------------------------------------------------

def test_checker_generic_restrict_and_slice_arg():
    bad_alias = """
    fn copy<N: usize>(dst: f32[N], src: f32[N]) -> void {
        for i in 0..N { dst[i] = src[i] }
    }
    @export fn caller(x: f32[4]) -> void {
        copy(x, x)
    }
    """
    with pytest.raises(xlc.XLError, match="restrict"):
        xlc.compile_source(bad_alias)

    good_slice = """
    fn sum<N: usize>(x: f32[N]) -> f32 {
        let s: f32 = 0.0
        for i in 0..N { s += x[i] }
        return s
    }
    @export fn caller(x: f32[8]) -> f32 {
        return sum(x[2..6])
    }
    """
    code, _ = xlc.compile_source(good_slice)
    assert "xl_sum__gen_N4" in code


def test_checker_rejects_loop_free_of_preloop_vars():
    for src in [
        """
        @export fn f(n: usize) -> void {
            let p: &u8 = alloc(8)
            for i in 0..n { free(p) }
        }
        """,
        """
        @export fn f(n: usize) -> void {
            let p: &u8 = alloc(8)
            while n > 0 {
                let q: &u8 = p
                free(q)
            }
        }
        """,
        """
        @export fn f(n: usize) -> void {
            let s: str = str_concat("a", "b")
            for i in 0..n { str_free(s) }
        }
        """,
    ]:
        with pytest.raises(xlc.XLError, match="pre-loop"):
            xlc.compile_source(src)

    # Allocating AND freeing inside loop remains valid
    ok_src = """
    @export fn f(n: usize) -> void {
        for i in 0..n {
            let p: &u8 = alloc(8)
            free(p)
        }
    }
    """
    xlc.compile_source(ok_src)


def test_checker_f64_math_spear_propagation():
    src = """
    @export fn f() -> f64 {
        let y: f64 = exp(1.0)
        let z: f64 = huber(1.5)
        let w: f64 = clamp(2.5, 0.0, 1.0)
        return y + z + w
    }
    """
    code, _ = xlc.compile_source(src)
    assert "double y = exp(1.0);" in code
    assert "double z = xl_huber_d(1.5);" in code
    assert "double w = xl_clamp(2.5, 0.0, 1.0);" in code

    # Do not falsely widen an f32 variable inside clamp in f64 context
    mixed = """
    @export fn f(x: f32) -> f64 {
        let w: f64 = clamp(x, 0.0, 1.0)
        return w
    }
    """
    code2, _ = xlc.compile_source(mixed)
    assert "xl_clamp(x, 0.0f, 1.0f)" in code2


def test_checker_bounds_and_const_eval_and_u64_max():
    for bad in [
        "@export fn f(a: f32[4]) -> f32 { return a[-1] }",
        "const BAD: i32 = 4\n@export fn f(a: f32[4]) -> f32 { return a[BAD] }",
        "@export fn f(a: f32[4]) -> f32 { return a[1 + 3] }",
        "@export fn f() -> u64 { return 18446744073709551616 }",
        "const X: i32 = 1 << -1",
        "const X: i32 = 1 << 64",
        "const X: i32 = true << 1",
        "const N: usize = 3.5",
        "const N: u8 = 256",
        "const N: i8 = -129",
        "const B: bool = 1",
    ]:
        with pytest.raises(xlc.XLError):
            xlc.compile_source(bad)

    good = """
    const P: i32 = +5
    const H: f32 = 1.0 / 2.0
    const ID: usize = 4 / 2
    @export fn get_p() -> i32 { return P }
    @export fn get_h() -> f32 { return H }
    @export fn get_id() -> usize { return ID }
    """
    code, _ = xlc.compile_source(good)
    assert "return 5;" in code
    assert "return 0.5;" in code
    assert "return 2;" in code


# ---------------------------------------------------------------------------
# 4. Lexer / Parser / AST location fidelity & attr validation
# ---------------------------------------------------------------------------

def test_lexer_parser_ast_locations_and_attr_validation():
    with pytest.raises(xlc.XLError, match="invalid hex"):
        lex("const X: i32 = 0x")
    with pytest.raises(xlc.XLError, match="invalid hex"):
        lex("let a: i32 = 0X + 1")

    with pytest.raises(xlc.XLError, match="duplicate attribute"):
        Parser(lex("@export\n@export\nfn f() {}"), file="a.xl").parse()
    with pytest.raises(xlc.XLError, match="@export takes no arguments"):
        Parser(lex("@export(42)\nfn f() {}"), file="a.xl").parse()
    with pytest.raises(xlc.XLError, match="@inline takes no arguments"):
        Parser(lex("@inline(1)\nfn f() {}"), file="a.xl").parse()
    inl_prog = Parser(lex("@inline\nfn g() -> i32 { return 1 }"), file="a.xl").parse()
    assert "inline" in inl_prog.decls[0].attrs

    with pytest.raises(xlc.XLError) as ei:
        Parser(lex("    @bogus_attr\nfn f() {}"), file="a.xl").parse()
    assert ei.value.col == 6

    src = """const C: usize = 4
struct S { x: f32 }
extern fn ext(a: f32) -> f32
@export
fn my_fn(a: f32[4], i: usize) -> f32 {
    return a[i]
}
"""
    prog = Parser(lex(src), file="loc_test.xl").parse()
    c_decl, s_decl, e_decl, f_decl = prog.decls
    assert (c_decl.name_line, c_decl.name_col) == (1, 7)
    assert (s_decl.name_line, s_decl.name_col) == (2, 8)
    assert (e_decl.name_line, e_decl.name_col) == (3, 11)
    assert (f_decl.name_line, f_decl.name_col) == (5, 4)

    code, _ = xlc.compile_source(src, bounds_check=True, filename="loc_test.xl") if "filename" in xlc.compile_source.__code__.co_varnames else (None, None)
    if code is None:
        from xlc_core.codegen_c import Codegen
        ck = Checker(prog)
        ck.check()
        code = Codegen(prog, ck, bounds_check=True).generate()
    assert '"loc_test.xl:6"' in code
    assert "module.xl:0" not in code


# ---------------------------------------------------------------------------
# 5. runtime/xl_runtime.h: xl_clamp u64/C99/C++17, -Wsign-conversion, AVX2,
#    isfinite, macro hygiene, no union punning
# ---------------------------------------------------------------------------

def test_runtime_header_standards_and_clamp_u64_and_macro_hygiene():
    hdr_text = (ROOT / "runtime" / "xl_runtime.h").read_text(encoding="utf-8")
    assert "__builtin_isfinite" not in hdr_text
    assert "union { uint32_t u; float f; }" not in hdr_text
    assert "defined(__AVX2__) && defined(__FMA__)" in hdr_text

    gcc = shutil.which("gcc")
    gpp = shutil.which("g++")
    if gcc is None or gpp is None:
        pytest.skip("gcc/g++ required")

    driver = r"""
#include <assert.h>
#include <stdint.h>
#include "xl_runtime.h"
int main(void) {
    assert(xl_clamp((uint64_t)UINT64_MAX, 0ULL, 10ULL) == 10ULL);
    assert(xl_clamp((uint64_t)5ULL, 10ULL, 20ULL) == 10ULL);
    assert(xl_clamp((uint32_t)0xFFFFFFFFu, 0u, 7u) == 7u);
    assert(xl_clamp((int32_t)-5, 0, 10) == 0);
    assert(xl_clamp(5.0f, 0.0f, 1.0f) == 1.0f);
    assert(xl_clamp(2.5, 0.0, 1.0) == 1.0);
    float a[16], b[16], c[16];
    for (int i = 0; i < 16; ++i) { a[i] = (float)(i + 1); b[i] = (float)(i + 1); }
    for (int r = 0; r < 1; ++r)
        for (int n = 0; n < 1; ++n)
            c[0] = 0.0f;
    for (int k = 0; k < 16; ++k) c[0] += a[k] * b[k];
    assert(xl_freivalds_verify_f32(c, a, b, 1, 16, 1, 2, 1e-5f) == 1);
    float bad = c[0] + 10.0f;
    assert(xl_freivalds_verify_f32(&bad, a, b, 1, 16, 1, 2, 1e-5f) == 0);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        tc = Path(td) / "t.c"
        tcpp = Path(td) / "t.cpp"
        tc.write_text(driver, encoding="utf-8")
        tcpp.write_text(driver, encoding="utf-8")
        checks = [
            ("c11_werror_conv_avx2", [gcc, "-std=c11", "-O2", "-mavx2", "-mfma", "-Wall", "-Wextra", "-Wconversion", "-Wsign-conversion", "-Werror", f"-I{ROOT / 'runtime'}", str(tc), "-lm", "-o", f"{td}/a"]),
            ("c99_pedantic", [gcc, "-std=c99", "-O2", "-pedantic-errors", f"-I{ROOT / 'runtime'}", str(tc), "-lm", "-o", f"{td}/b"]),
            ("cpp17", [gpp, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'runtime'}", str(tcpp), "-lm", "-o", f"{td}/c"]),
            ("macro_hygiene", [gcc, "-std=c11", "-O2", "-DA=1", "-DB=1", "-DC=1", "-DD=1", "-DK=1", "-DQ=1", "-DU=1", "-DW=1", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'runtime'}", str(tc), "-lm", "-o", f"{td}/d"]),
        ]
        for label, cmd in checks:
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode == 0, f"{label} failed:\n{r.stderr}"
            run = subprocess.run([cmd[-1]], capture_output=True, text=True)
            assert run.returncode == 0, f"{label} runtime assert failed:\n{run.stderr}"


# ---------------------------------------------------------------------------
# 6. Freestanding 0-import WASM32: all MATH1/MATH2/SPEAR1/abs, pow, f64 trig/erf,
#    and @verify_freivalds f32 executed live in Node.js
# ---------------------------------------------------------------------------

def test_wasm32_all_math_spear_abs_pow_f64_and_freivalds_zero_imports():
    ok, detail = has_wasm_toolchain()
    if not ok:
        pytest.skip(f"wasm toolchain unavailable: {detail}")
    node = shutil.which("node")
    if node is None:
        pytest.skip("node unavailable")

    src = """
    @export fn w_atan(x: f64) -> f64 { return atan(x) }
    @export fn w_sinh(x: f64) -> f64 { return sinh(x) }
    @export fn w_cosh(x: f64) -> f64 { return cosh(x) }
    @export fn w_asin(x: f64) -> f64 { return asin(x) }
    @export fn w_acos(x: f64) -> f64 { return acos(x) }
    @export fn w_expm1(x: f64) -> f64 { return expm1(x) }
    @export fn w_log1p(x: f64) -> f64 { return log1p(x) }
    @export fn w_erfc(x: f64) -> f64 { return erfc(x) }
    @export fn w_erf(x: f64) -> f64 { return erf(x) }
    @export fn w_sin(x: f64) -> f64 { return sin(x) }
    @export fn w_cos(x: f64) -> f64 { return cos(x) }
    @export fn w_tan(x: f64) -> f64 { return tan(x) }
    @export fn w_atan2(y: f64, x: f64) -> f64 { return atan2(y, x) }
    @export fn w_copysign(x: f64, y: f64) -> f64 { return copysign(x, y) }
    @export fn w_pow(a: f64, b: f64) -> f64 { return pow(a, b) }
    @export fn w_pow32(a: f32, b: f32) -> f32 { return pow(a, b) }
    @export fn w_huber(x: f32) -> f32 { return huber(x) }
    @export fn w_huber64(x: f64) -> f64 { return huber(x) }
    @export fn w_smoothstep(x: f32) -> f32 { return smoothstep(x) }
    @export fn w_smootherstep(x: f32) -> f32 { return smootherstep(x) }
    @export fn w_lorentz(x: f32) -> f32 { return lorentz(x) }
    @export fn w_abs_i32(x: i32) -> i32 { return abs(x) }
    @export fn w_abs_i64(x: i64) -> i64 { return abs(x) }
    @export fn w_abs_f32(x: f32) -> f32 { return abs(x) }
    @export fn w_abs_f64(x: f64) -> f64 { return abs(x) }

    @verify_freivalds(2, 2, 2)
    @export fn w_matmul_f32(c: f32[2][2], a: f32[2][2], b: f32[2][2]) -> void {
        for i in 0..2 {
            for j in 0..2 {
                let s: f32 = 0.0
                for k in 0..2 {
                    s += a[i, k] * b[k, j]
                }
                c[i, j] = s
            }
        }
    }
    """
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "all_ops.wasm"
        info = xlc.compile_wasm_binary(src, str(wp))
        assert info["imports"] == 0, f"expected 0 imports, got {info}"
        js = f"""
const fs = require('fs');
const bytes = fs.readFileSync({json.dumps(str(wp))});
(async () => {{
  const {{ instance }} = await WebAssembly.instantiate(bytes, {{}});
  const e = instance.exports;
  const out = {{
    atan: e.xl_w_atan(1.0),
    atan_big: e.xl_w_atan(3.5),
    sinh: e.xl_w_sinh(1.2),
    sinh_tiny: e.xl_w_sinh(1e-6),
    cosh: e.xl_w_cosh(1.2),
    asin: e.xl_w_asin(0.5),
    acos: e.xl_w_acos(0.5),
    expm1_tiny: e.xl_w_expm1(1e-8),
    log1p_tiny: e.xl_w_log1p(1e-8),
    erf_1: e.xl_w_erf(1.0),
    erf_3: e.xl_w_erf(3.0),
    erfc_1: e.xl_w_erfc(1.0),
    erfc_5: e.xl_w_erfc(5.0),
    erfc_neg: e.xl_w_erfc(-1.0),
    sin: e.xl_w_sin(1.23456789012345),
    cos: e.xl_w_cos(1.23456789012345),
    tan: e.xl_w_tan(0.75),
    atan2: e.xl_w_atan2(-1.0, -1.0),
    copysign: e.xl_w_copysign(3.0, -1.0),
    pow_neg_int: e.xl_w_pow(-2.0, 3.0),
    pow_neg_even: e.xl_w_pow(-2.0, 2.0),
    pow_neg_half_nan: Number.isNaN(e.xl_w_pow(-2.0, 0.5)),
    pow32_neg_int: e.xl_w_pow32(-2.0, 3.0),
    pow32_neg_half_nan: Number.isNaN(e.xl_w_pow32(-2.0, 0.5)),
    huber: e.xl_w_huber(2.0),
    huber64: e.xl_w_huber64(0.5),
    smoothstep: e.xl_w_smoothstep(0.5),
    smootherstep: e.xl_w_smootherstep(0.5),
    lorentz: e.xl_w_lorentz(0.6),
    abs_i32: e.xl_w_abs_i32(-42),
    abs_i64: e.xl_w_abs_i64(-100000000000n).toString(),
    abs_f32: e.xl_w_abs_f32(-3.5),
    abs_f64: e.xl_w_abs_f64(-3.25),
  }};
  // Smoke-test @verify_freivalds f32 exported fn
  const pc = e.xl_wasm_alloc(16), pa = e.xl_wasm_alloc(16), pb = e.xl_wasm_alloc(16);
  const f32 = new Float32Array(e.memory.buffer);
  f32.set([1, 2, 3, 4], pa / 4);
  f32.set([5, 6, 7, 8], pb / 4);
  e.xl_w_matmul_f32(pc, pa, pb);
  out.matmul = Array.from(f32.subarray(pc / 4, pc / 4 + 4));
  console.log(JSON.stringify(out));
}})();
"""
        r = subprocess.run([node, "-e", js], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        got = json.loads(r.stdout)

        assert math.isclose(got["atan"], math.atan(1.0), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["atan_big"], math.atan(3.5), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["sinh"], math.sinh(1.2), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["sinh_tiny"], math.sinh(1e-6), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["cosh"], math.cosh(1.2), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["asin"], math.asin(0.5), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["acos"], math.acos(0.5), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["expm1_tiny"], math.expm1(1e-8), rel_tol=1e-12, abs_tol=1e-18)
        assert math.isclose(got["log1p_tiny"], math.log1p(1e-8), rel_tol=1e-12, abs_tol=1e-18)
        assert math.isclose(got["erf_1"], math.erf(1.0), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["erf_3"], math.erf(3.0), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["erfc_1"], math.erfc(1.0), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["erfc_5"], math.erfc(5.0), rel_tol=1e-12, abs_tol=1e-22)
        assert math.isclose(got["erfc_neg"], math.erfc(-1.0), rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(got["sin"], math.sin(1.23456789012345), rel_tol=1e-14, abs_tol=1e-14)
        assert math.isclose(got["cos"], math.cos(1.23456789012345), rel_tol=1e-14, abs_tol=1e-14)
        assert math.isclose(got["tan"], math.tan(0.75), rel_tol=1e-14, abs_tol=1e-14)
        assert math.isclose(got["atan2"], math.atan2(-1.0, -1.0), rel_tol=1e-13, abs_tol=1e-14)
        assert got["copysign"] == -3.0
        assert got["pow_neg_int"] == -8.0
        assert got["pow_neg_even"] == 4.0
        assert got["pow_neg_half_nan"] is True
        assert got["pow32_neg_int"] == -8.0
        assert got["pow32_neg_half_nan"] is True
        assert math.isclose(got["huber"], 1.5, rel_tol=1e-6)
        assert math.isclose(got["huber64"], 0.125, rel_tol=1e-14)
        assert math.isclose(got["smoothstep"], 0.5, rel_tol=1e-6)
        assert math.isclose(got["smootherstep"], 0.5, rel_tol=1e-6)
        assert math.isclose(got["lorentz"], 1.25, rel_tol=1e-6)
        assert got["abs_i32"] == 42
        assert got["abs_i64"] == "100000000000"
        assert got["abs_f32"] == 3.5
        assert got["abs_f64"] == 3.25
        assert got["matmul"] == [19.0, 22.0, 43.0, 50.0]
