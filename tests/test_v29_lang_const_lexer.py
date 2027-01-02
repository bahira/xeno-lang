# SPDX-License-Identifier: MIT
"""Tests for XL v2.9 N007 (lexer separators/binary), M003 (eval_const),
N005 (static_assert), and IM003 (@proof Lean theorem binding)."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import xlc  # noqa: E402
from xlc_core.ast_nodes import StaticAssert, XLError  # noqa: E402
from xlc_core.checker import Checker  # noqa: E402
from xlc_core.codegen_c import _checker_only_facts, generate_with_facts  # noqa: E402
from xlc_core.lexer import lex  # noqa: E402
from xlc_core.parser import Parser  # noqa: E402
from xlc_core.paths import find_proofs_dir  # noqa: E402


# ---- N007: Lexer digit separators & binary literals -----------------------

def _num_vals(src: str) -> list[str]:
    return [t.val for t in lex(src) if t.kind == "num"]


def test_n007_valid_separators_and_binary():
    assert _num_vals("1_000_000") == ["1000000"]
    assert _num_vals("1_000.5_0") == ["1000.50"]
    assert _num_vals("1_0e1_0") == ["10e10"]
    assert _num_vals("1_0E-1_0") == ["10E-10"]
    assert _num_vals("1_0e+2_0") == ["10e+20"]
    assert _num_vals("0xFF_00") == ["0xFF00"]
    assert _num_vals("0Xab_cd") == ["0Xabcd"]
    assert _num_vals("0b1010_0101") == ["165"]
    assert _num_vals("0B1111") == ["15"]
    assert _num_vals("0b0") == ["0"]
    # Range syntax with binary and underscore literals
    toks = [(t.kind, t.val) for t in lex("0b0..0b10_0")]
    assert toks == [("num", "0"), ("punct", ".."), ("num", "4"), ("eof", "")]
    # Untouched decimal/hex remain byte-identical
    assert _num_vals("42 0 123.45 1e5 0xFF 0X00 0xDeadBeef") == [
        "42", "0", "123.45", "1e5", "0xFF", "0X00", "0xDeadBeef",
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "0b",
        "0B",
        "0b2",
        "0b102",
        "0b1a",
        "0x_1",
        "0x1_",
        "0x1__0",
        "0b_1",
        "0b1_",
        "0b1__0",
        "1__0",
        "1_",
        "1_.0",
        "1._0",
        "1.0_",
        "1e_1",
        "1e1_",
        "1e1__0",
    ],
)
def test_n007_rejects_invalid_literals(bad: str):
    with pytest.raises(XLError) as exc:
        lex(bad)
    assert exc.value.line == 1
    assert exc.value.col == 1


def test_n007_compiles_c_and_wasm():
    src = """
    const MASK: u32 = 0b1010_0101
    const HI: u32 = 0xFF_00
    const MILLION: i32 = 1_000_000
    @export fn f(x: u32) -> u32 {
        let a: f64 = 1_000.5_0 + 1_0e1_0
        return (x & MASK) | (HI & 0B1111_0000_0000) | u32(a > 0.0 ? 0 : MILLION)
    }
    """
    c_code, _, _ = generate_with_facts(Parser(lex(src)).parse(), target="c")
    assert "0b" not in c_code and "0B" not in c_code
    assert "1_000" not in c_code
    w_code, _, _ = generate_with_facts(Parser(lex(src)).parse(), target="wasm")
    assert "0b" not in w_code and "1_000" not in w_code


# ---- M003: Extended eval_const --------------------------------------------

def _eval_const_src(expr_src: str, extra_decls: str = ""):
    src = f"{extra_decls}\nconst _T: i64 = 0\n"
    prog = Parser(lex(src)).parse()
    ck = Checker(prog)
    ck.check()
    node = Parser(lex(expr_src)).parse_expr()
    return ck.eval_const(node)


def test_m003_eval_const_ops_and_short_circuit():
    assert _eval_const_src("true ? 10 : 20") == 10
    assert _eval_const_src("false ? 10 : 20") == 20
    # Short-circuit prevents division by zero in untaken branch
    assert _eval_const_src("(1 == 0) ? (10 / 0) : 7") == 7
    assert _eval_const_src("false && (10 / 0 == 0)") is False
    assert _eval_const_src("true || (10 / 0 == 0)") is True
    # Unary
    assert _eval_const_src("~0") == -1
    assert _eval_const_src("!false") is True
    assert _eval_const_src("!true") is False
    assert _eval_const_src("!0") is True
    assert _eval_const_src("!5") is False
    assert _eval_const_src("+5") == 5
    assert _eval_const_src("-5") == -5
    # Bitwise and shifts
    assert _eval_const_src("0b1100 & 0b1010") == 0b1000
    assert _eval_const_src("0b1100 | 0b1010") == 0b1110
    assert _eval_const_src("0b1100 ^ 0b1010") == 0b0110
    assert _eval_const_src("1 << 10") == 1024
    assert _eval_const_src("1024 >> 3") == 128
    # Comparisons
    assert _eval_const_src("3 < 4") is True
    assert _eval_const_src("4 <= 4") is True
    assert _eval_const_src("5 > 4") is True
    assert _eval_const_src("5 >= 6") is False
    assert _eval_const_src("7 == 7") is True
    assert _eval_const_src("7 != 8") is True
    assert _eval_const_src("true == true") is True
    assert _eval_const_src("true != false") is True
    # Logical
    assert _eval_const_src("true && true") is True
    assert _eval_const_src("true && false") is False
    assert _eval_const_src("false || true") is True
    assert _eval_const_src("false || false") is False


def test_m003_eval_const_shift_guards_and_casts():
    for bad_shift in ("1 << -1", "1 >> -1", "1 << 64", "1 >> 64", "i32(1) << 32", "u32(1) >> 32"):
        with pytest.raises(XLError, match="shift count"):
            _eval_const_src(bad_shift)
    # Explicit scalar casts
    assert _eval_const_src("u32(-1)") == 0xFFFFFFFF
    assert _eval_const_src("i32(0xFFFFFFFF)") == -1
    assert _eval_const_src("i32(3.9)") == 3
    assert _eval_const_src("i32(-3.9)") == -3
    assert _eval_const_src("u64(-1)") == 0xFFFFFFFFFFFFFFFF
    assert _eval_const_src("usize(-1)") == 0xFFFFFFFFFFFFFFFF
    assert _eval_const_src("i64(0xFFFFFFFFFFFFFFFF)") == -1
    f32_val = _eval_const_src("f32(1.5)")
    assert isinstance(f32_val, float) and f32_val == 1.5
    f64_val = _eval_const_src("f64(7)")
    assert isinstance(f64_val, float) and f64_val == 7.0
    # f32 rounding differs from f64
    assert _eval_const_src("f32(0.1)") != 0.1
    assert _eval_const_src("f64(0.1)") == 0.1
    # Bool vs int equality rejected
    with pytest.raises(XLError):
        _eval_const_src("true == 1")


# ---- N005: static_assert --------------------------------------------------

def test_n005_static_assert_top_level_and_fn_body():
    src = """
    static_assert(N == 16 && (N & (N - 1)) == 0, "N must be 16 pow2")
    const N: usize = 16
    @export fn f(x: i32) -> i32 {
        static_assert(N >= 8, "need at least 8");
        static_assert(true ? (0b1010 == 10) : false, "ternary ok")
        return x + i32(N)
    }
    """
    prog = Parser(lex(src)).parse()
    assert isinstance(prog.decls[0], StaticAssert)
    assert isinstance(prog.decls[2].body.stmts[0], StaticAssert)
    code, _, _ = generate_with_facts(prog, target="c")
    assert "static_assert" not in code
    # Also works per generic specialization
    gsrc = """
    fn ok<M: usize>(x: f32[M]) -> f32 {
        static_assert(M % 4 == 0, "M multiple of 4")
        return x[0]
    }
    @export fn call_ok(x: f32[8]) -> f32 { return ok(x) }
    """
    generate_with_facts(Parser(lex(gsrc)).parse(), target="c")


def test_n005_static_assert_failures():
    bad_cases = [
        ('static_assert(1 == 2, "math broke")', "static_assert failed: math broke"),
        ('@export fn f(x: i32) -> i32 { static_assert(x > 0, "runtime var") return x }',
         "static_assert failed: runtime var"),
        ('fn g<M: usize>(x: f32[M]) -> f32 { static_assert(M == 4, "bad M") return x[0] }\n'
         '@export fn c(x: f32[8]) -> f32 { return g(x) }',
         "static_assert failed: bad M"),
    ]
    for src, expected in bad_cases:
        with pytest.raises(XLError, match=re.escape(expected)) as exc:
            xlc.compile_source(src)
        assert exc.value.line is not None and exc.value.line >= 1


# ---- IM003: @proof("TheoremName") -----------------------------------------

def _expected_thm_sha256(name: str) -> str:
    lean_text = (find_proofs_dir() / "XenoMind.lean").read_text(encoding="utf-8")
    lines = lean_text.splitlines()
    decl_re = re.compile(
        r"^(?:(?:private|protected|noncomputable)\s+)?"
        r"(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|section|namespace|end)\b"
        r"|^/-!|^/--"
    )
    for i, line in enumerate(lines):
        if re.match(rf"^theorem\s+{re.escape(name)}\b", line):
            j = i + 1
            while j < len(lines) and not decl_re.match(lines[j]):
                j += 1
            while j > i + 1 and not lines[j - 1].strip():
                j -= 1
            block = "\n".join(lines[i:j]) + "\n"
            return hashlib.sha256(block.encode("utf-8")).hexdigest()
    raise AssertionError(f"theorem {name} not found")


def test_im003_proof_attr_valid_and_facts():
    src = """
    @export
    @proof("cauchy_schwarz_list")
    fn bounded_dot(x: f32) -> f32 {
        return x * x
    }

    @export
    fn plain(x: i32) -> i32 { return x }
    """
    prog = Parser(lex(src)).parse()
    _, _, facts = generate_with_facts(prog, target="c")
    assert facts["schema"] == "xlc.facts.v1"
    by_name = {f["name"]: f for f in facts["functions"]}
    want_sha = _expected_thm_sha256("cauchy_schwarz_list")
    assert by_name["bounded_dot"]["proofs"] == [{
        "theorem": "cauchy_schwarz_list",
        "file": "proofs/XenoMind.lean",
        "lean_sha256": want_sha,
    }]
    assert by_name["plain"]["proofs"] == []

    # Check _checker_only_facts path (GPU targets)
    prog2 = Parser(lex(src)).parse()
    ck = Checker(prog2)
    ck.check()
    gpu_facts = _checker_only_facts(prog2, ck, target="cuda")
    gpu_by_name = {f["name"]: f for f in gpu_facts["functions"]}
    assert gpu_by_name["bounded_dot"]["proofs"] == [{
        "theorem": "cauchy_schwarz_list",
        "file": "proofs/XenoMind.lean",
        "lean_sha256": want_sha,
    }]


def test_im003_proof_attr_rejects_invalid():
    for bad in [
        '@proof("does_not_exist_theorem_xyz") @export fn f() -> i32 { return 0 }',
        '@proof("sq_sub_expand") @export fn f() -> i32 { return 0 }',  # private theorem
        '@proof() @export fn f() -> i32 { return 0 }',
        '@proof("a", "b") @export fn f() -> i32 { return 0 }',
        '@proof(123) @export fn f() -> i32 { return 0 }',
        '@proof("sq_nonneg") struct S { x: f32 }',
    ]:
        with pytest.raises(XLError):
            xlc.compile_source(bad)
