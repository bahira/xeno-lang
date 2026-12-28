"""Tests for Wave 2 parser multi-error recovery, import diagnostics/shims, and array @prop testing."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import xlc  # noqa: E402
from xlc_core import (  # noqa: E402
    Checker,
    Parser,
    Type,
    XLError,
    check_kernel_property,
    check_xl_properties,
    lex,
    verify_facts_receipt,
)
from xlc_core.parser import parse_all  # noqa: E402
from xlc_core.propcheck import _MAX_ARRAY_ELEMS, _SIMD_TAIL_DIMS, _gen_args_with_arrays, _find_dim_params, _slice_nd  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Parser.peek clamping & Parser.parse_all() multi-error recovery
# ---------------------------------------------------------------------------


def test_parser_peek_clamped_at_eof_and_empty() -> None:
    p = Parser(lex("fn f() -> i32 { return 1 }"))
    eof_tok = p.t[-1]
    assert eof_tok.kind == "eof"
    assert p.peek(10_000) == eof_tok
    assert p.peek(-5) == p.t[0]
    p.i = len(p.t) - 1
    assert p.peek(0) == eof_tok
    assert p.peek(1) == eof_tok
    assert p.peek(99) == eof_tok

    empty_p = Parser([])
    assert empty_p.peek(0).kind == "eof"
    assert empty_p.peek(5).kind == "eof"


def test_parser_parse_still_raises_first_error() -> None:
    src = """
fn bad1(x: ) -> i32 { return 1 }
fn bad2(y: ) -> i32 { return 2 }
"""
    with pytest.raises(XLError) as excinfo:
        Parser(lex(src), file="sample.xl").parse()
    assert excinfo.value.line == 2


def test_parse_all_three_fns_two_syntax_one_type_and_valid_preserved() -> None:
    src = """
fn broken_sig(x: ) -> i32 {
  if x > 0 {
    return 1
  }
  return 0
}

fn broken_body(a: i32) -> i32 {
  let bad: = 42
  return a + 1
}

fn type_err_fn(x: i32) -> i32 {
  return true
}

fn good_sibling(x: i32) -> i32 {
  return x * 3 + 1
}
"""
    prog, parse_errs = parse_all(lex(src), file="multi.xl")
    assert len(parse_errs) == 2
    assert all(e.file == "multi.xl" for e in parse_errs)
    assert parse_errs[0].line == 2
    assert parse_errs[1].line == 10

    decl_names = [d.name for d in prog.decls if isinstance(d, xlc.Fn)]
    assert "broken_body" in decl_names
    assert "type_err_fn" in decl_names
    assert "good_sibling" in decl_names

    ck = Checker(prog)
    type_errs = ck.check_all()
    assert len(type_errs) == 1
    assert type_errs[0].line == 15
    assert "good_sibling" in ck.fns

    all_errs = parse_errs + type_errs
    assert len(all_errs) == 3


def test_parse_all_statement_and_unclosed_block_recovery() -> None:
    src = """
fn incomplete_block(x: i32) -> i32 {
  let a: i32 = x +
  let b: i32 = x * 2
  return b

fn after_unclosed(y: f32) -> f32 {
  let c: f32 = y + 1.0; let bad: = 0; return c
}
"""
    prog, errs = Parser(lex(src), file="unclosed.xl").parse_all()
    # Expects: missing expr after '+', missing '}' before 'fn after_unclosed', missing type in 'let bad: = 0'
    assert len(errs) >= 3
    fn_names = [d.name for d in prog.decls if isinstance(d, xlc.Fn)]
    assert "incomplete_block" in fn_names
    assert "after_unclosed" in fn_names
    ck = Checker(prog)
    type_errs = ck.check_all()
    assert type_errs == []
    assert "after_unclosed" in ck.fns


@pytest.mark.parametrize(
    "garbage",
    [
        "",
        "fn",
        "fn bad(",
        "fn bad(x:",
        "fn bad() {",
        "fn bad() { let x =",
        "fn bad() { let x: i32 = 1 +",
        "@@@",
        "@unknown_attr\nfn ok() -> i32 { return 1 }",
        "{{{",
        "}}}",
        "struct S { x:",
        "const K: =",
        "extern fn f(",
        "import",
        "123 + ) ] } fn ok() -> i32 { return 7 }",
    ],
)
def test_parse_all_never_loops_on_garbage_eof(garbage: str) -> None:
    prog, errs = Parser(lex(garbage), file="fuzz.xl").parse_all()
    assert isinstance(prog, xlc.Program)
    assert isinstance(errs, list)
    if garbage:
        assert len(errs) >= 1
    if "fn ok()" in garbage:
        assert any(isinstance(d, xlc.Fn) and d.name == "ok" for d in prog.decls)


def test_load_modules_parse_errors_recovery() -> None:
    with tempfile.TemporaryDirectory(prefix="xl_load_recover_") as td:
        root = Path(td)
        (root / "helper.xl").write_text(
            "fn h_bad(x: ) -> i32 { return 0 }\n"
            "fn h_ok(x: i32) -> i32 { return x + 10 }\n",
            encoding="utf-8",
        )
        main = root / "main.xl"
        main.write_text(
            "import helper\n"
            "fn m_bad() -> i32 { let z: = 1\n return 0 }\n"
            "fn m_ok(x: i32) -> i32 { return h_ok(x) }\n",
            encoding="utf-8",
        )
        sources: dict[str, str] = {}
        parse_errs: list[XLError] = []
        prog = xlc.load_modules(str(main), sources, parse_errors=parse_errs)
        assert len(parse_errs) == 2
        files = {Path(e.file).name for e in parse_errs if e.file}
        assert files == {"helper.xl", "main.xl"}
        ck = Checker(prog)
        assert ck.check_all() == []
        assert "h_ok" in ck.fns and "m_ok" in ck.fns


# ---------------------------------------------------------------------------
# 2. Import searched-paths diagnostics & self-import forwarding shim
# ---------------------------------------------------------------------------


def test_missing_import_reports_all_searched_paths() -> None:
    with tempfile.TemporaryDirectory(prefix="xl_imp_search_") as td:
        root = Path(td)
        main = root / "main.xl"
        main.write_text("import nope\nfn f() { }\n", encoding="utf-8")
        dir_a = str(root / "a")
        dir_b = str(root / "b")
        sources: dict[str, str] = {}
        with pytest.raises(XLError) as excinfo:
            xlc.load_modules(str(main), sources, include_dirs=[dir_a, dir_b])
        msg = excinfo.value.msg
        assert "cannot import 'nope': not found (searched:" in msg
        assert str(root / "nope.xl") in msg
        assert str(Path(dir_a) / "nope.xl") in msg
        assert str(Path(dir_b) / "nope.xl") in msg
        assert str(xlc.find_lib_dir() / "nope.xl") in msg
        assert excinfo.value.line == 1
        assert excinfo.value.file == str(main)


def test_self_import_forwarding_shim_and_cycle_preservation() -> None:
    with tempfile.TemporaryDirectory(prefix="xl_imp_shim_") as td:
        root = Path(td)
        dir_a = root / "dir_a"
        dir_b = root / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()

        shim = dir_a / "foo.xl"
        shim.write_text("import foo\n", encoding="utf-8")
        target = dir_b / "foo.xl"
        target.write_text(
            "@export\nfn answer() -> i32 { return 42 }\n",
            encoding="utf-8",
        )

        code, manifest, sources = xlc.compile_path(str(shim), include_dirs=[str(dir_b)])
        assert "XL_EXPORT int32_t xl_answer(" in code
        assert [m["name"] for m in manifest] == ["answer"]
        assert str(shim) in sources and str(target) in sources

        # True self-import with no distinct candidate must still report import cycle.
        solo_dir = root / "solo"
        solo_dir.mkdir()
        solo = solo_dir / "s.xl"
        solo.write_text("import s\nfn f() { }\n", encoding="utf-8")
        with pytest.raises(XLError) as excinfo:
            xlc.compile_path(str(solo))
        assert "import cycle: s.xl -> s.xl" in excinfo.value.msg


# ---------------------------------------------------------------------------
# 3. Array & dynamic-shape @prop testing + SIMD-tail shrinking
# ---------------------------------------------------------------------------


def test_prop_checker_allows_arrays_and_rejects_ptrs_structs_strings() -> None:
    ok_src = """
@prop
fn p_static(a: i32[8]) -> bool {
  return a[0] == a[0]
}

@prop
fn p_dyn1d(x: f32[n], n: usize) -> bool {
  return n == n
}

@prop
fn p_dyn2d(mat: f32[m][n], m: usize, n: usize) -> bool {
  return m + n >= m
}
"""
    code, _manifest = xlc.compile_source(ok_src)
    assert "XL_EXPORT bool xl_p_static(" in code
    assert "XL_EXPORT bool xl_p_dyn1d(" in code
    assert "XL_EXPORT bool xl_p_dyn2d(" in code

    bad_cases = [
        "@prop\nfn p(x: &f32) -> bool { return true }\n",
        "@prop\nfn p(x: &f32[4]) -> bool { return x[0] == x[0] }\n",
        "struct S { v: f32 }\n@prop\nfn p(s: S) -> bool { return s.v == s.v }\n",
        "struct S { v: f32 }\n@prop\nfn p(s: S[4]) -> bool { return s[0].v == s[0].v }\n",
        "@prop\nfn p(s: str) -> bool { return str_len(s) >= 0 }\n",
        "@prop\nfn p(v: view1d<f32>) -> bool { return true }\n",
    ]
    for bad in bad_cases:
        with pytest.raises(XLError):
            xlc.compile_source(bad)


def test_simd_tail_generation_and_256_elem_cap_and_nd_slicing() -> None:
    import random

    # 1D dynamic array hits all SIMD-tail sizes in first 15 trials
    p1d = [("x", Type("f32", ("n",))), ("n", Type("usize"))]
    dm1 = _find_dim_params(p1d)
    rng = random.Random(123)
    seen_dims = []
    for t in range(len(_SIMD_TAIL_DIMS)):
        args = _gen_args_with_arrays(p1d, dm1, rng, t)
        seen_dims.append(args[1])
        assert len(args[0]) == args[1]
        assert len(args[0]) <= _MAX_ARRAY_ELEMS
    assert tuple(seen_dims) == _SIMD_TAIL_DIMS

    # 2D dynamic array & square 2D array strictly obey <= 256 total elements
    for params in (
        [("mat", Type("f32", ("m", "n"))), ("m", Type("usize")), ("n", Type("usize"))],
        [("sq", Type("f32", ("n", "n"))), ("n", Type("usize"))],
        [("mix", Type("f32", ("m", 8))), ("m", Type("usize"))],
    ):
        dm = _find_dim_params(params)
        rng2 = random.Random(999)
        for t in range(80):
            args = _gen_args_with_arrays(params, dm, rng2, t)
            assert len(args[0]) <= _MAX_ARRAY_ELEMS

    # 2D row-major slicing preserves exact (r, c) coordinates
    flat_3x4 = [r * 10 + c for r in range(3) for c in range(4)]
    sliced = _slice_nd(flat_3x4, (3, 4), (2, 2))
    assert sliced == [0, 1, 10, 11]
    assert _slice_nd(flat_3x4, (3, 4), (0, 4)) == []
    assert _slice_nd(flat_3x4, (3, 4), (3, 0)) == []


def test_prop_dynamic_1d_axpy_2d_static_and_mutating_pass() -> None:
    src = """
@prop
fn p_axpy(x: f32[n], y: f32[n], a: f32, n: usize) -> bool {
  let acc: f64 = 0.0
  let ref_acc: f64 = 0.0
  for i in 0..n {
    let v: f32 = a * x[i] + y[i]
    acc += f64(v)
    ref_acc += f64(a * x[i] + y[i])
  }
  return acc == ref_acc
}

@prop
fn p_mat2d(mat: f32[m][n], m: usize, n: usize) -> bool {
  let s1: f64 = 0.0
  let s2: f64 = 0.0
  for r in 0..m {
    for c in 0..n {
      s1 += f64(mat[r, c])
      s2 += f64(mat[r, c])
    }
  }
  return s1 == s2
}

@prop
fn p_static_i32(a: i32[8]) -> bool {
  let s: i64 = 0
  let s2: i64 = 0
  for i in 0..8 {
    s += i64(a[i])
    s2 += i64(a[7 - i])
  }
  return s == s2
}

@prop
fn p_mut_inplace(x: f32[n], n: usize) -> bool {
  for i in 0..n {
    let old: f32 = x[i]
    x[i] = old + 1.0
    if x[i] != old + 1.0 {
      return false
    }
  }
  return true
}
"""
    rep = check_xl_properties(xlc, src, runs=80, seed=20261228, bounds_check=True)
    assert rep["status"] == "PASS", rep
    assert rep["passed_props"] == 4
    assert rep["failed_props"] == 0
    assert verify_facts_receipt(rep)["valid"]


def test_prop_simd_tail_bug_shrinks_to_n9_and_zeros_prefix() -> None:
    src = """
@prop
fn p_tail9_bug(x: f32[n], n: usize) -> bool {
  if n >= 9 && x[8] > 5.0 {
    return false
  }
  return true
}
"""
    rep = check_xl_properties(xlc, src, runs=200, seed=20261228, bounds_check=True)
    assert rep["status"] == "FAIL", rep
    assert rep["schema"] == "xlc.propcheck.v1"
    assert verify_facts_receipt(rep)["valid"]

    # Must serialize cleanly as JSON with arrays as lists
    encoded = json.dumps(rep)
    decoded = json.loads(encoded)
    assert verify_facts_receipt(decoded)["valid"]

    r = decoded["results"][0]
    assert r["name"] == "p_tail9_bug"
    assert r["status"] == "FAIL"
    assert r["replay_reproduces"] is True
    assert r["shrink_steps"] <= 512

    min_x, min_n = r["minimal_counterexample"]
    assert isinstance(min_x, list)
    assert min_n == 9
    assert len(min_x) == 9
    assert all(v == 0.0 for v in min_x[:8]), f"expected x[0..7]==0.0, got {min_x}"
    assert min_x[8] > 5.0
    assert min_x[8] <= 5.5


def test_prop_2d_static_and_mutating_shrinking_reproduce() -> None:
    src = """
@prop
fn p_2d_corner(mat: f32[m][n], m: usize, n: usize) -> bool {
  if m >= 2 && n >= 3 && mat[1, 2] > 4.0 {
    return false
  }
  return true
}

@prop
fn p_static_fail(a: i32[8]) -> bool {
  if a[5] > 10 {
    return false
  }
  return true
}

@prop
fn p_mut_fail(x: f32[n], n: usize) -> bool {
  for i in 0..n {
    x[i] = x[i] + 2.0
  }
  if n >= 4 && x[3] > 12.0 {
    return false
  }
  return true
}
"""
    rep = check_xl_properties(xlc, src, runs=250, seed=20261228, bounds_check=True)
    assert rep["status"] == "FAIL", rep
    assert verify_facts_receipt(rep)["valid"]
    by_name = {r["name"]: r for r in rep["results"]}

    r2d = by_name["p_2d_corner"]
    assert r2d["status"] == "FAIL"
    assert r2d["replay_reproduces"] is True
    mat, m, n = r2d["minimal_counterexample"]
    assert (m, n) == (2, 3)
    assert len(mat) == 6
    assert all(v == 0.0 for v in mat[:5]), mat
    assert mat[5] > 4.0

    rstat = by_name["p_static_fail"]
    assert rstat["status"] == "FAIL"
    assert rstat["replay_reproduces"] is True
    (arr,) = rstat["minimal_counterexample"]
    assert len(arr) == 8
    assert arr == [0, 0, 0, 0, 0, 11, 0, 0]

    rmut = by_name["p_mut_fail"]
    assert rmut["status"] == "FAIL"
    assert rmut["replay_reproduces"] is True
    mx, mn = rmut["minimal_counterexample"]
    assert mn == 4
    assert len(mx) == 4
    assert all(v == 0.0 for v in mx[:3]), mx
    # Input value before in-place `+ 2.0` must be > 10.0 so replay reproduces!
    assert mx[3] > 10.0
    assert mx[3] <= 10.5


def test_check_kernel_property_scalar_backwards_compat() -> None:
    def fake_kernel(x: object, y: object) -> int:
        xv = x.value if hasattr(x, "value") else int(x)
        yv = y.value if hasattr(y, "value") else int(y)
        return xv + yv

    res_pass = check_kernel_property(
        fake_kernel,
        ["i32", "i32"],
        lambda a, b, out: out == a + b,
        runs=50,
        seed=7,
        name="scalar_add",
    )
    assert res_pass["status"] == "PASS"

    res_fail = check_kernel_property(
        fake_kernel,
        ["i32", "i32"],
        lambda _a, _b, out: out <= 50,
        runs=100,
        seed=7,
        name="scalar_cap",
    )
    assert res_fail["status"] == "FAIL"
    assert res_fail["replay_reproduces"] is True
    assert sum(res_fail["minimal_counterexample"]) == 51
