"""v2.2 tests for xlc fmt, xlc bench, CLI diagnostics/-I GPU forwarding, safe JS/TS WASM bindings, and xlc.jit(Path)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402
import xlc_core  # noqa: E402
from xlc_core import (  # noqa: E402
    bench_xl_program,
    bindings,
    facts,
    format_document,
)


def _run_xlc(*args: str, input_text: str | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "xlc.py"), *args],
        input=input_text,
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd is not None else None,
    )


def test_xlc_core_exports():
    assert "format_document" in xlc_core.__all__
    assert "bench_xl_program" in xlc_core.__all__
    assert callable(xlc_core.format_document)
    assert callable(xlc_core.bench_xl_program)


def test_xlc_fmt_check_diff_write_idempotent_comments_strings_and_stdlib(tmp_path: Path):
    messy = (
        "\n\n"
        "fn f(x: f32) -> f32 {   \n"
        "// keep comment  \n"
        "/* multi\n"
        "   line { block } */\n"
        'let s: str = "  { not_a_brace }  "\n'
        "    return x\n\n\n"
        "  }\n\n"
    )
    # Direct API: default indent=4, idempotent, comment/string preserving
    f4 = format_document(messy)
    assert "// keep comment" in f4
    assert "/* multi\n   line { block } */" in f4
    assert '    let s: str = "  { not_a_brace }  "' in f4
    assert "    return x" in f4
    assert f4.startswith("fn f(")
    assert f4.endswith("}\n")
    assert format_document(f4) == f4

    # LSP compatibility: tab_size=2 matches test_v21_lsp_vscode.py semantics
    f2 = format_document(messy, tab_size=2, insert_spaces=True)
    assert '  let s: str = "  { not_a_brace }  "' in f2
    assert "  return x" in f2
    assert format_document(f2, tab_size=2, insert_spaces=True) == f2

    # CLI: --check, --diff, --write, stdin '-'
    sample = tmp_path / "messy.xl"
    sample.write_text(messy, encoding="utf-8")

    r_chk = _run_xlc("fmt", str(sample), "--check")
    assert r_chk.returncode == 1
    assert sample.read_text(encoding="utf-8") == messy  # unchanged by --check

    r_diff = _run_xlc("fmt", str(sample), "--diff")
    assert r_diff.returncode == 0
    assert "--- a/" in r_diff.stdout and "+++ b/" in r_diff.stdout
    assert sample.read_text(encoding="utf-8") == messy  # unchanged by --diff

    r_chk_diff = _run_xlc("fmt", str(sample), "--check", "--diff")
    assert r_chk_diff.returncode == 1
    assert "--- a/" in r_chk_diff.stdout

    r_write = _run_xlc("fmt", str(sample), "--write")
    assert r_write.returncode == 0, r_write.stderr
    assert sample.read_text(encoding="utf-8") == f4

    r_chk2 = _run_xlc("fmt", str(sample), "--check")
    assert r_chk2.returncode == 0, r_chk2.stderr
    r_diff2 = _run_xlc("fmt", str(sample), "--diff")
    assert r_diff2.returncode == 0 and r_diff2.stdout == ""

    # Custom --indent 2 and stdin '-'
    r_stdin = _run_xlc("fmt", "-", "--indent", "2", input_text=messy)
    assert r_stdin.returncode == 0, r_stdin.stderr
    assert r_stdin.stdout == f2
    assert _run_xlc("fmt", "-", "--check", input_text=messy).returncode == 1
    assert _run_xlc("fmt", "-", "--check", input_text=f4).returncode == 0

    # Every lib/*.xl formatted into temp copy is idempotent and still passes `xlc check`
    lib_dir = ROOT / "lib"
    lib_files = sorted(lib_dir.glob("*.xl"))
    assert lib_files, "expected stdlib .xl files in lib/"
    fmt_dir = tmp_path / "fmt_lib"
    fmt_dir.mkdir()
    for lf in lib_files:
        orig = lf.read_text(encoding="utf-8")
        fmtd = format_document(orig)
        assert format_document(fmtd) == fmtd, f"formatter not idempotent on {lf.name}"
        copy_path = fmt_dir / lf.name
        copy_path.write_text(fmtd, encoding="utf-8")
    for lf in lib_files:
        copy_path = fmt_dir / lf.name
        rc = _run_xlc("check", str(copy_path), "-I", str(fmt_dir))
        assert rc.returncode == 0, f"formatted {lf.name} failed xlc check:\n{rc.stderr}"


def test_xlc_bench_dynamic_saxpy_static_and_receipt(tmp_path: Path):
    saxpy_xl = tmp_path / "saxpy_bench.xl"
    saxpy_xl.write_text(
        "@export\n"
        "fn saxpy(out: f32[n], x: f32[n], y: f32[n], a: f32, n: usize) -> void {\n"
        "    for i in 0..n {\n"
        "        out[i] = a * x[i] + y[i]\n"
        "    }\n"
        "}\n"
        "@export\n"
        "fn dot_static(a: f32[256], b: f32[256]) -> f32 {\n"
        "    let s: f32 = 0.0\n"
        "    for i in 0..256 {\n"
        "        s += a[i] * b[i]\n"
        "    }\n"
        "    return s\n"
        "}\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "saxpy_bench.json"
    r = _run_xlc(
        "bench",
        str(saxpy_xl),
        "--dim",
        "n=4096",
        "--warmup",
        "10",
        "--iters",
        "50",
        "--json",
        str(out_json),
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert "saxpy" in r.stdout and "n=4096" in r.stdout and "GB/s" in r.stdout

    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["schema"] == "xlc.bench.v1"
    assert rep["function"] == "saxpy"
    assert rep["dims"] == {"n": 4096}
    assert rep["iters"] == 50
    assert rep["bytes_per_call"] == 3 * 4096 * 4
    assert 0.0 < rep["min_ns"] <= rep["median_ns"] <= rep["p95_ns"]
    assert rep["gb_per_s"] > 0.0
    assert rep["vectorized_loops"] >= 1
    assert rep["simd"]["vectorized_loops"] >= 1
    assert facts.verify_facts_receipt(rep)["valid"] is True

    # Tampered receipt fails verification
    tampered = dict(rep)
    tampered["median_ns"] = 1.0
    assert facts.verify_facts_receipt(tampered)["valid"] is False

    # Direct Python API on static non-void kernel with --bounds-check
    rep2 = bench_xl_program(
        saxpy_xl,
        fn_name="dot_static",
        warmup=5,
        iters=30,
        bounds_check=True,
    )
    assert rep2["function"] == "dot_static"
    assert rep2["bounds_check"] is True
    assert 0.0 < rep2["min_ns"] <= rep2["median_ns"] <= rep2["p95_ns"]
    assert rep2["bytes_per_call"] == 2 * 256 * 4
    assert facts.verify_facts_receipt(rep2)["valid"] is True


def test_js_wasm_safe_live_views_grow_2d_bool_readonly_and_i64(tmp_path: Path):
    ok_w, why = xlc.has_wasm_toolchain()
    node = shutil.which("node")
    if not ok_w or not node:
        pytest.skip(f"wasm32/node unavailable: {why}")

    src = """
    @export
    fn add2(out: f32[n], x: f32[n], y: f32[n], n: usize) -> void {
        for i in 0..n {
            out[i] = x[i] + y[i]
        }
    }

    @export
    fn scale2d(out: f32[m][n], inp: f32[m][n], s: f32, m: usize, n: usize) -> void {
        for r in 0..m {
            for c in 0..n {
                out[r, c] = inp[r, c] * s
            }
        }
    }

    @export
    fn add1_bool(out: f32[n], inp: f32[n], n: usize) -> bool {
        for i in 0..n {
            out[i] = inp[i] + 1.0
        }
        return true
    }

    @export
    fn sum_i64(out: i64[n], inp: i64[n], add: i64, n: usize) -> i64 {
        let s: i64 = 0
        for i in 0..n {
            let v: i64 = inp[i] + add
            out[i] = v
            s += v
        }
        return s
    }

    @export
    fn double_u64(out: u64[n], inp: u64[n], n: usize) -> void {
        for i in 0..n {
            out[i] = inp[i] * 2
        }
    }
    """
    xl_f = tmp_path / "safe_js.xl"
    xl_f.write_text(src, encoding="utf-8")
    out_dir = tmp_path / "js_out"
    prog = xlc.Parser(xlc.lex(src), file=str(xl_f)).parse()
    res = bindings.build_artifacts(prog, str(xl_f), "js", str(out_dir))
    assert res["imports"] == 0

    mjs_uri = (out_dir / "safe_js.mjs").as_uri()
    script = f"""
import {{ loadModule }} from {json.dumps(mjs_uri)};
const m = await loadModule();

// 1. Live view backed by exp.memory.buffer must not be clobbered by xl_wasm_reset()
m.reset();
const pY = m.alloc(Float32Array, 4);
const liveY = m.view(Float32Array, pY, 4);
liveY.set([100, 200, 300, 400]);
const out1 = new Float32Array(4);
m.add2(out1, new Float32Array([1, 2, 3, 4]), liveY, 4);
if (JSON.stringify(Array.from(out1)) !== '[101,202,303,404]') {{
  throw new Error('live view clobbered: ' + Array.from(out1));
}}

// 2. memory.grow() stress with live WASM view input
const memBefore = m.memory.buffer.byteLength;
const N = 32768; // 128 KiB per array -> multiple 64 KiB WASM pages
m.reset();
const pBigY = m.alloc(Float32Array, N);
const liveBigY = m.view(Float32Array, pBigY, N);
const bigX = new Float32Array(N);
for (let i = 0; i < N; i++) {{
  bigX[i] = i;
  liveBigY[i] = 1000 + i;
}}
const bigOut = new Float32Array(N);
m.add2(bigOut, bigX, liveBigY);
const memAfter = m.memory.buffer.byteLength;
if (memAfter <= memBefore) {{
  throw new Error(`expected memory.grow(): before=${{memBefore}} after=${{memAfter}}`);
}}
if (bigOut[0] !== 1000 || bigOut[1234] !== 3468 || bigOut[N - 1] !== 1000 + 2 * (N - 1)) {{
  throw new Error('memory.grow stress mismatch: ' + [bigOut[0], bigOut[1234], bigOut[N - 1]]);
}}

// 3. 2D nested JS arrays (auto-alloc and nested in-place writeback) + ragged rejection
const r2d = m.scale2d(null, [[1, 2, 3], [4, 5, 6]], 2.0);
if (JSON.stringify(Array.from(r2d)) !== '[2,4,6,8,10,12]') {{
  throw new Error('2d nested auto-alloc failed: ' + Array.from(r2d));
}}
const dst2d = [[0, 0, 0], [0, 0, 0]];
m.scale2d(dst2d, [[1, 2, 3], [4, 5, 6]], 3.0);
if (JSON.stringify(dst2d) !== '[[3,6,9],[12,15,18]]') {{
  throw new Error('2d nested writeback failed: ' + JSON.stringify(dst2d));
}}
let raggedThrew = false;
try {{ m.scale2d(null, [[1, 2], [3]], 2.0); }} catch (e) {{ raggedThrew = e instanceof RangeError; }}
if (!raggedThrew) throw new Error('expected RangeError on ragged 2d array');

// 4. Flat TypedArray with missing-dim division (both missing m and missing n)
const rFlatM = m.scale2d(null, new Float32Array([1, 2, 3, 4, 5, 6]), 2.0, undefined, 3);
if (JSON.stringify(Array.from(rFlatM)) !== '[2,4,6,8,10,12]') {{
  throw new Error('flat 2d missing-m failed: ' + Array.from(rFlatM));
}}
const rFlatN = m.scale2d(null, new Float32Array([1, 2, 3, 4, 5, 6]), 2.0, 2, undefined);
if (JSON.stringify(Array.from(rFlatN)) !== '[2,4,6,8,10,12]') {{
  throw new Error('flat 2d missing-n failed: ' + Array.from(rFlatN));
}}
let badDivThrew = false;
try {{ m.scale2d(null, new Float32Array(5), 2.0, undefined, 3); }} catch (e) {{ badDivThrew = e instanceof RangeError; }}
if (!badDivThrew) throw new Error('expected RangeError on non-divisible flat array');

// 5. bool return + auto-allocated buffer returns [true, Float32Array] (Boolean, not integer 1)
const boolTuple = m.add1_bool(null, new Float32Array([10, 20, 30]));
if (boolTuple[0] !== true || typeof boolTuple[0] !== 'boolean') {{
  throw new Error('expected boolean true in tuple, got: ' + typeof boolTuple[0] + ' ' + boolTuple[0]);
}}
if (JSON.stringify(Array.from(boolTuple[1])) !== '[11,21,31]') {{
  throw new Error('bool tuple buf mismatch: ' + Array.from(boolTuple[1]));
}}
const dstB = new Float32Array(3);
const boolDirect = m.add1_bool(dstB, new Float32Array([1, 2, 3]));
if (boolDirect !== true || typeof boolDirect !== 'boolean') {{
  throw new Error('expected boolean true directly, got: ' + typeof boolDirect);
}}

// 6. Read-only inputs are never written back
const roFrozen = Object.freeze([1, 2, 3, 4]);
const roPoison = new Float32Array([10, 20, 30, 40]);
Object.defineProperty(roPoison, 'set', {{
  value() {{ throw new Error('read-only TypedArray was written back!'); }}
}});
const roOut = new Float32Array(4);
m.add2(roOut, roFrozen, roPoison);
if (JSON.stringify(Array.from(roOut)) !== '[11,22,33,44]') {{
  throw new Error('read-only test output mismatch: ' + Array.from(roOut));
}}

// 7. i64 / u64 JS number[] and bigint[] coercion
const [tot64, out64] = m.sum_i64(null, [1, 2, 3, 4], 10);
if (tot64 !== 50n || JSON.stringify(Array.from(out64, String)) !== '["11","12","13","14"]') {{
  throw new Error('i64 coercion failed: ' + tot64 + ' ' + Array.from(out64));
}}
const outU64 = m.double_u64(null, [5, 10n]);
if (JSON.stringify(Array.from(outU64, String)) !== '["10","20"]') {{
  throw new Error('u64 coercion failed: ' + Array.from(outU64));
}}

console.log('ALL_JS_WASM_OK');
"""
    nr = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
    assert nr.returncode == 0, f"Node failed:\nSTDOUT:\n{nr.stdout}\nSTDERR:\n{nr.stderr}"
    assert "ALL_JS_WASM_OK" in nr.stdout


def test_jit_path_relative_import_cache_invalidation_and_inline_no_tempdir(tmp_path: Path):
    proj = tmp_path / "proj"
    proj.mkdir()
    cache = tmp_path / "cache"

    helper = proj / "helper_rel.xl"
    helper.write_text("fn offset() -> i32 { return 11 }\n", encoding="utf-8")
    main_xl = proj / "main.xl"
    main_xl.write_text(
        "import helper_rel\n"
        "@export\n"
        "fn compute(x: i32) -> i32 { return x + offset() }\n",
        encoding="utf-8",
    )

    # Path object resolves relative import against main_xl.parent with zero temp probe dir
    with mock.patch("xlc_core.jit.tempfile.TemporaryDirectory", side_effect=AssertionError("unexpected probe tempdir")):
        mod1 = xlc.jit(main_xl, cache_dir=cache, line_directives=True)
        assert mod1.compute(5) == 16

        # Single-line *.xl string path works too
        fn_str = xlc.jit(str(main_xl), fn="compute", cache_dir=cache)
        assert fn_str(5) == 16

    # Real path preserved in #line directives inside generated C
    c_files = list(cache.glob("*/*.c"))
    assert c_files and any(main_xl.name in cf.read_text(encoding="utf-8") for cf in c_files)

    # Mutating relative imported helper invalidates cache
    helper.write_text("fn offset() -> i32 { return 99 }\n", encoding="utf-8")
    mod2 = xlc.jit(main_xl, cache_dir=cache)
    assert mod2.compute(5) == 104

    # Real path preserved in XLError.file on parse/type errors
    bad_xl = proj / "broken.xl"
    bad_xl.write_text("@export fn bad() -> i32 { return missing_sym }\n", encoding="utf-8")
    with pytest.raises(xlc.XLError) as ei:
        xlc.jit(bad_xl, cache_dir=cache)
    assert ei.value.file == str(bad_xl.resolve())

    # Inline source with no imports skips TemporaryDirectory completely (cold & warm)
    inline_src = "@export fn dbl(x: i32) -> i32 { return x * 2 }\n"
    with mock.patch("xlc_core.jit.tempfile.TemporaryDirectory", side_effect=AssertionError("unexpected tempdir")):
        f_cold = xlc.jit(inline_src, fn="dbl", cache_dir=cache)
        f_warm = xlc.jit(inline_src, fn="dbl", cache_dir=cache)
        assert f_cold(21) == 42 and f_warm(21) == 42


def test_cli_check_multi_error_syntax_and_type(tmp_path: Path):
    bad = tmp_path / "multi.xl"
    bad.write_text(
        "fn a( -> i32 { return 1 }\n"
        "fn b( -> i32 { return 2 }\n"
        "fn c() -> i32 { return undef_ident_xyz }\n",
        encoding="utf-8",
    )
    r = _run_xlc("check", str(bad))
    assert r.returncode == 1
    assert "undef_ident_xyz" in r.stderr, r.stderr
    # All 3 errors reported with file:line:col and carets
    hits = re.findall(rf"xlc: error: {re.escape(bad.name)}:(\d+):\d+:", r.stderr)
    assert len(hits) >= 3, f"expected >= 3 errors in stderr:\n{r.stderr}"
    assert {"1", "2", "3"}.issubset(set(hits)), f"expected errors on lines 1, 2, 3:\n{r.stderr}"
    assert r.stderr.count("^") >= 3, r.stderr


def test_cli_target_all_wgsl_warning_and_gpu_include_dir(tmp_path: Path):
    # 1. --target all on f64 kernel prints stderr warning for skipped WGSL
    f64_xl = tmp_path / "f64_only.xl"
    f64_xl.write_text(
        "@export\n"
        "fn add_f64(out: f64[n], a: f64[n], n: usize) -> void {\n"
        "    for i in 0..n { out[i] = a[i] + 1.0 }\n"
        "}\n",
        encoding="utf-8",
    )
    all_dir = tmp_path / "all_out"
    man_path = tmp_path / "all_man.json"
    r_all = _run_xlc(str(f64_xl), "--target", "all", "-o", str(all_dir), "--manifest", str(man_path))
    assert r_all.returncode == 0, r_all.stderr
    assert "xlc: warning: wgsl target skipped (" in r_all.stderr, r_all.stderr
    assert (all_dir / "f64_only.c").is_file()
    assert (all_dir / "f64_only.wasm.c").is_file()
    assert (all_dir / "f64_only.cu").is_file()
    assert not (all_dir / "f64_only.wgsl").exists()
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert "wgsl_error" in man

    # 2. xlc m.xl -I inc --target cuda forwards -I into xlc_gpu.compile_gpu_source
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "gpu_helper.xl").write_text("fn bump(x: f32) -> f32 { return x + 7.0 }\n", encoding="utf-8")
    main_gpu = tmp_path / "m.xl"
    main_gpu.write_text(
        "import gpu_helper\n"
        "@export\n"
        "fn k_bump(out: f32[n], x: f32[n], n: usize) -> void {\n"
        "    for i in 0..n { out[i] = bump(x[i]) }\n"
        "}\n",
        encoding="utf-8",
    )
    cu_out = tmp_path / "m.cu"
    r_cu = _run_xlc(str(main_gpu), "-I", str(inc), "--target", "cuda", "-o", str(cu_out))
    assert r_cu.returncode == 0, r_cu.stderr
    assert "xl_k_bump" in cu_out.read_text(encoding="utf-8")

    wgsl_out = tmp_path / "m.wgsl"
    r_wgsl = _run_xlc(str(main_gpu), "-I", str(inc), "--target", "wgsl", "-o", str(wgsl_out))
    assert r_wgsl.returncode == 0, r_wgsl.stderr
    assert "k_bump" in wgsl_out.read_text(encoding="utf-8")

    all_inc_dir = tmp_path / "m_all"
    r_all_inc = _run_xlc(str(main_gpu), "-I", str(inc), "--target", "all", "-o", str(all_inc_dir))
    assert r_all_inc.returncode == 0, r_all_inc.stderr
    assert (all_inc_dir / "m.cu").is_file() and (all_inc_dir / "m.wgsl").is_file()
