"""Cross-surface DX parity gate for XL v2.0.0+.

Asserts exact alignment between compiler tables (``xlc.ATTRS``,
``xlc.RESERVED_FNS``, ``xlc.__version__``), ``xl_lsp``, VS Code grammar &
manifest, ``docs/playground.html``, ``lib/xl.h``, ``xlc_core`` packaging,
and active documentation headers.
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import xl_lsp
import xlc
import xlc_core


def _extract_tm_set(pattern: str, prefix: str, suffix: str) -> set[str]:
    assert pattern.startswith(prefix) and pattern.endswith(suffix), pattern
    body = pattern[len(prefix) : -len(suffix)]
    return set(body.split("|"))


def _extract_playground_script() -> str:
    html = (ROOT / "docs" / "playground.html").read_text(encoding="utf-8")
    m = re.search(r"<script>([\s\S]*?)</script>", html)
    assert m, "missing inline <script> in docs/playground.html"
    return m.group(1)


def test_attrs_parity() -> None:
    expected = set(xlc.ATTRS)
    assert set(xl_lsp._ATTR_DOCS) == expected, (
        f"xl_lsp._ATTR_DOCS drift: missing={sorted(expected - set(xl_lsp._ATTR_DOCS))} "
        f"extra={sorted(set(xl_lsp._ATTR_DOCS) - expected)}"
    )

    tm = json.loads((ROOT / "editors" / "vscode" / "syntaxes" / "xl.tmLanguage.json").read_text(encoding="utf-8"))
    tm_attrs = _extract_tm_set(tm["repository"]["attributes"]["match"], "@(", ")\\b")
    assert tm_attrs == expected, (
        f"xl.tmLanguage.json attributes drift: missing={sorted(expected - tm_attrs)} "
        f"extra={sorted(tm_attrs - expected)}"
    )

    js = _extract_playground_script()
    m = re.search(r"const XL_ATTRS = new Set\(\[([\s\S]*?)\]\);", js)
    assert m, "missing XL_ATTRS set in docs/playground.html"
    pg_attrs = set(re.findall(r'"([^"]+)"', m.group(1)))
    assert pg_attrs == expected, (
        f"docs/playground.html XL_ATTRS drift: missing={sorted(expected - pg_attrs)} "
        f"extra={sorted(pg_attrs - expected)}"
    )


def test_reserved_fns_parity() -> None:
    expected = set(xlc.RESERVED_FNS)
    lsp_docs = set(xl_lsp._BUILTIN_DOCS)
    missing_lsp = sorted(expected - lsp_docs)
    assert not missing_lsp, f"xl_lsp._BUILTIN_DOCS missing {len(missing_lsp)} builtins: {missing_lsp}"

    tm = json.loads((ROOT / "editors" / "vscode" / "syntaxes" / "xl.tmLanguage.json").read_text(encoding="utf-8"))
    tm_builtins = _extract_tm_set(tm["repository"]["builtins"]["match"], "\\b(", ")\\b")
    assert tm_builtins == expected, (
        f"xl.tmLanguage.json builtins drift: missing={sorted(expected - tm_builtins)} "
        f"extra={sorted(tm_builtins - expected)}"
    )


def test_version_parity() -> None:
    xl_h = (ROOT / "lib" / "xl.h").read_text(encoding="utf-8")
    m = re.search(r'#define\s+XL_VERSION_STRING\s+"([^"]+)"', xl_h)
    assert m, "missing XL_VERSION_STRING in lib/xl.h"
    pkg = json.loads((ROOT / "editors" / "vscode" / "package.json").read_text(encoding="utf-8"))
    assert m.group(1) == xlc.__version__ == pkg["version"], (
        f"version mismatch: lib/xl.h={m.group(1)!r}, xlc={xlc.__version__!r}, vscode={pkg['version']!r}"
    )


def test_xlc_core_py_typed_and_all() -> None:
    assert (ROOT / "xlc_core" / "py.typed").is_file(), "missing xlc_core/py.typed"
    init_src = (ROOT / "xlc_core" / "__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(init_src)
    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module != "__future__":
            for alias in node.names:
                name = alias.asname or alias.name
                if name != "*":
                    imported.add(name)
    all_set = set(xlc_core.__all__)
    missing = sorted(imported - all_set)
    assert not missing, f"xlc_core.__all__ missing {len(missing)} imported symbols: {missing}"


def test_playground_js_syntax_and_parser_probes() -> None:
    if not shutil.which("node"):
        pytest.skip("node not installed")
    js = _extract_playground_script()
    marker = "function encodeHash("
    assert marker in js, "expected encodeHash helper in docs/playground.html"
    assert "/* body lowered by xlc compiler */" in js
    parser_src = js[: js.index(marker)]

    with tempfile.TemporaryDirectory() as td:
        script_path = pathlib.Path(td) / "playground.js"
        script_path.write_text(js, encoding="utf-8")
        subprocess.run(["node", "--check", str(script_path)], check=True)

        probe_path = pathlib.Path(td) / "probe.js"
        probe_path.write_text(
            parser_src
            + r"""
const assert = (cond, msg) => { if (!cond) throw new Error(msg); };

// PR #60 attrs + block comments with delimiters, quotes, and '@'
const okSrc = `
@no_alloc
@no_io
@prop
@export
fn check_ok(x: f32[n], n: usize) -> f32 {
  /* comment with { } " @ and \n @bogus_attr */
  return x[0]
}
`;
const okRes = parseAndCheckXL(okSrc);
assert(okRes.diags.length === 0, "expected 0 diags, got: " + okRes.diags.join("; "));
assert(okRes.fns.length === 1 && okRes.fns[0].isDyn, "expected 1 dynamic fn");
const previewC = emitPreview(okRes, "c99");
assert(previewC.includes("/* body lowered by xlc compiler */"), "missing explicit stub label");

// Generics, local struct types, and generic view1d<T>/view2d<T> must parse with 0 diags
const wave2Src = `
struct Pair {
  a: f32,
  b: f32,
}
@export
fn scale_gen<N: usize>(x: f32[N], out: f32[N]) -> void {
  for i in 0..N { out[i] = x[i] }
}
@export
fn use_pair(p: &Pair) -> Pair {
  return *p
}
@export
fn sum_views(v1: view1d<f32>, v2: view2d<f64>, out: f32[1]) -> void {
  out[0] = v1[0]
}
`;
const w2Res = parseAndCheckXL(wave2Src);
assert(w2Res.diags.length === 0, "expected 0 diags on wave2Src, got: " + w2Res.diags.join("; "));
assert(w2Res.fns.length === 3, "expected 3 fns in wave2Src, got " + w2Res.fns.length);

// Malformed inputs must produce non-empty diags without throwing
const badCases = [
  "@export(",
  "fn f(a: f32[",
  "fn f() ->",
  "fn f(a: f32",
  "fn f() {",
  "/* unterminated block comment",
  "@unknown_attr fn f() -> void {}",
  "fn f<N: usize(x: f32) {}",
  "fn f(v: view1d<) {}",
  "fn f(v: view1d) {}",
];
for (const src of badCases) {
  let r;
  try {
    r = parseAndCheckXL(src);
  } catch (e) {
    throw new Error("parseAndCheckXL threw on " + JSON.stringify(src) + ": " + e);
  }
  assert(Array.isArray(r.diags) && r.diags.length > 0, "expected diags on " + JSON.stringify(src));
}
console.log("OK");
""",
            encoding="utf-8",
        )
        res = subprocess.run(["node", str(probe_path)], capture_output=True, text=True, check=True)
        assert "OK" in res.stdout


def test_playground_unified_wasm_exports_badge_and_jewels_node() -> None:
    wasm_path = ROOT / "docs" / "assets" / "xl_unified.wasm"
    assert wasm_path.is_file(), "missing docs/assets/xl_unified.wasm"
    wasm_bytes = wasm_path.read_bytes()
    info = xlc.verify_wasm_zero_imports(wasm_bytes)
    assert info["imports"] == 0, f"expected 0 WASM imports, got {info['imports']}"
    assert info["has_simd128"] is True, "expected WASM SIMD128 (0xFD) opcodes"

    html = (ROOT / "docs" / "playground.html").read_text(encoding="utf-8")
    js = _extract_playground_script()
    called_exports = sorted(set(re.findall(r"\bex\.(xl_[A-Za-z0-9_]+)\b", js)))
    assert called_exports, "no ex.xl_* calls found in docs/playground.html"
    for req in ("xl_jewels_rbf_prefilter", "xl_jewels_kulisch92_dot", "xl_jewels_m61_verify"):
        assert req in called_exports, f"playground.html missing call to {req}"
    missing_exports = [sym for sym in called_exports if sym not in info["exports"]]
    assert not missing_exports, f"docs/assets/xl_unified.wasm missing exports called by playground.html: {missing_exports}"

    m_badge = re.search(r"wasm32 -msimd128 \(([\d,]+) B\)", html)
    assert m_badge, "missing byte-size badge in docs/playground.html"
    badge_bytes = int(m_badge.group(1).replace(",", ""))
    assert badge_bytes == len(wasm_bytes), (
        f"playground.html byte badge ({badge_bytes}) != actual docs/assets/xl_unified.wasm ({len(wasm_bytes)})"
    )

    showcase = (ROOT / "docs" / "monetization_showcase.html").read_text(encoding="utf-8")
    assert "6,5 KB" not in showcase and "6 555 B" not in showcase, "stale 6,5 KB / 6 555 B in monetization_showcase.html"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    expected_b = f"{len(wasm_bytes):,} B"
    assert expected_b in readme, f"README.md missing exact xl_unified.wasm size {expected_b!r}"

    if not shutil.which("node"):
        pytest.skip("node not installed")

    node_code = rf"""
import fs from "node:fs";
const bytes = fs.readFileSync({json.dumps(str(wasm_path))});
const mod = new WebAssembly.Module(bytes);
const imports = WebAssembly.Module.imports(mod);
if (imports.length !== 0) throw new Error("expected 0 imports, got " + imports.length);
const inst = new WebAssembly.Instance(mod, {{}});
const ex = inst.exports;

// 1. Kulisch92 exact cancellation: [1e308, pi, -1e308, 0] . [1, 1, 1, 0] === Math.PI
ex.xl_wasm_reset();
const ka = new Float64Array([1e308, Math.PI, -1e308, 0.0]);
const kb = new Float64Array([1.0, 1.0, 1.0, 0.0]);
let naive = 0.0;
for (let i = 0; i < 4; i++) naive += ka[i] * kb[i];
if (naive !== 0.0) throw new Error("expected naive JS cancellation to 0, got " + naive);
const pKA = ex.xl_wasm_alloc(32), pKB = ex.xl_wasm_alloc(32), pKO = ex.xl_wasm_alloc(8);
new Float64Array(ex.memory.buffer, pKA, 4).set(ka);
new Float64Array(ex.memory.buffer, pKB, 4).set(kb);
ex.xl_jewels_kulisch92_dot(pKA, pKB, pKO);
const k92 = new Float64Array(ex.memory.buffer, pKO, 1)[0];
if (k92 !== Math.PI) throw new Error("Kulisch92 expected Math.PI, got " + k92);

// 2. Valuation RBF prefilter: 0 false negatives + real pruning
const tau = Math.fround(0.05);
const rx = Float32Array.from({{length: 64}}, (_, i) => Math.fround((i - 32) * 0.15));
const pRX = ex.xl_wasm_alloc(64 * 4), pKeep = ex.xl_wasm_alloc(64 * 4);
new Float32Array(ex.memory.buffer, pRX, 64).set(rx);
ex.xl_jewels_rbf_prefilter(pRX, pKeep, tau);
const keep = new Int32Array(ex.memory.buffer, pKeep, 64);
let kept = 0, fn = 0;
for (let i = 0; i < 64; i++) {{
  if (keep[i] !== 0) kept++;
  if (Math.exp(-rx[i] * rx[i]) >= tau && keep[i] === 0) fn++;
}}
if (fn !== 0) throw new Error("RBF false negatives: " + fn);
if (!(kept > 0 && kept < 64)) throw new Error("RBF expected partial pruning, kept=" + kept);

// 3. Mersenne-61 Freivalds matvec: valid y=Ax -> 1, 1-bit tamper y[0]^=1 -> 0
const matA = new BigInt64Array([
  3n, -1n, 2n, 5n,
  -4n, 7n, 0n, 2n,
  1n, 6n, -3n, 4n,
  8n, -2n, 5n, -1n
]);
const vx = new BigInt64Array([2n, -3n, 4n, 1n]);
const vy = new BigInt64Array(4);
for (let r = 0; r < 4; r++) {{
  let s = 0n;
  for (let c = 0; c < 4; c++) s += matA[r * 4 + c] * vx[c];
  vy[r] = s;
}}
const pY = ex.xl_wasm_alloc(32), pM = ex.xl_wasm_alloc(128), pX = ex.xl_wasm_alloc(32), pOk = ex.xl_wasm_alloc(4);
new BigInt64Array(ex.memory.buffer, pY, 4).set(vy);
new BigInt64Array(ex.memory.buffer, pM, 16).set(matA);
new BigInt64Array(ex.memory.buffer, pX, 4).set(vx);
ex.xl_jewels_m61_verify(pY, pM, pX, pOk);
const okClean = new Int32Array(ex.memory.buffer, pOk, 1)[0];
if (okClean !== 1) throw new Error("M61 valid matvec failed: " + okClean);
new BigInt64Array(ex.memory.buffer, pY, 4)[0] ^= 1n;
ex.xl_jewels_m61_verify(pY, pM, pX, pOk);
const okTamper = new Int32Array(ex.memory.buffer, pOk, 1)[0];
if (okTamper !== 0) throw new Error("M61 1-bit tamper not caught: " + okTamper);
console.log("JEWELS_WASM_OK");
"""
    res = subprocess.run(["node", "--input-type=module", "-e", node_code], capture_output=True, text=True, check=True)
    assert "JEWELS_WASM_OK" in res.stdout


def test_docs_html_zero_external_cdns() -> None:
    cdn_tokens = ("cdn.", "cdnjs.", "unpkg.com", "jsdelivr.net", "fonts.googleapis.com", "fonts.gstatic.com")
    ext_res_re = re.compile(r'<(?:script|link|img)\b[^>]+(?:src|href)=["\'](https?://[^"\']+)["\']', re.I)
    for html_path in sorted((ROOT / "docs").glob("*.html")):
        text = html_path.read_text(encoding="utf-8")
        low = text.lower()
        for tok in cdn_tokens:
            assert tok not in low, f"external CDN reference {tok!r} found in {html_path.name}"
        ext_res = ext_res_re.findall(text)
        assert not ext_res, f"external resource load(s) in {html_path.name}: {ext_res}"


def test_no_stale_version_headers_in_active_docs() -> None:
    api = (ROOT / "docs" / "API.md").read_text(encoding="utf-8")
    assert 'XL_VERSION_STRING "2.3.0"' in api
    assert 'XL_VERSION_STRING "1.4.2"' not in api

    lang = (ROOT / "docs" / "LANGUAGE.md").read_text(encoding="utf-8")
    assert lang.startswith("# XL v2.3.0")
    assert "# XL v1.0" not in lang

    idx = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "New in v1.4.2" not in idx
    assert "New in v2.3.0" in idx

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "xlc Compiler v1.6.0" not in readme
    assert "xlc Compiler v2.3.0" in readme
    assert "| Compiler tests | **65**, all green |" not in readme
    assert "Wheel (`1.4.2` → `1.6.0`)" not in readme
