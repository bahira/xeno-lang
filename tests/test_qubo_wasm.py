# SPDX-License-Identifier: MIT
"""Tests for tools/build_qubo_wasm.py, xeno_qubo_bnb.wasm, and docs/xeno_qubo_solver.html.

Bare Python 3.10+ stdlib + Node.js only. Zero NumPy dependency.
Set XL_REQUIRE_WASM=1 to fail instead of skip if clang/wasm-ld/node are absent.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.build_qubo_wasm import (  # noqa: E402
    MAX_WASM_BYTES,
    REQUIRED_EXPORTS,
    build_qubo_wasm,
)
from xlc_core.csv_vertical import optimize_csv_vertical  # noqa: E402
from xlc_core.mind import solve_qubo  # noqa: E402
from xlc_core.verticals import verify_receipt  # noqa: E402
from xlc_core.wasm import has_wasm_toolchain, verify_wasm_zero_imports  # noqa: E402

WASM_PATH = REPO_ROOT / "docs" / "assets" / "xeno_qubo_bnb.wasm"
HTML_PATH = REPO_ROOT / "docs" / "xeno_qubo_solver.html"
VERIFIER_HTML_PATH = REPO_ROOT / "docs" / "xeno_receipt_verifier.html"
PORTFOLIO_CSV_PATH = REPO_ROOT / "examples" / "mcp" / "portfolio_demo.csv"
DEMO_SEED_HEX = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
CORE_START = "// === XENO_QUBO_SOLVER_CORE_START ==="
CORE_END = "// === XENO_QUBO_SOLVER_CORE_END ==="
VERIFIER_START = "// === XENO_RECEIPT_VERIFIER_CORE_START ==="
VERIFIER_END = "// === XENO_RECEIPT_VERIFIER_CORE_END ==="


def _require_wasm() -> bool:
    return os.environ.get("XL_REQUIRE_WASM", "") == "1"


def _ensure_node() -> str:
    node = shutil.which("node")
    if node:
        return node
    if _require_wasm():
        pytest.fail("node not found on PATH with XL_REQUIRE_WASM=1")
    pytest.skip("node not found on PATH")


def _ensure_wasm_toolchain() -> None:
    ok, detail = has_wasm_toolchain()
    if ok:
        return
    if _require_wasm():
        pytest.fail(f"WASM toolchain missing with XL_REQUIRE_WASM=1: {detail}")
    pytest.skip(f"WASM toolchain unavailable: {detail}")


def _extract_between(text: str, start_marker: str, end_marker: str) -> str:
    s = text.find(start_marker)
    e = text.find(end_marker)
    assert s != -1, f"Missing marker: {start_marker}"
    assert e != -1 and e > s, f"Missing or out-of-order marker: {end_marker}"
    return text[s + len(start_marker) : e]


def _run_node_json(js_code: str, payload: dict[str, Any] | None = None) -> Any:
    node = _ensure_node()
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as tf:
        tf.write(js_code)
        script_path = Path(tf.name)
    try:
        inp = json.dumps(payload) if payload is not None else ""
        proc = subprocess.run(
            [node, str(script_path)],
            input=inp,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Node script failed (rc={proc.returncode}):\n"
                f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )
        return json.loads(proc.stdout)
    finally:
        script_path.unlink(missing_ok=True)


def _eval_ising_py(h: list[float], j_mat: list[list[float]], mask: int) -> float:
    n = len(h)
    z = [-1.0 if ((mask >> i) & 1) else 1.0 for i in range(n)]
    e = sum(h[i] * z[i] for i in range(n))
    for i in range(n):
        for j in range(i + 1, n):
            e += 0.5 * (j_mat[i][j] + j_mat[j][i]) * z[i] * z[j]
    return e


def _brute_force_ising(h: list[float], j_mat: list[list[float]]) -> tuple[int, float]:
    n = len(h)
    best_mask = 0
    best_e = float("inf")
    for mask in range(1 << n):
        e = _eval_ising_py(h, j_mat, mask)
        if e < best_e:
            best_e = e
            best_mask = mask
    return best_mask, best_e


def _brute_force_qubo(q_mat: list[list[float]]) -> tuple[int, float]:
    n = len(q_mat)
    best_mask = 0
    best_val = float("inf")
    for mask in range(1 << n):
        val = 0.0
        for i in range(n):
            if (mask >> i) & 1:
                val += q_mat[i][i]
                for j in range(i + 1, n):
                    if (mask >> j) & 1:
                        val += q_mat[i][j] + q_mat[j][i]
        if val < best_val:
            best_val = val
            best_mask = mask
    return best_mask, best_val


def _random_ising(n: int, seed: int) -> tuple[list[float], list[list[float]]]:
    rng = random.Random(seed)
    h = [round(rng.uniform(-2.0, 2.0), 6) for _ in range(n)]
    j = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for k in range(i + 1, n):
            v = round(rng.uniform(-1.5, 1.5), 6)
            j[i][k] = v
            j[k][i] = v
    return h, j


class _TagBalanceParser(HTMLParser):
    VOID = frozenset(
        {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.hrefs: list[str] = []
        self.scripts: list[str] = []
        self._in_script = False
        self._script_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = dict(attrs)
        if "href" in attr_map and attr_map["href"]:
            self.hrefs.append(attr_map["href"])
        if t == "script":
            self._in_script = True
            self._script_buf = []
        if t not in self.VOID:
            self.stack.append(t)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._in_script:
            self.scripts.append("".join(self._script_buf))
            self._in_script = False
        if t in self.VOID:
            return
        if not self.stack:
            self.errors.append(f"Unexpected closing tag </{t}>")
            return
        if self.stack[-1] != t:
            self.errors.append(f"Mismatched tag: expected </{self.stack[-1]}>, got </{t}>")
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)


# ---------------------------------------------------------------------------
# 1. WASM binary verification & reproducible build check
# ---------------------------------------------------------------------------


def test_committed_wasm_zero_imports_and_budget() -> None:
    assert WASM_PATH.is_file(), f"Missing committed WASM binary: {WASM_PATH}"
    info = verify_wasm_zero_imports(WASM_PATH.read_bytes())
    assert info["imports"] == 0, f"Expected 0 imports, got {info['imports']}"
    assert info["bytes"] < MAX_WASM_BYTES, f"WASM too large: {info['bytes']} >= {MAX_WASM_BYTES}"
    for exp in REQUIRED_EXPORTS:
        assert exp in info["exports"], f"Missing required export: {exp}"


def test_rebuild_qubo_wasm_matches_constraints() -> None:
    _ensure_wasm_toolchain()
    committed_info = verify_wasm_zero_imports(WASM_PATH.read_bytes())
    with tempfile.TemporaryDirectory(prefix="test_qubo_rebuild_") as td:
        out_path = Path(td) / "rebuilt_a.wasm"
        out_path_b = Path(td) / "rebuilt_b.wasm"
        info = build_qubo_wasm(out_path)
        build_qubo_wasm(out_path_b)
        assert out_path.is_file()
        assert info["imports"] == 0
        assert info["bytes"] < MAX_WASM_BYTES
        for exp in REQUIRED_EXPORTS:
            assert exp in info["exports"]
        assert set(info["exports"]) == set(committed_info["exports"])
        # Same-toolchain builds must be strictly byte-reproducible.
        assert out_path.read_bytes() == out_path_b.read_bytes(), (
            "tools/build_qubo_wasm.py is not deterministic with the local toolchain"
        )
        # Cross-LLVM versions may emit different instruction schedules/bytes,
        # so verify functional parity between the fresh build and committed artifact.
        if shutil.which("node"):
            html = HTML_PATH.read_text(encoding="utf-8")
            core_js = _extract_between(html, CORE_START, CORE_END)
            nq = 12
            h, j = _random_ising(nq, 707)
            rng = random.Random(1707)
            q = [[round(rng.uniform(-2.0, 2.0), 6) for _ in range(nq)] for _ in range(nq)]
            js = f"""
import fs from "node:fs";
{core_js}
const a = (await WebAssembly.instantiate(fs.readFileSync({json.dumps(str(out_path))}), {{}})).instance.exports;
const b = (await WebAssembly.instantiate(fs.readFileSync({json.dumps(str(WASM_PATH))}), {{}})).instance.exports;
const c = JSON.parse(fs.readFileSync(0, "utf8"));
const ia = solveIsingWasm(a, Float64Array.from(c.h), Float64Array.from(c.j_flat), c.nq);
const ib = solveIsingWasm(b, Float64Array.from(c.h), Float64Array.from(c.j_flat), c.nq);
const qa = solveQuboWasm(a, Float64Array.from(c.q_flat), c.nq);
const qb = solveQuboWasm(b, Float64Array.from(c.q_flat), c.nq);
console.log(JSON.stringify({{
  ia_e: ia.best_energy, ib_e: ib.best_energy, ia_m: Number(ia.best_mask), ib_m: Number(ib.best_mask),
  ia_c: ia.certified, ib_c: ib.certified,
  qa_v: qa.best_qubo, qb_v: qb.best_qubo, qa_m: Number(qa.best_mask), qb_m: Number(qb.best_mask),
  qa_c: qa.certified, qb_c: qb.certified,
}}));
"""
            res = _run_node_json(js, {
                "nq": nq,
                "h": h,
                "j_flat": [v for row in j for v in row],
                "q_flat": [v for row in q for v in row],
            })
            assert res["ia_c"] is True and res["ib_c"] is True
            assert res["qa_c"] is True and res["qb_c"] is True
            assert res["ia_m"] == res["ib_m"]
            assert res["qa_m"] == res["qb_m"]
            assert abs(res["ia_e"] - res["ib_e"]) <= 1e-12
            assert abs(res["qa_v"] - res["qb_v"]) <= 1e-12


# ---------------------------------------------------------------------------
# 2. WASM vs brute force (NQ=8, 12) and vs xlc_core.mind.solve_qubo (NQ=16, 20)
# ---------------------------------------------------------------------------


def test_wasm_parity_vs_bruteforce_nq8_nq12() -> None:
    html = HTML_PATH.read_text(encoding="utf-8")
    core_js = _extract_between(html, CORE_START, CORE_END)
    cases = []
    for nq, seed in ((8, 101), (8, 202), (12, 303)):
        h, j = _random_ising(nq, seed)
        bf_mask, bf_e = _brute_force_ising(h, j)
        rng = random.Random(seed + 1000)
        q = [[round(rng.uniform(-2.0, 2.0), 6) for _ in range(nq)] for _ in range(nq)]
        bf_q_mask, bf_q_val = _brute_force_qubo(q)
        cases.append({
            "nq": nq,
            "h": h,
            "j_flat": [v for row in j for v in row],
            "bf_mask": bf_mask,
            "bf_e": bf_e,
            "q_flat": [v for row in q for v in row],
            "bf_q_mask": bf_q_mask,
            "bf_q_val": bf_q_val,
        })

    js = f"""
import fs from "node:fs";
{core_js}
const wasmBytes = fs.readFileSync({json.dumps(str(WASM_PATH))});
const {{ instance }} = await WebAssembly.instantiate(wasmBytes, {{}});
const exp = instance.exports;
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const results = input.cases.map((c) => {{
  const ising = solveIsingWasm(exp, Float64Array.from(c.h), Float64Array.from(c.j_flat), c.nq);
  const evalE = evalEnergyWasm(exp, Float64Array.from(c.h), Float64Array.from(c.j_flat), c.nq, ising.best_mask);
  const qubo = solveQuboWasm(exp, Float64Array.from(c.q_flat), c.nq);
  return {{
    nq: c.nq,
    ising_energy: ising.best_energy,
    ising_eval: evalE,
    ising_mask: Number(ising.best_mask),
    ising_certified: ising.certified,
    qubo_val: qubo.best_qubo,
    qubo_mask: Number(qubo.best_mask),
    qubo_certified: qubo.certified,
  }};
}});
// Negative check: invalid nq=0 returns -1
exp.xl_qubo_wasm_reset();
const outPtr = exp.xl_qubo_wasm_alloc(48);
const dummyPtr = exp.xl_qubo_wasm_alloc(16);
const rcInvalid = exp.xl_qubo_wasm_solve_ising(dummyPtr, dummyPtr, 0, 100n, outPtr);
console.log(JSON.stringify({{ results, rcInvalid }}));
"""
    out = _run_node_json(js, {"cases": cases})
    assert out["rcInvalid"] == -1
    for case, res in zip(cases, out["results"]):
        assert res["ising_certified"] is True
        assert abs(res["ising_energy"] - case["bf_e"]) <= 1e-12
        assert abs(res["ising_eval"] - res["ising_energy"]) <= 1e-12
        assert res["qubo_certified"] is True
        assert abs(res["qubo_val"] - case["bf_q_val"]) <= 1e-12


def test_wasm_parity_vs_python_mind_nq16_nq20() -> None:
    html = HTML_PATH.read_text(encoding="utf-8")
    core_js = _extract_between(html, CORE_START, CORE_END)
    cases = []
    for nq, seed in ((16, 404), (20, 505)):
        h, j = _random_ising(nq, seed)
        py_res = solve_qubo(h, j)
        cases.append({
            "nq": nq,
            "h": h,
            "j_flat": [v for row in j for v in row],
            "py_energy": py_res["best_energy"],
            "py_mask": py_res["best_mask"],
            "py_certified": py_res["certified"],
            "py_nodes": py_res["nodes_visited"],
        })

    js = f"""
import fs from "node:fs";
{core_js}
const wasmBytes = fs.readFileSync({json.dumps(str(WASM_PATH))});
const {{ instance }} = await WebAssembly.instantiate(wasmBytes, {{}});
const exp = instance.exports;
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const results = input.cases.map((c) => {{
  const r = solveIsingWasm(exp, Float64Array.from(c.h), Float64Array.from(c.j_flat), c.nq);
  const limited = solveIsingWasm(exp, Float64Array.from(c.h), Float64Array.from(c.j_flat), c.nq, 1n);
  return {{
    nq: c.nq,
    best_energy: r.best_energy,
    best_mask: Number(r.best_mask),
    certified: r.certified,
    nodes_visited: r.nodes_visited,
    states_pruned: r.states_pruned,
    limited_certified: limited.certified,
  }};
}});
console.log(JSON.stringify(results));
"""
    results = _run_node_json(js, {"cases": cases})
    for case, res in zip(cases, results):
        assert case["py_certified"] is True
        assert res["certified"] is True
        assert res["limited_certified"] is False
        assert abs(res["best_energy"] - case["py_energy"]) <= 1e-12
        assert res["best_mask"] == case["py_mask"]


# ---------------------------------------------------------------------------
# 3. Static HTML hygiene, zero CDNs, balanced tags, node --check
# ---------------------------------------------------------------------------


def test_solver_html_static_checks() -> None:
    node = _ensure_node()
    assert HTML_PATH.is_file(), f"Missing {HTML_PATH}"
    html = HTML_PATH.read_text(encoding="utf-8")

    # Zero external CDN / HTTP(S) links
    urls = re.findall(r"https?://\S+", html, re.IGNORECASE)
    assert not urls, f"External URLs forbidden in offline HTML: {urls}"

    # Required backlinks
    for link in (
        "./index.html",
        "./xeno_mind_demo.html",
        "./xeno_receipt_verifier.html",
        "./xeno_se3_planner.html",
        "./playground.html",
    ):
        assert f'href="{link}"' in html, f"Missing backlink {link}"

    # Balanced HTML tags
    parser = _TagBalanceParser()
    parser.feed(html)
    assert not parser.errors, f"HTML tag errors: {parser.errors}"
    assert not parser.stack, f"Unclosed HTML tags: {parser.stack}"
    assert len(parser.scripts) == 1, f"Expected 1 inline script, got {len(parser.scripts)}"

    # Core markers present
    core_js = _extract_between(html, CORE_START, CORE_END)
    assert "loadCsvVertical" in core_js
    assert "ed25519Sign" in core_js
    assert "ed25519Verify" in core_js

    # node --check on inline script
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(parser.scripts[0])
        js_path = Path(tf.name)
    try:
        proc = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"
    finally:
        js_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 4. End-to-end JS -> WASM -> Ed25519 -> Python & Verifier HTML interop
# ---------------------------------------------------------------------------


def test_end_to_end_js_wasm_ed25519_python_interop() -> None:
    solver_html = HTML_PATH.read_text(encoding="utf-8")
    solver_core = _extract_between(solver_html, CORE_START, CORE_END)
    verifier_html = VERIFIER_HTML_PATH.read_text(encoding="utf-8")
    verifier_core = _extract_between(verifier_html, VERIFIER_START, VERIFIER_END)
    portfolio_csv_text = PORTFOLIO_CSV_PATH.read_text(encoding="utf-8").strip()

    js = f"""
import fs from "node:fs";
{solver_core}
const wasmBytes = fs.readFileSync({json.dumps(str(WASM_PATH))});
const {{ instance }} = await WebAssembly.instantiate(wasmBytes, {{}});
const exp = instance.exports;
const seedHex = {json.dumps(DEMO_SEED_HEX)};
const portfolioCsvDisk = fs.readFileSync({json.dumps(str(PORTFOLIO_CSV_PATH))}, "utf8");

const out = {{
  preset_portfolio_csv: PRESETS.portfolio.csv,
  portfolio_disk: optimizeCsvVerticalWasm(exp, "portfolio", portfolioCsvDisk, {{
    target_k: 6,
    max_per_sector: 1,
    risk_weight: 1.0,
    sign_seed_hex: seedHex,
  }}),
  placement: optimizeCsvVerticalWasm(exp, "placement", PRESETS.placement.csv, {{
    target_k: PRESETS.placement.target_k,
    sign_seed_hex: seedHex,
  }}),
  scheduling: optimizeCsvVerticalWasm(exp, "scheduling", PRESETS.scheduling.csv, {{
    target_k: PRESETS.scheduling.target_k,
    fatigue_weight: PRESETS.scheduling.fatigue_weight,
    sign_seed_hex: seedHex,
  }}),
  preset_csvs: {{
    placement: PRESETS.placement.csv,
    scheduling: PRESETS.scheduling.csv,
  }},
}};

const summary = {{
  preset_portfolio_csv: out.preset_portfolio_csv,
  preset_csvs: out.preset_csvs,
  receipts: {{
    portfolio: out.portfolio_disk.receiptJson,
    placement: out.placement.receiptJson,
    scheduling: out.scheduling.receiptJson,
  }},
  self_verify: {{
    portfolio: verifyReceipt(out.portfolio_disk.receiptJson),
    placement: verifyReceipt(out.placement.receiptJson),
    scheduling: verifyReceipt(out.scheduling.receiptJson),
  }},
}};
console.log(JSON.stringify(summary));
"""
    bundle = _run_node_json(js)

    # Preset portfolio CSV must match examples/mcp/portfolio_demo.csv verbatim
    assert bundle["preset_portfolio_csv"].strip() == portfolio_csv_text

    # Verify every emitted receipt in BOTH Python verify_receipt() AND xeno_receipt_verifier.html core JS
    verifier_js = f"""
import fs from "node:fs";
{verifier_core}
const receipts = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {{}};
for (const [k, raw] of Object.entries(receipts)) {{
  out[k] = verifyReceipt(raw);
}}
console.log(JSON.stringify(out));
"""
    verifier_results = _run_node_json(verifier_js, bundle["receipts"])

    py_oracle_kwargs = {
        "portfolio": ("portfolio", portfolio_csv_text, {"target_k": 6, "max_per_sector": 1, "risk_weight": 1.0}),
        "placement": ("placement", bundle["preset_csvs"]["placement"], {"target_k": 7}),
        "scheduling": ("scheduling", bundle["preset_csvs"]["scheduling"], {"target_k": 6, "fatigue_weight": 1.0}),
    }

    for name in ("portfolio", "placement", "scheduling"):
        raw_json = bundle["receipts"][name]
        rec = json.loads(raw_json)

        # 1. JS solver self-verify
        sv = bundle["self_verify"][name]
        assert sv["ok"] is True, f"{name} self-verify failed: {sv}"
        assert sv["digest_ok"] is True
        assert sv["signature_ok"] is True

        # 2. docs/xeno_receipt_verifier.html verification
        vr = verifier_results[name]
        assert vr["ok"] is True, f"{name} receipt verifier HTML rejected receipt: {vr}"
        assert vr["digest_ok"] is True
        assert vr["signature_ok"] is True

        # 3. Python xlc_core.verticals.verify_receipt()
        pv = verify_receipt(rec)
        assert pv["ok"] is True, f"{name} Python verify_receipt failed: {pv}"
        assert pv["digest_ok"] is True
        assert pv["signature_ok"] is True
        assert rec["schema"] == "xl.mind.vertical.receipt.v1"
        assert rec["certified"] is True
        assert rec["audit"]["feasible"] is True
        assert rec["baseline_greedy"]["greedy_feasible"] is False

        # 4. Exact numerical parity vs Python optimize_csv_vertical()
        dom, text, kw = py_oracle_kwargs[name]
        py_rec = optimize_csv_vertical(dom, text, sign_seed_hex=DEMO_SEED_HEX, **kw)
        assert rec["decision"]["selected_ids"] == py_rec["decision"]["selected_ids"]
        assert math.isclose(rec["audit"]["net_objective"], py_rec["audit"]["net_objective"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(rec["solver"]["best_energy"], py_rec["solver"]["best_energy"], rel_tol=1e-12, abs_tol=1e-12)
        assert rec["baseline_greedy"]["greedy_feasible"] == py_rec["baseline_greedy"]["greedy_feasible"]
        assert rec["baseline_greedy"]["greedy_selected_ids"] == py_rec["baseline_greedy"]["greedy_selected_ids"]
        assert rec["signature"]["public_key_hex"] == py_rec["signature"]["public_key_hex"]

        # 5. Tamper check: mutating signature or certified must fail Python verify_receipt
        tampered = json.loads(raw_json)
        tampered["certified"] = False
        assert verify_receipt(tampered)["ok"] is False
        tampered_sig = json.loads(raw_json)
        sig_hex = tampered_sig["signature"]["signature_hex"]
        tampered_sig["signature"]["signature_hex"] = sig_hex[:-1] + ("1" if sig_hex[-1] == "0" else "0")
        t_res = verify_receipt(tampered_sig)
        assert t_res["ok"] is False
        assert t_res["signature_ok"] is False
