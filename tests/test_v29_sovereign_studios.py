# SPDX-License-Identifier: MIT
"""Offline zero-CDN, syntax, and Node.js parity tests for v2.9 Sovereign Studios."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xlc_core import ed25519
from xlc_core.csv_vertical import optimize_csv_vertical
from xlc_core.verticals import receipt_sha256, verify_receipt, verify_receipt_chain
from xlc_core.wasm import verify_wasm_zero_imports

VERIFIER_HTML = REPO_ROOT / "docs" / "xeno_receipt_verifier.html"
FRONTIER_HTML = REPO_ROOT / "docs" / "xeno_frontier_lab.html"
TANS11_WASM = REPO_ROOT / "docs" / "assets" / "xeno_tans11.wasm"
LIE_SO3_WASM = REPO_ROOT / "docs" / "assets" / "xeno_lie_so3.wasm"

VERIFIER_CORE_START = "// === XENO_RECEIPT_VERIFIER_CORE_START ==="
VERIFIER_CORE_END = "// === XENO_RECEIPT_VERIFIER_CORE_END ==="
FRONTIER_CORE_START = "// === XENO_FRONTIER_LAB_CORE_START ==="
FRONTIER_CORE_END = "// === XENO_FRONTIER_LAB_CORE_END ==="
DEMO_SEED_HEX = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"


def _extract_between(path: Path, start_marker: str, end_marker: str) -> str:
    text = path.read_text(encoding="utf-8")
    assert start_marker in text, f"Missing {start_marker} in {path}"
    assert end_marker in text, f"Missing {end_marker} in {path}"
    i = text.index(start_marker)
    j = text.index(end_marker) + len(end_marker)
    assert i < j
    return text[i:j]


def _run_node(script: str) -> dict:
    proc = subprocess.run(
        ["node", "-"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


def _check_balanced_html(html: str, path: Path) -> None:
    void_tags = {"meta", "link", "input", "br", "hr", "img"}
    stack: list[str] = []

    class _Checker(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag not in void_tags:
                stack.append(tag)

        def handle_endtag(self, tag: str) -> None:
            if tag in void_tags:
                return
            assert stack and stack[-1] == tag, f"{path.name}: mismatched </{tag}>; stack={stack}"
            stack.pop()

    parser = _Checker()
    parser.feed(html)
    parser.close()
    assert stack == [], f"{path.name}: unclosed HTML tags: {stack}"


def _chain_and_sign_python(receipts: list[dict]) -> list[dict]:
    seed = bytes.fromhex(DEMO_SEED_HEX)
    pub_hex = ed25519.public_key_from_seed(seed).hex()
    chained: list[dict] = []
    prev = "0" * 64
    for i, rec in enumerate(receipts):
        body = {k: v for k, v in rec.items() if k not in ("decision_sha256", "receipt_sha256", "signature")}
        body["chain"] = {"index": i, "prev_receipt_sha256": prev}
        digest_key = "decision_sha256" if body.get("schema") == "xl.mind.vertical.receipt.v1" else "receipt_sha256"
        canon = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        digest_hex = hashlib.sha256(canon).hexdigest()
        sig_hex = ed25519.sign(seed, bytes.fromhex(digest_hex)).hex()
        body[digest_key] = digest_hex
        body["signature"] = {"alg": "ed25519", "public_key_hex": pub_hex, "signature_hex": sig_hex}
        prev = receipt_sha256(body)
        chained.append(body)
    return chained


# ---------------------------------------------------------------------------
# Static hygiene, balanced HTML, and `node --check` on ALL inline scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("html_path", [VERIFIER_HTML, FRONTIER_HTML])
def test_studio_html_zero_cdn_balanced_and_valid_js(html_path: Path) -> None:
    assert html_path.is_file(), f"Missing {html_path}"
    html = html_path.read_text(encoding="utf-8")

    assert "SPDX-License-Identifier: MIT" in html
    assert not re.search(r"https?://", html, flags=re.IGNORECASE), f"External URL in {html_path.name}"
    assert "cdn." not in html.lower(), f"Literal cdn. found in {html_path.name}"

    _check_balanced_html(html, html_path)

    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    assert len(scripts) >= 1
    for i, js in enumerate(scripts):
        assert "crypto.subtle" not in js, f"{html_path.name} script[{i}] must not reference crypto.subtle"
        proc = subprocess.run(
            ["node", "--check", "-"],
            input=js,
            text=True,
            capture_output=True,
            check=False,
            timeout=15,
        )
        assert proc.returncode == 0, f"node --check failed on {html_path.name} script[{i}]:\n{proc.stderr}"


def test_verifier_default_tab_and_new_panels_present() -> None:
    html = VERIFIER_HTML.read_text(encoding="utf-8")
    assert 'id="tab-btn-single"' in html
    assert 'class="studio-tab active" id="tab-btn-single"' in html
    assert 'class="tab-panel active" id="tab-panel-single"' in html
    for panel_id in ("tab-panel-chain", "tab-panel-conformal", "tab-panel-wasm"):
        assert f'id="{panel_id}"' in html
        assert f'active" id="{panel_id}"' not in html
    for link in ("./index.html", "./xeno_mind_demo.html", "./playground.html", "./xeno_frontier_lab.html"):
        assert f'href="{link}"' in html


# ---------------------------------------------------------------------------
# IM075: Merkle Receipt Chain parity tests
# ---------------------------------------------------------------------------


def test_node_verify_receipt_chain_parity() -> None:
    core_js = _extract_between(VERIFIER_HTML, VERIFIER_CORE_START, VERIFIER_CORE_END)
    r0 = optimize_csv_vertical(
        "portfolio",
        "id,expected_return,sector,risk_diag\nA,1.0,s1,0.0\nB,0.5,s2,0.0\n",
        target_k=1,
        risk_weight=0.5,
        sign_seed_hex=DEMO_SEED_HEX,
    )
    r1 = optimize_csv_vertical(
        "placement",
        "id,priority,anti_affinity\nJ1,10.0,J2\nJ2,12.0,J1\nJ3,8.0,\n",
        target_k=2,
        sign_seed_hex=DEMO_SEED_HEX,
    )
    r2 = optimize_csv_vertical(
        "scheduling",
        "id,coverage_score,conflicts,fatigue\nS1,12.0,S2,S4:2.0\nS2,11.0,S1,S3:1.5\nS3,9.0,,S2:1.5\nS4,10.0,,S1:2.0\n",
        target_k=2,
        fatigue_weight=1.0,
        sign_seed_hex=DEMO_SEED_HEX,
    )
    valid_chain = _chain_and_sign_python([r0, r1, r2])
    py_ok = verify_receipt_chain(valid_chain)
    assert py_ok["ok"] is True

    tamper_body = json.loads(json.dumps(valid_chain))
    tamper_body[1]["decision"]["selected_ids"][0] = "TAMPERED"

    tamper_prev = json.loads(json.dumps(valid_chain))
    tamper_prev[2]["chain"]["prev_receipt_sha256"] = "f" * 64

    swapped = [valid_chain[0], valid_chain[2], valid_chain[1]]

    bad_genesis = json.loads(json.dumps(valid_chain))
    bad_genesis[0]["chain"]["prev_receipt_sha256"] = "1" * 64

    cases = {
        "valid": valid_chain,
        "tamper_body": tamper_body,
        "tamper_prev": tamper_prev,
        "swapped": swapped,
        "bad_genesis": bad_genesis,
        "empty": [],
    }
    py_results = {name: verify_receipt_chain(c) for name, c in cases.items()}

    driver = f"""
{core_js}
const cases = {json.dumps({k: json.dumps(v) for k, v in cases.items()})};
const out = {{}};
for (const [k, raw] of Object.entries(cases)) {{
  out[k] = verifyReceiptChain(raw);
}}
console.log(JSON.stringify(out));
"""
    js_results = _run_node(driver)

    for name in cases:
        assert js_results[name]["ok"] == py_results[name]["ok"], f"ok mismatch on {name}"
        assert js_results[name]["length"] == py_results[name]["length"], f"len mismatch on {name}"
        assert js_results[name]["chain_head_sha256"] == py_results[name]["chain_head_sha256"], (
            f"head mismatch on {name}"
        )
        assert len(js_results[name]["errors"]) == len(py_results[name]["errors"]), (
            f"error count mismatch on {name}: js={js_results[name]['errors']} py={py_results[name]['errors']}"
        )


# ---------------------------------------------------------------------------
# IM078: Exact BigInt split-conformal rank & Ed25519 conformal receipt parity
# ---------------------------------------------------------------------------


def test_node_conformal_bigint_rank_and_signed_receipt() -> None:
    core_js = _extract_between(VERIFIER_HTML, VERIFIER_CORE_START, VERIFIER_CORE_END)
    driver = f"""
{core_js}
const r9 = conformalRankBigInt(9, "0.1");
const r99 = conformalRankBigInt(99, "0.57");
const r49 = conformalRankBigInt(49, "0.58");
const r19 = conformalRankBigInt(19, "1/20");
const rUnb = conformalRankBigInt(5, "0.1");
const built = buildSignedConformalReceipt(
  [0.05, 0.12, 0.18, 0.21, 0.25, 0.30, 0.34, 0.42, 0.58],
  "0.1",
  {{ point_prediction: 1.5, candidate_scores: [0.2, 0.55, 0.61, 0.9], sign_seed_hex: "{DEMO_SEED_HEX}" }}
);
const jsVer = verifyReceipt(built.raw_json);
const tampered = JSON.parse(built.raw_json);
tampered.k = 8;
const jsTamperVer = verifyReceipt(JSON.stringify(tampered));
console.log(JSON.stringify({{ r9, r99, r49, r19, rUnb, receipt: built.receipt, raw: built.raw_json, jsVer, jsTamperVer }}));
"""
    res = _run_node(driver)
    assert res["r9"]["k"] == 9
    assert res["r9"]["unbounded"] is False
    assert res["r99"]["k"] == 43
    assert res["r99"]["float_k"] == 44  # real IEEE-754 float drift caught by BigInt!
    assert res["r49"]["k"] == 21
    assert res["r49"]["float_k"] == 22  # real IEEE-754 float drift caught by BigInt!
    assert res["r19"]["k"] == 19
    assert res["rUnb"]["k"] == 6
    assert res["rUnb"]["unbounded"] is True

    receipt = res["receipt"]
    assert receipt["schema"] == "xl.mind.conformal.receipt.v1"
    assert receipt["k"] == 9
    assert receipt["q_hat"] == pytest.approx(0.58)
    assert receipt["prediction_set_indices"] == [0, 1]
    assert res["jsVer"] == {
        "ok": True,
        "schema": "xl.mind.conformal.receipt.v1",
        "digest_ok": True,
        "signature_ok": True,
        "errors": [],
    }
    assert res["jsTamperVer"]["ok"] is False

    # Cross-check SHA-256 + Ed25519 signature in Python!
    unsigned = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "signature")}
    py_canon = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    py_digest = hashlib.sha256(py_canon).hexdigest()
    assert receipt["receipt_sha256"] == py_digest
    sig_obj = receipt["signature"]
    assert ed25519.verify(
        bytes.fromhex(sig_obj["public_key_hex"]),
        bytes.fromhex(py_digest),
        bytes.fromhex(sig_obj["signature_hex"]),
    )


# ---------------------------------------------------------------------------
# IN071: Adversarial WASM inspector parity tests
# ---------------------------------------------------------------------------


def test_node_wasm_inspector_parity_and_adversarial_cases() -> None:
    core_js = _extract_between(VERIFIER_HTML, VERIFIER_CORE_START, VERIFIER_CORE_END)

    syn_ok = bytes([
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        0x03, 0x02, 0x01, 0x00,
        0x05, 0x04, 0x01, 0x01, 0x02, 0x10,
        0x07, 0x06, 0x01, 0x02, 0x66, 0x6E, 0x00, 0x00,
        0x0A, 0x17, 0x01, 0x15, 0x00, 0xFD, 0x0C,
        *([0] * 16), 0x1A, 0x0B,
    ])
    syn_start = bytes([
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        0x03, 0x02, 0x01, 0x00,
        0x08, 0x01, 0x00,
        0x0A, 0x04, 0x01, 0x02, 0x00, 0x0B,
    ])
    syn_dup = bytes([
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        0x03, 0x02, 0x01, 0x00,
        0x07, 0x09, 0x02, 0x01, 0x61, 0x00, 0x00, 0x01, 0x61, 0x00, 0x00,
        0x0A, 0x04, 0x01, 0x02, 0x00, 0x0B,
    ])
    syn_imp = bytes([
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        0x02, 0x08, 0x01, 0x02, 0x65, 0x6E, 0x01, 0x66, 0x00, 0x00,
    ])
    syn_leb_overflow = bytes([
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x0A, 0xFF, 0xFF, 0xFF, 0xFF, 0x1F,
    ])
    syn_bad_magic = b"NOPE\x01\x00\x00\x00"

    valid_binaries = {
        "xeno_tans11": TANS11_WASM.read_bytes(),
        "xeno_lie_so3": LIE_SO3_WASM.read_bytes(),
        "syn_ok": syn_ok,
        "syn_start": syn_start,
        "syn_dup": syn_dup,
        "syn_imp": syn_imp,
    }
    bad_binaries = {
        "leb_overflow": syn_leb_overflow,
        "bad_magic": syn_bad_magic,
    }

    py_ok = {k: verify_wasm_zero_imports(b) for k, b in valid_binaries.items()}
    py_sha = {k: hashlib.sha256(b).hexdigest() for k, b in valid_binaries.items()}
    for k, b in bad_binaries.items():
        with pytest.raises(ValueError):
            verify_wasm_zero_imports(b)

    driver = f"""
{core_js}
const validBins = {json.dumps({k: base64.b64encode(v).decode("ascii") for k, v in valid_binaries.items()})};
const badBins = {json.dumps({k: base64.b64encode(v).decode("ascii") for k, v in bad_binaries.items()})};
const okOut = {{}};
const badOut = {{}};
for (const [k, b64] of Object.entries(validBins)) {{
  const buf = new Uint8Array(Buffer.from(b64, "base64"));
  okOut[k] = inspectWasmZeroImports(buf);
}}
const synOkValid = WebAssembly.validate(Buffer.from(validBins.syn_ok, "base64"));
for (const [k, b64] of Object.entries(badBins)) {{
  const buf = new Uint8Array(Buffer.from(b64, "base64"));
  try {{
    inspectWasmZeroImports(buf);
    badOut[k] = null;
  }} catch (e) {{
    badOut[k] = e.message;
  }}
}}
console.log(JSON.stringify({{ okOut, badOut, synOkValid }}));
"""
    res = _run_node(driver)
    assert res["synOkValid"] is True
    for name in valid_binaries:
        js_info = res["okOut"][name]
        py_info = py_ok[name]
        for field in (
            "bytes", "version", "imports", "exports",
            "has_simd128", "has_start_section", "duplicate_exports", "memory_limits",
        ):
            assert js_info[field] == py_info[field], f"{name}.{field}: js={js_info[field]} py={py_info[field]}"
        assert js_info["sha256"] == py_sha[name]

    assert res["okOut"]["xeno_tans11"]["imports"] == 0
    assert res["okOut"]["syn_start"]["has_start_section"] is True
    assert res["okOut"]["syn_dup"]["duplicate_exports"] == ["a"]
    assert res["okOut"]["syn_imp"]["imports"] == 1
    assert "u32 LEB128 overflow" in res["badOut"]["leb_overflow"]
    assert "magic" in res["badOut"]["bad_magic"]


# ---------------------------------------------------------------------------
# Frontier Lab core JS math & live zero-import WASM checks
# ---------------------------------------------------------------------------


def test_frontier_lab_core_symplectic_tropical_and_sha256() -> None:
    core_js = _extract_between(FRONTIER_HTML, FRONTIER_CORE_START, FRONTIER_CORE_END)
    sample_text = "XENO-FRONTIER-LAB café 0123456789"
    expected_sha = hashlib.sha256(sample_text.encode("utf-8")).hexdigest()
    driver = f"""
{core_js}
const sha = sha256Hex({json.dumps(sample_text)});
const harm = simulateHarmonic(0.005, 4000);
const kep = simulateKepler(0.5, 0.005, 2000);
const fwOk = tropicalFloydWarshall([
  [0, 3, Infinity, 7],
  [8, 0, 2, Infinity],
  [5, Infinity, 0, 1],
  [2, Infinity, Infinity, 0],
]);
const fwNeg = tropicalFloydWarshall([
  [0, 1, Infinity],
  [Infinity, 0, -3],
  [1, Infinity, 0],
]);
const vit = tropicalViterbi([0.5, 1.2], [[0.3, 1.4], [1.1, 0.4]], [[0.2, 1.8, 2.5], [2.2, 0.4, 0.3]], [0, 1, 2, 0]);
console.log(JSON.stringify({{
  sha,
  eulerDh: harm.euler.maxDh,
  verletDh: harm.verlet.maxDh,
  yoshidaDh: harm.yoshida.maxDh,
  keplerDlz: kep.maxDlz,
  fwOk,
  fwNeg,
  vitPath: vit.path,
  vitCost: vit.min_cost,
}}));
"""
    res = _run_node(driver)
    assert res["sha"] == expected_sha
    assert res["yoshidaDh"] < 1e-10
    assert res["yoshidaDh"] < res["verletDh"] < res["eulerDh"]
    assert res["keplerDlz"] < 1e-11
    assert res["fwOk"]["negative_cycle"] is False
    assert res["fwOk"]["dist"][0] == [0, 3, 5, 6]
    assert res["fwNeg"]["negative_cycle"] is True
    assert res["vitPath"] == [0, 1, 1, 0]
    assert res["vitCost"] == pytest.approx(4.5)
