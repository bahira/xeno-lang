# SPDX-License-Identifier: MIT
"""Tests for stdlib CSV vertical loader and offline Ed25519 HTML verifier."""
from __future__ import annotations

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

from xlc_core.csv_vertical import load_csv_vertical, optimize_csv_vertical
from xlc_core.verticals import score_verifiable_edge, verify_receipt

VERIFIER_HTML = REPO_ROOT / "docs" / "xeno_receipt_verifier.html"
CORE_START = "// === XENO_RECEIPT_VERIFIER_CORE_START ==="
CORE_END = "// === XENO_RECEIPT_VERIFIER_CORE_END ==="
TEST_SEED_HEX = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"


def _extract_core_js() -> str:
    html = VERIFIER_HTML.read_text(encoding="utf-8")
    assert CORE_START in html, "Missing CORE_START marker"
    assert CORE_END in html, "Missing CORE_END marker"
    start = html.index(CORE_START)
    end = html.index(CORE_END) + len(CORE_END)
    assert start < end
    return html[start:end]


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


# ---------------------------------------------------------------------------
# CSV vertical loader & optimizer tests
# ---------------------------------------------------------------------------


def test_csv_portfolio_text_and_file_signed(tmp_path: Path) -> None:
    csv_text = """
    id , expected_return , sector , risk_diag , conflicts

    A , 0.18 , tech , 0.04 , B;
    B , 0.14 , tech , 0.05 , A
    C , 0.12 , health , 0.02 ,
    D , 0.09 , fin , 0.01 ,
    """
    payload = load_csv_vertical(
        "portfolio",
        csv_text,
        target_k=2,
        max_per_sector=1,
        risk_weight=0.5,
    )
    assert len(payload["assets"]) == 4
    assert payload["conflict_pairs"] == [("A", "B")]
    assert payload["risk_matrix"][0][0] == pytest.approx(0.04)
    assert payload["risk_matrix"][0][1] == 0.0

    csv_path = tmp_path / "portfolio.csv"
    csv_path.write_text(csv_text, encoding="utf-8-sig")

    r_text = optimize_csv_vertical(
        "portfolio",
        csv_text,
        target_k=2,
        max_per_sector=1,
        risk_weight=0.5,
        sign_seed_hex=TEST_SEED_HEX,
    )
    r_path = optimize_csv_vertical(
        "portfolio",
        csv_path,
        target_k=2,
        max_per_sector=1,
        risk_weight=0.5,
        sign_seed_hex=TEST_SEED_HEX,
    )
    r_str_path = optimize_csv_vertical(
        "portfolio",
        str(csv_path),
        target_k=2,
        max_per_sector=1,
        risk_weight=0.5,
        sign_seed_hex=TEST_SEED_HEX,
    )

    for receipt in (r_text, r_path, r_str_path):
        ver = verify_receipt(receipt)
        assert ver == {
            "ok": True,
            "schema": "xl.mind.vertical.receipt.v1",
            "digest_ok": True,
            "signature_ok": True,
            "errors": [],
        }
        assert receipt["certified"] is True
        assert receipt["audit"]["feasible"] is True
        assert receipt["decision"]["selected_ids"] == ["A", "C"]
        assert receipt["input_sha256"] == r_text["input_sha256"]


def test_csv_placement_signed_and_dedup(tmp_path: Path) -> None:
    csv_text = "\n".join(
        [
            "id,priority,anti_affinity",
            "api,10,db;worker;",
            "db,12,api",
            "cache,8,",
            "worker,6,api",
        ]
    )
    p = tmp_path / "placement.csv"
    p.write_text(csv_text, encoding="utf-8")

    payload = load_csv_vertical("placement", p, target_k=2)
    assert payload["anti_affinity_pairs"] == [("api", "db"), ("api", "worker")]

    receipt = optimize_csv_vertical(
        "placement", p, target_k=2, sign_seed_hex=TEST_SEED_HEX
    )
    ver = verify_receipt(receipt)
    assert ver["ok"] is True
    assert ver["digest_ok"] is True
    assert ver["signature_ok"] is True
    assert receipt["certified"] is True
    assert receipt["audit"]["feasible"] is True
    assert receipt["decision"]["selected_ids"] == ["db", "cache"]


def test_csv_scheduling_fatigue_dedup_and_signed() -> None:
    csv_text = """
    id,coverage_score,conflicts,fatigue
    S1,12,S2,S4:2.0
    S2,11,S1,S3:1.5
    S3,9,,S2:1.5
    S4,10,,S1:2.0
    """
    payload = load_csv_vertical("scheduling", csv_text, target_k=2, fatigue_weight=1.0)
    assert payload["conflict_pairs"] == [("S1", "S2")]
    assert payload["fatigue_pairs"] == [("S1", "S4", 2.0), ("S2", "S3", 1.5)]

    receipt = optimize_csv_vertical(
        "scheduling",
        csv_text,
        target_k=2,
        fatigue_weight=1.0,
        sign_seed_hex=TEST_SEED_HEX,
    )
    ver = verify_receipt(receipt)
    assert ver["ok"] is True
    assert ver["digest_ok"] is True
    assert ver["signature_ok"] is True
    assert receipt["certified"] is True
    assert receipt["audit"]["feasible"] is True
    assert receipt["decision"]["selected_ids"] == ["S1", "S3"]
    assert receipt["audit"]["net_objective"] == pytest.approx(21.0)
    assert receipt["baseline_greedy"]["greedy_net_objective"] == pytest.approx(20.0)


@pytest.mark.parametrize(
    "domain,csv_text,err_substr",
    [
        ("bogus", "id,expected_return\nA,1\n", "Unsupported vertical domain"),
        ("portfolio", "id,sector\nA,tech\n", "Missing required CSV columns"),
        ("placement", "id,expected_return\nA,1\n", "Missing required CSV columns"),
        ("scheduling", "id,priority\nA,1\n", "Missing required CSV columns"),
        ("portfolio", "id,expected_return\nA,1\nA,2\n", "duplicate id"),
        ("portfolio", "id,expected_return\nA,nan\n", "finite"),
        ("portfolio", "id,expected_return\nA,inf\n", "finite"),
        ("portfolio", "id,expected_return\nA,-inf\n", "finite"),
        ("portfolio", "id,expected_return\nA,abc\n", "invalid float"),
        ("portfolio", "id,expected_return,conflicts\nA,1,A\n", "self-loop"),
        ("portfolio", "id,expected_return,conflicts\nA,1,NOPE\n", "unknown conflicts id"),
        ("placement", "id,priority,anti_affinity\nA,1,A\n", "self-loop"),
        ("placement", "id,priority,anti_affinity\nA,1,GHOST\n", "unknown anti_affinity id"),
        ("scheduling", "id,coverage_score,fatigue\nA,1,A:0.5\n", "self-loop"),
        ("scheduling", "id,coverage_score,fatigue\nA,1,GHOST:0.5\n", "unknown fatigue id"),
        (
            "scheduling",
            "id,coverage_score,fatigue\nA,1,B:1.0\nB,2,A:2.0\n",
            "conflicting symmetric fatigue weight",
        ),
        ("portfolio", "   \n\n", "empty"),
        ("portfolio", "id,expected_return\n\n", "no data rows"),
        ("portfolio", "id,id,expected_return\nA,A,1\n", "duplicate CSV header"),
    ],
)
def test_csv_invalid_inputs_raise_value_error(
    domain: str, csv_text: str, err_substr: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(err_substr)):
        load_csv_vertical(domain, csv_text)


def test_csv_max_per_sector_rejected_for_non_portfolio() -> None:
    with pytest.raises(ValueError, match="only supported for domain='portfolio'"):
        load_csv_vertical("placement", "id,priority\nJ1,5\n", max_per_sector=1)


# ---------------------------------------------------------------------------
# HTML static sanity checks (zero CDNs, balanced core tags, node --check)
# ---------------------------------------------------------------------------


def test_verifier_html_zero_cdns_balanced_tags_and_valid_js() -> None:
    html = VERIFIER_HTML.read_text(encoding="utf-8")

    # Zero external CDNs / network URLs
    assert not re.search(r"https?://", html, flags=re.IGNORECASE), "External URL found"

    # Required backlinks
    for link in ("./index.html", "./xeno_mind_demo.html", "./playground.html"):
        assert f'href="{link}"' in html, f"Missing backlink {link}"

    # Balanced core HTML tags
    void_tags = {"meta", "link", "input", "br", "hr", "img"}
    stack: list[str] = []

    class _Checker(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag not in void_tags:
                stack.append(tag)

        def handle_endtag(self, tag: str) -> None:
            if tag in void_tags:
                return
            assert stack and stack[-1] == tag, f"Mismatched closing tag </{tag}>; stack={stack}"
            stack.pop()

    parser = _Checker()
    parser.feed(html)
    parser.close()
    assert stack == [], f"Unclosed HTML tags: {stack}"

    # Every inline <script> block is offline (no crypto.subtle) and passes `node --check`
    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    assert len(scripts) >= 1
    for i, js in enumerate(scripts):
        assert "crypto.subtle" not in js, f"Script {i} must not depend on crypto.subtle"
        proc = subprocess.run(
            ["node", "--check", "-"],
            input=js,
            text=True,
            capture_output=True,
            check=False,
            timeout=15,
        )
        assert proc.returncode == 0, f"node --check failed on script {i}:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Cross-language Node.js cryptographic interop tests
# ---------------------------------------------------------------------------


def test_node_crypto_primitives_and_canonical_json_interop() -> None:
    core_js = _extract_core_js()
    messages = ["", "abc", "x" * 200, "y" * 300, "héllo 🚀"]
    expected_sha256 = {m: hashlib.sha256(m.encode("utf-8")).hexdigest() for m in messages}
    expected_sha512 = {m: hashlib.sha512(m.encode("utf-8")).hexdigest() for m in messages}

    canon_samples = [
        {"b": 0.0, "a": 1.0, "c": 1, "d": 1e-05, "e": 1e20},
        {"emoji": "🚀", "accent": "café", "ctrl": "\n\t\"\\"},
    ]
    raw_canon_inputs = [
        json.dumps(s, indent=2) for s in canon_samples
    ]
    expected_canon = [
        json.dumps(s, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for s in canon_samples
    ]

    driver = f"""
{core_js}
const msgs = {json.dumps(messages)};
const rawInputs = {json.dumps(raw_canon_inputs)};
const out = {{
  sha256: {{}},
  sha512: {{}},
  canon: rawInputs.map((s) => canonicalJsonText(s)),
}};
for (const m of msgs) {{
  const bytes = utf8Encode(m);
  out.sha256[m] = sha256Hex(bytes);
  out.sha512[m] = bytesToHex(sha512Bytes(bytes));
}}
console.log(JSON.stringify(out));
"""
    res = _run_node(driver)
    assert res["sha256"] == expected_sha256
    assert res["sha512"] == expected_sha512
    assert res["canon"] == expected_canon


def test_node_ed25519_receipt_interop_and_tamper_detection() -> None:
    core_js = _extract_core_js()

    # Portfolio explicitly includes 0.0 and 1.0 float values!
    portfolio = optimize_csv_vertical(
        "portfolio",
        "id,expected_return,sector,risk_diag\nA,1.0,s1,0.0\nB,0.0,s2,0.0\n",
        target_k=1,
        risk_weight=1.0,
        sign_seed_hex=TEST_SEED_HEX,
    )
    placement = optimize_csv_vertical(
        "placement",
        "id,priority,anti_affinity\nJ1,10.0,J2\nJ2,12.0,J1\nJ3,8.0,\n",
        target_k=2,
        sign_seed_hex=TEST_SEED_HEX,
    )
    scheduling = optimize_csv_vertical(
        "scheduling",
        "id,coverage_score,conflicts,fatigue\nS1,12.0,S2,S4:2.0\nS2,11.0,S1,S3:1.5\nS3,9.0,,S2:1.5\nS4,10.0,,S1:2.0\n",
        target_k=2,
        fatigue_weight=1.0,
        sign_seed_hex=TEST_SEED_HEX,
    )
    score = score_verifiable_edge(tamper="none", sign_seed_hex=TEST_SEED_HEX)
    unsigned = optimize_csv_vertical(
        "placement",
        "id,priority\nX1,5.0\nX2,3.0\n",
        target_k=1,
    )

    honest_cases = {
        "portfolio": json.dumps(portfolio, indent=2),
        "placement": json.dumps(placement),
        "scheduling": json.dumps(scheduling),
        "score": json.dumps(score),
        "unsigned": json.dumps(unsigned),
    }

    for name, raw in honest_cases.items():
        py_ver = verify_receipt(json.loads(raw))
        assert py_ver["ok"] is True, f"Python rejected honest {name}: {py_ver}"

    # Verify float .0 tokens are genuinely present in portfolio & placement JSON
    assert "0.0" in honest_cases["portfolio"]
    assert "1.0" in honest_cases["portfolio"]

    # Build tampered raw JSON strings preserving all other numeric tokens verbatim
    t_ids = json.loads(json.dumps(portfolio))
    t_ids["decision"]["selected_ids"][0] = "TAMPERED"

    t_cert = json.loads(json.dumps(portfolio))
    t_cert["certified"] = not t_cert["certified"]

    t_net = json.loads(json.dumps(portfolio))
    t_net["audit"]["net_objective"] = t_net["audit"]["net_objective"] + 0.5

    t_sig = json.loads(json.dumps(portfolio))
    sig_hex = t_sig["signature"]["signature_hex"]
    t_sig["signature"]["signature_hex"] = sig_hex[:-1] + ("0" if sig_hex[-1] != "0" else "1")

    t_score = json.loads(json.dumps(score))
    t_score["result"]["ok"] = False

    tampered_cases = {
        "selected_ids": json.dumps(t_ids),
        "certified": json.dumps(t_cert),
        "net_objective": json.dumps(t_net),
        "signature_hex": json.dumps(t_sig),
        "score_result_ok": json.dumps(t_score),
        "dup_key": '{"schema":"xl.mind.vertical.receipt.v1","schema":"xl.mind.vertical.receipt.v1"}',
    }

    driver = f"""
{core_js}
const honest = {json.dumps(honest_cases)};
const tampered = {json.dumps(tampered_cases)};
const out = {{ honest: {{}}, tampered: {{}} }};
for (const [k, v] of Object.entries(honest)) {{
  out.honest[k] = verifyReceipt(v);
}}
for (const [k, v] of Object.entries(tampered)) {{
  out.tampered[k] = verifyReceipt(v);
}}
console.log(JSON.stringify(out));
"""
    res = _run_node(driver)

    for name in ("portfolio", "placement", "scheduling", "score"):
        ver = res["honest"][name]
        assert ver["ok"] is True, f"JS rejected honest {name}: {ver}"
        assert ver["digest_ok"] is True, f"JS digest_ok false on {name}: {ver}"
        assert ver["signature_ok"] is True, f"JS signature_ok false on {name}: {ver}"
        assert ver["errors"] == [], f"JS errors on {name}: {ver}"

    assert res["honest"]["unsigned"]["ok"] is True
    assert res["honest"]["unsigned"]["digest_ok"] is True
    assert res["honest"]["unsigned"]["signature_ok"] is None

    for name in ("selected_ids", "certified", "net_objective", "score_result_ok"):
        ver = res["tampered"][name]
        assert ver["ok"] is False, f"JS accepted tampered {name}: {ver}"
        assert ver["digest_ok"] is False, f"JS digest_ok true on tampered {name}: {ver}"

    sig_ver = res["tampered"]["signature_hex"]
    assert sig_ver["ok"] is False
    assert sig_ver["digest_ok"] is True
    assert sig_ver["signature_ok"] is False

    assert res["tampered"]["dup_key"]["ok"] is False


def test_embedded_html_samples_pass_python_and_js() -> None:
    html = VERIFIER_HTML.read_text(encoding="utf-8")
    core_js = _extract_core_js()
    samples = {}
    for domain in ("portfolio", "placement", "scheduling"):
        m = re.search(rf"{domain}:\s*'(\{{.*?\}})'", html)
        assert m, f"Missing embedded {domain} sample in verifier HTML"
        raw = m.group(1)
        samples[domain] = raw
        py_ver = verify_receipt(json.loads(raw))
        assert py_ver == {
            "ok": True,
            "schema": "xl.mind.vertical.receipt.v1",
            "digest_ok": True,
            "signature_ok": True,
            "errors": [],
        }, f"Python rejected embedded {domain} sample: {py_ver}"

    driver = f"""
{core_js}
const samples = {json.dumps(samples)};
const out = {{}};
for (const [k, v] of Object.entries(samples)) {{
  out[k] = verifyReceipt(v);
}}
console.log(JSON.stringify(out));
"""
    res = _run_node(driver)
    for domain in ("portfolio", "placement", "scheduling"):
        assert res[domain] == {
            "ok": True,
            "schema": "xl.mind.vertical.receipt.v1",
            "digest_ok": True,
            "signature_ok": True,
            "errors": [],
        }, f"JS rejected embedded {domain} sample: {res[domain]}"
