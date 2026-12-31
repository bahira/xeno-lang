# SPDX-License-Identifier: MIT
"""Zero-NumPy tests for canonical Ed25519 SE(3) receipts (`xl.mind.se3.receipt.v1`)."""
from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xlc_core import mcp_mind
from xlc_core.verticals import plan_se3_receipt, verify_receipt

VERIFIER_HTML = REPO_ROOT / "docs" / "xeno_receipt_verifier.html"
PLANNER_HTML = REPO_ROOT / "docs" / "xeno_se3_planner.html"
VERIFIER_START = "// === XENO_RECEIPT_VERIFIER_CORE_START ==="
VERIFIER_END = "// === XENO_RECEIPT_VERIFIER_CORE_END ==="
PLANNER_START = "// === XENO_SE3_RECEIPT_CORE_START ==="
PLANNER_END = "// === XENO_SE3_RECEIPT_CORE_END ==="
TEST_SEED_HEX = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
DEMO_SEED_HEX = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"


def _extract_block(path: Path, start_marker: str, end_marker: str) -> str:
    text = path.read_text(encoding="utf-8")
    assert start_marker in text, f"Missing {start_marker} in {path}"
    assert end_marker in text, f"Missing {end_marker} in {path}"
    s = text.index(start_marker)
    e = text.index(end_marker) + len(end_marker)
    assert s < e
    return text[s:e]


def _run_node(script: str) -> dict[str, Any]:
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


def _call_tool(
    srv: mcp_mind.McpMindServer, name: str, arguments: dict[str, Any]
) -> tuple[bool, dict[str, Any]]:
    resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    assert isinstance(resp, dict) and "result" in resp, f"Unexpected error: {resp}"
    res = resp["result"]
    return bool(res["isError"]), json.loads(res["content"][0]["text"])


@pytest.mark.parametrize("scenario", ["quadruped_gait", "drone_6dof_dock", "arm_grasp"])
def test_plan_se3_receipt_unsigned_and_signed(scenario: str) -> None:
    unsigned = plan_se3_receipt(scenario=scenario, horizon=12)
    assert unsigned["schema"] == "xl.mind.se3.receipt.v1"
    assert unsigned["scenario"] == scenario
    assert unsigned["horizon"] == 12
    assert unsigned["latent_dim"] == 24
    assert "signature" not in unsigned
    assert unsigned["audit"]["wasm_parity_ready"] is True
    assert unsigned["audit"]["certified"] is True
    assert len(unsigned["audit"]["best_bits"]) == 12
    assert unsigned["audit"]["max_ortho_err"] >= 0.0
    assert unsigned["audit"]["goal_geodesic_dist"] >= 0.0
    assert unsigned["audit"]["best_obj"] <= unsigned["audit"]["greedy_obj"] + 1e-9

    ver_u = verify_receipt(unsigned)
    assert ver_u == {
        "ok": True,
        "schema": "xl.mind.se3.receipt.v1",
        "digest_ok": True,
        "signature_ok": None,
        "errors": [],
    }

    signed = plan_se3_receipt(
        scenario=scenario, horizon=12, sign_seed_hex=TEST_SEED_HEX
    )
    assert signed["signature"]["alg"] == "ed25519"
    ver_s = verify_receipt(signed)
    assert ver_s == {
        "ok": True,
        "schema": "xl.mind.se3.receipt.v1",
        "digest_ok": True,
        "signature_ok": True,
        "errors": [],
    }


def test_plan_se3_receipt_tamper_rejection() -> None:
    base = plan_se3_receipt(
        scenario="quadruped_gait", horizon=12, sign_seed_hex=TEST_SEED_HEX
    )

    t_mask = copy.deepcopy(base)
    t_mask["audit"]["best_mask"] ^= 1
    ver_mask = verify_receipt(t_mask)
    assert ver_mask["ok"] is False
    assert ver_mask["digest_ok"] is False
    assert ver_mask["signature_ok"] is False
    assert any("best_mask" in e for e in ver_mask["errors"])

    t_obj = copy.deepcopy(base)
    t_obj["audit"]["best_obj"] += 1.25
    ver_obj = verify_receipt(t_obj)
    assert ver_obj["ok"] is False
    assert ver_obj["digest_ok"] is False

    t_sig = copy.deepcopy(base)
    sh = t_sig["signature"]["signature_hex"]
    t_sig["signature"]["signature_hex"] = sh[:-1] + ("0" if sh[-1] != "0" else "1")
    ver_sig = verify_receipt(t_sig)
    assert ver_sig["ok"] is False
    assert ver_sig["digest_ok"] is True
    assert ver_sig["signature_ok"] is False

    t_ortho = copy.deepcopy(base)
    t_ortho["audit"]["max_ortho_err"] = -1e-5
    ver_ortho = verify_receipt(t_ortho)
    assert ver_ortho["ok"] is False
    assert any("max_ortho_err" in e for e in ver_ortho["errors"])

    t_geo = copy.deepcopy(base)
    t_geo["audit"]["goal_geodesic_dist"] = -0.1
    ver_geo = verify_receipt(t_geo)
    assert ver_geo["ok"] is False
    assert any("goal_geodesic_dist" in e for e in ver_geo["errors"])

    t_cert = copy.deepcopy(base)
    t_cert["certified"] = False
    ver_cert = verify_receipt(t_cert)
    assert ver_cert["ok"] is False
    assert any("certified" in e for e in ver_cert["errors"])

    t_bits = copy.deepcopy(base)
    t_bits["audit"]["best_bits"] = t_bits["audit"]["best_bits"][:-1]
    ver_bits = verify_receipt(t_bits)
    assert ver_bits["ok"] is False
    assert any("len(audit.best_bits)" in e for e in ver_bits["errors"])


def test_cli_se3_receipt_and_sign() -> None:
    proc_u = subprocess.run(
        [sys.executable, str(REPO_ROOT / "xl_mind.py"), "se3", "--receipt", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_u.returncode == 0, proc_u.stderr
    rec_u = json.loads(proc_u.stdout)
    assert rec_u["schema"] == "xl.mind.se3.receipt.v1"
    assert "signature" not in rec_u
    assert verify_receipt(rec_u)["ok"] is True

    proc_s = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "xl_mind.py"),
            "se3",
            "--scenario",
            "drone_6dof_dock",
            "--horizon",
            "10",
            "--receipt",
            "--sign-seed-hex",
            TEST_SEED_HEX,
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_s.returncode == 0, proc_s.stderr
    rec_s = json.loads(proc_s.stdout)
    assert rec_s["schema"] == "xl.mind.se3.receipt.v1"
    assert rec_s["scenario"] == "drone_6dof_dock"
    assert rec_s["horizon"] == 10
    assert rec_s["signature"]["alg"] == "ed25519"
    ver = verify_receipt(rec_s)
    assert ver["ok"] is True and ver["signature_ok"] is True


def test_mcp_plan_se3_receipt_flow() -> None:
    srv = mcp_mind.McpMindServer()

    # Unsigned receipt via emit_receipt=True
    is_err, rec_u = _call_tool(
        srv,
        "xl_mind_plan_se3",
        {"scenario": "arm_grasp", "horizon": 10, "emit_receipt": True},
    )
    assert not is_err, rec_u
    assert rec_u["schema"] == "xl.mind.se3.receipt.v1"
    assert "signature" not in rec_u
    is_err, ver_u = _call_tool(srv, "xl_mind_verify_receipt", {"receipt": rec_u})
    assert not is_err and ver_u["ok"] is True and ver_u["signature_ok"] is None

    # Signed receipt via sign_seed_hex (implicitly emits receipt)
    is_err, rec_s = _call_tool(
        srv,
        "xl_mind_plan_se3",
        {"scenario": "quadruped_gait", "horizon": 12, "sign_seed_hex": DEMO_SEED_HEX},
    )
    assert not is_err, rec_s
    assert rec_s["schema"] == "xl.mind.se3.receipt.v1"
    assert rec_s["signature"]["alg"] == "ed25519"
    is_err, ver_s = _call_tool(srv, "xl_mind_verify_receipt", {"receipt": rec_s})
    assert not is_err
    assert ver_s["ok"] is True and ver_s["digest_ok"] is True and ver_s["signature_ok"] is True


def test_se3_html_zero_cdn_and_js_syntax() -> None:
    for html_path in (PLANNER_HTML, VERIFIER_HTML):
        html = html_path.read_text(encoding="utf-8")
        assert not re.search(r"https?://", html, flags=re.IGNORECASE), f"External URL in {html_path}"
        assert 'id="themeToggle"' in html, f"Missing themeToggle in {html_path}"

        void_tags = {"meta", "link", "input", "br", "hr", "img"}
        stack: list[str] = []

        class _Chk(HTMLParser):
            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                if tag not in void_tags:
                    stack.append(tag)

            def handle_endtag(self, tag: str) -> None:
                if tag in void_tags:
                    return
                assert stack and stack[-1] == tag, f"Tag mismatch </{tag}> in {html_path}"
                stack.pop()

        parser = _Chk()
        parser.feed(html)
        parser.close()
        assert stack == [], f"Unclosed tags in {html_path}: {stack}"

        scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
        assert len(scripts) >= 1
        for i, js in enumerate(scripts):
            assert "crypto.subtle" not in js, f"Unexpected crypto.subtle in {html_path} script {i}"
            proc = subprocess.run(
                ["node", "--check", "-"],
                input=js,
                text=True,
                capture_output=True,
                check=False,
                timeout=15,
            )
            assert proc.returncode == 0, f"node --check failed in {html_path} script {i}:\n{proc.stderr}"

    planner_text = PLANNER_HTML.read_text(encoding="utf-8")
    assert "xeno_se3_planner.wasm" in planner_text
    assert "DEMO ONLY" in planner_text
    assert "xl.mind.se3.receipt.v1" in planner_text

    verifier_text = VERIFIER_HTML.read_text(encoding="utf-8")
    assert "btn-sample-se3" in verifier_text
    assert "_checkSe3Consistency" in verifier_text


def test_cross_language_se3_receipt_parity() -> None:
    verifier_js = _extract_block(VERIFIER_HTML, VERIFIER_START, VERIFIER_END)
    planner_js = _extract_block(PLANNER_HTML, PLANNER_START, PLANNER_END)

    # 1. Python-signed SE(3) receipt verified inside verifier HTML JS
    py_receipt = plan_se3_receipt(
        scenario="quadruped_gait", horizon=12, sign_seed_hex=TEST_SEED_HEX
    )
    py_raw = json.dumps(py_receipt, indent=2)
    t_mask = copy.deepcopy(py_receipt)
    t_mask["audit"]["best_mask"] ^= 1

    # 2. Embedded SE(3) sample in xeno_receipt_verifier.html verified in Python & JS
    v_html = VERIFIER_HTML.read_text(encoding="utf-8")
    m = re.search(r"se3:\s*'(\{.*?\})'", v_html)
    assert m, "Missing embedded se3 sample in xeno_receipt_verifier.html"
    emb_raw = m.group(1)
    assert verify_receipt(json.loads(emb_raw)) == {
        "ok": True,
        "schema": "xl.mind.se3.receipt.v1",
        "digest_ok": True,
        "signature_ok": True,
        "errors": [],
    }

    # 3. JS-generated receipt from xeno_se3_planner.html verified in BOTH JS verifier and Python
    snap = {
        "scenario": "quadruped_gait",
        "horizon": 12,
        "switch_penalty": 0.65,
        "latent_dim": 24,
        "solver": "xl_se3_planner",
        "certified": True,
        "best_mask": py_receipt["audit"]["best_mask"],
        "best_qubo": py_receipt["plan"]["best_qubo"],
        "const_offset": py_receipt["plan"]["const_offset"],
        "best_obj": py_receipt["audit"]["best_obj"],
        "greedy_obj": py_receipt["audit"]["greedy_obj"],
        "max_ortho_err": py_receipt["audit"]["max_ortho_err"],
        "latent_norm_drift": 0.0,
        "goal_geodesic_dist": py_receipt["audit"]["goal_geodesic_dist"],
        "nodes_visited": py_receipt["audit"]["nodes_visited"],
        "pruned_subtrees": py_receipt["audit"]["pruned_subtrees"],
        "elapsed_ms": 0.123,
    }

    driver = f"""
{verifier_js}
{planner_js}
const pyRaw = {json.dumps(py_raw)};
const pyTamperedRaw = {json.dumps(json.dumps(t_mask))};
const embRaw = {json.dumps(emb_raw)};
const snap = {json.dumps(snap)};
const built = buildSe3Receipt(snap, {json.dumps(DEMO_SEED_HEX)});
const out = {{
  py_in_js: verifyReceipt(pyRaw),
  py_tampered_in_js: verifyReceipt(pyTamperedRaw),
  emb_in_js: verifyReceipt(embRaw),
  js_self_verified: built.selfVerified,
  js_in_verifier: verifyReceipt(built.receiptJson),
  js_receipt_json: built.receiptJson,
}};
console.log(JSON.stringify(out));
"""
    res = _run_node(driver)
    assert res["py_in_js"] == {
        "ok": True,
        "schema": "xl.mind.se3.receipt.v1",
        "digest_ok": True,
        "signature_ok": True,
        "errors": [],
    }
    assert res["py_tampered_in_js"]["ok"] is False
    assert res["py_tampered_in_js"]["digest_ok"] is False
    assert res["py_tampered_in_js"]["signature_ok"] is False
    assert res["emb_in_js"] == {
        "ok": True,
        "schema": "xl.mind.se3.receipt.v1",
        "digest_ok": True,
        "signature_ok": True,
        "errors": [],
    }
    assert res["js_self_verified"] is True
    assert res["js_in_verifier"] == {
        "ok": True,
        "schema": "xl.mind.se3.receipt.v1",
        "digest_ok": True,
        "signature_ok": True,
        "errors": [],
    }

    # Verify JS-generated receipt inside Python verify_receipt()
    js_rec_obj = json.loads(res["js_receipt_json"])
    assert verify_receipt(js_rec_obj) == {
        "ok": True,
        "schema": "xl.mind.se3.receipt.v1",
        "digest_ok": True,
        "signature_ok": True,
        "errors": [],
    }
