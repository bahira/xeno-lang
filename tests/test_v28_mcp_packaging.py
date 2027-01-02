# SPDX-License-Identifier: MIT
"""Zero-NumPy tests for Wave-1 MCP 2025-06-18 additions, conformal tool, and wheel packaging helpers."""
from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from xlc_core import ed25519, mcp_mind, paths  # noqa: E402


def _call_tool_raw(
    srv: mcp_mind.McpMindServer, name: str, arguments: dict[str, Any] | None = None
) -> dict[str, Any]:
    resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments if arguments is not None else {}},
        }
    )
    assert isinstance(resp, dict)
    assert "result" in resp, f"Unexpected RPC error: {resp}"
    return resp["result"]


def _call_tool(
    srv: mcp_mind.McpMindServer, name: str, arguments: dict[str, Any] | None = None
) -> tuple[bool, dict[str, Any]]:
    res = _call_tool_raw(srv, name, arguments)
    parsed = json.loads(res["content"][0]["text"])
    if not res["isError"]:
        assert res["structuredContent"] == parsed
    return bool(res["isError"]), parsed


def test_no_numpy_import_guard() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, %r); "
                "sys.modules['numpy'] = None; "
                "import xlc_core.mcp_mind, xlc_core.paths, xlc_core.wasm, xlc_core.ed25519; "
                "print('NO_NUMPY_OK')"
            )
            % str(ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "NO_NUMPY_OK"


def test_output_schema_and_structured_content() -> None:
    srv = mcp_mind.McpMindServer()
    t_list = srv.handle_message({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
    assert isinstance(t_list, dict)
    tools = t_list["result"]["tools"]
    assert len(tools) == 21
    for tool in tools:
        assert "outputSchema" in tool, f"Missing outputSchema on {tool['name']}"
        assert tool["outputSchema"].get("type") == "object"

    res = _call_tool_raw(srv, "xl_mind_info", {})
    assert res["isError"] is False
    parsed = json.loads(res["content"][0]["text"])
    assert res["structuredContent"] == parsed
    assert parsed["name"] == "xl-mind"
    assert parsed["xpv4_abi"] == "0x00040101"

    err_res = _call_tool_raw(srv, "xl_mind_info", {"bogus": 1})
    assert err_res["isError"] is True
    assert "structuredContent" not in err_res


def test_json_depth_guard_returns_32602() -> None:
    srv = mcp_mind.McpMindServer()

    # Depth 65 object -> -32602
    deep: Any = 1
    for _ in range(65):
        deep = {"a": deep}
    resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 77,
            "method": "tools/call",
            "params": {"name": "xl_mind_info", "arguments": deep},
        }
    )
    assert isinstance(resp, dict)
    assert resp["id"] == 77
    assert resp["error"]["code"] == -32602

    # Extreme nesting via handle_raw (RecursionError / depth guard) -> -32602
    raw_bomb = (b"[" * 1500) + (b"]" * 1500)
    raw_resp = srv.handle_raw(raw_bomb)
    assert isinstance(raw_resp, dict)
    assert raw_resp["error"]["code"] == -32602

    # Deeply nested array in batch -> top-level -32602
    deep_list: Any = 0
    for _ in range(65):
        deep_list = [deep_list]
    batch_resp = srv.handle_message([deep_list])
    assert isinstance(batch_resp, dict)
    assert batch_resp["error"]["code"] == -32602
    assert "64" in batch_resp["error"]["message"]

    # Boundary: total container depth == 64 is accepted (3 wrapper dicts + 61 nested = 64)
    ok_nested: Any = 1
    for _ in range(61):
        ok_nested = {"a": ok_nested}
    ok_resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 78,
            "method": "tools/call",
            "params": {"name": "xl_mind_info", "arguments": ok_nested},
        }
    )
    assert isinstance(ok_resp, dict)
    assert "result" in ok_resp
    assert ok_resp["result"]["isError"] is True  # unexpected arg 'a', NOT depth error


def test_resource_templates_and_path_traversal_rejection() -> None:
    srv = mcp_mind.McpMindServer()
    t_resp = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "resources/templates/list"})
    assert isinstance(t_resp, dict)
    templates = t_resp["result"]["resourceTemplates"]
    uri_templates = {t["uriTemplate"] for t in templates}
    assert uri_templates == {"xl-mind://header/{name}", "xl-mind://stdlib/{mod}"}

    # Valid runtime header read
    h_resp = srv.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "xl-mind://header/xl_qubo_bnb.h"}}
    )
    assert isinstance(h_resp, dict) and "result" in h_resp
    h_content = h_resp["result"]["contents"][0]
    assert h_content["uri"] == "xl-mind://header/xl_qubo_bnb.h"
    assert h_content["mimeType"] == "text/x-c"
    assert len(h_content["text"]) > 100

    # Valid stdlib module read (both without and with .xl extension)
    for mod_uri in ("xl-mind://stdlib/tensor", "xl-mind://stdlib/tensor.xl"):
        s_resp = srv.handle_message(
            {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": mod_uri}}
        )
        assert isinstance(s_resp, dict) and "result" in s_resp
        assert s_resp["result"]["contents"][0]["mimeType"] == "text/plain"
        assert len(s_resp["result"]["contents"][0]["text"]) > 50

    # Missing valid-shaped header / stdlib -> -32002
    for missing_uri in ("xl-mind://header/does_not_exist.h", "xl-mind://stdlib/does_not_exist"):
        m_resp = srv.handle_message(
            {"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": missing_uri}}
        )
        assert isinstance(m_resp, dict)
        assert m_resp["error"]["code"] == -32002

    # Traversal / disallowed chars -> -32602
    bad_uris = (
        "xl-mind://header/../pyproject.toml",
        "xl-mind://header/sub/xl_qubo_bnb.h",
        "xl-mind://header/xl_qubo_bnb.h\\..\\evil",
        "xl-mind://header/a..b.h",
        "xl-mind://header/foo%2fbar.h",
        "xl-mind://header/not_a_header.py",
        "xl-mind://header/.hidden.h",
        "xl-mind://stdlib/../pyproject.toml",
        "xl-mind://stdlib/sub/tensor",
        "xl-mind://stdlib/tensor\\..\\evil",
        "xl-mind://stdlib/foo.py",
        "xl-mind://stdlib/a..b",
        "xl-mind://stdlib/foo%2fbar",
        "xl-mind://stdlib/",
        "xl-mind://header/",
    )
    for bad_uri in bad_uris:
        b_resp = srv.handle_message(
            {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": bad_uri}}
        )
        assert isinstance(b_resp, dict), f"No response for {bad_uri}"
        assert b_resp["error"]["code"] == -32602, f"Expected -32602 for {bad_uri}, got {b_resp}"


def test_tool_verify_wasm_asset_and_malformed() -> None:
    srv = mcp_mind.McpMindServer()
    wasm_path = ROOT / "docs" / "assets" / "xeno_se3_planner.wasm"
    assert wasm_path.is_file()
    raw = wasm_path.read_bytes()
    expected_sha = hashlib.sha256(raw).hexdigest()

    is_err, res_path = _call_tool(srv, "xl_mind_verify_wasm", {"path": str(wasm_path)})
    assert not is_err, res_path
    assert set(res_path.keys()) == {
        "ok",
        "sha256",
        "bytes",
        "version",
        "imports",
        "exports",
        "has_simd128",
        "has_start_section",
        "duplicate_exports",
        "memory_limits",
    }
    assert res_path["ok"] is True
    assert res_path["sha256"] == expected_sha
    assert res_path["bytes"] == len(raw)
    assert res_path["version"] == 1
    assert res_path["imports"] == 0
    assert res_path["has_simd128"] is True
    assert res_path["has_start_section"] is False
    assert res_path["duplicate_exports"] == []
    assert isinstance(res_path["memory_limits"], list)

    # Same result via wasm_base64
    b64 = base64.b64encode(raw).decode("ascii")
    is_err, res_b64 = _call_tool(srv, "xl_mind_verify_wasm", {"wasm_base64": b64})
    assert not is_err, res_b64
    assert res_b64 == res_path

    # Malformed WASM -> isError=True
    for bad_b64 in (
        base64.b64encode(b"not-a-wasm").decode("ascii"),
        base64.b64encode(b"\x00asm\x02\x00\x00\x00").decode("ascii"),
        base64.b64encode(b"\x00asm\x01\x00\x00\x00\x02\x10").decode("ascii"),
    ):
        is_err, err_out = _call_tool(srv, "xl_mind_verify_wasm", {"wasm_base64": bad_b64})
        assert is_err and "error" in err_out

    # Both or neither args -> isError=True
    is_err, _ = _call_tool(srv, "xl_mind_verify_wasm", {})
    assert is_err
    is_err, _ = _call_tool(srv, "xl_mind_verify_wasm", {"path": str(wasm_path), "wasm_base64": b64})
    assert is_err

    # Oversized base64 payload (> 4 MiB decoded) -> isError=True
    too_big_b64 = base64.b64encode(b"\x00" * (4 * 1024 * 1024 + 1)).decode("ascii")
    is_err, err_big = _call_tool(srv, "xl_mind_verify_wasm", {"wasm_base64": too_big_b64})
    assert is_err and "maximum" in err_big["error"].lower()

    # Path outside allowlist (M051) -> isError=True
    is_err, err_path = _call_tool(srv, "xl_mind_verify_wasm", {"path": "/etc/passwd"})
    assert is_err and "outside allowed directories" in err_path["error"].lower()


def test_tool_conformal_predict_exact_fraction_and_signing() -> None:
    srv = mcp_mind.McpMindServer()

    # Exact Fraction rank: n=9, alpha=0.1 -> (9+1)*(1-1/10) = 9, NOT 10
    scores = [0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6]
    is_err, res = _call_tool(
        srv,
        "xl_mind_conformal_predict",
        {
            "calibration_scores": scores,
            "alpha": 0.1,
            "candidate_scores": [0.5, 0.9, 0.95],
            "point_prediction": 10.0,
        },
    )
    assert not is_err, res
    assert res["n_cal"] == 9
    assert res["alpha_exact"] == "1/10"
    assert res["k"] == 9
    assert res["unbounded"] is False
    assert res["q_hat"] == 0.9
    assert res["prediction_set_mask"] == [True, True, False]
    assert res["prediction_set_indices"] == [0, 1]
    assert res["prediction_set_size"] == 2
    assert res["interval"] == pytest.approx([9.1, 10.9])

    # Float trap: (9+1)*(1-0.7) == 3.0000000000000004 in IEEE 754 float -> math.ceil gives 4!
    # Exact Fraction gives 3.
    is_err, res_trap = _call_tool(
        srv,
        "xl_mind_conformal_predict",
        {"calibration_scores": scores, "alpha": 0.7},
    )
    assert not is_err, res_trap
    assert res_trap["k"] == 3
    assert res_trap["alpha_exact"] == "7/10"
    assert res_trap["q_hat"] == 0.3

    # k > n -> unbounded=True, q_hat=None
    is_err, res_unb = _call_tool(
        srv,
        "xl_mind_conformal_predict",
        {
            "calibration_scores": scores,
            "alpha": 0.05,
            "candidate_scores": [100.0],
            "point_prediction": 5.0,
        },
    )
    assert not is_err, res_unb
    assert res_unb["k"] == 10
    assert res_unb["unbounded"] is True
    assert res_unb["q_hat"] is None
    assert res_unb["prediction_set_mask"] == [True]
    assert res_unb["interval"] is None

    # Signed canonical xl.mind.conformal.receipt.v1 receipt
    is_err, signed = _call_tool(
        srv,
        "xl_mind_conformal_predict",
        {"calibration_scores": scores, "alpha": 0.1, "sign": True},
    )
    assert not is_err, signed
    assert signed["schema"] == "xl.mind.conformal.receipt.v1"
    sig = signed["signature"]
    assert sig["alg"] == "ed25519"
    digest_hex = signed["receipt_sha256"]
    body = {k: v for k, v in signed.items() if k not in ("receipt_sha256", "signature")}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == digest_hex
    assert ed25519.verify(
        bytes.fromhex(sig["public_key_hex"]),
        bytes.fromhex(digest_hex),
        bytes.fromhex(sig["signature_hex"]),
    )

    # Invalid inputs -> isError=True
    for bad in (
        {"calibration_scores": [], "alpha": 0.1},
        {"calibration_scores": [0.1, 0.2], "alpha": 0.0},
        {"calibration_scores": [0.1, 0.2], "alpha": 1.0},
        {"calibration_scores": [0.1, 0.2], "alpha": -0.2},
        {"calibration_scores": [True, 0.2], "alpha": 0.1},
    ):
        is_err, err_out = _call_tool(srv, "xl_mind_conformal_predict", bad)
        assert is_err and "error" in err_out


def test_tool_verify_chain_graceful_or_live() -> None:
    srv = mcp_mind.McpMindServer()
    is_err, res = _call_tool(srv, "xl_mind_verify_chain", {"receipts": []})
    assert not is_err, res
    assert res["ok"] is False
    assert res["length"] == 0
    assert isinstance(res["errors"], list) and len(res["errors"]) >= 1

    # Reject non-dict item
    is_err, err_out = _call_tool(srv, "xl_mind_verify_chain", {"receipts": ["not-a-dict"]})
    assert is_err and "error" in err_out


def test_paths_assets_proofs_and_detect_cpu_isa() -> None:
    assets_dir = paths.find_assets_dir()
    assert assets_dir.is_dir()
    assert (assets_dir / "xeno_se3_planner.wasm").is_file()

    proofs_dir = paths.find_proofs_dir()
    assert proofs_dir.is_dir()
    assert (proofs_dir / "XenoMind.lean").is_file()

    isa = paths.detect_cpu_isa()
    expected_keys = {
        "arch",
        "os",
        "avx2",
        "fma",
        "avx512f",
        "avx512_vnni",
        "avx512_bf16",
        "avx512_fp16",
        "neon",
        "arm_dotprod",
        "arm_fp16",
        "recommended_q8h_backend",
    }
    assert set(isa.keys()) == expected_keys
    assert isa["recommended_q8h_backend"] in ("vnni", "avx2", "neon", "scalar")
    for k in expected_keys - {"arch", "os", "recommended_q8h_backend"}:
        assert isinstance(isa[k], bool)

    # pyproject.toml includes the 3 new share/xl/* data-files entries
    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"share/xl/assets" = ["docs/assets/*.wasm"]' in pyproject_text
    assert '"share/xl/proofs" = ["proofs/XenoMind.lean", "proofs/lean-toolchain"]' in pyproject_text
    assert '"share/xl/mcp" = ["mcp-server.json"]' in pyproject_text
