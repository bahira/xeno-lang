# SPDX-License-Identifier: MIT
"""Zero-dependency tests for XENO-MIND MCP 2025-06-18 server (`xl_mind_mcp.py`).

Must pass with bare Python 3.10+ (NO numpy / torch):
    uv run --no-project --with pytest pytest tests/test_xl_mind_mcp.py -q
"""
from __future__ import annotations

import base64
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from xlc_core import mcp_mind  # noqa: E402

EXPECTED_TOOLS = {
    "xl_mind_info",
    "xl_mind_doctor",
    "xl_mind_solve_qubo",
    "xl_mind_optimize_vertical",
    "xl_mind_verify_receipt",
    "xl_mind_tans_compress",
    "xl_mind_tans_decompress",
    "xl_mind_tans_cycle_check",
    "xl_mind_lie_rollout",
    "xl_mind_pot_verify",
    "xl_mind_plan_se3",
    "xl_mind_check_xl",
    "xl_mind_verify_wasm",
    "xl_mind_verify_chain",
    "xl_mind_conformal_predict",
    "xl_mind_tropical_solve",
    "xl_mind_symplectic_sim",
    "xl_mind_compile_inequality",
    "xl_mind_diff_receipts",
    "xl_mind_fmt_xl",
    "xl_mind_optimize_csv",
}

EXPECTED_RESOURCES = {
    "xl-mind://info",
    "xl-mind://doctor",
    "xl-mind://headers",
    "xl-mind://lean-proofs",
    "xl-mind://receipt-schemas",
}

EXPECTED_PROMPTS = {
    "neuro_symbolic_qubo_audit",
    "verifiable_edge_scorer",
    "se3_motion_audit",
    "conformal_calibration_audit",
    "tropical_path_proof",
    "symplectic_drift_check",
}


def _frame_cl(payload: Any, *, include_content_type: bool = False) -> bytes:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    prefix = b""
    if include_content_type:
        prefix = b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n"
    return prefix + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


def _parse_cl_stream(data: bytes) -> list[Any]:
    out: list[Any] = []
    pos = 0
    while pos < len(data):
        sep = data.find(b"\r\n\r\n", pos)
        assert sep != -1, f"Missing header terminator in: {data[pos:]!r}"
        header_block = data[pos:sep].decode("ascii")
        length = None
        for line in header_block.split("\r\n"):
            if line.lower().startswith("content-length:"):
                length = int(line.split(":", 1)[1].strip())
        assert length is not None, f"Missing Content-Length in header: {header_block!r}"
        start = sep + 4
        end = start + length
        assert end <= len(data), "Truncated Content-Length body"
        out.append(json.loads(data[start:end].decode("utf-8")))
        pos = end
    return out


def _run_mcp_stdio(raw_in: bytes) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, str(ROOT / "xl_mind_mcp.py")],
        input=raw_in,
        capture_output=True,
        cwd=str(ROOT),
        check=False,
    )


def _call_tool(srv: mcp_mind.McpMindServer, name: str, arguments: dict[str, Any] | None = None) -> tuple[bool, Any]:
    resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments if arguments is not None else {}},
        }
    )
    assert isinstance(resp, dict)
    assert "result" in resp, f"Unexpected error response: {resp}"
    res = resp["result"]
    content = res["content"]
    assert len(content) == 1 and content[0]["type"] == "text"
    return bool(res["isError"]), json.loads(content[0]["text"])


def _brute_ising(h: list[float], j_mat: list[list[float]]) -> tuple[int, float]:
    n = len(h)
    best_mask = 0
    best_e = math.inf
    for mask in range(1 << n):
        z = [-1.0 if ((mask >> i) & 1) else 1.0 for i in range(n)]
        e = sum(h[i] * z[i] for i in range(n))
        for i in range(n):
            for j in range(i + 1, n):
                e += j_mat[i][j] * z[i] * z[j]
        if e < best_e:
            best_e = e
            best_mask = mask
    return best_mask, best_e


def _brute_qubo(q_mat: list[list[float]]) -> tuple[int, float]:
    n = len(q_mat)
    best_mask = 0
    best_q = math.inf
    for mask in range(1 << n):
        x = [(mask >> i) & 1 for i in range(n)]
        qv = 0.0
        for i in range(n):
            if x[i]:
                qv += q_mat[i][i]
                for j in range(i + 1, n):
                    if x[j]:
                        qv += q_mat[i][j] + q_mat[j][i]
        if qv < best_q:
            best_q = qv
            best_mask = mask
    return best_mask, best_q


def test_zero_third_party_imports():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, %r); "
                "import xl_mind_mcp; "
                "assert 'numpy' not in sys.modules, 'numpy imported'; "
                "assert 'torch' not in sys.modules, 'torch imported'; "
                "assert hasattr(xl_mind_mcp, 'McpMindServer'); "
                "assert hasattr(xl_mind_mcp, 'print_client_config'); "
                "assert hasattr(xl_mind_mcp, 'main'); "
                "print('ok')"
            )
            % str(ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_stdio_ndjson_framing_batch_and_errors():
    messages = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps([
            {"jsonrpc": "2.0", "method": "notifications/progress"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 4, "method": "no/such/method"},
        ]),
        json.dumps([{"jsonrpc": "2.0", "method": "notifications/only"}]),
        "{not-valid-json",
    ]
    raw_in = ("\n".join(messages) + "\n").encode("utf-8")
    proc = _run_mcp_stdio(raw_in)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    lines = [ln for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    # Expected 4 NDJSON responses: init, ping, batch([tools/list, -32601]), parse error (-32700)
    # Notifications and notification-only batch produce NO output.
    assert len(lines) == 4, lines

    r_init, r_ping, r_batch, r_parse = [json.loads(ln) for ln in lines]
    assert r_init["id"] == 1
    assert r_init["result"]["protocolVersion"] == "2025-06-18"
    assert r_init["result"]["serverInfo"]["name"] == "xl-mind-mcp"
    assert r_init["result"]["serverInfo"]["version"] == "2.9.0"
    assert set(r_init["result"]["capabilities"].keys()) == {"tools", "resources", "prompts"}

    assert r_ping == {"jsonrpc": "2.0", "id": 2, "result": {}}

    assert isinstance(r_batch, list) and len(r_batch) == 2
    assert r_batch[0]["id"] == 3
    tool_names = {t["name"] for t in r_batch[0]["result"]["tools"]}
    assert tool_names == EXPECTED_TOOLS
    assert r_batch[1]["id"] == 4
    assert r_batch[1]["error"]["code"] == -32601

    assert r_parse["id"] is None
    assert r_parse["error"]["code"] == -32700


def test_stdio_content_length_and_mixed_framing():
    raw_in = b"".join([
        _frame_cl({"jsonrpc": "2.0", "id": 10, "method": "initialize"}, include_content_type=True),
        _frame_cl({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        _frame_cl({"jsonrpc": "2.0", "id": 11, "method": "ping"}),
        b"Content-Length: 9\r\n\r\n{badjson!",
    ])
    proc = _run_mcp_stdio(raw_in)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    resps = _parse_cl_stream(proc.stdout)
    assert len(resps) == 3
    assert resps[0]["id"] == 10
    assert resps[0]["result"]["protocolVersion"] == "2025-06-18"
    assert resps[1] == {"jsonrpc": "2.0", "id": 11, "result": {}}
    assert resps[2]["id"] is None
    assert resps[2]["error"]["code"] == -32700


def test_resources_and_prompts():
    srv = mcp_mind.McpMindServer()

    # Resources
    r_list = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "resources/list"})
    assert isinstance(r_list, dict)
    uris = {r["uri"] for r in r_list["result"]["resources"]}
    assert uris == EXPECTED_RESOURCES

    for uri in EXPECTED_RESOURCES:
        r_read = srv.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": uri}}
        )
        assert isinstance(r_read, dict)
        contents = r_read["result"]["contents"]
        assert len(contents) == 1
        assert contents[0]["uri"] == uri
        assert contents[0]["mimeType"] == "application/json"
        data = json.loads(contents[0]["text"])
        if uri == "xl-mind://headers":
            assert data["count"] == len(data["headers"])
            assert data["count"] > 0
            sample = data["headers"][0]
            assert {"name", "bytes", "sha256"} <= set(sample.keys())
            assert len(sample["sha256"]) == 64

    r_missing = srv.handle_message(
        {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "xl-mind://nope"}}
    )
    assert isinstance(r_missing, dict)
    assert r_missing["error"]["code"] == -32002

    # Prompts
    p_list = srv.handle_message({"jsonrpc": "2.0", "id": 4, "method": "prompts/list"})
    assert isinstance(p_list, dict)
    pnames = {p["name"] for p in p_list["result"]["prompts"]}
    assert pnames == EXPECTED_PROMPTS

    for pname in EXPECTED_PROMPTS:
        p_get = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "prompts/get",
                "params": {"name": pname, "arguments": {"domain": "placement"}},
            }
        )
        assert isinstance(p_get, dict)
        assert len(p_get["result"]["messages"]) >= 1
        assert p_get["result"]["messages"][0]["content"]["type"] == "text"

    p_bad = srv.handle_message(
        {"jsonrpc": "2.0", "id": 6, "method": "prompts/get", "params": {"name": "missing_prompt"}}
    )
    assert isinstance(p_bad, dict)
    assert p_bad["error"]["code"] == -32602


def test_tools_info_doctor_qubo():
    srv = mcp_mind.McpMindServer()

    is_err, info = _call_tool(srv, "xl_mind_info")
    assert not is_err
    assert info["name"] == "xl-mind"
    assert info["xpv4_abi"] == "0x00040101"

    is_err, doc = _call_tool(srv, "xl_mind_doctor")
    assert not is_err
    assert doc["ok"] is True

    # Ising formulation
    h = [0.7, -1.1, 0.3, -0.5]
    j_mat = [
        [0.0, 0.9, -0.4, 0.2],
        [0.9, 0.0, 0.6, -0.8],
        [-0.4, 0.6, 0.0, 0.5],
        [0.2, -0.8, 0.5, 0.0],
    ]
    bf_mask, bf_e = _brute_ising(h, j_mat)
    is_err, res_ising = _call_tool(srv, "xl_mind_solve_qubo", {"h": h, "J": j_mat})
    assert not is_err
    assert res_ising["certified"] is True
    assert res_ising["best_mask"] == bf_mask
    assert abs(res_ising["best_energy"] - bf_e) < 1e-12

    # QUBO formulation
    q_mat = [
        [-2.0, 1.5, -0.5],
        [0.0, -1.0, 2.0],
        [0.0, 0.0, -1.5],
    ]
    qb_mask, qb_val = _brute_qubo(q_mat)
    is_err, res_qubo = _call_tool(srv, "xl_mind_solve_qubo", {"Q": q_mat})
    assert not is_err
    assert res_qubo["certified"] is True
    assert res_qubo["best_mask"] == qb_mask
    assert abs(res_qubo["best_qubo"] - qb_val) < 1e-12


def test_tools_tans_lie_pot():
    srv = mcp_mind.McpMindServer()

    # tANS-11 compress + decompress round-trip
    raw = b"XENO-MIND-MCP-tANS11!" * 24
    is_err, comp = _call_tool(
        srv,
        "xl_mind_tans_compress",
        {"data_b64": base64.b64encode(raw).decode("ascii")},
    )
    assert not is_err
    assert comp["in_bytes"] == len(raw)
    assert comp["out_bytes"] > 0
    assert comp["ratio"] < 1.0

    is_err, dec = _call_tool(
        srv,
        "xl_mind_tans_decompress",
        {"compressed_b64": comp["compressed_b64"]},
    )
    assert not is_err
    assert dec["out_bytes"] == len(raw)
    assert base64.b64decode(dec["data_b64"]) == raw

    # Sterile cycle check (both trace_u8 and trace_b64)
    f_a = bytes([(i * 17 + 3) & 0xFF for i in range(64)])
    f_b = bytes([(i * 31 + 11) & 0xFF for i in range(64)])
    trace_cycle = [f_a, f_b, f_a, f_b]
    is_err, cyc_u8 = _call_tool(
        srv,
        "xl_mind_tans_cycle_check",
        {"trace_u8": [list(f) for f in trace_cycle], "threshold": 0.5},
    )
    assert not is_err
    assert cyc_u8["best_lag"] == 2
    assert cyc_u8["is_cycle"] is True

    is_err, cyc_b64 = _call_tool(
        srv,
        "xl_mind_tans_cycle_check",
        {"trace_b64": [base64.b64encode(f).decode("ascii") for f in trace_cycle], "threshold": 0.5},
    )
    assert not is_err
    assert cyc_b64["best_lag"] == 2
    assert cyc_b64["is_cycle"] is True

    # Lie SO(3) rollout
    is_err, lie = _call_tool(
        srv,
        "xl_mind_lie_rollout",
        {"dim": 12, "steps": 10, "scale": 0.08, "backtrack": True},
    )
    assert not is_err
    assert lie["norm_drift"] < 1e-12
    assert lie["backtrack_l2"] is not None and lie["backtrack_l2"] < 1e-11

    # Proof-of-Thought WASM verification (clean + logit tamper)
    pot_asset = ROOT / "docs" / "assets" / "xeno_pot_v2.wasm"
    if not pot_asset.is_file():
        pytest.skip("docs/assets/xeno_pot_v2.wasm not present")
    is_err, pot_ok = _call_tool(
        srv,
        "xl_mind_pot_verify",
        {"wasm_path": str(pot_asset), "tamper": "none"},
    )
    assert not is_err
    assert pot_ok["zero_imports"] is True
    assert pot_ok["has_simd128"] is True
    assert pot_ok["ok"] is True

    is_err, pot_tamper = _call_tool(
        srv,
        "xl_mind_pot_verify",
        {"wasm_path": str(pot_asset), "tamper": "logit"},
    )
    assert not is_err
    assert pot_tamper["zero_imports"] is True
    assert pot_tamper["ok"] is True
    if pot_tamper["mode"] == "live_node":
        assert pot_tamper["tamper_detected"] is True


def test_tools_verticals_and_receipt():
    try:
        import xlc_core.verticals  # noqa: F401
    except ImportError:
        pytest.skip("xlc_core.verticals not yet installed")

    srv = mcp_mind.McpMindServer()
    payload = {
        "assets": [
            {"id": "A", "expected_return": 0.12, "sector": "tech"},
            {"id": "B", "expected_return": 0.08, "sector": "tech"},
            {"id": "C", "expected_return": 0.15, "sector": "energy"},
            {"id": "D", "expected_return": 0.05, "sector": "health"},
        ],
        "risk_matrix": [
            [0.04, 0.01, 0.00, 0.00],
            [0.01, 0.03, 0.01, 0.00],
            [0.00, 0.01, 0.05, 0.01],
            [0.00, 0.00, 0.01, 0.02],
        ],
        "target_k": 2,
    }
    seed_hex = "01" * 32
    is_err, receipt = _call_tool(
        srv,
        "xl_mind_optimize_vertical",
        {"domain": "portfolio", "payload": payload, "sign_seed_hex": seed_hex},
    )
    assert not is_err, receipt
    assert receipt["certified"] is True
    assert receipt["signature"]["alg"] == "ed25519"
    is_err, ver = _call_tool(srv, "xl_mind_verify_receipt", {"receipt": receipt})
    assert not is_err, ver
    assert ver.get("ok") is True or ver.get("valid") is True

    pot_asset = ROOT / "docs" / "assets" / "xeno_pot_v2.wasm"
    if pot_asset.is_file():
        is_err, score_receipt = _call_tool(
            srv,
            "xl_mind_pot_verify",
            {"wasm_path": str(pot_asset), "tamper": "none", "sign_seed_hex": seed_hex},
        )
        assert not is_err, score_receipt
        assert score_receipt["signature"]["alg"] == "ed25519"
        is_err, sver = _call_tool(srv, "xl_mind_verify_receipt", {"receipt": score_receipt})
        assert not is_err, sver
        assert sver.get("ok") is True or sver.get("valid") is True


def test_unknown_tool_and_bad_args():
    srv = mcp_mind.McpMindServer()

    # Unknown tool -> JSON-RPC -32602
    r_unk = srv.handle_message(
        {"jsonrpc": "2.0", "id": 50, "method": "tools/call", "params": {"name": "no_such_tool"}}
    )
    assert isinstance(r_unk, dict)
    assert r_unk["error"]["code"] == -32602

    # Unknown method -> -32601
    r_meth = srv.handle_message({"jsonrpc": "2.0", "id": 51, "method": "bogus/method"})
    assert isinstance(r_meth, dict)
    assert r_meth["error"]["code"] == -32601

    # Invalid request -> -32600
    r_inv = srv.handle_message({"jsonrpc": "1.0", "id": 52, "method": "ping"})
    assert isinstance(r_inv, dict)
    assert r_inv["error"]["code"] == -32600

    # Bad batch -> -32600
    r_empty = srv.handle_message([])
    assert isinstance(r_empty, dict)
    assert r_empty["error"]["code"] == -32600

    # Tool runtime / arg errors -> isError=True
    is_err, err_qubo = _call_tool(srv, "xl_mind_solve_qubo", {})
    assert is_err and "error" in err_qubo

    is_err, err_extra = _call_tool(srv, "xl_mind_info", {"unexpected": 1})
    assert is_err and "error" in err_extra

    is_err, err_b64 = _call_tool(srv, "xl_mind_tans_compress", {"data_b64": "!!!not-base64!!!"})
    assert is_err and "error" in err_b64

    is_err, err_dom = _call_tool(
        srv, "xl_mind_optimize_vertical", {"domain": "invalid", "payload": {}}
    )
    assert is_err and "error" in err_dom

    is_err, err_tamper = _call_tool(srv, "xl_mind_pot_verify", {"tamper": "invalid"})
    assert is_err and "error" in err_tamper


def test_cli_print_config_and_self_test():
    cfg_proc = subprocess.run(
        [sys.executable, str(ROOT / "xl_mind_mcp.py"), "--print-config"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
    )
    assert cfg_proc.returncode == 0, cfg_proc.stderr
    cfg = json.loads(cfg_proc.stdout)
    assert "mcpServers" in cfg and "xl-mind" in cfg["mcpServers"]
    assert cfg["mcpServers"]["xl-mind"]["command"] == "xl-mind-mcp"

    st_proc = subprocess.run(
        [sys.executable, str(ROOT / "xl_mind_mcp.py"), "--self-test"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
    )
    assert st_proc.returncode == 0, st_proc.stdout + st_proc.stderr
    summary = json.loads(st_proc.stdout)
    assert summary["ok"] is True
    assert summary["protocol_version"] == "2025-06-18"
    assert summary["tool_count"] == 21
    assert summary["resource_count"] == 5
    assert summary["prompt_count"] == 6
    assert summary["sandbox_ok"] is True
    assert summary["doctor_ok"] is True
    assert summary["qubo_ok"] is True


def test_tool_plan_se3_and_errors():
    srv = mcp_mind.McpMindServer()

    # Verify schema in tools/list
    t_list = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert isinstance(t_list, dict)
    tools = t_list["result"]["tools"]
    assert len(tools) == 21
    by_name = {t["name"]: t for t in tools}
    assert "xl_mind_plan_se3" in by_name
    schema = by_name["xl_mind_plan_se3"]["inputSchema"]
    assert schema["additionalProperties"] is False
    props = schema["properties"]
    assert set(props["scenario"]["enum"]) == {"quadruped_gait", "drone_6dof_dock", "arm_grasp"}
    assert props["horizon"]["minimum"] == 1 and props["horizon"]["maximum"] == 24
    assert props["latent_dim"]["minimum"] == 0 and props["latent_dim"]["maximum"] == 64
    assert props["max_nodes"]["minimum"] == 0

    # Live stdio call for quadruped_gait H=12
    raw_in = ("\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "xl_mind_plan_se3", "arguments": {"scenario": "quadruped_gait", "horizon": 12}},
        }),
    ]) + "\n").encode("utf-8")
    proc = _run_mcp_stdio(raw_in)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    lines = [ln for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    res_msg = json.loads(lines[1])
    assert res_msg["id"] == 2
    assert res_msg["result"]["isError"] is False
    se3 = json.loads(res_msg["result"]["content"][0]["text"])
    expected_keys = {
        "scenario",
        "horizon",
        "latent_dim",
        "certified",
        "best_mask",
        "best_qubo",
        "best_obj",
        "const_offset",
        "max_ortho_err",
        "latent_norm_drift",
        "goal_geodesic",
        "nodes_visited",
        "states_pruned",
        "elapsed_ms",
        "solver",
    }
    assert set(se3.keys()) == expected_keys
    assert se3["scenario"] == "quadruped_gait"
    assert se3["horizon"] == 12
    assert se3["latent_dim"] == 24
    assert se3["certified"] is True
    assert se3["solver"] == "xl_se3_planner"
    assert se3["max_ortho_err"] < 1e-13
    assert se3["latent_norm_drift"] < 1e-13

    # Other two scenarios + overrides
    for sc in ("drone_6dof_dock", "arm_grasp"):
        is_err, out = _call_tool(
            srv,
            "xl_mind_plan_se3",
            {"scenario": sc, "horizon": 8, "switch_penalty": 0.9, "latent_dim": 0},
        )
        assert not is_err, out
        assert out["certified"] is True
        assert out["latent_dim"] == 0
        assert out["latent_norm_drift"] == 0.0
        assert out["max_ortho_err"] < 1e-13

    # Invalid arguments return isError=True
    for bad_args in (
        {"scenario": "bad_robot"},
        {"horizon": 0},
        {"horizon": 25},
        {"latent_dim": -1},
        {"latent_dim": 65},
        {"max_nodes": -1},
        {"switch_penalty": "not_a_number"},
    ):
        is_err, err_out = _call_tool(srv, "xl_mind_plan_se3", bad_args)
        assert is_err and "error" in err_out, f"Expected error for {bad_args}, got {err_out}"

    # CLI subcommand check
    cli_proc = subprocess.run(
        [sys.executable, str(ROOT / "xl_mind.py"), "se3", "--scenario", "quadruped_gait", "--horizon", "12", "--json"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    cli_out = json.loads(cli_proc.stdout)
    assert cli_out["certified"] is True
    assert cli_out["best_mask"] == se3["best_mask"]
    assert abs(cli_out["best_obj"] - se3["best_obj"]) < 1e-12
    assert cli_out["max_ortho_err"] < 1e-13

    # Optional receipt emission via emit_receipt / sign_seed_hex
    is_err, se3_rec = _call_tool(
        srv,
        "xl_mind_plan_se3",
        {"scenario": "quadruped_gait", "horizon": 12, "sign_seed_hex": "01" * 32},
    )
    assert not is_err, se3_rec
    assert se3_rec["schema"] == "xl.mind.se3.receipt.v1"
    assert se3_rec["signature"]["alg"] == "ed25519"
    is_err, se3_ver = _call_tool(srv, "xl_mind_verify_receipt", {"receipt": se3_rec})
    assert not is_err, se3_ver
    assert se3_ver["ok"] is True and se3_ver["digest_ok"] is True and se3_ver["signature_ok"] is True


def test_m051_security_caps_allowlist_and_notifications(tmp_path, monkeypatch):
    import io

    srv = mcp_mind.McpMindServer()

    # 1. Message cap is 16 MiB
    assert mcp_mind._MAX_CONTENT_LENGTH == 16 * 1024 * 1024

    # 2. Batch > 64 rejected, batch == 64 accepted
    batch_65 = [{"jsonrpc": "2.0", "id": i, "method": "ping"} for i in range(65)]
    r_big = srv.handle_message(batch_65)
    assert isinstance(r_big, dict) and r_big["error"]["code"] == -32600
    batch_64 = [{"jsonrpc": "2.0", "id": i, "method": "ping"} for i in range(64)]
    r_ok = srv.handle_message(batch_64)
    assert isinstance(r_ok, list) and len(r_ok) == 64

    # 3. Header count > 32 rejected
    hdrs = "Content-Type: application/json\r\n" + "".join(f"X-Test-{i}: 1\r\n" for i in range(33)) + "Content-Length: 2\r\n\r\n{}"
    with pytest.raises(mcp_mind._FramingError):
        mcp_mind.read_message(io.BytesIO(hdrs.encode("ascii")))

    # 4. notifications/initialized: no id -> None; with id -> JSON-RPC -32600 error
    assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    r_nid = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "notifications/initialized"})
    assert isinstance(r_nid, dict) and r_nid["error"]["code"] == -32600

    # 5. Tool numeric caps reject extreme values
    is_err, err_steps = _call_tool(srv, "xl_mind_lie_rollout", {"steps": 10**9})
    assert is_err and "error" in err_steps
    is_err, err_nodes = _call_tool(srv, "xl_mind_plan_se3", {"max_nodes": 10**9})
    assert is_err and "error" in err_nodes
    is_err, err_bs = _call_tool(
        srv, "xl_mind_solve_qubo", {"h": [0.0], "J": [[0.0]], "block_size": 999}
    )
    assert is_err and "error" in err_bs
    is_err, err_sw = _call_tool(
        srv, "xl_mind_solve_qubo", {"h": [0.0], "J": [[0.0]], "max_sweeps": 9999}
    )
    assert is_err and "error" in err_sw

    # 6. wasm_path outside allowlist rejected; >16 MiB inside allowlist rejected
    outside = tmp_path / "outside.wasm"
    outside.write_bytes(b"\x00asm\x01\x00\x00\x00")
    is_err, err_out = _call_tool(srv, "xl_mind_pot_verify", {"wasm_path": str(outside)})
    assert is_err and "allowed" in err_out["error"].lower()

    allow_dir = tmp_path / "allowed"
    allow_dir.mkdir()
    huge = allow_dir / "huge.wasm"
    huge.write_bytes(b"\x00" * (16 * 1024 * 1024 + 1))
    srv_allow = mcp_mind.McpMindServer(allow_wasm_dirs=[allow_dir])
    is_err, err_huge = _call_tool(srv_allow, "xl_mind_pot_verify", {"wasm_path": str(huge)})
    assert is_err and "16" in err_huge["error"] or "limit" in err_huge["error"].lower()

    # 7. XL_MIND_ED25519_SEED_HEX env var signs without passing raw seed in JSON-RPC args
    monkeypatch.setenv("XL_MIND_ED25519_SEED_HEX", "02" * 32)
    is_err, rec = _call_tool(
        srv, "xl_mind_plan_se3", {"scenario": "quadruped_gait", "horizon": 8, "emit_receipt": True}
    )
    assert not is_err, rec
    assert rec["signature"]["alg"] == "ed25519"
    is_err, ver = _call_tool(srv, "xl_mind_verify_receipt", {"receipt": rec})
    assert not is_err and ver["signature_ok"] is True


def test_m072_ed25519_compare_digest():
    src = (ROOT / "xlc_core" / "ed25519.py").read_text(encoding="utf-8")
    assert "hmac.compare_digest(" in src



