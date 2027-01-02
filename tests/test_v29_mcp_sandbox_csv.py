# SPDX-License-Identifier: MIT
"""Zero-NumPy tests for v2.9 Wave-1 MCP tools, sandbox policy, schemas, prompts, and csv_vertical M069."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xlc_core import csv_vertical, mcp_mind  # noqa: E402
from xlc_core.verticals import (  # noqa: E402
    compile_linear_inequality_qubo,
    optimize_vertical,
    receipt_sha256,
    verify_receipt,
)

TEST_SEED_HEX = "03" * 32


def _call_tool(
    srv: mcp_mind.McpMindServer,
    name: str,
    arguments: dict[str, Any] | None = None,
) -> tuple[bool, Any, dict[str, Any]]:
    resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments if arguments is not None else {}},
        }
    )
    assert isinstance(resp, dict)
    assert "result" in resp, f"Expected result, got {resp}"
    res = resp["result"]
    data = json.loads(res["content"][0]["text"])
    if not res["isError"]:
        assert res.get("structuredContent") == data
    return bool(res["isError"]), data, res


# ---------------------------------------------------------------------------
# M069: csv_vertical max_per_sector column + edge_list_csv
# ---------------------------------------------------------------------------


def test_csv_max_per_sector_column_forward_match_and_conflicts() -> None:
    csv_text = """
    id,expected_return,sector,risk_diag,max_per_sector
    A,0.20,tech,0.02,1
    B,0.18,tech,0.02,1
    C,0.12,health,0.01,1
    D,0.05,fin,0.01,
    """
    # Forwarded when caller omits max_per_sector.
    payload = csv_vertical.load_csv_vertical("portfolio", csv_text, target_k=2)
    assert payload["max_per_sector"] == 1
    receipt = csv_vertical.optimize_csv_vertical(
        "portfolio", csv_text, target_k=2, sign_seed_hex=TEST_SEED_HEX
    )
    assert receipt["certified"] is True
    assert receipt["audit"]["max_per_sector"] == 1
    assert receipt["decision"]["selected_ids"] == ["A", "C"]
    assert verify_receipt(receipt)["ok"] is True

    # Matching explicit caller value accepted.
    payload_same = csv_vertical.load_csv_vertical("portfolio", csv_text, target_k=2, max_per_sector=1)
    assert payload_same["max_per_sector"] == 1

    # Conflicting caller value rejected.
    with pytest.raises(ValueError, match="conflicting max_per_sector"):
        csv_vertical.load_csv_vertical("portfolio", csv_text, target_k=2, max_per_sector=2)

    # Conflicting row values rejected.
    bad_rows = "id,expected_return,sector,max_per_sector\nA,0.2,tech,1\nB,0.1,tech,2\n"
    with pytest.raises(ValueError, match="conflicting max_per_sector"):
        csv_vertical.load_csv_vertical("portfolio", bad_rows)

    # Invalid values rejected.
    for bad_val in ("0", "-1", "1.5", "abc"):
        with pytest.raises(ValueError, match="max_per_sector"):
            csv_vertical.load_csv_vertical(
                "portfolio", f"id,expected_return,max_per_sector\nA,0.1,{bad_val}\n"
            )

    # Non-portfolio domain rejects max_per_sector column.
    with pytest.raises(ValueError, match="only supported for domain='portfolio'"):
        csv_vertical.load_csv_vertical(
            "placement", "id,priority,max_per_sector\nJ1,5,1\n"
        )


def test_csv_edge_list_sparse_all_domains_and_errors(tmp_path: Path) -> None:
    # Portfolio sparse conflict edge list (file path).
    pf_csv = "id,expected_return,sector\nA,0.20,tech\nB,0.18,health\nC,0.12,fin\n"
    el_path = tmp_path / "pf_edges.csv"
    el_path.write_text("u,v\nB,A\nA,B\n", encoding="utf-8-sig")
    pf_payload = csv_vertical.load_csv_vertical("portfolio", pf_csv, target_k=2, edge_list_csv=el_path)
    assert pf_payload["conflict_pairs"] == [("A", "B")]
    pf_rec = csv_vertical.optimize_csv_vertical(
        "portfolio", pf_csv, target_k=2, edge_list_csv=el_path, sign_seed_hex=TEST_SEED_HEX
    )
    assert pf_rec["certified"] is True
    assert pf_rec["decision"]["selected_ids"] == ["A", "C"]

    # Placement sparse anti-affinity edge list (inline text).
    pl_csv = "id,priority\napi,10\ndb,12\ncache,8\nworker,6\n"
    pl_edges = "u,v\napi,db\nworker,api\n"
    pl_payload = csv_vertical.load_csv_vertical("placement", pl_csv, target_k=2, edge_list_csv=pl_edges)
    assert pl_payload["anti_affinity_pairs"] == [("api", "db"), ("api", "worker")]

    # Scheduling sparse edge list with both unweighted conflict and weighted fatigue.
    sc_csv = "id,coverage_score\nS1,12\nS2,11\nS3,9\nS4,10\n"
    sc_edges = "u,v,weight\nS1,S2,\nS1,S4,2.0\nS4,S1,2.0\nS2,S3,1.5\n"
    sc_payload = csv_vertical.load_csv_vertical(
        "scheduling", sc_csv, target_k=2, fatigue_weight=1.0, edge_list_csv=sc_edges
    )
    assert sc_payload["conflict_pairs"] == [("S1", "S2")]
    assert sc_payload["fatigue_pairs"] == [("S1", "S4", 2.0), ("S2", "S3", 1.5)]
    sc_rec = csv_vertical.optimize_csv_vertical(
        "scheduling", sc_csv, target_k=2, fatigue_weight=1.0, edge_list_csv=sc_edges
    )
    assert sc_rec["decision"]["selected_ids"] == ["S1", "S3"]

    # Header-only sparse edge list is valid.
    empty_el = csv_vertical.load_csv_vertical("portfolio", pf_csv, edge_list_csv="u,v\n")
    assert empty_el["conflict_pairs"] == []

    # Invalid edge lists rejected.
    for bad_el, substr in (
        ("x,y\nA,B\n", "missing required columns"),
        ("u,v\nA,A\n", "self-loop"),
        ("u,v\nA,NOPE\n", "unknown v id"),
        ("u,v\nNOPE,A\n", "unknown u id"),
        ("u,v,weight\nA,B,nan\n", "finite"),
        ("   \n", "empty"),
    ):
        with pytest.raises(ValueError, match=substr):
            csv_vertical.load_csv_vertical("portfolio", pf_csv, edge_list_csv=bad_el)

    with pytest.raises(ValueError, match="conflicting symmetric fatigue weight"):
        csv_vertical.load_csv_vertical(
            "scheduling", sc_csv, edge_list_csv="u,v,weight\nS1,S2,1.0\nS2,S1,2.0\n"
        )


# ---------------------------------------------------------------------------
# IM066: xl_mind_tropical_solve
# ---------------------------------------------------------------------------


def test_tool_tropical_solve() -> None:
    srv = mcp_mind.McpMindServer()

    # min_plus_mm with null = +inf
    is_err, mm_min, _ = _call_tool(
        srv,
        "xl_mind_tropical_solve",
        {"op": "min_plus_mm", "a": [[0, 3], [None, 1]], "b": [[2, None], [4, 5]]},
    )
    assert not is_err
    assert mm_min["result"] == [[2, 8], [5, 6]]

    # max_plus_mm with null = -inf
    is_err, mm_max, _ = _call_tool(
        srv,
        "xl_mind_tropical_solve",
        {"op": "max_plus_mm", "a": [[0, 3], [None, 1]], "b": [[2, None], [4, 5]]},
    )
    assert not is_err
    assert mm_max["result"] == [[7, 8], [5, 6]]

    # floyd_warshall valid
    is_err, fw, _ = _call_tool(
        srv,
        "xl_mind_tropical_solve",
        {"op": "floyd_warshall", "dist": [[0, 4, None], [None, 0, -2], [1, None, 0]]},
    )
    assert not is_err
    assert fw["negative_cycle"] is False
    assert fw["result"] == [[0, 4, 2], [-1, 0, -2], [1, 5, 0]]

    # floyd_warshall rejects negative cycle
    is_err, fw_neg, _ = _call_tool(
        srv,
        "xl_mind_tropical_solve",
        {"op": "floyd_warshall", "dist": [[0, 1], [-2, 0]]},
    )
    assert is_err and "negative cycle" in fw_neg["error"].lower()

    # viterbi with deterministic smallest-index tie break
    is_err, vit, _ = _call_tool(
        srv,
        "xl_mind_tropical_solve",
        {
            "op": "viterbi",
            "initial": [0.0, -1.0],
            "trans": [[-0.2, -1.0], [-1.0, -0.2]],
            "emit": [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
        },
    )
    assert not is_err
    assert vit["steps"] == 3 and vit["states"] == 2
    assert vit["best_path"] == [0, 1, 1]
    assert vit["best_score"] == pytest.approx(1.8)

    # NaN rejected (both float NaN and string "nan")
    for bad in (float("nan"), "nan"):
        is_err, err_nan, _ = _call_tool(
            srv, "xl_mind_tropical_solve", {"op": "floyd_warshall", "dist": [[0, bad], [1, 0]]}
        )
        assert is_err and "nan" in err_nan["error"].lower()


# ---------------------------------------------------------------------------
# IM067: xl_mind_symplectic_sim
# ---------------------------------------------------------------------------


def test_tool_symplectic_sim() -> None:
    srv = mcp_mind.McpMindServer()

    # Yoshida-4 at dt=0.005 must preserve energy to < 1e-10
    is_err, y4, _ = _call_tool(
        srv,
        "xl_mind_symplectic_sim",
        {"method": "yoshida4", "dt": 0.005, "steps": 2000, "q0": [1.0], "p0": [0.0], "omega2": 1.0},
    )
    assert not is_err, y4
    assert y4["max_energy_drift"] < 1e-10
    assert y4["max_lz_drift"] is None

    # Verlet is symplectic (bounded small drift)
    is_err, vv, _ = _call_tool(
        srv,
        "xl_mind_symplectic_sim",
        {"method": "verlet", "dt": 0.01, "steps": 1000, "q0": [1.0], "p0": [0.0], "omega2": 1.0},
    )
    assert not is_err, vv
    assert vv["max_energy_drift"] < 1e-4

    # Kepler conserves angular momentum Lz to machine precision
    is_err, kep, _ = _call_tool(
        srv,
        "xl_mind_symplectic_sim",
        {"method": "kepler", "dt": 0.005, "steps": 2000, "q0": [1.0, 0.0], "p0": [0.0, 1.1], "mu": 1.0},
    )
    assert not is_err, kep
    assert kep["max_lz_drift"] is not None and kep["max_lz_drift"] < 1e-12
    assert kep["max_energy_drift"] < 1e-4

    # Invalid dt / steps / singularity rejected
    for bad_args in (
        {"method": "yoshida4", "dt": 0.0},
        {"method": "yoshida4", "dt": -0.01},
        {"method": "yoshida4", "steps": 20_001},
        {"method": "kepler", "q0": [0.0, 0.0], "p0": [0.0, 1.0]},
    ):
        is_err, err_out, _ = _call_tool(srv, "xl_mind_symplectic_sim", bad_args)
        assert is_err and "error" in err_out


# ---------------------------------------------------------------------------
# IM068: xl_mind_compile_inequality
# ---------------------------------------------------------------------------


def test_tool_compile_inequality() -> None:
    srv = mcp_mind.McpMindServer()
    expected = compile_linear_inequality_qubo([2, 3, 1], 4, penalty=5.0)
    is_err, got, _ = _call_tool(
        srv,
        "xl_mind_compile_inequality",
        {"coeffs": [2, 3, 1], "rhs": 4, "penalty": 5.0},
    )
    assert not is_err, got
    assert got == expected

    # Rejects bool/float coeffs and infeasible inequalities
    for bad_args in (
        {"coeffs": [True, 1], "rhs": 1},
        {"coeffs": [1.5, 1], "rhs": 2},
        {"coeffs": [2, 3], "rhs": -1},
        {"coeffs": [1, 2], "rhs": 1, "penalty": 0.0},
    ):
        is_err, err_out, _ = _call_tool(srv, "xl_mind_compile_inequality", bad_args)
        assert is_err and "error" in err_out


# ---------------------------------------------------------------------------
# IN062: xl_mind_diff_receipts
# ---------------------------------------------------------------------------


def test_tool_diff_receipts() -> None:
    srv = mcp_mind.McpMindServer()
    payload_a = {
        "assets": [
            {"id": "A", "expected_return": 0.20, "sector": "tech"},
            {"id": "B", "expected_return": 0.15, "sector": "health"},
            {"id": "C", "expected_return": 0.05, "sector": "fin"},
        ],
        "target_k": 1,
    }
    payload_b = {
        "assets": [
            {"id": "A", "expected_return": 0.10, "sector": "tech"},
            {"id": "B", "expected_return": 0.25, "sector": "health"},
            {"id": "C", "expected_return": 0.05, "sector": "fin"},
        ],
        "target_k": 1,
    }
    ra = optimize_vertical("portfolio", payload_a, chain_index=0)
    rb = optimize_vertical(
        "portfolio", payload_b, prev_receipt_sha256=receipt_sha256(ra), chain_index=1
    )
    # Identical diff
    is_err, diff_same, _ = _call_tool(srv, "xl_mind_diff_receipts", {"receipt_a": ra, "receipt_b": ra})
    assert not is_err
    assert diff_same["identical"] is True
    assert diff_same["chain_gap"] is False
    assert diff_same["changed_fields"] == []
    assert diff_same["flipped_bits"] == []
    assert diff_same["objective_delta"] == 0.0

    # Valid consecutive chain link diff
    is_err, diff_ab, _ = _call_tool(srv, "xl_mind_diff_receipts", {"receipt_a": ra, "receipt_b": rb})
    assert not is_err
    assert diff_ab["identical"] is False
    assert diff_ab["schema_a"] == "xl.mind.vertical.receipt.v1"
    assert diff_ab["schema_b"] == "xl.mind.vertical.receipt.v1"
    assert diff_ab["objective_delta"] == pytest.approx(0.05)
    assert diff_ab["flipped_bits"] == [0, 1]
    assert diff_ab["added_ids"] == ["B"]
    assert diff_ab["removed_ids"] == ["A"]
    assert diff_ab["chain_gap"] is False
    assert "audit.net_objective" in diff_ab["changed_fields"]

    # Broken chain link -> chain_gap=True
    rb_bad = dict(rb)
    rb_bad["chain"] = {"index": 3, "prev_receipt_sha256": "f" * 64}
    is_err, diff_gap, _ = _call_tool(srv, "xl_mind_diff_receipts", {"receipt_a": ra, "receipt_b": rb_bad})
    assert not is_err
    assert diff_gap["chain_gap"] is True


# ---------------------------------------------------------------------------
# M079: xl_mind_fmt_xl + xl_mind_optimize_csv
# ---------------------------------------------------------------------------


def test_tool_fmt_xl_and_optimize_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    srv = mcp_mind.McpMindServer()

    messy = 'fn foo() -> i32 {\nlet s: str = "{not a brace}" // comment\n  return 1\n}\n'
    is_err, fmt_res, _ = _call_tool(srv, "xl_mind_fmt_xl", {"source": messy, "indent_size": 2})
    assert not is_err
    assert fmt_res["changed"] is True
    assert '  let s: str = "{not a brace}" // comment' in fmt_res["formatted"]

    # Idempotent
    is_err, fmt_res2, _ = _call_tool(
        srv, "xl_mind_fmt_xl", {"source": fmt_res["formatted"], "indent_size": 2}
    )
    assert not is_err
    assert fmt_res2["changed"] is False
    assert fmt_res2["formatted"] == fmt_res["formatted"]

    # optimize_csv using XL_MIND_ED25519_SEED_HEX env var
    monkeypatch.setenv("XL_MIND_ED25519_SEED_HEX", TEST_SEED_HEX)
    csv_text = "id,expected_return,sector,max_per_sector\nA,0.2,tech,1\nB,0.18,tech,1\nC,0.1,fin,1\n"
    is_err, rec, _ = _call_tool(
        srv,
        "xl_mind_optimize_csv",
        {"domain": "portfolio", "csv_text": csv_text, "target_k": 2},
    )
    assert not is_err, rec
    assert rec["certified"] is True
    assert rec["decision"]["selected_ids"] == ["A", "C"]
    assert rec["signature"]["alg"] == "ed25519"
    assert verify_receipt(rec)["ok"] is True

    # Reject single-line file path injection
    secret_file = tmp_path / "secret.csv"
    secret_file.write_text(csv_text, encoding="utf-8")
    is_err, err_path, _ = _call_tool(
        srv, "xl_mind_optimize_csv", {"domain": "portfolio", "csv_text": str(secret_file)}
    )
    assert is_err and "inline" in err_path["error"].lower()


# ---------------------------------------------------------------------------
# IM069: Policy sandbox + IN068 receipt-schemas + IN063 prompts
# ---------------------------------------------------------------------------


def test_im069_policy_sandbox_and_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def _spy(_args: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"ok": True}

    monkeypatch.setitem(mcp_mind._TOOL_HANDLERS, "xl_mind_doctor", _spy)

    # allowed_tools filters tools/list and blocks BEFORE executing handler
    sb = mcp_mind.McpMindServer(allowed_tools=["xl_mind_info", "xl_mind_fmt_xl"])
    r_list = sb.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert isinstance(r_list, dict)
    assert [t["name"] for t in r_list["result"]["tools"]] == ["xl_mind_info", "xl_mind_fmt_xl"]

    r_blocked = sb.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "xl_mind_doctor"}}
    )
    assert isinstance(r_blocked, dict)
    assert r_blocked["error"]["code"] == -32601
    assert called is False

    # read_only blocks write tools and signing args
    ro = mcp_mind.McpMindServer(read_only=True)
    ro_names = {t["name"] for t in ro.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
    assert "xl_mind_optimize_vertical" not in ro_names
    assert "xl_mind_optimize_csv" not in ro_names
    assert "xl_mind_plan_se3" not in ro_names
    assert "xl_mind_verify_receipt" in ro_names
    r_ro_call = ro.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "xl_mind_optimize_csv", "arguments": {}}}
    )
    assert r_ro_call["error"]["code"] == -32601
    r_ro_sign = ro.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "xl_mind_conformal_predict",
                "arguments": {"calibration_scores": [1.0, 2.0], "alpha": 0.5, "sign": True},
            },
        }
    )
    assert r_ro_sign["error"]["code"] == -32601

    # no_exec blocks native/Node execution tools
    ne = mcp_mind.McpMindServer(no_exec=True)
    ne_names = {t["name"] for t in ne.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
    for blocked in mcp_mind._EXEC_TOOLS:
        assert blocked not in ne_names
    assert "xl_mind_tropical_solve" in ne_names
    assert "xl_mind_symplectic_sim" in ne_names
    assert "xl_mind_fmt_xl" in ne_names

    # CLI flags over stdio subprocess
    raw_in = (
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "xl_mind_optimize_csv", "arguments": {}},
                    }
                ),
            ]
        )
        + "\n"
    ).encode("utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "xl_mind_mcp.py"),
            "--allow-tools",
            "xl_mind_info,xl_mind_optimize_csv",
            "--read-only",
            "--no-exec",
        ],
        input=raw_in,
        capture_output=True,
        cwd=str(ROOT),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    lines = [json.loads(ln) for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    assert [t["name"] for t in lines[0]["result"]["tools"]] == ["xl_mind_info"]
    assert lines[1]["error"]["code"] == -32601


def test_in068_receipt_schemas_and_in063_prompts() -> None:
    srv = mcp_mind.McpMindServer()

    res = srv.handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": "xl-mind://receipt-schemas"}}
    )
    assert isinstance(res, dict)
    doc = json.loads(res["result"]["contents"][0]["text"])
    schemas = doc["schemas"]
    assert set(schemas.keys()) == {"vertical", "score", "se3", "conformal"}
    for key, schema in schemas.items():
        assert schema["type"] == "object", key
        assert schema["additionalProperties"] is False, key
        assert "schema" in schema["required"], key

    for pname in ("conformal_calibration_audit", "tropical_path_proof", "symplectic_drift_check"):
        p_resp = srv.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "prompts/get", "params": {"name": pname}}
        )
        assert isinstance(p_resp, dict)
        assert "messages" in p_resp["result"]
        assert p_resp["result"]["messages"][0]["content"]["type"] == "text"
