# SPDX-License-Identifier: MIT
"""Zero-NumPy pytest suite for MCP distribution pack, fixtures, demo, and docs."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from xlc_core.mcp_mind import PROMPTS, PROTOCOL_VERSION, RESOURCES, SERVER_NAME, SERVER_VERSION, TOOLS
from xlc_core.verticals import optimize_vertical

REPO_ROOT = Path(__file__).resolve().parent.parent
MCP_EXAMPLES = REPO_ROOT / "examples" / "mcp"
DEMO_SEED_HEX = "01" * 32


def test_mcp_server_manifest() -> None:
    manifest_path = REPO_ROOT / "mcp-server.json"
    assert manifest_path.is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert data["name"] == SERVER_NAME == "xl-mind-mcp"
    assert data["version"] == SERVER_VERSION == "2.7.0"
    assert data["protocolVersion"] == PROTOCOL_VERSION == "2025-06-18"
    assert data["package"] == "xl-lang"
    assert data["transport"] == "stdio"
    assert data["command"] == "xl-mind-mcp"
    assert data["args"] == []
    assert data["license"] == "MIT"
    assert data["dependencies"] == []
    assert data["repository"].startswith("https://github.com/")
    assert data["homepage"].startswith("https://")

    expected_tools = [t["name"] for t in TOOLS]
    expected_resources = [r["uri"] for r in RESOURCES]
    expected_prompts = [p["name"] for p in PROMPTS]

    assert data["tools"] == expected_tools
    assert len(data["tools"]) == 12
    assert data["resources"] == expected_resources
    assert len(data["resources"]) == 4
    assert data["prompts"] == expected_prompts
    assert len(data["prompts"]) == 3


def test_portfolio_demo_fixture() -> None:
    payload = json.loads((MCP_EXAMPLES / "portfolio_demo.json").read_text(encoding="utf-8"))
    assert len(payload["assets"]) == 12
    assert payload["target_k"] == 6
    assert payload["max_per_sector"] == 1

    receipt = optimize_vertical("portfolio", payload, sign_seed_hex=DEMO_SEED_HEX)
    assert receipt["certified"] is True
    assert receipt["audit"]["feasible"] is True
    assert receipt["audit"]["conflicts_violated"] == 0
    assert receipt["audit"]["selected_count"] == 6
    assert receipt["baseline_greedy"]["greedy_feasible"] is False
    assert receipt["solver"]["elapsed_ms"] < 2.0


def test_placement_demo_fixture() -> None:
    payload = json.loads((MCP_EXAMPLES / "placement_demo.json").read_text(encoding="utf-8"))
    assert len(payload["jobs"]) == 12
    assert payload["target_k"] == 6

    receipt = optimize_vertical("placement", payload, sign_seed_hex=DEMO_SEED_HEX)
    assert receipt["certified"] is True
    assert receipt["audit"]["feasible"] is True
    assert receipt["audit"]["conflicts_violated"] == 0
    assert receipt["audit"]["selected_count"] == 6
    assert receipt["baseline_greedy"]["greedy_feasible"] is False
    assert receipt["solver"]["elapsed_ms"] < 2.0


def test_scheduling_demo_fixture() -> None:
    payload = json.loads((MCP_EXAMPLES / "scheduling_demo.json").read_text(encoding="utf-8"))
    assert len(payload["shifts"]) == 12
    assert payload["target_k"] == 6

    receipt = optimize_vertical("scheduling", payload, sign_seed_hex=DEMO_SEED_HEX)
    assert receipt["certified"] is True
    assert receipt["audit"]["feasible"] is True
    assert receipt["audit"]["conflicts_violated"] == 0
    assert receipt["audit"]["selected_count"] == 6
    assert receipt["baseline_greedy"]["greedy_feasible"] is False
    assert receipt["solver"]["elapsed_ms"] < 2.0


def test_portfolio_demo_csv_matches_json() -> None:
    csv_path = MCP_EXAMPLES / "portfolio_demo.csv"
    json_path = MCP_EXAMPLES / "portfolio_demo.json"
    json_data = json.loads(json_path.read_text(encoding="utf-8"))

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["id", "expected_return", "sector", "risk_diag", "conflicts"]
        rows = list(reader)

    assert len(rows) == len(json_data["assets"]) == 12

    json_edges = {tuple(sorted(pair)) for pair in json_data["conflict_pairs"]}
    csv_edges: set[tuple[str, str]] = set()
    sectors: dict[str, int] = {}

    for idx, (row, asset) in enumerate(zip(rows, json_data["assets"])):
        assert row["id"] == asset["id"]
        assert float(row["expected_return"]) == asset["expected_return"]
        assert row["sector"] == asset["sector"]
        assert float(row["risk_diag"]) == json_data["risk_matrix"][idx][idx]
        sectors[row["sector"]] = sectors.get(row["sector"], 0) + 1
        if row["conflicts"]:
            for peer in row["conflicts"].split(";"):
                assert peer
                csv_edges.add(tuple(sorted((row["id"], peer))))

    assert len(sectors) == 6
    assert all(count == 2 for count in sectors.values())
    assert csv_edges == json_edges


def test_run_mcp_audit_demo_end_to_end() -> None:
    demo_script = MCP_EXAMPLES / "run_mcp_audit_demo.py"
    proc = subprocess.run(
        [sys.executable, str(demo_script), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"demo failed: stderr={proc.stderr}\nstdout={proc.stdout}"
    summary = json.loads(proc.stdout)
    assert summary["ok"] is True
    assert summary["checks"]
    assert len(summary["checks"]) == 14
    assert all(val is True for val in summary["checks"].values())
    assert summary["checks"]["se3_plan_certified"] is True
    assert summary["checks"]["se3_receipt_signed"] is True
    assert summary["checks"]["se3_receipt_tampered_rejected"] is True
    assert summary["se3_plan"]["certified"] is True
    assert summary["se3_plan"]["max_ortho_err"] < 1e-13
    assert summary["se3_receipt_verify"]["ok"] is True
    assert summary["se3_receipt_tampered"]["ok"] is False
    assert summary["verify_tampered"]["ok"] is False
    assert summary["pot_tampered"]["tamper_detected"] is True


def test_smithery_yaml_manifest() -> None:
    smithery_path = REPO_ROOT / "smithery.yaml"
    assert smithery_path.is_file()
    text = smithery_path.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: MIT" in text
    assert "startCommand:" in text
    assert "type: stdio" in text
    assert "xl-mind-mcp" in text
    lower = text.lower()
    for banned in ("api_key", "secret", "password", "token"):
        assert banned not in lower, f"Unexpected secret marker {banned!r} in smithery.yaml"
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        pass
    else:
        parsed = yaml.safe_load(text)
        assert isinstance(parsed, dict)
        assert parsed["startCommand"]["type"] == "stdio"
        assert "xl-mind-mcp" in parsed["startCommand"]["commandFunction"]


def test_docs_mcp_covers_tools_and_install() -> None:
    doc_path = REPO_ROOT / "docs" / "MCP.md"
    assert doc_path.is_file()
    text = doc_path.read_text(encoding="utf-8")

    assert "xl-lang==2.7.0" in text
    assert "smithery.yaml" in text
    assert "xl-mind se3" in text
    assert "Claude Desktop" in text
    assert "Cursor" in text
    assert "Codex CLI" in text
    assert "Antigravity" in text
    assert "xeno_receipt_verifier.html" in text

    for tool in TOOLS:
        assert tool["name"] in text, f"Missing tool {tool['name']} in docs/MCP.md"
    for res in RESOURCES:
        assert res["uri"] in text, f"Missing resource {res['uri']} in docs/MCP.md"
    for prompt in PROMPTS:
        assert prompt["name"] in text, f"Missing prompt {prompt['name']} in docs/MCP.md"
