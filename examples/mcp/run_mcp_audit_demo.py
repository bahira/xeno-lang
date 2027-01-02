#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""End-to-end stdio MCP audit demo for XENO-MIND (bare Python 3.10+ stdlib).

Spawns `xl_mind_mcp.py` over real stdio (NDJSON framing) and runs:
  initialize -> notifications/initialized -> xl_mind_doctor ->
  xl_mind_optimize_vertical (portfolio, placement, scheduling) ->
  xl_mind_verify_receipt (honest PASS + tampered selected_ids REJECT) ->
  xl_mind_pot_verify (tamper="none" PASS + tamper="logit" REJECT) ->
  xl_mind_plan_se3 (quadruped_gait, horizon=12, certified + ortho < 1e-13).

WARNING: Uses a deterministic Ed25519 seed ("01" * 32) strictly for
reproducible DEMO output. NEVER use a hard-coded seed in production.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

# DEMO ONLY — public deterministic 32-byte Ed25519 seed (DO NOT use in production).
DEMO_SEED_HEX = "01" * 32
PROTOCOL_VERSION = "2025-06-18"

FIXTURES: tuple[tuple[str, str], ...] = (
    ("portfolio", "portfolio_demo.json"),
    ("placement", "placement_demo.json"),
    ("scheduling", "scheduling_demo.json"),
)


class _StdioMcpClient:
    """Minimal NDJSON JSON-RPC 2.0 client over subprocess stdio."""

    def __init__(self, cmd: Sequence[str], cwd: Path) -> None:
        self._proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._next_id = 1

    def __enter__(self) -> _StdioMcpClient:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> int:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        try:
            rc = self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                rc = self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                rc = self._proc.wait(timeout=3)
        return rc

    def stderr_text(self) -> str:
        if self._proc.stderr is None:
            return ""
        try:
            return self._proc.stderr.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self._proc.stdin is not None
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        raw = json.dumps(msg, separators=(",", ":")).encode("utf-8") + b"\n"
        self._proc.stdin.write(raw)
        self._proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        raw = json.dumps(msg, separators=(",", ":")).encode("utf-8") + b"\n"
        self._proc.stdin.write(raw)
        self._proc.stdin.flush()

        line = self._proc.stdout.readline()
        if not line:
            stderr = self.stderr_text()
            raise RuntimeError(f"EOF waiting for response to {method!r} (id={req_id}); stderr={stderr!r}")
        resp = json.loads(line.decode("utf-8"))
        if resp.get("id") != req_id:
            raise RuntimeError(f"Mismatched JSON-RPC id: expected {req_id}, got {resp.get('id')!r}")
        if "error" in resp:
            raise RuntimeError(f"JSON-RPC error from {method!r}: {resp['error']}")
        return resp["result"]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        is_error = bool(result.get("isError", False))
        content = result.get("content", [])
        text = content[0]["text"] if content else "{}"
        return is_error, json.loads(text)


def run_demo() -> dict[str, Any]:
    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    server_script = repo_root / "xl_mind_mcp.py"
    if not server_script.is_file():
        raise FileNotFoundError(f"MCP server script not found: {server_script}")

    checks: dict[str, bool] = {}
    verticals: dict[str, Any] = {}
    verify_honest: dict[str, Any] = {}
    receipts: dict[str, dict[str, Any]] = {}

    with _StdioMcpClient([sys.executable, str(server_script)], cwd=repo_root) as client:
        init_res = client.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "xl-mind-audit-demo", "version": "2.9.0"},
            },
        )
        server_info = init_res.get("serverInfo", {})
        checks["initialize"] = (
            init_res.get("protocolVersion") == PROTOCOL_VERSION
            and server_info.get("name") == "xl-mind-mcp"
        )

        # Notification must produce no response; subsequent request id must match cleanly.
        client.notify("notifications/initialized")

        doc_err, doc_data = client.call_tool("xl_mind_doctor", {})
        checks["doctor"] = (not doc_err) and bool(doc_data.get("ok"))

        for domain, filename in FIXTURES:
            payload = json.loads((here / filename).read_text(encoding="utf-8"))
            err, receipt = client.call_tool(
                "xl_mind_optimize_vertical",
                {
                    "domain": domain,
                    "payload": payload,
                    "sign_seed_hex": DEMO_SEED_HEX,
                },
            )
            audit = receipt.get("audit", {}) if isinstance(receipt, dict) else {}
            greedy = receipt.get("baseline_greedy", {}) if isinstance(receipt, dict) else {}
            solver = receipt.get("solver", {}) if isinstance(receipt, dict) else {}

            opt_ok = (
                (not err)
                and bool(receipt.get("certified"))
                and bool(audit.get("feasible"))
                and (greedy.get("greedy_feasible") is False)
            )
            checks[f"optimize_{domain}"] = opt_ok
            receipts[domain] = receipt
            verticals[domain] = {
                "certified": receipt.get("certified"),
                "feasible": audit.get("feasible"),
                "selected_ids": receipt.get("decision", {}).get("selected_ids"),
                "selected_count": audit.get("selected_count"),
                "target_k": audit.get("target_k"),
                "conflicts_violated": audit.get("conflicts_violated"),
                "net_objective": audit.get("net_objective"),
                "greedy_feasible": greedy.get("greedy_feasible"),
                "greedy_selected_count": greedy.get("greedy_selected_count"),
                "greedy_net_objective": greedy.get("greedy_net_objective"),
                "elapsed_ms": solver.get("elapsed_ms"),
                "nodes_visited": solver.get("nodes_visited"),
                "decision_sha256": receipt.get("decision_sha256"),
            }

            v_err, v_data = client.call_tool("xl_mind_verify_receipt", {"receipt": receipt})
            v_ok = (
                (not v_err)
                and bool(v_data.get("ok"))
                and bool(v_data.get("digest_ok"))
                and (v_data.get("signature_ok") is True)
            )
            checks[f"verify_honest_{domain}"] = v_ok
            verify_honest[domain] = v_data

        # Negative control: tamper decision.selected_ids on the portfolio receipt.
        tampered = copy.deepcopy(receipts["portfolio"])
        tampered_ids = list(tampered["decision"]["selected_ids"])
        tampered_ids[0] = "NVDA" if tampered_ids[0] != "NVDA" else "TAMPERED"
        tampered["decision"]["selected_ids"] = tampered_ids
        t_err, t_data = client.call_tool("xl_mind_verify_receipt", {"receipt": tampered})
        checks["verify_tampered_rejected"] = (
            (not t_err)
            and (t_data.get("ok") is False)
            and (t_data.get("digest_ok") is False)
            and (t_data.get("signature_ok") is False)
        )

        # Proof-of-Thought WASM checks: honest PASS + logit tamper REJECT.
        p_ok_err, p_ok_data = client.call_tool("xl_mind_pot_verify", {"tamper": "none"})
        checks["pot_honest_pass"] = (
            (not p_ok_err)
            and bool(p_ok_data.get("zero_imports"))
            and bool(p_ok_data.get("has_simd128"))
            and bool(p_ok_data.get("ok"))
            and (p_ok_data.get("mode") != "live_node" or p_ok_data.get("verified") is True)
        )

        p_bad_err, p_bad_data = client.call_tool("xl_mind_pot_verify", {"tamper": "logit"})
        checks["pot_tamper_logit_reject"] = (
            (not p_bad_err)
            and bool(p_bad_data.get("zero_imports"))
            and bool(p_bad_data.get("has_simd128"))
            and (p_bad_data.get("mode") == "live_node")
            and (p_bad_data.get("verified") is False)
            and (p_bad_data.get("tamper_detected") is True)
            and bool(p_bad_data.get("ok"))
        )

        # Hybrid SE(3) + QUBO contact planner check.
        se3_err, se3_data = client.call_tool(
            "xl_mind_plan_se3",
            {"scenario": "quadruped_gait", "horizon": 12},
        )
        checks["se3_plan_certified"] = (
            (not se3_err)
            and (se3_data.get("certified") is True)
            and isinstance(se3_data.get("max_ortho_err"), (int, float))
            and (float(se3_data["max_ortho_err"]) < 1e-13)
        )

        # Signed SE(3) receipt checks: honest PASS + tampered best_mask REJECT.
        se3_rcpt_err, se3_rcpt = client.call_tool(
            "xl_mind_plan_se3",
            {"scenario": "quadruped_gait", "horizon": 12, "sign_seed_hex": DEMO_SEED_HEX},
        )
        se3_v_err, se3_v_data = client.call_tool(
            "xl_mind_verify_receipt",
            {"receipt": se3_rcpt},
        )
        checks["se3_receipt_signed"] = (
            (not se3_rcpt_err)
            and (not se3_v_err)
            and (se3_rcpt.get("schema") == "xl.mind.se3.receipt.v1")
            and (se3_v_data.get("ok") is True)
            and (se3_v_data.get("digest_ok") is True)
            and (se3_v_data.get("signature_ok") is True)
        )

        se3_tampered = copy.deepcopy(se3_rcpt)
        se3_tampered["audit"]["best_mask"] = int(se3_tampered["audit"]["best_mask"]) ^ 1
        se3_t_err, se3_t_data = client.call_tool(
            "xl_mind_verify_receipt",
            {"receipt": se3_tampered},
        )
        checks["se3_receipt_tampered_rejected"] = (
            (not se3_t_err)
            and (se3_t_data.get("ok") is False)
            and (se3_t_data.get("digest_ok") is False)
            and (se3_t_data.get("signature_ok") is False)
        )

    all_ok = all(checks.values())
    return {
        "ok": all_ok,
        "demo_seed_warning": "Uses public DEMO ONLY Ed25519 seed ('01' * 32). Never use in production.",
        "protocol_version": init_res.get("protocolVersion"),
        "server": server_info,
        "checks": checks,
        "doctor_ok": doc_data.get("ok"),
        "verticals": verticals,
        "verify_honest": verify_honest,
        "verify_tampered": t_data,
        "pot_honest": {
            "mode": p_ok_data.get("mode"),
            "zero_imports": p_ok_data.get("zero_imports"),
            "has_simd128": p_ok_data.get("has_simd128"),
            "verified": p_ok_data.get("verified"),
            "ok": p_ok_data.get("ok"),
        },
        "pot_tampered": {
            "mode": p_bad_data.get("mode"),
            "verified": p_bad_data.get("verified"),
            "tamper_detected": p_bad_data.get("tamper_detected"),
            "ok": p_bad_data.get("ok"),
        },
        "se3_plan": se3_data,
        "se3_receipt_verify": se3_v_data,
        "se3_receipt_tampered": se3_t_data,
    }


def _print_human(summary: dict[str, Any]) -> None:
    srv = summary["server"]
    print(f"XENO-MIND MCP Audit Demo — {srv.get('name')} v{srv.get('version')} (MCP {summary['protocol_version']})")
    print("Note: Uses DEMO ONLY Ed25519 seed ('01' * 32) — do not use in production.")
    print("-" * 78)
    print(f"initialize:               {'PASS' if summary['checks']['initialize'] else 'FAIL'}")
    print(f"xl_mind_doctor:           {'PASS' if summary['checks']['doctor'] else 'FAIL'}")
    print("-" * 78)
    print(f"{'Domain':<12} {'Cert':<6} {'Feas':<6} {'Greedy':<8} {'NetObj':>10} {'Time(ms)':>9} {'Receipt':>8}")
    for domain, _ in FIXTURES:
        v = summary["verticals"][domain]
        rcpt_ok = summary["checks"][f"verify_honest_{domain}"]
        print(
            f"{domain:<12} {str(v['certified']):<6} {str(v['feasible']):<6} "
            f"{str(v['greedy_feasible']):<8} {float(v['net_objective']):>10.4f} "
            f"{float(v['elapsed_ms']):>9.3f} {'PASS' if rcpt_ok else 'FAIL':>8}"
        )
    print("-" * 78)
    print(
        f"verify tampered receipt:  {'REJECT (PASS)' if summary['checks']['verify_tampered_rejected'] else 'FAIL'} "
        f"(digest_ok={summary['verify_tampered'].get('digest_ok')}, sig_ok={summary['verify_tampered'].get('signature_ok')})"
    )
    ph = summary["pot_honest"]
    pt = summary["pot_tampered"]
    print(
        f"pot_verify none:          {'PASS' if summary['checks']['pot_honest_pass'] else 'FAIL'} "
        f"(mode={ph['mode']}, 0-import={ph['zero_imports']}, simd128={ph['has_simd128']}, verified={ph['verified']})"
    )
    print(
        f"pot_verify logit tamper:  {'REJECT (PASS)' if summary['checks']['pot_tamper_logit_reject'] else 'FAIL'} "
        f"(mode={pt['mode']}, verified={pt['verified']}, tamper_detected={pt['tamper_detected']})"
    )
    se3 = summary["se3_plan"]
    print(
        f"se3_plan quadruped H=12:  {'PASS' if summary['checks']['se3_plan_certified'] else 'FAIL'} "
        f"(cert={se3.get('certified')}, mask={se3.get('best_mask')}, "
        f"ortho={float(se3.get('max_ortho_err', 1.0)):.2e}, obj={float(se3.get('best_obj', 0.0)):.3f})"
    )
    print(
        f"se3_receipt signed:       {'PASS' if summary['checks']['se3_receipt_signed'] else 'FAIL'} "
        f"(digest_ok={summary['se3_receipt_verify'].get('digest_ok')}, sig_ok={summary['se3_receipt_verify'].get('signature_ok')})"
    )
    print(
        f"se3_receipt tamper mask:  {'REJECT (PASS)' if summary['checks']['se3_receipt_tampered_rejected'] else 'FAIL'} "
        f"(digest_ok={summary['se3_receipt_tampered'].get('digest_ok')}, sig_ok={summary['se3_receipt_tampered'].get('signature_ok')})"
    )
    print("-" * 78)
    passed = sum(1 for v in summary["checks"].values() if v)
    total = len(summary["checks"])
    print(f"Result: {'ALL CHECKS PASSED' if summary['ok'] else 'FAILED'} ({passed}/{total})")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run end-to-end stdio MCP audit demo against xl_mind_mcp.py."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_demo()
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        _print_human(summary)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
