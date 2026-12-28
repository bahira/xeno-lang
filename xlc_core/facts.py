"""Structured compiler facts and canonical SHA-256 receipts (MIT, clean-room).

Produces ``xlc.facts.v1`` JSON reports compatible with
``xeno-audit-cli/xeno_audit.py --verify-receipt``.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Optional


def canonical_sha256(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 over canonical JSON (sorted keys, compact separators)."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sign_facts_receipt(report: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``report`` with a canonical ``receipt_sha256`` digest."""
    body = {k: v for k, v in report.items() if k != "receipt_sha256"}
    out = dict(body)
    out["receipt_sha256"] = canonical_sha256(body)
    return out


def verify_facts_receipt(report: dict[str, Any]) -> dict[str, Any]:
    """Offline verify a signed ``xlc.facts.v1`` or ``xlc.propcheck.v1`` JSON dict."""
    if not isinstance(report, dict):
        return {"valid": False, "claimed_sha256": "", "computed_sha256": ""}
    claimed = report.get("receipt_sha256", "")
    body = {k: v for k, v in report.items() if k != "receipt_sha256"}
    computed = canonical_sha256(body)
    valid = isinstance(claimed, str) and bool(claimed) and claimed == computed
    return {
        "valid": valid,
        "claimed_sha256": claimed,
        "computed_sha256": computed,
    }


def build_facts_report(
    fn_facts: list[dict[str, Any]],
    *,
    target: str,
    compiler_version: str,
    source_name: Optional[str] = None,
    exported_only: bool = False,
) -> dict[str, Any]:
    """Assemble and SHA-256 sign an ``xlc.facts.v1`` compiler facts receipt."""
    funcs = [f for f in fn_facts if f.get("exported")] if exported_only else list(fn_facts)
    exported_funcs = [f for f in funcs if f.get("exported")]
    summary = {
        "total_functions": len(funcs),
        "exported_functions": len(exported_funcs),
        "prop_functions": sum(1 for f in funcs if f.get("is_prop", False)),
        "vectorized_loops": sum(int(f["simd"]["vectorized_loops"]) for f in funcs),
        "scalar_loops": sum(int(f["simd"]["scalar_loops"]) for f in funcs),
        "zero_alloc_exports": sum(
            1 for f in exported_funcs if f["capabilities"]["inferred_zero_alloc"]
        ),
        "zero_io_exports": sum(
            1 for f in exported_funcs if f["capabilities"]["inferred_zero_io"]
        ),
        "pure_exports": sum(
            1 for f in exported_funcs if f["capabilities"]["inferred_pure"]
        ),
    }
    report: dict[str, Any] = {
        "schema": "xlc.facts.v1",
        "xlc_version": compiler_version,
        "target": target,
        "source": source_name,
        "summary": summary,
        "functions": funcs,
    }
    return sign_facts_receipt(report)
