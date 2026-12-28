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


def attach_facts_metadata(
    report: dict[str, Any],
    *,
    source_sha256: Optional[str] = None,
    module_sha256s: Optional[dict[str, str]] = None,
    bounds_check: Optional[bool] = None,
    cflags: Optional[list[str]] = None,
    certs: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Attach optional source/build/cert provenance metadata and re-sign."""
    out = {k: v for k, v in report.items() if k != "receipt_sha256"}
    if source_sha256 is not None:
        out["source_sha256"] = source_sha256
    if module_sha256s is not None:
        out["module_sha256s"] = dict(sorted(module_sha256s.items()))
    if bounds_check is not None:
        out["bounds_check"] = bool(bounds_check)
    if cflags is not None:
        out["cflags"] = list(cflags)
    if certs is not None:
        cert_meta = []
        for c in certs:
            entry: dict[str, Any] = {
                "name": c.get("name"),
                "sha256": c.get("sha256"),
                "verification": (
                    "ed25519+sha256"
                    if c.get("ed25519_sig") and c.get("ed25519_pubkey")
                    else "sha256_integrity_only"
                ),
            }
            if c.get("ed25519_pubkey"):
                entry["ed25519_pubkey"] = c["ed25519_pubkey"]
            cert_meta.append(entry)
        cert_meta.sort(key=lambda e: (str(e.get("name") or ""), str(e.get("sha256") or "")))
        out["certs"] = cert_meta
    return sign_facts_receipt(out)


def build_facts_report(
    fn_facts: list[dict[str, Any]],
    *,
    target: str,
    compiler_version: str,
    source_name: Optional[str] = None,
    exported_only: bool = False,
    source_sha256: Optional[str] = None,
    module_sha256s: Optional[dict[str, str]] = None,
    bounds_check: Optional[bool] = None,
    cflags: Optional[list[str]] = None,
    certs: Optional[list[dict[str, Any]]] = None,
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
    return attach_facts_metadata(
        report,
        source_sha256=source_sha256,
        module_sha256s=module_sha256s,
        bounds_check=bounds_check,
        cflags=cflags,
        certs=certs,
    )
