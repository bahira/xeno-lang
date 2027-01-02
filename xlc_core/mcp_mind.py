# SPDX-License-Identifier: MIT
"""Zero-dependency stdio MCP 2025-06-18 JSON-RPC 2.0 server for XENO-MIND.

Uses only the Python 3.10+ standard library plus `xlc_core.mind` and
`xlc_core.paths` (with optional lazy imports of `xlc_core.verticals` when
installed). Supports both NDJSON (`\\n`-delimited) and `Content-Length` framing,
auto-detecting and echoing matching framing per incoming message. All
diagnostics go strictly to stderr; stdout carries JSON-RPC 2.0 frames only.
"""
from __future__ import annotations

import argparse
import base64
from fractions import Fraction
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, BinaryIO, Callable, Sequence

from xlc_core import mind
from xlc_core.paths import find_lib_dir, find_proofs_dir, find_runtime_dir

__all__ = [
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "TOOLS",
    "RESOURCES",
    "RESOURCE_TEMPLATES",
    "PROMPTS",
    "McpMindServer",
    "print_client_config",
    "run_self_test",
    "main",
]

PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "xl-mind-mcp"
SERVER_VERSION = "2.8.0"

ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603
ERR_RESOURCE_NOT_FOUND = -32002

_MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MiB guard matching xl_lsp.py
_MAX_HEADER_LINE_BYTES = 8192
_MAX_HEADERS = 32
_MAX_BATCH_SIZE = 64
_MAX_BLOCK_SIZE = 64
_MAX_SWEEPS = 1000
_MAX_NODES = 100_000_000
_MAX_LIE_STEPS = 10_000
_MAX_JSON_DEPTH = 64
_MAX_WASM_BYTES = 16 * 1024 * 1024
_MAX_VERIFY_WASM_B64_BYTES = 4 * 1024 * 1024  # 4 MiB decoded guard for xl_mind_verify_wasm base64
_SIGN_SEED_ENV = "XL_MIND_ED25519_SEED_HEX"
_ALLOW_WASM_DIRS_ENV = "XL_MIND_ALLOW_WASM_DIRS"
_VALID_DOMAINS = ("portfolio", "placement", "scheduling")
_VALID_SE3_SCENARIOS = ("quadruped_gait", "drone_6dof_dock", "arm_grasp")
_VALID_TAMPERS = ("none", "logit", "weight", "state", "nonce")


# ---------------------------------------------------------------------------
# Strict JSON-RPC framing (NDJSON + Content-Length)
# ---------------------------------------------------------------------------


class _FramingError(Exception):
    def __init__(self, message: str, *, framing: str = "content-length", code: int = ERR_PARSE) -> None:
        super().__init__(message)
        self.framing = framing
        self.code = code


def _read_exact(stream: BinaryIO, length: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise _FramingError(
                f"Unexpected EOF while reading Content-Length body ({length - remaining}/{length} bytes)",
                framing="content-length",
                code=ERR_PARSE,
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _readline_bounded(stream: BinaryIO, limit: int, framing: str) -> bytes:
    line = stream.readline(limit + 1)
    if len(line) > limit:
        raise _FramingError(
            f"Message line exceeds {limit} bytes",
            framing=framing,
            code=ERR_INVALID_REQUEST,
        )
    return line


def read_message(stream: BinaryIO) -> tuple[str, bytes] | None:
    """Read one JSON-RPC message from a binary stream.

    Returns `(framing, raw_bytes)` where `framing` is `"ndjson"` or
    `"content-length"`, or `None` on clean EOF.
    """
    while True:
        line = _readline_bounded(stream, _MAX_CONTENT_LENGTH, "ndjson")
        if not line:
            return None
        stripped = line.strip()
        if not stripped:
            continue

        lower = stripped.lower()
        if lower.startswith(b"content-length:") or lower.startswith(b"content-type:"):
            headers: dict[str, str] = {}
            header_count = 0
            cur_line = line
            while True:
                if len(cur_line) > _MAX_HEADER_LINE_BYTES:
                    raise _FramingError(
                        f"Header line exceeds {_MAX_HEADER_LINE_BYTES} bytes",
                        framing="content-length",
                        code=ERR_INVALID_REQUEST,
                    )
                cur_stripped = cur_line.strip()
                if not cur_stripped:
                    break
                header_count += 1
                if header_count > _MAX_HEADERS:
                    raise _FramingError(
                        f"Too many headers (max {_MAX_HEADERS})",
                        framing="content-length",
                        code=ERR_INVALID_REQUEST,
                    )
                if b":" not in cur_stripped:
                    raise _FramingError(
                        "Malformed header line in framed message",
                        framing="content-length",
                        code=ERR_PARSE,
                    )
                k_raw, v_raw = cur_stripped.split(b":", 1)
                headers[k_raw.decode("ascii", errors="replace").strip().lower()] = v_raw.decode(
                    "ascii", errors="replace"
                ).strip()
                cur_line = _readline_bounded(stream, _MAX_HEADER_LINE_BYTES, "content-length")
                if not cur_line:
                    raise _FramingError(
                        "Unexpected EOF in message headers",
                        framing="content-length",
                        code=ERR_PARSE,
                    )
            if "content-length" not in headers:
                raise _FramingError(
                    "Missing Content-Length header",
                    framing="content-length",
                    code=ERR_INVALID_REQUEST,
                )
            try:
                content_length = int(headers["content-length"])
            except ValueError as exc:
                raise _FramingError(
                    f"Invalid Content-Length value: {headers['content-length']!r}",
                    framing="content-length",
                    code=ERR_PARSE,
                ) from exc
            if content_length < 0 or content_length > _MAX_CONTENT_LENGTH:
                raise _FramingError(
                    f"Content-Length out of bounds: {content_length}",
                    framing="content-length",
                    code=ERR_INVALID_REQUEST,
                )
            body = _read_exact(stream, content_length)
            return ("content-length", body)

        return ("ndjson", stripped)


def write_message(stream: BinaryIO, payload: Any, framing: str) -> None:
    """Serialize and flush a JSON-RPC response using the requested framing."""
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if framing == "content-length":
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        stream.write(header)
        stream.write(body)
    else:
        stream.write(body)
        stream.write(b"\n")
    stream.flush()


# ---------------------------------------------------------------------------
# Argument validation helpers
# ---------------------------------------------------------------------------


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean")
    return val


def _require_int(
    val: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}")
    if maximum is not None and val > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {val}")
    return val


def _require_number(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite")
    return fv


def _require_str(val: Any, name: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{name} must be a string")
    return val


def _check_allowed_keys(args: dict[str, Any], allowed: frozenset[str], tool_name: str) -> None:
    extra = sorted(set(args.keys()) - allowed)
    if extra:
        raise ValueError(f"{tool_name}: unexpected argument(s): {', '.join(extra)}")


def _decode_b64(val: Any, name: str) -> bytes:
    text = _require_str(val, name)
    try:
        return base64.b64decode(text, validate=True)
    except Exception as exc:
        raise ValueError(f"{name} must be valid base64: {exc}") from exc


def _default_allow_wasm_dirs() -> tuple[Path, ...]:
    from xlc_core.paths import find_assets_dir

    dirs: list[Path] = [
        (mind._repo_root() / "docs" / "assets").resolve(strict=False),
        find_assets_dir().resolve(strict=False),
        mind._cache_dir().resolve(strict=False),
    ]
    raw_env = os.environ.get(_ALLOW_WASM_DIRS_ENV, "")
    if raw_env:
        for entry in raw_env.split(os.pathsep):
            entry = entry.strip()
            if entry:
                dirs.append(Path(entry).expanduser().resolve(strict=False))
    dedup: list[Path] = []
    for d in dirs:
        if d not in dedup:
            dedup.append(d)
    return tuple(dedup)


def _validate_wasm_path(
    wasm_path: str,
    allow_dirs: Sequence[Path],
) -> str:
    target = Path(wasm_path).expanduser().resolve(strict=False)
    allowed = [Path(d).expanduser().resolve(strict=False) for d in allow_dirs]
    if not any(target.is_relative_to(base) for base in allowed):
        raise ValueError("wasm_path is outside allowed directories")
    if not target.is_file():
        raise FileNotFoundError(f"WASM file not found: {target.name}")
    size = target.stat().st_size
    if size > _MAX_WASM_BYTES:
        raise ValueError(f"WASM file exceeds {_MAX_WASM_BYTES} bytes limit ({size})")
    return str(target)


def _resolve_sign_seed_hex(args: dict[str, Any]) -> str | None:
    if "sign_seed_hex" in args and args["sign_seed_hex"] is not None:
        seed = _require_str(args["sign_seed_hex"], "sign_seed_hex")
        print(
            f"xl-mind-mcp warning: sign_seed_hex argument is deprecated; prefer {_SIGN_SEED_ENV}",
            file=sys.stderr,
        )
        return seed
    env_seed = os.environ.get(_SIGN_SEED_ENV)
    if env_seed:
        return env_seed.strip()
    return None


def _check_json_depth(obj: Any, max_depth: int = _MAX_JSON_DEPTH) -> None:
    """Reject JSON values nested deeper than `max_depth` containers (iterative DoS guard)."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if isinstance(cur, dict):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds maximum of {max_depth}")
            for val in cur.values():
                if isinstance(val, (dict, list)):
                    stack.append((val, next_depth))
        elif isinstance(cur, list):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds maximum of {max_depth}")
            for val in cur:
                if isinstance(val, (dict, list)):
                    stack.append((val, next_depth))


def _rpc_result(msg_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _rpc_error(msg_id: Any, code: int, message: str, data: Any | None = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


# ---------------------------------------------------------------------------
# Tool / Resource / Prompt specifications
# ---------------------------------------------------------------------------

_NUMBER_ARRAY = {"type": "array", "items": {"type": "number"}}
_NUMBER_MATRIX = {
    "oneOf": [
        {"type": "array", "items": _NUMBER_ARRAY},
        _NUMBER_ARRAY,
    ]
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "xl_mind_info",
        "description": "Return XENO-MIND runtime directory, cache directory, header availability, and toolchain metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "version": {"type": "string"},
                "xpv4_abi": {"type": "string"},
                "runtime_dir": {"type": "string"},
                "cache_dir": {"type": "string"},
            },
            "required": ["name", "xpv4_abi"],
        },
    },
    {
        "name": "xl_mind_doctor",
        "description": "Run fast self-tests across xl_qubo_bnb.h, xl_lie_so3.h, xl_tans11.h, xl_v04_bucket_xpv4.h, and optional assets.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "checks": {"type": "object"},
                "elapsed_ms": {"type": "number"},
            },
            "required": ["ok"],
        },
    },
    {
        "name": "xl_mind_solve_qubo",
        "description": "Solve an Ising {h, J} or QUBO {Q} problem via exact branch-and-bound (or decomposition for large instances).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "h": _NUMBER_ARRAY,
                "J": _NUMBER_MATRIX,
                "Q": _NUMBER_MATRIX,
                "decomp": {"type": "boolean"},
                "block_size": {"type": "integer", "minimum": 1, "maximum": _MAX_BLOCK_SIZE},
                "max_sweeps": {"type": "integer", "minimum": 0, "maximum": _MAX_SWEEPS},
                "max_nodes": {"type": "integer", "minimum": 0, "maximum": _MAX_NODES},
            },
            "oneOf": [
                {"required": ["h", "J"]},
                {"required": ["Q"]},
            ],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "certified": {"type": "boolean"},
                "best_mask": {"type": "integer"},
                "best_bits": {"type": "array"},
                "best_energy": {"type": "number"},
                "best_qubo": {"type": "number"},
                "nodes_visited": {"type": "integer"},
                "solver": {"type": "string"},
            },
            "required": ["certified"],
        },
    },
    {
        "name": "xl_mind_optimize_vertical",
        "description": "Optimize a portfolio, placement, or scheduling vertical using xlc_core.verticals with optional receipt signing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {
                    "type": "string",
                    "enum": list(_VALID_DOMAINS),
                },
                "payload": {"type": "object"},
                "sign_seed_hex": {
                    "type": "string",
                    "description": "Deprecated: prefer XL_MIND_ED25519_SEED_HEX env var.",
                },
                "decomp": {"type": "boolean"},
                "block_size": {"type": "integer", "minimum": 1, "maximum": _MAX_BLOCK_SIZE},
                "max_sweeps": {"type": "integer", "minimum": 0, "maximum": _MAX_SWEEPS},
                "max_nodes": {"type": "integer", "minimum": 0, "maximum": _MAX_NODES},
            },
            "required": ["domain", "payload"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "schema": {"type": "string"},
                "certified": {"type": "boolean"},
                "audit": {"type": "object"},
                "receipt_sha256": {"type": "string"},
            },
            "required": ["schema", "certified"],
        },
    },
    {
        "name": "xl_mind_verify_receipt",
        "description": "Verify a cryptographic receipt (xl.mind.vertical.receipt.v1, xl.mind.score.receipt.v1, or xl.mind.se3.receipt.v1).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receipt": {"type": "object"},
            },
            "required": ["receipt"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "schema": {"type": ["string", "null"]},
                "digest_ok": {"type": "boolean"},
                "signature_ok": {"type": ["boolean", "null"]},
                "errors": {"type": "array"},
            },
            "required": ["ok"],
        },
    },
    {
        "name": "xl_mind_tans_compress",
        "description": "Compress base64-encoded bytes using the GPR-only framed 8-lane tANS-11 lossless codec.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "data_b64": {"type": "string"},
            },
            "required": ["data_b64"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "compressed_b64": {"type": "string"},
                "in_bytes": {"type": "integer"},
                "out_bytes": {"type": "integer"},
                "ratio": {"type": "number"},
            },
            "required": ["compressed_b64", "in_bytes", "out_bytes", "ratio"],
        },
    },
    {
        "name": "xl_mind_tans_decompress",
        "description": "Decompress a base64-encoded XT11 tANS-11 frame back to raw bytes (base64).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "compressed_b64": {"type": "string"},
            },
            "required": ["compressed_b64"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "data_b64": {"type": "string"},
                "in_bytes": {"type": "integer"},
                "out_bytes": {"type": "integer"},
            },
            "required": ["data_b64", "in_bytes", "out_bytes"],
        },
    },
    {
        "name": "xl_mind_tans_cycle_check",
        "description": "Detect sterile reasoning cycles using lag-XOR tANS-11 compression ratios over byte frames.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_u8": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0, "maximum": 255},
                    },
                },
                "trace_b64": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "threshold": {"type": "number"},
            },
            "oneOf": [
                {"required": ["trace_u8"]},
                {"required": ["trace_b64"]},
            ],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "is_cycle": {"type": "boolean"},
                "best_lag": {"type": ["integer", "null"]},
                "best_ratio": {"type": ["number", "null"]},
                "threshold": {"type": "number"},
            },
            "required": ["is_cycle"],
        },
    },
    {
        "name": "xl_mind_lie_rollout",
        "description": "Run a deterministic FP64 Block-SO(3) Lie RevNet rollout with optional inverse backtrack check.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dim": {"type": "integer", "minimum": 1, "maximum": 256},
                "steps": {"type": "integer", "minimum": 0, "maximum": _MAX_LIE_STEPS},
                "scale": {"type": "number"},
                "backtrack": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "dim": {"type": "integer"},
                "steps": {"type": "integer"},
                "norm_drift": {"type": "number"},
                "backtrack_l2": {"type": ["number", "null"]},
            },
            "required": ["norm_drift"],
        },
    },
    {
        "name": "xl_mind_pot_verify",
        "description": "Verify a freestanding 0-import WASM32 SIMD128 Proof-of-Thought binary (with optional tamper check and signing).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "wasm_path": {"type": ["string", "null"]},
                "tamper": {
                    "type": "string",
                    "enum": list(_VALID_TAMPERS),
                },
                "sign_seed_hex": {
                    "type": "string",
                    "description": "Deprecated: prefer XL_MIND_ED25519_SEED_HEX env var.",
                },
            },
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "zero_imports": {"type": "boolean"},
                "has_simd128": {"type": "boolean"},
                "schema": {"type": "string"},
                "receipt_sha256": {"type": "string"},
            },
            "oneOf": [
                {"required": ["ok"]},
                {"required": ["schema", "receipt_sha256"]},
            ],
        },
    },
    {
        "name": "xl_mind_plan_se3",
        "description": "Plan a certified hybrid discrete-continuous SE(3) contact schedule with norm-preserving Block-SO(3) latent transport.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario": {
                    "type": "string",
                    "enum": list(_VALID_SE3_SCENARIOS),
                },
                "horizon": {"type": "integer", "minimum": 1, "maximum": 24},
                "switch_penalty": {"type": ["number", "null"]},
                "max_nodes": {"type": "integer", "minimum": 0, "maximum": _MAX_NODES},
                "latent_dim": {"type": "integer", "minimum": 0, "maximum": 64},
                "sign_seed_hex": {
                    "type": "string",
                    "description": "Deprecated: prefer XL_MIND_ED25519_SEED_HEX env var.",
                },
                "emit_receipt": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "scenario": {"type": "string"},
                "horizon": {"type": "integer"},
                "certified": {"type": "boolean"},
                "schema": {"type": "string"},
                "receipt_sha256": {"type": "string"},
            },
            "required": ["certified"],
        },
    },
    {
        "name": "xl_mind_check_xl",
        "description": "Lex, parse, and type/effect-check XL source code in memory (zero NumPy), returning diagnostics, exports, structs, and @no_alloc/@no_io/@pure summaries.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "filename": {"type": "string"},
            },
            "required": ["source"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "error_count": {"type": "integer"},
                "errors": {"type": "array"},
                "exports": {"type": "array"},
                "structs": {"type": "array"},
            },
            "required": ["ok", "error_count", "errors", "exports", "structs"],
        },
    },
    {
        "name": "xl_mind_verify_wasm",
        "description": "Audit a WASM32 binary (path or base64, max 4 MiB) for zero imports, SIMD128 opcodes, start section, duplicate exports, memory limits, and SHA-256.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "wasm_base64": {"type": "string"},
            },
            "oneOf": [
                {"required": ["path"]},
                {"required": ["wasm_base64"]},
            ],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "sha256": {"type": "string"},
                "bytes": {"type": "integer"},
                "version": {"type": "integer"},
                "imports": {"type": "integer"},
                "exports": {"type": "array", "items": {"type": "string"}},
                "has_simd128": {"type": "boolean"},
                "has_start_section": {"type": "boolean"},
                "duplicate_exports": {"type": "array", "items": {"type": "string"}},
                "memory_limits": {"type": "array"},
            },
            "required": [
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
            ],
        },
    },
    {
        "name": "xl_mind_verify_chain",
        "description": "Verify a tamper-evident Merkle receipt chain via xlc_core.verticals.verify_receipt_chain.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receipts": {
                    "type": "array",
                    "items": {"type": "object"},
                },
            },
            "required": ["receipts"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "length": {"type": "integer"},
                "chain_head_sha256": {"type": ["string", "null"]},
                "results": {"type": "array"},
                "errors": {"type": "array"},
            },
            "required": ["ok", "length", "chain_head_sha256", "results", "errors"],
        },
    },
    {
        "name": "xl_mind_conformal_predict",
        "description": "Compute exact finite-sample split-conformal quantile/set/interval using Fraction arithmetic, with optional Ed25519 receipt signing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "calibration_scores": _NUMBER_ARRAY,
                "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                "candidate_scores": _NUMBER_ARRAY,
                "point_prediction": {"type": "number"},
                "sign": {"type": "boolean"},
                "sign_seed_hex": {"type": "string"},
            },
            "required": ["calibration_scores", "alpha"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "n_cal": {"type": "integer"},
                "alpha": {"type": "number"},
                "alpha_exact": {"type": "string"},
                "target_coverage": {"type": "number"},
                "k": {"type": "integer"},
                "unbounded": {"type": "boolean"},
                "q_hat": {"type": ["number", "null"]},
                "schema": {"type": "string"},
                "receipt_sha256": {"type": "string"},
                "signature": {"type": "object"},
            },
            "required": ["n_cal", "alpha", "alpha_exact", "k", "unbounded", "q_hat"],
        },
    },
]

_TOOL_KEYS: dict[str, frozenset[str]] = {
    t["name"]: frozenset(t["inputSchema"].get("properties", {}).keys()) for t in TOOLS
}

RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "xl-mind://info",
        "name": "XENO-MIND Info",
        "description": "Runtime directory, cache location, compiler/Node availability, and header status.",
        "mimeType": "application/json",
    },
    {
        "uri": "xl-mind://doctor",
        "name": "XENO-MIND Doctor",
        "description": "Live self-test diagnostics across core XENO-MIND C headers and optional WASM assets.",
        "mimeType": "application/json",
    },
    {
        "uri": "xl-mind://headers",
        "name": "XENO-MIND Runtime Headers",
        "description": "Installed share/xl/runtime/*.h headers with byte sizes and SHA-256 digests.",
        "mimeType": "application/json",
    },
    {
        "uri": "xl-mind://lean-proofs",
        "name": "XENO-MIND Lean 4 Proofs",
        "description": "Static summary of proofs/XenoMind.lean theorem counts, toolchain pin, imports, and forbidden-keyword status.",
        "mimeType": "application/json",
    },
]

RESOURCE_TEMPLATES: list[dict[str, Any]] = [
    {
        "uriTemplate": "xl-mind://header/{name}",
        "name": "XENO-MIND Runtime Header Source",
        "description": "Read a single installed runtime header file by filename (e.g. xl_qubo_bnb.h).",
        "mimeType": "text/x-c",
    },
    {
        "uriTemplate": "xl-mind://stdlib/{mod}",
        "name": "XENO-MIND Stdlib XL Module",
        "description": "Read a single installed stdlib .xl module by name (e.g. tensor or tensor.xl).",
        "mimeType": "text/plain",
    },
]

PROMPTS: list[dict[str, Any]] = [
    {
        "name": "neuro_symbolic_qubo_audit",
        "description": "Audit a combinatorial decision problem via exact QUBO/Ising solving and sterile-cycle detection.",
        "arguments": [
            {
                "name": "problem_summary",
                "description": "Short description of the optimization problem or constraints.",
                "required": False,
            },
            {
                "name": "variables",
                "description": "Comma-separated binary decision variable names.",
                "required": False,
            },
        ],
    },
    {
        "name": "verifiable_edge_scorer",
        "description": "Run an end-to-end zero-import WASM Proof-of-Thought, Lie rollout, and receipt verification workflow.",
        "arguments": [
            {
                "name": "wasm_path",
                "description": "Optional path to a Proof-of-Thought .wasm binary.",
                "required": False,
            },
            {
                "name": "domain",
                "description": "Optional vertical domain (portfolio, placement, or scheduling).",
                "required": False,
            },
        ],
    },
    {
        "name": "se3_motion_audit",
        "description": "Audit a certified hybrid SE(3)+QUBO contact plan with signed receipt verification and Lie drift checks.",
        "arguments": [
            {
                "name": "scenario",
                "description": "SE(3) scenario (quadruped_gait, drone_6dof_dock, or arm_grasp).",
                "required": False,
            },
            {
                "name": "horizon",
                "description": "Planning horizon integer in [1, 24].",
                "required": False,
            },
        ],
    },
]


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


def _tool_info(_args: dict[str, Any]) -> dict[str, Any]:
    return mind.get_info()


def _tool_doctor(_args: dict[str, Any]) -> dict[str, Any]:
    return mind.run_doctor()


def _tool_solve_qubo(args: dict[str, Any]) -> dict[str, Any]:
    decomp = _require_bool(args["decomp"], "decomp") if "decomp" in args else False
    block_size = _require_int(args["block_size"], "block_size", minimum=1, maximum=_MAX_BLOCK_SIZE) if "block_size" in args else 20
    max_sweeps = _require_int(args["max_sweeps"], "max_sweeps", minimum=0, maximum=_MAX_SWEEPS) if "max_sweeps" in args else 6
    max_nodes = _require_int(args["max_nodes"], "max_nodes", minimum=0, maximum=_MAX_NODES) if "max_nodes" in args else 50_000_000

    has_ising = "h" in args and "J" in args
    has_qubo = "Q" in args
    if has_ising and has_qubo:
        raise ValueError("Provide either {h, J} or {Q}, not both")
    if has_ising:
        return mind.solve_qubo(
            args["h"],
            args["J"],
            max_nodes=max_nodes,
            decomp=decomp,
            block_size=block_size,
            max_sweeps=max_sweeps,
        )
    if has_qubo:
        return mind._solve_qubo_matrix(
            args["Q"],
            max_nodes=max_nodes,
            decomp=decomp,
            block_size=block_size,
            max_sweeps=max_sweeps,
        )
    raise ValueError("xl_mind_solve_qubo requires either {h, J} or {Q}")


def _tool_optimize_vertical(args: dict[str, Any]) -> dict[str, Any]:
    if "domain" not in args:
        raise ValueError("domain is required")
    if "payload" not in args:
        raise ValueError("payload is required")
    domain = _require_str(args["domain"], "domain")
    if domain not in _VALID_DOMAINS:
        raise ValueError(f"domain must be one of {_VALID_DOMAINS}, got {domain!r}")
    payload = args["payload"]
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")

    kwargs: dict[str, Any] = {}
    seed = _resolve_sign_seed_hex(args)
    if seed is not None:
        kwargs["sign_seed_hex"] = seed
    if "decomp" in args:
        kwargs["decomp"] = _require_bool(args["decomp"], "decomp")
    if "block_size" in args:
        kwargs["block_size"] = _require_int(args["block_size"], "block_size", minimum=1, maximum=_MAX_BLOCK_SIZE)
    if "max_sweeps" in args:
        kwargs["max_sweeps"] = _require_int(args["max_sweeps"], "max_sweeps", minimum=0, maximum=_MAX_SWEEPS)
    if "max_nodes" in args:
        kwargs["max_nodes"] = _require_int(args["max_nodes"], "max_nodes", minimum=0, maximum=_MAX_NODES)

    from xlc_core.verticals import optimize_vertical

    return optimize_vertical(domain, payload, **kwargs)


def _tool_verify_receipt(args: dict[str, Any]) -> dict[str, Any]:
    if "receipt" not in args:
        raise ValueError("receipt is required")
    receipt = args["receipt"]
    if not isinstance(receipt, dict):
        raise ValueError("receipt must be an object")

    from xlc_core.verticals import verify_receipt

    return verify_receipt(receipt)


def _tool_tans_compress(args: dict[str, Any]) -> dict[str, Any]:
    if "data_b64" not in args:
        raise ValueError("data_b64 is required")
    raw = _decode_b64(args["data_b64"], "data_b64")
    comp = mind.tans11_compress(raw)
    ratio = (len(comp) / len(raw)) if len(raw) > 0 else 0.0
    return {
        "compressed_b64": base64.b64encode(comp).decode("ascii"),
        "in_bytes": len(raw),
        "out_bytes": len(comp),
        "ratio": ratio,
    }


def _tool_tans_decompress(args: dict[str, Any]) -> dict[str, Any]:
    if "compressed_b64" not in args:
        raise ValueError("compressed_b64 is required")
    blob = _decode_b64(args["compressed_b64"], "compressed_b64")
    raw = mind.tans11_decompress(blob)
    return {
        "data_b64": base64.b64encode(raw).decode("ascii"),
        "in_bytes": len(blob),
        "out_bytes": len(raw),
    }


def _tool_tans_cycle_check(args: dict[str, Any]) -> dict[str, Any]:
    has_u8 = "trace_u8" in args
    has_b64 = "trace_b64" in args
    if has_u8 == has_b64:
        raise ValueError("Provide exactly one of trace_u8 or trace_b64")
    threshold = _require_number(args["threshold"], "threshold") if "threshold" in args else 0.35

    frames: list[bytes] = []
    if has_u8:
        seq = args["trace_u8"]
        if not isinstance(seq, list) or len(seq) == 0:
            raise ValueError("trace_u8 must be a non-empty array of uint8 arrays")
        for i, item in enumerate(seq):
            if not isinstance(item, list):
                raise ValueError(f"trace_u8[{i}] must be an array of integers in [0, 255]")
            buf = bytearray(len(item))
            for j, b in enumerate(item):
                if isinstance(b, bool) or not isinstance(b, int) or b < 0 or b > 255:
                    raise ValueError(f"trace_u8[{i}][{j}] must be an integer in [0, 255]")
                buf[j] = b
            frames.append(bytes(buf))
    else:
        seq = args["trace_b64"]
        if not isinstance(seq, list) or len(seq) == 0:
            raise ValueError("trace_b64 must be a non-empty array of base64 strings")
        for i, item in enumerate(seq):
            frames.append(_decode_b64(item, f"trace_b64[{i}]"))

    return mind.tans11_cycle_score(frames, threshold=threshold)


def _tool_lie_rollout(args: dict[str, Any]) -> dict[str, Any]:
    dim = _require_int(args["dim"], "dim", minimum=1, maximum=256) if "dim" in args else 64
    steps = _require_int(args["steps"], "steps", minimum=0, maximum=_MAX_LIE_STEPS) if "steps" in args else 100
    scale = _require_number(args["scale"], "scale") if "scale" in args else 0.08
    backtrack = _require_bool(args["backtrack"], "backtrack") if "backtrack" in args else True
    return mind.lie_so3_rollout(dim=dim, steps=steps, scale=scale, backtrack=backtrack)


def _tool_pot_verify(
    args: dict[str, Any],
    *,
    allow_wasm_dirs: Sequence[Path] | None = None,
) -> dict[str, Any]:
    wasm_path_raw = args.get("wasm_path")
    if wasm_path_raw is not None:
        raw_path = _require_str(wasm_path_raw, "wasm_path")
        allowed = allow_wasm_dirs if allow_wasm_dirs is not None else _default_allow_wasm_dirs()
        wasm_path = _validate_wasm_path(raw_path, allowed)
    else:
        wasm_path = None

    tamper = _require_str(args["tamper"], "tamper") if "tamper" in args else "none"
    if tamper not in _VALID_TAMPERS:
        raise ValueError(f"tamper must be one of {_VALID_TAMPERS}, got {tamper!r}")

    sign_seed_hex = _resolve_sign_seed_hex(args)

    if sign_seed_hex is not None:
        try:
            from xlc_core.verticals import score_verifiable_edge
        except ImportError:
            score_verifiable_edge = None
        if score_verifiable_edge is not None:
            return score_verifiable_edge(
                wasm_path=wasm_path,
                tamper=tamper,
                sign_seed_hex=sign_seed_hex,
            )

    return mind.pot_verify_wasm(wasm_path=wasm_path, tamper=tamper)


def _tool_plan_se3(args: dict[str, Any]) -> dict[str, Any]:
    scenario = _require_str(args["scenario"], "scenario") if "scenario" in args else "quadruped_gait"
    if scenario not in _VALID_SE3_SCENARIOS:
        raise ValueError(f"scenario must be one of {_VALID_SE3_SCENARIOS}, got {scenario!r}")
    horizon = _require_int(args["horizon"], "horizon", minimum=1, maximum=24) if "horizon" in args else 12
    switch_penalty: float | None = None
    if "switch_penalty" in args and args["switch_penalty"] is not None:
        switch_penalty = _require_number(args["switch_penalty"], "switch_penalty")
    max_nodes = _require_int(args["max_nodes"], "max_nodes", minimum=0, maximum=_MAX_NODES) if "max_nodes" in args else 0
    latent_dim = _require_int(args["latent_dim"], "latent_dim", minimum=0, maximum=64) if "latent_dim" in args else 24
    emit_receipt = _require_bool(args["emit_receipt"], "emit_receipt") if "emit_receipt" in args else False
    sign_seed_hex = _resolve_sign_seed_hex(args)

    if emit_receipt or sign_seed_hex is not None:
        from xlc_core.verticals import plan_se3_receipt

        return plan_se3_receipt(
            scenario=scenario,
            horizon=horizon,
            switch_penalty=switch_penalty,
            max_nodes=max_nodes,
            latent_dim=latent_dim,
            sign_seed_hex=sign_seed_hex,
        )

    return mind.plan_se3_contacts(
        scenario=scenario,
        horizon=horizon,
        switch_penalty=switch_penalty,
        max_nodes=max_nodes,
        latent_dim=latent_dim,
    )


def _fmt_typeref(tr: Any) -> str:
    prefix = "&" if getattr(tr, "ptr", False) else ""
    dims = "".join(f"[{d}]" for d in getattr(tr, "dims", ()))
    return f"{prefix}{tr.base}{dims}"


def _tool_check_xl(args: dict[str, Any]) -> dict[str, Any]:
    if "source" not in args:
        raise ValueError("source is required")
    source = _require_str(args["source"], "source")
    filename = _require_str(args["filename"], "filename") if "filename" in args else "<mcp>"

    from xlc_core.ast_nodes import Fn, StructDecl, XLError
    from xlc_core.checker import Checker
    from xlc_core.lexer import lex
    from xlc_core.parser import parse_all

    errors: list[dict[str, Any]] = []
    exports: list[dict[str, Any]] = []
    structs: list[dict[str, Any]] = []

    try:
        toks = lex(source)
    except XLError as ex:
        return {
            "ok": False,
            "error_count": 1,
            "errors": [{"line": ex.line, "col": ex.col, "message": ex.msg}],
            "exports": [],
            "structs": [],
        }

    prog, parse_errs = parse_all(toks, file=filename)
    for ex in parse_errs:
        errors.append({"line": ex.line, "col": ex.col, "message": ex.msg})

    checker = Checker(prog)
    if not parse_errs:
        for ex in checker.check_all():
            errors.append({"line": ex.line, "col": ex.col, "message": ex.msg})

    for decl in prog.decls:
        if isinstance(decl, StructDecl):
            structs.append(
                {
                    "name": decl.name,
                    "fields": [
                        {"name": fname, "type": _fmt_typeref(ftype)}
                        for fname, ftype in decl.fields
                    ],
                    "packed": bool(decl.packed),
                    "soa": bool(decl.soa),
                    "align": int(decl.align),
                }
            )
        elif isinstance(decl, Fn) and "export" in decl.attrs:
            eff = checker.fn_effects.get(decl.name, {})
            exports.append(
                {
                    "name": decl.name,
                    "params": [
                        {"name": p.name, "type": _fmt_typeref(p.type_ref)}
                        for p in decl.params
                    ],
                    "ret": _fmt_typeref(decl.ret) if decl.ret is not None else "void",
                    "attrs": sorted(decl.attrs.keys()),
                    "no_alloc": "no_alloc" in decl.attrs,
                    "no_io": "no_io" in decl.attrs,
                    "pure": "pure" in decl.attrs,
                    "inferred_zero_alloc": eff.get("inferred_zero_alloc"),
                    "inferred_zero_io": eff.get("inferred_zero_io"),
                    "inferred_pure": eff.get("inferred_pure"),
                }
            )

    return {
        "ok": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "exports": exports,
        "structs": structs,
    }


def _tool_verify_wasm(
    args: dict[str, Any],
    *,
    allow_wasm_dirs: Sequence[Path] | None = None,
) -> dict[str, Any]:
    has_path = "path" in args and args["path"] is not None
    has_b64 = "wasm_base64" in args and args["wasm_base64"] is not None
    if has_path == has_b64:
        raise ValueError("Provide exactly one of path or wasm_base64")

    if has_path:
        path_str = _require_str(args["path"], "path")
        if not path_str:
            raise ValueError("path must be a non-empty string")
        allowed = allow_wasm_dirs if allow_wasm_dirs is not None else _default_allow_wasm_dirs()
        validated_path = _validate_wasm_path(path_str, allowed)
        with Path(validated_path).open("rb") as fh:
            raw = fh.read(_MAX_WASM_BYTES + 1)
        if len(raw) > _MAX_WASM_BYTES:
            raise ValueError(f"WASM binary exceeds maximum size of {_MAX_WASM_BYTES} bytes")
    else:
        b64_text = _require_str(args["wasm_base64"], "wasm_base64")
        max_b64_len = ((_MAX_VERIFY_WASM_B64_BYTES + 2) // 3) * 4
        if len(b64_text) > max_b64_len:
            raise ValueError(
                f"wasm_base64 exceeds maximum decoded size of {_MAX_VERIFY_WASM_B64_BYTES} bytes"
            )
        raw = _decode_b64(b64_text, "wasm_base64")
        if len(raw) > _MAX_VERIFY_WASM_B64_BYTES:
            raise ValueError(
                f"WASM binary exceeds maximum size of {_MAX_VERIFY_WASM_B64_BYTES} bytes"
            )

    from xlc_core.wasm import verify_wasm_zero_imports

    info = verify_wasm_zero_imports(raw)
    has_start = bool(info.get("has_start_section", False))
    dup_exports = list(info.get("duplicate_exports", []))
    mem_limits = list(info.get("memory_limits", []))
    imports = int(info["imports"])
    ok = (imports == 0) and (not has_start) and (len(dup_exports) == 0)
    return {
        "ok": ok,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": int(info["bytes"]),
        "version": int(info["version"]),
        "imports": imports,
        "exports": list(info["exports"]),
        "has_simd128": bool(info["has_simd128"]),
        "has_start_section": has_start,
        "duplicate_exports": dup_exports,
        "memory_limits": mem_limits,
    }


def _tool_verify_chain(args: dict[str, Any]) -> dict[str, Any]:
    if "receipts" not in args:
        raise ValueError("receipts is required")
    receipts = args["receipts"]
    if not isinstance(receipts, list) or not all(isinstance(r, dict) for r in receipts):
        raise ValueError("receipts must be an array of objects")

    try:
        from xlc_core.verticals import verify_receipt_chain
    except ImportError:
        return {
            "ok": False,
            "length": len(receipts),
            "chain_head_sha256": None,
            "results": [],
            "errors": ["xlc_core.verticals.verify_receipt_chain is unavailable"],
        }
    return verify_receipt_chain(receipts)


def _tool_conformal_predict(args: dict[str, Any]) -> dict[str, Any]:
    if "calibration_scores" not in args:
        raise ValueError("calibration_scores is required")
    if "alpha" not in args:
        raise ValueError("alpha is required")

    raw_cal = args["calibration_scores"]
    if not isinstance(raw_cal, list) or len(raw_cal) == 0:
        raise ValueError("calibration_scores must be a non-empty array of finite numbers")
    cal = [_require_number(x, f"calibration_scores[{i}]") for i, x in enumerate(raw_cal)]

    alpha = _require_number(args["alpha"], "alpha")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {alpha}")
    alpha_frac = Fraction(str(alpha))
    if not (Fraction(0) < alpha_frac < Fraction(1)):
        raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {alpha}")

    n = len(cal)
    k = math.ceil((n + 1) * (1 - alpha_frac))
    sorted_cal = sorted(cal)
    if k > n:
        unbounded = True
        q_hat: float | None = None
    elif k < 1:
        unbounded = False
        q_hat = sorted_cal[0]
    else:
        unbounded = False
        q_hat = sorted_cal[k - 1]

    result: dict[str, Any] = {
        "n_cal": n,
        "alpha": alpha,
        "alpha_exact": str(alpha_frac),
        "target_coverage": float(1 - alpha_frac),
        "k": k,
        "unbounded": unbounded,
        "q_hat": q_hat,
    }

    if "candidate_scores" in args and args["candidate_scores"] is not None:
        raw_cands = args["candidate_scores"]
        if not isinstance(raw_cands, list):
            raise ValueError("candidate_scores must be an array of finite numbers")
        cands = [_require_number(x, f"candidate_scores[{i}]") for i, x in enumerate(raw_cands)]
        mask = [True if (unbounded or q_hat is None) else (s <= q_hat) for s in cands]
        indices = [i for i, inc in enumerate(mask) if inc]
        result["candidate_scores"] = cands
        result["prediction_set_mask"] = mask
        result["prediction_set_indices"] = indices
        result["prediction_set_size"] = len(indices)

    if "point_prediction" in args and args["point_prediction"] is not None:
        pt = _require_number(args["point_prediction"], "point_prediction")
        result["point_prediction"] = pt
        if unbounded or q_hat is None:
            result["interval"] = None
        elif q_hat < 0.0:
            result["interval"] = []
        else:
            result["interval"] = [pt - q_hat, pt + q_hat]

    sign_flag = _require_bool(args["sign"], "sign") if "sign" in args else False
    has_explicit_seed = "sign_seed_hex" in args and args["sign_seed_hex"] is not None
    sign_seed_hex: str | None = None
    if sign_flag or has_explicit_seed:
        sign_seed_hex = _resolve_sign_seed_hex(args)

    if sign_flag or sign_seed_hex is not None:
        from xlc_core import ed25519

        if sign_seed_hex is not None:
            if len(sign_seed_hex) != 64 or not all(ch in "0123456789abcdefABCDEF" for ch in sign_seed_hex):
                raise ValueError("sign_seed_hex must be exactly 64 hexadecimal characters (32 bytes)")
            seed = bytes.fromhex(sign_seed_hex)
            pub = ed25519.public_key_from_seed(seed)
        else:
            seed, pub = ed25519.keygen()

        receipt_body = dict(result)
        receipt_body["schema"] = "xl.mind.conformal.receipt.v1"
        canon = json.dumps(receipt_body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        digest_hex = hashlib.sha256(canon).hexdigest()
        sig = ed25519.sign(seed, bytes.fromhex(digest_hex))
        receipt_body["receipt_sha256"] = digest_hex
        receipt_body["signature"] = {
            "alg": "ed25519",
            "public_key_hex": pub.hex(),
            "signature_hex": sig.hex(),
        }
        return receipt_body

    return result


_TOOL_HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "xl_mind_info": _tool_info,
    "xl_mind_doctor": _tool_doctor,
    "xl_mind_solve_qubo": _tool_solve_qubo,
    "xl_mind_optimize_vertical": _tool_optimize_vertical,
    "xl_mind_verify_receipt": _tool_verify_receipt,
    "xl_mind_tans_compress": _tool_tans_compress,
    "xl_mind_tans_decompress": _tool_tans_decompress,
    "xl_mind_tans_cycle_check": _tool_tans_cycle_check,
    "xl_mind_lie_rollout": _tool_lie_rollout,
    "xl_mind_pot_verify": _tool_pot_verify,
    "xl_mind_plan_se3": _tool_plan_se3,
    "xl_mind_check_xl": _tool_check_xl,
    "xl_mind_verify_wasm": _tool_verify_wasm,
    "xl_mind_verify_chain": _tool_verify_chain,
    "xl_mind_conformal_predict": _tool_conformal_predict,
}


# ---------------------------------------------------------------------------
# Resource & Prompt builders
# ---------------------------------------------------------------------------

_LEAN_FORBIDDEN_RE = re.compile(r"\b(sorry|axiom|admit|unsafe|implemented_by|extern)\b")
_LEAN_PUB_THM_RE = re.compile(r"^(?!\s*private\b)\s*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)", re.M)
_LEAN_PRIV_THM_RE = re.compile(r"^\s*private\s+(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)", re.M)
_SAFE_HEADER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*\.h$")
_SAFE_MOD_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


def _list_runtime_headers() -> dict[str, Any]:
    runtime_dir = find_runtime_dir()
    headers: list[dict[str, Any]] = []
    if runtime_dir.is_dir():
        for hp in sorted(runtime_dir.glob("*.h"), key=lambda p: p.name):
            data = hp.read_bytes()
            headers.append(
                {
                    "name": hp.name,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
    return {
        "runtime_dir": str(runtime_dir),
        "count": len(headers),
        "headers": headers,
    }


def _inspect_lean_proofs() -> dict[str, Any]:
    proofs_dir = find_proofs_dir()
    proof_path = proofs_dir / "XenoMind.lean"
    tc_path = proofs_dir / "lean-toolchain"
    toolchain = tc_path.read_text(encoding="utf-8").strip() if tc_path.is_file() else None
    if not proof_path.is_file():
        return {
            "available": False,
            "path": str(proof_path),
            "toolchain": toolchain,
            "theorems": {"public": 0, "private": 0, "total": 0},
            "imports_count": 0,
            "forbidden_keywords_clean": None,
            "forbidden_keyword_hits": [],
        }

    raw = proof_path.read_bytes()
    text = raw.decode("utf-8")
    pub_count = len(_LEAN_PUB_THM_RE.findall(text))
    priv_count = len(_LEAN_PRIV_THM_RE.findall(text))
    imports = [ln.strip() for ln in text.splitlines() if re.match(r"^\s*import\s+", ln)]
    hits = [
        {"line": lineno, "keyword": match.group(1)}
        for lineno, line in enumerate(text.splitlines(), start=1)
        for match in _LEAN_FORBIDDEN_RE.finditer(line)
    ]
    return {
        "available": True,
        "path": str(proof_path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "toolchain": toolchain,
        "theorems": {
            "public": pub_count,
            "private": priv_count,
            "total": pub_count + priv_count,
        },
        "imports_count": len(imports),
        "forbidden_keywords_clean": len(hits) == 0,
        "forbidden_keyword_hits": hits,
    }


def _read_template_file(uri: str, base_dir: Path, filename: str, mime_type: str) -> dict[str, Any]:
    resolved_dir = base_dir.resolve()
    target = (resolved_dir / filename).resolve()
    if target.parent != resolved_dir:
        raise ValueError(f"Path traversal rejected for resource: {uri}")
    if not target.is_file():
        raise KeyError(uri)
    return {
        "contents": [
            {
                "uri": uri,
                "mimeType": mime_type,
                "text": target.read_text(encoding="utf-8", errors="replace"),
            }
        ]
    }


def _read_resource(uri: str) -> dict[str, Any]:
    if uri == "xl-mind://info":
        payload = mind.get_info()
    elif uri == "xl-mind://doctor":
        payload = mind.run_doctor()
    elif uri == "xl-mind://headers":
        payload = _list_runtime_headers()
    elif uri == "xl-mind://lean-proofs":
        payload = _inspect_lean_proofs()
    elif uri.startswith("xl-mind://header/"):
        name = uri[len("xl-mind://header/"):]
        if not name or ".." in name or "/" in name or "\\" in name or not _SAFE_HEADER_RE.fullmatch(name):
            raise ValueError(f"Invalid header resource name: {name!r}")
        return _read_template_file(uri, find_runtime_dir(), name, "text/x-c")
    elif uri.startswith("xl-mind://stdlib/"):
        mod = uri[len("xl-mind://stdlib/"):]
        if not mod or ".." in mod or "/" in mod or "\\" in mod or not _SAFE_MOD_RE.fullmatch(mod):
            raise ValueError(f"Invalid stdlib module name: {mod!r}")
        if mod.endswith(".xl"):
            fname = mod
        elif "." in mod:
            raise ValueError(f"Invalid stdlib module name: {mod!r}")
        else:
            fname = f"{mod}.xl"
        return _read_template_file(uri, find_lib_dir(), fname, "text/plain")
    else:
        raise KeyError(uri)
    return {
        "contents": [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(payload, indent=2),
            }
        ]
    }


def _get_prompt(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "neuro_symbolic_qubo_audit":
        summary = str(arguments.get("problem_summary", "combinatorial optimization problem"))
        variables = str(arguments.get("variables", "x_0, ..., x_{n-1}"))
        text = (
            f"Audit the following problem using XENO-MIND exact neuro-symbolic tools:\n"
            f"- Problem: {summary}\n"
            f"- Decision variables: {variables}\n\n"
            "Workflow:\n"
            "1. Call `xl_mind_doctor` to verify local runtime headers and compiler health.\n"
            "2. Encode the objective and penalty constraints as Ising `{h, J}` or QUBO `{Q}`.\n"
            "3. Call `xl_mind_solve_qubo` (enable `decomp=true` for n > 32).\n"
            "4. Inspect `certified`, `best_bits`, `best_energy`, and `nodes_visited`.\n"
            "5. If running iterative reasoning steps, call `xl_mind_tans_cycle_check` on trace frames to detect sterile cycles."
        )
        return {
            "description": "Audit a combinatorial problem with exact QUBO/Ising solving and cycle checking.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    if name == "verifiable_edge_scorer":
        wasm_path = str(arguments.get("wasm_path", "(default prebuilt xeno_pot_v2.wasm)"))
        domain = str(arguments.get("domain", "portfolio"))
        text = (
            "Run the verifiable edge scoring and receipt audit workflow:\n"
            f"- WASM target: {wasm_path}\n"
            f"- Vertical domain: {domain}\n\n"
            "Workflow:\n"
            "1. Call `xl_mind_pot_verify` with `tamper=\"none\"` and confirm `zero_imports=true`, `has_simd128=true`, and `ok=true`.\n"
            "2. Call `xl_mind_pot_verify` with `tamper=\"logit\"` and confirm `tamper_detected=true`.\n"
            "3. Call `xl_mind_lie_rollout` (`dim=64`, `steps=100`, `backtrack=true`) to verify norm preservation and exact invertibility.\n"
            f"4. Optionally call `xl_mind_optimize_vertical` for domain `{domain}` and verify its signed receipt with `xl_mind_verify_receipt`."
        )
        return {
            "description": "Verify 0-import WASM Proof-of-Thought, Lie RevNet stability, and signed receipts.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    if name == "se3_motion_audit":
        scenario = str(arguments.get("scenario", "quadruped_gait"))
        horizon = str(arguments.get("horizon", "12"))
        text = (
            "Run the certified SE(3)+QUBO motion audit workflow:\n"
            f"- Scenario: {scenario}\n"
            f"- Horizon: {horizon}\n\n"
            "Workflow:\n"
            "1. Call `xl_mind_doctor` to verify runtime headers and compiler health.\n"
            f"2. Call `xl_mind_plan_se3` with `scenario=\"{scenario}\"`, `horizon={horizon}`, and `emit_receipt=true`.\n"
            "3. Call `xl_mind_verify_receipt` on the emitted `xl.mind.se3.receipt.v1` receipt and confirm `ok=true` and `digest_ok=true`.\n"
            "4. Inspect `audit.max_ortho_err`, `audit.latent_norm_drift`, `audit.goal_geodesic_dist`, `audit.best_obj`, and `certified`."
        )
        return {
            "description": "Audit a certified SE(3)+QUBO contact plan with signed receipt verification and Lie drift checks.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    raise KeyError(name)


# ---------------------------------------------------------------------------
# Server dispatcher
# ---------------------------------------------------------------------------


class McpMindServer:
    """Stateless JSON-RPC 2.0 dispatcher implementing MCP `2025-06-18`."""

    def __init__(self, *, allow_wasm_dirs: Sequence[Path | str] | None = None) -> None:
        if allow_wasm_dirs is None:
            self._allow_wasm_dirs = _default_allow_wasm_dirs()
        else:
            self._allow_wasm_dirs = tuple(
                Path(d).expanduser().resolve(strict=False) for d in allow_wasm_dirs
            )

    def handle_raw(self, raw_bytes: bytes) -> dict[str, Any] | list[dict[str, Any]] | None:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            return _rpc_error(None, ERR_PARSE, f"Invalid UTF-8 payload: {exc}")
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            return _rpc_error(None, ERR_PARSE, f"Parse error: {exc.msg}")
        except RecursionError:
            return _rpc_error(None, ERR_INVALID_PARAMS, f"JSON nesting depth exceeds maximum of {_MAX_JSON_DEPTH}")
        return self.handle_message(obj)

    def handle_message(self, msg: Any) -> dict[str, Any] | list[dict[str, Any]] | None:
        if isinstance(msg, list):
            if len(msg) == 0:
                return _rpc_error(None, ERR_INVALID_REQUEST, "Empty JSON-RPC batch")
            if len(msg) > _MAX_BATCH_SIZE:
                return _rpc_error(
                    None,
                    ERR_INVALID_REQUEST,
                    f"JSON-RPC batch too large: {len(msg)} > {_MAX_BATCH_SIZE}",
                )
            responses: list[dict[str, Any]] = []
            for item in msg:
                if not isinstance(item, dict):
                    try:
                        _check_json_depth(item, _MAX_JSON_DEPTH - 1)
                    except ValueError:
                        return _rpc_error(
                            None,
                            ERR_INVALID_PARAMS,
                            f"JSON nesting depth exceeds maximum of {_MAX_JSON_DEPTH}",
                        )
                resp = self._handle_single(item)
                if resp is not None:
                    responses.append(resp)
            return responses if responses else None
        return self._handle_single(msg)

    def _handle_single(self, req: Any) -> dict[str, Any] | None:
        if not isinstance(req, dict):
            try:
                _check_json_depth(req, _MAX_JSON_DEPTH)
            except ValueError as exc:
                return _rpc_error(None, ERR_INVALID_PARAMS, str(exc))
            return _rpc_error(None, ERR_INVALID_REQUEST, "JSON-RPC request must be an object")

        has_id = "id" in req
        msg_id = req.get("id")
        if has_id and msg_id is not None and (
            isinstance(msg_id, bool) or not isinstance(msg_id, (int, float, str))
        ):
            return _rpc_error(None, ERR_INVALID_REQUEST, "Invalid JSON-RPC id type")

        try:
            _check_json_depth(req, _MAX_JSON_DEPTH)
        except ValueError as exc:
            return _rpc_error(msg_id if has_id else None, ERR_INVALID_PARAMS, str(exc))

        if req.get("jsonrpc") != "2.0":
            return _rpc_error(msg_id if has_id else None, ERR_INVALID_REQUEST, "jsonrpc must be '2.0'")

        method = req.get("method")
        if not isinstance(method, str) or not method:
            return _rpc_error(msg_id if has_id else None, ERR_INVALID_REQUEST, "method must be a non-empty string")

        params = req.get("params")
        if params is None:
            params_dict: dict[str, Any] = {}
        elif isinstance(params, dict):
            params_dict = params
        else:
            if not has_id:
                return None
            return _rpc_error(msg_id, ERR_INVALID_PARAMS, "params must be an object")

        # Notifications carry no id and must never produce a response.
        if not has_id:
            return None

        if method == "notifications/initialized":
            return _rpc_error(
                msg_id,
                ERR_INVALID_REQUEST,
                "notifications/initialized is a notification and must not include 'id'",
            )

        if method == "initialize":
            return _rpc_result(
                msg_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {},
                        "resources": {},
                        "prompts": {},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            )

        if method == "ping":
            return _rpc_result(msg_id, {})

        if method == "tools/list":
            return _rpc_result(msg_id, {"tools": TOOLS})

        if method == "tools/call":
            return self._handle_tool_call(msg_id, params_dict)

        if method == "resources/list":
            return _rpc_result(msg_id, {"resources": RESOURCES})

        if method == "resources/templates/list":
            return _rpc_result(msg_id, {"resourceTemplates": RESOURCE_TEMPLATES})

        if method == "resources/read":
            uri = params_dict.get("uri")
            if not isinstance(uri, str) or not uri:
                return _rpc_error(msg_id, ERR_INVALID_PARAMS, "resources/read requires non-empty string 'uri'")
            try:
                return _rpc_result(msg_id, _read_resource(uri))
            except ValueError as exc:
                return _rpc_error(msg_id, ERR_INVALID_PARAMS, str(exc))
            except KeyError:
                return _rpc_error(msg_id, ERR_RESOURCE_NOT_FOUND, f"Resource not found: {uri}")
            except Exception as exc:
                return _rpc_error(msg_id, ERR_INTERNAL, f"Failed to read resource {uri}: {exc}")

        if method == "prompts/list":
            return _rpc_result(msg_id, {"prompts": PROMPTS})

        if method == "prompts/get":
            name = params_dict.get("name")
            if not isinstance(name, str) or not name:
                return _rpc_error(msg_id, ERR_INVALID_PARAMS, "prompts/get requires non-empty string 'name'")
            prompt_args = params_dict.get("arguments")
            if prompt_args is None:
                prompt_args_dict: dict[str, Any] = {}
            elif isinstance(prompt_args, dict):
                prompt_args_dict = prompt_args
            else:
                return _rpc_error(msg_id, ERR_INVALID_PARAMS, "prompts/get 'arguments' must be an object")
            try:
                return _rpc_result(msg_id, _get_prompt(name, prompt_args_dict))
            except KeyError:
                return _rpc_error(msg_id, ERR_INVALID_PARAMS, f"Unknown prompt: {name}")

        return _rpc_error(msg_id, ERR_METHOD_NOT_FOUND, f"Method not found: {method}")

    def _handle_tool_call(self, msg_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            return _rpc_error(msg_id, ERR_INVALID_PARAMS, "tools/call requires non-empty string 'name'")
        raw_args = params.get("arguments")
        if raw_args is None:
            tool_args: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            tool_args = raw_args
        else:
            return _rpc_error(msg_id, ERR_INVALID_PARAMS, "tools/call 'arguments' must be an object")

        handler = _TOOL_HANDLERS.get(name)
        if handler is None:
            return _rpc_error(msg_id, ERR_INVALID_PARAMS, f"Unknown tool: {name}")

        try:
            _check_allowed_keys(tool_args, _TOOL_KEYS[name], name)
            if name == "xl_mind_pot_verify":
                result = _tool_pot_verify(tool_args, allow_wasm_dirs=self._allow_wasm_dirs)
            elif name == "xl_mind_verify_wasm":
                result = _tool_verify_wasm(tool_args, allow_wasm_dirs=self._allow_wasm_dirs)
            else:
                result = handler(tool_args)
            return _rpc_result(
                msg_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result),
                        }
                    ],
                    "structuredContent": result,
                    "isError": False,
                },
            )
        except Exception as exc:
            return _rpc_result(
                msg_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps({"error": str(exc), "type": type(exc).__name__}),
                        }
                    ],
                    "isError": True,
                },
            )

    def serve_stdio(
        self,
        in_stream: BinaryIO | None = None,
        out_stream: BinaryIO | None = None,
    ) -> int:
        reader = in_stream if in_stream is not None else sys.stdin.buffer
        writer = out_stream if out_stream is not None else sys.stdout.buffer
        while True:
            try:
                frame = read_message(reader)
            except _FramingError as exc:
                print(f"xl-mind-mcp framing error: {exc}", file=sys.stderr)
                write_message(writer, _rpc_error(None, exc.code, str(exc)), exc.framing)
                continue
            if frame is None:
                return 0
            framing, raw_bytes = frame
            response = self.handle_raw(raw_bytes)
            if response is not None:
                write_message(writer, response, framing)


# ---------------------------------------------------------------------------
# Config & Self-test CLI helpers
# ---------------------------------------------------------------------------


def print_client_config() -> str:
    """Return copy-pasteable MCP client configuration JSON."""
    cfg = {
        "mcpServers": {
            "xl-mind": {
                "command": "xl-mind-mcp",
                "args": [],
            }
        }
    }
    return json.dumps(cfg, indent=2)


def run_self_test() -> dict[str, Any]:
    """Run an in-process MCP handshake, tools/list, templates, depth guard, doctor, and NQ=4 QUBO check."""
    srv = McpMindServer()
    init_resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "xl-mind-self-test", "version": SERVER_VERSION},
            },
        }
    )
    assert isinstance(init_resp, dict)
    init_ok = init_resp.get("result", {}).get("protocolVersion") == PROTOCOL_VERSION

    notif_resp = srv.handle_message(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}
    )
    notif_ok = notif_resp is None

    list_resp = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert isinstance(list_resp, dict)
    tools = list_resp.get("result", {}).get("tools", [])
    tool_names = [t["name"] for t in tools]
    tools_ok = len(tool_names) == 15 and all("outputSchema" in t for t in tools)

    tmpl_resp = srv.handle_message({"jsonrpc": "2.0", "id": 5, "method": "resources/templates/list"})
    assert isinstance(tmpl_resp, dict)
    tmpl_uris = {t["uriTemplate"] for t in tmpl_resp.get("result", {}).get("resourceTemplates", [])}
    templates_ok = tmpl_uris == {"xl-mind://header/{name}", "xl-mind://stdlib/{mod}"}

    deep: Any = 1
    for _ in range(_MAX_JSON_DEPTH + 2):
        deep = {"a": deep}
    depth_resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "xl_mind_info", "arguments": deep},
        }
    )
    depth_guard_ok = (
        isinstance(depth_resp, dict)
        and depth_resp.get("error", {}).get("code") == ERR_INVALID_PARAMS
    )

    doc_resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "xl_mind_doctor", "arguments": {}},
        }
    )
    assert isinstance(doc_resp, dict)
    doc_res = doc_resp["result"]
    doc_data = json.loads(doc_res["content"][0]["text"])
    doc_struct_ok = doc_res.get("structuredContent") == doc_data
    doctor_ok = (not doc_res["isError"]) and bool(doc_data.get("ok"))

    h = [0.7, -1.1, 0.3, -0.5]
    j_mat = [
        [0.0, 0.9, -0.4, 0.2],
        [0.9, 0.0, 0.6, -0.8],
        [-0.4, 0.6, 0.0, 0.5],
        [0.2, -0.8, 0.5, 0.0],
    ]
    qubo_resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "xl_mind_solve_qubo", "arguments": {"h": h, "J": j_mat}},
        }
    )
    assert isinstance(qubo_resp, dict)
    qubo_res = qubo_resp["result"]
    qubo_data = json.loads(qubo_res["content"][0]["text"])
    qubo_struct_ok = qubo_res.get("structuredContent") == qubo_data
    bf_mask, bf_e = mind._brute_ising_energy(h, j_mat)
    qubo_ok = (
        (not qubo_res["isError"])
        and bool(qubo_data.get("certified"))
        and qubo_data.get("best_mask") == bf_mask
        and abs(float(qubo_data.get("best_energy", 0.0)) - bf_e) < 1e-12
    )
    structured_content_ok = doc_struct_ok and qubo_struct_ok

    ok = (
        init_ok
        and notif_ok
        and tools_ok
        and templates_ok
        and depth_guard_ok
        and structured_content_ok
        and doctor_ok
        and qubo_ok
    )
    return {
        "ok": ok,
        "protocol_version": init_resp.get("result", {}).get("protocolVersion"),
        "server": init_resp.get("result", {}).get("serverInfo"),
        "init_ok": init_ok,
        "notification_suppressed": notif_ok,
        "tool_count": len(tool_names),
        "tools": tool_names,
        "templates_ok": templates_ok,
        "depth_guard_ok": depth_guard_ok,
        "structured_content_ok": structured_content_ok,
        "doctor_ok": doctor_ok,
        "qubo_ok": qubo_ok,
        "qubo_nq4": {
            "best_mask": qubo_data.get("best_mask"),
            "best_energy": qubo_data.get("best_energy"),
            "expected_mask": bf_mask,
            "expected_energy": bf_e,
            "certified": qubo_data.get("certified"),
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xl-mind-mcp",
        description="Zero-dependency stdio MCP 2025-06-18 server for XENO-MIND.",
    )
    parser.add_argument(
        "--allow-wasm-dir",
        action="append",
        default=[],
        help="Additional directory allowed for xl_mind_pot_verify wasm_path (repeatable)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--print-config",
        action="store_true",
        help="Print copy-pasteable MCP client configuration JSON and exit",
    )
    group.add_argument(
        "--self-test",
        action="store_true",
        help="Run in-process MCP handshake, tools/list, doctor, and NQ=4 QUBO self-test",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.print_config:
        print(print_client_config())
        return 0

    if args.self_test:
        try:
            summary = run_self_test()
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            return 1
        print(json.dumps(summary, indent=2))
        return 0 if summary["ok"] else 1

    allow_dirs = list(_default_allow_wasm_dirs()) + [Path(d) for d in args.allow_wasm_dir]
    server = McpMindServer(allow_wasm_dirs=allow_dirs)
    return server.serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
