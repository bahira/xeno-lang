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
import hashlib
import json
import math
import sys
from typing import Any, BinaryIO, Callable, Sequence

from xlc_core import mind
from xlc_core.paths import find_runtime_dir

__all__ = [
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "TOOLS",
    "RESOURCES",
    "PROMPTS",
    "McpMindServer",
    "print_client_config",
    "run_self_test",
    "main",
]

PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "xl-mind-mcp"
SERVER_VERSION = "2.6.1"

ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603
ERR_RESOURCE_NOT_FOUND = -32002

_MAX_CONTENT_LENGTH = 64 * 1024 * 1024  # 64 MiB guard against malformed headers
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


def read_message(stream: BinaryIO) -> tuple[str, bytes] | None:
    """Read one JSON-RPC message from a binary stream.

    Returns `(framing, raw_bytes)` where `framing` is `"ndjson"` or
    `"content-length"`, or `None` on clean EOF.
    """
    while True:
        line = stream.readline()
        if not line:
            return None
        stripped = line.strip()
        if not stripped:
            continue

        lower = stripped.lower()
        if lower.startswith(b"content-length:") or lower.startswith(b"content-type:"):
            headers: dict[str, str] = {}
            cur_line = line
            while True:
                cur_stripped = cur_line.strip()
                if not cur_stripped:
                    break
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
                cur_line = stream.readline()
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
    },
    {
        "name": "xl_mind_doctor",
        "description": "Run fast self-tests across xl_qubo_bnb.h, xl_lie_so3.h, xl_tans11.h, xl_v04_bucket_xpv4.h, and optional assets.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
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
                "block_size": {"type": "integer", "minimum": 1},
                "max_sweeps": {"type": "integer", "minimum": 0},
                "max_nodes": {"type": "integer", "minimum": 0},
            },
            "oneOf": [
                {"required": ["h", "J"]},
                {"required": ["Q"]},
            ],
            "additionalProperties": False,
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
                "sign_seed_hex": {"type": "string"},
                "decomp": {"type": "boolean"},
                "block_size": {"type": "integer", "minimum": 1},
                "max_sweeps": {"type": "integer", "minimum": 0},
                "max_nodes": {"type": "integer", "minimum": 0},
            },
            "required": ["domain", "payload"],
            "additionalProperties": False,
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
    },
    {
        "name": "xl_mind_lie_rollout",
        "description": "Run a deterministic FP64 Block-SO(3) Lie RevNet rollout with optional inverse backtrack check.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dim": {"type": "integer", "minimum": 1, "maximum": 256},
                "steps": {"type": "integer", "minimum": 0},
                "scale": {"type": "number"},
                "backtrack": {"type": "boolean"},
            },
            "additionalProperties": False,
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
                "sign_seed_hex": {"type": "string"},
            },
            "additionalProperties": False,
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
                "max_nodes": {"type": "integer", "minimum": 0},
                "latent_dim": {"type": "integer", "minimum": 0, "maximum": 64},
                "sign_seed_hex": {"type": "string"},
                "emit_receipt": {"type": "boolean"},
            },
            "additionalProperties": False,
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
    block_size = _require_int(args["block_size"], "block_size", minimum=1) if "block_size" in args else 20
    max_sweeps = _require_int(args["max_sweeps"], "max_sweeps", minimum=0) if "max_sweeps" in args else 6
    max_nodes = _require_int(args["max_nodes"], "max_nodes", minimum=0) if "max_nodes" in args else 50_000_000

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
    if "sign_seed_hex" in args and args["sign_seed_hex"] is not None:
        kwargs["sign_seed_hex"] = _require_str(args["sign_seed_hex"], "sign_seed_hex")
    if "decomp" in args:
        kwargs["decomp"] = _require_bool(args["decomp"], "decomp")
    if "block_size" in args:
        kwargs["block_size"] = _require_int(args["block_size"], "block_size", minimum=1)
    if "max_sweeps" in args:
        kwargs["max_sweeps"] = _require_int(args["max_sweeps"], "max_sweeps", minimum=0)
    if "max_nodes" in args:
        kwargs["max_nodes"] = _require_int(args["max_nodes"], "max_nodes", minimum=0)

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
    steps = _require_int(args["steps"], "steps", minimum=0) if "steps" in args else 100
    scale = _require_number(args["scale"], "scale") if "scale" in args else 0.08
    backtrack = _require_bool(args["backtrack"], "backtrack") if "backtrack" in args else True
    return mind.lie_so3_rollout(dim=dim, steps=steps, scale=scale, backtrack=backtrack)


def _tool_pot_verify(args: dict[str, Any]) -> dict[str, Any]:
    wasm_path_raw = args.get("wasm_path")
    if wasm_path_raw is not None:
        wasm_path = _require_str(wasm_path_raw, "wasm_path")
    else:
        wasm_path = None

    tamper = _require_str(args["tamper"], "tamper") if "tamper" in args else "none"
    if tamper not in _VALID_TAMPERS:
        raise ValueError(f"tamper must be one of {_VALID_TAMPERS}, got {tamper!r}")

    sign_seed_hex: str | None = None
    if "sign_seed_hex" in args and args["sign_seed_hex"] is not None:
        sign_seed_hex = _require_str(args["sign_seed_hex"], "sign_seed_hex")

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
    max_nodes = _require_int(args["max_nodes"], "max_nodes", minimum=0) if "max_nodes" in args else 0
    latent_dim = _require_int(args["latent_dim"], "latent_dim", minimum=0, maximum=64) if "latent_dim" in args else 24
    emit_receipt = _require_bool(args["emit_receipt"], "emit_receipt") if "emit_receipt" in args else False
    sign_seed_hex: str | None = None
    if "sign_seed_hex" in args and args["sign_seed_hex"] is not None:
        sign_seed_hex = _require_str(args["sign_seed_hex"], "sign_seed_hex")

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
}


# ---------------------------------------------------------------------------
# Resource & Prompt builders
# ---------------------------------------------------------------------------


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


def _read_resource(uri: str) -> dict[str, Any]:
    if uri == "xl-mind://info":
        payload = mind.get_info()
    elif uri == "xl-mind://doctor":
        payload = mind.run_doctor()
    elif uri == "xl-mind://headers":
        payload = _list_runtime_headers()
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
    raise KeyError(name)


# ---------------------------------------------------------------------------
# Server dispatcher
# ---------------------------------------------------------------------------


class McpMindServer:
    """Stateless JSON-RPC 2.0 dispatcher implementing MCP `2025-06-18`."""

    def handle_raw(self, raw_bytes: bytes) -> dict[str, Any] | list[dict[str, Any]] | None:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            return _rpc_error(None, ERR_PARSE, f"Invalid UTF-8 payload: {exc}")
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            return _rpc_error(None, ERR_PARSE, f"Parse error: {exc.msg}")
        return self.handle_message(obj)

    def handle_message(self, msg: Any) -> dict[str, Any] | list[dict[str, Any]] | None:
        if isinstance(msg, list):
            if len(msg) == 0:
                return _rpc_error(None, ERR_INVALID_REQUEST, "Empty JSON-RPC batch")
            responses: list[dict[str, Any]] = []
            for item in msg:
                resp = self._handle_single(item)
                if resp is not None:
                    responses.append(resp)
            return responses if responses else None
        return self._handle_single(msg)

    def _handle_single(self, req: Any) -> dict[str, Any] | None:
        if not isinstance(req, dict):
            return _rpc_error(None, ERR_INVALID_REQUEST, "JSON-RPC request must be an object")

        has_id = "id" in req
        msg_id = req.get("id")
        if has_id and msg_id is not None and (
            isinstance(msg_id, bool) or not isinstance(msg_id, (int, float, str))
        ):
            return _rpc_error(None, ERR_INVALID_REQUEST, "Invalid JSON-RPC id type")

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

        if method == "notifications/initialized":
            return None

        if method == "ping":
            return _rpc_result(msg_id, {})

        if method == "tools/list":
            return _rpc_result(msg_id, {"tools": TOOLS})

        if method == "tools/call":
            return self._handle_tool_call(msg_id, params_dict)

        if method == "resources/list":
            return _rpc_result(msg_id, {"resources": RESOURCES})

        if method == "resources/read":
            uri = params_dict.get("uri")
            if not isinstance(uri, str) or not uri:
                return _rpc_error(msg_id, ERR_INVALID_PARAMS, "resources/read requires non-empty string 'uri'")
            try:
                return _rpc_result(msg_id, _read_resource(uri))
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
    """Run an in-process MCP handshake, tools/list, doctor, and NQ=4 QUBO check."""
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
    tool_names = [t["name"] for t in list_resp.get("result", {}).get("tools", [])]
    tools_ok = len(tool_names) == 11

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
    bf_mask, bf_e = mind._brute_ising_energy(h, j_mat)
    qubo_ok = (
        (not qubo_res["isError"])
        and bool(qubo_data.get("certified"))
        and qubo_data.get("best_mask") == bf_mask
        and abs(float(qubo_data.get("best_energy", 0.0)) - bf_e) < 1e-12
    )

    ok = init_ok and notif_ok and tools_ok and doctor_ok and qubo_ok
    return {
        "ok": ok,
        "protocol_version": init_resp.get("result", {}).get("protocolVersion"),
        "server": init_resp.get("result", {}).get("serverInfo"),
        "init_ok": init_ok,
        "notification_suppressed": notif_ok,
        "tool_count": len(tool_names),
        "tools": tool_names,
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

    server = McpMindServer()
    return server.serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
