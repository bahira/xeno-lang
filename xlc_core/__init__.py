"""Modular core subsystems extracted from xlc.py (zero-breaking-change re-exports)."""
from __future__ import annotations

from .certs import (
    emit_cert_c,
    emit_cert_wgsl,
    load_and_verify_cert,
    safe_cert_symbol,
    verify_cert_payload,
)
from .superspear import (
    eval_superspear_ast,
    lower_superspear_to_xl,
)
from .wasm import (
    has_wasm_toolchain,
    verify_wasm_zero_imports,
)

__all__ = [
    "emit_cert_c",
    "emit_cert_wgsl",
    "eval_superspear_ast",
    "has_wasm_toolchain",
    "load_and_verify_cert",
    "lower_superspear_to_xl",
    "safe_cert_symbol",
    "verify_cert_payload",
    "verify_wasm_zero_imports",
]
