"""WASM32 binary inspection and toolchain detection helpers."""
from __future__ import annotations

import shutil
from typing import Any


def _read_uleb128(data: bytes, pos: int) -> tuple[int, int]:
    val, shift = 0, 0
    while True:
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def verify_wasm_zero_imports(wasm_bytes: bytes, error_cls: type[Exception] = ValueError) -> dict[str, Any]:
    """Parse a WASM binary and verify magic/version, imports == 0, exports, SIMD128."""
    if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
        raise error_cls("invalid WASM binary: missing \\0asm magic")
    version = int.from_bytes(wasm_bytes[4:8], "little")
    if version != 1:
        raise error_cls(f"unsupported WASM version {version}")
    pos = 8
    imports = 0
    exports: list[str] = []
    has_simd128 = False
    while pos < len(wasm_bytes):
        sec_id = wasm_bytes[pos]
        pos += 1
        sec_size, pos = _read_uleb128(wasm_bytes, pos)
        sec_end = pos + sec_size
        if sec_id == 2:  # import section
            cnt, _ = _read_uleb128(wasm_bytes, pos)
            imports += cnt
        elif sec_id == 7:  # export section
            cnt, ep = _read_uleb128(wasm_bytes, pos)
            for _ in range(cnt):
                nlen, ep = _read_uleb128(wasm_bytes, ep)
                exports.append(wasm_bytes[ep:ep + nlen].decode("utf-8", errors="replace"))
                ep += nlen + 1  # kind byte
                _, ep = _read_uleb128(wasm_bytes, ep)  # index
        elif sec_id == 10:  # code section
            if b"\xfd" in wasm_bytes[pos:sec_end]:
                has_simd128 = True
        pos = sec_end
    return {
        "bytes": len(wasm_bytes),
        "version": version,
        "imports": imports,
        "exports": exports,
        "has_simd128": has_simd128,
    }


def has_wasm_toolchain(clang: str = "clang") -> tuple[bool, str]:
    """Return (available, detail) for freestanding wasm32 -msimd128 linking."""
    clang_path = shutil.which(clang)
    if not clang_path:
        return False, f"{clang} not found on PATH"
    for cand in ("wasm-ld", "wasm-ld-18", "wasm-ld-19", "wasm-ld-17", "wasm-ld-20"):
        ld_path = shutil.which(cand)
        if ld_path:
            return True, f"{clang_path} + {ld_path}"
    return False, "wasm-ld not found on PATH"
