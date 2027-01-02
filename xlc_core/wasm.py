"""WASM32 binary inspection with real bytecode opcode decoding and toolchain detection."""
from __future__ import annotations

import shutil
from typing import Any


def _read_uleb128(
    data: bytes,
    pos: int,
    end: int | None = None,
    error_cls: type[Exception] = ValueError,
    max_bytes: int = 5,
) -> tuple[int, int]:
    limit = len(data) if end is None else min(end, len(data))
    val, shift = 0, 0
    for i in range(max_bytes):
        if pos >= limit:
            raise error_cls("invalid WASM binary: truncated LEB128 integer")
        b = data[pos]
        pos += 1
        if max_bytes == 5 and i == 4 and (b & 0xF0) != 0:
            raise error_cls("invalid WASM binary: u32 LEB128 overflow")
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
    raise error_cls("invalid WASM binary: LEB128 integer too long")


def _read_sleb128(
    data: bytes,
    pos: int,
    end: int,
    error_cls: type[Exception],
    max_bytes: int = 10,
) -> tuple[int, int]:
    val, shift = 0, 0
    for _ in range(max_bytes):
        if pos >= end:
            raise error_cls("invalid WASM binary: truncated signed LEB128 integer")
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            if b & 0x40:
                val -= 1 << shift
            return val, pos
    raise error_cls("invalid WASM binary: signed LEB128 integer too long")


def _skip_blocktype(data: bytes, pos: int, end: int, error_cls: type[Exception]) -> int:
    if pos >= end:
        raise error_cls("invalid WASM binary: truncated blocktype")
    b = data[pos]
    if b in (0x40, 0x7F, 0x7E, 0x7D, 0x7C, 0x7B, 0x70, 0x6F):
        return pos + 1
    _, pos = _read_sleb128(data, pos, end, error_cls, max_bytes=5)
    return pos


def _scan_body_for_simd128(
    data: bytes,
    pos: int,
    body_end: int,
    error_cls: type[Exception],
) -> bool:
    """Decode one WASM function body and return True iff a real 0xFD SIMD128 opcode occurs."""
    # Skip local declarations
    n_decls, pos = _read_uleb128(data, pos, body_end, error_cls)
    for _ in range(n_decls):
        _, pos = _read_uleb128(data, pos, body_end, error_cls)  # count
        if pos >= body_end:
            raise error_cls("invalid WASM binary: truncated local valtype")
        pos += 1  # valtype

    while pos < body_end:
        op = data[pos]
        pos += 1
        if op == 0xFD:
            # Real SIMD128 prefix opcode!
            return True
        if op in (0x02, 0x03, 0x04):  # block, loop, if
            pos = _skip_blocktype(data, pos, body_end, error_cls)
        elif op in (0x0C, 0x0D, 0x10, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0xD0, 0xD2):
            # br, br_if, call, local/global/table indices, ref.null, ref.func
            _, pos = _read_uleb128(data, pos, body_end, error_cls)
        elif op == 0x0E:  # br_table
            cnt, pos = _read_uleb128(data, pos, body_end, error_cls)
            for _ in range(cnt + 1):
                _, pos = _read_uleb128(data, pos, body_end, error_cls)
        elif op in (0x11, 0x1C):  # call_indirect, select t*
            if op == 0x11:
                _, pos = _read_uleb128(data, pos, body_end, error_cls)
                _, pos = _read_uleb128(data, pos, body_end, error_cls)
            else:
                cnt, pos = _read_uleb128(data, pos, body_end, error_cls)
                pos += cnt
                if pos > body_end:
                    raise error_cls("invalid WASM binary: truncated select types")
        elif op in (0x3F, 0x40):  # memory.size, memory.grow
            if pos >= body_end:
                raise error_cls("invalid WASM binary: truncated memory immediate")
            pos += 1
        elif 0x28 <= op <= 0x3E:  # loads & stores: align + offset
            _, pos = _read_uleb128(data, pos, body_end, error_cls)
            _, pos = _read_uleb128(data, pos, body_end, error_cls)
        elif op == 0x41:  # i32.const
            _, pos = _read_sleb128(data, pos, body_end, error_cls, max_bytes=5)
        elif op == 0x42:  # i64.const
            _, pos = _read_sleb128(data, pos, body_end, error_cls, max_bytes=10)
        elif op == 0x43:  # f32.const
            pos += 4
            if pos > body_end:
                raise error_cls("invalid WASM binary: truncated f32.const")
        elif op == 0x44:  # f64.const
            pos += 8
            if pos > body_end:
                raise error_cls("invalid WASM binary: truncated f64.const")
        elif op == 0xFC:  # misc / bulk-memory / saturating truncation
            sub, pos = _read_uleb128(data, pos, body_end, error_cls)
            if sub in (8, 10, 12, 14):  # memory.init, memory.copy, table.init, table.copy
                _, pos = _read_uleb128(data, pos, body_end, error_cls)
                _, pos = _read_uleb128(data, pos, body_end, error_cls)
            elif sub in (9, 11, 13, 15, 16, 17):  # data.drop, memory.fill, elem.drop, table.{grow,size,fill}
                _, pos = _read_uleb128(data, pos, body_end, error_cls)
        # All other single-byte opcodes (0x00, 0x01, 0x05, 0x0B, 0x0F, 0x1A, 0x1B,
        # 0x45..0xC4, 0xD1) have no immediate operands.
    return False


def verify_wasm_zero_imports(wasm_bytes: bytes, error_cls: type[Exception] = ValueError) -> dict[str, Any]:
    """Parse a WASM binary and verify magic/version, imports == 0, exports, memory limits, start section, and real SIMD128 opcodes."""
    total = len(wasm_bytes)
    if total < 8 or wasm_bytes[:4] != b"\x00asm":
        raise error_cls("invalid WASM binary: missing \\0asm magic")
    version = int.from_bytes(wasm_bytes[4:8], "little")
    if version != 1:
        raise error_cls(f"unsupported WASM version {version}")
    pos = 8
    imports = 0
    exports: list[str] = []
    seen_exports: set[str] = set()
    dup_exports: set[str] = set()
    memory_limits: list[dict[str, int | None]] = []
    has_start_section = False
    has_simd128 = False
    while pos < total:
        sec_id = wasm_bytes[pos]
        pos += 1
        sec_size, pos = _read_uleb128(wasm_bytes, pos, total, error_cls)
        sec_end = pos + sec_size
        if sec_end > total:
            raise error_cls(f"invalid WASM binary: section {sec_id} truncated")
        if sec_id == 2:  # import section
            cnt, _ = _read_uleb128(wasm_bytes, pos, sec_end, error_cls)
            imports += cnt
        elif sec_id == 5:  # memory section
            cnt, mp = _read_uleb128(wasm_bytes, pos, sec_end, error_cls)
            for _ in range(cnt):
                if mp >= sec_end:
                    raise error_cls("invalid WASM binary: truncated memory limits flag")
                flags = wasm_bytes[mp]
                mp += 1
                if flags not in (0x00, 0x01):
                    raise error_cls(f"invalid WASM binary: invalid memory limits flag {flags:#x}")
                min_pages, mp = _read_uleb128(wasm_bytes, mp, sec_end, error_cls)
                max_pages: int | None = None
                if flags == 0x01:
                    max_pages, mp = _read_uleb128(wasm_bytes, mp, sec_end, error_cls)
                memory_limits.append({"min_pages": min_pages, "max_pages": max_pages})
        elif sec_id == 7:  # export section
            cnt, ep = _read_uleb128(wasm_bytes, pos, sec_end, error_cls)
            for _ in range(cnt):
                nlen, ep = _read_uleb128(wasm_bytes, ep, sec_end, error_cls)
                if ep + nlen + 1 > sec_end:
                    raise error_cls("invalid WASM binary: truncated export entry")
                name = wasm_bytes[ep:ep + nlen].decode("utf-8", errors="replace")
                if name in seen_exports:
                    dup_exports.add(name)
                else:
                    seen_exports.add(name)
                exports.append(name)
                ep += nlen + 1  # kind byte
                _, ep = _read_uleb128(wasm_bytes, ep, sec_end, error_cls)  # index
        elif sec_id == 8:  # start section
            has_start_section = True
        elif sec_id == 10:  # code section
            n_bodies, bp = _read_uleb128(wasm_bytes, pos, sec_end, error_cls)
            for _ in range(n_bodies):
                body_sz, bp = _read_uleb128(wasm_bytes, bp, sec_end, error_cls)
                body_end = bp + body_sz
                if body_end > sec_end:
                    raise error_cls("invalid WASM binary: truncated code body")
                if not has_simd128 and _scan_body_for_simd128(wasm_bytes, bp, body_end, error_cls):
                    has_simd128 = True
                bp = body_end
        pos = sec_end
    return {
        "bytes": total,
        "version": version,
        "imports": imports,
        "exports": exports,
        "has_simd128": has_simd128,
        "has_start_section": has_start_section,
        "duplicate_exports": sorted(dup_exports),
        "memory_limits": memory_limits,
    }


def has_wasm_toolchain(clang: str = "clang") -> tuple[bool, str]:
    """Return (available, detail) for freestanding wasm32 -msimd128 linking."""
    clang_path = shutil.which(clang)
    if not clang_path:
        return False, f"{clang} not found on PATH"
    for cand in ("wasm-ld", "wasm-ld-18", "wasm-ld-19", "wasm-ld-17", "wasm-ld-20", "wasm-ld-21", "wasm-ld-22"):
        ld_path = shutil.which(cand)
        if ld_path:
            return True, f"{clang_path} + {ld_path}"
    return False, "wasm-ld not found on PATH"
