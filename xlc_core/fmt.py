"""Canonical XL source formatter (idempotent, comment/string safe)."""
from __future__ import annotations

import difflib
from typing import Optional


def _split_lines(text: str) -> list[str]:
    if not text:
        return [""]
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _scan_line_braces(line: str, in_block_comment: bool) -> tuple[int, int, bool, bool]:
    """Return `(leading_closes, net_braces, starts_in_comment, ends_in_comment)`."""
    starts_in_comment = in_block_comment
    i, n = 0, len(line)
    depth_delta = 0
    leading_closes = 0
    seen_code = False
    while i < n:
        if in_block_comment:
            end = line.find("*/", i)
            if end < 0:
                return leading_closes, depth_delta, starts_in_comment, True
            in_block_comment = False
            i = end + 2
            continue
        ch = line[i]
        if ch in " \t":
            i += 1
            continue
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        if ch == "/" and i + 1 < n and line[i + 1] == "*":
            end = line.find("*/", i + 2)
            if end < 0:
                return leading_closes, depth_delta, starts_in_comment, True
            i = end + 2
            continue
        if ch == '"':
            seen_code = True
            i += 1
            while i < n and line[i] != '"':
                i += 2 if line[i] == "\\" else 1
            i += 1
            continue
        if ch == "}":
            if not seen_code:
                leading_closes += 1
            depth_delta -= 1
            i += 1
            continue
        seen_code = True
        if ch == "{":
            depth_delta += 1
        i += 1
    return leading_closes, depth_delta, starts_in_comment, in_block_comment


def format_document(
    text: str,
    *,
    indent_size: int = 4,
    tab_size: Optional[int] = None,
    insert_spaces: bool = True,
) -> str:
    """Clean, idempotent XL indentation formatter preserving comments and strings."""
    if not text:
        return ""
    width = tab_size if tab_size is not None else indent_size
    indent_unit = (" " * max(1, width)) if insert_spaces else "\t"
    raw_lines = _split_lines(text)
    out: list[str] = []
    brace_depth = 0
    in_block = False
    prev_blank = True  # strip leading blank lines

    for raw in raw_lines:
        trimmed_end = raw.rstrip(" \t")
        if not in_block and trimmed_end.strip() == "":
            if not prev_blank:
                out.append("")
                prev_blank = True
            continue
        leading_closes, delta, started_in_comment, in_block = _scan_line_braces(trimmed_end, in_block)
        if started_in_comment:
            out.append(trimmed_end)
            brace_depth = max(0, brace_depth + delta)
            prev_blank = False
            continue
        stripped = trimmed_end.lstrip(" \t")
        eff_depth = max(0, brace_depth - leading_closes)
        out.append(indent_unit * eff_depth + stripped)
        brace_depth = max(0, brace_depth + delta)
        prev_blank = False

    while out and out[-1] == "":
        out.pop()
    return ("\n".join(out) + "\n") if out else ""


def diff_document(original: str, formatted: str, *, path: str = "<stdin>") -> str:
    """Return a unified diff between `original` and `formatted` (empty if identical)."""
    if original == formatted:
        return ""
    return "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            formatted.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )
