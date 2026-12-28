"""XL lexer."""
from __future__ import annotations

from .ast_nodes import PUNCT, Tok, XLError


def lex(src: str) -> list[Tok]:
    toks: list[Tok] = []
    i, line, line_start, n = 0, 1, 0, len(src)
    while i < n:
        c = src[i]
        col = i - line_start + 1
        if c == "\n":
            line += 1
            i += 1
            line_start = i
            continue
        if c in " \t\r":
            i += 1
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            if j < 0:
                raise XLError("unterminated comment", line, col)
            line += src.count("\n", i, j)
            nl = src.rfind("\n", i, j + 2)
            if nl >= 0:
                line_start = nl + 1
            i = j + 2
            continue
        if c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                if src[j] == "\n":
                    raise XLError("unterminated string literal", line, col)
                j += 2 if src[j] == "\\" else 1
            if j >= n:
                raise XLError("unterminated string literal", line, col)
            toks.append(Tok("str", src[i + 1:j], line, col))
            i = j + 1
            continue
        if c.isalpha() or c == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            toks.append(Tok("id", src[i:j], line, col))
            i = j
            continue
        if c.isdigit():
            j = i + 1
            if src.startswith("0x", i) or src.startswith("0X", i):
                j = i + 2
                while j < n and (src[j].isdigit() or src[j].lower() in "abcdef"):
                    j += 1
                if j == i + 2:
                    raise XLError("invalid hex literal", line, col)
            else:
                while j < n and src[j].isdigit():
                    j += 1
                if j < n and src[j] == "." and not src.startswith("..", j):
                    j += 1
                    while j < n and src[j].isdigit():
                        j += 1
                if j < n and src[j] in "eE":
                    k = j + 1
                    if k < n and src[k] in "+-":
                        k += 1
                    if k < n and src[k].isdigit():
                        j = k
                        while j < n and src[j].isdigit():
                            j += 1
            toks.append(Tok("num", src[i:j], line, col))
            i = j
            continue
        for p in PUNCT:
            if src.startswith(p, i):
                toks.append(Tok("punct", p, line, col))
                i += len(p)
                break
        else:
            raise XLError(f"unexpected character {c!r}", line, col)
    toks.append(Tok("eof", "", line, i - line_start + 1))
    return toks
