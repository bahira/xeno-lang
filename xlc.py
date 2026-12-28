#!/usr/bin/env python3
"""xlc - the XL (Xeno-AI Language) compiler.

XL v1.0: statically shaped tensors and records, C-like syntax, with a small
manual heap (`alloc`/`free`) and immutable `str` values.
Compiles a .xl module to C99 + emits a JSON manifest of @export functions.

Usage:
  xlc module.xl -o module.c --manifest module.json
  xlc --version
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

# Single source of truth for the release; pyproject reads it via attr.
__version__ = "1.8.0"

from xlc_core import (  # noqa: E402
    PROP_SCALAR_CTYPES,
    build_facts_report,
    check_xl_properties,
    emit_cert_c,
    emit_cert_wgsl,
    eval_superspear_ast,
    has_wasm_toolchain as _has_wasm_toolchain,
    load_and_verify_cert,
    lower_superspear_to_xl,
    safe_cert_symbol,
    verify_cert_payload,
    verify_wasm_zero_imports as _verify_wasm_zero_imports,
)


def default_simd_flags() -> list[str]:
    """Return compiler SIMD flags supported by the current host CPU.

    Avoids hardcoding x86 flags on ARM64 or older x86_64 hosts; callers can
    override with `XL_AVX2=1`, `XL_AVX2=0`, or `XL_AVX512=0`.
    """
    env = os.environ.get("XL_AVX2")
    if env == "0":
        return []
    import platform
    if platform.machine().lower() not in ("x86_64", "amd64", "x64"):
        return []
    if env == "1":
        return ["-mavx2", "-mfma"]
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("flags"):
                        toks = set(line.split(":", 1)[1].split())
                        out = []
                        if "avx2" in toks:
                            out.append("-mavx2")
                        if "fma" in toks:
                            out.append("-mfma")
                        if os.environ.get("XL_AVX512") != "0" and "avx512f" in toks:
                            out.append("-mavx512f")
                            for ext in ("avx512dq", "avx512vl", "avx512bw"):
                                if ext in toks:
                                    out.append(f"-m{ext}")
                        return out
        except OSError:
            return []
        return []
    if sys.platform == "darwin":
        import subprocess
        try:
            r = subprocess.run(["sysctl", "-n", "machdep.cpu.leaf7_features"],
                               capture_output=True, text=True, timeout=2)
            toks = set(r.stdout.upper().split())
            return ["-mavx2", "-mfma"] if "AVX2" in toks else []
        except (OSError, subprocess.SubprocessError):
            return []
    if os.name == "nt":
        try:
            import ctypes
            # PF_AVX2_INSTRUCTIONS_AVAILABLE == 40
            if ctypes.windll.kernel32.IsProcessorFeaturePresent(40):
                return ["-mavx2", "-mfma"]
        except (AttributeError, OSError):
            pass
    return []


def default_avx512_flags() -> list[str]:
    """Return SIMD flags including `-mavx512f` when supported by the host CPU."""
    flags = default_simd_flags()
    if "-mavx512f" in flags or os.environ.get("XL_AVX512") == "0":
        return flags
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("flags"):
                        toks = set(line.split(":", 1)[1].split())
                        if "avx512f" in toks:
                            return [*flags, "-mavx512f"]
                        break
        except OSError:
            pass
    return flags


def default_c_flags(*, fast_math: bool = False, openmp: bool = False) -> list[str]:
    """Return recommended C optimization flags for the current host CPU."""
    flags = ["-O3", *default_simd_flags(), "-fno-math-errno", "-fopenmp-simd"]
    if fast_math:
        flags.extend(["-ffast-math", "-fno-finite-math-only"])
    if openmp:
        flags.append("-fopenmp")
    return flags

# --------------------------------------------------------------------------
# Lexer
# --------------------------------------------------------------------------

PUNCT = [
    "..", "->", "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/=", "%=",
    "<<=", ">>=", "&=", "|=", "^=", "<<", ">>",
    "(", ")", "{", "}", "[", "]", ",", ":", ";", "+", "-", "*", "/", "%",
    "=", "<", ">", "!", "?", "@", ".", "&", "|", "^", "~", '"',
]

KEYWORDS = {
    "fn", "let", "for", "in", "if", "else", "while", "return", "break",
    "continue", "const", "true", "false",
}

# The only attributes the compiler understands; anything else is a typo.
ATTRS = {
    "export", "inline", "align", "stream",
    "spear_fast", "parallel_det", "verify_freivalds", "persistent",
    "packed", "warp_reduce", "kulisch", "certified", "pure", "soa",
    "no_alloc", "no_io", "prop",
}
PACKED_FORMATS = {"raw", "xbt1", "tcq8", "b243", "int4", "fitq2", "exl3"}

# Names XL would emit verbatim into C, so they cannot be identifiers.
C_KEYWORDS = {
    "auto", "bool", "break", "case", "char", "continue", "default", "do",
    "double", "else", "enum", "extern", "false", "float", "for", "goto", "if",
    "inline", "int", "long", "register", "restrict", "return", "short", "signed",
    "sizeof", "static", "struct", "switch", "true", "typedef", "union",
    "unsigned", "void", "volatile", "while",
}

BASE_TYPES = {
    "f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64",
    "usize", "bool", "void", "str",
    "view1d_f32", "view2d_f32", "view1d_f64", "view2d_f64",
}

CTYPE = {
    "f32": "float", "f64": "double",
    "i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t",
    "u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t", "u64": "uint64_t",
    "usize": "size_t", "bool": "bool", "void": "void", "str": "xl_str",
    "view1d_f32": "xl_view1d_f32", "view2d_f32": "xl_view2d_f32",
    "view1d_f64": "xl_view1d_f64", "view2d_f64": "xl_view2d_f64",
}


@dataclass
class Tok:
    kind: str          # id | num | str | punct | eof
    val: str
    line: int
    col: int


class XLError(Exception):
    def __init__(self, msg: str, line: Optional[int] = None, col: Optional[int] = None,
                 file: Optional[str] = None):
        super().__init__(msg)
        self.msg = msg
        self.line = line
        self.col = col
        self.file = file  # set for multi-file (module) compiles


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
            # a string literal: escapes are kept raw and decoded by the parser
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


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------

@dataclass
class TypeRef:
    base: str
    dims: list[Any] = field(default_factory=list)
    ptr: bool = False


@dataclass
class Type:
    base: str
    dims: tuple[int, ...] = ()
    ptr: bool = False

    @property
    def is_array(self) -> bool:
        return bool(self.dims)

    @property
    def flat(self) -> int:
        p = 1
        for d in self.dims:
            p *= d
        return p

    def __str__(self) -> str:
        return ("&" if self.ptr else "") + self.base + "".join(f"[{d}]" for d in self.dims)


class Node:
    ty: Optional[Type] = None
    line: int = 0
    col: int = 0
    file: Optional[str] = None  # set when compiling from a file (modules)


@dataclass
class Num(Node):
    raw: str


@dataclass
class BoolLit(Node):
    value: bool


@dataclass
class StrLit(Node):
    value: str  # the decoded bytes, without quotes


@dataclass
class Ident(Node):
    name: str


@dataclass
class Cast(Node):
    type: TypeRef
    expr: Node


@dataclass
class Un(Node):
    op: str
    expr: Node


@dataclass
class Bin(Node):
    op: str
    left: Node
    right: Node


@dataclass
class Ternary(Node):
    cond: Node
    a: Node
    b: Node


@dataclass
class Call(Node):
    name: str
    args: list[Node]


@dataclass
class Index(Node):
    base: Node
    indices: list[Node]


@dataclass
class Slice(Node):
    """`x[a..b]`: a contiguous view of an array, `&T[b-a]` (a is a constant)."""
    base: Node
    lo: Node
    hi: Node
    lo_v: Optional[int] = None  # resolved by the checker
    hi_v: Optional[int] = None


@dataclass
class Field(Node):
    base: Node
    name: str


@dataclass
class AddrOf(Node):
    expr: Node


@dataclass
class ArrayLit(Node):
    elems: list[Node]


@dataclass
class Let(Node):
    name: str
    type_ref: Optional[TypeRef]
    expr: Optional[Node]


@dataclass
class Assign(Node):
    target: Node
    op: str
    expr: Node


@dataclass
class For(Node):
    var: str
    start: Node
    end: Node
    body: "Block"


@dataclass
class While(Node):
    cond: Node
    body: "Block"


@dataclass
class If(Node):
    cond: Node
    then: "Block"
    otherwise: Optional["Block | If"]


@dataclass
class Return(Node):
    expr: Optional[Node]


@dataclass
class Break(Node):
    pass


@dataclass
class Continue(Node):
    pass


@dataclass
class ExprStmt(Node):
    expr: Node


@dataclass
class Block(Node):
    stmts: list[Node]


@dataclass
class Import(Node):
    """`import name`: load `name.xl` from the importing file's directory."""
    name: str


@dataclass
class ConstDecl:
    name: str
    type_ref: TypeRef
    expr: Node


@dataclass
class StructDecl:
    name: str
    fields: list[tuple[str, TypeRef]]
    attrs: dict[str, Any] = field(default_factory=dict)
    align: int = 0  # resolved @align(n), 0 when absent
    packed: bool = False  # resolved @packed([fmt])
    pack_fmt: str = ""    # "raw" | "xbt1" | "tcq8" | "b243" | "int4"
    soa: bool = False     # resolved @soa([align])
    soa_align: int = 0    # resolved alignment for @soa columns
    soa_rows: int = 0     # common row length across all @soa columns


@dataclass
class Param:
    name: str
    type_ref: TypeRef


@dataclass
class Fn:
    name: str
    attrs: dict[str, Any]
    params: list[Param]
    ret: Optional[TypeRef]
    body: Block
    extern: bool = False
    # compile-time shape parameters declared as `fn f<S: usize>(...)`
    generics: list[str] = field(default_factory=list)


@dataclass
class Program:
    decls: list[Any]


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------

class Parser:
    def __init__(self, toks: list[Tok], file: Optional[str] = None):
        self.t = toks
        self.i = 0
        self.file = file

    def peek(self, k: int = 0) -> Tok:
        return self.t[self.i + k]

    def at(self, val: str) -> bool:
        tok = self.peek()
        return tok.val == val and tok.kind in ("punct", "id")

    def at_id(self, val: Optional[str] = None) -> bool:
        tok = self.peek()
        return tok.kind == "id" and (val is None or tok.val == val)

    def eat(self, val: str) -> bool:
        if self.at(val):
            self.i += 1
            return True
        return False

    def expect(self, val: str) -> Tok:
        if not self.at(val):
            tok = self.peek()
            raise XLError(f"expected {val!r}, got {tok.val!r}", tok.line, tok.col)
        tok = self.peek()
        self.i += 1
        return tok

    def expect_id(self) -> str:
        tok = self.peek()
        if tok.kind != "id":
            raise XLError(f"expected identifier, got {tok.val!r}", tok.line, tok.col)
        if tok.val in C_KEYWORDS and tok.val not in BASE_TYPES:
            raise XLError(f"{tok.val!r} is a C keyword", tok.line, tok.col)
        self.i += 1
        return tok.val

    def parse(self) -> Program:
        decls = []
        while self.peek().kind != "eof":
            if self.at("@"):
                # attributes may precede a struct or a function declaration
                attrs = self.parse_attrs()
                if self.at("struct"):
                    decls.append(self.parse_struct(attrs))
                else:
                    decls.append(self.parse_fn(attrs))
            elif self.at("import"):
                decls.append(self.parse_import())
            elif self.at("const"):
                decls.append(self.parse_const())
            elif self.at("extern"):
                decls.append(self.parse_extern())
            elif self.at("struct"):
                decls.append(self.parse_struct())
            else:
                decls.append(self.parse_fn())
        return Program(decls)

    def parse_import(self) -> Import:
        """`import name`: the file is `name.xl` next to the importing file."""
        tok = self.expect("import")
        d = Import(self.expect_id())
        d.line, d.col, d.file = tok.line, tok.col, self.file
        return d

    def parse_extern(self) -> Fn:
        """`extern fn name(params) -> ret`: a C function declared elsewhere."""
        self.expect("extern")
        self.expect("fn")
        name = self.expect_id()
        self.expect("(")
        params: list[Param] = []
        while not self.at(")"):
            pname = self.expect_id()
            self.expect(":")
            params.append(Param(pname, self.parse_type()))
            if not self.eat(","):
                break
        self.expect(")")
        ret = None
        if self.eat("->"):
            ret = self.parse_type()
        return Fn(name, {}, params, ret, Block([]), extern=True)

    def parse_const(self) -> ConstDecl:
        tok = self.peek()
        self.expect("const")
        name = self.expect_id()
        self.expect(":")
        tr = self.parse_type()
        self.expect("=")
        expr = self.parse_expr()
        d = ConstDecl(name, tr, expr)
        d.line, d.col, d.file = tok.line, tok.col, self.file
        return d

    def parse_struct(self, attrs: Optional[dict[str, Any]] = None) -> StructDecl:
        """`struct Name { field: type ... }`: a fixed-size record type."""
        tok = self.expect("struct")
        name = self.expect_id()
        self.expect("{")
        fields: list[tuple[str, TypeRef]] = []
        while not self.at("}"):
            fname = self.expect_id()
            self.expect(":")
            fields.append((fname, self.parse_type()))
            if not self.eat(","):
                self.eat(";")
        self.expect("}")
        d = StructDecl(name, fields, attrs or {})
        d.line, d.col, d.file = tok.line, tok.col, self.file
        return d

    def parse_attrs(self) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        while self.at("@"):
            self.expect("@")
            line = self.peek().line
            name = self.expect_id()
            if name not in ATTRS:
                raise XLError(f"unknown attribute @{name}", line, 1)
            args: list[Any] = []
            if self.eat("("):
                while not self.at(")"):
                    args.append(self.parse_expr())
                    if not self.eat(","):
                        break
                self.expect(")")
            attrs[name] = args
        return attrs

    def parse_fn(self, attrs: Optional[dict[str, Any]] = None) -> Fn:
        tok = self.peek()
        attrs = self.parse_attrs() if attrs is None else attrs
        if "align" in attrs:
            raise XLError("@align applies to struct declarations, not functions", tok.line, tok.col)
        if attrs.get("stream"):
            raise XLError("@stream takes no arguments", tok.line, tok.col)
        if attrs.get("spear_fast"):
            raise XLError("@spear_fast takes no arguments", tok.line, tok.col)
        if "parallel_det" in attrs and len(attrs["parallel_det"]) > 1:
            raise XLError("@parallel_det takes at most 1 integer argument (shards)", tok.line, tok.col)
        if "verify_freivalds" in attrs and len(attrs["verify_freivalds"]) not in (0, 3):
            raise XLError("@verify_freivalds takes 0 args (2D tensors) or 3 args (M, K, N)", tok.line, tok.col)
        if "persistent" in attrs and len(attrs["persistent"]) > 1:
            raise XLError("@persistent takes at most 1 numeric argument (deadline_s)", tok.line, tok.col)
        if "packed" in attrs and len(attrs["packed"]) > 1:
            raise XLError("@packed takes at most 1 string format argument", tok.line, tok.col)
        if "warp_reduce" in attrs and len(attrs["warp_reduce"]) > 1:
            raise XLError("@warp_reduce takes at most 1 integer argument (16 or 32)", tok.line, tok.col)
        if attrs.get("kulisch"):
            raise XLError("@kulisch takes no arguments", tok.line, tok.col)
        if "certified" in attrs and len(attrs["certified"]) > 1:
            raise XLError("@certified takes at most 1 string cert-name argument", tok.line, tok.col)
        if "soa" in attrs:
            raise XLError("@soa applies to struct declarations, not functions", tok.line, tok.col)
        if attrs.get("pure"):
            raise XLError("@pure takes no arguments", tok.line, tok.col)
        if attrs.get("no_alloc"):
            raise XLError("@no_alloc takes no arguments", tok.line, tok.col)
        if attrs.get("no_io"):
            raise XLError("@no_io takes no arguments", tok.line, tok.col)
        if attrs.get("prop"):
            raise XLError("@prop takes no arguments", tok.line, tok.col)
        self.expect("fn")
        name = self.expect_id()
        generics = self.parse_generics()
        self.expect("(")
        params: list[Param] = []
        while not self.at(")"):
            pname = self.expect_id()
            self.expect(":")
            params.append(Param(pname, self.parse_type()))
            if not self.eat(","):
                break
        self.expect(")")
        ret = None
        if self.eat("->"):
            ret = self.parse_type()
        body = self.parse_block()
        fn = Fn(name, attrs, params, ret, body, generics=generics)
        fn.line, fn.col, fn.file = tok.line, tok.col, self.file
        return fn

    def parse_generics(self) -> list[str]:
        """`<S: usize, T: usize>`: compile-time shape parameters.

        Only `usize` is a valid bound: these are dimensions, not type
        parameters (XL has no type classes or runtime generics)."""
        generics: list[str] = []
        if not self.at("<"):
            return generics
        self.expect("<")
        while not self.at(">"):
            gname = self.expect_id()
            self.expect(":")
            bound = self.parse_type()
            if bound.base != "usize" or bound.dims or bound.ptr:
                raise XLError(
                    f"generic parameter {gname!r} must be bounded by usize",
                    self.peek().line, self.peek().col)
            if gname in generics:
                raise XLError(f"duplicate generic parameter {gname!r}",
                              self.peek().line, self.peek().col)
            generics.append(gname)
            if not self.eat(","):
                break
        self.expect(">")
        return generics

    def parse_type(self) -> TypeRef:
        ptr = self.eat("&")
        base = self.expect_id()
        if base in ("view1d", "view2d") and self.eat("<"):
            elem_tok = self.peek()
            elem = self.expect_id()
            self.expect(">")
            if elem not in ("f32", "f64"):
                raise XLError(
                    f"{base}<{elem}>: unsupported view element type (expected f32 or f64)",
                    elem_tok.line, elem_tok.col)
            base = f"{base}_{elem}"
        dims = []
        while self.at("["):
            self.expect("[")
            dims.append(self.parse_expr())
            self.expect("]")
        return TypeRef(base, dims, ptr)

    def parse_block(self) -> Block:
        self.expect("{")
        stmts = []
        while not self.at("}"):
            if self.eat(";"):
                continue
            stmts.append(self.parse_stmt())
        self.expect("}")
        return Block(stmts)

    def parse_stmt(self) -> Node:
        tok = self.peek()
        node = self._parse_stmt()
        if not getattr(node, "line", 0):
            node.line, node.col = tok.line, tok.col
        node.file = self.file
        return node

    def _parse_stmt(self) -> Node:
        tok = self.peek()
        if self.at("let"):
            self.expect("let")
            name = self.expect_id()
            tr = None
            if self.eat(":"):
                tr = self.parse_type()
            expr = None
            if self.eat("="):
                expr = self.parse_expr()
            return Let(name, tr, expr)
        if self.at("for"):
            self.expect("for")
            var = self.expect_id()
            self.expect("in")
            start = self.parse_expr()
            self.expect("..")
            end = self.parse_expr()
            return For(var, start, end, self.parse_block())
        if self.at("while"):
            self.expect("while")
            cond = self.parse_expr()
            return While(cond, self.parse_block())
        if self.at("if"):
            return self.parse_if()
        if self.at("return"):
            tok = self.expect("return")
            expr = None
            # a newline ends the statement: `return` alone must not swallow the
            # next line's expression
            if not self.at("}") and self.peek().line == tok.line:
                expr = self.parse_expr()
            return Return(expr)
        if self.at("break"):
            self.expect("break")
            return Break()
        if self.at("continue"):
            self.expect("continue")
            return Continue()
        expr = self.parse_expr()
        if self.peek().kind == "punct" and self.peek().val in (
                "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="):
            op = self.peek().val
            self.i += 1
            return Assign(expr, op, self.parse_expr())
        return ExprStmt(expr)

    def parse_if(self) -> If:
        self.expect("if")
        cond = self.parse_expr()
        then = self.parse_block()
        otherwise = None
        if self.eat("else"):
            otherwise = self.parse_if() if self.at("if") else self.parse_block()
        return If(cond, then, otherwise)

    # precedence climbing
    def parse_expr(self) -> Node:
        return self.parse_ternary()

    def parse_ternary(self) -> Node:
        cond = self.parse_or()
        if self.eat("?"):
            a = self.parse_expr()
            self.expect(":")
            b = self.parse_ternary()
            return Ternary(cond, a, b)
        return cond

    def _binary(self, sub, ops) -> Node:
        left = sub()
        while self.peek().kind == "punct" and self.peek().val in ops:
            op = self.peek().val
            self.i += 1
            left = Bin(op, left, sub())
        return left

    def parse_or(self) -> Node:
        return self._binary(self.parse_and, ("||",))

    def parse_and(self) -> Node:
        return self._binary(self.parse_bitor, ("&&",))

    def parse_bitor(self) -> Node:
        return self._binary(self.parse_bitxor, ("|",))

    def parse_bitxor(self) -> Node:
        return self._binary(self.parse_bitand, ("^",))

    def parse_bitand(self) -> Node:
        return self._binary(self.parse_eq, ("&",))

    def parse_eq(self) -> Node:
        return self._binary(self.parse_cmp, ("==", "!="))

    def parse_cmp(self) -> Node:
        return self._binary(self.parse_shift, ("<", "<=", ">", ">="))

    def parse_shift(self) -> Node:
        return self._binary(self.parse_add, ("<<", ">>"))

    def parse_add(self) -> Node:
        return self._binary(self.parse_mul, ("+", "-"))

    def parse_mul(self) -> Node:
        return self._binary(self.parse_unary, ("*", "/", "%"))

    def parse_unary(self) -> Node:
        if self.peek().kind == "punct" and self.peek().val in ("-", "+", "!", "~", "&"):
            op = self.peek().val
            self.i += 1
            if op == "&":
                return AddrOf(self.parse_unary())
            return Un(op, self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self) -> Node:
        e = self.parse_primary()
        while True:
            if self.eat("("):
                args = []
                while not self.at(")"):
                    args.append(self.parse_expr())
                    if not self.eat(","):
                        break
                self.expect(")")
                if not isinstance(e, Ident):
                    raise XLError("call target must be a name", self.peek().line, self.peek().col)
                e = Call(e.name, args)
            elif self.eat("["):
                first = self.parse_expr()
                if self.eat(".."):
                    hi = self.parse_expr()
                    self.expect("]")
                    e = Slice(e, first, hi)
                    continue
                idx = [first]
                while self.eat(","):
                    idx.append(self.parse_expr())
                self.expect("]")
                e = Index(e, idx)
            elif self.eat("."):
                e = Field(e, self.expect_id())
            else:
                return e

    def parse_primary(self) -> Node:
        tok = self.peek()
        node = self._parse_primary()
        if not getattr(node, "line", 0):
            node.line, node.col = tok.line, tok.col
        node.file = self.file
        return node

    def _parse_primary(self) -> Node:
        tok = self.peek()
        if tok.kind == "num":
            self.i += 1
            return Num(tok.val)
        if tok.kind == "str":
            self.i += 1
            return StrLit(unescape(tok.val, tok.line, tok.col))
        if tok.kind == "id":
            if tok.val in ("true", "false"):
                self.i += 1
                return BoolLit(tok.val == "true")
            if tok.val in BASE_TYPES and self.peek(1).val == "(":
                self.i += 1
                self.expect("(")
                e = self.parse_expr()
                self.expect(")")
                return Cast(TypeRef(tok.val), e)
            self.i += 1
            return Ident(tok.val)
        if tok.val == "(":
            self.i += 1
            e = self.parse_expr()
            self.expect(")")
            return e
        if tok.val == "[":
            self.i += 1
            elems = []
            while not self.at("]"):
                elems.append(self.parse_expr())
                if not self.eat(","):
                    break
            self.expect("]")
            return ArrayLit(elems)
        raise XLError(f"unexpected token {tok.val!r}", tok.line, tok.col)


# --------------------------------------------------------------------------
# Shape / type checker
# --------------------------------------------------------------------------

MATH1 = {
    "sqrt", "rsqrt", "exp", "exp2", "log", "log2", "tanh", "erf", "sin", "cos",
    "tan", "atan", "floor", "ceil", "round", "fabs", "sigmoid",
    "trunc", "sinh", "cosh", "asin", "acos", "expm1", "log1p", "erfc", "abs",
}
MATH2 = {"pow", "fmin", "fmax", "atan2", "copysign"}
MATH3 = {"fma", "clamp"}
SPEAR1 = {"softplus", "mish", "normcdf", "huber", "smoothstep", "smootherstep", "lorentz"}
SPEAR2 = {"swiglu"}
FAST1 = {
    "exp_fast", "tanh_fast", "silu_fast", "gelu_fast", "sigmoid_fast",
    "log_fast", "erf_fast", "softplus_fast", "mish_fast", "normcdf_fast",
    "spear_fast_silu", "spear_fast_gelu", "spear_fast_sigmoid",
    "spear_fast_tanh", "spear_fast_softplus", "spear_fast_mish", "spear_fast_normcdf",
}
FAST2 = {"swiglu_fast", "spear_fast_swiglu"}
STR_FNS = {"str_len", "str_eq", "str_cmp", "str_concat", "str_free"}
HEAP_FNS = {"alloc", "free"}
ALLOC_FNS = HEAP_FNS | {"str_concat", "str_free"}
IO_FNS = {"print", "newline"}
PACKED_FNS = {
    "b243_pack5", "b243_unpack", "int4_pack2", "int4_lo", "int4_hi",
    "bf16_to_f32", "f32_to_bf16", "dp4a_s8", "dp4a_u8s8", "fitq2_hash_u32",
}
VIEW_FNS = {
    "view1d_make", "view1d_slice", "view1d_get", "view1d_set",
    "view2d_make", "view2d_transpose", "view2d_subview", "view2d_get", "view2d_set",
}
WARP_FNS = {"warp_reduce_sum_f32", "warp_reduce_max_f32", "warp_reduce_sum_f64"}
# Names a user function cannot take: they would collide with runtime symbols.
RESERVED_FNS = (
    MATH1 | MATH2 | MATH3 | SPEAR1 | SPEAR2 | FAST1 | FAST2 | STR_FNS | HEAP_FNS
    | PACKED_FNS | VIEW_FNS | WARP_FNS
    | {
        "min", "max", "select", "bits_f32", "from_bits_f32", "lcg_next", "popcount",
        "ternlog_u32", "cert_eval", "print", "newline",
    }
)


def is_str(t: Type) -> bool:
    return not t.ptr and not t.dims and t.base == "str"


def is_heap_ptr(t: Type) -> bool:
    """The type `alloc` returns: a pointer to elements, not to an array."""
    return t.ptr and t.base == "u8" and not t.dims


def is_float(t: Type) -> bool:
    return not t.ptr and t.base in ("f32", "f64")


def is_int(t: Type) -> bool:
    return not t.ptr and t.base in ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "usize")


def is_num(t: Type) -> bool:
    return is_float(t) or is_int(t)


def num_is_float(raw: str) -> bool:
    """A numeric literal is a float only if it is decimal with a dot or exponent.

    Hex/binary/octal literals can contain 'e' (0x1e, 0xFE): they are integers."""
    r = raw.lower()
    if r.startswith(("0x", "0b", "0o")):
        return False
    return "." in r or "e" in r


ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"'}


def unescape(raw: str, line: int, col: int) -> str:
    out, i = [], 0
    while i < len(raw):
        c = raw[i]
        if c == "\\":
            if i + 1 >= len(raw) or raw[i + 1] not in ESCAPES:
                raise XLError(f"unknown escape \\{raw[i + 1:i + 2]}", line, col)
            out.append(ESCAPES[raw[i + 1]])
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def c_string(s: str) -> str:
    """Emit a byte string as a C literal, escaping what C would reinterpret."""
    out = ['"']
    for b in s.encode("utf-8"):
        c = chr(b)
        if c in ('"', "\\"):
            out.append("\\" + c)
        elif 32 <= b < 127:
            out.append(c)
        else:
            out.append(f"\\{b:03o}")
    out.append('"')
    return "".join(out)


def cval(v: Any) -> str:
    """Emit a constant value as a C literal."""
    if isinstance(v, bool):
        return "true" if v else "false"
    return repr(v)


def lvalue_key(e: Node) -> Any:
    """A hashable key when `e` names a memory location, else None.

    Two expressions with the same key definitely refer to the same object."""
    if isinstance(e, Ident):
        return ("id", e.name)
    if isinstance(e, Index):
        k = lvalue_key(e.base)
        ks = [lvalue_key(i) for i in e.indices]
        if k is None or any(x is None for x in ks):
            return None
        return ("ix", k, tuple(ks))
    if isinstance(e, Field):
        k = lvalue_key(e.base)
        if k is None:
            return None
        return ("field", k, e.name)
    if isinstance(e, Slice):
        k = lvalue_key(e.base)
        if k is None:
            return None
        # conservative: two slices of the same base count as the same location
        return ("slice", k, e.lo_v, e.hi_v)
    return None


def slice_span(e: Node, prov: dict[str, Any]) -> Any:
    """(root name, lo, hi) when `e` covers a contiguous range of an array.

    Two spans with the same root overlap iff their ranges do: this keeps
    `f(x[0..64], x[64..128])` legal while `f(x, x[0..64])` stays an error.
    `prov` maps a name bound to a view to the span of the array it views, so
    `let v = x[0..64]` does not hide that `v` and `x` alias."""
    if isinstance(e, Ident) and e.ty is not None and e.ty.is_array:
        p = prov.get(e.name)
        if p is not None:
            return p
        return (e.name, 0, e.ty.dims[0])
    if isinstance(e, Slice):
        s = slice_span(e.base, prov)
        if s is None or e.lo_v is None or e.hi_v is None:
            return None
        return (s[0], s[1] + e.lo_v, s[1] + e.hi_v)
    return None


class Checker:
    def __init__(self, prog: Program):
        self.prog = prog
        self.consts: dict[str, Any] = {}
        self.const_exprs: dict[str, ConstDecl] = {}
        self.const_types: dict[str, Type] = {}
        self.structs: dict[str, dict[str, Type]] = {}
        self.fns: dict[str, tuple[list[tuple[str, Type]], Type]] = {}
        # generic (shape-parameterized) functions and the active bindings
        self.gfns: dict[str, Fn] = {}
        self.genv: dict[str, int] = {}
        # (name, (S, ...)) -> concrete signature, in discovery order
        self.instances: dict[tuple[str, tuple[int, ...]], tuple[list[tuple[str, Type]], Type]] = {}
        self.inst_sig: dict[tuple[str, tuple[int, ...]], tuple[list[tuple[str, Type]], Type]] = {}
        self.instantiating: list[tuple[str, tuple[int, ...]]] = []
        self.checked_instances: set[tuple[str, tuple[int, ...]]] = set()
        self.externs: set[str] = set()
        self.fn_effects: dict[str, dict[str, Any]] = {}
        self.current_ret = Type("void")
        self.loop_depth = 0
        self.loop_vars: list[str] = []
        self.dead: list[set[str]] = []
        # array name -> (root, lo, hi) when it is bound to a view of another
        # array: provenance for the restrict alias check
        self.prov: dict[str, Any] = {}
        self.cur_decl: Any = None
        # first declaration of each global name -> file, for duplicate errors
        self.origin: dict[str, Optional[str]] = {}
        self.used_certs: set[str] = set()
        self.fn_cert_names: dict[str, Optional[str]] = {}

    def dup(self, what: str, name: str, d: Any) -> XLError:
        """A duplicate-definition error, naming the other file when there is one."""
        other, here = self.origin.get(name), getattr(d, "file", None)
        where = ""
        if other and here and other != here:
            where = f" (also defined in {os.path.basename(other)})"
        return XLError(f"duplicate {what} {name!r}{where}",
                       getattr(d, "line", 0) or None, getattr(d, "col", 0) or None,
                       getattr(d, "file", None))

    def const_value(self, name: str, stack: tuple[str, ...] = ()) -> Any:
        """Resolve a constant on demand, so constants may be declared in any order."""
        if name in self.consts:
            return self.consts[name]
        if name in stack:
            raise XLError(f"cyclic constant {name!r}")
        v = self.eval_const(self.const_exprs[name].expr, stack + (name,))
        self.consts[name] = v
        return v

    def eval_const(self, e: Node, stack: tuple[str, ...] = ()) -> Any:
        if isinstance(e, Num):
            return float(e.raw) if num_is_float(e.raw) else int(e.raw, 0)
        if isinstance(e, BoolLit):
            return e.value
        if isinstance(e, Ident):
            if e.name in self.genv:
                return self.genv[e.name]
            if e.name in self.const_exprs:
                return self.const_value(e.name, stack)
            raise XLError(f"unknown constant {e.name!r}")
        if isinstance(e, Un):
            v = self.eval_const(e.expr, stack)
            return {"-": lambda x: -x, "~": lambda x: ~x, "!": lambda x: not x}[e.op](v)
        if isinstance(e, Bin):
            a, b = self.eval_const(e.left, stack), self.eval_const(e.right, stack)
            if e.op in ("/", "%") and b == 0:
                raise XLError("division by zero in a constant expression")
            ops = {
                "+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
                "/": lambda: a // b, "%": lambda: a % b,
                "<<": lambda: a << b, ">>": lambda: a >> b,
                "&": lambda: a & b, "|": lambda: a | b, "^": lambda: a ^ b,
            }
            if e.op not in ops:
                raise XLError(f"operator {e.op!r} is not supported in a constant expression")
            try:
                return ops[e.op]()
            except TypeError:
                raise XLError(f"operator {e.op!r} does not apply to these constant operands") from None
        if isinstance(e, Cast):
            return self.eval_const(e.expr, stack)
        raise XLError("constant expression required")

    def resolve(self, tr: TypeRef) -> Type:
        if tr.base in self.genv:
            raise XLError(f"shape parameter {tr.base!r} cannot be used as a type")
        if tr.base not in BASE_TYPES and tr.base not in self.structs:
            raise XLError(f"unknown type {tr.base!r}")
        dims = []
        for d in tr.dims:
            if isinstance(d, Ident) and d.name not in self.const_exprs and d.name not in self.genv:
                raise XLError(
                    f"unknown shape parameter or constant {d.name!r}"
                    f" (declare it as <{d.name}: usize> on the function)")
            v = self.eval_const(d)
            if not isinstance(v, int) or isinstance(v, bool):
                raise XLError(f"array dimension must be an integer, got {v!r}")
            if v <= 0:
                raise XLError(f"array dimension must be positive, got {v}")
            dims.append(v)
        return Type(tr.base, tuple(dims), tr.ptr)

    def check(self) -> None:
        try:
            self._check()
        except XLError as ex:
            d = getattr(self, "cur_decl", None)
            if ex.file is None and d is not None:
                ex.file = getattr(d, "file", None)
            if ex.line is None and d is not None and getattr(d, "line", 0):
                raise XLError(ex.msg, d.line, d.col, ex.file) from None
            raise

    def _check(self) -> None:
        for d in self.prog.decls:
            self.cur_decl = d
            if isinstance(d, ConstDecl):
                if d.name in self.const_exprs:
                    raise self.dup("constant", d.name, d)
                self.const_exprs[d.name] = d
                self.origin.setdefault(d.name, getattr(d, "file", None))
        for name in list(self.const_exprs):
            self.const_value(name)
        for d in self.prog.decls:
            if isinstance(d, ConstDecl):
                self.const_types[d.name] = self.resolve(d.type_ref)
        # struct types: a field may only name an earlier struct, which also
        # rules out recursive and self-referential records
        seen_structs: set[str] = set()
        for d in self.prog.decls:
            if isinstance(d, StructDecl):
                if d.name in BASE_TYPES:
                    raise XLError(f"struct name {d.name!r} collides with a builtin type",
                                  d.line, d.col)
                if d.name in seen_structs:
                    raise self.dup("struct", d.name, d)
                seen_structs.add(d.name)
                self.origin.setdefault(d.name, getattr(d, "file", None))
        for d in self.prog.decls:
            if isinstance(d, StructDecl):
                self.cur_decl = d
                if "align" in d.attrs:
                    args = d.attrs["align"]
                    if len(args) != 1:
                        raise XLError("@align needs exactly one argument", d.line, d.col)
                    v = self.eval_const(args[0])
                    if (not isinstance(v, int) or isinstance(v, bool) or v <= 0
                            or v & (v - 1)):
                        raise XLError(
                            f"@align needs a positive power of two, got {v!r}", d.line, d.col)
                    d.align = v
                if "packed" in d.attrs:
                    if "align" in d.attrs:
                        raise XLError(
                            f"struct {d.name}: cannot combine @packed and @align", d.line, d.col)
                    args = d.attrs["packed"]
                    if len(args) > 1:
                        raise XLError("@packed takes at most 1 string format argument", d.line, d.col)
                    fmt = "raw"
                    if len(args) == 1:
                        if not isinstance(args[0], StrLit):
                            raise XLError("@packed format must be a string literal", d.line, d.col)
                        fmt = args[0].value
                        if fmt not in PACKED_FORMATS:
                            raise XLError(
                                f"@packed: unknown format {fmt!r} (expected one of {sorted(PACKED_FORMATS)})",
                                d.line, d.col)
                    d.packed = True
                    d.pack_fmt = fmt
                if "warp_reduce" in d.attrs:
                    raise XLError("@warp_reduce applies to functions, not structs", d.line, d.col)
                if "kulisch" in d.attrs:
                    raise XLError("@kulisch applies to functions, not structs", d.line, d.col)
                if "certified" in d.attrs:
                    raise XLError("@certified applies to functions, not structs", d.line, d.col)
                if "pure" in d.attrs:
                    raise XLError("@pure applies to functions, not structs", d.line, d.col)
                if "no_alloc" in d.attrs:
                    raise XLError("@no_alloc applies to functions, not structs", d.line, d.col)
                if "no_io" in d.attrs:
                    raise XLError("@no_io applies to functions, not structs", d.line, d.col)
                if "prop" in d.attrs:
                    raise XLError("@prop applies to functions, not structs", d.line, d.col)
                if "soa" in d.attrs:
                    if "packed" in d.attrs:
                        raise XLError(
                            f"struct {d.name}: cannot combine @packed and @soa", d.line, d.col)
                    if "align" in d.attrs:
                        raise XLError(
                            f"struct {d.name}: cannot combine @align and @soa", d.line, d.col)
                    sargs = d.attrs["soa"]
                    if len(sargs) > 1:
                        raise XLError("@soa takes at most 1 alignment argument", d.line, d.col)
                    soa_align = 64
                    if len(sargs) == 1:
                        v = self.eval_const(sargs[0])
                        if (not isinstance(v, int) or isinstance(v, bool) or v <= 0
                                or v & (v - 1)):
                            raise XLError(
                                f"@soa alignment must be a positive power of two, got {v!r}",
                                d.line, d.col)
                        soa_align = v
                    d.soa = True
                    d.soa_align = soa_align
                    d.align = soa_align
                fields: dict[str, Type] = {}
                for fname, ftr in d.fields:
                    if fname in fields:
                        raise XLError(f"{d.name}: duplicate field {fname!r}")
                    ft = self.resolve(ftr)
                    if ft.base == "void":
                        raise XLError(f"{d.name}.{fname}: a field cannot be void")
                    fields[fname] = ft
                if not fields:
                    raise XLError(f"struct {d.name}: needs at least one field")
                if d.soa:
                    soa_rows: Optional[int] = None
                    for fname, ft in fields.items():
                        if not (ft.is_array and len(ft.dims) == 1):
                            raise XLError(
                                f"struct {d.name}: @soa field {fname!r} must be a 1-D fixed-size array, got {ft}",
                                d.line, d.col)
                        rlen = ft.dims[0]
                        if soa_rows is None:
                            soa_rows = rlen
                        elif rlen != soa_rows:
                            raise XLError(
                                f"struct {d.name}: @soa field {fname!r} has length {rlen}, expected {soa_rows}",
                                d.line, d.col)
                    d.soa_rows = soa_rows if soa_rows is not None else 0
                self.structs[d.name] = fields
        for d in self.prog.decls:
            self.cur_decl = d
            if isinstance(d, Fn):
                if not d.extern and d.name in RESERVED_FNS:
                    raise XLError(f"function name {d.name!r} is reserved by the runtime")
                if d.name in self.structs:
                    raise XLError(f"function {d.name!r} collides with a struct type")
                if d.name in self.fns or d.name in self.gfns:
                    raise self.dup("function", d.name, d)
                if "packed" in d.attrs:
                    pargs = d.attrs["packed"]
                    if len(pargs) == 1:
                        if not isinstance(pargs[0], StrLit):
                            raise XLError("@packed format must be a string literal", d.line, d.col)
                        if pargs[0].value not in PACKED_FORMATS:
                            raise XLError(
                                f"@packed: unknown format {pargs[0].value!r} "
                                f"(expected one of {sorted(PACKED_FORMATS)})", d.line, d.col)
                if "warp_reduce" in d.attrs:
                    wargs = d.attrs["warp_reduce"]
                    if len(wargs) == 1:
                        wv = self.eval_const(wargs[0])
                        if not isinstance(wv, int) or isinstance(wv, bool) or wv not in (16, 32):
                            raise XLError(
                                f"@warp_reduce width must be 16 or 32, got {wv!r}", d.line, d.col)
                if "certified" in d.attrs:
                    cargs = d.attrs["certified"]
                    if len(cargs) > 1:
                        raise XLError("@certified takes at most 1 string cert-name argument", d.line, d.col)
                    if len(cargs) == 1:
                        if not isinstance(cargs[0], StrLit):
                            raise XLError("@certified cert name must be a string literal", d.line, d.col)
                        cname = cargs[0].value
                        self.fn_cert_names[d.name] = cname
                        self.used_certs.add(safe_cert_symbol(cname))
                    else:
                        self.fn_cert_names[d.name] = None
                if d.generics:
                    # a generic function has no single signature: it is checked
                    # once per concrete instantiation (monomorphization)
                    pnames = {p.name for p in d.params}
                    for g in d.generics:
                        if g in pnames:
                            raise XLError(
                                f"{d.name}: generic parameter {g!r} collides with a parameter")
                        self.check_var_name(g)
                    self.gfns[d.name] = d
                    self.origin.setdefault(d.name, getattr(d, "file", None))
                    continue
                params = [(p.name, self.resolve(p.type_ref)) for p in d.params]
                seen: set[str] = set()
                for pname, pt in params:
                    if pname in seen:
                        raise XLError(f"{d.name}: duplicate parameter {pname!r}")
                    seen.add(pname)
                    self.check_var_name(pname)
                    if pt.base == "void":
                        raise XLError(f"{d.name}: parameter {pname!r} cannot be void")
                ret = self.resolve(d.ret) if d.ret else Type("void")
                self.fns[d.name] = (params, ret)
                self.origin.setdefault(d.name, getattr(d, "file", None))
                if d.extern:
                    self.externs.add(d.name)
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                self.check_fn(d)
        self._check_capabilities()

    def _collect_calls(self, node: Any) -> list[str]:
        calls: list[str] = []
        stack = [node]
        while stack:
            cur = stack.pop()
            if isinstance(cur, Call):
                calls.append(cur.name)
                for a in cur.args:
                    stack.append(a)
            elif isinstance(cur, Block):
                for st in cur.stmts:
                    stack.append(st)
            elif isinstance(cur, Node):
                for v in vars(cur).values():
                    if isinstance(v, (Node, Block, list, tuple)):
                        stack.append(v)
            elif isinstance(cur, (list, tuple)):
                for item in cur:
                    if isinstance(item, (Node, Block, list, tuple)):
                        stack.append(item)
        return calls

    def _check_capabilities(self) -> None:
        impure_builtins = STR_FNS | HEAP_FNS | IO_FNS
        fn_bodies: dict[str, Block] = {
            d.name: d.body
            for d in self.prog.decls
            if isinstance(d, Fn) and not d.extern
        }
        for d in self.prog.decls:
            if not (isinstance(d, Fn) and not d.extern):
                continue
            direct_calls = sorted(set(self._collect_calls(d.body)))
            visited: set[str] = {d.name}
            seen_via: dict[tuple[str, str], None] = {}
            transitive: set[str] = set()
            work: list[tuple[str, str]] = [(c, d.name) for c in self._collect_calls(d.body)]
            while work:
                callee, via = work.pop()
                transitive.add(callee)
                seen_via[(callee, via)] = None
                if "pure" in d.attrs and (callee in impure_builtins or callee in self.externs):
                    raise XLError(
                        f"@pure function {d.name!r} cannot call impure function {callee!r} (via {via!r})",
                        d.line, d.col, getattr(d, "file", None),
                    )
                if "no_alloc" in d.attrs and (callee in ALLOC_FNS or callee in self.externs):
                    raise XLError(
                        f"@no_alloc function {d.name!r} cannot call allocating/extern function {callee!r} (via {via!r})",
                        d.line, d.col, getattr(d, "file", None),
                    )
                if "no_io" in d.attrs and (callee in IO_FNS or callee in self.externs):
                    raise XLError(
                        f"@no_io function {d.name!r} cannot call I/O/extern function {callee!r} (via {via!r})",
                        d.line, d.col, getattr(d, "file", None),
                    )
                if callee in fn_bodies and callee not in visited:
                    visited.add(callee)
                    for sub in self._collect_calls(fn_bodies[callee]):
                        work.append((sub, callee))

            def pick(pred: Any) -> list[dict[str, str]]:
                items = sorted({(c, v) for (c, v) in seen_via if pred(c)})
                return [{"callee": c, "via": v} for c, v in items]

            alloc_hits = pick(lambda c: c in ALLOC_FNS)
            io_hits = pick(lambda c: c in IO_FNS)
            str_hits = pick(lambda c: c in STR_FNS)
            ext_hits = pick(lambda c: c in self.externs)
            self.fn_effects[d.name] = {
                "direct_calls": direct_calls,
                "transitive_calls": sorted(transitive),
                "alloc_calls": alloc_hits,
                "io_calls": io_hits,
                "str_calls": str_hits,
                "extern_calls": ext_hits,
                "inferred_zero_alloc": not alloc_hits and not ext_hits,
                "inferred_zero_io": not io_hits and not ext_hits,
                "inferred_pure": not alloc_hits and not io_hits and not str_hits and not ext_hits,
            }

            if "prop" in d.attrs:
                if d.generics:
                    raise XLError(
                        f"@prop function {d.name!r} cannot be generic",
                        d.line, d.col, getattr(d, "file", None),
                    )
                params, ret = self.fns[d.name]
                if ret.is_array or ret.ptr or ret.base not in ("bool", "i32"):
                    raise XLError(
                        f"@prop function {d.name!r} must return bool or i32, got {ret}",
                        d.line, d.col, getattr(d, "file", None),
                    )
                for pname, pt in params:
                    if pt.is_array or pt.ptr or pt.base not in PROP_SCALAR_CTYPES:
                        raise XLError(
                            f"@prop function {d.name!r}: parameter {pname!r} must be a supported scalar, got {pt}",
                            d.line, d.col, getattr(d, "file", None),
                        )

    def check_var_name(self, name: str) -> None:
        """A variable would hide the struct typedef inside its C scope."""
        if name in self.structs:
            raise XLError(f"{name!r} is a struct type and cannot be a variable name")

    def check_fn(self, fn: Fn) -> None:
        try:
            self._check_fn(fn)
        except XLError as ex:
            if ex.file is None:
                ex.file = getattr(fn, "file", None)
            if ex.line is None and getattr(fn, "line", 0):
                raise XLError(ex.msg, fn.line, fn.col, ex.file) from None
            raise

    def _check_fn(self, fn: Fn) -> None:
        params, ret = self.fns[fn.name]
        self.current_ret = ret
        self.prov = {}
        env: dict[str, Type] = {}
        for name, t in params:
            if name in env:
                raise XLError(f"{fn.name}: duplicate parameter {name!r}")
            env[name] = t
        self.check_block(fn.body, env)
        if ret.base != "void" and not self.returns(fn.body):
            raise XLError(f"{fn.name}: missing return of {ret}")

    def returns(self, b: Block) -> bool:
        """True only if every path through this block ends in a return."""
        for s in b.stmts:
            if isinstance(s, Return):
                return True
            if isinstance(s, If) and s.otherwise is not None:
                o = s.otherwise
                ob = o if isinstance(o, Block) else Block([o])
                if self.returns(s.then) and self.returns(ob):
                    return True
        return False

    def check_block(self, b: Block, env: dict[str, Type]) -> None:
        # `free(x)` makes x dead for the rest of this block: a cheap,
        # flow-sensitive use-after-free check (no lifetimes, no branches)
        self.dead.append(set())
        saved_prov = dict(self.prov)
        try:
            for s in b.stmts:
                self.check_stmt(s, env)
        finally:
            self.dead.pop()
            self.prov = saved_prov

    def check_stmt(self, s: Node, env: dict[str, Type]) -> None:
        try:
            self._check_stmt(s, env)
        except XLError as ex:
            if ex.line is None and getattr(s, "line", 0):
                raise XLError(ex.msg, s.line, s.col) from None
            raise

    def _check_stmt(self, s: Node, env: dict[str, Type]) -> None:
        if isinstance(s, Let):
            if s.name in env:
                raise XLError(f"let {s.name}: already declared in this scope")
            if s.name in self.genv:
                raise XLError(f"let {s.name}: shadows a shape parameter")
            # a fresh binding makes the name live again in this block (a let
            # shadows, so an outer freed variable stays dead)
            if self.dead:
                self.dead[-1].discard(s.name)
            self.check_var_name(s.name)
            if s.type_ref is not None:
                t = self.resolve(s.type_ref)
                if t.base == "void":
                    raise XLError(f"let {s.name}: cannot declare a void value")
                if s.expr is not None:
                    if isinstance(s.expr, ArrayLit):
                        if not t.is_array:
                            raise XLError(f"let {s.name}: an array literal needs an array type")
                        if len(t.dims) != 1:
                            raise XLError(f"let {s.name}: array literals are 1-D only")
                        if len(s.expr.elems) != t.flat:
                            raise XLError(f"let {s.name}: expected {t.flat} elements, got {len(s.expr.elems)}")
                        for el in s.expr.elems:
                            et = self.infer(el, env)
                            elem = Type(t.base)
                            if et.is_array or not ((is_num(et) and is_num(elem)) or et == elem):
                                raise XLError(f"let {s.name}: bad element {et} for {t}")
                        env[s.name] = t
                        self.prov[s.name] = None
                        return
                    et = self.infer(s.expr, env)
                    if t.is_array:
                        if et.is_array:
                            if et != t:
                                raise XLError(f"let {s.name}: cannot copy {et} into {t}")
                        elif not is_num(et) or t.base in self.structs:
                            raise XLError(f"let {s.name}: expected array or scalar fill")
                    elif et.is_array:
                        raise XLError(f"let {s.name}: cannot assign array {et} to scalar {t}")
                    elif et != t and not (is_num(et) and is_num(t)):
                        raise XLError(f"let {s.name}: {et} vs {t}")
                env[s.name] = t
                # a view keeps the span of what it views; anything else is a
                # fresh object as far as aliasing is concerned
                self.prov[s.name] = (
                    slice_span(s.expr, self.prov) if t.ptr and s.expr is not None else None)
                return
            if s.expr is None:
                raise XLError(f"let {s.name}: needs a type or initializer")
            t = self.infer(s.expr, env)
            if t.is_array:
                raise XLError(f"let {s.name}: array needs an explicit type")
            if t.base == "void":
                raise XLError(f"let {s.name}: cannot bind a void value")
            env[s.name] = t
            self.prov[s.name] = None
            return
        if isinstance(s, Assign):
            if isinstance(s.target, Ident):
                if s.target.name in self.loop_vars:
                    raise XLError(f"{s.target.name!r} is a loop variable and is read-only")
                if s.target.name not in env:
                    raise XLError(f"cannot assign to {s.target.name!r}")
            elif not isinstance(s.target, (Index, Field)):
                raise XLError("assignment target is not an lvalue")
            if isinstance(s.target, Ident) and s.op == "=":
                # `p = ...` writes p: the right side is checked while p is
                # dead, then the assignment makes it live again
                et = self.infer(s.expr, env)
                if self.dead:
                    self.dead[-1].discard(s.target.name)
                tt = self.infer(s.target, env)
            else:
                tt = self.infer(s.target, env)
                et = self.infer(s.expr, env)
            if tt.is_array:
                raise XLError("cannot assign to a whole array")
            if s.op != "=" and not (is_num(tt) and is_num(et)):
                raise XLError(f"operator {s.op!r} needs numeric operands, got {tt} and {et}")
            if not (is_num(tt) and is_num(et)) and tt != et:
                raise XLError(f"assignment {tt} = {et}")
            return
        if isinstance(s, For):
            st = self.infer(s.start, env)
            et = self.infer(s.end, env)
            if st.is_array or et.is_array or not (is_int(st) and is_int(et)):
                raise XLError("for bounds must be integers")
            if s.var in self.genv:
                raise XLError(f"for {s.var}: shadows a shape parameter")
            self.check_var_name(s.var)
            inner = dict(env)
            inner[s.var] = Type("usize")
            self.loop_depth += 1
            self.loop_vars.append(s.var)
            self.check_block(s.body, inner)
            self.loop_vars.pop()
            self.loop_depth -= 1
            return
        if isinstance(s, While):
            c = self.infer(s.cond, env)
            if c.is_array or is_str(c):
                raise XLError("while condition must be a scalar")
            self.loop_depth += 1
            self.check_block(s.body, dict(env))
            self.loop_depth -= 1
            return
        if isinstance(s, If):
            c = self.infer(s.cond, env)
            if c.is_array or is_str(c):
                raise XLError("if condition must be a scalar")
            self.check_block(s.then, dict(env))
            if s.otherwise is not None:
                if isinstance(s.otherwise, If):
                    self.check_stmt(s.otherwise, env)
                else:
                    self.check_block(s.otherwise, dict(env))
            return
        if isinstance(s, Return):
            if s.expr is not None:
                t = self.infer(s.expr, env)
                if self.current_ret.base == "void":
                    raise XLError("return with value in void function")
                if t.is_array:
                    raise XLError("cannot return an array")
                if not (t == self.current_ret or (
                        is_num(t) and is_num(self.current_ret)
                        and not t.ptr and not self.current_ret.ptr)):
                    raise XLError(f"return {t} from a function declared {self.current_ret}")
            elif self.current_ret.base != "void":
                raise XLError(f"return needs {self.current_ret}")
            return
        if isinstance(s, (Break, Continue)):
            if self.loop_depth == 0:
                raise XLError(f"{type(s).__name__.lower()} outside a loop")
            return
        if isinstance(s, ExprStmt):
            self.infer(s.expr, env)
            return
        raise XLError(f"unhandled statement {type(s).__name__}")

    def infer(self, e: Node, env: dict[str, Type]) -> Type:
        try:
            return self._infer(e, env)
        except XLError as ex:
            if ex.line is None and getattr(e, "line", 0):
                raise XLError(ex.msg, e.line, e.col) from None
            raise

    def _infer(self, e: Node, env: dict[str, Type]) -> Type:
        if isinstance(e, Num):
            t = Type("f32") if num_is_float(e.raw) else Type("i32")
        elif isinstance(e, StrLit):
            t = Type("str")
        elif isinstance(e, BoolLit):
            t = Type("bool")
        elif isinstance(e, Ident):
            if any(e.name in d for d in self.dead):
                raise XLError(f"use of freed variable {e.name!r}")
            if e.name in self.genv:
                t = Type("usize")
            elif e.name in env:
                setattr(e, "_is_local", True)
                t = env[e.name]
            elif e.name in self.consts:
                setattr(e, "_is_local", False)
                t = self.const_types.get(e.name, Type("usize"))
            else:
                raise XLError(f"unknown identifier {e.name!r}")
        elif isinstance(e, Cast):
            t = self.resolve(e.type)
            src = self.infer(e.expr, env)
            if t.is_array:
                raise XLError("cast to array type")
            if t.ptr or t.base in self.structs or src.ptr or src.base in self.structs or src.is_array:
                raise XLError(f"cannot cast {src} to {t}")
            if is_str(t) or is_str(src):
                raise XLError(f"cannot cast {src} to {t}")
        elif isinstance(e, Un):
            a = self.infer(e.expr, env)
            if a.is_array or (a.base in self.structs and not a.ptr) or (a.ptr and e.op != "!") or is_str(a):
                raise XLError(f"operator {e.op!r} cannot apply to {a}")
            t = Type("bool") if e.op == "!" else a
        elif isinstance(e, Bin):
            a = self.infer(e.left, env)
            b = self.infer(e.right, env)
            if a.is_array or b.is_array:
                raise XLError("arrays cannot be used directly in arithmetic; index them")
            op = e.op
            if op in ("&&", "||"):
                if (a.base in self.structs and not a.ptr) or (b.base in self.structs and not b.ptr) or is_str(a) or is_str(b):
                    raise XLError(f"'{op}' needs scalar operands, got {a} and {b}")
                t = Type("bool")
            elif op in ("==", "!="):
                if (a.base in self.structs and not a.ptr) or (b.base in self.structs and not b.ptr):
                    raise XLError(f"cannot compare {a} with {b}: records have no equality")
                if is_str(a) or is_str(b):
                    if not (is_str(a) and is_str(b)):
                        raise XLError(f"cannot compare {a} with {b}")
                elif (a.base != b.base or a.ptr != b.ptr) and not (is_num(a) and is_num(b)):
                    raise XLError(f"cannot compare {a} with {b}")
                t = Type("bool")
            elif op in ("<", "<=", ">", ">="):
                if not (is_num(a) and is_num(b)):
                    raise XLError(f"cannot compare {a} with {b}")
                t = Type("bool")
            elif op == "%" or op in ("&", "|", "^", "<<", ">>"):
                if not (is_int(a) and is_int(b)):
                    raise XLError(f"'{op}' needs integers, got {a} and {b}")
                t = a if is_int(a) else b
            else:  # + - * /
                if not (is_num(a) and is_num(b)):
                    raise XLError(f"'{op}' needs numbers, got {a} and {b}")
                if is_float(a) or is_float(b):
                    t = Type("f64") if "f64" in (a.base, b.base) else Type("f32")
                else:
                    t = a if is_int(a) else b
        elif isinstance(e, ArrayLit):
            raise XLError("array literals are only allowed as a let initializer")
        elif isinstance(e, Ternary):
            self.infer(e.cond, env)
            a = self.infer(e.a, env)
            b = self.infer(e.b, env)
            if a.is_array or b.is_array:
                raise XLError("ternary on arrays is not supported")
            if (a.base in self.structs and not a.ptr) or (b.base in self.structs and not b.ptr):
                raise XLError("ternary on structs is not supported")
            if is_str(a) or is_str(b):
                raise XLError("ternary on str is not supported")
            t = Type("f64") if "f64" in (a.base, b.base) else a
        elif isinstance(e, Call):
            t = self.infer_call(e, env)
        elif isinstance(e, AddrOf):
            a = self.infer(e.expr, env)
            if a.is_array:
                raise XLError("cannot take the address of an array")
            if a.ptr:
                raise XLError("pointer to a pointer is not supported")
            if not isinstance(e.expr, (Ident, Index, Field)):
                raise XLError("address-of needs an lvalue")
            if is_str(a):
                raise XLError("cannot take the address of a str")
            t = Type(a.base, a.dims, True)
        elif isinstance(e, Field):
            bt = self.infer(e.base, env)
            if bt.is_array:
                raise XLError("field access on an array; index it first")
            if bt.base in ("view1d_f32", "view1d_f64"):
                vfields = {"len": Type("usize"), "stride": Type("i64")}
                if e.name not in vfields:
                    raise XLError(f"{bt.base} has no field {e.name!r}")
                t = vfields[e.name]
            elif bt.base in ("view2d_f32", "view2d_f64"):
                vfields = {
                    "rows": Type("usize"), "cols": Type("usize"),
                    "row_stride": Type("i64"), "col_stride": Type("i64"),
                }
                if e.name not in vfields:
                    raise XLError(f"{bt.base} has no field {e.name!r}")
                t = vfields[e.name]
            else:
                if bt.base not in self.structs:
                    raise XLError(f"field access on non-struct {bt}")
                fields = self.structs[bt.base]
                if e.name not in fields:
                    raise XLError(f"{bt.base} has no field {e.name!r}")
                t = fields[e.name]
        elif isinstance(e, Index):
            bt = self.infer(e.base, env)
            if is_str(bt):
                raise XLError("a str is not indexable")
            if bt.ptr and not bt.dims:
                # a heap pointer is a single-element array: p[i] is *(p + i)
                if len(e.indices) != 1:
                    raise XLError(f"too many indices for {bt}")
                it = self.infer(e.indices[0], env)
                if it.is_array or not is_int(it):
                    raise XLError("index must be an integer")
                t = Type(bt.base)
                e.ty = t
                return t
            if not bt.is_array:
                raise XLError("indexing a non-array")
            if len(e.indices) > len(bt.dims):
                raise XLError(f"too many indices for {bt}")
            for k, ix in enumerate(e.indices):
                it = self.infer(ix, env)
                if it.is_array or not is_int(it):
                    raise XLError("index must be an integer")
                if isinstance(ix, Num):
                    v = int(float(ix.raw)) if num_is_float(ix.raw) else int(ix.raw, 0)
                    if v < 0 or v >= bt.dims[k]:
                        raise XLError(f"index {v} out of bounds for dimension {bt.dims[k]}")
            t = Type(bt.base, bt.dims[len(e.indices):])
        elif isinstance(e, Slice):
            bt = self.infer(e.base, env)
            if not bt.is_array:
                raise XLError(f"slice of a non-array {bt}: a slice needs a static length")
            lo, hi = self.eval_const(e.lo), self.eval_const(e.hi)
            for name, v in (("start", lo), ("end", hi)):
                if not isinstance(v, int) or isinstance(v, bool):
                    raise XLError(f"slice {name} must be a compile-time integer, got {v!r}")
            if lo < 0 or hi > bt.dims[0] or lo >= hi:
                raise XLError(
                    f"slice {lo}..{hi} out of bounds for {bt} "
                    f"(need 0 <= start < end <= {bt.dims[0]})")
            e.lo_v, e.hi_v = lo, hi
            t = Type(bt.base, (hi - lo,) + bt.dims[1:], True)
        else:
            raise XLError(f"unhandled expression {type(e).__name__}")
        e.ty = t
        return t

    def infer_call(self, e: Call, env: dict[str, Type]) -> Type:
        n = len(e.args)
        if e.name in self.gfns:
            return self.infer_generic_call(e, env)
        if e.name in self.fns:
            params, ret = self.fns[e.name]
            if n != len(params):
                raise XLError(f"{e.name}: expected {len(params)} args, got {n}")
            arrays: list[tuple[str, Node]] = []
            for arg, (pname, pt) in zip(e.args, params):
                at = self.infer(arg, env)
                if pt.is_array:
                    if not at.is_array or at.dims != pt.dims or at.base != pt.base:
                        raise XLError(f"{e.name}({pname}): expected {pt}, got {at}")
                    arrays.append((pname, arg))
                elif at.is_array:
                    raise XLError(f"{e.name}({pname}): expected scalar, got {at}")
                elif not ((is_num(at) and is_num(pt)) or at == pt):
                    raise XLError(f"{e.name}({pname}): expected {pt}, got {at}")
            # every array parameter is `restrict`: two arguments aliasing the
            # same memory would be undefined behaviour
            for i in range(len(arrays)):
                for j in range(i + 1, len(arrays)):
                    a, b = arrays[i][1], arrays[j][1]
                    sa, sb = slice_span(a, self.prov), slice_span(b, self.prov)
                    if sa is not None and sb is not None and sa[0] == sb[0]:
                        aliasing = max(sa[1], sb[1]) < min(sa[2], sb[2])
                    else:
                        ka, kb = lvalue_key(a), lvalue_key(b)
                        aliasing = ka is not None and ka == kb
                    if aliasing:
                        raise XLError(
                            f"{e.name}: {arrays[i][0]} and {arrays[j][0]} are "
                            "restrict parameters but the same array is passed "
                            "for both")
            return ret
        if e.name in MATH1 or e.name in MATH2 or e.name in MATH3 or e.name in SPEAR1 or e.name in SPEAR2 or e.name in FAST1 or e.name in FAST2:
            for a in e.args:
                at = self.infer(a, env)
                if at.is_array or at.ptr or at.base in self.structs or is_str(at):
                    raise XLError(f"{e.name}: expected a numeric scalar, got {at}")
            if e.name in FAST1 or e.name in FAST2:
                for a in e.args:
                    if a.ty and a.ty.base == "f64":
                        raise XLError(
                            f"{e.name}: f64 is not supported by this f32-only "
                            "primitive, cast the argument to f32")
            if e.name in SPEAR2 or e.name in FAST2:
                want = 2
            elif e.name in SPEAR1 or e.name in FAST1:
                want = 1
            else:
                want = 1 if e.name in MATH1 else (3 if e.name in MATH3 else 2)
            if n != want:
                raise XLError(f"{e.name}: expected {want} args, got {n}")
            if e.name in ("clamp",):
                return e.args[0].ty  # type: ignore[return-value]
            t = e.args[0].ty  # type: ignore[assignment]
            if any(a.ty and a.ty.base == "f64" for a in e.args):
                return Type("f64")
            return t
        if e.name in ("min", "max"):
            if n != 2:
                raise XLError(f"{e.name}: expected 2 args")
            a = self.scalar(e.args[0], env, e.name)
            b = self.scalar(e.args[1], env, e.name)
            if is_float(a) or is_float(b):
                return Type("f64") if "f64" in (a.base, b.base) else Type("f32")
            return a
        if e.name == "select":
            if n != 3:
                raise XLError("select: expected 3 args")
            self.scalar(e.args[0], env, "select")
            a = self.scalar(e.args[1], env, "select")
            self.scalar(e.args[2], env, "select")
            return a
        if e.name == "bits_f32":
            if n != 1:
                raise XLError("bits_f32: expected 1 arg")
            self.scalar(e.args[0], env, "bits_f32")
            return Type("u32")
        if e.name == "from_bits_f32":
            if n != 1:
                raise XLError("from_bits_f32: expected 1 arg")
            self.scalar(e.args[0], env, "from_bits_f32")
            return Type("f32")
        if e.name == "lcg_next":
            if n != 1:
                raise XLError("lcg_next: expected 1 arg")
            self.scalar(e.args[0], env, "lcg_next")
            return Type("u32")
        if e.name == "popcount":
            if n != 1:
                raise XLError("popcount: expected 1 arg")
            self.scalar(e.args[0], env, "popcount")
            return Type("i32")
        if e.name == "ternlog_u32":
            if n != 4:
                raise XLError("ternlog_u32: expected 4 args (a, b, c, imm8)")
            for arg in e.args:
                at = self.scalar(arg, env, "ternlog_u32")
                if is_float(at):
                    raise XLError(f"ternlog_u32: expected integer scalar, got {at}")
            return Type("u32")
        if e.name == "b243_pack5":
            if n != 5:
                raise XLError("b243_pack5: expected 5 args (t0, t1, t2, t3, t4)")
            for arg in e.args:
                at = self.scalar(arg, env, "b243_pack5")
                if not is_int(at):
                    raise XLError(f"b243_pack5: expected integer trit scalar, got {at}")
            return Type("u8")
        if e.name == "b243_unpack":
            if n != 2:
                raise XLError("b243_unpack: expected 2 args (byte, idx)")
            for arg in e.args:
                at = self.scalar(arg, env, "b243_unpack")
                if not is_int(at):
                    raise XLError(f"b243_unpack: expected integer scalar, got {at}")
            return Type("i32")
        if e.name == "int4_pack2":
            if n != 2:
                raise XLError("int4_pack2: expected 2 args (lo, hi)")
            for arg in e.args:
                at = self.scalar(arg, env, "int4_pack2")
                if not is_int(at):
                    raise XLError(f"int4_pack2: expected integer scalar, got {at}")
            return Type("u8")
        if e.name in ("int4_lo", "int4_hi"):
            if n != 1:
                raise XLError(f"{e.name}: expected 1 arg")
            at = self.scalar(e.args[0], env, e.name)
            if not is_int(at):
                raise XLError(f"{e.name}: expected integer scalar, got {at}")
            return Type("i32")
        if e.name == "bf16_to_f32":
            if n != 1:
                raise XLError("bf16_to_f32: expected 1 arg")
            at = self.scalar(e.args[0], env, "bf16_to_f32")
            if not is_int(at):
                raise XLError(f"bf16_to_f32: expected u16 integer scalar, got {at}")
            return Type("f32")
        if e.name == "f32_to_bf16":
            if n != 1:
                raise XLError("f32_to_bf16: expected 1 arg")
            self.scalar(e.args[0], env, "f32_to_bf16")
            return Type("u16")
        if e.name in ("dp4a_s8", "dp4a_u8s8"):
            if n != 3:
                raise XLError(f"{e.name}: expected 3 args (a, b, acc)")
            for arg in e.args:
                at = self.scalar(arg, env, e.name)
                if not is_int(at):
                    raise XLError(f"{e.name}: expected integer scalar, got {at}")
            return Type("i32")
        if e.name == "fitq2_hash_u32":
            if n != 2:
                raise XLError("fitq2_hash_u32: expected 2 args (state, lane)")
            for arg in e.args:
                at = self.scalar(arg, env, "fitq2_hash_u32")
                if not is_int(at):
                    raise XLError(f"fitq2_hash_u32: expected integer scalar, got {at}")
            return Type("u32")
        if e.name == "cert_eval":
            if n != 2:
                raise XLError("cert_eval: expected 2 args (cert_name, x)")
            if not isinstance(e.args[0], StrLit):
                raise XLError("cert_eval: first argument must be a string literal cert name")
            xt = self.scalar(e.args[1], env, "cert_eval")
            if not is_float(xt):
                raise XLError(f"cert_eval: expected f32 or f64 argument, got {xt}")
            self.used_certs.add(safe_cert_symbol(e.args[0].value))
            return Type(xt.base)
        if e.name == "view1d_make":
            if n != 3:
                raise XLError("view1d_make: expected 3 args (arr, len, stride)")
            at = self.infer(e.args[0], env)
            if not (at.is_array or at.ptr) or at.base not in ("f32", "f64"):
                raise XLError(f"view1d_make: expected f32/f64 array or ptr, got {at}")
            lt = self.scalar(e.args[1], env, "view1d_make")
            st = self.scalar(e.args[2], env, "view1d_make")
            if not is_int(lt) or not is_int(st):
                raise XLError("view1d_make: len and stride must be integers")
            return Type(f"view1d_{at.base}")
        if e.name == "view1d_slice":
            if n != 5:
                raise XLError("view1d_slice: expected 5 args (v, start, len, step, out)")
            vt = self.infer(e.args[0], env)
            if vt.base not in ("view1d_f32", "view1d_f64") or vt.ptr or vt.is_array:
                raise XLError(f"view1d_slice: expected view1d<f32|f64>, got {vt}")
            for ix in (1, 2, 3):
                it = self.scalar(e.args[ix], env, "view1d_slice")
                if not is_int(it):
                    raise XLError("view1d_slice: start, len, step must be integers")
            ot = self.infer(e.args[4], env)
            if ot.base != vt.base or not ot.ptr or ot.is_array:
                raise XLError(f"view1d_slice: out must be &{vt.base}, got {ot}")
            return Type("i32")
        if e.name == "view1d_get":
            if n != 2:
                raise XLError("view1d_get: expected 2 args (v, i)")
            vt = self.infer(e.args[0], env)
            if vt.base not in ("view1d_f32", "view1d_f64") or vt.ptr or vt.is_array:
                raise XLError(f"view1d_get: expected view1d<f32|f64>, got {vt}")
            it = self.scalar(e.args[1], env, "view1d_get")
            if not is_int(it):
                raise XLError("view1d_get: index must be an integer")
            return Type("f64" if vt.base.endswith("f64") else "f32")
        if e.name == "view1d_set":
            if n != 3:
                raise XLError("view1d_set: expected 3 args (v, i, val)")
            vt = self.infer(e.args[0], env)
            if vt.base not in ("view1d_f32", "view1d_f64") or vt.ptr or vt.is_array:
                raise XLError(f"view1d_set: expected view1d<f32|f64>, got {vt}")
            it = self.scalar(e.args[1], env, "view1d_set")
            if not is_int(it):
                raise XLError("view1d_set: index must be an integer")
            self.scalar(e.args[2], env, "view1d_set")
            return Type("void")
        if e.name == "view2d_make":
            if n != 5:
                raise XLError("view2d_make: expected 5 args (arr, rows, cols, rstride, cstride)")
            at = self.infer(e.args[0], env)
            if not (at.is_array or at.ptr) or at.base not in ("f32", "f64"):
                raise XLError(f"view2d_make: expected f32/f64 array or ptr, got {at}")
            for ix in (1, 2, 3, 4):
                it = self.scalar(e.args[ix], env, "view2d_make")
                if not is_int(it):
                    raise XLError("view2d_make: rows, cols, and strides must be integers")
            return Type(f"view2d_{at.base}")
        if e.name == "view2d_transpose":
            if n != 1:
                raise XLError("view2d_transpose: expected 1 arg (v)")
            vt = self.infer(e.args[0], env)
            if vt.base not in ("view2d_f32", "view2d_f64") or vt.ptr or vt.is_array:
                raise XLError(f"view2d_transpose: expected view2d<f32|f64>, got {vt}")
            return Type(vt.base)
        if e.name == "view2d_subview":
            if n != 6:
                raise XLError("view2d_subview: expected 6 args (v, r0, c0, rows, cols, out)")
            vt = self.infer(e.args[0], env)
            if vt.base not in ("view2d_f32", "view2d_f64") or vt.ptr or vt.is_array:
                raise XLError(f"view2d_subview: expected view2d<f32|f64>, got {vt}")
            for ix in (1, 2, 3, 4):
                it = self.scalar(e.args[ix], env, "view2d_subview")
                if not is_int(it):
                    raise XLError("view2d_subview: r0, c0, rows, cols must be integers")
            ot = self.infer(e.args[5], env)
            if ot.base != vt.base or not ot.ptr or ot.is_array:
                raise XLError(f"view2d_subview: out must be &{vt.base}, got {ot}")
            return Type("i32")
        if e.name == "view2d_get":
            if n != 3:
                raise XLError("view2d_get: expected 3 args (v, r, c)")
            vt = self.infer(e.args[0], env)
            if vt.base not in ("view2d_f32", "view2d_f64") or vt.ptr or vt.is_array:
                raise XLError(f"view2d_get: expected view2d<f32|f64>, got {vt}")
            for ix in (1, 2):
                it = self.scalar(e.args[ix], env, "view2d_get")
                if not is_int(it):
                    raise XLError("view2d_get: r and c must be integers")
            return Type("f64" if vt.base.endswith("f64") else "f32")
        if e.name == "view2d_set":
            if n != 4:
                raise XLError("view2d_set: expected 4 args (v, r, c, val)")
            vt = self.infer(e.args[0], env)
            if vt.base not in ("view2d_f32", "view2d_f64") or vt.ptr or vt.is_array:
                raise XLError(f"view2d_set: expected view2d<f32|f64>, got {vt}")
            for ix in (1, 2):
                it = self.scalar(e.args[ix], env, "view2d_set")
                if not is_int(it):
                    raise XLError("view2d_set: r and c must be integers")
            self.scalar(e.args[3], env, "view2d_set")
            return Type("void")
        if e.name in ("warp_reduce_sum_f32", "warp_reduce_max_f32"):
            if n != 1:
                raise XLError(f"{e.name}: expected 1 arg")
            self.scalar(e.args[0], env, e.name)
            return Type("f32")
        if e.name == "warp_reduce_sum_f64":
            if n != 1:
                raise XLError("warp_reduce_sum_f64: expected 1 arg")
            self.scalar(e.args[0], env, "warp_reduce_sum_f64")
            return Type("f64")
        if e.name == "print":
            if n != 1:
                raise XLError("print: expected 1 arg")
            t = self.infer(e.args[0], env)
            if not (is_str(t) or is_num(t) or t.base == "bool"):
                raise XLError(f"print: expected str or a scalar number, got {t}")
            return Type("void")
        if e.name == "newline":
            if n != 0:
                raise XLError("newline: expected 0 args")
            return Type("void")
        if e.name == "alloc":
            if n != 1:
                raise XLError("alloc: expected 1 arg")
            t = self.scalar(e.args[0], env, "alloc")
            if not is_int(t):
                raise XLError(f"alloc: expected an integer element count, got {t}")
            return Type("u8", (), True)
        if e.name == "free":
            if n != 1:
                raise XLError("free: expected 1 arg")
            t = self.infer(e.args[0], env)
            if not is_heap_ptr(t):
                raise XLError(f"free: expected a heap pointer from alloc, got {t}")
            if isinstance(e.args[0], Ident):
                self.dead[-1].add(e.args[0].name)
            return Type("void")
        if e.name in STR_FNS:
            want = 2 if e.name in ("str_eq", "str_cmp", "str_concat") else 1
            if n != want:
                raise XLError(f"{e.name}: expected {want} arg{'s' if want != 1 else ''}")
            for a in e.args:
                at = self.infer(a, env)
                if not is_str(at):
                    raise XLError(f"{e.name}: expected str, got {at}")
            if e.name == "str_len":
                return Type("usize")
            if e.name == "str_eq":
                return Type("bool")
            if e.name == "str_cmp":
                return Type("i32")
            if e.name == "str_free":
                return Type("void")
            return Type("str")
        raise XLError(f"unknown function {e.name!r}")

    # ---- shape generics: bind, then monomorphize -------------------------

    def _pattern_str(self, tr: TypeRef) -> str:
        s = ("&" if tr.ptr else "") + tr.base
        for d in tr.dims:
            s += f"[{d.name}]" if isinstance(d, Ident) else "[?]"
        return s

    def _bind_generic(self, fn: Fn, pname: str, tr: TypeRef, at: Type,
                      binds: dict[str, int]) -> None:
        """Unify one argument type against a parameter pattern, binding S."""
        if tr.base != at.base or tr.ptr != at.ptr or len(tr.dims) != len(at.dims):
            raise XLError(f"{fn.name}({pname}): expected {self._pattern_str(tr)}, got {at}")
        for k, dexpr in enumerate(tr.dims):
            d = at.dims[k]
            if isinstance(dexpr, Ident) and dexpr.name in fn.generics:
                g = dexpr.name
                if g in binds and binds[g] != d:
                    raise XLError(
                        f"{fn.name}: shape parameter {g} is {binds[g]} in one "
                        f"argument and {d} in {pname}; all arguments must agree")
                binds[g] = d
                continue
            used = collect_names(dexpr) & set(fn.generics)
            if used:
                raise XLError(
                    f"{fn.name}: generic dimension must be a bare shape "
                    f"parameter like {sorted(used)[0]}, not an expression")
            if self.eval_const(dexpr) != d:
                raise XLError(
                    f"{fn.name}({pname}): expected {self._pattern_str(tr)}, got {at}")

    def infer_generic_call(self, e: Call, env: dict[str, Type]) -> Type:
        fn = self.gfns[e.name]
        if len(e.args) != len(fn.params):
            raise XLError(f"{e.name}: expected {len(fn.params)} args, got {len(e.args)}")
        binds: dict[str, int] = {}
        for arg, p in zip(e.args, fn.params):
            at = self.infer(arg, env)
            self._bind_generic(fn, p.name, p.type_ref, at, binds)
        missing = [g for g in fn.generics if g not in binds]
        if missing:
            raise XLError(
                f"{e.name}: cannot infer shape parameter {missing[0]!r} "
                f"from the arguments")
        e.binds = dict(binds)  # codegen picks the specialization from this
        _, ret = self._instantiate(fn, binds)
        return ret

    def _instance_sig(self, fn: Fn,
                      binds: dict[str, int]) -> tuple[list[tuple[str, Type]], Type]:
        old = self.genv
        self.genv = dict(binds)
        try:
            params: list[tuple[str, Type]] = []
            seen: set[str] = set()
            for p in fn.params:
                if p.name in seen:
                    raise XLError(f"{fn.name}: duplicate parameter {p.name!r}")
                seen.add(p.name)
                pt = self.resolve(p.type_ref)
                if pt.base == "void":
                    raise XLError(f"{fn.name}: parameter {p.name!r} cannot be void")
                params.append((p.name, pt))
            ret = self.resolve(fn.ret) if fn.ret else Type("void")
        finally:
            self.genv = old
        return params, ret

    def _instantiate(self, fn: Fn, binds: dict[str, int], force: bool = False
                     ) -> tuple[list[tuple[str, Type]], Type]:
        """Check (and record) one concrete instantiation of a generic fn."""
        key = (fn.name, tuple(binds[g] for g in fn.generics))
        sig = self.inst_sig.get(key)
        if sig is None:
            sig = self._instance_sig(fn, binds)
            self.inst_sig[key] = sig
        self.instances.setdefault(key, sig)
        if key in self.instantiating:
            # a recursive call with the same shape: the body is already being
            # checked, and the signature is known
            return sig
        if any(k[0] == fn.name for k in self.instantiating):
            raise XLError(
                f"{fn.name}: recursive generic instantiation is not supported "
                f"(a generic function cannot call itself with a different shape)")
        if not force and key in self.checked_instances:
            return sig
        self.instantiating.append(key)
        saved = (self.genv, self.current_ret, self.loop_depth, list(self.loop_vars))
        self.genv = dict(binds)
        self.current_ret = sig[1]
        self.loop_depth = 0
        self.loop_vars = []
        try:
            self.check_block(fn.body, {n: t for n, t in sig[0]})
            if sig[1].base != "void" and not self.returns(fn.body):
                raise XLError(f"{fn.name}: missing return of {sig[1]}")
        finally:
            self.genv, self.current_ret, self.loop_depth, self.loop_vars = saved
            self.instantiating.pop()
        self.checked_instances.add(key)
        return sig

    def recheck_instance(self, fn: Fn, binds: dict[str, int]
                         ) -> tuple[list[tuple[str, Type]], Type]:
        """Re-check an instance so the AST carries its concrete types again."""
        return self._instantiate(fn, binds, force=True)

    def scalar(self, e: Node, env: dict[str, Type], what: str) -> Type:
        t = self.infer(e, env)
        if t.is_array or t.ptr or t.base in self.structs or is_str(t):
            raise XLError(f"{what}: expected a numeric scalar, got {t}")
        return t


def _subst_ident(node: Any, old: str, new: str) -> Any:
    """Shallow-clone expression/statement AST replacing Ident(old) -> Ident(new), preserving .ty."""
    if isinstance(node, Ident):
        if node.name == old:
            out = Ident(new)
            out.ty = node.ty
            out.line, out.col, out.file = node.line, node.col, node.file
            return out
        return node
    if isinstance(node, Node):
        cls = type(node)
        kwargs = {}
        for k, v in vars(node).items():
            if k in ("ty", "line", "col", "file"):
                continue
            kwargs[k] = _subst_ident(v, old, new)
        out = cls(**kwargs)
        out.ty = node.ty
        out.line, out.col, out.file = node.line, node.col, node.file
        return out
    if isinstance(node, list):
        return [_subst_ident(x, old, new) for x in node]
    if isinstance(node, tuple):
        return tuple(_subst_ident(x, old, new) for x in node)
    return node


def collect_names(node: Any) -> set[str]:
    """Every string in the AST (identifiers, operators, attribute keys).

    Over-approximating is fine: generated temporaries only need to avoid
    colliding with anything the user wrote."""
    out: set[str] = set()

    def walk(n: Any) -> None:
        if isinstance(n, Node):
            for v in vars(n).values():
                walk(v)
        elif isinstance(n, (list, tuple)):
            for v in n:
                walk(v)
        elif isinstance(n, dict):
            for v in n.values():
                walk(v)
        elif isinstance(n, str):
            out.add(n)

    walk(node)
    return out


# --------------------------------------------------------------------------
# C codegen
# --------------------------------------------------------------------------

# Emitted only when a loop was vectorized. Each ISA is guarded, so the same
# translation unit compiles with AVX-512F, with AVX2, with NEON, or scalar.
SIMD_PREAMBLE = [
    "#if defined(__AVX512F__)",
    "#include <immintrin.h>",
    "static inline __m512 xl_vround_ps_512(__m512 v) {",
    "    const __m512 h = _mm512_castsi512_ps(_mm512_or_si512(",
    "        _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32((int)0x80000000u)),",
    "        _mm512_castps_si512(_mm512_set1_ps(0.5f))));",
    "    return _mm512_roundscale_ps(_mm512_add_ps(v, h), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);",
    "}",
    "static inline __m512 xl_vspear_gelu_quintic_512(__m512 x) {",
    "    const __m512 va = _mm512_set1_ps(0.200055340257f);",
    "    const __m512 vhalf = _mm512_set1_ps(0.5f);",
    "    const __m512 voff = _mm512_set1_ps(0.01104961f);",
    "    const __m512 v0 = _mm512_setzero_ps();",
    "    const __m512 v1 = _mm512_set1_ps(1.0f);",
    "    const __m512 vc6 = _mm512_set1_ps(6.0f);",
    "    const __m512 vc15 = _mm512_set1_ps(15.0f);",
    "    const __m512 vc10 = _mm512_set1_ps(10.0f);",
    "    __m512 t = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(va, x, vhalf), v0), v1);",
    "    __m512 t2 = _mm512_mul_ps(t, t);",
    "    __m512 p = _mm512_fmadd_ps(vc6, t2, _mm512_fnmadd_ps(vc15, t, vc10));",
    "    __m512 s = _mm512_mul_ps(_mm512_mul_ps(t2, t), p);",
    "    return _mm512_fmsub_ps(x, s, voff);",
    "}",
    "#endif",
    "#if defined(__AVX2__)",
    "#include <immintrin.h>",
    "/* roundf for 8 lanes. Adding copysign(0.5) then truncating is exact",
    " * round-half-away-from-zero for every value the clamp below can keep",
    " * (|v| < 2^22); beyond that the result is clamped to +-127 anyway. */",
    "static inline __m256 xl_vround_ps(__m256 v) {",
    "    const __m256 h = _mm256_or_ps(_mm256_and_ps(v, _mm256_set1_ps(-0.0f)),",
    "                                 _mm256_set1_ps(0.5f));",
    "    return _mm256_round_ps(_mm256_add_ps(v, h), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);",
    "}",
    "static inline __m256 xl_vfmadd_ps_256(__m256 a, __m256 b, __m256 c) {",
    "#ifdef __FMA__",
    "    return _mm256_fmadd_ps(a, b, c);",
    "#else",
    "    return _mm256_add_ps(_mm256_mul_ps(a, b), c);",
    "#endif",
    "}",
    "static inline __m256 xl_vfmsub_ps_256(__m256 a, __m256 b, __m256 c) {",
    "#ifdef __FMA__",
    "    return _mm256_fmsub_ps(a, b, c);",
    "#else",
    "    return _mm256_sub_ps(_mm256_mul_ps(a, b), c);",
    "#endif",
    "}",
    "static inline __m256 xl_vfnmadd_ps_256(__m256 a, __m256 b, __m256 c) {",
    "#ifdef __FMA__",
    "    return _mm256_fnmadd_ps(a, b, c);",
    "#else",
    "    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));",
    "#endif",
    "}",
    "#elif defined(__ARM_NEON)",
    "#include <arm_neon.h>",
    "static inline float32x4_t xl_vround_f32(float32x4_t v) {",
    "    uint32x4_t h = vorrq_u32(vandq_u32(vreinterpretq_u32_f32(v), vdupq_n_u32(0x80000000u)),",
    "                             vdupq_n_u32(0x3f000000u));",
    "    return vcvtq_f32_s32(vcvtq_s32_f32(vaddq_f32(v, vreinterpretq_f32_u32(h))));",
    "}",
    "static inline float32x4_t xl_vfmadd_f32(float32x4_t a, float32x4_t b, float32x4_t c) {",
    "#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA)",
    "    return vfmaq_f32(c, a, b);",
    "#else",
    "    return vaddq_f32(vmulq_f32(a, b), c);",
    "#endif",
    "}",
    "static inline float32x4_t xl_vfmsub_f32(float32x4_t a, float32x4_t b, float32x4_t c) {",
    "#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA)",
    "    return vfmaq_f32(vnegq_f32(c), a, b);",
    "#else",
    "    return vsubq_f32(vmulq_f32(a, b), c);",
    "#endif",
    "}",
    "static inline float32x4_t xl_vfnmadd_f32(float32x4_t a, float32x4_t b, float32x4_t c) {",
    "#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA)",
    "    return vfmsq_f32(c, a, b);",
    "#else",
    "    return vsubq_f32(c, vmulq_f32(a, b));",
    "#endif",
    "}",
    "static inline float32x4_t xl_vsqrt_f32(float32x4_t v) {",
    "#if defined(__aarch64__)",
    "    return vsqrtq_f32(v);",
    "#else",
    "    float t[4]; vst1q_f32(t, v);",
    "    for (int k = 0; k < 4; ++k) t[k] = sqrtf(t[k]);",
    "    return vld1q_f32(t);",
    "#endif",
    "}",
    "#elif defined(__wasm_simd128__)",
    "#include <wasm_simd128.h>",
    "static inline v128_t xl_vround_wasm128(v128_t v) {",
    "    v128_t h = wasm_v128_or(wasm_v128_and(v, wasm_i32x4_splat((int)0x80000000u)),",
    "                            wasm_f32x4_splat(0.5f));",
    "    return wasm_f32x4_trunc(wasm_f32x4_add(v, h));",
    "}",
    "#endif",
]

# lanes per vector register for the f32/i32 element types
VLANES = {"avx512": 16, "avx2": 8, "neon": 4, "wasm128": 4}


class Codegen:
    def __init__(self, prog: Program, checker: Checker):
        self.prog = prog
        self.ck = checker
        self.lines: list[str] = []
        self.ind = 0
        self.used = collect_names(prog)
        self.fn_attrs: dict[str, Any] = {}
        self.used_stream = False
        self.simd = False  # some loop was vectorized: emit the SIMD preamble
        self._in_parallel_det = False
        self._freivalds_info: Optional[tuple[str, str, str, int, int, int]] = None
        self._fn_ret = Type("void")
        self._kulisch_accs: dict[str, tuple[str, str]] = {}
        self._kulisch_declared: set[str] = set()
        self._kulisch_raw_depth: int = 0
        self._ren: dict[str, str] = {}
        self.fn_facts: dict[str, dict[str, Any]] = {}
        self._cur_loops: list[dict[str, Any]] = []
        self._cur_while_loops: int = 0
        self._recording_facts: bool = True
        self.fn_asts: dict[str, Fn] = {
            d.name: d for d in prog.decls
            if isinstance(d, Fn) and not d.extern and not d.generics
        }
        self.pure_u8_f32: set[str] = {
            name for name, fn in self.fn_asts.items() if self._is_pure_u8_f32(fn)
        }

    def _record_loop(self, entry: dict[str, Any]) -> None:
        if self._recording_facts:
            self._cur_loops.append(entry)

    def _is_pure_expr(self, e: Optional[Node], seen_calls: Optional[set[str]] = None) -> bool:
        if e is None:
            return True
        if isinstance(e, (Num, BoolLit, StrLit, Ident)):
            return True
        if isinstance(e, (Cast, Un, AddrOf)):
            return self._is_pure_expr(e.expr, seen_calls)
        if isinstance(e, Bin):
            return self._is_pure_expr(e.left, seen_calls) and self._is_pure_expr(e.right, seen_calls)
        if isinstance(e, Ternary):
            return (self._is_pure_expr(e.cond, seen_calls)
                    and self._is_pure_expr(e.a, seen_calls)
                    and self._is_pure_expr(e.b, seen_calls))
        if isinstance(e, Index):
            return self._is_pure_expr(e.base, seen_calls) and all(
                self._is_pure_expr(x, seen_calls) for x in e.indices)
        if isinstance(e, Field):
            return self._is_pure_expr(e.base, seen_calls)
        if isinstance(e, Call):
            if e.name in STR_FNS or e.name in HEAP_FNS or e.name in ("print", "newline"):
                return False
            if e.name in self.ck.fns:
                return False  # keep conservative on interprocedural calls
            return all(self._is_pure_expr(a, seen_calls) for a in e.args)
        return False

    def _is_pure_block(self, b: Block, locals_: set[str]) -> bool:
        cur = set(locals_)
        for st in b.stmts:
            if isinstance(st, Let):
                if not self._is_pure_expr(st.expr):
                    return False
                cur.add(st.name)
            elif isinstance(st, Assign):
                t = st.target
                while isinstance(t, (Index, Field)):
                    t = t.base
                if not isinstance(t, Ident) or t.name not in cur:
                    return False
                if not self._is_pure_expr(st.expr):
                    return False
            elif isinstance(st, If):
                if not self._is_pure_expr(st.cond) or not self._is_pure_block(st.then, cur):
                    return False
                if st.otherwise is not None:
                    if isinstance(st.otherwise, If):
                        if not self._is_pure_block(Block([st.otherwise]), cur):
                            return False
                    elif not self._is_pure_block(st.otherwise, cur):
                        return False
            elif isinstance(st, (While, For)):
                return False
            elif isinstance(st, Return):
                if not self._is_pure_expr(st.expr):
                    return False
            elif isinstance(st, (Break, Continue)):
                continue
            elif isinstance(st, ExprStmt):
                if not self._is_pure_expr(st.expr):
                    return False
            else:
                return False
        return True

    def _is_pure_u8_f32(self, fn: Fn) -> bool:
        sig = self.ck.fns.get(fn.name)
        if sig is None:
            return False
        params, ret = sig
        if len(params) != 1:
            return False
        pt = params[0][1]
        if pt.base != "u8" or pt.is_array or pt.ptr:
            return False
        if ret.base != "f32" or ret.is_array or ret.ptr:
            return False
        return self._is_pure_block(fn.body, {params[0][0]})

    def fresh(self, base: str) -> str:
        """A temporary name that cannot collide with a user identifier."""
        name, k = base, 0
        while name in self.used:
            k += 1
            name = f"{base}_{k}"
        self.used.add(name)
        return name

    def emit(self, s: str = "") -> None:
        self.lines.append("    " * self.ind + s)

    def ctype(self, t: Type) -> str:
        if t.base in CTYPE:
            base = CTYPE[t.base]
        elif t.base in self.ck.structs:
            base = t.base
        else:
            raise XLError(f"codegen: unknown type {t.base!r}")
        return base + (" *" if t.ptr else "")

    def is_struct_value(self, t: Type) -> bool:
        return not t.ptr and not t.dims and t.base in self.ck.structs

    def param_decl(self, name: str, t: Type, restrict: bool = True) -> str:
        r = "restrict " if restrict else ""
        if t.is_array:
            # a view (&T[N]) is already one pointer: `T *restrict name`
            return f"{self.ctype(t)}{r}{name}" if t.ptr else f"{self.ctype(t)} *{r}{name}"
        return f"{self.ctype(t)} {name}"

    def gen_struct(self, d: StructDecl) -> list[str]:
        # @packed: zero padding bytes between fields.
        if d.packed:
            fmt_comment = f" /* @packed(\"{d.pack_fmt}\") */" if d.pack_fmt else ""
            lines = [f"typedef struct __attribute__((packed)) {d.name} {{{fmt_comment}"]
            for fname, ft in self.ck.structs[d.name].items():
                if ft.is_array:
                    lines.append(f"    {self.ctype(ft)} {fname}[{ft.flat}];")
                else:
                    lines.append(f"    {self.ctype(ft)} {fname};")
            lines.append(f"}} {d.name};")
            return lines
        # @align(n): every field array is n-aligned, so a struct of arrays is a
        # flat SoA block whose each plane starts on its own cache line. The
        # typedef inherits the alignment, so plain locals are aligned too -
        # no heap allocation is needed.
        attr = f" __attribute__((aligned({d.align})))" if d.align else ""
        lines: list[str] = []
        if d.soa:
            up = d.name.upper()
            lines.append(f"#define XL_SOA_{up}_ROWS {d.soa_rows}u")
            lines.append(f"#define XL_SOA_{up}_ALIGN {d.soa_align}u")
            lines.append(f"typedef struct {d.name} {{ /* @soa(align={d.soa_align}, rows={d.soa_rows}) */")
        else:
            lines.append(f"typedef struct {d.name} {{")
        for fname, ft in self.ck.structs[d.name].items():
            if ft.is_array:
                lines.append(f"    {self.ctype(ft)} {fname}[{ft.flat}]{attr};")
            else:
                lines.append(f"    {self.ctype(ft)} {fname}{attr};")
        lines.append(f"}} {d.name};")
        return lines

    def spec_name(self, fn: Fn, binds: dict[str, int]) -> str:
        """Deterministic C name for one instantiation: `sum__gen_S4`."""
        return fn.name + "__gen_" + "_".join(f"{g}{binds[g]}" for g in fn.generics)

    def specializations(self) -> list[tuple[Fn, dict[str, int], str,
                                           list[tuple[str, Type]], Type]]:
        """Every discovered instantiation, grouped by function then shape."""
        out = []
        for fn in self.prog.decls:
            if not (isinstance(fn, Fn) and fn.generics):
                continue
            entries = sorted(
                ((k, sig) for k, sig in self.ck.instances.items() if k[0] == fn.name),
                key=lambda kv: kv[0][1])
            for key, sig in entries:
                binds = dict(zip(fn.generics, key[1]))
                out.append((fn, binds, self.spec_name(fn, binds), sig[0], sig[1]))
        return out

    def generate(self) -> str:
        # function bodies first: vectorizing a loop sets self.simd, which
        # decides whether the SIMD preamble is needed at the top of the file
        fns: list[str] = []
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                fns.extend(self.gen_fn(d))
                fns.append("")
        out = ["/* generated by xlc - do not edit */",
               '#include "xl_runtime.h"']
        if self.simd:
            out.extend(SIMD_PREAMBLE)
        if getattr(self, "certs", None):
            out.append(emit_cert_c(self.certs, cuda=False))
        out.append("")
        # record types first: parameters, returns and locals may use them
        for d in self.prog.decls:
            if isinstance(d, StructDecl):
                out.extend(self.gen_struct(d))
                out.append("")
        # extern declarations are emitted verbatim: they name C symbols
        for d in self.prog.decls:
            if isinstance(d, Fn) and d.extern:
                params, ret = self.ck.fns[d.name]
                sig = ", ".join(
                    self.param_decl(n, t, restrict=False) for n, t in params) or "void"
                out.append(f"extern {self.ctype(ret)} {d.name}({sig});")
        specs = self.specializations()
        # `xl_<name>__gen_...` is reserved for monomorphized bodies
        clash = ({s[2] for s in specs} &
                 (set(self.ck.fns) | set(self.ck.gfns)))
        if clash:
            raise XLError(
                f"function name {sorted(clash)[0]!r} collides with a generated "
                f"generic specialization (the `__gen_` suffix is reserved)")
        # forward declarations
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                params, ret = self.ck.fns[d.name]
                sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
                quals = "XL_EXPORT " if ("export" in d.attrs or "prop" in d.attrs) else "static inline "
                out.append(f"{quals}{self.ctype(ret)} xl_{d.name}({sig});")
        for fn, _, name, params, ret in specs:
            sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
            quals = "XL_EXPORT " if "export" in fn.attrs else "static inline "
            out.append(f"{quals}{self.ctype(ret)} xl_{name}({sig});")
        out.append("")
        out.extend(fns)
        for fn, binds, name, _, _ in specs:
            # re-check so the AST carries this instantiation's concrete types
            params, ret = self.ck.recheck_instance(fn, binds)
            old = self.ck.genv
            self.ck.genv = dict(binds)
            try:
                out.extend(self.gen_fn(fn, cname=name, params=params, ret=ret))
            finally:
                self.ck.genv = old
            out.append("")
        return "\n".join(out) + "\n"

    def _freivalds_spec(self, fn: Fn, params: list[tuple[str, Type]]) -> Optional[tuple[str, str, str, int, int, int]]:
        if "verify_freivalds" not in fn.attrs:
            return None
        f32_2d = [(n, t) for n, t in params if t.is_array and t.base == "f32" and len(t.dims) == 2]
        if len(f32_2d) < 3:
            raise XLError("@verify_freivalds requires 3 2-D f32 tensor parameters (C, A, B)", fn.line, fn.col)
        (cn, ct), (an, at), (bn, bt) = f32_2d[0], f32_2d[1], f32_2d[2]
        args = fn.attrs["verify_freivalds"]
        if len(args) == 3:
            m = self.ck.eval_const(args[0])
            k = self.ck.eval_const(args[1])
            n = self.ck.eval_const(args[2])
        else:
            m, n = ct.dims
            m2, k = at.dims
            k2, n2 = bt.dims
            if m != m2 or k != k2 or n != n2:
                raise XLError(
                    f"@verify_freivalds shape mismatch: C[{m},{n}] vs A[{m2},{k}] * B[{k2},{n2}]",
                    fn.line, fn.col,
                )
        if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (m, k, n)):
            raise XLError("@verify_freivalds dimensions must be positive integers", fn.line, fn.col)
        return (cn, an, bn, m, k, n)

    def _persistent_deadline(self, fn: Fn) -> Optional[float]:
        if "persistent" not in fn.attrs:
            return None
        args = fn.attrs["persistent"]
        if len(args) == 0:
            return 86400.0
        val = self.ck.eval_const(args[0])
        if not isinstance(val, (int, float)) or isinstance(val, bool) or float(val) <= 0.0:
            raise XLError("@persistent deadline_s must be a positive number", fn.line, fn.col)
        return float(val)

    def _packed_fmt(self, fn: Fn) -> Optional[str]:
        if "packed" not in fn.attrs:
            return None
        args = fn.attrs["packed"]
        if not args:
            return "raw"
        return args[0].value

    def _warp_reduce_width(self, fn: Fn) -> Optional[int]:
        if "warp_reduce" not in fn.attrs:
            return None
        args = fn.attrs["warp_reduce"]
        if not args:
            return 32
        return int(self.ck.eval_const(args[0]))

    def _walk_stmts(self, b: Block):
        for s in b.stmts:
            yield s
            if isinstance(s, (For, While)):
                yield from self._walk_stmts(s.body)
            elif isinstance(s, If):
                yield from self._walk_stmts(s.then)
                if s.otherwise is not None:
                    ob = s.otherwise if isinstance(s.otherwise, Block) else Block([s.otherwise])
                    yield from self._walk_stmts(ob)

    def _match_kulisch_update(self, s: Assign) -> Optional[tuple[str, str, Node]]:
        """Return (acc_name, sign '+'/'-', rhs_expr) if `s` is an additive update."""
        if not isinstance(s.target, Ident):
            return None
        name = s.target.name
        if s.op == "+=":
            return (name, "+", s.expr)
        if s.op == "-=":
            return (name, "-", s.expr)
        if s.op == "=" and isinstance(s.expr, Bin):
            if s.expr.op == "+":
                if isinstance(s.expr.left, Ident) and s.expr.left.name == name:
                    return (name, "+", s.expr.right)
                if isinstance(s.expr.right, Ident) and s.expr.right.name == name:
                    return (name, "+", s.expr.left)
            elif s.expr.op == "-":
                if isinstance(s.expr.left, Ident) and s.expr.left.name == name:
                    return (name, "-", s.expr.right)
        return None

    def _has_addr_of(self, node: Any, name: str) -> bool:
        if isinstance(node, AddrOf):
            if isinstance(node.expr, Ident) and node.expr.name == name:
                return True
        if isinstance(node, Node):
            for v in vars(node).values():
                if self._has_addr_of(v, name):
                    return True
        elif isinstance(node, (list, tuple)):
            for v in node:
                if self._has_addr_of(v, name):
                    return True
        return False

    def _find_kulisch_accs(self, fn: Fn) -> dict[str, tuple[str, str]]:
        """Find local scalar f32/f64 variables updated additively inside @kulisch fn."""
        if "kulisch" not in fn.attrs:
            return {}
        declared: dict[str, str] = {}
        updated: set[str] = set()
        for s in self._walk_stmts(fn.body):
            if isinstance(s, Let):
                t = (self.ck.resolve(s.type_ref) if s.type_ref is not None
                     else (s.expr.ty if s.expr is not None else None))
                if t is not None and not t.is_array and not t.ptr and t.base in ("f32", "f64"):
                    declared[s.name] = t.base
            elif isinstance(s, Assign):
                m = self._match_kulisch_update(s)
                if m is not None:
                    updated.add(m[0])
        out: dict[str, tuple[str, str]] = {}
        for name in sorted(updated & set(declared)):
            if self._has_addr_of(fn.body, name):
                continue
            out[name] = (declared[name], self.fresh(f"{name}_kc"))
        return out

    def _block_updates_kulisch(self, b: Block) -> bool:
        if not self._kulisch_accs:
            return False
        for s in self._walk_stmts(b):
            if isinstance(s, Assign) and isinstance(s.target, Ident) and s.target.name in self._kulisch_accs:
                return True
        return False

    def _emit_kulisch_update(self, name: str, sign: str, rhs: Node) -> None:
        base, kc = self._kulisch_accs[name]
        # Avoid expanding `name` if it somehow appears on RHS; for regular terms
        # we read `(v + v_kc)` normally.
        if isinstance(rhs, Bin) and rhs.op == "*":
            a_str = self.expr(rhs.left)
            b_str = self.expr(rhs.right)
            if sign == "-":
                a_str = f"-({a_str})"
            self.emit(f"xl_kulisch_fma_{base}(&{name}, &{kc}, {a_str}, {b_str});")
        else:
            r_str = self.expr(rhs)
            if sign == "-":
                r_str = f"-({r_str})"
            self.emit(f"xl_kulisch_add_{base}(&{name}, &{kc}, {r_str});")

    def _match_warp_reduce_loop(self, s: For, env: dict[str, Type]) -> Optional[dict[str, Any]]:
        if not (isinstance(s.start, Num) and not num_is_float(s.start.raw)
                and int(s.start.raw, 0) == 0):
            return None
        if len(s.body.stmts) != 1:
            return None
        st = s.body.stmts[0]
        if isinstance(st, Assign):
            m = self._match_kulisch_update(st)
            if m is not None and m[1] == "+":
                acc, _, rhs = m
                at = env.get(acc)
                if at is not None and not at.is_array and not at.ptr and at.base in ("f32", "f64"):
                    if acc not in collect_names(rhs):
                        return {"kind": "sum", "acc": acc, "base": at.base, "rhs": rhs}
        elif isinstance(st, If) and st.otherwise is None and len(st.then.stmts) == 1:
            c = st.cond
            a = st.then.stmts[0]
            if (isinstance(c, Bin) and c.op == ">" and isinstance(c.right, Ident)
                    and isinstance(a, Assign) and a.op == "="
                    and isinstance(a.target, Ident) and a.target.name == c.right.name
                    and a.expr == c.left):
                acc = c.right.name
                at = env.get(acc)
                if at is not None and not at.is_array and not at.ptr and at.base in ("f32", "f64"):
                    if acc not in collect_names(c.left):
                        return {"kind": "max", "acc": acc, "base": at.base, "rhs": c.left}
        return None

    def gen_warp_reduce_for(self, s: For, env: dict[str, Type]) -> bool:
        width = int(self.ck.eval_const(self.fn_attrs["warp_reduce"][0])) if self.fn_attrs.get("warp_reduce") else 32
        info = self._match_warp_reduce_loop(s, env)
        if info is None:
            return False
        var = s.var
        acc = info["acc"]
        base = info["base"]
        ct = "double" if base == "f64" else "float"
        rhs = info["rhs"]
        use_k = acc in self._kulisch_accs and info["kind"] == "sum"
        end = self.fresh("_wend")
        wn = self.fresh("_wn")
        buf = self.fresh("_wbuf")
        wl = self.fresh("_wl")
        ws = self.fresh("_ws")
        self.emit(f"const size_t {end} = (size_t)({self.expr(s.end)});")
        self.emit(f"/* @warp_reduce({width}): deterministic {width}-lane chunked tree reduction */")
        self.emit("{")
        self.ind += 1
        self.emit(f"size_t {var} = 0;")
        self.emit(f"const size_t {wn} = ({end} / (size_t){width}) * (size_t){width};")
        self.emit(f"for (; {var} < {wn}; {var} += (size_t){width}) {{")
        self.ind += 1
        self.emit(f"{ct} {buf}[{width}];")
        if use_k:
            kbuf = self.fresh("_wkc")
            self.emit(f"{ct} {kbuf}[{width}];")
        self.emit(f"for (size_t {wl} = 0; {wl} < (size_t){width}; ++{wl}) {{")
        self.ind += 1
        sub_env = dict(env)
        sub_env[var] = Type("usize")
        iv = self.fresh("_wi")
        sub_env[iv] = Type("usize")
        rhs_sub = _subst_ident(rhs, var, iv)
        self.emit(f"size_t {iv} = {var} + {wl};")
        if use_k:
            self.emit(f"{buf}[{wl}] = ({ct})0; {kbuf}[{wl}] = ({ct})0;")
            if isinstance(rhs_sub, Bin) and rhs_sub.op == "*":
                self.emit(
                    f"xl_kulisch_fma_{base}(&{buf}[{wl}], &{kbuf}[{wl}], "
                    f"{self.expr(rhs_sub.left)}, {self.expr(rhs_sub.right)});"
                )
            else:
                self.emit(f"xl_kulisch_add_{base}(&{buf}[{wl}], &{kbuf}[{wl}], {self.expr(rhs_sub)});")
        else:
            self.emit(f"{buf}[{wl}] = ({ct})({self.expr(rhs_sub)});")
        self.ind -= 1
        self.emit("}")
        self.emit(f"for (size_t {ws} = (size_t){width >> 1}; {ws} > 0; {ws} >>= 1) {{")
        self.ind += 1
        self.emit(f"for (size_t {wl} = 0; {wl} < {ws}; ++{wl}) {{")
        self.ind += 1
        if info["kind"] == "sum":
            if use_k:
                self.emit(
                    f"xl_kulisch_combine_{base}(&{buf}[{wl}], &{kbuf}[{wl}], "
                    f"{buf}[{wl} + {ws}], {kbuf}[{wl} + {ws}]);"
                )
            else:
                self.emit(f"{buf}[{wl}] += {buf}[{wl} + {ws}];")
        else:
            self.emit(f"if ({buf}[{wl} + {ws}] > {buf}[{wl}]) {buf}[{wl}] = {buf}[{wl} + {ws}];")
        self.ind -= 1
        self.emit("}")
        self.ind -= 1
        self.emit("}")
        if use_k:
            _, kc = self._kulisch_accs[acc]
            self.emit(f"xl_kulisch_combine_{base}(&{acc}, &{kc}, {buf}[0], {kbuf}[0]);")
        elif info["kind"] == "sum":
            self.emit(f"{acc} += {buf}[0];")
        else:
            self.emit(f"if ({buf}[0] > {acc}) {acc} = {buf}[0];")
        self.ind -= 1
        self.emit("}")
        self.emit(f"for (; {var} < {end}; ++{var}) {{")
        self.ind += 1
        if use_k:
            self._emit_kulisch_update(acc, "+", rhs)
        elif info["kind"] == "sum":
            self.emit(f"{acc} += ({ct})({self.expr(rhs)});")
        else:
            tv = self.fresh("_wt")
            self.emit(f"{ct} {tv} = ({ct})({self.expr(rhs)});")
            self.emit(f"if ({tv} > {acc}) {acc} = {tv};")
        self.ind -= 1
        self.emit("}")
        self.ind -= 1
        self.emit("}")
        return True

    def _emit_freivalds_check(self) -> None:
        if self._freivalds_info is None:
            return
        cn, an, bn, m, k, n = self._freivalds_info
        self.emit(f"xl_freivalds_verify_f32({cn}, {an}, {bn}, {m}, {k}, {n}, 2, 2e-6f);")

    def gen_fn(self, fn: Fn, cname: Optional[str] = None,
               params: Optional[list[tuple[str, Type]]] = None,
               ret: Optional[Type] = None) -> list[str]:
        self.lines = []
        self.ind = 0
        if params is None or ret is None:
            params, ret = self.ck.fns[fn.name]
        name = cname or fn.name
        deadline = self._persistent_deadline(fn)
        if deadline is not None:
            self.emit(f"#define XL_PERSISTENT_{name.upper()}_DEADLINE_S {deadline:.6g}")
        pfmt = self._packed_fmt(fn)
        if pfmt is not None:
            self.emit(f'#define XL_PACKED_{name.upper()}_FMT "{pfmt}"')
        wwidth = self._warp_reduce_width(fn)
        if wwidth is not None:
            self.emit(f"#define XL_WARP_REDUCE_{name.upper()}_WIDTH {wwidth}")
        if "pure" in fn.attrs:
            self.emit("/* @pure: zero-io zero-alloc */")
        elif "no_alloc" in fn.attrs and "no_io" in fn.attrs:
            self.emit("/* @no_alloc @no_io: zero-io zero-alloc */")
        elif "no_alloc" in fn.attrs:
            self.emit("/* @no_alloc: zero-heap-alloc */")
        elif "no_io" in fn.attrs:
            self.emit("/* @no_io: zero-io */")
        sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
        is_c_export = "export" in fn.attrs or ("prop" in fn.attrs and not isinstance(self, WasmCodegen))
        quals = "XL_EXPORT " if is_c_export else "static inline "
        self.emit(f"{quals}{self.ctype(ret)} xl_{name}({sig}) {{")
        self.ind += 1
        env = {n: t for n, t in params}
        self.fn_attrs = fn.attrs
        self.used_stream = False
        self._in_parallel_det = False
        self._freivalds_info = self._freivalds_spec(fn, params)
        self._fn_ret = ret
        self._kulisch_accs = self._find_kulisch_accs(fn)
        self._kulisch_declared = set()
        self._kulisch_raw_depth = 0
        self._cur_loops = []
        self._cur_while_loops = 0
        self._recording_facts = True
        self.gen_block(fn.body, env, top=True)
        if self.used_stream:
            # non-temporal stores are unordered until fenced: make every write
            # visible before the function returns
            self.emit("#if defined(__AVX2__) || defined(__AVX512F__)")
            self.emit("_mm_sfence();")
            self.emit("#endif")
        if ret.base == "void" and self._freivalds_info is not None:
            self._emit_freivalds_check()
        self._freivalds_info = None
        self._kulisch_accs = {}
        self._kulisch_declared = set()
        self.ind -= 1
        self.emit("}")

        eff = self.ck.fn_effects.get(fn.name, {})
        vec_loops = sum(1 for lp in self._cur_loops if lp.get("vectorized"))
        scalar_loops = len(self._cur_loops) - vec_loops
        max_lanes = 0
        isa_set: set[str] = set()
        for lp in self._cur_loops:
            for isa_name, isa_info in lp.get("isas", {}).items():
                isa_set.add(isa_name)
                lanes = int(isa_info.get("lanes", 0))
                if lanes > max_lanes:
                    max_lanes = lanes
        body_text = "\n".join(self.lines)
        declared_caps = sorted(
            a for a in ("pure", "no_alloc", "no_io") if a in fn.attrs
        )
        self.fn_facts[name] = {
            "name": name,
            "c_symbol": f"xl_{name}",
            "exported": "export" in fn.attrs,
            "is_prop": "prop" in fn.attrs,
            "line": getattr(fn, "line", 0),
            "module": (
                os.path.splitext(os.path.basename(fn.file))[0]
                if getattr(fn, "file", None) else None
            ),
            "attrs": sorted(fn.attrs.keys()),
            "capabilities": {
                "declared": declared_caps,
                "inferred_zero_alloc": bool(eff.get("inferred_zero_alloc", True)),
                "inferred_zero_io": bool(eff.get("inferred_zero_io", True)),
                "inferred_pure": bool(eff.get("inferred_pure", True)),
            },
            "allocates": eff.get("alloc_calls", []),
            "io": eff.get("io_calls", []),
            "extern_calls": eff.get("extern_calls", []),
            "calls": eff.get("direct_calls", []),
            "transitive_calls": eff.get("transitive_calls", []),
            "simd": {
                "vectorized_loops": vec_loops,
                "scalar_loops": scalar_loops,
                "total_for_loops": len(self._cur_loops),
                "while_loops": self._cur_while_loops,
                "max_lanes": max_lanes,
                "isas": sorted(isa_set),
                "used_stream_stores": bool(self.used_stream),
            },
            "loops": list(self._cur_loops),
            "c_lines": len(self.lines),
            "c_bytes": len(body_text.encode("utf-8")),
        }
        return self.lines

    def gen_block(self, b: Block, env: dict[str, Type], top: bool = False) -> None:
        for s in b.stmts:
            self.gen_stmt(s, env)

    def gen_stmt(self, s: Node, env: dict[str, Type]) -> None:
        if isinstance(s, Let):
            t = self.ck.resolve(s.type_ref) if s.type_ref is not None else s.expr.ty  # type: ignore[union-attr]
            env[s.name] = t
            if t.is_array:
                if t.ptr:
                    # a view is already one pointer, not an array to copy
                    init = self.expr(s.expr) if s.expr is not None else "0"
                    self.emit(f"{self.ctype(t)} {s.name} = {init};")
                elif isinstance(s.expr, ArrayLit):
                    vals = ", ".join(self.expr(el) for el in s.expr.elems)
                    self.emit(f"{self.ctype(t)} {s.name}[{t.flat}] = {{{vals}}};")
                elif s.expr is not None and s.expr.ty is not None and s.expr.ty.is_array:
                    self.emit(f"{self.ctype(t)} {s.name}[{t.flat}];")
                    self.emit(f"memcpy({s.name}, {self.expr(s.expr)}, sizeof({s.name}));")
                elif s.expr is not None and not self.is_zero(s.expr):
                    self.emit(f"{self.ctype(t)} {s.name}[{t.flat}];")
                    k = self.fresh("_i")
                    val = self.expr(s.expr)
                    if isinstance(s.expr, (Num, BoolLit, Ident)):
                        self.emit(f"for (size_t {k} = 0; {k} < {t.flat}; ++{k}) {s.name}[{k}] = {val};")
                    else:
                        # evaluate the fill once, not once per element
                        v = self.fresh("_fill")
                        self.emit(f"{self.ctype(t)} {v} = {val};")
                        self.emit(f"for (size_t {k} = 0; {k} < {t.flat}; ++{k}) {s.name}[{k}] = {v};")
                else:
                    self.emit(f"{self.ctype(t)} {s.name}[{t.flat}] = {{0}};")
            else:
                if s.expr is None:
                    init = "{0}" if self.is_struct_value(t) or is_str(t) else "0"
                    self.emit(f"{self.ctype(t)} {s.name} = {init};")
                else:
                    self.emit(f"{self.ctype(t)} {s.name} = {self.expr(s.expr)};")
                if s.name in self._kulisch_accs:
                    _, kc = self._kulisch_accs[s.name]
                    self.emit(f"{self.ctype(t)} {kc} = ({self.ctype(t)})0;")
                    self._kulisch_declared.add(s.name)
            return
        if isinstance(s, Assign):
            if (isinstance(s.target, Ident) and s.target.name in self._kulisch_accs
                    and s.target.name in self._kulisch_declared
                    and s.target.name not in getattr(self, "_ren", {})):
                m = self._match_kulisch_update(s)
                if m is not None and m[0] not in collect_names(m[2]):
                    self._emit_kulisch_update(m[0], m[1], m[2])
                    return
                if s.op == "=":
                    _, kc = self._kulisch_accs[s.target.name]
                    ct = self.ctype(Type(self._kulisch_accs[s.target.name][0]))
                    rhs_s = self.expr(s.expr)
                    self.emit(f"{s.target.name} = {rhs_s}; {kc} = ({ct})0;")
                    return
            lhs = self.expr(s.target)
            self.emit(f"{lhs} {s.op} {self.expr(s.expr)};")
            return
        if isinstance(s, For):
            zf = self.zero_fill(s)
            if zf is not None:
                addr, bt, count = zf
                tmp = self.fresh("_z")
                self.emit(f"{self.ctype(bt)} *{tmp} = {addr};")
                self.emit(f"memset({tmp}, 0, (size_t){count} * sizeof(*{tmp}));")
                self._record_loop({
                    "line": getattr(s, "line", 0),
                    "var": s.var,
                    "vectorized": False,
                    "lowering": "memset_zero",
                    "isas": {},
                })
                return
            if "parallel_det" in self.fn_attrs and not self._in_parallel_det:
                if self.gen_parallel_det_for(s, env):
                    return
            if "warp_reduce" in self.fn_attrs:
                if self.gen_warp_reduce_for(s, env):
                    self._record_loop({
                        "line": getattr(s, "line", 0),
                        "var": s.var,
                        "vectorized": False,
                        "lowering": "warp_reduce",
                        "isas": {},
                    })
                    return
            if self.gen_ternlog_vec_for(s, env):
                return
            kulisch_blocked = self._block_updates_kulisch(s.body)
            if not kulisch_blocked and self.gen_vec_for(s, env):
                return
            if self.gen_guarded_call_for(s, env):
                return
            if kulisch_blocked:
                scalar_reason = "kulisch_accumulator"
            elif not (isinstance(s.start, Num) and not num_is_float(s.start.raw)
                      and int(s.start.raw, 0) == 0):
                scalar_reason = "nonzero_start"
            else:
                ce = self._const_int_or_none(s.end)
                scalar_reason = "non_positive_bound" if (ce is not None and ce <= 0) else "not_vectorizable_body"
            self._record_loop({
                "line": getattr(s, "line", 0),
                "var": s.var,
                "vectorized": False,
                "lowering": "scalar",
                "reason": scalar_reason,
                "isas": {},
            })
            v = s.var
            end = self.fresh("_end")
            # hoist the end bound: it must be evaluated once, not per iteration
            self.emit(f"const size_t {end} = (size_t)({self.expr(s.end)});")
            self.emit(f"for (size_t {v} = (size_t)({self.expr(s.start)}); {v} < {end}; ++{v}) {{")
            self.ind += 1
            inner = dict(env)
            inner[v] = Type("usize")
            self.gen_block(s.body, inner)
            self.ind -= 1
            self.emit("}")
            return
        if isinstance(s, While):
            if self._recording_facts:
                self._cur_while_loops += 1
            self.emit(f"while ({self.expr(s.cond)}) {{")
            self.ind += 1
            self.gen_block(s.body, dict(env))
            self.ind -= 1
            self.emit("}")
            return
        if isinstance(s, If):
            self.emit(f"if ({self.expr(s.cond)}) {{")
            self.ind += 1
            self.gen_block(s.then, dict(env))
            self.ind -= 1
            if s.otherwise is not None:
                if isinstance(s.otherwise, If):
                    self.emit("} else {")
                    self.gen_else_if(s.otherwise, env)
                else:
                    self.emit("} else {")
                    self.gen_block(s.otherwise, dict(env))
            self.emit("}")
            return
        if isinstance(s, Return):
            if self._freivalds_info is not None:
                if s.expr is not None:
                    rv = self.fresh("_fv_ret")
                    self.emit(f"{self.ctype(self._fn_ret)} {rv} = {self.expr(s.expr)};")
                    self._emit_freivalds_check()
                    self.emit(f"return {rv};")
                else:
                    self._emit_freivalds_check()
                    self.emit("return;")
                return
            self.emit("return" + (f" {self.expr(s.expr)}" if s.expr else "") + ";")
            return
        if isinstance(s, Break):
            self.emit("break;")
            return
        if isinstance(s, Continue):
            self.emit("continue;")
            return
        if isinstance(s, ExprStmt):
            self.emit(f"{self.expr(s.expr)};")
            return
        raise XLError(f"codegen: unhandled {type(s).__name__}")

    def gen_else_if(self, s: If, env: dict[str, Type]) -> None:
        self.ind += 1
        self.emit(f"if ({self.expr(s.cond)}) {{")
        self.ind += 1
        self.gen_block(s.then, dict(env))
        self.ind -= 1
        if s.otherwise is not None:
            if isinstance(s.otherwise, If):
                self.emit("} else {")
                self.gen_else_if(s.otherwise, env)
            else:
                self.emit("} else {")
                self.ind += 1
                self.gen_block(s.otherwise, dict(env))
                self.ind -= 1
        self.emit("}")
        self.ind -= 1

    # ------------------------------------------------------------------
    # SIMD codegen
    #
    # A loop is vectorized when its whole body is one of a few recognized
    # patterns: a reduction (acc += f(i)), a running max (if f(i) > m), or a
    # store (out[idx] = f(i)), where f is built from loads at `... + i`,
    # scalars and elementwise ops. The vector loop keeps the original scalar
    # body as its tail, and the whole thing is guarded, so an unsupported ISA
    # gets exactly the code it got before.
    # ------------------------------------------------------------------

    def vtype(self, isa: str, kind: str) -> str:
        if isa == "avx512":
            return {"f32": "__m512", "i32": "__m512i"}[kind]
        if isa == "avx2":
            return {"f32": "__m256", "i32": "__m256i"}[kind]
        if isa == "wasm128":
            return "v128_t"
        return {"f32": "float32x4_t", "i32": "int32x4_t"}[kind]

    def vset1(self, isa: str, kind: str, s: str) -> str:
        if isa == "avx512":
            return f"_mm512_set1_ps({s})" if kind == "f32" else f"_mm512_set1_epi32({s})"
        if isa == "avx2":
            return f"_mm256_set1_ps({s})" if kind == "f32" else f"_mm256_set1_epi32({s})"
        if isa == "wasm128":
            return f"wasm_f32x4_splat({s})" if kind == "f32" else f"wasm_i32x4_splat({s})"
        return f"vdupq_n_f32({s})" if kind == "f32" else f"vdupq_n_s32({s})"

    def vbin(self, isa: str, op: str, kind: str, a: str, b: str) -> Optional[str]:
        if kind == "f32":
            if isa == "avx512":
                ops = {"+": "_mm512_add_ps", "-": "_mm512_sub_ps",
                       "*": "_mm512_mul_ps", "/": "_mm512_div_ps"}
            elif isa == "avx2":
                ops = {"+": "_mm256_add_ps", "-": "_mm256_sub_ps",
                       "*": "_mm256_mul_ps", "/": "_mm256_div_ps"}
            elif isa == "wasm128":
                ops = {"+": "wasm_f32x4_add", "-": "wasm_f32x4_sub",
                       "*": "wasm_f32x4_mul", "/": "wasm_f32x4_div"}
            else:
                ops = {"+": "vaddq_f32", "-": "vsubq_f32",
                       "*": "vmulq_f32", "/": "vdivq_f32"}
            fn = ops.get(op)
            return f"{fn}({a}, {b})" if fn else None
        if op in ("+", "-"):
            if isa == "avx512":
                fn = "_mm512_add_epi32" if op == "+" else "_mm512_sub_epi32"
            elif isa == "avx2":
                fn = "_mm256_add_epi32" if op == "+" else "_mm256_sub_epi32"
            elif isa == "wasm128":
                fn = "wasm_i32x4_add" if op == "+" else "wasm_i32x4_sub"
            else:
                fn = "vaddq_s32" if op == "+" else "vsubq_s32"
            return f"{fn}({a}, {b})"
        return None

    def vfma(self, isa: str, a: str, b: str, c: str) -> str:
        """a * b + c using hardware FMA where available."""
        if isa == "avx512":
            return f"_mm512_fmadd_ps({a}, {b}, {c})"
        if isa == "avx2":
            return f"xl_vfmadd_ps_256({a}, {b}, {c})"
        if isa == "neon":
            return f"xl_vfmadd_f32({a}, {b}, {c})"
        return f"wasm_f32x4_add(wasm_f32x4_mul({a}, {b}), {c})"

    def vfmsub(self, isa: str, a: str, b: str, c: str) -> str:
        """a * b - c using hardware FMSUB where available."""
        if isa == "avx512":
            return f"_mm512_fmsub_ps({a}, {b}, {c})"
        if isa == "avx2":
            return f"xl_vfmsub_ps_256({a}, {b}, {c})"
        if isa == "neon":
            return f"xl_vfmsub_f32({a}, {b}, {c})"
        return f"wasm_f32x4_sub(wasm_f32x4_mul({a}, {b}), {c})"

    def vfnmadd(self, isa: str, a: str, b: str, c: str) -> str:
        """c - a * b using hardware FNMADD where available."""
        if isa == "avx512":
            return f"_mm512_fnmadd_ps({a}, {b}, {c})"
        if isa == "avx2":
            return f"xl_vfnmadd_ps_256({a}, {b}, {c})"
        if isa == "neon":
            return f"xl_vfnmadd_f32({a}, {b}, {c})"
        return f"wasm_f32x4_sub({c}, wasm_f32x4_mul({a}, {b}))"

    def vload(self, isa: str, kind: str, addr: str) -> str:
        if isa == "avx512":
            return (f"_mm512_loadu_ps({addr})" if kind == "f32"
                    else f"_mm512_loadu_si512((const __m512i *)({addr}))")
        if isa == "avx2":
            return (f"_mm256_loadu_ps({addr})" if kind == "f32"
                    else f"_mm256_loadu_si256((const __m256i *)({addr}))")
        if isa == "wasm128":
            return f"wasm_v128_load({addr})"
        return f"vld1q_f32({addr})" if kind == "f32" else f"vld1q_s32({addr})"

    def vstore(self, isa: str, elem: str, addr: str, v: tuple[str, str]) -> Optional[str]:
        """One vector store to `addr`, or None when the kinds do not fit."""
        kind, c = v
        # @stream: non-temporal stores for write-only output (the author
        # guarantees the destination is 32/64-byte aligned and never read back)
        stream = isa in ("avx512", "avx2") and "stream" in self.fn_attrs
        if elem == "f32" and kind == "f32":
            if stream:
                self.used_stream = True
                return (f"_mm512_stream_ps({addr}, {c});" if isa == "avx512"
                        else f"_mm256_stream_ps({addr}, {c});")
            if isa == "avx512":
                return f"_mm512_storeu_ps({addr}, {c});"
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, {c});"
            return (f"_mm256_storeu_ps({addr}, {c});" if isa == "avx2"
                    else f"vst1q_f32({addr}, {c});")
        if elem == "i32" and kind == "i32":
            if stream:
                self.used_stream = True
                return (f"_mm512_stream_si512((__m512i *)({addr}), {c});" if isa == "avx512"
                        else f"_mm256_stream_si256((__m256i *)({addr}), {c});")
            if isa == "avx512":
                return f"_mm512_storeu_si512((__m512i *)({addr}), {c});"
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, {c});"
            return (f"_mm256_storeu_si256((__m256i *)({addr}), {c});" if isa == "avx2"
                    else f"vst1q_s32({addr}, {c});")
        if elem == "i8" and kind in ("i8", "i32"):
            c = v[1]
            if isa == "avx512":
                # pure AVX-512F truncating narrow: 16 x i32 -> 16 x i8
                return f"_mm_storeu_si128((__m128i *)({addr}), _mm512_cvtepi32_epi8({c}));"
            if isa == "avx2":
                # exact C (int8_t) truncation, then a two-step pack: the lane
                # order of _mm256_packs_* would interleave, so pack the two
                # 128-bit halves explicitly instead
                return (f"{{ __m256i _w = {c}; "
                        "_w = _mm256_and_si256(_w, _mm256_set1_epi32(0xFF)); "
                        "_w = _mm256_sub_epi32(_w, _mm256_and_si256("
                        "_mm256_cmpgt_epi32(_w, _mm256_set1_epi32(127)), "
                        "_mm256_set1_epi32(256))); "
                        "__m128i _p16 = _mm_packs_epi32(_mm256_castsi256_si128(_w), "
                        "_mm256_extracti128_si256(_w, 1)); "
                        "__m128i _p8 = _mm_packs_epi16(_p16, _p16); "
                        f"_mm_storel_epi64((__m128i *)({addr}), _p8); }}")
            if isa == "wasm128":
                return (f"{{ v128_t _w = wasm_v128_and({c}, wasm_i32x4_splat(0xFF)); "
                        "_w = wasm_i32x4_sub(_w, wasm_v128_and("
                        "wasm_i32x4_gt(_w, wasm_i32x4_splat(127)), "
                        "wasm_i32x4_splat(256))); "
                        "v128_t _p16 = wasm_i16x8_narrow_i32x4(_w, _w); "
                        "v128_t _p8 = wasm_i8x16_narrow_i16x8(_p16, _p16); "
                        "int32_t _pk = wasm_i32x4_extract_lane(_p8, 0); "
                        f"memcpy({addr}, &_pk, 4); }}")
            # NEON: vmovn narrows (truncates) instead of saturating
            return (f"{{ int16x4_t _p16 = vmovn_s32({c}); "
                    "int8x8_t _p8 = vmovn_s16(vcombine_s16(_p16, _p16)); "
                    "int32_t _w = vget_lane_s32(vreinterpret_s32_s8(_p8), 0); "
                    f"memcpy({addr}, &_w, 4); }}")
        return None

    def vacc_store(self, isa: str, elem: str, addr: str,
                   v: tuple[str, str]) -> Optional[str]:
        """`dst op= v` as a vector load-op-store (element order is unchanged)."""
        kind, c = v
        if elem == "f32" and kind == "f32":
            if isa == "avx512":
                return f"_mm512_storeu_ps({addr}, _mm512_add_ps(_mm512_loadu_ps({addr}), {c}));"
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, wasm_f32x4_add(wasm_v128_load({addr}), {c}));"
            return (f"_mm256_storeu_ps({addr}, _mm256_add_ps(_mm256_loadu_ps({addr}), {c}));"
                    if isa == "avx2" else
                    f"vst1q_f32({addr}, vaddq_f32(vld1q_f32({addr}), {c}));")
        if elem == "i32" and kind == "i32":
            if isa == "avx512":
                return (f"_mm512_storeu_si512((__m512i *)({addr}), _mm512_add_epi32("
                        f"_mm512_loadu_si512((const __m512i *)({addr})), {c}));")
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, wasm_i32x4_add(wasm_v128_load({addr}), {c}));"
            return (f"_mm256_storeu_si256((__m256i *)({addr}), _mm256_add_epi32("
                    f"_mm256_loadu_si256((const __m256i *)({addr})), {c}));"
                    if isa == "avx2" else
                    f"vst1q_s32({addr}, vaddq_s32(vld1q_s32({addr}), {c}));")
        return None

    def vaddr(self, e: Index, var: str, off: str = "0") -> Optional[str]:
        """`base + ... + var (+ off)` for an index whose LAST subscript is `... + var`."""
        base_ty = e.base.ty
        if base_ty is None or not e.indices:
            return None
        last = e.indices[-1]
        sub = "0"
        if isinstance(last, Ident) and last.name == var:
            pass
        elif isinstance(last, Bin) and last.op == "+":
            left, right = last.left, last.right
            if isinstance(right, Ident) and right.name == var:
                other = left
            elif isinstance(left, Ident) and left.name == var:
                other = right
            else:
                return None
            if var in collect_names(other):
                return None
            sub = self.expr(other)
        else:
            return None
        parts = [self.expr(e.base)]
        for k, ix in enumerate(e.indices[:-1]):
            if var in collect_names(ix):
                return None
            stride = 1
            for d in base_ty.dims[k + 1:]:
                stride *= d
            idx = self.expr(ix)
            # same size_t normalization as index_parts
            if not isinstance(ix, Num) and not (ix.ty and ix.ty.base == "usize"):
                idx = f"(size_t)({idx})"
            parts.append(idx if stride == 1 else f"({idx})*{stride}")
        addr = " + ".join(parts)
        if sub != "0":
            addr = f"({addr}) + ({sub})"
        if off != "0":
            addr = f"({addr}) + ({off})"
        return f"({addr}) + {var}"

    def vexpr(self, e: Node, isa: str, vmap: dict[str, tuple[str, str]],
              var: str, off: str = "0",
              pre: Optional[list[str]] = None,
              luts: Optional[dict[str, str]] = None) -> Optional[tuple[str, str]]:
        """(kind, C expression) for a vector form of e, or None."""
        if isinstance(e, Num):
            kind = "f32" if num_is_float(e.raw) else "i32"
            return (kind, self.vset1(isa, kind, self.expr(e)))
        if isinstance(e, Ident):
            if e.name == var:
                return None  # the loop variable is not a broadcastable scalar
            if e.name in vmap:
                return vmap[e.name]
            t = e.ty
            if t is None or t.is_array or t.ptr:
                return None
            if t.base == "f32":
                return ("f32", self.vset1(isa, "f32", self.expr(e)))
            if t.base in ("i32", "usize"):
                return ("i32", self.vset1(isa, "i32", self.expr(e)))
            return None
        if isinstance(e, Un) and e.op == "-":
            v = self.vexpr(e.expr, isa, vmap, var, off, pre, luts)
            if v is None:
                return None
            z = self.vset1(isa, v[0], "0")
            return (v[0], self.vbin(isa, "-", v[0], z, v[1]))
        if isinstance(e, Bin) and e.op in ("+", "-", "*", "/"):
            if e.op in ("+", "-"):
                sub_pre: list[str] = []
                sub_luts = dict(luts) if luts is not None else None
                if isinstance(e.left, Bin) and e.left.op == "*":
                    la = self.vexpr(e.left.left, isa, vmap, var, off, sub_pre, sub_luts)
                    lb = self.vexpr(e.left.right, isa, vmap, var, off, sub_pre, sub_luts)
                    rc = self.vexpr(e.right, isa, vmap, var, off, sub_pre, sub_luts)
                    if (la is not None and lb is not None and rc is not None
                            and la[0] == "f32" and lb[0] == "f32" and rc[0] == "f32"):
                        if pre is not None:
                            pre.extend(sub_pre)
                        if luts is not None and sub_luts is not None:
                            luts.update(sub_luts)
                        fn = self.vfma if e.op == "+" else self.vfmsub
                        return ("f32", fn(isa, la[1], lb[1], rc[1]))
                sub_pre = []
                sub_luts = dict(luts) if luts is not None else None
                if isinstance(e.right, Bin) and e.right.op == "*":
                    la = self.vexpr(e.left, isa, vmap, var, off, sub_pre, sub_luts)
                    rb = self.vexpr(e.right.left, isa, vmap, var, off, sub_pre, sub_luts)
                    rc = self.vexpr(e.right.right, isa, vmap, var, off, sub_pre, sub_luts)
                    if (la is not None and rb is not None and rc is not None
                            and la[0] == "f32" and rb[0] == "f32" and rc[0] == "f32"):
                        if pre is not None:
                            pre.extend(sub_pre)
                        if luts is not None and sub_luts is not None:
                            luts.update(sub_luts)
                        fn = self.vfma if e.op == "+" else self.vfnmadd
                        return ("f32", fn(isa, rb[1], rc[1], la[1]))
            a = self.vexpr(e.left, isa, vmap, var, off, pre, luts)
            b = self.vexpr(e.right, isa, vmap, var, off, pre, luts)
            if a is None or b is None or a[0] != b[0]:
                return None
            c = self.vbin(isa, e.op, a[0], a[1], b[1])
            return (a[0], c) if c else None
        if isinstance(e, Cast):
            t = self.ck.resolve(e.type)
            v = self.vexpr(e.expr, isa, vmap, var, off, pre, luts)
            if v is None:
                return None
            kind, c = v
            if t.base == "f32":
                if kind == "f32":
                    return v
                if kind == "i32":
                    if isa == "avx512":
                        return ("f32", f"_mm512_cvtepi32_ps({c})")
                    if isa == "wasm128":
                        return ("f32", f"wasm_f32x4_convert_i32x4({c})")
                    return ("f32", f"_mm256_cvtepi32_ps({c})" if isa == "avx2"
                            else f"vcvtq_f32_s32({c})")
            if t.base == "i32":
                if kind == "i32":
                    return v
                if kind == "f32":
                    # C truncates toward zero, and all three intrinsics do too
                    if isa == "avx512":
                        return ("i32", f"_mm512_cvttps_epi32({c})")
                    if isa == "wasm128":
                        return ("i32", f"wasm_i32x4_trunc_sat_f32x4({c})")
                    return ("i32", f"_mm256_cvttps_epi32({c})" if isa == "avx2"
                            else f"vcvtq_s32_f32({c})")
            if t.base == "i8" and kind == "f32":
                # the i8 store packs from i32 (vstore); cvttps truncates like C
                if isa == "avx512":
                    return ("i32", f"_mm512_cvttps_epi32({c})")
                if isa == "wasm128":
                    return ("i32", f"wasm_i32x4_trunc_sat_f32x4({c})")
                return ("i32", f"_mm256_cvttps_epi32({c})" if isa == "avx2"
                        else f"vcvtq_s32_f32({c})")
            if t.base == "i8" and kind == "i32":
                return ("i8", c)
            return None
        if isinstance(e, Call):
            n = e.name
            if (luts is not None and pre is not None and n in self.pure_u8_f32
                    and len(e.args) == 1 and isinstance(e.args[0], Index)):
                arg_ix = e.args[0]
                if (arg_ix.ty is not None and arg_ix.ty.base == "u8"
                        and not arg_ix.ty.is_array and not arg_ix.ty.ptr):
                    addr = self.vaddr(arg_ix, var, off)
                    if addr is not None:
                        lut_var = luts.setdefault(n, self.fresh(f"_lut_{n}"))
                        lp = self.fresh("_lp")
                        lv = self.fresh("_lv")
                        pre.append(f"const uint8_t *{lp} = {addr};")
                        if isa == "avx512":
                            elems = ", ".join(f"{lut_var}[{lp}[{j}]]" for j in range(16))
                            pre.append(f"__m512 {lv} = _mm512_setr_ps({elems});")
                        elif isa == "avx2":
                            pre.append(
                                f"__m256 {lv} = _mm256_setr_ps("
                                f"{lut_var}[{lp}[0]], {lut_var}[{lp}[1]], "
                                f"{lut_var}[{lp}[2]], {lut_var}[{lp}[3]], "
                                f"{lut_var}[{lp}[4]], {lut_var}[{lp}[5]], "
                                f"{lut_var}[{lp}[6]], {lut_var}[{lp}[7]]);"
                            )
                        elif isa == "wasm128":
                            pre.append(
                                f"v128_t {lv} = wasm_f32x4_make("
                                f"{lut_var}[{lp}[0]], {lut_var}[{lp}[1]], "
                                f"{lut_var}[{lp}[2]], {lut_var}[{lp}[3]]);"
                            )
                        else:
                            la = self.fresh("_la")
                            pre.append(
                                f"float {la}[4] = {{{lut_var}[{lp}[0]], "
                                f"{lut_var}[{lp}[1]], {lut_var}[{lp}[2]], "
                                f"{lut_var}[{lp}[3]]}};"
                            )
                            pre.append(f"float32x4_t {lv} = vld1q_f32({la});")
                        return ("f32", lv)
            if n == "from_bits_f32" and len(e.args) == 1:
                sh = e.args[0]
                if (isinstance(sh, Bin) and sh.op == "<<"
                        and isinstance(sh.right, Num) and not num_is_float(sh.right.raw)
                        and int(sh.right.raw, 0) == 16
                        and isinstance(sh.left, Cast)
                        and self.ck.resolve(sh.left.type).base == "u32"
                        and isinstance(sh.left.expr, Index)):
                    ix = sh.left.expr
                    if (ix.ty is not None and ix.ty.base == "u16"
                            and not ix.ty.is_array and not ix.ty.ptr):
                        addr = self.vaddr(ix, var, off)
                        if addr is not None:
                            if isa == "avx512":
                                return ("f32",
                                        f"_mm512_castsi512_ps(_mm512_slli_epi32("
                                        f"_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)({addr}))), 16))")
                            if isa == "avx2":
                                return ("f32",
                                        f"_mm256_castsi256_ps(_mm256_slli_epi32("
                                        f"_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)({addr}))), 16))")
                            if isa == "wasm128":
                                return ("f32",
                                        f"wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(wasm_v128_load64_zero({addr})), 16)")
                            return ("f32",
                                    f"vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16({addr})), 16))")
            if n in self.ck.fns:
                return None
            args = [self.vexpr(a, isa, vmap, var, off, pre, luts) for a in e.args]
            if any(a is None for a in args):
                return None
            kinds = [a[0] for a in args]  # type: ignore[index]
            cs = [a[1] for a in args]  # type: ignore[index]
            if ("spear_fast" in self.fn_attrs and isa == "avx512"
                    and n in ("gelu_fast", "spear_fast_gelu") and kinds[0] == "f32"):
                return ("f32", f"xl_vspear_gelu_quintic_512({cs[0]})")
            if n == "fabs" and kinds[0] == "f32":
                if isa == "avx512":
                    return ("f32",
                            f"_mm512_castsi512_ps(_mm512_andnot_si512("
                            f"_mm512_set1_epi32((int)0x80000000u), _mm512_castps_si512({cs[0]})))")
                if isa == "wasm128":
                    return ("f32", f"wasm_f32x4_abs({cs[0]})")
                return ("f32", f"_mm256_andnot_ps(_mm256_set1_ps(-0.0f), {cs[0]})"
                        if isa == "avx2" else f"vabsq_f32({cs[0]})")
            if n == "round" and kinds[0] == "f32":
                if isa == "avx512":
                    return ("f32", f"xl_vround_ps_512({cs[0]})")
                if isa == "wasm128":
                    return ("f32", f"xl_vround_wasm128({cs[0]})")
                return ("f32", f"xl_vround_ps({cs[0]})" if isa == "avx2"
                        else f"xl_vround_f32({cs[0]})")
            if n == "clamp" and len(kinds) == 3:
                # max(lo, min(hi, x)): the intrinsic returns the second operand
                # on a NaN, so NaN in gives NaN out, like xl_clamp_f
                if all(k == "f32" for k in kinds):
                    if isa == "avx512":
                        return ("f32", f"_mm512_max_ps({cs[1]}, _mm512_min_ps({cs[2]}, {cs[0]}))")
                    if isa == "wasm128":
                        return ("f32", f"wasm_f32x4_pmax({cs[1]}, wasm_f32x4_pmin({cs[0]}, {cs[2]}))")
                    mn = (f"_mm256_min_ps({cs[2]}, {cs[0]})" if isa == "avx2"
                          else f"vminq_f32({cs[2]}, {cs[0]})")
                    mx = (f"_mm256_max_ps({cs[1]}, {mn})" if isa == "avx2"
                          else f"vmaxq_f32({cs[1]}, {mn})")
                    return ("f32", mx)
                if all(k == "i32" for k in kinds):
                    if isa == "avx512":
                        return ("i32", f"_mm512_max_epi32(_mm512_min_epi32({cs[0]}, {cs[2]}), {cs[1]})")
                    if isa == "avx2":
                        return ("i32", f"_mm256_max_epi32(_mm256_min_epi32({cs[0]}, {cs[2]}), {cs[1]})")
                    if isa == "wasm128":
                        return ("i32", f"wasm_i32x4_max(wasm_i32x4_min({cs[0]}, {cs[2]}), {cs[1]})")
                    return ("i32", f"vmaxq_s32(vminq_s32({cs[0]}, {cs[2]}), {cs[1]})")
            if n == "fma" and len(kinds) == 3 and all(k == "f32" for k in kinds):
                return ("f32", self.vfma(isa, cs[0], cs[1], cs[2]))
            if n == "sqrt" and len(kinds) == 1 and kinds[0] == "f32":
                if isa == "avx512":
                    return ("f32", f"_mm512_sqrt_ps({cs[0]})")
                if isa == "avx2":
                    return ("f32", f"_mm256_sqrt_ps({cs[0]})")
                if isa == "wasm128":
                    return ("f32", f"wasm_f32x4_sqrt({cs[0]})")
                return ("f32", f"xl_vsqrt_f32({cs[0]})")
            if n in ("fmin", "min", "fmax", "max") and len(kinds) == 2 and kinds[0] == kinds[1]:
                is_min = n in ("fmin", "min")
                if kinds[0] == "f32":
                    if isa == "avx512":
                        fn = "_mm512_min_ps" if is_min else "_mm512_max_ps"
                    elif isa == "avx2":
                        fn = "_mm256_min_ps" if is_min else "_mm256_max_ps"
                    elif isa == "wasm128":
                        fn = "wasm_f32x4_pmin" if is_min else "wasm_f32x4_pmax"
                    else:
                        fn = "vminq_f32" if is_min else "vmaxq_f32"
                    if isa in ("avx512", "avx2") and isinstance(e.args[0], Num) and not isinstance(e.args[1], Num):
                        return ("f32", f"{fn}({cs[1]}, {cs[0]})")
                    return ("f32", f"{fn}({cs[0]}, {cs[1]})")
                if kinds[0] == "i32":
                    if isa == "avx512":
                        fn = "_mm512_min_epi32" if is_min else "_mm512_max_epi32"
                    elif isa == "avx2":
                        fn = "_mm256_min_epi32" if is_min else "_mm256_max_epi32"
                    elif isa == "wasm128":
                        fn = "wasm_i32x4_min" if is_min else "wasm_i32x4_max"
                    else:
                        fn = "vminq_s32" if is_min else "vmaxq_s32"
                    return ("i32", f"{fn}({cs[0]}, {cs[1]})")
            return None
        if isinstance(e, Ternary):
            c = e.cond
            if not (isinstance(c, Bin) and c.op in ("<", "<=", ">", ">=", "==", "!=")):
                return None
            vl = self.vexpr(c.left, isa, vmap, var, off, pre, luts)
            vr = self.vexpr(c.right, isa, vmap, var, off, pre, luts)
            va = self.vexpr(e.a, isa, vmap, var, off, pre, luts)
            vb = self.vexpr(e.b, isa, vmap, var, off, pre, luts)
            if (vl is None or vr is None or va is None or vb is None
                    or vl[0] != "f32" or vr[0] != "f32"
                    or va[0] != "f32" or vb[0] != "f32"):
                return None
            preds = {
                "<": "_CMP_LT_OQ", "<=": "_CMP_LE_OQ",
                ">": "_CMP_GT_OQ", ">=": "_CMP_GE_OQ",
                "==": "_CMP_EQ_OQ", "!=": "_CMP_NEQ_UQ",
            }
            if isa == "avx512":
                return ("f32",
                        f"_mm512_mask_mov_ps({vb[1]}, _mm512_cmp_ps_mask({vl[1]}, {vr[1]}, {preds[c.op]}), {va[1]})")
            if isa == "avx2":
                return ("f32",
                        f"_mm256_blendv_ps({vb[1]}, {va[1]}, _mm256_cmp_ps({vl[1]}, {vr[1]}, {preds[c.op]}))")
            if isa == "wasm128":
                wcmps = {
                    "<": "wasm_f32x4_lt", "<=": "wasm_f32x4_le",
                    ">": "wasm_f32x4_gt", ">=": "wasm_f32x4_ge",
                    "==": "wasm_f32x4_eq", "!=": "wasm_f32x4_ne",
                }
                return ("f32", f"wasm_v128_bitselect({va[1]}, {vb[1]}, {wcmps[c.op]}({vl[1]}, {vr[1]}))")
            if c.op == "!=":
                mask = f"vmvnq_u32(vceqq_f32({vl[1]}, {vr[1]}))"
            else:
                neon_cmps = {
                    "<": "vcltq_f32", "<=": "vcleq_f32",
                    ">": "vcgtq_f32", ">=": "vcgeq_f32",
                    "==": "vceqq_f32",
                }
                mask = f"{neon_cmps[c.op]}({vl[1]}, {vr[1]})"
            return ("f32", f"vbslq_f32({mask}, {va[1]}, {vb[1]})")
        if isinstance(e, Index):
            addr = self.vaddr(e, var, off)
            t = e.ty
            if addr is None or t is None or t.is_array or t.ptr:
                return None
            if t.base == "f32":
                return ("f32", self.vload(isa, "f32", addr))
            if t.base == "i32":
                return ("i32", self.vload(isa, "i32", addr))
            return None
        return None

    def vplan(self, body: Block, isa: str, var: str, off: str = "0",
              luts: Optional[dict[str, str]] = None) -> Optional[dict[str, Any]]:
        """Match a loop body as one or more sum reductions, one max/argmax, or vector stores."""
        vmap: dict[str, tuple[str, str]] = {}
        pre: list[str] = []
        lines: list[str] = []
        reds: list[dict[str, Any]] = []
        sum_accs: set[str] = set()
        seen_names: set[str] = set()
        for st in body.stmts:
            if isinstance(st, Let):
                if st.type_ref is not None and self.ck.resolve(st.type_ref).is_array:
                    return None
                if st.name in sum_accs:
                    return None
                rhs_names = collect_names(st.expr)
                if rhs_names & sum_accs:
                    return None
                v = self.vexpr(st.expr, isa, vmap, var, off, pre, luts)
                if v is None:
                    return None
                seen_names |= rhs_names
                # bind a real temporary: the scalar `let` reads once, and a
                # later store in the same iteration must not change its value
                tmp = self.fresh(f"_v{st.name}")
                pre.append(f"{self.vtype(isa, v[0])} {tmp} = {v[1]};")
                vmap[st.name] = (v[0], tmp)
                continue
            if isinstance(st, Assign) and isinstance(st.target, Ident) and st.op == "+=":
                if luts or any(r["kind"] != "sum" for r in reds):
                    return None
                acc_name = st.target.name
                if acc_name == var or acc_name in vmap or acc_name in sum_accs:
                    return None
                rhs_names = collect_names(st.expr)
                if acc_name in seen_names or acc_name in rhs_names or (rhs_names & sum_accs):
                    return None
                fma_ab: Optional[tuple[str, str]] = None
                v: Optional[tuple[str, str]] = None
                if isinstance(st.expr, Bin) and st.expr.op == "*":
                    sub_pre: list[str] = []
                    vl = self.vexpr(st.expr.left, isa, vmap, var, off, sub_pre)
                    vr = self.vexpr(st.expr.right, isa, vmap, var, off, sub_pre)
                    if (vl is not None and vr is not None
                            and vl[0] == "f32" and vr[0] == "f32"):
                        pre.extend(sub_pre)
                        fma_ab = (vl[1], vr[1])
                        v = ("f32", self.vbin(isa, "*", "f32", vl[1], vr[1]) or "")
                if v is None:
                    v = self.vexpr(st.expr, isa, vmap, var, off, pre)
                if v is None or v[0] != "f32":
                    return None
                seen_names |= rhs_names
                sum_accs.add(acc_name)
                r_entry: dict[str, Any] = {"kind": "sum", "acc": acc_name, "vexpr": v[1]}
                if fma_ab is not None:
                    r_entry["fma_ab"] = fma_ab
                reds.append(r_entry)
                continue
            if (isinstance(st, Assign) and isinstance(st.target, Index)
                    and st.op in ("=", "+=")):
                addr = self.vaddr(st.target, var, off)
                t = st.target.ty
                if addr is None or t is None:
                    return None
                if (st.op == "+=" and t.base == "f32"
                        and isinstance(st.expr, Bin) and st.expr.op == "*"):
                    sub_pre = []
                    sub_luts = dict(luts) if luts is not None else None
                    vl = self.vexpr(st.expr.left, isa, vmap, var, off, sub_pre, sub_luts)
                    vr = self.vexpr(st.expr.right, isa, vmap, var, off, sub_pre, sub_luts)
                    if (vl is not None and vr is not None
                            and vl[0] == "f32" and vr[0] == "f32"):
                        pre.extend(sub_pre)
                        if luts is not None and sub_luts is not None:
                            luts.update(sub_luts)
                        fma_e = self.vfma(isa, vl[1], vr[1], self.vload(isa, "f32", addr))
                        if isa == "avx512":
                            lines.append(f"_mm512_storeu_ps({addr}, {fma_e});")
                        elif isa == "wasm128":
                            lines.append(f"wasm_v128_store({addr}, {fma_e});")
                        elif isa == "avx2":
                            lines.append(f"_mm256_storeu_ps({addr}, {fma_e});")
                        else:
                            lines.append(f"vst1q_f32({addr}, {fma_e});")
                        continue
                v = self.vexpr(st.expr, isa, vmap, var, off, pre, luts)
                if v is None:
                    return None
                if st.op == "+=":
                    line = self.vacc_store(isa, t.base, addr, v)
                else:
                    line = self.vstore(isa, t.base, addr, v)
                if line is None:
                    return None
                lines.append(line)
                continue
            if isinstance(st, If) and st.otherwise is None:
                c = st.cond
                if not (isinstance(c, Bin) and c.op == ">" and isinstance(c.right, Ident)):
                    return None
                if len(st.then.stmts) == 1:
                    a = st.then.stmts[0]
                    if not (isinstance(a, Assign) and a.op == "="
                            and isinstance(a.target, Ident)
                            and a.target.name == c.right.name
                            and a.expr == c.left):
                        return None
                    if reds or luts:
                        return None
                    v = self.vexpr(c.left, isa, vmap, var, off, pre)
                    if v is None or v[0] != "f32":
                        return None
                    reds.append({"kind": "max", "acc": c.right.name, "vexpr": v[1]})
                    continue
                if len(st.then.stmts) == 2:
                    a0, a1 = st.then.stmts[0], st.then.stmts[1]
                    if not (isinstance(a0, Assign) and a0.op == "="
                            and isinstance(a0.target, Ident)
                            and a0.target.name == c.right.name
                            and a0.expr == c.left):
                        return None
                    if not (isinstance(a1, Assign) and a1.op == "="
                            and isinstance(a1.target, Ident)
                            and a1.target.name != c.right.name
                            and a1.target.name != var):
                        return None
                    idx_cast = ""
                    if isinstance(a1.expr, Ident) and a1.expr.name == var:
                        pass
                    elif (isinstance(a1.expr, Cast) and isinstance(a1.expr.expr, Ident)
                          and a1.expr.expr.name == var):
                        ct = self.ck.resolve(a1.expr.type)
                        if ct.ptr or ct.is_array or ct.base not in ("i32", "usize", "u32", "i64", "u64"):
                            return None
                        idx_cast = f"({self.ctype(ct)})"
                    else:
                        return None
                    bv_name, bi_name = c.right.name, a1.target.name
                    rhs_names = seen_names | collect_names(c.left)
                    if bv_name in rhs_names or bi_name in rhs_names:
                        return None
                    if reds or luts:
                        return None
                    v = self.vexpr(c.left, isa, vmap, var, off, pre)
                    if v is None or v[0] != "f32":
                        return None
                    reds.append({
                        "kind": "argmax",
                        "acc": bv_name,
                        "idx": bi_name,
                        "idx_cast": idx_cast,
                        "vexpr": v[1],
                    })
                    continue
                return None
            return None
        if not reds and not lines:
            return None
        if reds and lines:
            # a store and a running reduction in one body: the store would see
            # the whole vector's value, not the per-lane running value
            return None
        red = reds[0] if len(reds) == 1 else None
        return {"lanes": VLANES[isa], "pre": pre, "lines": lines,
                "red": red, "reds": reds,
                "luts": dict(luts) if luts is not None else {}}

    def zero_fill(self, s: For) -> Optional[tuple[str, Type, int]]:
        """(address, element type, count) when the loop nest zero-fills a whole array.

        `for r in 0..R { for c in 0..C { x[r, c] = 0.0 } }` writes exactly the
        R*C elements of x, so it becomes one memset - which is what gcc turns
        the same C into (vector stores over a buffer larger than L2 are slower).
        Only a full-array nest qualifies; anything else keeps its loop."""
        def const_int(e: Node) -> Optional[int]:
            try:
                v = self.ck.eval_const(e)
            except XLError:
                return None
            return v if isinstance(v, int) and not isinstance(v, bool) else None

        vars_: list[str] = []
        cur: Node = s
        while isinstance(cur, For):
            if const_int(cur.start) != 0:
                return None
            vars_.append(cur.var)
            if len(cur.body.stmts) != 1:
                return None
            cur = cur.body.stmts[0]
        if not (isinstance(cur, Assign) and cur.op == "=" and self.is_zero(cur.expr)
                and isinstance(cur.target, Index)):
            return None
        ix = cur.target
        if len(ix.indices) != len(vars_) or not all(
                isinstance(x, Ident) and x.name == v for x, v in zip(ix.indices, vars_)):
            return None
        bt = ix.base.ty
        if bt is None or not bt.is_array or bt.ptr or bt.base in self.ck.structs:
            return None
        cur = s
        for dim in bt.dims:
            if not isinstance(cur, For) or const_int(cur.end) != dim:
                return None
            cur = cur.body.stmts[0]
        # an array expression is already a flat `T *` in C, whatever its rank
        return (self.expr(ix.base), bt, bt.flat)

    def _match_guarded_call(self, s: For) -> Optional[dict[str, Any]]:
        if not (isinstance(s.start, Num) and not num_is_float(s.start.raw)
                and int(s.start.raw, 0) == 0):
            return None
        if len(s.body.stmts) != 1 or not isinstance(s.body.stmts[0], ExprStmt):
            return None
        call = s.body.stmts[0].expr
        if not isinstance(call, Call) or call.name not in self.fn_asts:
            return None
        fn = self.fn_asts[call.name]
        if not fn.body.stmts or not isinstance(fn.body.stmts[0], If):
            return None
        g = fn.body.stmts[0]
        if (g.otherwise is not None or len(g.then.stmts) != 1
                or not isinstance(g.then.stmts[0], Return)
                or g.then.stmts[0].expr is not None):
            return None
        c = g.cond
        pval_name: Optional[str] = None
        parr_ref: Optional[Index] = None
        if (isinstance(c, Un) and c.op == "!" and isinstance(c.expr, Bin)
                and c.expr.op == ">" and isinstance(c.expr.left, Ident)
                and isinstance(c.expr.right, Index)):
            pval_name, parr_ref = c.expr.left.name, c.expr.right
        elif (isinstance(c, Bin) and c.op == "<=" and isinstance(c.left, Ident)
              and isinstance(c.right, Index)):
            pval_name, parr_ref = c.left.name, c.right
        else:
            return None
        if (not isinstance(parr_ref.base, Ident) or len(parr_ref.indices) != 1
                or not isinstance(parr_ref.indices[0], Num)
                or num_is_float(parr_ref.indices[0].raw)):
            return None
        parr_name = parr_ref.base.name
        if pval_name == parr_name:
            return None
        pnames = [p.name for p in fn.params]
        if pval_name not in pnames or parr_name not in pnames:
            return None
        iv, ia = pnames.index(pval_name), pnames.index(parr_name)
        if len(call.args) != len(pnames):
            return None
        arr_arg = call.args[ia]
        if (not isinstance(arr_arg, Ident) or arr_arg.ty is None
                or not arr_arg.ty.is_array or arr_arg.ty.base != "f32"):
            return None
        out_arr = arr_arg.name
        val_arg = call.args[iv]
        if out_arr in collect_names(val_arg):
            return None
        for idx_k, a in enumerate(call.args):
            if idx_k not in (iv, ia) and out_arr in collect_names(a):
                return None
        return {
            "st": s.body.stmts[0],
            "val_arg": val_arg,
            "thresh_expr": f"{out_arr}[{int(parr_ref.indices[0].raw, 0)}]",
        }

    def _const_int_or_none(self, e: Node) -> Optional[int]:
        try:
            v = self.ck.eval_const(e)
        except XLError:
            return None
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    def _vexpr_u32_512(self, e: Node, vmap: dict[str, str], var: str,
                        found: list[bool]) -> Optional[str]:
        if isinstance(e, Num):
            v = self._const_int_or_none(e)
            if v is None:
                return None
            return f"_mm512_set1_epi32((int)((uint32_t){v & 0xFFFFFFFF}u))"
        if isinstance(e, Ident):
            if e.name == var:
                return None
            if e.name in vmap:
                return vmap[e.name]
            t = e.ty
            if t is not None and not t.is_array and not t.ptr and t.base in ("u32", "i32"):
                return f"_mm512_set1_epi32((int)((uint32_t)({self.expr(e)})))"
            return None
        if isinstance(e, Index):
            addr = self.vaddr(e, var, "0")
            t = e.ty
            if addr is None or t is None or t.is_array or t.ptr or t.base not in ("u32", "i32"):
                return None
            return f"_mm512_loadu_si512((const __m512i *)({addr}))"
        if isinstance(e, Un) and e.op == "~":
            a = self._vexpr_u32_512(e.expr, vmap, var, found)
            return f"_mm512_xor_si512({a}, _mm512_set1_epi32(-1))" if a else None
        if isinstance(e, Bin) and e.op in ("&", "|", "^"):
            a = self._vexpr_u32_512(e.left, vmap, var, found)
            b = self._vexpr_u32_512(e.right, vmap, var, found)
            if a is None or b is None:
                return None
            fn = {"&": "_mm512_and_si512", "|": "_mm512_or_si512", "^": "_mm512_xor_si512"}[e.op]
            return f"{fn}({a}, {b})"
        if isinstance(e, Call) and e.name == "ternlog_u32" and len(e.args) == 4:
            imm = self._const_int_or_none(e.args[3])
            if imm is None or not (0 <= imm <= 255):
                return None
            va = self._vexpr_u32_512(e.args[0], vmap, var, found)
            vb = self._vexpr_u32_512(e.args[1], vmap, var, found)
            vc = self._vexpr_u32_512(e.args[2], vmap, var, found)
            if va is None or vb is None or vc is None:
                return None
            found[0] = True
            return f"_mm512_ternarylogic_epi32({va}, {vb}, {vc}, {imm})"
        return None

    def gen_ternlog_vec_for(self, s: For, env: dict[str, Type]) -> bool:
        """Lower constant-imm8 ternlog_u32 loops directly to 16-word vpternlogd."""
        if self._const_int_or_none(s.start) != 0:
            return False
        vmap: dict[str, str] = {}
        pre: list[str] = []
        stores: list[str] = []
        found = [False]
        for st in s.body.stmts:
            if isinstance(st, Let):
                if st.expr is None:
                    return False
                if st.type_ref is not None:
                    lt = self.ck.resolve(st.type_ref)
                    if lt.is_array or lt.ptr or lt.base not in ("u32", "i32"):
                        return False
                ve = self._vexpr_u32_512(st.expr, vmap, s.var, found)
                if ve is None:
                    return False
                tmp = self.fresh(f"_vt{st.name}")
                pre.append(f"__m512i {tmp} = {ve};")
                vmap[st.name] = tmp
            elif (isinstance(st, Assign) and st.op == "="
                  and isinstance(st.target, Index) and st.target.ty is not None
                  and st.target.ty.base in ("u32", "i32")):
                addr = self.vaddr(st.target, s.var, "0")
                ve = self._vexpr_u32_512(st.expr, vmap, s.var, found)
                if addr is None or ve is None:
                    return False
                stores.append(f"_mm512_storeu_si512((__m512i *)({addr}), {ve});")
            else:
                return False
        if not found[0] or not stores:
            return False
        self.simd = True
        var = s.var
        end = self.fresh("_end")
        vn = self.fresh("_vn")
        inner = dict(env)
        inner[var] = Type("usize")
        self.emit(f"const size_t {end} = (size_t)({self.expr(s.end)});")
        self.emit("#if defined(__AVX512F__)")
        self.emit("{")
        self.ind += 1
        self.emit(f"size_t {var} = 0;")
        self.emit(f"const size_t {vn} = {end} & ~(size_t)15;")
        self.emit(f"for (; {var} < {vn}; {var} += 16) {{")
        self.ind += 1
        for line in pre + stores:
            self.emit(line)
        self.ind -= 1
        self.emit("}")
        self.emit(f"for (; {var} < {end}; ++{var}) {{")
        self.ind += 1
        prev_rec = self._recording_facts
        self._recording_facts = False
        try:
            self.gen_block(s.body, inner)
        finally:
            self._recording_facts = prev_rec
        self.ind -= 1
        self.emit("}")
        self.ind -= 1
        self.emit("}")
        self.emit("#else")
        self.emit(f"for (size_t {var} = 0; {var} < {end}; ++{var}) {{")
        self.ind += 1
        prev_rec = self._recording_facts
        self._recording_facts = False
        try:
            self.gen_block(s.body, inner)
        finally:
            self._recording_facts = prev_rec
        self.ind -= 1
        self.emit("}")
        self.emit("#endif")
        self._record_loop({
            "line": getattr(s, "line", 0),
            "var": s.var,
            "vectorized": True,
            "lowering": "ternlog_avx512",
            "isas": {"avx512": {"lanes": 16, "unroll": 1, "step": 16}},
        })
        return True

    def _is_parallel_safe_outer(self, s: For, outer_locals: set[str]) -> bool:
        """True when iterations of `s` write only to disjoint `arr[..., var, ...]` slices or local lets."""
        local_vars = {s.var}
        wrote_array = False

        def check_stmt(st: Node) -> bool:
            nonlocal wrote_array
            if isinstance(st, Let):
                if st.name in outer_locals:
                    return False
                local_vars.add(st.name)
                return check_expr(st.expr) if st.expr is not None else True
            if isinstance(st, Assign):
                if not check_expr(st.expr):
                    return False
                if isinstance(st.target, Ident):
                    return st.target.name in local_vars
                if isinstance(st.target, Index):
                    if any(isinstance(ix, Ident) and ix.name == s.var for ix in st.target.indices):
                        wrote_array = True
                        return True
                    return False
                return False
            if isinstance(st, For):
                if st.var in outer_locals:
                    return False
                local_vars.add(st.var)
                ok = check_expr(st.start) and check_expr(st.end)
                for inner_st in st.body.stmts:
                    if not check_stmt(inner_st):
                        ok = False
                local_vars.discard(st.var)
                return ok
            if isinstance(st, If):
                ok = check_expr(st.cond) and all(check_stmt(x) for x in st.then.stmts)
                if st.otherwise is not None:
                    if isinstance(st.otherwise, If):
                        ok = ok and check_stmt(st.otherwise)
                    else:
                        ok = ok and all(check_stmt(x) for x in st.otherwise.stmts)
                return ok
            return False

        def check_expr(e: Node) -> bool:
            if isinstance(e, Call):
                if e.name in ("print", "newline", "alloc", "free") or e.name in STR_FNS:
                    return False
                return all(check_expr(a) for a in e.args)
            if isinstance(e, Node):
                for v in vars(e).values():
                    if isinstance(v, Node) and not check_expr(v):
                        return False
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, Node) and not check_expr(item):
                                return False
            return True

        ok = all(check_stmt(st) for st in s.body.stmts)
        return ok and wrote_array

    def _emit_shard_f32_sum(self, s: For, lo: str, hi: str, sa: str, acc_name: str,
                            inner: dict[str, Type], isa: str) -> None:
        p = self.vplan(s.body, isa, s.var)
        lanes = VLANES[isa]
        vn = self.fresh("_svn")
        va = self.fresh("_sva")
        self.emit(f"size_t {s.var} = {lo};")
        if p is not None and p["red"] is not None and p["red"]["kind"] == "sum":
            self.emit(f"const size_t {vn} = {lo} + (({hi} - {lo}) & ~(size_t){lanes - 1});")
            self.emit(f"{self.vtype(isa, 'f32')} {va} = {self.vset1(isa, 'f32', '0')};")
            self.emit(f"for (; {s.var} < {vn}; {s.var} += {lanes}) {{")
            self.ind += 1
            for line in p["pre"]:
                self.emit(line)
            fma_ab = p["red"].get("fma_ab")
            if fma_ab is not None:
                self.emit(f"{va} = {self.vfma(isa, fma_ab[0], fma_ab[1], va)};")
            else:
                self.emit(f"{va} = {self.vbin(isa, '+', 'f32', va, p['red']['vexpr'])};")
            self.ind -= 1
            self.emit("}")
            if isa == "avx512":
                self.emit(f"{sa} = _mm512_reduce_add_ps({va});")
            else:
                tl = self.fresh("_sl")
                self.emit(f"float {tl}[{lanes}];")
                store = (f"_mm256_storeu_ps({tl}, {va});" if isa == "avx2"
                         else f"vst1q_f32({tl}, {va});")
                self.emit(store)
                for k in range(lanes):
                    self.emit(f"{sa} += {tl}[{k}];")
        self.emit(f"for (; {s.var} < {hi}; ++{s.var}) {{")
        self.ind += 1
        # substitute target accumulator inside shard loop by emitting scalar statements
        for st in s.body.stmts:
            if isinstance(st, Assign) and isinstance(st.target, Ident) and st.op == "+=" and st.target.name == acc_name:
                self.emit(f"{sa} += {self.expr(st.expr)};")
            else:
                self.gen_stmt(st, inner)
        self.ind -= 1
        self.emit("}")

    def gen_parallel_det_for(self, s: For, env: dict[str, Type]) -> bool:
        """Emit deterministic fixed-shard OpenMP parallel loop (1T == 4T SHA-256)."""
        attr_args = self.fn_attrs["parallel_det"]
        shards = 4
        if len(attr_args) == 1:
            sv = self._const_int_or_none(attr_args[0])
            if sv is None or not (1 <= sv <= 64):
                raise XLError("@parallel_det shard count must be a constant integer in 1..64")
            shards = sv
        inner = dict(env)
        inner[s.var] = Type("usize")

        # Case A: deterministic fixed-shard f32 scalar sum reduction
        p512 = self.vplan(s.body, "avx512", s.var)
        p_any = p512 or self.vplan(s.body, "avx2", s.var)
        if p_any is not None and p_any["red"] is not None and p_any["red"]["kind"] == "sum":
            acc_name = p_any["red"]["acc"]
            self.simd = True
            start_v = self.fresh("_pstart")
            end_v = self.fresh("_pend")
            span_v = self.fresh("_pspan")
            sh_acc = self.fresh("_sh_acc")
            sh_i = self.fresh("_sh")
            lo_v = self.fresh("_slo")
            hi_v = self.fresh("_shi")
            sa_v = self.fresh("_sa")
            self.emit(f"const size_t {start_v} = (size_t)({self.expr(s.start)});")
            self.emit(f"const size_t {end_v} = (size_t)({self.expr(s.end)});")
            self.emit(f"const size_t {span_v} = ({end_v} > {start_v}) ? ({end_v} - {start_v}) : 0;")
            self.emit(f"float {sh_acc}[{shards}] = {{0}};")
            self.emit("#ifdef _OPENMP")
            self.emit("#pragma omp parallel for schedule(static)")
            self.emit("#endif")
            self.emit(f"for (int {sh_i} = 0; {sh_i} < {shards}; ++{sh_i}) {{")
            self.ind += 1
            self.emit(f"const size_t {lo_v} = {start_v} + ((size_t){sh_i} * {span_v}) / {shards};")
            self.emit(f"const size_t {hi_v} = {start_v} + ((size_t)({sh_i} + 1) * {span_v}) / {shards};")
            self.emit(f"float {sa_v} = 0.0f;")
            self._in_parallel_det = True
            try:
                self.emit("#if defined(__AVX512F__)")
                self._emit_shard_f32_sum(s, lo_v, hi_v, sa_v, acc_name, inner, "avx512")
                self.emit("#elif defined(__AVX2__)")
                self._emit_shard_f32_sum(s, lo_v, hi_v, sa_v, acc_name, inner, "avx2")
                self.emit("#else")
                self.emit(f"for (size_t {s.var} = {lo_v}; {s.var} < {hi_v}; ++{s.var}) {{")
                self.ind += 1
                prev_rec = self._recording_facts
                self._recording_facts = False
                try:
                    for st in s.body.stmts:
                        if isinstance(st, Assign) and isinstance(st.target, Ident) and st.op == "+=" and st.target.name == acc_name:
                            self.emit(f"{sa_v} += {self.expr(st.expr)};")
                        else:
                            self.gen_stmt(st, inner)
                finally:
                    self._recording_facts = prev_rec
                self.ind -= 1
                self.emit("}")
                self.emit("#endif")
            finally:
                self._in_parallel_det = False
            self.emit(f"{sh_acc}[{sh_i}] = {sa_v};")
            self.ind -= 1
            self.emit("}")
            self.emit(f"for (int {sh_i} = 0; {sh_i} < {shards}; ++{sh_i}) {acc_name} += {sh_acc}[{sh_i}];")
            p_isas: dict[str, Any] = {
                "avx2": {"lanes": VLANES["avx2"], "unroll": 1, "step": VLANES["avx2"], "shards": shards}
            }
            if p512 is not None:
                p_isas["avx512"] = {"lanes": VLANES["avx512"], "unroll": 1, "step": VLANES["avx512"], "shards": shards}
            self._record_loop({
                "line": getattr(s, "line", 0),
                "var": s.var,
                "vectorized": True,
                "lowering": "parallel_det_simd",
                "isas": p_isas,
            })
            return True

        # Case B: independent outer row / map loop with fixed shard partitioning
        if self._is_parallel_safe_outer(s, set(env.keys())):
            start_v = self.fresh("_pstart")
            end_v = self.fresh("_pend")
            span_v = self.fresh("_pspan")
            sh_i = self.fresh("_sh")
            lo_v = self.fresh("_slo")
            hi_v = self.fresh("_shi")
            self.emit(f"const size_t {start_v} = (size_t)({self.expr(s.start)});")
            self.emit(f"const size_t {end_v} = (size_t)({self.expr(s.end)});")
            self.emit(f"const size_t {span_v} = ({end_v} > {start_v}) ? ({end_v} - {start_v}) : 0;")
            self.emit("#ifdef _OPENMP")
            self.emit("#pragma omp parallel for schedule(static)")
            self.emit("#endif")
            self.emit(f"for (int {sh_i} = 0; {sh_i} < {shards}; ++{sh_i}) {{")
            self.ind += 1
            self.emit(f"const size_t {lo_v} = {start_v} + ((size_t){sh_i} * {span_v}) / {shards};")
            self.emit(f"const size_t {hi_v} = {start_v} + ((size_t)({sh_i} + 1) * {span_v}) / {shards};")
            self.emit(f"for (size_t {s.var} = {lo_v}; {s.var} < {hi_v}; ++{s.var}) {{")
            self.ind += 1
            self._in_parallel_det = True
            try:
                self.gen_block(s.body, inner)
            finally:
                self._in_parallel_det = False
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            return True

        return False

    def gen_guarded_call_for(self, s: For, env: dict[str, Type]) -> bool:
        info = self._match_guarded_call(s)
        if info is None:
            return False
        plans: dict[str, list[tuple[list[str], str]]] = {}
        for isa in ("avx512", "avx2", "neon", "wasm128"):
            chunks: list[tuple[list[str], str]] = []
            for k in range(4):
                pre: list[str] = []
                v = self.vexpr(info["val_arg"], isa, {}, s.var, str(k * VLANES[isa]), pre=pre)
                if v is None or v[0] != "f32":
                    break
                chunks.append((pre, v[1]))
            if chunks:
                plans[isa] = chunks
        if not plans:
            return False
        self.simd = True
        var = s.var
        end = self.fresh("_end")
        self.emit(f"const size_t {end} = (size_t)({self.expr(s.end)});")
        inner = dict(env)
        inner[var] = Type("usize")
        isa_macros = {
            "avx512": "__AVX512F__", "avx2": "__AVX2__",
            "neon": "__ARM_NEON", "wasm128": "__wasm_simd128__",
        }
        for k, isa in enumerate([x for x in ("avx512", "avx2", "neon", "wasm128") if x in plans]):
            self.emit(f"#{'if' if k == 0 else 'elif'} defined({isa_macros[isa]})")
            chunks = plans[isa]
            step = VLANES[isa] * len(chunks)
            vns = self.fresh("_vns")
            vth = self.fresh("_vth")
            self.emit("{")
            self.ind += 1
            self.emit(f"size_t {var} = 0;")
            self.emit(f"const size_t {vns} = {end} & ~(size_t){step - 1};")
            self.emit(f"{self.vtype(isa, 'f32')} {vth} = {self.vset1(isa, 'f32', info['thresh_expr'])};")
            self.emit(f"for (; {var} < {vns}; {var} += {step}) {{")
            self.ind += 1
            for pre, _ in chunks:
                for line in pre:
                    self.emit(line)
            if isa == "avx512":
                cmps = [f"(unsigned)_mm512_cmp_ps_mask({vc}, {vth}, _CMP_GT_OQ)"
                        for _, vc in chunks]
                mvar = self.fresh("_gm")
                self.emit(f"unsigned {mvar} = {' | '.join(cmps)};")
                hit_cond = mvar
            elif isa == "avx2":
                cmps = [f"_mm256_movemask_ps(_mm256_cmp_ps({vc}, {vth}, _CMP_GT_OQ))"
                        for _, vc in chunks]
                mvar = self.fresh("_gm")
                self.emit(f"int {mvar} = {' | '.join(cmps)};")
                hit_cond = mvar
            elif isa == "wasm128":
                acc_cmp = None
                for ci, (_, vc) in enumerate(chunks):
                    cvar = self.fresh(f"_gc{ci}")
                    self.emit(f"v128_t {cvar} = wasm_f32x4_gt({vc}, {vth});")
                    acc_cmp = cvar if acc_cmp is None else f"wasm_v128_or({acc_cmp}, {cvar})"
                hit_cond = f"wasm_v128_any_true({acc_cmp})"
            else:
                acc_cmp = None
                for ci, (_, vc) in enumerate(chunks):
                    cvar = self.fresh(f"_gc{ci}")
                    self.emit(f"uint32x4_t {cvar} = vcgtq_f32({vc}, {vth});")
                    acc_cmp = cvar if acc_cmp is None else f"vorrq_u32({acc_cmp}, {cvar})"
                u64var = self.fresh("_gu")
                self.emit(f"uint64x2_t {u64var} = vreinterpretq_u64_u32({acc_cmp});")
                hit_cond = f"(vgetq_lane_u64({u64var}, 0) | vgetq_lane_u64({u64var}, 1)) != 0"
            self.emit(f"if ({hit_cond}) {{")
            self.ind += 1
            gk = self.fresh("_gk")
            si = self.fresh(f"_{var}")
            sub_env = dict(inner)
            sub_env[si] = Type("usize")
            st_sub = _subst_ident(info["st"], var, si)
            self.emit(f"for (size_t {gk} = 0; {gk} < {step}; ++{gk}) {{")
            self.ind += 1
            self.emit(f"size_t {si} = {var} + {gk};")
            self.gen_stmt(st_sub, sub_env)
            self.ind -= 1
            self.emit("}")
            self.emit(f"{vth} = {self.vset1(isa, 'f32', info['thresh_expr'])};")
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            self.emit(f"for (; {var} < {end}; ++{var}) {{")
            self.ind += 1
            prev_rec = self._recording_facts
            self._recording_facts = False
            try:
                self.gen_block(s.body, inner)
            finally:
                self._recording_facts = prev_rec
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
        self.emit("#else")
        self.emit(f"for (size_t {var} = 0; {var} < {end}; ++{var}) {{")
        self.ind += 1
        prev_rec = self._recording_facts
        self._recording_facts = False
        try:
            self.gen_block(s.body, inner)
        finally:
            self._recording_facts = prev_rec
        self.ind -= 1
        self.emit("}")
        self.emit("#endif")
        self._record_loop({
            "line": getattr(s, "line", 0),
            "var": s.var,
            "vectorized": True,
            "lowering": "guarded_simd_call",
            "isas": {
                isa: {
                    "lanes": VLANES[isa],
                    "unroll": len(chunks),
                    "step": VLANES[isa] * len(chunks),
                }
                for isa, chunks in plans.items()
            },
        })
        return True

    def gen_vec_for(self, s: For, env: dict[str, Type]) -> bool:
        if not (isinstance(s.start, Num) and not num_is_float(s.start.raw)
                and int(s.start.raw, 0) == 0):
            return False
        const_end = self._const_int_or_none(s.end)
        if const_end is not None and const_end <= 0:
            return False
        plans: dict[str, list[dict[str, Any]]] = {}
        for isa in ("avx512", "avx2", "neon", "wasm128"):
            if const_end is not None and const_end < VLANES[isa]:
                continue
            luts: dict[str, str] = {}
            p = self.vplan(s.body, isa, s.var, luts=luts)
            if p is None:
                continue
            ps = [p]
            reds = p.get("reds", [])
            if not reds or (len(reds) == 1 and reds[0]["kind"] in ("argmax", "sum", "max")):
                # map / argmax / single-sum / single-max loops are independent
                # per chunk: four vectors/accumulators give ILP and hide FMA latency
                max_u = 4 if const_end is None else min(4, max(1, const_end // VLANES[isa]))
                for k in range(1, max_u):
                    q = self.vplan(s.body, isa, s.var, str(k * VLANES[isa]), luts=luts)
                    if q is None:
                        break
                    ps.append(q)
                p["luts"] = dict(luts)
            plans[isa] = ps
        if not plans:
            return False
        self.simd = True
        end = self.fresh("_end")
        self.emit(f"const size_t {end} = (size_t)({self.expr(s.end)});")
        inner = dict(env)
        inner[s.var] = Type("usize")
        isa_macros = {
            "avx512": "__AVX512F__", "avx2": "__AVX2__",
            "neon": "__ARM_NEON", "wasm128": "__wasm_simd128__",
        }
        for k, isa in enumerate([x for x in ("avx512", "avx2", "neon", "wasm128") if x in plans]):
            self.emit(f"#{'if' if k == 0 else 'elif'} defined({isa_macros[isa]})")
            self.emit_plan(plans[isa], s, end, inner, isa)
        self.emit("#else")
        self.emit(f"for (size_t {s.var} = 0; {s.var} < {end}; ++{s.var}) {{")
        self.ind += 1
        prev_rec = self._recording_facts
        self._recording_facts = False
        try:
            self.gen_block(s.body, inner)
        finally:
            self._recording_facts = prev_rec
        self.ind -= 1
        self.emit("}")
        self.emit("#endif")
        isa_facts: dict[str, Any] = {}
        for isa, ps in plans.items():
            reds = [r["kind"] for r in ps[0].get("reds", [])]
            if not reds and ps[0].get("red") is not None:
                reds = [ps[0]["red"]["kind"]]
            isa_facts[isa] = {
                "lanes": VLANES[isa],
                "unroll": len(ps),
                "step": VLANES[isa] * len(ps),
                "reductions": reds,
            }
        self._record_loop({
            "line": getattr(s, "line", 0),
            "var": s.var,
            "vectorized": True,
            "lowering": "simd_vec",
            "isas": isa_facts,
        })
        return True

    def _emit_argmax_step(self, chunks: list[dict[str, Any]], var: str, acc: str,
                          isa: str, lanes: int) -> None:
        red0 = chunks[0]["red"]
        bv, bi, idx_cast = red0["acc"], red0["idx"], red0["idx_cast"]
        step = lanes * len(chunks)
        for p in chunks:
            for line in p["pre"]:
                self.emit(line)
        if isa == "avx512":
            cmps = [f"(unsigned)_mm512_cmp_ps_mask({p['red']['vexpr']}, {acc}, _CMP_GT_OQ)"
                    for p in chunks]
            mvar = self.fresh("_am")
            self.emit(f"unsigned {mvar} = {' | '.join(cmps)};")
            hit_cond = mvar
        elif isa == "avx2":
            cmps = [f"_mm256_movemask_ps(_mm256_cmp_ps({p['red']['vexpr']}, {acc}, _CMP_GT_OQ))"
                    for p in chunks]
            mvar = self.fresh("_am")
            self.emit(f"int {mvar} = {' | '.join(cmps)};")
            hit_cond = mvar
        elif isa == "wasm128":
            acc_cmp = None
            for ci, p in enumerate(chunks):
                cvar = self.fresh(f"_ac{ci}")
                self.emit(f"v128_t {cvar} = wasm_f32x4_gt({p['red']['vexpr']}, {acc});")
                acc_cmp = cvar if acc_cmp is None else f"wasm_v128_or({acc_cmp}, {cvar})"
            hit_cond = f"wasm_v128_any_true({acc_cmp})"
        else:
            acc_cmp = None
            for ci, p in enumerate(chunks):
                cvar = self.fresh(f"_ac{ci}")
                self.emit(f"uint32x4_t {cvar} = vcgtq_f32({p['red']['vexpr']}, {acc});")
                acc_cmp = cvar if acc_cmp is None else f"vorrq_u32({acc_cmp}, {cvar})"
            u64var = self.fresh("_au")
            self.emit(f"uint64x2_t {u64var} = vreinterpretq_u64_u32({acc_cmp});")
            hit_cond = f"(vgetq_lane_u64({u64var}, 0) | vgetq_lane_u64({u64var}, 1)) != 0"
        self.emit(f"if ({hit_cond}) {{")
        self.ind += 1
        chunk_arr = self.fresh("_achk")
        self.emit(f"float {chunk_arr}[{step}];")
        for ci, p in enumerate(chunks):
            off = ci * lanes
            if isa == "avx512":
                self.emit(f"_mm512_storeu_ps({chunk_arr} + {off}, {p['red']['vexpr']});")
            elif isa == "wasm128":
                self.emit(f"wasm_v128_store({chunk_arr} + {off}, {p['red']['vexpr']});")
            else:
                self.emit(f"_mm256_storeu_ps({chunk_arr} + {off}, {p['red']['vexpr']});"
                          if isa == "avx2"
                          else f"vst1q_f32({chunk_arr} + {off}, {p['red']['vexpr']});")
        ak = self.fresh("_ak")
        self.emit(f"for (size_t {ak} = 0; {ak} < {step}; ++{ak}) {{")
        self.ind += 1
        self.emit(f"if ({chunk_arr}[{ak}] > {bv}) {{ {bv} = {chunk_arr}[{ak}]; {bi} = {idx_cast}({var} + {ak}); }}")
        self.ind -= 1
        self.emit("}")
        self.emit(f"{acc} = {self.vset1(isa, 'f32', bv)};")
        self.ind -= 1
        self.emit("}")

    def emit_plan(self, plans: list[dict[str, Any]], s: For, end: str,
                  env: dict[str, Type], isa: str) -> None:
        var, lanes, red = s.var, VLANES[isa], plans[0]["red"]
        reds = plans[0].get("reds") or ([red] if red is not None else [])
        is_sum = bool(reds) and all(r["kind"] == "sum" for r in reds)
        is_argmax = len(reds) == 1 and reds[0]["kind"] == "argmax"
        is_single_sum = len(reds) == 1 and reds[0]["kind"] == "sum"
        is_single_max = len(reds) == 1 and reds[0]["kind"] == "max"
        max_fn = ("_mm512_max_ps" if isa == "avx512"
                  else ("_mm256_max_ps" if isa == "avx2" else "vmaxq_f32"))

        def _emit_red_update(acc_var: str, rdict: dict[str, Any]) -> None:
            if rdict["kind"] == "sum":
                fma_ab = rdict.get("fma_ab")
                if fma_ab is not None:
                    self.emit(f"{acc_var} = {self.vfma(isa, fma_ab[0], fma_ab[1], acc_var)};")
                else:
                    self.emit(f"{acc_var} = {self.vbin(isa, '+', 'f32', acc_var, rdict['vexpr'])};")
            else:
                if isa == "wasm128":
                    self.emit(f"{acc_var} = wasm_f32x4_pmax({acc_var}, {rdict['vexpr']});")
                else:
                    self.emit(f"{acc_var} = {max_fn}({rdict['vexpr']}, {acc_var});")

        luts = plans[0].get("luts", {})
        if luts:
            self.emit(f"if ({end} >= 512) {{")
            self.ind += 1
            for fn_name, lut_var in luts.items():
                self.emit(f"float {lut_var}[256];")
                lk = self.fresh("_lk")
                self.emit(f"for (size_t {lk} = 0; {lk} < 256; ++{lk}) {lut_var}[{lk}] = xl_{fn_name}((uint8_t){lk});")
        self.emit("{")
        self.ind += 1
        self.emit(f"size_t {var} = 0;")
        accs: list[str] = []
        for r in reds:
            acc = self.fresh("_vacc")
            if r["kind"] == "argmax":
                init = r["acc"]
            else:
                init = "0" if r["kind"] == "sum" else "-INFINITY"
            self.emit(f"{self.vtype(isa, 'f32')} {acc} = {self.vset1(isa, 'f32', init)};")
            accs.append(acc)
        # the trip count is rounded down to a whole number of vectors: a plain
        # `var + lanes <= end` lets the optimizer assume var can reach SIZE_MAX
        # (unsigned wrap) and then flags the scalar tail as out-of-bounds UB
        vn = self.fresh("_vn")
        self.emit(f"const size_t {vn} = {end} & ~(size_t){lanes - 1};")
        if (not reds or is_argmax or is_single_sum or is_single_max) and len(plans) > 1:
            step = lanes * len(plans)
            vns = self.fresh("_vns")
            self.emit(f"const size_t {vns} = {end} & ~(size_t){step - 1};")
            if is_single_sum or is_single_max:
                uinit = "0" if is_single_sum else "-INFINITY"
                extra_accs = [self.fresh("_vu") for _ in range(1, len(plans))]
                all_accs = [accs[0], *extra_accs]
                self.emit(f"if ({vns} > 0) {{")
                self.ind += 1
                for ea in extra_accs:
                    self.emit(f"{self.vtype(isa, 'f32')} {ea} = {self.vset1(isa, 'f32', uinit)};")
                self.emit(f"for (; {var} < {vns}; {var} += {step}) {{")
                self.ind += 1
                for av, p in zip(all_accs, plans):
                    for line in p["pre"] + p["lines"]:
                        self.emit(line)
                    p_reds = p.get("reds") or ([p["red"]] if p["red"] is not None else [])
                    _emit_red_update(av, p_reds[0])
                self.ind -= 1
                self.emit("}")

                def _merge_acc(dst: str, src: str) -> None:
                    if is_single_sum:
                        self.emit(f"{dst} = {self.vbin(isa, '+', 'f32', dst, src)};")
                    elif isa == "wasm128":
                        self.emit(f"{dst} = wasm_f32x4_pmax({dst}, {src});")
                    else:
                        self.emit(f"{dst} = {max_fn}({src}, {dst});")

                if len(all_accs) == 4:
                    _merge_acc(all_accs[0], all_accs[1])
                    _merge_acc(all_accs[2], all_accs[3])
                    _merge_acc(all_accs[0], all_accs[2])
                else:
                    for ea in all_accs[1:]:
                        _merge_acc(all_accs[0], ea)
                self.ind -= 1
                self.emit("}")
            else:
                self.emit(f"for (; {var} < {vns}; {var} += {step}) {{")
                self.ind += 1
                if is_argmax:
                    self._emit_argmax_step(plans, var, accs[0], isa, lanes)
                else:
                    for p in plans:
                        for line in p["pre"] + p["lines"]:
                            self.emit(line)
                self.ind -= 1
                self.emit("}")
        self.emit(f"for (; {var} < {vn}; {var} += {lanes}) {{")
        self.ind += 1
        if is_argmax:
            self._emit_argmax_step([plans[0]], var, accs[0], isa, lanes)
        else:
            for line in plans[0]["pre"] + plans[0]["lines"]:
                self.emit(line)
            if is_sum:
                for acc, r in zip(accs, reds):
                    _emit_red_update(acc, r)
            elif reds:
                # max(v, m): on a NaN v the second operand (m) survives, which
                # is exactly what `if (v > m) m = v` does
                _emit_red_update(accs[0], reds[0])
        self.ind -= 1
        self.emit("}")
        if reds and not is_argmax:
            for acc, r in zip(accs, reds):
                tmp = self.fresh("_lane")
                self.emit(f"float {tmp}[{lanes}];")
                if isa == "avx512":
                    self.emit(f"_mm512_storeu_ps({tmp}, {acc});")
                elif isa == "wasm128":
                    self.emit(f"wasm_v128_store({tmp}, {acc});")
                else:
                    self.emit(f"_mm256_storeu_ps({tmp}, {acc});" if isa == "avx2"
                              else f"vst1q_f32({tmp}, {acc});")
                for k in range(lanes):
                    if r["kind"] == "sum":
                        self.emit(f"{r['acc']} += {tmp}[{k}];")
                    else:
                        self.emit(f"{r['acc']} = ({tmp}[{k}] > {r['acc']}) ? {tmp}[{k}] : {r['acc']};")
        self.emit(f"for (; {var} < {end}; ++{var}) {{")
        self.ind += 1
        self.gen_block(s.body, env)
        self.ind -= 1
        self.emit("}")
        self.ind -= 1
        self.emit("}")
        if luts:
            self.ind -= 1
            self.emit("} else {")
            self.ind += 1
            self.emit(f"for (size_t {var} = 0; {var} < {end}; ++{var}) {{")
            self.ind += 1
            self.gen_block(s.body, env)
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")

    def is_zero(self, e: Node) -> bool:
        if not isinstance(e, Num):
            return False
        try:
            return (float(e.raw) if num_is_float(e.raw) else int(e.raw, 0)) == 0
        except ValueError:
            return False

    def expr(self, e: Node) -> str:
        if isinstance(e, Num):
            if num_is_float(e.raw) and e.ty and e.ty.base == "f32":
                return e.raw + "f"
            return e.raw
        if isinstance(e, BoolLit):
            return "true" if e.value else "false"
        if isinstance(e, StrLit):
            data = c_string(e.value)
            return f"xl_str_lit((const uint8_t *){data}, {len(e.value.encode('utf-8'))})"
        if isinstance(e, Ident):
            if e.name in self.ck.genv:
                return cval(self.ck.genv[e.name])
            if not getattr(e, "_is_local", False) and e.name in self.ck.consts:
                return cval(self.ck.consts[e.name])
            if (e.name in self._kulisch_accs and e.name in self._kulisch_declared
                    and self._kulisch_raw_depth == 0
                    and e.name not in getattr(self, "_ren", {})):
                _, kc = self._kulisch_accs[e.name]
                return f"({e.name} + {kc})"
            return e.name
        if isinstance(e, Cast):
            t = self.ck.resolve(e.type)
            return f"(({self.ctype(t)})({self.expr(e.expr)}))"
        if isinstance(e, Un):
            return f"({e.op}{self.expr(e.expr)})"
        if isinstance(e, Bin):
            op = e.op
            if op in ("==", "!=") and e.left.ty is not None and is_str(e.left.ty):
                eq = f"xl_str_eq({self.expr(e.left)}, {self.expr(e.right)})"
                return eq if op == "==" else f"(!{eq})"
            return f"({self.expr(e.left)} {op} {self.expr(e.right)})"
        if isinstance(e, Ternary):
            return f"({self.expr(e.cond)} ? {self.expr(e.a)} : {self.expr(e.b)})"
        if isinstance(e, Call):
            return self.call(e)
        if isinstance(e, AddrOf):
            return f"&({self.expr(e.expr)})"
        if isinstance(e, Field):
            base = self.expr(e.base)
            # a struct pointer auto-dereferences: `p.x` on `&S` is `p->x`
            if e.base.ty is not None and e.base.ty.ptr:
                return f"({base})->{e.name}"
            return f"{base}.{e.name}"
        if isinstance(e, Index):
            ptr, off, dims = self.index_parts(e)
            if e.ty and e.ty.is_array:
                return f"({ptr} + {off})"
            return f"({ptr})[{off}]"
        if isinstance(e, Slice):
            # an array parameter is `T *` in C whatever its rank, so the row
            # stride has to be written out: (x + a * product(rest))
            bt = e.base.ty
            stride = 1
            if bt is not None:
                for d in bt.dims[1:]:
                    stride *= d
            off = self.expr(e.lo) if stride == 1 else f"({self.expr(e.lo)})*{stride}"
            return f"({self.expr(e.base)} + {off})"
        raise XLError(f"codegen: unhandled expr {type(e).__name__}")

    def index_parts(self, e: Index) -> tuple[str, str, tuple[int, ...]]:
        base_ty = e.base.ty
        assert base_ty is not None
        ptr = self.expr(e.base) if base_ty.is_array else ""
        if isinstance(e.base, Ident):
            ptr = e.base.name
        elif isinstance(e.base, Index):
            ptr = self.expr(e.base)
        elif base_ty.ptr and not base_ty.dims:
            # a heap pointer is a single-element array: p[i] is *(p + i)
            ptr = self.expr(e.base)
        terms = []
        for k, ix in enumerate(e.indices):
            stride = 1
            for d in base_ty.dims[k + 1:]:
                stride *= d
            idx = self.expr(ix)
            # normalize to size_t: a signed index would otherwise do signed
            # pointer arithmetic (constant indices are checked non-negative)
            if not isinstance(ix, Num) and not (ix.ty and ix.ty.base == "usize"):
                idx = f"(size_t)({idx})"
            terms.append(idx if stride == 1 else f"({idx})*{stride}")
        off = " + ".join(terms) if terms else "0"
        return ptr, off, base_ty.dims[len(e.indices):]

    def call(self, e: Call) -> str:
        n = e.name
        args = [self.expr(a) for a in e.args]
        if n in self.ck.gfns:
            fn = self.ck.gfns[n]
            binds = getattr(e, "binds", None)
            if binds is None:
                raise XLError(f"codegen: unbound generic call {n!r}")
            return f"xl_{self.spec_name(fn, binds)}({', '.join(args)})"
        if n in self.ck.fns:
            pre = "" if n in self.ck.externs else "xl_"
            return f"{pre}{n}({', '.join(args)})"
        # the C suffix follows the promoted argument type, not args[0]
        f64 = any(a.ty and a.ty.base == "f64" for a in e.args)
        f32 = any(a.ty and a.ty.base == "f32" for a in e.args)
        suff = "" if f64 else ("f" if f32 else "")
        if n in MATH1:
            if "spear_fast" in self.fn_attrs and not f64:
                if n == "tanh":
                    return f"xl_spear_tanh_v2_f32({args[0]})"
                if n == "erf":
                    return f"xl_spear_erf_v2_f32({args[0]})"
            if n == "rsqrt":
                return f"(1.0f/({('sqrtf' if suff else 'sqrt')}({args[0]})))"
            if n == "sigmoid":
                return f"xl_sigmoid_f({args[0]})" if suff == "f" else f"xl_sigmoid_d({args[0]})"
            if n == "abs":
                if suff or f64:
                    return f"fabs{suff}({args[0]})"
                b = e.args[0].ty.base if e.args[0].ty else "i32"
                if b in ("u64", "usize"):
                    return f"({args[0]})"
                return f"llabs((long long)({args[0]}))" if b == "i64" else f"abs({args[0]})"
            return f"{n}{suff}({args[0]})"
        if n in MATH2:
            if n in ("fmin", "fmax"):
                return f"{n}{suff}({args[0]}, {args[1]})"
            return f"{n}{suff}({', '.join(args)})"
        if n in MATH3:
            if n == "clamp":
                return f"xl_clamp({args[0]}, {args[1]}, {args[2]})"
            return f"fma{suff}({', '.join(args)})"
        if n in SPEAR1 or n in SPEAR2:
            return f"xl_{n}{'_d' if f64 else ''}({', '.join(args)})"
        if n in FAST1 or n in FAST2:
            if "spear_fast" in self.fn_attrs and not f64 and n in ("gelu_fast", "spear_fast_gelu"):
                return f"xl_spear_gelu_quintic_f32({args[0]})"
            return f"xl_{n}({', '.join(args)})"
        if n in ("min", "max"):
            op = "<" if n == "min" else ">"
            a, b = args
            return f"(({a}) {op} ({b}) ? ({a}) : ({b}))"
        if n == "select":
            return f"(({args[0]}) ? ({args[1]}) : ({args[2]}))"
        if n == "bits_f32":
            return f"xl_bits_f32({args[0]})"
        if n == "from_bits_f32":
            return f"xl_from_bits_f32({args[0]})"
        if n == "lcg_next":
            return f"xl_lcg_next({args[0]})"
        if n == "popcount":
            return f"xl_popcount({args[0]})"
        if n == "ternlog_u32":
            return (f"xl_ternlog_u32((uint32_t)({args[0]}), (uint32_t)({args[1]}), "
                    f"(uint32_t)({args[2]}), (uint32_t)({args[3]}))")
        if n == "b243_pack5":
            return (f"xl_b243_pack5((int32_t)({args[0]}), (int32_t)({args[1]}), "
                    f"(int32_t)({args[2]}), (int32_t)({args[3]}), (int32_t)({args[4]}))")
        if n == "b243_unpack":
            return f"xl_b243_unpack((uint8_t)({args[0]}), (uint32_t)({args[1]}))"
        if n == "int4_pack2":
            return f"xl_int4_pack2((int32_t)({args[0]}), (int32_t)({args[1]}))"
        if n in ("int4_lo", "int4_hi"):
            return f"xl_{n}((uint8_t)({args[0]}))"
        if n == "bf16_to_f32":
            return f"xl_bf16_to_f32((uint16_t)({args[0]}))"
        if n == "f32_to_bf16":
            return f"xl_f32_to_bf16((float)({args[0]}))"
        if n in ("dp4a_s8", "dp4a_u8s8"):
            return f"xl_{n}((uint32_t)({args[0]}), (uint32_t)({args[1]}), (int32_t)({args[2]}))"
        if n == "fitq2_hash_u32":
            return f"xl_fitq2_hash_u32((uint32_t)({args[0]}), (uint32_t)({args[1]}))"
        if n == "cert_eval":
            sym = safe_cert_symbol(e.args[0].value)
            sfx = "f64" if (e.args[1].ty is not None and e.args[1].ty.base == "f64") else "f32"
            ct = "double" if sfx == "f64" else "float"
            return f"xl_cert_eval_{sym}_{sfx}(({ct})({args[1]}))"
        if n == "view1d_make":
            elem = "f64" if (e.args[0].ty is not None and e.args[0].ty.base == "f64") else "f32"
            return f"xl_view1d_{elem}_make({args[0]}, (size_t)({args[1]}), (ptrdiff_t)({args[2]}))"
        if n == "view1d_slice":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view1d_f32"
            return f"xl_{vb}_slice({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}), (ptrdiff_t)({args[3]}), {args[4]})"
        if n == "view1d_get":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view1d_f32"
            return f"xl_{vb}_get({args[0]}, (size_t)({args[1]}))"
        if n == "view1d_set":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view1d_f32"
            ct = "double" if vb.endswith("f64") else "float"
            return f"xl_{vb}_set({args[0]}, (size_t)({args[1]}), ({ct})({args[2]}))"
        if n == "view2d_make":
            elem = "f64" if (e.args[0].ty is not None and e.args[0].ty.base == "f64") else "f32"
            return (f"xl_view2d_{elem}_make({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}), "
                    f"(ptrdiff_t)({args[3]}), (ptrdiff_t)({args[4]}))")
        if n == "view2d_transpose":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view2d_f32"
            return f"xl_{vb}_transpose({args[0]})"
        if n == "view2d_subview":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view2d_f32"
            return (f"xl_{vb}_subview({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}), "
                    f"(size_t)({args[3]}), (size_t)({args[4]}), {args[5]})")
        if n == "view2d_get":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view2d_f32"
            return f"xl_{vb}_get({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}))"
        if n == "view2d_set":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view2d_f32"
            ct = "double" if vb.endswith("f64") else "float"
            return f"xl_{vb}_set({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}), ({ct})({args[3]}))"
        if n in ("warp_reduce_sum_f32", "warp_reduce_max_f32"):
            return f"xl_{n}((float)({args[0]}))"
        if n == "warp_reduce_sum_f64":
            return f"xl_warp_reduce_sum_f64((double)({args[0]}))"
        if n == "print":
            t = e.args[0].ty
            a = args[0]
            if t is not None and is_str(t):
                return f"fwrite(({a}).data, 1, ({a}).len, stdout)"
            b = t.base if t is not None else "i32"
            if b == "f32":
                return f'printf("%.9g", (double)({a}))'
            if b == "f64":
                return f'printf("%.17g", (double)({a}))'
            if b in ("u64", "usize"):
                return f'printf("%llu", (unsigned long long)({a}))'
            if b == "bool":
                return f'printf("%d", (int)({a}))'
            return f'printf("%lld", (long long)({a}))'
        if n == "newline":
            return "putchar('\\n')"
        if n == "alloc":
            return f"((uint8_t *)malloc((size_t)({args[0]})))"
        if n == "free":
            return f"free((void *)({args[0]}))"
        if n in STR_FNS:
            return f"xl_{n}({', '.join(args)})"
        raise XLError(f"codegen: unknown call {n!r}")


# --------------------------------------------------------------------------
# Freestanding WASM32 SIMD128 backend (0 imports)
# --------------------------------------------------------------------------

WASM_PREAMBLE = [
    "/* generated by xlc --target wasm (freestanding, 0 imports) - do not edit */",
    "#include <stdbool.h>",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#if defined(__wasm_simd128__)",
    "#include <wasm_simd128.h>",
    "static inline v128_t xl_vround_wasm128(v128_t v) {",
    "    v128_t h = wasm_v128_or(wasm_v128_and(v, wasm_i32x4_splat((int)0x80000000u)),",
    "                            wasm_f32x4_splat(0.5f));",
    "    return wasm_f32x4_trunc(wasm_f32x4_add(v, h));",
    "}",
    "#endif",
    "",
    "#ifndef INFINITY",
    "#define INFINITY (__builtin_inff())",
    "#endif",
    "",
    "/* freestanding memory ops (avoid libc imports) */",
    "__attribute__((noinline)) void *xl_wasm_memcpy(void *dst, const void *src, size_t n) {",
    "    unsigned char *d = (unsigned char *)dst;",
    "    const unsigned char *s = (const unsigned char *)src;",
    "    for (size_t i = 0; i < n; ++i) d[i] = s[i];",
    "    return dst;",
    "}",
    "__attribute__((noinline)) void *xl_wasm_memset(void *dst, int v, size_t n) {",
    "    unsigned char *d = (unsigned char *)dst;",
    "    for (size_t i = 0; i < n; ++i) d[i] = (unsigned char)v;",
    "    return dst;",
    "}",
    "#if defined(__wasm__)",
    "void *memcpy(void *dst, const void *src, size_t n) { return xl_wasm_memcpy(dst, src, n); }",
    "void *memset(void *dst, int v, size_t n) { return xl_wasm_memset(dst, v, n); }",
    "#endif",
    "",
    "/* bump allocator over linear memory (exported for host buffer staging) */",
    "#if defined(__wasm__)",
    "extern unsigned char __heap_base;",
    "static size_t _xl_wasm_top = 0;",
    '__attribute__((export_name("xl_wasm_reset")))',
    "void xl_wasm_reset(void) { _xl_wasm_top = (size_t)&__heap_base; }",
    '__attribute__((export_name("xl_wasm_alloc")))',
    "uint32_t xl_wasm_alloc(uint32_t bytes) {",
    "    if (_xl_wasm_top == 0) _xl_wasm_top = (size_t)&__heap_base;",
    "    size_t aligned = (_xl_wasm_top + 15u) & ~(size_t)15u;",
    "    size_t next = aligned + (size_t)bytes;",
    "    size_t mem_bytes = (size_t)__builtin_wasm_memory_size(0) * 65536u;",
    "    if (next > mem_bytes) {",
    "        size_t need = ((next - mem_bytes) + 65535u) / 65536u;",
    "        (void)__builtin_wasm_memory_grow(0, need);",
    "    }",
    "    _xl_wasm_top = next;",
    "    return (uint32_t)aligned;",
    "}",
    "#endif",
    "",
    "/* bit reinterpretation */",
    "static inline uint32_t xl_bits_f32(float x) { uint32_t u; xl_wasm_memcpy(&u, &x, 4); return u; }",
    "static inline float xl_from_bits_f32(uint32_t u) { float x; xl_wasm_memcpy(&x, &u, 4); return x; }",
    "static inline uint32_t xl_lcg_next(uint32_t s) { return s * 1664525u + 1013904223u; }",
    "static inline int xl_popcount(uint64_t x) { return __builtin_popcountll(x); }",
    "static inline float xl_clamp_f(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }",
    "static inline double xl_clamp_d(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }",
    "static inline int64_t xl_clamp_i(int64_t x, int64_t lo, int64_t hi) { return x < lo ? lo : (x > hi ? hi : x); }",
    "#define xl_clamp(x, lo, hi) _Generic((x), float: xl_clamp_f, double: xl_clamp_d, default: xl_clamp_i)(x, lo, hi)",
    "",
    "/* freestanding math (zero libm imports) */",
    "static inline float xl_fabsf(float x) { return __builtin_fabsf(x); }",
    "static inline double xl_fabs(double x) { return __builtin_fabs(x); }",
    "static inline float xl_fmaxf(float a, float b) { return a > b ? a : (b == b ? b : a); }",
    "static inline float xl_fminf(float a, float b) { return a < b ? a : (b == b ? b : a); }",
    "static inline double xl_fmax(double a, double b) { return a > b ? a : (b == b ? b : a); }",
    "static inline double xl_fmin(double a, double b) { return a < b ? a : (b == b ? b : a); }",
    "static inline float xl_roundf(float x) { return __builtin_truncf(x + (x >= 0.0f ? 0.5f : -0.5f)); }",
    "static inline double xl_round(double x) { return __builtin_trunc(x + (x >= 0.0 ? 0.5 : -0.5)); }",
    "static inline float xl_exp_fast(float x) {",
    "    if (x > 88.7f) x = 88.7f;",
    "    if (x < -87.3f) return 0.0f;",
    "    float k = __builtin_floorf(x * 1.4426950408889634f + 0.5f);",
    "    float r = x - k * 0.6931471805599453f;",
    "    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));",
    "    int ki = (int)k + 127;",
    "    if (ki <= 0) return 0.0f;",
    "    if (ki >= 255) return INFINITY;",
    "    return p * xl_from_bits_f32((uint32_t)ki << 23);",
    "}",
    "static inline double xl_exp_d(double x) {",
    "    if (x > 709.0) x = 709.0;",
    "    if (x < -708.0) return 0.0;",
    "    double k = __builtin_floor(x * 1.4426950408889634 + 0.5);",
    "    double r = x - k * 0.6931471805599453;",
    "    double p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666 + r * (0.041666666666666664 + r * (0.008333333333333333 + r * 0.001388888888888889)))));",
    "    int ki = (int)k;",
    "    double s = 1.0;",
    "    if (ki > 0) { for (int i = 0; i < ki; ++i) s *= 2.0; }",
    "    else if (ki < 0) { for (int i = 0; i < -ki; ++i) s *= 0.5; }",
    "    return p * s;",
    "}",
    "static inline float xl_log_fast(float x) {",
    "    if (x <= 0.0f) return -INFINITY;",
    "    uint32_t u = xl_bits_f32(x);",
    "    int e = (int)((u >> 23) & 0xFFu) - 127;",
    "    float m = xl_from_bits_f32((u & 0x007FFFFFu) | 0x3F800000u);",
    "    if (m > 1.41421356f) { m *= 0.5f; e += 1; }",
    "    float t = (m - 1.0f) / (m + 1.0f);",
    "    float t2 = t * t;",
    "    float l = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * (0.14285715f + t2 * 0.11111111f))));",
    "    return l + (float)e * 0.6931471805599453f;",
    "}",
    "static inline float xl_sigmoid_f(float x) { return 1.0f / (1.0f + xl_exp_fast(-x)); }",
    "static inline double xl_sigmoid_d(double x) { return 1.0 / (1.0 + xl_exp_d(-x)); }",
    "static inline float xl_sigmoid_fast(float x) { return xl_sigmoid_f(x); }",
    "static inline float xl_silu_fast(float x) { return x * xl_sigmoid_f(x); }",
    "static inline float xl_tanh_fast(float x) {",
    "    if (x > 15.0f) return 1.0f;",
    "    if (x < -15.0f) return -1.0f;",
    "    float e2 = xl_exp_fast(2.0f * x);",
    "    return (e2 - 1.0f) / (e2 + 1.0f);",
    "}",
    "static inline float xl_gelu_fast(float x) {",
    "    return 0.5f * x * (1.0f + xl_tanh_fast(0.7978845608f * (x + 0.044715f * x * x * x)));",
    "}",
    "static inline float xl_softplus(float x) { float ax = xl_fabsf(x); return xl_fmaxf(x, 0.0f) + xl_log_fast(1.0f + xl_exp_fast(-ax)); }",
    "static inline float xl_softplus_fast(float x) { return xl_softplus(x); }",
    "static inline float xl_mish(float x) { return x * xl_tanh_fast(xl_softplus(x)); }",
    "static inline float xl_mish_fast(float x) { return xl_mish(x); }",
    "static inline float xl_swiglu(float g, float u) { return u * xl_silu_fast(g); }",
    "static inline float xl_swiglu_fast(float g, float u) { return xl_swiglu(g, u); }",
    "static inline float xl_erf_fast(float x) {",
    "    float ax = xl_fabsf(x);",
    "    float t = 1.0f / (1.0f + 0.3275911f * ax);",
    "    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * xl_exp_fast(-ax * ax);",
    "    return x < 0.0f ? -y : y;",
    "}",
    "static inline float xl_normcdf(float x) { return 0.5f * (1.0f + xl_erf_fast(x * 0.7071067811865476f)); }",
    "static inline float xl_normcdf_fast(float x) { return xl_normcdf(x); }",
    "static inline float xl_spear_fast_silu(float x) { return 1.016356f * xl_fmaxf(0.0f, x) - 0.1584898f; }",
    "static inline float xl_spear_fast_gelu(float x) { return 1.0107188f * xl_fmaxf(0.0f, x) - 0.0576841f; }",
    "static inline float xl_spear_fast_sigmoid(float x) { return 0.619014f * x / (1.369594f + xl_fabsf(x)) + 0.5f; }",
    "static inline float xl_spear_fast_tanh(float x) { return 1.0070474f * xl_clamp_f(x, -0.808092f, 1.0f) - 0.0675871f; }",
    "static inline float xl_spear_fast_softplus(float x) { return 0.940496f * xl_fmaxf(0.0f, x) + 0.2599381f; }",
    "static inline float xl_spear_fast_mish(float x) { return 1.0300377f * xl_fmaxf(0.0f, x) - 0.1372095f; }",
    "static inline float xl_spear_fast_normcdf(float x) { return 0.598605f * x / (0.745251f + xl_fabsf(x)) + 0.5f; }",
    "static inline float xl_spear_fast_swiglu(float g, float u) { return u * (1.020356f * xl_fmaxf(0.0f, g) - 0.198136f); }",
    "static inline uint32_t xl_ternlog_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t imm8) {",
    "    uint32_t na = ~a, nb = ~b, nc = ~c, r = 0u;",
    "    r |= (na & nb & nc) & (0u - ((imm8 >> 0) & 1u));",
    "    r |= (na & nb &  c) & (0u - ((imm8 >> 1) & 1u));",
    "    r |= (na &  b & nc) & (0u - ((imm8 >> 2) & 1u));",
    "    r |= (na &  b &  c) & (0u - ((imm8 >> 3) & 1u));",
    "    r |= ( a & nb & nc) & (0u - ((imm8 >> 4) & 1u));",
    "    r |= ( a & nb &  c) & (0u - ((imm8 >> 5) & 1u));",
    "    r |= ( a &  b & nc) & (0u - ((imm8 >> 6) & 1u));",
    "    r |= ( a &  b &  c) & (0u - ((imm8 >> 7) & 1u));",
    "    return r;",
    "}",
    "/* packed format built-ins */",
    "static inline uint8_t xl_b243_pack5(int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4) {",
    "    int32_t d0 = t0 < -1 ? 0 : (t0 > 1 ? 2 : t0 + 1);",
    "    int32_t d1 = t1 < -1 ? 0 : (t1 > 1 ? 2 : t1 + 1);",
    "    int32_t d2 = t2 < -1 ? 0 : (t2 > 1 ? 2 : t2 + 1);",
    "    int32_t d3 = t3 < -1 ? 0 : (t3 > 1 ? 2 : t3 + 1);",
    "    int32_t d4 = t4 < -1 ? 0 : (t4 > 1 ? 2 : t4 + 1);",
    "    return (uint8_t)(d0 + 3 * (d1 + 3 * (d2 + 3 * (d3 + 3 * d4))));",
    "}",
    "static inline int32_t xl_b243_unpack(uint8_t b, uint32_t idx) {",
    "    static const uint32_t p3[5] = {1u, 3u, 9u, 27u, 81u};",
    "    if (idx >= 5u) return 0;",
    "    return (int32_t)(((uint32_t)b / p3[idx]) % 3u) - 1;",
    "}",
    "static inline uint8_t xl_int4_pack2(int32_t lo, int32_t hi) {",
    "    return (uint8_t)(((uint32_t)lo & 0xFu) | (((uint32_t)hi & 0xFu) << 4));",
    "}",
    "static inline int32_t xl_int4_lo(uint8_t b) {",
    "    int32_t v = (int32_t)((uint32_t)b & 0xFu);",
    "    return (v >= 8) ? (v - 16) : v;",
    "}",
    "static inline int32_t xl_int4_hi(uint8_t b) {",
    "    int32_t v = (int32_t)(((uint32_t)b >> 4) & 0xFu);",
    "    return (v >= 8) ? (v - 16) : v;",
    "}",
    "static inline float xl_bf16_to_f32(uint16_t bits) { return xl_from_bits_f32((uint32_t)bits << 16); }",
    "static inline uint16_t xl_f32_to_bf16(float x) {",
    "    uint32_t u = xl_bits_f32(x);",
    "    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (uint16_t)((u >> 16) | 0x0040u);",
    "    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);",
    "}",
    "/* Kulisch EFT with pure Veltkamp TwoProd (zero libm fma import) */",
    "static inline void xl_kulisch_add_f64(double *sum, double *comp, double x) {",
    "    double s = *sum + x;",
    "    double v = s - *sum;",
    "    double e = (*sum - (s - v)) + (x - v);",
    "    *sum = s;",
    "    *comp += e;",
    "}",
    "static inline void xl_kulisch_add_f32(float *sum, float *comp, float x) {",
    "    float s = *sum + x;",
    "    float v = s - *sum;",
    "    float e = (*sum - (s - v)) + (x - v);",
    "    *sum = s;",
    "    *comp += e;",
    "}",
    "static inline void xl_kulisch_fma_f64(double *sum, double *comp, double a, double b) {",
    "    double p = a * b;",
    "    double ca = 134217729.0 * a; double ah = ca - (ca - a); double al = a - ah;",
    "    double cb = 134217729.0 * b; double bh = cb - (cb - b); double bl = b - bh;",
    "    double pe = ((ah * bh - p) + ah * bl + al * bh) + al * bl;",
    "    xl_kulisch_add_f64(sum, comp, p);",
    "    *comp += pe;",
    "}",
    "static inline void xl_kulisch_fma_f32(float *sum, float *comp, float a, float b) {",
    "    float p = a * b;",
    "    float ca = 4097.0f * a; float ah = ca - (ca - a); float al = a - ah;",
    "    float cb = 4097.0f * b; float bh = cb - (cb - b); float bl = b - bh;",
    "    float pe = ((ah * bh - p) + ah * bl + al * bh) + al * bl;",
    "    xl_kulisch_add_f32(sum, comp, p);",
    "    *comp += pe;",
    "}",
    "static inline void xl_kulisch_combine_f64(double *s1, double *c1, double s2, double c2) {",
    "    xl_kulisch_add_f64(s1, c1, s2);",
    "    *c1 += c2;",
    "}",
    "static inline void xl_kulisch_combine_f32(float *s1, float *c1, float s2, float c2) {",
    "    xl_kulisch_add_f32(s1, c1, s2);",
    "    *c1 += c2;",
    "}",
    "static inline float xl_warp_reduce_sum_f32(float v) { return v; }",
    "static inline float xl_warp_reduce_max_f32(float v) { return v; }",
    "static inline double xl_warp_reduce_sum_f64(double v) { return v; }",
    "/* FITQ 2.0 / EXL3 dp4a & frozen hash helpers (freestanding) */",
    "static inline int32_t xl_dp4a_s8(uint32_t a, uint32_t b, int32_t acc) {",
    "    int32_t sum = acc;",
    "    for (int k = 0; k < 4; ++k) {",
    "        uint32_t ba = (a >> (k * 8)) & 0xFFu;",
    "        uint32_t bb = (b >> (k * 8)) & 0xFFu;",
    "        int32_t sa = (ba >= 128u) ? ((int32_t)ba - 256) : (int32_t)ba;",
    "        int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb;",
    "        sum += sa * sb;",
    "    }",
    "    return sum;",
    "}",
    "static inline int32_t xl_dp4a_u8s8(uint32_t a, uint32_t b, int32_t acc) {",
    "    int32_t sum = acc;",
    "    for (int k = 0; k < 4; ++k) {",
    "        int32_t ua = (int32_t)((a >> (k * 8)) & 0xFFu);",
    "        uint32_t bb = (b >> (k * 8)) & 0xFFu;",
    "        int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb;",
    "        sum += ua * sb;",
    "    }",
    "    return sum;",
    "}",
    "static inline uint32_t xl_fitq2_hash_u32(uint32_t st, uint32_t lane) {",
    "    static const uint32_t k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};",
    "    static const uint32_t k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};",
    "    uint32_t ph = lane & 3u;",
    "    return (lane & 4u) ? (st * k1[ph]) : (st * k0[ph]);",
    "}",
    "/* dynamic & strided views (freestanding, 0 imports) */",
    "typedef struct { float *data; size_t len; ptrdiff_t stride; } xl_view1d_f32;",
    "typedef struct { float *data; size_t rows; size_t cols; ptrdiff_t row_stride; ptrdiff_t col_stride; } xl_view2d_f32;",
    "static inline xl_view1d_f32 xl_view1d_f32_make(float *data, size_t len, ptrdiff_t stride) { xl_view1d_f32 v = {data, len, stride}; return v; }",
    "static inline int xl_view1d_f32_slice(xl_view1d_f32 src, size_t start, size_t len, ptrdiff_t step, xl_view1d_f32 *out) { if (!out || step == 0) return -1; if (len == 0) { out->data = src.data; out->len = 0; out->stride = src.stride * step; return 0; } if (start >= src.len) return -1; ptrdiff_t last = (ptrdiff_t)start + (ptrdiff_t)(len - 1) * step; if (last < 0 || (size_t)last >= src.len) return -1; out->data = src.data + (ptrdiff_t)start * src.stride; out->len = len; out->stride = src.stride * step; return 0; }",
    "static inline float xl_view1d_f32_get(xl_view1d_f32 v, size_t i) { return v.data[(ptrdiff_t)i * v.stride]; }",
    "static inline void xl_view1d_f32_set(xl_view1d_f32 v, size_t i, float val) { v.data[(ptrdiff_t)i * v.stride] = val; }",
    "static inline xl_view2d_f32 xl_view2d_f32_make(float *data, size_t rows, size_t cols, ptrdiff_t rs, ptrdiff_t cs) { xl_view2d_f32 v = {data, rows, cols, rs, cs}; return v; }",
    "static inline xl_view2d_f32 xl_view2d_f32_transpose(xl_view2d_f32 v) { xl_view2d_f32 t = {v.data, v.cols, v.rows, v.col_stride, v.row_stride}; return t; }",
    "static inline int xl_view2d_f32_subview(xl_view2d_f32 src, size_t r0, size_t c0, size_t rows, size_t cols, xl_view2d_f32 *out) { if (!out || r0 + rows > src.rows || c0 + cols > src.cols) return -1; out->data = src.data + (ptrdiff_t)r0 * src.row_stride + (ptrdiff_t)c0 * src.col_stride; out->rows = rows; out->cols = cols; out->row_stride = src.row_stride; out->col_stride = src.col_stride; return 0; }",
    "static inline float xl_view2d_f32_get(xl_view2d_f32 v, size_t r, size_t c) { return v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride]; }",
    "static inline void xl_view2d_f32_set(xl_view2d_f32 v, size_t r, size_t c, float val) { v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride] = val; }",
    "typedef struct { double *data; size_t len; ptrdiff_t stride; } xl_view1d_f64;",
    "typedef struct { double *data; size_t rows; size_t cols; ptrdiff_t row_stride; ptrdiff_t col_stride; } xl_view2d_f64;",
    "static inline xl_view1d_f64 xl_view1d_f64_make(double *data, size_t len, ptrdiff_t stride) { xl_view1d_f64 v = {data, len, stride}; return v; }",
    "static inline int xl_view1d_f64_slice(xl_view1d_f64 src, size_t start, size_t len, ptrdiff_t step, xl_view1d_f64 *out) { if (!out || step == 0) return -1; if (len == 0) { out->data = src.data; out->len = 0; out->stride = src.stride * step; return 0; } if (start >= src.len) return -1; ptrdiff_t last = (ptrdiff_t)start + (ptrdiff_t)(len - 1) * step; if (last < 0 || (size_t)last >= src.len) return -1; out->data = src.data + (ptrdiff_t)start * src.stride; out->len = len; out->stride = src.stride * step; return 0; }",
    "static inline double xl_view1d_f64_get(xl_view1d_f64 v, size_t i) { return v.data[(ptrdiff_t)i * v.stride]; }",
    "static inline void xl_view1d_f64_set(xl_view1d_f64 v, size_t i, double val) { v.data[(ptrdiff_t)i * v.stride] = val; }",
    "static inline xl_view2d_f64 xl_view2d_f64_make(double *data, size_t rows, size_t cols, ptrdiff_t rs, ptrdiff_t cs) { xl_view2d_f64 v = {data, rows, cols, rs, cs}; return v; }",
    "static inline xl_view2d_f64 xl_view2d_f64_transpose(xl_view2d_f64 v) { xl_view2d_f64 t = {v.data, v.cols, v.rows, v.col_stride, v.row_stride}; return t; }",
    "static inline int xl_view2d_f64_subview(xl_view2d_f64 src, size_t r0, size_t c0, size_t rows, size_t cols, xl_view2d_f64 *out) { if (!out || r0 + rows > src.rows || c0 + cols > src.cols) return -1; out->data = src.data + (ptrdiff_t)r0 * src.row_stride + (ptrdiff_t)c0 * src.col_stride; out->rows = rows; out->cols = cols; out->row_stride = src.row_stride; out->col_stride = src.col_stride; return 0; }",
    "static inline double xl_view2d_f64_get(xl_view2d_f64 v, size_t r, size_t c) { return v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride]; }",
    "static inline void xl_view2d_f64_set(xl_view2d_f64 v, size_t r, size_t c, double val) { v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride] = val; }",
    "",
]


class WasmCodegen(Codegen):
    """Emit freestanding, zero-import C99 tailored for clang --target=wasm32 -msimd128."""

    def gen_fn(self, fn: Fn, cname: Optional[str] = None,
               params: Optional[list[tuple[str, Type]]] = None,
               ret: Optional[Type] = None) -> list[str]:
        lines = super().gen_fn(fn, cname=cname, params=params, ret=ret)
        name = cname or fn.name
        if "export" in fn.attrs:
            out = []
            for ln in lines:
                if ln.startswith("XL_EXPORT "):
                    out.append(f'__attribute__((export_name("xl_{name}")))')
                    out.append(ln[len("XL_EXPORT "):])
                else:
                    out.append(ln)
            return out
        return lines

    def generate(self) -> str:
        fns: list[str] = []
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                fns.extend(self.gen_fn(d))
                fns.append("")
        out = list(WASM_PREAMBLE)
        if getattr(self, "certs", None):
            out.append(emit_cert_c(self.certs, cuda=False))
        for d in self.prog.decls:
            if isinstance(d, StructDecl):
                out.extend(self.gen_struct(d))
                out.append("")
        for d in self.prog.decls:
            if isinstance(d, Fn) and d.extern:
                raise XLError(
                    f"wasm target: extern function {d.name!r} would require a host import "
                    f"(0-import invariant)", d.line, d.col)
        specs = self.specializations()
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                params, ret = self.ck.fns[d.name]
                sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
                if "export" in d.attrs:
                    out.append(f'__attribute__((export_name("xl_{d.name}")))')
                    out.append(f"{self.ctype(ret)} xl_{d.name}({sig});")
                else:
                    out.append(f"static inline {self.ctype(ret)} xl_{d.name}({sig});")
        for fn, _, name, params, ret in specs:
            sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
            if "export" in fn.attrs:
                out.append(f'__attribute__((export_name("xl_{name}")))')
                out.append(f"{self.ctype(ret)} xl_{name}({sig});")
            else:
                out.append(f"static inline {self.ctype(ret)} xl_{name}({sig});")
        out.append("")
        out.extend(fns)
        for fn, binds, name, _, _ in specs:
            params, ret = self.ck.recheck_instance(fn, binds)
            old = self.ck.genv
            self.ck.genv = dict(binds)
            try:
                out.extend(self.gen_fn(fn, cname=name, params=params, ret=ret))
            finally:
                self.ck.genv = old
            out.append("")
        return "\n".join(out) + "\n"

    def call(self, e: Call) -> str:
        n = e.name
        if n in ("print", "newline", "alloc", "free") or n in STR_FNS:
            raise XLError(
                f"wasm target: builtin {n!r} requires host/libc imports (violates 0-import invariant)",
                e.line, e.col)
        args = [self.expr(a) for a in e.args]
        f64 = any(a.ty and a.ty.base == "f64" for a in e.args)
        f32 = any(a.ty and a.ty.base == "f32" for a in e.args)
        if n == "fabs":
            return f"xl_fabs({args[0]})" if f64 else f"xl_fabsf({args[0]})"
        if n == "sqrt":
            return f"__builtin_sqrt({args[0]})" if f64 else f"__builtin_sqrtf({args[0]})"
        if n == "round":
            return f"xl_round({args[0]})" if f64 else f"xl_roundf({args[0]})"
        if n in ("floor", "ceil", "trunc"):
            sfx = "" if f64 else "f"
            return f"__builtin_{n}{sfx}({args[0]})"
        if n == "fmax":
            return f"xl_fmax({args[0]}, {args[1]})" if f64 else f"xl_fmaxf({args[0]}, {args[1]})"
        if n == "fmin":
            return f"xl_fmin({args[0]}, {args[1]})" if f64 else f"xl_fminf({args[0]}, {args[1]})"
        if n == "exp":
            return f"xl_exp_d({args[0]})" if f64 else f"xl_exp_fast({args[0]})"
        if n == "log":
            return f"xl_log_fast((float)({args[0]}))"
        if n == "tanh":
            return f"xl_tanh_fast((float)({args[0]}))"
        if n == "erf":
            return f"xl_erf_fast((float)({args[0]}))"
        if n == "fma":
            return f"(({args[0]}) * ({args[1]}) + ({args[2]}))"
        if n == "rsqrt":
            return f"(1.0/(__builtin_sqrt({args[0]})))" if f64 else f"(1.0f/(__builtin_sqrtf({args[0]})))"
        return super().call(e)


def _read_uleb128(data: bytes, pos: int) -> tuple[int, int]:
    val, shift = 0, 0
    while True:
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def verify_wasm_zero_imports(wasm_bytes: bytes) -> dict[str, Any]:
    """Parse a WASM binary and verify magic/version, imports == 0, exports, SIMD128."""
    return _verify_wasm_zero_imports(wasm_bytes, error_cls=XLError)


def has_wasm_toolchain(clang: str = "clang") -> tuple[bool, str]:
    """Return (available, detail) for freestanding wasm32 -msimd128 linking."""
    return _has_wasm_toolchain(clang=clang)


def _validate_program_certs(
    ck: Checker,
    certs: Optional[list[dict[str, Any]]],
    *,
    require_if_used: bool = False,
) -> list[dict[str, Any]]:
    verified: list[dict[str, Any]] = []
    by_sym: dict[str, dict[str, Any]] = {}
    if certs:
        for raw in certs:
            vc = verify_cert_payload(raw, error_cls=XLError)
            sym = safe_cert_symbol(vc["name"])
            if sym in by_sym:
                raise XLError(f"duplicate certificate name {vc['name']!r}")
            by_sym[sym] = vc
            verified.append(vc)
    has_cert_attr = bool(ck.fn_cert_names)
    has_cert_eval = bool(ck.used_certs)
    if require_if_used and (has_cert_attr or has_cert_eval) and not verified:
        raise XLError("@certified / cert_eval requires at least one verified --cert-json")
    if verified or require_if_used:
        for sym in sorted(ck.used_certs):
            if sym not in by_sym:
                raise XLError(f"missing verified --cert-json for certificate {sym!r}")
    return verified


def _manifest_entries(prog: Program, ck: Checker, cg: Codegen,
                      target: str = "c",
                      certs: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
    cert_map: dict[str, dict[str, Any]] = {}
    if certs:
        for raw in certs:
            vc = verify_cert_payload(raw, error_cls=XLError)
            cert_map[safe_cert_symbol(vc["name"])] = vc
    manifest = []

    def entry(name: str, params: list[tuple[str, Type]], ret: Type,
              d: Fn) -> dict[str, Any]:
        e: dict[str, Any] = {
            "name": name,
            "target": target,
            "ret": str(ret),
            "ret_base": ret.base,
            "args": [
                {"name": n, "type": str(t), "base": t.base,
                 "dims": list(t.dims), "len": t.flat if t.is_array else 1,
                 "array": t.is_array}
                for n, t in params
            ],
        }
        if getattr(d, "file", None):
            e["module"] = os.path.splitext(os.path.basename(d.file))[0]
        if "persistent" in d.attrs:
            e["persistent"] = {"deadline_s": cg._persistent_deadline(d)}
        pfmt = cg._packed_fmt(d)
        if pfmt is not None:
            e["packed"] = pfmt
        wwidth = cg._warp_reduce_width(d)
        if wwidth is not None:
            e["warp_reduce"] = wwidth
        if "kulisch" in d.attrs:
            e["kulisch"] = True
        if "pure" in d.attrs:
            e["pure"] = True
        if "no_alloc" in d.attrs:
            e["no_alloc"] = True
        if "no_io" in d.attrs:
            e["no_io"] = True
        if "prop" in d.attrs:
            e["prop"] = True
        if "certified" in d.attrs and cert_map:
            cname = ck.fn_cert_names.get(d.name)
            if cname is not None:
                vc = cert_map[safe_cert_symbol(cname)]
            elif len(cert_map) == 1:
                vc = next(iter(cert_map.values()))
            else:
                vc = None
            if vc is not None:
                e["certified"] = {
                    "name": vc["name"],
                    "sha256": vc["sha256"],
                    "sup_bound": vc["sup_bound"],
                    "domain": vc["domain"],
                }
        return e

    for d in prog.decls:
        if not (isinstance(d, Fn) and "export" in d.attrs):
            continue
        if d.generics:
            for fn, _, name, params, ret in cg.specializations():
                if fn is d:
                    manifest.append(entry(name, params, ret, d))
        else:
            params, ret = ck.fns[d.name]
            manifest.append(entry(d.name, params, ret, d))
    return manifest


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def generate(prog: Program, *,
             certs: Optional[list[dict[str, Any]]] = None,
             require_certs: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """Check a merged program, emit one C translation unit and its manifest."""
    ck = Checker(prog)
    ck.check()
    verified = _validate_program_certs(ck, certs, require_if_used=require_certs)
    c = Codegen(prog, ck)
    c.certs = verified
    code = c.generate()
    return code, _manifest_entries(prog, ck, c, target="c", certs=verified)


def generate_wasm(prog: Program, *,
                  certs: Optional[list[dict[str, Any]]] = None,
                  require_certs: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """Check a merged program and emit freestanding 0-import WASM32 SIMD128 C99."""
    ck = Checker(prog)
    ck.check()
    verified = _validate_program_certs(ck, certs, require_if_used=require_certs)
    c = WasmCodegen(prog, ck)
    c.certs = verified
    code = c.generate()
    return code, _manifest_entries(prog, ck, c, target="wasm", certs=verified)


def compile_source(src: str, *,
                   certs: Optional[list[dict[str, Any]]] = None,
                   require_certs: bool = False) -> tuple[str, list[dict[str, Any]]]:
    prog = Parser(lex(src)).parse()
    for d in prog.decls:
        if isinstance(d, Import):
            raise XLError("import needs a file to resolve against: compile the file",
                          d.line, d.col)
    return generate(prog, certs=certs, require_certs=require_certs)


def compile_wasm_source(src: str, *,
                        certs: Optional[list[dict[str, Any]]] = None,
                        require_certs: bool = False) -> tuple[str, list[dict[str, Any]]]:
    prog = Parser(lex(src)).parse()
    for d in prog.decls:
        if isinstance(d, Import):
            raise XLError("import needs a file to resolve against: compile the file",
                          d.line, d.col)
    return generate_wasm(prog, certs=certs, require_certs=require_certs)


def compile_wasm_binary(src: str, out_wasm: str, *, clang: str = "clang",
                        extra_flags: tuple[str, ...] = (),
                        certs: Optional[list[dict[str, Any]]] = None,
                        require_certs: bool = False) -> dict[str, Any]:
    """Compile XL source -> freestanding wasm32 -msimd128 binary, assert imports == 0."""
    import subprocess
    import tempfile
    c_code, manifest = compile_wasm_source(src, certs=certs, require_certs=require_certs)
    with tempfile.TemporaryDirectory() as tmp:
        c_path = os.path.join(tmp, "module.c")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(c_code)
        cmd = [
            clang, "--target=wasm32", "-O3", "-msimd128", "-mbulk-memory",
            "-fno-math-errno", "-ffreestanding", "-fno-builtin", "-nostdlib",
            "-Wl,--no-entry", "-Wl,--export-memory",
            *extra_flags, c_path, "-o", out_wasm,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise XLError(f"wasm32 clang failed:\n{r.stderr}")
    with open(out_wasm, "rb") as f:
        info = verify_wasm_zero_imports(f.read())
    if info["imports"] != 0:
        raise XLError(f"wasm32 binary has {info['imports']} imports (expected 0)")
    info["manifest"] = manifest
    return info


def load_modules(root: str, sources: dict[str, str]) -> Program:
    """Parse `root` and everything it imports, dependencies first.

    Fills `sources` (path -> text) for error rendering. Imports are resolved
    as `<name>.xl` next to the importing file; each file is loaded once."""
    decls: list[Any] = []
    done: set[str] = set()

    def visit(path: str, imp: Optional[Import], stack: list[tuple[str, str]]) -> None:
        key = os.path.normcase(os.path.abspath(path))
        if key in done:
            return
        for k in range(len(stack)):
            if stack[k][0] == key:
                chain = " -> ".join(os.path.basename(p) for _, p in stack[k:])
                raise XLError(f"import cycle: {chain} -> {os.path.basename(path)}",
                              imp.line if imp else None, imp.col if imp else None,
                              imp.file if imp else path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                src = f.read()
        except UnicodeDecodeError as ex:
            raise XLError(f"cannot decode {os.path.basename(path)} as UTF-8: {ex.reason} at byte {ex.start}",
                          imp.line if imp else None, imp.col if imp else None,
                          imp.file if imp else path) from None
        except FileNotFoundError:
            if imp is None:
                raise
            raise XLError(f"cannot import {imp.name!r}: {path} not found",
                          imp.line, imp.col, imp.file) from None
        sources[path] = src
        try:
            prog = Parser(lex(src), file=path).parse()
        except XLError as ex:
            if ex.file is None:
                ex.file = path
            raise
        for d in prog.decls:
            d.file = path
        stack.append((key, path))
        for d in prog.decls:
            if isinstance(d, Import):
                target = os.path.normpath(
                    os.path.join(os.path.dirname(path), d.name + ".xl"))
                visit(target, d, stack)
        stack.pop()
        done.add(key)
        decls.extend(d for d in prog.decls if not isinstance(d, Import))

    visit(root, None, [])
    return Program(decls)


def _checker_only_facts(
    prog: Program,
    ck: Checker,
    *,
    target: str,
    source_name: Optional[str] = None,
) -> dict[str, Any]:
    """Build factual capability/call report for GPU targets without CPU SIMD claims."""
    fn_facts: list[dict[str, Any]] = []
    for d in prog.decls:
        if not (isinstance(d, Fn) and not d.extern):
            continue
        eff = ck.fn_effects.get(d.name, {})
        fn_facts.append({
            "name": d.name,
            "c_symbol": f"xl_{d.name}",
            "exported": "export" in d.attrs,
            "is_prop": "prop" in d.attrs,
            "line": getattr(d, "line", 0),
            "module": (
                os.path.splitext(os.path.basename(d.file))[0]
                if getattr(d, "file", None) else None
            ),
            "attrs": sorted(d.attrs.keys()),
            "capabilities": {
                "declared": sorted(a for a in ("pure", "no_alloc", "no_io") if a in d.attrs),
                "inferred_zero_alloc": bool(eff.get("inferred_zero_alloc", True)),
                "inferred_zero_io": bool(eff.get("inferred_zero_io", True)),
                "inferred_pure": bool(eff.get("inferred_pure", True)),
            },
            "allocates": eff.get("alloc_calls", []),
            "io": eff.get("io_calls", []),
            "extern_calls": eff.get("extern_calls", []),
            "calls": eff.get("direct_calls", []),
            "transitive_calls": eff.get("transitive_calls", []),
            "simd": {
                "vectorized_loops": 0,
                "scalar_loops": 0,
                "total_for_loops": 0,
                "while_loops": 0,
                "max_lanes": 0,
                "isas": [],
                "used_stream_stores": False,
            },
            "loops": [],
            "c_lines": 0,
            "c_bytes": 0,
        })
    return build_facts_report(
        fn_facts, target=target, compiler_version=__version__, source_name=source_name
    )


def generate_with_facts(
    prog: Program,
    *,
    target: str = "c",
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    source_name: Optional[str] = None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Check a merged program and return ``(code, manifest, signed_facts_report)``."""
    ck = Checker(prog)
    ck.check()
    verified = _validate_program_certs(ck, certs, require_if_used=require_certs)
    c = WasmCodegen(prog, ck) if target == "wasm" else Codegen(prog, ck)
    c.certs = verified
    code = c.generate()
    manifest = _manifest_entries(prog, ck, c, target=target, certs=verified)
    facts = build_facts_report(
        list(c.fn_facts.values()),
        target=target,
        compiler_version=__version__,
        source_name=source_name,
    )
    return code, manifest, facts


def compile_source_with_facts(
    src: str,
    *,
    target: str = "c",
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Compile an XL source string and return ``(code, manifest, signed_facts_report)``."""
    prog = Parser(lex(src)).parse()
    for d in prog.decls:
        if isinstance(d, Import):
            raise XLError("import needs a file to resolve against: compile the file",
                          d.line, d.col)
    return generate_with_facts(prog, target=target, certs=certs, require_certs=require_certs)


def compile_path(path: str, *,
                 certs: Optional[list[dict[str, Any]]] = None,
                 require_certs: bool = False) -> tuple[str, list[dict[str, Any]], dict[str, str]]:
    """Compile a .xl file and its imports. Returns C, manifest and sources."""
    sources: dict[str, str] = {}
    prog = load_modules(path, sources)
    code, manifest = generate(prog, certs=certs, require_certs=require_certs)
    return code, manifest, sources


def render_error(ex: XLError, src: Optional[str],
                 name: Optional[str] = None) -> str:
    """`line:col: message` plus the source line and a caret, when known."""
    if ex.line is None or src is None:
        return f"xlc: error: {ex.msg}"
    lines = src.splitlines()
    text = lines[ex.line - 1] if 0 < ex.line <= len(lines) else ""
    col = ex.col or 1
    where = f"{name}:{ex.line}:{col}" if name else f"{ex.line}:{col}"
    return (f"xlc: error: {where}: {ex.msg}\n"
            f"  {text}\n"
            f"  {' ' * (col - 1)}^")


def main(argv: Optional[list[str]] = None) -> int:
    import tempfile
    ap = argparse.ArgumentParser(description="XL compiler")
    ap.add_argument("--version", action="version", version=f"xlc {__version__}")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=False)
    ap.add_argument("--target", choices=["c", "wasm", "cuda", "wgsl", "all"], default="c")
    ap.add_argument("--host", action="store_true", help="cuda: emit host launchers")
    ap.add_argument("--cuda-graph", action="store_true", help="cuda: emit CUDA Graphs capture/replay wrappers")
    ap.add_argument("--cert-json", action="append", default=[],
                    help="kernel-forge Bernstein cert JSON to verify and embed (repeatable)")
    ap.add_argument("--from-superspear", action="store_true",
                    help="treat input as a superspear ledger/AST JSON and lower to XL before compiling")
    ap.add_argument("--spear-fast", action="store_true",
                    help="superspear: select fastTree (when present) and emit @spear_fast")
    ap.add_argument("--spear-n", type=int, default=256,
                    help="superspear: static vector length N (default: 256)")
    ap.add_argument("--emit-xl", help="superspear: optionally save lowered .xl source to this path")
    ap.add_argument("--manifest")
    ap.add_argument("--facts", help="write signed xlc.facts.v1 JSON report to this path")
    ap.add_argument("--check-props", action="store_true",
                    help="compile in a temp dir and run deterministic @prop property checks + shrinking")
    ap.add_argument("--prop-runs", type=int, default=200,
                    help="number of stratified random trials per @prop function (default: 200)")
    ap.add_argument("--prop-seed", type=int, default=20261228,
                    help="deterministic seed for --check-props (default: 20261228)")
    ap.add_argument("--prop-json", help="write signed xlc.propcheck.v1 JSON receipt to this path")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if not args.check_props and not args.output:
        ap.error("the following arguments are required: -o/--output")
    sources: dict[str, str] = {}
    tmp_dir_obj = None
    manifest: Any = []
    facts_report: Optional[dict[str, Any]] = None
    prop_report: Optional[dict[str, Any]] = None
    try:
        verified_certs = [load_and_verify_cert(p, error_cls=XLError) for p in args.cert_json]
        input_path = args.input
        spear_meta: Optional[dict[str, Any]] = None
        if args.from_superspear:
            with open(args.input, "r", encoding="utf-8") as sf:
                payload = json.load(sf)
            try:
                xl_src, spear_meta = lower_superspear_to_xl(
                    payload, fast=args.spear_fast, n=args.spear_n, spear_fast=args.spear_fast
                )
            except ValueError as vex:
                raise XLError(f"--from-superspear: {vex}") from None
            if args.emit_xl:
                with open(args.emit_xl, "w", encoding="utf-8") as xf:
                    xf.write(xl_src)
                input_path = args.emit_xl
            else:
                tmp_dir_obj = tempfile.TemporaryDirectory(prefix="xl_spear_")
                input_path = os.path.join(tmp_dir_obj.name, f"{spear_meta['fn_name']}.xl")
                with open(input_path, "w", encoding="utf-8") as xf:
                    xf.write(xl_src)

        prog = load_modules(input_path, sources)
        certs_arg = verified_certs or None
        src_label = os.path.basename(input_path)

        if args.output:
            if args.target == "c":
                if args.facts:
                    code, manifest, facts_report = generate_with_facts(
                        prog, target="c", certs=certs_arg, require_certs=True, source_name=src_label
                    )
                else:
                    code, manifest = generate(prog, certs=certs_arg, require_certs=True)
                with open(args.output, "w", encoding="utf-8") as f:
                    f.write(code)
            elif args.target == "wasm":
                if args.output.endswith(".wasm"):
                    with open(input_path, "r", encoding="utf-8") as f:
                        src = f.read()
                    info = compile_wasm_binary(src, args.output, certs=certs_arg, require_certs=True)
                    manifest = info["manifest"]
                    if args.facts:
                        _, _, facts_report = generate_with_facts(
                            prog, target="wasm", certs=certs_arg, require_certs=True, source_name=src_label
                        )
                else:
                    if args.facts:
                        code, manifest, facts_report = generate_with_facts(
                            prog, target="wasm", certs=certs_arg, require_certs=True, source_name=src_label
                        )
                    else:
                        code, manifest = generate_wasm(prog, certs=certs_arg, require_certs=True)
                    with open(args.output, "w", encoding="utf-8") as f:
                        f.write(code)
            elif args.target in ("cuda", "wgsl"):
                import xlc_gpu
                # enforce strict required cert check for CLI
                ck_tmp = Checker(prog)
                ck_tmp.check()
                _validate_program_certs(ck_tmp, certs_arg, require_if_used=True)
                code, manifest = xlc_gpu.compile_gpu_source(
                    target=args.target, host=args.host, cuda_graph=args.cuda_graph,
                    path=input_path, certs=certs_arg,
                )
                with open(args.output, "w", encoding="utf-8") as f:
                    f.write(code)
                if args.facts:
                    facts_report = _checker_only_facts(
                        prog, ck_tmp, target=args.target, source_name=src_label
                    )
            else:  # all: args.output is an output directory
                import xlc_gpu
                os.makedirs(args.output, exist_ok=True)
                stem = os.path.splitext(os.path.basename(input_path))[0]
                if args.facts:
                    c_code, c_man, facts_report = generate_with_facts(
                        prog, target="c", certs=certs_arg, require_certs=True, source_name=src_label
                    )
                else:
                    c_code, c_man = generate(prog, certs=certs_arg, require_certs=True)
                w_code, w_man = generate_wasm(prog, certs=certs_arg, require_certs=True)
                cu_code, cu_man = xlc_gpu.compile_gpu_source(
                    target="cuda", host=args.host, cuda_graph=args.cuda_graph,
                    path=input_path, certs=certs_arg,
                )
                with open(os.path.join(args.output, f"{stem}.c"), "w", encoding="utf-8") as f:
                    f.write(c_code)
                with open(os.path.join(args.output, f"{stem}.wasm.c"), "w", encoding="utf-8") as f:
                    f.write(w_code)
                with open(os.path.join(args.output, f"{stem}.cu"), "w", encoding="utf-8") as f:
                    f.write(cu_code)
                manifest = {"c": c_man, "wasm": w_man, "cuda": cu_man}
                try:
                    wgsl_code, wgsl_man = xlc_gpu.compile_gpu_source(
                        target="wgsl", path=input_path, certs=certs_arg,
                    )
                    with open(os.path.join(args.output, f"{stem}.wgsl"), "w", encoding="utf-8") as f:
                        f.write(wgsl_code)
                    manifest["wgsl"] = wgsl_man
                except (XLError, xlc_gpu.xlc.XLError) as wx:
                    manifest["wgsl_error"] = wx.msg
            if args.manifest:
                with open(args.manifest, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=2)
        elif args.facts or args.manifest:
            _, manifest, facts_report = generate_with_facts(
                prog, target=args.target if args.target in ("c", "wasm") else "c",
                certs=certs_arg, require_certs=True, source_name=src_label,
            )
            if args.manifest:
                with open(args.manifest, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=2)

        if args.facts and facts_report is not None:
            with open(args.facts, "w", encoding="utf-8") as ff:
                json.dump(facts_report, ff, indent=2)

        if args.check_props:
            prop_report = check_xl_properties(
                sys.modules[__name__],
                input_path,
                is_path=True,
                runs=args.prop_runs,
                seed=args.prop_seed,
            )
            if args.prop_json:
                with open(args.prop_json, "w", encoding="utf-8") as pf:
                    json.dump(prop_report, pf, indent=2)
    except XLError as ex:
        src = sources.get(ex.file) if ex.file else None
        if src is None and sources:
            src = next(iter(sources.values()))
        name = os.path.basename(ex.file) if ex.file and len(sources) > 1 else None
        print(render_error(ex, src, name), file=sys.stderr)
        return 1
    except OSError as ex:
        print(f"xlc: error: {ex}", file=sys.stderr)
        return 1
    except RecursionError:
        print("xlc: error: input is nested too deeply to compile", file=sys.stderr)
        return 1
    except Exception as ex:  # never leak a traceback on bad input
        print(f"xlc: internal error: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 2
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()
    if args.output:
        n_k = len(manifest) if isinstance(manifest, list) else len(manifest.get("c", []))
        print(f"xlc: {args.input} -> {args.output} [{args.target}] ({n_k} exported kernels)")
    if prop_report is not None:
        print(
            f"xlc: propcheck {prop_report['status']} "
            f"({prop_report['passed_props']}/{prop_report['total_props']} passed, "
            f"runs={prop_report['runs']}, seed={prop_report['seed']})"
        )
        for r in prop_report["results"]:
            if r["status"] != "PASS":
                print(
                    f"  FAIL {r['name']}: minimal={r['minimal_counterexample']} "
                    f"(from {r['initial_counterexample']} in {r['shrink_steps']} shrink steps, "
                    f"replay={r['replay_reproduces']}, --prop-seed {r['seed']})",
                    file=sys.stderr,
                )
        if prop_report["status"] != "PASS":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
