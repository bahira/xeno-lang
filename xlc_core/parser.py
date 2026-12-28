"""XL recursive-descent parser."""
from __future__ import annotations

from typing import Any, Optional

from .ast_nodes import (
    ATTRS,
    BASE_TYPES,
    C_KEYWORDS,
    AddrOf,
    ArrayLit,
    Assign,
    Bin,
    Block,
    BoolLit,
    Break,
    Call,
    Cast,
    ConstDecl,
    Continue,
    ExprStmt,
    Field,
    Fn,
    For,
    Ident,
    If,
    Import,
    Index,
    Let,
    Node,
    Num,
    Param,
    Program,
    Return,
    Slice,
    StrLit,
    StructDecl,
    Ternary,
    Tok,
    TypeRef,
    Un,
    While,
    XLError,
    unescape,
)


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
            raise XLError(f"expected {val!r}, got {tok.val!r}", tok.line, tok.col, self.file)
        tok = self.peek()
        self.i += 1
        return tok

    def expect_id(self) -> str:
        tok = self.peek()
        if tok.kind != "id":
            raise XLError(f"expected identifier, got {tok.val!r}", tok.line, tok.col, self.file)
        if tok.val in C_KEYWORDS and tok.val not in BASE_TYPES:
            raise XLError(f"{tok.val!r} is a C keyword", tok.line, tok.col, self.file)
        self.i += 1
        return tok.val

    def parse(self) -> Program:
        decls = []
        while self.peek().kind != "eof":
            if self.at("@"):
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
        tok = self.expect("import")
        d = Import(self.expect_id())
        d.line, d.col, d.file = tok.line, tok.col, self.file
        return d

    def parse_extern(self) -> Fn:
        tok = self.expect("extern")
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
        fn = Fn(name, {}, params, ret, Block([]), extern=True)
        fn.line, fn.col, fn.file = tok.line, tok.col, self.file
        return fn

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
                raise XLError(f"unknown attribute @{name}", line, 1, self.file)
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
            raise XLError("@align applies to struct declarations, not functions", tok.line, tok.col, self.file)
        if attrs.get("stream"):
            raise XLError("@stream takes no arguments", tok.line, tok.col, self.file)
        if attrs.get("spear_fast"):
            raise XLError("@spear_fast takes no arguments", tok.line, tok.col, self.file)
        if "parallel_det" in attrs and len(attrs["parallel_det"]) > 1:
            raise XLError("@parallel_det takes at most 1 integer argument (shards)", tok.line, tok.col, self.file)
        if "verify_freivalds" in attrs and len(attrs["verify_freivalds"]) not in (0, 3):
            raise XLError("@verify_freivalds takes 0 args (2D tensors) or 3 args (M, K, N)", tok.line, tok.col, self.file)
        if "persistent" in attrs and len(attrs["persistent"]) > 1:
            raise XLError("@persistent takes at most 1 numeric argument (deadline_s)", tok.line, tok.col, self.file)
        if "packed" in attrs and len(attrs["packed"]) > 1:
            raise XLError("@packed takes at most 1 string format argument", tok.line, tok.col, self.file)
        if "warp_reduce" in attrs and len(attrs["warp_reduce"]) > 1:
            raise XLError("@warp_reduce takes at most 1 integer argument (16 or 32)", tok.line, tok.col, self.file)
        if "kulisch" in attrs and len(attrs["kulisch"]) > 1:
            raise XLError("@kulisch takes at most 1 string mode argument ('exact')", tok.line, tok.col, self.file)
        if "certified" in attrs and len(attrs["certified"]) > 1:
            raise XLError("@certified takes at most 1 string cert-name argument", tok.line, tok.col, self.file)
        if "soa" in attrs:
            raise XLError("@soa applies to struct declarations, not functions", tok.line, tok.col, self.file)
        if attrs.get("pure"):
            raise XLError("@pure takes no arguments", tok.line, tok.col, self.file)
        if attrs.get("no_alloc"):
            raise XLError("@no_alloc takes no arguments", tok.line, tok.col, self.file)
        if attrs.get("no_io"):
            raise XLError("@no_io takes no arguments", tok.line, tok.col, self.file)
        if attrs.get("prop"):
            raise XLError("@prop takes no arguments", tok.line, tok.col, self.file)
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
                    self.peek().line, self.peek().col, self.file,
                )
            if gname in generics:
                raise XLError(
                    f"duplicate generic parameter {gname!r}",
                    self.peek().line, self.peek().col, self.file,
                )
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
                    elem_tok.line, elem_tok.col, self.file,
                )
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
            "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="
        ):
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
                    raise XLError("call target must be a name", self.peek().line, self.peek().col, self.file)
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
        raise XLError(f"unexpected token {tok.val!r}", tok.line, tok.col, self.file)
