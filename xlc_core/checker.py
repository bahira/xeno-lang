"""Shape / type / purity / UAF checker for XL v2.0 (with dynamic shapes and multi-diagnostics)."""
from __future__ import annotations

import hashlib
import math
import os
import re
import struct
from typing import Any, Optional

from .ast_nodes import (
    ALLOC_FNS,
    BASE_TYPES,
    FAST1,
    FAST2,
    FREIVALDS_FNS,
    HEAP_FNS,
    IO_FNS,
    MATH1,
    MATH2,
    MATH3,
    MUTATING_VIEW_FNS,
    PACKED_FORMATS,
    RESERVED_FNS,
    SPEAR1,
    SPEAR2,
    STR_ALLOC_FNS,
    STR_FNS,
    VIEW_READ_FNS,
    _INT_RANK,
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
    Index,
    Let,
    Node,
    Num,
    Program,
    Return,
    Slice,
    StaticAssert,
    StrLit,
    StructDecl,
    Ternary,
    Type,
    TypeRef,
    Un,
    While,
    XLError,
    collect_names,
    is_float,
    is_heap_ptr,
    is_int,
    is_num,
    is_str,
    lvalue_key,
    num_is_float,
    promote_numeric,
    slice_span,
)
from .certs import safe_cert_symbol
from .paths import find_proofs_dir
from .propcheck import PROP_SCALAR_CTYPES

_LEAN_THM_RE = re.compile(r"^theorem\s+([A-Za-z_][A-Za-z0-9_.']*)\b")
_LEAN_DECL_RE = re.compile(
    r"^(?:(?:private|protected|noncomputable)\s+)?"
    r"(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|section|namespace|end)\b"
    r"|^/-!|^/--"
)
_LEAN_PROOF_CACHE: dict[tuple[str, int, int], dict[str, str]] = {}


def resolve_lean_theorem(name: str) -> Optional[dict[str, str]]:
    """Resolve a public ``theorem <name>`` in ``proofs/XenoMind.lean`` and SHA-256 its block."""
    lean_path = find_proofs_dir() / "XenoMind.lean"
    try:
        st = lean_path.stat()
    except OSError:
        return None
    key = (str(lean_path), st.st_mtime_ns, st.st_size)
    table = _LEAN_PROOF_CACHE.get(key)
    if table is None:
        text = lean_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        parsed: dict[str, str] = {}
        for i, line in enumerate(lines):
            m = _LEAN_THM_RE.match(line)
            if not m:
                continue
            tname = m.group(1)
            j = i + 1
            while j < len(lines) and not _LEAN_DECL_RE.match(lines[j]):
                j += 1
            while j > i + 1 and not lines[j - 1].strip():
                j -= 1
            block = "\n".join(lines[i:j]) + "\n"
            parsed[tname] = hashlib.sha256(block.encode("utf-8")).hexdigest()
        _LEAN_PROOF_CACHE.clear()
        _LEAN_PROOF_CACHE[key] = parsed
        table = parsed
    digest = table.get(name)
    if digest is None:
        return None
    return {
        "theorem": name,
        "file": "proofs/XenoMind.lean",
        "lean_sha256": digest,
    }


def _fits_int_type(val: int, target: Type) -> bool:
    if target.ptr or target.is_array or target.base not in _INT_RANK:
        return False
    bits, signed = _INT_RANK[target.base]
    if signed:
        return -(1 << (bits - 1)) <= val <= (1 << (bits - 1)) - 1
    return 0 <= val < (1 << bits)


def _fits_int_literal(e: Optional[Node], target: Type) -> bool:
    if e is None or not is_int(target):
        return False
    if isinstance(e, Num) and not num_is_float(e.raw):
        return _fits_int_type(int(e.raw, 0), target)
    if isinstance(e, Un) and e.op in ("+", "-") and isinstance(e.expr, Num) and not num_is_float(e.expr.raw):
        v = int(e.expr.raw, 0)
        return _fits_int_type(-v if e.op == "-" else v, target)
    return False


def _is_narrowing(src: Type, dst: Type, expr: Optional[Node] = None) -> bool:
    if src.ptr or dst.ptr or src.is_array or dst.is_array or src == dst:
        return False
    if is_float(src) and is_int(dst):
        return True
    if src.base == "f64" and dst.base == "f32":
        return True
    if is_int(src) and is_int(dst):
        if _fits_int_literal(expr, dst):
            return False
        ws, ss = _INT_RANK[src.base]
        wd, sd = _INT_RANK[dst.base]
        return wd < ws or (wd == ws and ss != sd)
    return False


def _propagate_num_type(e: Optional[Node], target: Type) -> None:
    """Propagate target float/int type to untyped literals for exact C99/CUDA suffixes."""
    if e is None or target.ptr or target.is_array:
        return
    if target.base in ("i64", "u64", "u32", "usize"):
        if isinstance(e, Num) and not num_is_float(e.raw):
            val = int(e.raw, 0)
            if _fits_int_type(val, target):
                if e.ty is None or (
                    is_int(e.ty) and _INT_RANK[e.ty.base][0] <= _INT_RANK[target.base][0]
                ):
                    e.ty = Type(target.base)
            return
        if isinstance(e, Un) and e.op in ("+", "-"):
            if e.op == "-" and isinstance(e.expr, Num) and not num_is_float(e.expr.raw) and int(e.expr.raw, 0) == 0x8000000000000000:
                return
            if target.base == "i64" and e.op == "-":
                _propagate_num_type(e.expr, target)
                if getattr(e.expr, "ty", None) == Type(target.base):
                    e.ty = Type(target.base)
            elif e.op == "+":
                _propagate_num_type(e.expr, target)
                if getattr(e.expr, "ty", None) == Type(target.base):
                    e.ty = Type(target.base)
            return
        if isinstance(e, Bin) and e.op in ("<<", ">>"):
            if e.left.ty is None or is_int(e.left.ty):
                _propagate_num_type(e.left, target)
            if e.left.ty is not None and e.left.ty.base == target.base:
                e.ty = Type(target.base)
            return
        if isinstance(e, Bin) and e.op in ("+", "-", "*", "/", "%", "&", "|", "^"):
            if e.left.ty is None or is_int(e.left.ty):
                _propagate_num_type(e.left, target)
            if e.right.ty is None or is_int(e.right.ty):
                _propagate_num_type(e.right, target)
            if (e.left.ty is not None and e.left.ty.base == target.base) or (
                e.right.ty is not None and e.right.ty.base == target.base
            ):
                if e.ty is not None and is_int(e.ty) and _INT_RANK[e.ty.base][0] <= _INT_RANK[target.base][0]:
                    e.ty = Type(target.base)
            return
        if isinstance(e, Ternary):
            if e.a.ty is None or is_int(e.a.ty):
                _propagate_num_type(e.a, target)
            if e.b.ty is None or is_int(e.b.ty):
                _propagate_num_type(e.b, target)
            if (e.a.ty is not None and e.a.ty.base == target.base) or (
                e.b.ty is not None and e.b.ty.base == target.base
            ):
                e.ty = Type(target.base)
            return
        if isinstance(e, Cast) and e.type.base == target.base and e.expr.ty is not None and is_int(e.expr.ty):
            if isinstance(e.expr, (Num, Un, Bin, Ternary)):
                _propagate_num_type(e.expr, target)
            return
        return
    if target.base != "f64":
        return
    if isinstance(e, Num) and num_is_float(e.raw):
        e.ty = Type("f64")
        return
    if isinstance(e, Un) and e.op in ("+", "-"):
        _propagate_num_type(e.expr, target)
        if e.ty is not None and e.ty.base == "f32" and getattr(e.expr, "ty", None) == Type("f64"):
            e.ty = Type("f64")
        return
    if isinstance(e, Bin) and e.op in ("+", "-", "*", "/"):
        # Only propagate into sub-expressions that are float or untyped float literals
        if e.left.ty is None or is_float(e.left.ty):
            _propagate_num_type(e.left, target)
        if e.right.ty is None or is_float(e.right.ty):
            _propagate_num_type(e.right, target)
        if (e.left.ty is not None and e.left.ty.base == "f64") or (e.right.ty is not None and e.right.ty.base == "f64"):
            e.ty = Type("f64")
        return
    if isinstance(e, Ternary):
        if e.a.ty is None or is_float(e.a.ty):
            _propagate_num_type(e.a, target)
        if e.b.ty is None or is_float(e.b.ty):
            _propagate_num_type(e.b, target)
        if (e.a.ty is not None and e.a.ty.base == "f64") or (e.b.ty is not None and e.b.ty.base == "f64"):
            e.ty = Type("f64")
        return
    if isinstance(e, Cast):
        # Do not rewrite inside explicit f32(...) cast
        if e.type.base == "f64" and e.expr.ty is not None and is_float(e.expr.ty) and isinstance(e.expr, (Num, Un, Bin, Ternary, Call)):
            _propagate_num_type(e.expr, target)
        return
    if isinstance(e, Call) and (e.name in MATH1 or e.name in MATH2 or e.name in MATH3 or e.name in SPEAR1 or e.name in SPEAR2):
        if e.name == "clamp" and e.args:
            if e.args[0].ty is None or is_float(e.args[0].ty):
                _propagate_num_type(e.args[0], target)
            if e.args[0].ty is not None and e.args[0].ty.base == "f64":
                for a in e.args[1:]:
                    if a.ty is None or is_float(a.ty):
                        _propagate_num_type(a, target)
                e.ty = Type("f64")
            return
        for a in e.args:
            if a.ty is None or is_float(a.ty):
                _propagate_num_type(a, target)
        if any(a.ty is not None and a.ty.base == "f64" for a in e.args):
            e.ty = Type("f64")
        return


def _is_untyped_float_lit(e: Node) -> bool:
    if isinstance(e, Num):
        return num_is_float(e.raw)
    if isinstance(e, Un) and e.op in ("+", "-"):
        return _is_untyped_float_lit(e.expr)
    return False


class Checker:
    def __init__(self, prog: Program, *, strict_types: bool = False):
        self.prog = prog
        self.strict_types = bool(strict_types)
        self.consts: dict[str, Any] = {}
        self.const_exprs: dict[str, ConstDecl] = {}
        self.const_types: dict[str, Type] = {}
        self.structs: dict[str, dict[str, Type]] = {}
        self.fns: dict[str, tuple[list[tuple[str, Type]], Type]] = {}
        self.gfns: dict[str, Fn] = {}
        self.genv: dict[str, int] = {}
        self.dyn_dims: set[str] = set()
        self.dyn_dim_params: set[str] = set()
        self.instances: dict[tuple[str, tuple[int, ...]], tuple[list[tuple[str, Type]], Type]] = {}
        self.inst_sig: dict[tuple[str, tuple[int, ...]], tuple[list[tuple[str, Type]], Type]] = {}
        self.instantiating: list[tuple[str, tuple[int, ...]]] = []
        self.checked_instances: set[tuple[str, tuple[int, ...]]] = set()
        self.externs: set[str] = set()
        self.fn_effects: dict[str, dict[str, Any]] = {}
        self.consumes_param: dict[str, set[int]] = {}
        self.current_ret = Type("void")
        self.loop_depth = 0
        self.loop_vars: list[str] = []
        self._pre_loop_envs: list[set[str]] = []
        self._var_ranges: dict[str, tuple[Optional[int], Optional[int]]] = {}
        self._alloc_sizes: dict[str, int] = {}
        self.dead: list[set[str]] = []
        self.ptr_alias: dict[str, str] = {}
        self.prov: dict[str, Any] = {}
        self.cur_decl: Any = None
        self.origin: dict[str, Optional[str]] = {}
        self.used_certs: set[str] = set()
        self.fn_cert_names: dict[str, Optional[str]] = {}
        self.fn_proofs: dict[str, list[dict[str, str]]] = {}
        self.diagnostics: list[XLError] = []
        self._collect_mode = False

    def _record_error(self, ex: XLError, node: Any = None) -> None:
        if ex.file is None and node is not None:
            ex.file = getattr(node, "file", None)
        if ex.line is None and node is not None and getattr(node, "line", 0):
            ex = XLError(ex.msg, node.line, node.col, ex.file)
        self.diagnostics.append(ex)

    def dup(self, what: str, name: str, d: Any) -> XLError:
        other, here = self.origin.get(name), getattr(d, "file", None)
        where = ""
        if other and here and other != here:
            where = f" (also defined in {os.path.basename(other)})"
        return XLError(
            f"duplicate {what} {name!r}{where}",
            getattr(d, "line", 0) or None,
            getattr(d, "col", 0) or None,
            getattr(d, "file", None),
        )

    def const_value(self, name: str, stack: tuple[str, ...] = ()) -> Any:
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
        if isinstance(e, Ternary):
            cond = self.eval_const(e.cond, stack)
            if not isinstance(cond, (bool, int, float)):
                raise XLError("ternary condition must be a scalar constant")
            return self.eval_const(e.a if cond else e.b, stack)
        if isinstance(e, Un):
            v = self.eval_const(e.expr, stack)
            if e.op == "+":
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise XLError(f"operator {e.op!r} does not apply to this constant operand")
                return +v
            if e.op == "-":
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise XLError(f"operator {e.op!r} does not apply to this constant operand")
                return -v
            if e.op == "~":
                if isinstance(v, bool) or not isinstance(v, int):
                    raise XLError(f"operator {e.op!r} requires an integer constant operand")
                return ~v
            if e.op == "!":
                if not isinstance(v, (bool, int, float)):
                    raise XLError(f"operator {e.op!r} requires a scalar constant operand")
                return not v
            raise XLError(f"operator {e.op!r} is not supported in a constant expression")
        if isinstance(e, Bin):
            if e.op == "&&":
                a = self.eval_const(e.left, stack)
                if not isinstance(a, (bool, int, float)):
                    raise XLError("operator '&&' requires scalar constant operands")
                if not a:
                    return False
                b = self.eval_const(e.right, stack)
                if not isinstance(b, (bool, int, float)):
                    raise XLError("operator '&&' requires scalar constant operands")
                return bool(b)
            if e.op == "||":
                a = self.eval_const(e.left, stack)
                if not isinstance(a, (bool, int, float)):
                    raise XLError("operator '||' requires scalar constant operands")
                if a:
                    return True
                b = self.eval_const(e.right, stack)
                if not isinstance(b, (bool, int, float)):
                    raise XLError("operator '||' requires scalar constant operands")
                return bool(b)
            a, b = self.eval_const(e.left, stack), self.eval_const(e.right, stack)
            if e.op in ("/", "%") and b == 0:
                raise XLError("division by zero in a constant expression")
            if e.op in ("<<", ">>"):
                if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
                    raise XLError(f"operator {e.op!r} requires integer constant operands")
                width = 64
                if (
                    isinstance(e.left, Cast)
                    and not e.left.type.dims
                    and not e.left.type.ptr
                    and e.left.type.base in _INT_RANK
                ):
                    width = _INT_RANK[e.left.type.base][0]
                if b < 0 or b >= width:
                    raise XLError(f"shift count {b} out of range (must be in 0..{width - 1})")
                return a << b if e.op == "<<" else a >> b
            if e.op in ("<", "<=", ">", ">="):
                if (
                    isinstance(a, bool) or isinstance(b, bool)
                    or not isinstance(a, (int, float)) or not isinstance(b, (int, float))
                ):
                    raise XLError(f"operator {e.op!r} requires numeric constant operands")
                return {
                    "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b,
                }[e.op]
            if e.op in ("==", "!="):
                both_bool = isinstance(a, bool) and isinstance(b, bool)
                both_num = (
                    not isinstance(a, bool) and not isinstance(b, bool)
                    and isinstance(a, (int, float)) and isinstance(b, (int, float))
                )
                if not (both_bool or both_num):
                    raise XLError(f"operator {e.op!r} does not apply to these constant operands")
                return (a == b) if e.op == "==" else (a != b)
            if e.op in ("+", "-", "*", "/", "%", "&", "|", "^"):
                if isinstance(a, bool) or isinstance(b, bool):
                    raise XLError(f"operator {e.op!r} does not apply to bool constant operands")
            ops = {
                "+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
                "/": lambda: (a / b) if (isinstance(a, float) or isinstance(b, float)) else (a // b),
                "%": lambda: a % b,
                "&": lambda: a & b, "|": lambda: a | b, "^": lambda: a ^ b,
            }
            if e.op not in ops:
                raise XLError(f"operator {e.op!r} is not supported in a constant expression")
            try:
                return ops[e.op]()
            except TypeError:
                raise XLError(f"operator {e.op!r} does not apply to these constant operands") from None
        if isinstance(e, Cast):
            if e.type.dims or e.type.ptr:
                raise XLError("non-scalar cast is not supported in a constant expression")
            v = self.eval_const(e.expr, stack)
            base = e.type.base
            if base == "f64":
                if not isinstance(v, (bool, int, float)):
                    raise XLError(f"cannot cast {v!r} to f64 in a constant expression")
                return float(v)
            if base == "f32":
                if not isinstance(v, (bool, int, float)):
                    raise XLError(f"cannot cast {v!r} to f32 in a constant expression")
                fv = float(v)
                try:
                    return struct.unpack("<f", struct.pack("<f", fv))[0]
                except OverflowError:
                    return math.copysign(math.inf, fv)
            if base in _INT_RANK:
                if isinstance(v, bool):
                    iv = 1 if v else 0
                elif isinstance(v, float):
                    if math.isnan(v) or math.isinf(v):
                        raise XLError(f"cannot cast non-finite float to {base} in a constant expression")
                    iv = int(v)
                elif isinstance(v, int):
                    iv = v
                else:
                    raise XLError(f"cannot cast {v!r} to {base} in a constant expression")
                bits, signed = _INT_RANK[base]
                iv &= (1 << bits) - 1
                if signed and iv >= (1 << (bits - 1)):
                    iv -= 1 << bits
                return iv
            if base == "bool":
                if not isinstance(v, (bool, int, float)):
                    raise XLError(f"cannot cast {v!r} to bool in a constant expression")
                return bool(v)
            raise XLError(f"unsupported cast target {base!r} in a constant expression")
        raise XLError("constant expression required")

    def resolve(self, tr: TypeRef, *, allow_dynamic: bool = False) -> Type:
        if tr.base in self.genv:
            raise XLError(f"shape parameter {tr.base!r} cannot be used as a type")
        if tr.base not in BASE_TYPES and tr.base not in self.structs:
            raise XLError(f"unknown type {tr.base!r}")
        dims: list[int | str] = []
        for d in tr.dims:
            if isinstance(d, Ident) and d.name not in self.const_exprs and d.name not in self.genv:
                if allow_dynamic and d.name in self.dyn_dims:
                    dims.append(d.name)
                    self.dyn_dim_params.add(d.name)
                    continue
                raise XLError(
                    f"unknown shape parameter or constant {d.name!r}"
                    f" (declare it as <{d.name}: usize> or pass `{d.name}: usize` as a parameter)"
                )
            v = self.eval_const(d)
            if not isinstance(v, int) or isinstance(v, bool):
                raise XLError(f"array dimension must be an integer, got {v!r}")
            if v <= 0:
                raise XLError(f"array dimension must be positive, got {v}")
            dims.append(v)
        return Type(tr.base, tuple(dims), tr.ptr)

    def _dyn_dim_candidates(self, fn: Fn) -> set[str]:
        """Scalar integer `usize` parameter names allowed as dynamic array dims."""
        out: set[str] = set()
        for p in fn.params:
            tr = p.type_ref
            if not tr.dims and not tr.ptr and tr.base == "usize":
                out.add(p.name)
        return out

    def check(self) -> None:
        self._collect_mode = False
        self.diagnostics = []
        try:
            self._check()
        except XLError as ex:
            d = getattr(self, "cur_decl", None)
            if ex.file is None and d is not None:
                ex.file = getattr(d, "file", None)
            if ex.line is None and d is not None and getattr(d, "line", 0):
                raise XLError(ex.msg, d.line, d.col, ex.file) from None
            raise

    def check_all(self) -> list[XLError]:
        """Check all declarations and statements, returning every diagnostic instead of stopping at the first."""
        self._collect_mode = True
        self.diagnostics = []
        try:
            self._check()
        except XLError as ex:
            self._record_error(ex, self.cur_decl)
        finally:
            self._collect_mode = False
        return list(self.diagnostics)

    def _handle_decl_error(self, ex: XLError, d: Any) -> None:
        if not self._collect_mode:
            if ex.file is None and d is not None:
                ex.file = getattr(d, "file", None)
            if ex.line is None and d is not None and getattr(d, "line", 0):
                raise XLError(ex.msg, d.line, d.col, ex.file) from None
            raise ex
        self._record_error(ex, d)

    def _check_static_assert(self, s: StaticAssert) -> None:
        try:
            val = self.eval_const(s.cond)
        except XLError as ex:
            msg = f"{s.msg} ({ex.msg})" if s.msg else f"non-constant condition ({ex.msg})"
            raise XLError(f"static_assert failed: {msg}", s.line or None, s.col or None, s.file) from None
        if not isinstance(val, (bool, int, float)):
            msg = s.msg or "condition must be a scalar constant"
            raise XLError(f"static_assert failed: {msg}", s.line or None, s.col or None, s.file)
        if not val:
            msg = s.msg or "condition evaluated to false"
            raise XLError(f"static_assert failed: {msg}", s.line or None, s.col or None, s.file)

    def _check(self) -> None:
        for d in self.prog.decls:
            self.cur_decl = d
            if isinstance(d, ConstDecl):
                if d.name in self.const_exprs:
                    self._handle_decl_error(self.dup("constant", d.name, d), d)
                    continue
                self.const_exprs[d.name] = d
                self.origin.setdefault(d.name, getattr(d, "file", None))
        for name in list(self.const_exprs):
            d = self.const_exprs[name]
            self.cur_decl = d
            try:
                self.const_value(name)
            except XLError as ex:
                self._handle_decl_error(ex, d)
        for d in self.prog.decls:
            if isinstance(d, ConstDecl):
                self.cur_decl = d
                try:
                    ct = self.resolve(d.type_ref)
                    self.const_types[d.name] = ct
                    if d.name in self.consts:
                        val = self.consts[d.name]
                        if ct.is_array or ct.ptr or (not is_num(ct) and ct.base != "bool"):
                            raise XLError(f"const {d.name}: unsupported constant type {ct}")
                        if ct.base == "bool":
                            if not isinstance(val, bool):
                                raise XLError(f"const {d.name}: expected bool constant, got {val!r}")
                        elif is_int(ct):
                            if isinstance(val, bool) or not isinstance(val, int):
                                raise XLError(f"const {d.name}: expected integer constant for {ct}, got {val!r}")
                            if ct.base == "usize" or ct.base.startswith("u"):
                                bits = {"u8": 8, "u16": 16, "u32": 32, "u64": 64, "usize": 64}[ct.base]
                                if val < 0 or val >= (1 << bits):
                                    raise XLError(f"const {d.name}: value {val} out of range for {ct}")
                            else:
                                bits = {"i8": 8, "i16": 16, "i32": 32, "i64": 64}[ct.base]
                                lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
                                if val < lo or val > hi:
                                    raise XLError(f"const {d.name}: value {val} out of range for {ct}")
                        elif is_float(ct):
                            if isinstance(val, bool) or not isinstance(val, (int, float)):
                                raise XLError(f"const {d.name}: expected numeric constant for {ct}, got {val!r}")
                except XLError as ex:
                    self._handle_decl_error(ex, d)

        for d in self.prog.decls:
            if isinstance(d, StaticAssert):
                self.cur_decl = d
                try:
                    self._check_static_assert(d)
                except XLError as ex:
                    self._handle_decl_error(ex, d)

        seen_structs: set[str] = set()
        for d in self.prog.decls:
            if isinstance(d, StructDecl):
                self.cur_decl = d
                if d.name in BASE_TYPES:
                    self._handle_decl_error(
                        XLError(f"struct name {d.name!r} collides with a builtin type", d.line, d.col), d
                    )
                    continue
                if d.name in seen_structs:
                    self._handle_decl_error(self.dup("struct", d.name, d), d)
                    continue
                seen_structs.add(d.name)
                self.origin.setdefault(d.name, getattr(d, "file", None))

        for d in self.prog.decls:
            if isinstance(d, StructDecl) and d.name in seen_structs:
                self.cur_decl = d
                try:
                    self._check_struct(d)
                except XLError as ex:
                    self._handle_decl_error(ex, d)

        for d in self.prog.decls:
            self.cur_decl = d
            if isinstance(d, Fn):
                try:
                    self._register_fn(d)
                except XLError as ex:
                    self._handle_decl_error(ex, d)

        self._compute_consumes_params()

        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics and d.name in self.fns:
                self.cur_decl = d
                try:
                    self.check_fn(d)
                except XLError as ex:
                    self._handle_decl_error(ex, d)

        try:
            self._check_capabilities()
        except XLError as ex:
            self._handle_decl_error(ex, self.cur_decl)

    def _check_struct(self, d: StructDecl) -> None:
        if "align" in d.attrs:
            args = d.attrs["align"]
            if len(args) != 1:
                raise XLError("@align needs exactly one argument", d.line, d.col)
            v = self.eval_const(args[0])
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0 or v & (v - 1):
                raise XLError(f"@align needs a positive power of two, got {v!r}", d.line, d.col)
            d.align = v
        if "packed" in d.attrs:
            if "align" in d.attrs:
                raise XLError(f"struct {d.name}: cannot combine @packed and @align", d.line, d.col)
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
                        d.line, d.col,
                    )
            d.packed = True
            d.pack_fmt = fmt
        for bad in ("warp_reduce", "kulisch", "certified", "pure", "no_alloc", "no_io", "prop", "proof"):
            if bad in d.attrs:
                raise XLError(f"@{bad} applies to functions, not structs", d.line, d.col)
        if "soa" in d.attrs:
            if "packed" in d.attrs:
                raise XLError(f"struct {d.name}: cannot combine @packed and @soa", d.line, d.col)
            if "align" in d.attrs:
                raise XLError(f"struct {d.name}: cannot combine @align and @soa", d.line, d.col)
            sargs = d.attrs["soa"]
            if len(sargs) > 1:
                raise XLError("@soa takes at most 1 alignment argument", d.line, d.col)
            soa_align = 64
            if len(sargs) == 1:
                v = self.eval_const(sargs[0])
                if not isinstance(v, int) or isinstance(v, bool) or v <= 0 or v & (v - 1):
                    raise XLError(f"@soa alignment must be a positive power of two, got {v!r}", d.line, d.col)
                soa_align = v
            d.soa = True
            d.soa_align = soa_align
            d.align = soa_align
        fields: dict[str, Type] = {}
        for fname, ftr in d.fields:
            if fname in fields:
                raise XLError(f"{d.name}: duplicate field {fname!r}")
            ft = self.resolve(ftr, allow_dynamic=False)
            if ft.base == "void":
                raise XLError(f"{d.name}.{fname}: a field cannot be void")
            fields[fname] = ft
        if not fields:
            raise XLError(f"struct {d.name}: needs at least one field")
        if d.soa:
            soa_rows: Optional[int] = None
            for fname, ft in fields.items():
                if not (ft.is_array and len(ft.dims) == 1 and isinstance(ft.dims[0], int)):
                    raise XLError(
                        f"struct {d.name}: @soa field {fname!r} must be a 1-D fixed-size array, got {ft}",
                        d.line, d.col,
                    )
                rlen = ft.dims[0]
                if soa_rows is None:
                    soa_rows = rlen
                elif rlen != soa_rows:
                    raise XLError(
                        f"struct {d.name}: @soa field {fname!r} has length {rlen}, expected {soa_rows}",
                        d.line, d.col,
                    )
            d.soa_rows = soa_rows if soa_rows is not None else 0
        self.structs[d.name] = fields

    def _register_fn(self, d: Fn) -> None:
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
                        f"@packed: unknown format {pargs[0].value!r} (expected one of {sorted(PACKED_FORMATS)})",
                        d.line, d.col,
                    )
        if "kulisch" in d.attrs:
            kargs = d.attrs["kulisch"]
            if len(kargs) == 1:
                if not isinstance(kargs[0], StrLit) or kargs[0].value != "exact":
                    raise XLError("@kulisch optional mode must be string literal 'exact'", d.line, d.col)
        if "warp_reduce" in d.attrs:
            wargs = d.attrs["warp_reduce"]
            if len(wargs) == 1:
                wv = self.eval_const(wargs[0])
                if not isinstance(wv, int) or isinstance(wv, bool) or wv not in (16, 32):
                    raise XLError(f"@warp_reduce width must be 16 or 32, got {wv!r}", d.line, d.col)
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
        if "proof" in d.attrs:
            pr_args = d.attrs["proof"]
            if len(pr_args) != 1 or not isinstance(pr_args[0], StrLit):
                raise XLError("@proof takes exactly 1 string theorem-name argument", d.line, d.col)
            tname = pr_args[0].value
            if not tname:
                raise XLError("@proof theorem name must be non-empty", d.line, d.col)
            info = resolve_lean_theorem(tname)
            if info is None:
                lean_path = find_proofs_dir() / "XenoMind.lean"
                if not lean_path.is_file():
                    raise XLError(f"@proof: proofs/XenoMind.lean not found ({lean_path})", d.line, d.col)
                raise XLError(f"@proof: theorem {tname!r} not found in proofs/XenoMind.lean", d.line, d.col)
            self.fn_proofs[d.name] = [info]
        if d.generics:
            pnames = {p.name for p in d.params}
            for g in d.generics:
                if g in pnames:
                    raise XLError(f"{d.name}: generic parameter {g!r} collides with a parameter")
                self.check_var_name(g)
            self.gfns[d.name] = d
            self.origin.setdefault(d.name, getattr(d, "file", None))
            return

        old_dyn, old_used = self.dyn_dims, self.dyn_dim_params
        self.dyn_dims = self._dyn_dim_candidates(d) if not d.extern else set()
        self.dyn_dim_params = set()
        try:
            params: list[tuple[str, Type]] = []
            seen: set[str] = set()
            for p in d.params:
                pt = self.resolve(p.type_ref, allow_dynamic=not d.extern)
                if p.name in seen:
                    raise XLError(f"{d.name}: duplicate parameter {p.name!r}")
                seen.add(p.name)
                self.check_var_name(p.name)
                if pt.base == "void":
                    raise XLError(f"{d.name}: parameter {p.name!r} cannot be void")
                params.append((p.name, pt))
            ret = self.resolve(d.ret, allow_dynamic=False) if d.ret else Type("void")
            setattr(d, "_dyn_dim_params", set(self.dyn_dim_params))
        finally:
            self.dyn_dims, self.dyn_dim_params = old_dyn, old_used
        self.fns[d.name] = (params, ret)
        self.origin.setdefault(d.name, getattr(d, "file", None))
        if d.extern:
            self.externs.add(d.name)

    def _collect_call_nodes(self, node: Any) -> list[Call]:
        calls: list[Call] = []
        stack: list[Any] = [node]
        while stack:
            cur = stack.pop()
            if isinstance(cur, Call):
                calls.append(cur)
                stack.extend(cur.args)
            elif isinstance(cur, Block):
                stack.extend(cur.stmts)
            elif isinstance(cur, Node):
                for k, v in vars(cur).items():
                    if not k.startswith("_") and isinstance(v, (Node, Block, list, tuple)):
                        stack.append(v)
            elif isinstance(cur, (list, tuple)):
                for item in cur:
                    if isinstance(item, (Node, Block, list, tuple)):
                        stack.append(item)
        return calls

    def _collect_calls(self, node: Any) -> list[str]:
        return [c.name for c in self._collect_call_nodes(node)]

    def _compute_consumes_params(self) -> None:
        fn_map: dict[str, Fn] = {
            d.name: d
            for d in self.prog.decls
            if isinstance(d, Fn) and not d.extern and not d.generics
        }
        consumes: dict[str, set[int]] = {name: set() for name in fn_map}

        def walk_block(
            blk: Block,
            origins: dict[str, set[int]],
            fn_name: str,
        ) -> bool:
            changed = False

            def visit_expr(e: Optional[Node]) -> None:
                nonlocal changed
                if e is None:
                    return
                if isinstance(e, Call):
                    for a in e.args:
                        visit_expr(a)
                    if e.name in ("free", "str_free") and len(e.args) == 1 and isinstance(e.args[0], Ident):
                        hit = origins.get(e.args[0].name, set())
                        if hit and not hit.issubset(consumes[fn_name]):
                            consumes[fn_name].update(hit)
                            changed = True
                    elif e.name in consumes:
                        for idx in consumes[e.name]:
                            if idx < len(e.args) and isinstance(e.args[idx], Ident):
                                hit = origins.get(e.args[idx].name, set())
                                if hit and not hit.issubset(consumes[fn_name]):
                                    consumes[fn_name].update(hit)
                                    changed = True
                    return
                if isinstance(e, Node):
                    for k, v in vars(e).items():
                        if k.startswith("_"):
                            continue
                        if isinstance(v, Node):
                            visit_expr(v)
                        elif isinstance(v, (list, tuple)):
                            for item in v:
                                if isinstance(item, Node):
                                    visit_expr(item)

            for st in blk.stmts:
                if isinstance(st, Let):
                    visit_expr(st.expr)
                    if isinstance(st.expr, Ident) and st.expr.name in origins:
                        origins[st.name] = set(origins[st.expr.name])
                    else:
                        origins.pop(st.name, None)
                elif isinstance(st, Assign):
                    visit_expr(st.target)
                    visit_expr(st.expr)
                    if isinstance(st.target, Ident) and st.op == "=":
                        if isinstance(st.expr, Ident) and st.expr.name in origins:
                            origins[st.target.name] = set(origins[st.expr.name])
                        else:
                            origins.pop(st.target.name, None)
                elif isinstance(st, Return):
                    visit_expr(st.expr)
                elif isinstance(st, ExprStmt):
                    visit_expr(st.expr)
                elif isinstance(st, (For, While)):
                    if isinstance(st, While):
                        visit_expr(st.cond)
                    else:
                        visit_expr(st.start)
                        visit_expr(st.end)
                    changed |= walk_block(st.body, dict(origins), fn_name)
                elif isinstance(st, If):
                    visit_expr(st.cond)
                    changed |= walk_block(st.then, dict(origins), fn_name)
                    if isinstance(st.otherwise, Block):
                        changed |= walk_block(st.otherwise, dict(origins), fn_name)
                    elif isinstance(st.otherwise, If):
                        changed |= walk_block(Block([st.otherwise]), dict(origins), fn_name)
            return changed

        while True:
            any_changed = False
            for name, fn in fn_map.items():
                origins: dict[str, set[int]] = {}
                for i, p in enumerate(fn.params):
                    tr = p.type_ref
                    if (tr.base == "u8" and tr.ptr and not tr.dims) or (tr.base == "str" and not tr.ptr and not tr.dims):
                        origins[p.name] = {i}
                any_changed |= walk_block(fn.body, origins, name)
            if not any_changed:
                break

        self.consumes_param = consumes

    def _fn_direct_param_writes(self, fn: Fn) -> list[str]:
        param_names = {p.name for p in fn.params if p.type_ref.dims or p.type_ref.ptr}
        aliases = set(param_names)
        view_makers = {"view1d_make", "view2d_make", "view1d_slice", "view2d_transpose", "view2d_subview"}
        hits: list[str] = []

        def root_ident_name(node: Node) -> Optional[str]:
            cur: Node = node
            while isinstance(cur, (Index, Field)):
                cur = cur.base
            return cur.name if isinstance(cur, Ident) else None

        def walk(blk: Block) -> None:
            for st in blk.stmts:
                if isinstance(st, Let) and st.expr is not None:
                    if isinstance(st.expr, Ident) and st.expr.name in aliases:
                        aliases.add(st.name)
                    elif isinstance(st.expr, Call) and st.expr.name in view_makers:
                        if st.expr.args and isinstance(st.expr.args[0], Ident) and st.expr.args[0].name in aliases:
                            aliases.add(st.name)
                elif isinstance(st, Assign):
                    if isinstance(st.target, Ident) and st.op == "=":
                        if isinstance(st.expr, Ident) and st.expr.name in aliases:
                            aliases.add(st.target.name)
                        elif isinstance(st.expr, Call) and st.expr.name in view_makers:
                            if st.expr.args and isinstance(st.expr.args[0], Ident) and st.expr.args[0].name in aliases:
                                aliases.add(st.target.name)
                    if isinstance(st.target, (Index, Field)):
                        r = root_ident_name(st.target)
                        if r is not None and r in aliases:
                            hits.append("param_write")
                elif isinstance(st, (For, While)):
                    walk(st.body)
                elif isinstance(st, If):
                    walk(st.then)
                    if isinstance(st.otherwise, Block):
                        walk(st.otherwise)
                    elif isinstance(st.otherwise, If):
                        walk(Block([st.otherwise]))

        walk(fn.body)
        for c in self._collect_call_nodes(fn.body):
            if c.name in MUTATING_VIEW_FNS:
                hits.append(c.name)
        return sorted(set(hits))

    def _fn_direct_reads_mem(self, fn: Fn) -> bool:
        stack: list[Any] = list(fn.body.stmts)
        while stack:
            cur = stack.pop()
            if isinstance(cur, Index):
                return True
            if isinstance(cur, Call) and cur.name in (VIEW_READ_FNS | FREIVALDS_FNS | {
                "kulisch92_dot_f64", "kulisch32_dot_f32",
                "welford_mean_f32", "welford_var_f32",
                "hist_logsumexp_u8", "box_dot_ub", "box_abs_lb",
            }):
                return True
            if isinstance(cur, Block):
                stack.extend(cur.stmts)
            elif isinstance(cur, Node):
                for k, v in vars(cur).items():
                    if not k.startswith("_") and isinstance(v, (Node, Block, list, tuple)):
                        stack.append(v)
            elif isinstance(cur, (list, tuple)):
                for item in cur:
                    if isinstance(item, (Node, Block, list, tuple)):
                        stack.append(item)
        return False

    def _fn_direct_entropy_calls(self, fn: Fn) -> list[str]:
        hits: list[str] = []
        for c in self._collect_call_nodes(fn.body):
            if c.name in FREIVALDS_FNS and c.args:
                seed_val = self._try_const_int(c.args[-1])
                if seed_val is None or seed_val == 0:
                    hits.append(c.name)
        return sorted(set(hits))

    def _check_capabilities(self) -> None:
        impure_builtins = STR_ALLOC_FNS | HEAP_FNS | IO_FNS | MUTATING_VIEW_FNS
        fn_bodies: dict[str, Fn] = {
            d.name: d
            for d in self.prog.decls
            if isinstance(d, Fn) and not d.extern
        }
        direct_writes: dict[str, list[str]] = {
            name: self._fn_direct_param_writes(fn)
            for name, fn in fn_bodies.items()
        }
        direct_entropy: dict[str, list[str]] = {
            name: self._fn_direct_entropy_calls(fn)
            for name, fn in fn_bodies.items()
        }
        direct_reads: dict[str, bool] = {
            name: self._fn_direct_reads_mem(fn)
            for name, fn in fn_bodies.items()
        }

        def emit_cap_err(msg: str, d: Fn, cap: str, reported: set[str]) -> None:
            if cap in reported:
                return
            reported.add(cap)
            err = XLError(msg, d.line, d.col, getattr(d, "file", None))
            if self._collect_mode:
                self._record_error(err, d)
            else:
                raise err

        for d in self.prog.decls:
            if not (isinstance(d, Fn) and not d.extern):
                continue
            direct_calls = sorted(set(self._collect_calls(d.body)))
            visited: set[str] = {d.name}
            seen_via: dict[tuple[str, str], None] = {}
            write_via: set[tuple[str, str]] = {(w, d.name) for w in direct_writes.get(d.name, ())}
            entropy_via: set[tuple[str, str]] = {(ec, d.name) for ec in direct_entropy.get(d.name, ())}
            reads_mem = direct_reads.get(d.name, False)
            transitive: set[str] = set()
            work: list[tuple[str, str]] = [(c, d.name) for c in self._collect_calls(d.body)]
            while work:
                callee, via = work.pop()
                transitive.add(callee)
                seen_via[(callee, via)] = None
                if callee in fn_bodies and callee not in visited:
                    visited.add(callee)
                    reads_mem = reads_mem or direct_reads.get(callee, False)
                    for w in direct_writes.get(callee, ()):
                        write_via.add((w, callee))
                    for ec in direct_entropy.get(callee, ()):
                        entropy_via.add((ec, callee))
                    for sub in self._collect_calls(fn_bodies[callee].body):
                        work.append((sub, callee))

            def pick(pred: Any) -> list[dict[str, str]]:
                items = sorted({(c, v) for (c, v) in seen_via if pred(c)})
                return [{"callee": c, "via": v} for c, v in items]

            alloc_hits = pick(lambda c: c in ALLOC_FNS)
            io_hits = pick(lambda c: c in IO_FNS)
            str_hits = pick(lambda c: c in STR_FNS)
            ext_hits = pick(lambda c: c in self.externs)
            entropy_hits = [{"callee": c, "via": v} for c, v in sorted(entropy_via)]
            write_hits = [{"callee": c, "via": v} for c, v in sorted(write_via)]

            reported_caps: set[str] = set()
            # Independent `if` checks so @no_alloc @no_io reports distinct diagnostics for both.
            if "pure" in d.attrs:
                impure_hit = next(iter(pick(lambda c: c in impure_builtins or c in self.externs)), None)
                if impure_hit is not None:
                    emit_cap_err(
                        f"@pure function {d.name!r} cannot call impure function {impure_hit['callee']!r} (via {impure_hit['via']!r})",
                        d, "pure", reported_caps,
                    )
                elif entropy_hits:
                    eh = entropy_hits[0]
                    emit_cap_err(
                        f"@pure function {d.name!r} cannot call entropy/CSPRNG function {eh['callee']!r} with seed 0 or dynamic seed (via {eh['via']!r})",
                        d, "pure", reported_caps,
                    )
                elif write_hits:
                    wh = write_hits[0]
                    emit_cap_err(
                        f"@pure function {d.name!r} cannot mutate parameter/memory ({wh['callee']!r} via {wh['via']!r})",
                        d, "pure", reported_caps,
                    )
            if "no_alloc" in d.attrs:
                ah = next(iter(pick(lambda c: c in ALLOC_FNS or c in self.externs)), None)
                if ah is not None:
                    emit_cap_err(
                        f"@no_alloc function {d.name!r} cannot call allocating/extern function {ah['callee']!r} (via {ah['via']!r})",
                        d, "no_alloc", reported_caps,
                    )
            if "no_io" in d.attrs:
                ih = next(iter(pick(lambda c: c in IO_FNS or c in self.externs)), None)
                if ih is not None:
                    emit_cap_err(
                        f"@no_io function {d.name!r} cannot call I/O/extern function {ih['callee']!r} (via {ih['via']!r})",
                        d, "no_io", reported_caps,
                    )
                elif entropy_hits:
                    eh = entropy_hits[0]
                    emit_cap_err(
                        f"@no_io function {d.name!r} cannot call entropy/CSPRNG function {eh['callee']!r} with seed 0 or dynamic seed (via {eh['via']!r})",
                        d, "no_io", reported_caps,
                    )

            self.fn_effects[d.name] = {
                "direct_calls": direct_calls,
                "transitive_calls": sorted(transitive),
                "alloc_calls": alloc_hits,
                "io_calls": io_hits,
                "entropy_calls": entropy_hits,
                "write_param_calls": write_hits,
                "str_calls": str_hits,
                "extern_calls": ext_hits,
                "reads_mem": reads_mem,
                "inferred_zero_alloc": not alloc_hits and not ext_hits,
                "inferred_zero_io": not io_hits and not entropy_hits and not ext_hits,
                "inferred_zero_entropy": not entropy_hits and not ext_hits,
                "inferred_pure": (
                    not alloc_hits and not io_hits and not entropy_hits
                    and not write_hits and not ext_hits
                ),
            }

            if "prop" in d.attrs:
                if d.generics:
                    self._handle_decl_error(
                        XLError(
                            f"@prop function {d.name!r} cannot be generic",
                            d.line, d.col, getattr(d, "file", None),
                        ),
                        d,
                    )
                    continue
                if d.name not in self.fns:
                    continue
                params, ret = self.fns[d.name]
                if ret.is_array or ret.ptr or ret.base not in ("bool", "i32"):
                    self._handle_decl_error(
                        XLError(
                            f"@prop function {d.name!r} must return bool or i32, got {ret}",
                            d.line, d.col, getattr(d, "file", None),
                        ),
                        d,
                    )
                for pname, pt in params:
                    if pt.ptr or pt.base not in PROP_SCALAR_CTYPES:
                        self._handle_decl_error(
                            XLError(
                                f"@prop function {d.name!r}: parameter {pname!r} must be a supported scalar or array, got {pt}",
                                d.line, d.col, getattr(d, "file", None),
                            ),
                            d,
                        )

    def check_var_name(self, name: str) -> None:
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
        self.ptr_alias = {}
        self._var_ranges = {}
        self._alloc_sizes = {}
        old_dyn_p = self.dyn_dim_params
        self.dyn_dim_params = set(getattr(fn, "_dyn_dim_params", set()))
        env: dict[str, Type] = {}
        for name, t in params:
            if name in env:
                raise XLError(f"{fn.name}: duplicate parameter {name!r}")
            env[name] = t
        try:
            self.check_block(fn.body, env)
            if ret.base != "void" and not self.returns(fn.body):
                raise XLError(f"{fn.name}: missing return of {ret}")
        finally:
            self.dyn_dim_params = old_dyn_p

    def _int_interval(self, e: Node) -> tuple[Optional[int], Optional[int]]:
        """Conservative half-open [lo, hi) integer range for simple loop/const expressions."""
        cv = self._try_const_int(e)
        if cv is not None:
            return (cv, cv + 1)
        if isinstance(e, Ident) and e.name in self._var_ranges:
            return self._var_ranges[e.name]
        if isinstance(e, Cast):
            return self._int_interval(e.expr)
        if isinstance(e, Bin) and e.op in ("+", "-", "*"):
            l_lo, l_hi = self._int_interval(e.left)
            r_lo, r_hi = self._int_interval(e.right)
            if e.op == "+":
                lo = (l_lo + r_lo) if (l_lo is not None and r_lo is not None) else None
                hi = (l_hi + r_hi - 1) if (l_hi is not None and r_hi is not None) else None
                return (lo, hi)
            if e.op == "-":
                lo = (l_lo - (r_hi - 1)) if (l_lo is not None and r_hi is not None) else None
                hi = (l_hi - r_lo) if (l_hi is not None and r_lo is not None) else None
                return (lo, hi)
            if e.op == "*":
                rc = self._try_const_int(e.right)
                lc = self._try_const_int(e.left)
                if rc is not None and rc > 0 and l_lo is not None and l_hi is not None:
                    return (l_lo * rc, (l_hi - 1) * rc + 1)
                if lc is not None and lc > 0 and r_lo is not None and r_hi is not None:
                    return (r_lo * lc, (r_hi - 1) * lc + 1)
        return (None, None)

    def returns(self, b: Block) -> bool:
        for s in b.stmts:
            if isinstance(s, Return):
                return True
            if isinstance(s, If) and s.otherwise is not None:
                o = s.otherwise
                ob = o if isinstance(o, Block) else Block([o])
                if self.returns(s.then) and self.returns(ob):
                    return True
        return False

    def _kill_var(self, name: str) -> None:
        if not self.dead:
            return
        root = self.ptr_alias.get(name, name)
        self.dead[-1].add(name)
        self.dead[-1].add(root)
        for alias, r in self.ptr_alias.items():
            if r == root:
                self.dead[-1].add(alias)

    def _revive_var(self, name: str) -> None:
        for d in self.dead:
            d.discard(name)
        self.ptr_alias.pop(name, None)

    def _is_dead(self, name: str) -> bool:
        if any(name in d for d in self.dead):
            return True
        root = self.ptr_alias.get(name)
        if root is not None and any(root in d for d in self.dead):
            return True
        return False

    def check_block(self, b: Block, env: dict[str, Type], *, propagate_dead: bool = False) -> set[str]:
        killed: set[str] = set()
        self.dead.append(killed)
        saved_prov = dict(self.prov)
        saved_alias = dict(self.ptr_alias)
        try:
            for s in b.stmts:
                if self._collect_mode:
                    try:
                        self.check_stmt(s, env)
                    except XLError as ex:
                        self._record_error(ex, s)
                else:
                    self.check_stmt(s, env)
        finally:
            self.dead.pop()
            self.prov = saved_prov
            if not propagate_dead:
                self.ptr_alias = saved_alias
            else:
                # Keep aliases created before block; only propagate kills of outer names
                outer_names = set(saved_alias.keys()) | set(env.keys())
                self.ptr_alias = saved_alias
                killed = {n for n in killed if n in outer_names}
        return killed

    def check_stmt(self, s: Node, env: dict[str, Type]) -> None:
        try:
            self._check_stmt(s, env)
        except XLError as ex:
            if ex.line is None and getattr(s, "line", 0):
                raise XLError(ex.msg, s.line, s.col, getattr(s, "file", None)) from None
            raise

    def _check_stmt(self, s: Node, env: dict[str, Type]) -> None:
        if isinstance(s, Let):
            if s.name in env:
                raise XLError(f"let {s.name}: already declared in this scope")
            if s.name in self.genv:
                raise XLError(f"let {s.name}: shadows a shape parameter")
            if self.dead:
                self.dead[-1].discard(s.name)
            self.ptr_alias.pop(s.name, None)
            self.check_var_name(s.name)
            if s.type_ref is not None:
                t = self.resolve(s.type_ref, allow_dynamic=False)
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
                        elem = Type(t.base)
                        for el in s.expr.elems:
                            et = self.infer(el, env)
                            _propagate_num_type(el, elem)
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
                        else:
                            _propagate_num_type(s.expr, Type(t.base))
                    elif et.is_array:
                        raise XLError(f"let {s.name}: cannot assign array {et} to scalar {t}")
                    elif et != t and not (is_num(et) and is_num(t)):
                        raise XLError(f"let {s.name}: {et} vs {t}")
                    else:
                        if self.strict_types and _is_narrowing(et, t, s.expr):
                            raise XLError(
                                f"let {s.name}: implicit narrowing conversion from {et} to {t} "
                                f"(use explicit {t.base}(...) cast)"
                            )
                        _propagate_num_type(s.expr, t)
                env[s.name] = t
                self.prov[s.name] = (
                    slice_span(s.expr, self.prov) if t.ptr and s.expr is not None else None
                )
                self._alloc_sizes.pop(s.name, None)
                if s.expr is not None and isinstance(s.expr, Call) and s.expr.name == "alloc" and len(s.expr.args) == 1:
                    asz = self._try_const_int(s.expr.args[0])
                    if asz is not None and asz >= 0:
                        self._alloc_sizes[s.name] = asz
                elif s.expr is not None and isinstance(s.expr, Ident) and s.expr.name in self._alloc_sizes:
                    self._alloc_sizes[s.name] = self._alloc_sizes[s.expr.name]
                # Track heap pointer / string aliasing for sound UAF detection
                if s.expr is not None and isinstance(s.expr, Ident) and (is_heap_ptr(t) or is_str(t)):
                    root = self.ptr_alias.get(s.expr.name, s.expr.name)
                    self.ptr_alias[s.name] = root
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
            self._alloc_sizes.pop(s.name, None)
            if isinstance(s.expr, Call) and s.expr.name == "alloc" and len(s.expr.args) == 1:
                asz = self._try_const_int(s.expr.args[0])
                if asz is not None and asz >= 0:
                    self._alloc_sizes[s.name] = asz
            elif isinstance(s.expr, Ident) and s.expr.name in self._alloc_sizes:
                self._alloc_sizes[s.name] = self._alloc_sizes[s.expr.name]
            if isinstance(s.expr, Ident) and (is_heap_ptr(t) or is_str(t)):
                root = self.ptr_alias.get(s.expr.name, s.expr.name)
                self.ptr_alias[s.name] = root
            return
        if isinstance(s, Assign):
            if isinstance(s.target, Ident):
                if s.target.name in self.loop_vars:
                    raise XLError(f"{s.target.name!r} is a loop variable and is read-only")
                if s.target.name in self.dyn_dim_params:
                    raise XLError(f"{s.target.name!r} is a dynamic array shape parameter and is read-only")
                if s.target.name not in env:
                    raise XLError(f"cannot assign to {s.target.name!r}")
            elif not isinstance(s.target, (Index, Field)):
                raise XLError("assignment target is not an lvalue")
            if isinstance(s.target, Ident) and s.op == "=":
                et = self.infer(s.expr, env)
                self._revive_var(s.target.name)
                tt = self.infer(s.target, env)
                self._alloc_sizes.pop(s.target.name, None)
                if isinstance(s.expr, Call) and s.expr.name == "alloc" and len(s.expr.args) == 1:
                    asz = self._try_const_int(s.expr.args[0])
                    if asz is not None and asz >= 0:
                        self._alloc_sizes[s.target.name] = asz
                elif isinstance(s.expr, Ident) and s.expr.name in self._alloc_sizes:
                    self._alloc_sizes[s.target.name] = self._alloc_sizes[s.expr.name]
                if (is_heap_ptr(tt) or is_str(tt)) and isinstance(s.expr, Ident):
                    self.ptr_alias[s.target.name] = self.ptr_alias.get(s.expr.name, s.expr.name)
            else:
                tt = self.infer(s.target, env)
                et = self.infer(s.expr, env)
            if tt.is_array:
                raise XLError("cannot assign to a whole array")
            if s.op != "=" and not (is_num(tt) and is_num(et)):
                raise XLError(f"operator {s.op!r} needs numeric operands, got {tt} and {et}")
            if not (is_num(tt) and is_num(et)) and tt != et:
                raise XLError(f"assignment {tt} = {et}")
            if self.strict_types and is_num(tt) and is_num(et) and _is_narrowing(et, tt, s.expr):
                raise XLError(
                    f"implicit narrowing assignment from {et} to {tt} "
                    f"(use explicit {tt.base}(...) cast)"
                )
            if is_float(tt) or tt.base in ("i64", "u64", "u32", "usize"):
                _propagate_num_type(s.expr, tt)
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
            prev_range = self._var_ranges.get(s.var)
            lo_v = self._try_const_int(s.start)
            hi_v = self._try_const_int(s.end)
            if lo_v is not None or hi_v is not None:
                self._var_ranges[s.var] = (lo_v, hi_v)
            else:
                self._var_ranges.pop(s.var, None)
            self.loop_depth += 1
            self.loop_vars.append(s.var)
            self._pre_loop_envs.append(set(env.keys()))
            try:
                killed = self.check_block(s.body, inner, propagate_dead=True)
            finally:
                self._pre_loop_envs.pop()
                self.loop_vars.pop()
                self.loop_depth -= 1
                if prev_range is None:
                    self._var_ranges.pop(s.var, None)
                else:
                    self._var_ranges[s.var] = prev_range
            if self.dead and killed:
                self.dead[-1].update(n for n in killed if n in env)
            return
        if isinstance(s, While):
            c = self.infer(s.cond, env)
            if c.is_array or is_str(c):
                raise XLError("while condition must be a scalar")
            self.loop_depth += 1
            self._pre_loop_envs.append(set(env.keys()))
            try:
                killed = self.check_block(s.body, dict(env), propagate_dead=True)
            finally:
                self._pre_loop_envs.pop()
                self.loop_depth -= 1
            if self.dead and killed:
                self.dead[-1].update(n for n in killed if n in env)
            return
        if isinstance(s, If):
            c = self.infer(s.cond, env)
            if c.is_array or is_str(c):
                raise XLError("if condition must be a scalar")
            killed_then = self.check_block(s.then, dict(env), propagate_dead=True)
            killed_else: set[str] = set()
            if s.otherwise is not None:
                if isinstance(s.otherwise, If):
                    sub_dead: set[str] = set()
                    self.dead.append(sub_dead)
                    try:
                        self.check_stmt(s.otherwise, dict(env))
                    finally:
                        self.dead.pop()
                    killed_else = {n for n in sub_dead if n in env}
                else:
                    killed_else = self.check_block(s.otherwise, dict(env), propagate_dead=True)
            # Conservative flow-sensitive UAF: if freed on EITHER branch, treat as dead after `if`
            if self.dead:
                self.dead[-1].update(killed_then | killed_else)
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
                    and not t.ptr and not self.current_ret.ptr
                )):
                    raise XLError(f"return {t} from a function declared {self.current_ret}")
                if self.strict_types and is_num(t) and is_num(self.current_ret) and _is_narrowing(t, self.current_ret, s.expr):
                    raise XLError(
                        f"implicit narrowing return from {t} to {self.current_ret} "
                        f"(use explicit {self.current_ret.base}(...) cast)"
                    )
                if is_float(self.current_ret) or self.current_ret.base in ("i64", "u64", "u32", "usize"):
                    _propagate_num_type(s.expr, self.current_ret)
            elif self.current_ret.base != "void":
                raise XLError(f"return needs {self.current_ret}")
            return
        if isinstance(s, (Break, Continue)):
            if self.loop_depth == 0:
                raise XLError(f"{type(s).__name__.lower()} outside a loop")
            return
        if isinstance(s, StaticAssert):
            self._check_static_assert(s)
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
                raise XLError(ex.msg, e.line, e.col, getattr(e, "file", None)) from None
            raise

    def _infer(self, e: Node, env: dict[str, Type]) -> Type:
        if isinstance(e, Num):
            if num_is_float(e.raw):
                t = Type("f32")
            else:
                val = int(e.raw, 0)
                if val > 0xFFFFFFFFFFFFFFFF:
                    raise XLError(f"integer literal {e.raw} exceeds u64 max (UINT64_MAX)")
                if val > 0x7FFFFFFFFFFFFFFF:
                    t = Type("u64")
                elif val > 0x7FFFFFFF or val < -0x80000000:
                    t = Type("i64")
                else:
                    t = Type("i32")
        elif isinstance(e, StrLit):
            t = Type("str")
        elif isinstance(e, BoolLit):
            t = Type("bool")
        elif isinstance(e, Ident):
            if self._is_dead(e.name):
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
            t = self.resolve(e.type, allow_dynamic=False)
            src = self.infer(e.expr, env)
            if t.is_array:
                raise XLError("cast to array type")
            if t.ptr or t.base in self.structs or src.ptr or src.base in self.structs or src.is_array:
                raise XLError(f"cannot cast {src} to {t}")
            if is_str(t) or is_str(src):
                raise XLError(f"cannot cast {src} to {t}")
            if t.base == "f64" and is_float(src):
                _propagate_num_type(e.expr, t)
        elif isinstance(e, Un):
            if (
                e.op == "-"
                and isinstance(e.expr, Num)
                and not num_is_float(e.expr.raw)
                and int(e.expr.raw, 0) == 0x8000000000000000
            ):
                e.expr.ty = Type("i64")
                t = Type("i64")
            else:
                a = self.infer(e.expr, env)
                if a.is_array or (a.base in self.structs and not a.ptr) or (a.ptr and e.op != "!") or is_str(a):
                    raise XLError(f"operator {e.op!r} cannot apply to {a}")
                if e.op in ("+", "-", "~") and a.base == "bool":
                    raise XLError(f"operator {e.op!r} cannot apply to bool")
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
                else:
                    if is_num(a) and is_num(b):
                        pt = promote_numeric(a, b)
                        _propagate_num_type(e.left, pt)
                        _propagate_num_type(e.right, pt)
                t = Type("bool")
            elif op in ("<", "<=", ">", ">="):
                if not (is_num(a) and is_num(b)):
                    raise XLError(f"cannot compare {a} with {b}")
                pt = promote_numeric(a, b)
                _propagate_num_type(e.left, pt)
                _propagate_num_type(e.right, pt)
                t = Type("bool")
            elif op in ("<<", ">>"):
                if not (is_int(a) and is_int(b)):
                    raise XLError(f"'{op}' needs integers, got {a} and {b}")
                bits = _INT_RANK[a.base][0]
                sc = self._try_const_int(e.right)
                if sc is not None:
                    if sc < 0:
                        raise XLError(f"shift count {sc} cannot be negative")
                    if sc >= bits:
                        if isinstance(e.left, Num) and not num_is_float(e.left.raw) and sc < 64:
                            e.left.ty = Type("u64")
                            a = Type("u64")
                        else:
                            raise XLError(f"shift count {sc} out of range for {a} (width {bits})")
                    elif (
                        op == "<<"
                        and sc == 31
                        and a.base == "i32"
                        and isinstance(e.left, Num)
                        and not num_is_float(e.left.raw)
                        and int(e.left.raw, 0) > 0
                    ):
                        e.left.ty = Type("u32")
                        a = Type("u32")
                t = a
            elif op == "%" or op in ("&", "|", "^"):
                if not (is_int(a) and is_int(b)):
                    raise XLError(f"'{op}' needs integers, got {a} and {b}")
                t = promote_numeric(a, b)
                if t.base in ("i64", "u64", "u32", "usize"):
                    _propagate_num_type(e.left, t)
                    _propagate_num_type(e.right, t)
            else:  # + - * /
                if not (is_num(a) and is_num(b)):
                    raise XLError(f"'{op}' needs numbers, got {a} and {b}")
                t = promote_numeric(a, b)
                if t.base in ("f64", "i64", "u64", "u32", "usize"):
                    _propagate_num_type(e.left, t)
                    _propagate_num_type(e.right, t)
        elif isinstance(e, ArrayLit):
            raise XLError("array literals are only allowed as a let initializer")
        elif isinstance(e, Ternary):
            c = self.infer(e.cond, env)
            if c.is_array or is_str(c):
                raise XLError("ternary condition must be a scalar")
            a = self.infer(e.a, env)
            b = self.infer(e.b, env)
            if a.is_array or b.is_array:
                raise XLError("ternary on arrays is not supported")
            if (a.base in self.structs and not a.ptr) or (b.base in self.structs and not b.ptr):
                raise XLError("ternary on structs is not supported")
            if is_str(a) or is_str(b):
                if not (is_str(a) and is_str(b)):
                    raise XLError(f"ternary branch mismatch: {a} vs {b}")
                t = Type("str")
            elif is_num(a) and is_num(b):
                t = promote_numeric(a, b)
                if t.base in ("f64", "i64", "u64", "u32", "usize"):
                    _propagate_num_type(e.a, t)
                    _propagate_num_type(e.b, t)
            elif a == b:
                t = a
            else:
                raise XLError(f"ternary branch mismatch: {a} vs {b}")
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
                if len(e.indices) != 1:
                    raise XLError(f"too many indices for {bt}")
                ix = e.indices[0]
                it = self.infer(ix, env)
                if it.is_array or not is_int(it):
                    raise XLError("index must be an integer")
                cv = self._try_const_int(ix)
                ilo, ihi = self._int_interval(ix)
                if cv is not None and cv < 0:
                    raise XLError(f"index {cv} out of bounds (negative pointer index)")
                if cv is None and ilo is not None and ilo < 0 and (ihi is None or ihi > ilo):
                    raise XLError(f"index interval [{ilo}, {ihi}) may be negative")
                if isinstance(e.base, Ident) and e.base.name in self._alloc_sizes:
                    cap = self._alloc_sizes[e.base.name]
                    if cv is not None and cv >= cap:
                        raise XLError(f"index {cv} out of bounds for allocation of size {cap}")
                    if cv is None and ihi is not None and (ilo is None or ihi > max(0, ilo)) and ihi > cap:
                        raise XLError(f"index interval [{ilo}, {ihi}) out of bounds for allocation of size {cap}")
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
                cv = self._try_const_int(ix)
                if cv is not None and cv < 0:
                    raise XLError(f"index {cv} out of bounds (negative index)")
                if isinstance(bt.dims[k], int):
                    if cv is not None and cv >= bt.dims[k]:
                        raise XLError(f"index {cv} out of bounds for dimension {bt.dims[k]}")
                    if cv is None:
                        ilo, ihi = self._int_interval(ix)
                        if ilo is not None and ilo < 0 and (ihi is None or ihi > ilo):
                            raise XLError(f"index interval [{ilo}, {ihi}) out of bounds for dimension {bt.dims[k]}")
                        if ihi is not None and (ilo is None or ihi > max(0, ilo)) and ihi > bt.dims[k]:
                            raise XLError(f"index interval [{ilo}, {ihi}) out of bounds for dimension {bt.dims[k]}")
            t = Type(bt.base, bt.dims[len(e.indices):])
        elif isinstance(e, Slice):
            bt = self.infer(e.base, env)
            if not bt.is_array:
                raise XLError(f"slice of a non-array {bt}: a slice needs a static length")
            if not isinstance(bt.dims[0], int):
                raise XLError(f"slice of dynamic array {bt}: use view1d/view2d for runtime slicing")
            lo, hi = self.eval_const(e.lo), self.eval_const(e.hi)
            for name, v in (("start", lo), ("end", hi)):
                if not isinstance(v, int) or isinstance(v, bool):
                    raise XLError(f"slice {name} must be a compile-time integer, got {v!r}")
            if lo < 0 or hi > bt.dims[0] or lo >= hi:
                raise XLError(
                    f"slice {lo}..{hi} out of bounds for {bt} "
                    f"(need 0 <= start < end <= {bt.dims[0]})"
                )
            e.lo_v, e.hi_v = lo, hi
            t = Type(bt.base, (hi - lo,) + bt.dims[1:], True)
        else:
            raise XLError(f"unhandled expression {type(e).__name__}")
        e.ty = t
        return t

    def _try_const_int(self, e: Node) -> Optional[int]:
        try:
            v = self.eval_const(e)
            return v if isinstance(v, int) and not isinstance(v, bool) else None
        except XLError:
            return None

    def _check_restrict_aliases(self, fn_name: str, arrays: list[tuple[str, Node]]) -> None:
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
                        f"{fn_name}: {arrays[i][0]} and {arrays[j][0]} are "
                        "restrict parameters but the same array is passed for both"
                    )

    def infer_call(self, e: Call, env: dict[str, Type]) -> Type:
        n = len(e.args)
        if e.name in self.gfns:
            return self.infer_generic_call(e, env)
        if e.name in self.fns:
            params, ret = self.fns[e.name]
            if n != len(params):
                raise XLError(f"{e.name}: expected {len(params)} args, got {n}")
            arg_nodes = {pname: arg for arg, (pname, _) in zip(e.args, params)}
            arrays: list[tuple[str, Node]] = []
            for arg, (pname, pt) in zip(e.args, params):
                at = self.infer(arg, env)
                if pt.is_array:
                    if not at.is_array or at.base != pt.base or len(at.dims) != len(pt.dims):
                        raise XLError(f"{e.name}({pname}): expected {pt}, got {at}")
                    # Verify each dim (exact match for static; bind/check against scalar arg for dynamic)
                    for pd, ad in zip(pt.dims, at.dims):
                        if isinstance(pd, int):
                            if ad != pd:
                                raise XLError(f"{e.name}({pname}): expected {pt}, got {at}")
                        else:
                            bound_arg = arg_nodes.get(pd)
                            if bound_arg is not None:
                                bc = self._try_const_int(bound_arg)
                                if bc is not None and isinstance(ad, int) and ad != bc:
                                    raise XLError(
                                        f"{e.name}({pname}): dimension {pd}={bc} mismatches argument {at}"
                                    )
                                elif isinstance(bound_arg, Ident) and isinstance(ad, str) and ad != bound_arg.name:
                                    raise XLError(
                                        f"{e.name}({pname}): dynamic dimension {pd} ({bound_arg.name}) mismatches {at}"
                                    )
                    arrays.append((pname, arg))
                elif at.is_array:
                    raise XLError(f"{e.name}({pname}): expected scalar, got {at}")
                elif not ((is_num(at) and is_num(pt)) or at == pt):
                    raise XLError(f"{e.name}({pname}): expected {pt}, got {at}")
                else:
                    if self.strict_types and is_num(at) and is_num(pt) and _is_narrowing(at, pt, arg):
                        raise XLError(
                            f"{e.name}({pname}): implicit narrowing conversion from {at} to {pt} "
                            f"(use explicit {pt.base}(...) cast)"
                        )
                    if is_float(pt) or pt.base in ("i64", "u64", "u32", "usize"):
                        _propagate_num_type(arg, pt)
            self._check_restrict_aliases(e.name, arrays)
            consumed = self.consumes_param.get(e.name)
            if consumed:
                seen_consumed: set[str] = set()
                for ci in sorted(consumed):
                    if ci < len(e.args) and isinstance(e.args[ci], Ident):
                        nm = e.args[ci].name
                        root = self.ptr_alias.get(nm, nm)
                        if root in seen_consumed:
                            raise XLError(
                                f"{e.name}: variable {nm!r} (alias of {root!r}) passed to multiple consuming parameters"
                            )
                        seen_consumed.add(root)
                        if self._pre_loop_envs:
                            pre = self._pre_loop_envs[-1]
                            if nm in pre or root in pre:
                                raise XLError(
                                    f"{e.name}: cannot pass pre-loop variable {nm!r} to consuming function inside a loop (potential double-free)"
                                )
                        self._kill_var(nm)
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
                            "primitive, cast the argument to f32"
                        )
            if e.name in SPEAR2 or e.name in FAST2:
                want = 2
            elif e.name in SPEAR1 or e.name in FAST1:
                want = 1
            else:
                want = 1 if e.name in MATH1 else (3 if e.name in MATH3 else 2)
            if n != want:
                raise XLError(f"{e.name}: expected {want} args, got {n}")
            if e.name == "clamp":
                t0 = e.args[0].ty  # type: ignore[assignment]
                if t0 and t0.base == "f64":
                    _propagate_num_type(e.args[1], t0)
                    _propagate_num_type(e.args[2], t0)
                return t0  # type: ignore[return-value]
            if any(a.ty and a.ty.base == "f64" for a in e.args):
                for a in e.args:
                    _propagate_num_type(a, Type("f64"))
                return Type("f64")
            return e.args[0].ty  # type: ignore[return-value]
        if e.name in ("min", "max"):
            if n != 2:
                raise XLError(f"{e.name}: expected 2 args")
            a = self.scalar(e.args[0], env, e.name)
            b = self.scalar(e.args[1], env, e.name)
            pt = promote_numeric(a, b)
            if pt.base == "f64":
                _propagate_num_type(e.args[0], pt)
                _propagate_num_type(e.args[1], pt)
            return pt
        if e.name == "select":
            if n != 3:
                raise XLError("select: expected 3 args")
            self.scalar(e.args[0], env, "select")
            a = self.scalar(e.args[1], env, "select")
            b = self.scalar(e.args[2], env, "select")
            pt = promote_numeric(a, b)
            if pt.base == "f64":
                _propagate_num_type(e.args[1], pt)
                _propagate_num_type(e.args[2], pt)
            return pt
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
                if not is_int(self.scalar(arg, env, "b243_pack5")):
                    raise XLError("b243_pack5: expected integer trit scalar")
            return Type("u8")
        if e.name == "b243_unpack":
            if n != 2:
                raise XLError("b243_unpack: expected 2 args (byte, idx)")
            for arg in e.args:
                if not is_int(self.scalar(arg, env, "b243_unpack")):
                    raise XLError("b243_unpack: expected integer scalar")
            return Type("i32")
        if e.name == "int4_pack2":
            if n != 2:
                raise XLError("int4_pack2: expected 2 args (lo, hi)")
            for arg in e.args:
                if not is_int(self.scalar(arg, env, "int4_pack2")):
                    raise XLError("int4_pack2: expected integer scalar")
            return Type("u8")
        if e.name in ("int4_lo", "int4_hi"):
            if n != 1:
                raise XLError(f"{e.name}: expected 1 arg")
            if not is_int(self.scalar(e.args[0], env, e.name)):
                raise XLError(f"{e.name}: expected integer scalar")
            return Type("i32")
        if e.name == "bf16_to_f32":
            if n != 1:
                raise XLError("bf16_to_f32: expected 1 arg")
            if not is_int(self.scalar(e.args[0], env, "bf16_to_f32")):
                raise XLError("bf16_to_f32: expected u16 integer scalar")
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
                if not is_int(self.scalar(arg, env, e.name)):
                    raise XLError(f"{e.name}: expected integer scalar")
            return Type("i32")
        if e.name == "fitq2_hash_u32":
            if n != 2:
                raise XLError("fitq2_hash_u32: expected 2 args (state, lane)")
            for arg in e.args:
                if not is_int(self.scalar(arg, env, "fitq2_hash_u32")):
                    raise XLError("fitq2_hash_u32: expected integer scalar")
            return Type("u32")
        # ---- Algebraic Jewels builtins ----
        if e.name in ("add_m61", "sub_m61", "mul_m61"):
            if n != 2:
                raise XLError(f"{e.name}: expected 2 args (a, b)")
            for arg in e.args:
                if not is_int(self.scalar(arg, env, e.name)):
                    raise XLError(f"{e.name}: expected integer scalars")
            return Type("u64")
        if e.name == "freivalds_matmul_m61":
            if n != 7:
                raise XLError("freivalds_matmul_m61: expected 7 args (C, A, B, M, K, N, seed)")
            for i in range(3):
                at = self.infer(e.args[i], env)
                if not (at.is_array or at.ptr) or at.base not in ("i64", "u64"):
                    raise XLError(f"freivalds_matmul_m61: arg {i + 1} must be i64/u64 array, got {at}")
            for i in range(3, 7):
                if not is_int(self.scalar(e.args[i], env, e.name)):
                    raise XLError("freivalds_matmul_m61: M, K, N, seed must be integers")
            return Type("i32")
        if e.name == "freivalds_matvec_m61":
            if n != 6:
                raise XLError("freivalds_matvec_m61: expected 6 args (W, x, y, rows, cols, seed)")
            for i in range(3):
                at = self.infer(e.args[i], env)
                if not (at.is_array or at.ptr) or at.base not in ("i64", "u64"):
                    raise XLError(f"freivalds_matvec_m61: arg {i + 1} must be i64/u64 array, got {at}")
            for i in range(3, 6):
                if not is_int(self.scalar(e.args[i], env, e.name)):
                    raise XLError("freivalds_matvec_m61: rows, cols, seed must be integers")
            return Type("i32")
        if e.name == "kulisch92_dot_f64":
            if n != 3:
                raise XLError("kulisch92_dot_f64: expected 3 args (a, b, n)")
            for i in range(2):
                at = self.infer(e.args[i], env)
                if not (at.is_array or at.ptr) or at.base != "f64":
                    raise XLError(f"kulisch92_dot_f64: arg {i + 1} must be f64 array, got {at}")
            if not is_int(self.scalar(e.args[2], env, e.name)):
                raise XLError("kulisch92_dot_f64: n must be an integer")
            return Type("f64")
        if e.name == "kulisch32_dot_f32":
            if n != 3:
                raise XLError("kulisch32_dot_f32: expected 3 args (a, b, n)")
            for i in range(2):
                at = self.infer(e.args[i], env)
                if not (at.is_array or at.ptr) or at.base != "f32":
                    raise XLError(f"kulisch32_dot_f32: arg {i + 1} must be f32 array, got {at}")
            if not is_int(self.scalar(e.args[2], env, e.name)):
                raise XLError("kulisch32_dot_f32: n must be an integer")
            return Type("f32")
        if e.name in ("welford_mean_f32", "welford_var_f32"):
            if n != 2:
                raise XLError(f"{e.name}: expected 2 args (x, n)")
            at = self.infer(e.args[0], env)
            if not (at.is_array or at.ptr) or at.base != "f32":
                raise XLError(f"{e.name}: arg 1 must be f32 array, got {at}")
            if not is_int(self.scalar(e.args[1], env, e.name)):
                raise XLError(f"{e.name}: n must be an integer")
            return Type("f64")
        if e.name == "valuation_rbf_ucut":
            if n != 1:
                raise XLError("valuation_rbf_ucut: expected 1 arg (tau)")
            self.scalar(e.args[0], env, e.name)
            return Type("u32")
        if e.name == "valuation_rbf_keep_f32":
            if n != 2:
                raise XLError("valuation_rbf_keep_f32: expected 2 args (x, u_cut)")
            self.scalar(e.args[0], env, e.name)
            if not is_int(self.scalar(e.args[1], env, e.name)):
                raise XLError("valuation_rbf_keep_f32: u_cut must be an integer")
            return Type("i32")
        if e.name == "hist_logsumexp_u8":
            if n != 4:
                raise XLError("hist_logsumexp_u8: expected 4 args (codes, n, lut256, beta)")
            ct = self.infer(e.args[0], env)
            if not (ct.is_array or ct.ptr) or ct.base != "u8":
                raise XLError(f"hist_logsumexp_u8: codes must be u8 array, got {ct}")
            if not is_int(self.scalar(e.args[1], env, e.name)):
                raise XLError("hist_logsumexp_u8: n must be an integer")
            lt = self.infer(e.args[2], env)
            if not (lt.is_array or lt.ptr) or lt.base != "f32":
                raise XLError(f"hist_logsumexp_u8: lut256 must be f32 array, got {lt}")
            self.scalar(e.args[3], env, e.name)
            _propagate_num_type(e.args[3], Type("f64"))
            return Type("f64")
        if e.name == "freivalds_bf16_matvec_m61":
            if n != 6:
                raise XLError("freivalds_bf16_matvec_m61: expected 6 args (W_bf16, x_bf16, y_m61, rows, cols, seed)")
            for i in range(2):
                at = self.infer(e.args[i], env)
                if not (at.is_array or at.ptr) or at.base != "u16":
                    raise XLError(f"freivalds_bf16_matvec_m61: arg {i + 1} must be u16 array, got {at}")
            yt = self.infer(e.args[2], env)
            if not (yt.is_array or yt.ptr) or yt.base != "u64":
                raise XLError(f"freivalds_bf16_matvec_m61: arg 3 must be u64 array, got {yt}")
            for i in range(3, 6):
                if not is_int(self.scalar(e.args[i], env, e.name)):
                    raise XLError("freivalds_bf16_matvec_m61: rows, cols, seed must be integers")
            return Type("i32")
        if e.name == "freivalds_conv1d_m61":
            if n != 6:
                raise XLError("freivalds_conv1d_m61: expected 6 args (x, nx, w, nw, y, seed)")
            for i in (0, 2, 4):
                at = self.infer(e.args[i], env)
                if not (at.is_array or at.ptr) or at.base not in ("i64", "u64"):
                    raise XLError(f"freivalds_conv1d_m61: arg {i + 1} must be i64/u64 array, got {at}")
            for i in (1, 3, 5):
                if not is_int(self.scalar(e.args[i], env, e.name)):
                    raise XLError("freivalds_conv1d_m61: nx, nw, seed must be integers")
            return Type("i32")
        if e.name == "freivalds_dist2_m61":
            if n != 7:
                raise XLError("freivalds_dist2_m61: expected 7 args (Q, K, D, nq, nk, dim, seed)")
            for i in range(3):
                at = self.infer(e.args[i], env)
                if not (at.is_array or at.ptr) or at.base not in ("i64", "u64"):
                    raise XLError(f"freivalds_dist2_m61: arg {i + 1} must be i64/u64 array, got {at}")
            for i in range(3, 7):
                if not is_int(self.scalar(e.args[i], env, e.name)):
                    raise XLError("freivalds_dist2_m61: nq, nk, dim, seed must be integers")
            return Type("i32")
        if e.name in ("up_signsafe", "down_signsafe"):
            if n != 3:
                raise XLError(f"{e.name}: expected 3 args (x, eta_rel, delta_abs)")
            for arg in e.args:
                self.scalar(arg, env, e.name)
                _propagate_num_type(arg, Type("f64"))
            return Type("f64")
        if e.name in ("box_dot_ub", "box_abs_lb"):
            if n != 4:
                raise XLError(f"{e.name}: expected 4 args (q, L, U, dim)")
            for i in range(3):
                at = self.infer(e.args[i], env)
                if not (at.is_array or at.ptr) or at.base != "f32":
                    raise XLError(f"{e.name}: arg {i + 1} must be f32 array, got {at}")
            if not is_int(self.scalar(e.args[3], env, e.name)):
                raise XLError(f"{e.name}: dim must be an integer")
            return Type("f64")
        # ---- Cert / Views / Warp / IO / Heap ----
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
            if not is_int(self.scalar(e.args[1], env, e.name)) or not is_int(self.scalar(e.args[2], env, e.name)):
                raise XLError("view1d_make: len and stride must be integers")
            return Type(f"view1d_{at.base}")
        if e.name == "view1d_slice":
            if n != 5:
                raise XLError("view1d_slice: expected 5 args (v, start, len, step, out)")
            vt = self.infer(e.args[0], env)
            if vt.base not in ("view1d_f32", "view1d_f64") or vt.ptr or vt.is_array:
                raise XLError(f"view1d_slice: expected view1d<f32|f64>, got {vt}")
            for ix in (1, 2, 3):
                if not is_int(self.scalar(e.args[ix], env, e.name)):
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
            if not is_int(self.scalar(e.args[1], env, e.name)):
                raise XLError("view1d_get: index must be an integer")
            return Type("f64" if vt.base.endswith("f64") else "f32")
        if e.name == "view1d_set":
            if n != 3:
                raise XLError("view1d_set: expected 3 args (v, i, val)")
            vt = self.infer(e.args[0], env)
            if vt.base not in ("view1d_f32", "view1d_f64") or vt.ptr or vt.is_array:
                raise XLError(f"view1d_set: expected view1d<f32|f64>, got {vt}")
            if not is_int(self.scalar(e.args[1], env, e.name)):
                raise XLError("view1d_set: index must be an integer")
            self.scalar(e.args[2], env, e.name)
            if vt.base.endswith("f64"):
                _propagate_num_type(e.args[2], Type("f64"))
            return Type("void")
        if e.name == "view2d_make":
            if n != 5:
                raise XLError("view2d_make: expected 5 args (arr, rows, cols, rstride, cstride)")
            at = self.infer(e.args[0], env)
            if not (at.is_array or at.ptr) or at.base not in ("f32", "f64"):
                raise XLError(f"view2d_make: expected f32/f64 array or ptr, got {at}")
            for ix in (1, 2, 3, 4):
                if not is_int(self.scalar(e.args[ix], env, e.name)):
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
                if not is_int(self.scalar(e.args[ix], env, e.name)):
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
                if not is_int(self.scalar(e.args[ix], env, e.name)):
                    raise XLError("view2d_get: r and c must be integers")
            return Type("f64" if vt.base.endswith("f64") else "f32")
        if e.name == "view2d_set":
            if n != 4:
                raise XLError("view2d_set: expected 4 args (v, r, c, val)")
            vt = self.infer(e.args[0], env)
            if vt.base not in ("view2d_f32", "view2d_f64") or vt.ptr or vt.is_array:
                raise XLError(f"view2d_set: expected view2d<f32|f64>, got {vt}")
            for ix in (1, 2):
                if not is_int(self.scalar(e.args[ix], env, e.name)):
                    raise XLError("view2d_set: r and c must be integers")
            self.scalar(e.args[3], env, e.name)
            if vt.base.endswith("f64"):
                _propagate_num_type(e.args[3], Type("f64"))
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
            _propagate_num_type(e.args[0], Type("f64"))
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
            if not is_int(self.scalar(e.args[0], env, "alloc")):
                raise XLError("alloc: expected an integer element count")
            return Type("u8", (), True)
        if e.name == "free":
            if n != 1:
                raise XLError("free: expected 1 arg")
            t = self.infer(e.args[0], env)
            if not is_heap_ptr(t):
                raise XLError(f"free: expected a heap pointer from alloc, got {t}")
            if isinstance(e.args[0], Ident):
                nm = e.args[0].name
                if self._pre_loop_envs:
                    root = self.ptr_alias.get(nm, nm)
                    pre = self._pre_loop_envs[-1]
                    if nm in pre or root in pre:
                        raise XLError(f"free: cannot free pre-loop variable {nm!r} inside a loop (potential double-free)")
                self._kill_var(nm)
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
                if isinstance(e.args[0], Ident):
                    nm = e.args[0].name
                    if self._pre_loop_envs:
                        root = self.ptr_alias.get(nm, nm)
                        pre = self._pre_loop_envs[-1]
                        if nm in pre or root in pre:
                            raise XLError(f"str_free: cannot free pre-loop variable {nm!r} inside a loop (potential double-free)")
                    self._kill_var(nm)
                return Type("void")
            return Type("str")
        raise XLError(f"unknown function {e.name!r}")

    # ---- shape generics ----

    def _pattern_str(self, tr: TypeRef) -> str:
        s = ("&" if tr.ptr else "") + tr.base
        for d in tr.dims:
            s += f"[{d.name}]" if isinstance(d, Ident) else "[?]"
        return s

    def _bind_generic(self, fn: Fn, pname: str, tr: TypeRef, at: Type, binds: dict[str, int]) -> None:
        if tr.base != at.base or len(tr.dims) != len(at.dims) or (not tr.dims and tr.ptr != at.ptr) or (tr.dims and tr.ptr and not at.ptr):
            raise XLError(f"{fn.name}({pname}): expected {self._pattern_str(tr)}, got {at}")
        for k, dexpr in enumerate(tr.dims):
            d = at.dims[k]
            if isinstance(dexpr, Ident) and dexpr.name in fn.generics:
                if not isinstance(d, int):
                    raise XLError(f"{fn.name}({pname}): cannot bind generic shape {dexpr.name} to dynamic dimension {d}")
                g = dexpr.name
                if g in binds and binds[g] != d:
                    raise XLError(
                        f"{fn.name}: shape parameter {g} is {binds[g]} in one "
                        f"argument and {d} in {pname}; all arguments must agree"
                    )
                binds[g] = d
                continue
            used = collect_names(dexpr) & set(fn.generics)
            if used:
                raise XLError(
                    f"{fn.name}: generic dimension must be a bare shape "
                    f"parameter like {sorted(used)[0]}, not an expression"
                )
            if self.eval_const(dexpr) != d:
                raise XLError(f"{fn.name}({pname}): expected {self._pattern_str(tr)}, got {at}")

    def infer_generic_call(self, e: Call, env: dict[str, Type]) -> Type:
        fn = self.gfns[e.name]
        if len(e.args) != len(fn.params):
            raise XLError(f"{e.name}: expected {len(fn.params)} args, got {len(e.args)}")
        binds: dict[str, int] = {}
        arrays: list[tuple[str, Node]] = []
        for arg, p in zip(e.args, fn.params):
            at = self.infer(arg, env)
            self._bind_generic(fn, p.name, p.type_ref, at, binds)
            if p.type_ref.dims and at.is_array:
                arrays.append((p.name, arg))
        self._check_restrict_aliases(e.name, arrays)
        missing = [g for g in fn.generics if g not in binds]
        if missing:
            raise XLError(f"{e.name}: cannot infer shape parameter {missing[0]!r} from the arguments")
        setattr(e, "binds", dict(binds))
        _, ret = self._instantiate(fn, binds)
        return ret

    def _instance_sig(self, fn: Fn, binds: dict[str, int]) -> tuple[list[tuple[str, Type]], Type]:
        old = self.genv
        self.genv = dict(binds)
        try:
            params: list[tuple[str, Type]] = []
            seen: set[str] = set()
            for p in fn.params:
                if p.name in seen:
                    raise XLError(f"{fn.name}: duplicate parameter {p.name!r}")
                seen.add(p.name)
                pt = self.resolve(p.type_ref, allow_dynamic=False)
                if pt.base == "void":
                    raise XLError(f"{fn.name}: parameter {p.name!r} cannot be void")
                params.append((p.name, pt))
            ret = self.resolve(fn.ret, allow_dynamic=False) if fn.ret else Type("void")
        finally:
            self.genv = old
        return params, ret

    def _instantiate(
        self, fn: Fn, binds: dict[str, int], force: bool = False
    ) -> tuple[list[tuple[str, Type]], Type]:
        key = (fn.name, tuple(binds[g] for g in fn.generics))
        sig = self.inst_sig.get(key)
        if sig is None:
            sig = self._instance_sig(fn, binds)
            self.inst_sig[key] = sig
        self.instances.setdefault(key, sig)
        if key in self.instantiating:
            return sig
        if any(k[0] == fn.name for k in self.instantiating):
            raise XLError(
                f"{fn.name}: recursive generic instantiation is not supported "
                "(a generic function cannot call itself with a different shape)"
            )
        if not force and key in self.checked_instances:
            return sig
        self.instantiating.append(key)
        saved = (
            self.genv, self.current_ret, self.loop_depth,
            list(self.loop_vars), list(self._pre_loop_envs), dict(self.ptr_alias),
        )
        self.genv = dict(binds)
        self.current_ret = sig[1]
        self.loop_depth = 0
        self.loop_vars = []
        self._pre_loop_envs = []
        self.ptr_alias = {}
        try:
            self.check_block(fn.body, {n: t for n, t in sig[0]})
            if sig[1].base != "void" and not self.returns(fn.body):
                raise XLError(f"{fn.name}: missing return of {sig[1]}")
        finally:
            (
                self.genv, self.current_ret, self.loop_depth,
                self.loop_vars, self._pre_loop_envs, self.ptr_alias,
            ) = saved
            self.instantiating.pop()
        self.checked_instances.add(key)
        return sig

    def recheck_instance(self, fn: Fn, binds: dict[str, int]) -> tuple[list[tuple[str, Type]], Type]:
        return self._instantiate(fn, binds, force=True)

    def scalar(self, e: Node, env: dict[str, Type], what: str) -> Type:
        t = self.infer(e, env)
        if t.is_array or t.ptr or t.base in self.structs or is_str(t):
            raise XLError(f"{what}: expected a numeric scalar, got {t}")
        return t
