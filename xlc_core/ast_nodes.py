"""AST nodes, types, language tables, and diagnostics for XL v2.0."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Union

Dim = Union[int, str]

PUNCT = [
    "..", "->", "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/=", "%=",
    "<<=", ">>=", "&=", "|=", "^=", "<<", ">>",
    "(", ")", "{", "}", "[", "]", ",", ":", ";", "+", "-", "*", "/", "%",
    "=", "<", ">", "!", "?", "@", ".", "&", "|", "^", "~", '"',
]

KEYWORDS = {
    "fn", "let", "for", "in", "if", "else", "while", "return", "break",
    "continue", "const", "true", "false", "static_assert",
}

ATTRS = {
    "export", "inline", "align", "stream",
    "spear_fast", "parallel_det", "verify_freivalds", "persistent",
    "packed", "warp_reduce", "kulisch", "certified", "pure", "soa",
    "no_alloc", "no_io", "prop", "proof",
}
PACKED_FORMATS = {"raw", "xbt1", "tcq8", "b243", "int4", "fitq2", "exl3"}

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
STR_PURE_FNS = {"str_len", "str_eq", "str_cmp"}
STR_ALLOC_FNS = {"str_concat", "str_free"}
STR_FNS = STR_PURE_FNS | STR_ALLOC_FNS
HEAP_FNS = {"alloc", "free"}
ALLOC_FNS = HEAP_FNS | STR_ALLOC_FNS
IO_FNS = {"print", "newline"}
MUTATING_VIEW_FNS = {"view1d_set", "view2d_set"}
VIEW_READ_FNS = {"view1d_get", "view2d_get"}
FREIVALDS_FNS = {
    "freivalds_matmul_m61", "freivalds_matvec_m61",
    "freivalds_bf16_matvec_m61", "freivalds_conv1d_m61", "freivalds_dist2_m61",
}
PACKED_FNS = {
    "b243_pack5", "b243_unpack", "int4_pack2", "int4_lo", "int4_hi",
    "bf16_to_f32", "f32_to_bf16", "dp4a_s8", "dp4a_u8s8", "fitq2_hash_u32",
}
VIEW_FNS = {
    "view1d_make", "view1d_slice", "view1d_get", "view1d_set",
    "view2d_make", "view2d_transpose", "view2d_subview", "view2d_get", "view2d_set",
}
WARP_FNS = {"warp_reduce_sum_f32", "warp_reduce_max_f32", "warp_reduce_sum_f64"}
JEWELS_FNS = {
    "add_m61", "sub_m61", "mul_m61",
    "freivalds_matmul_m61", "freivalds_matvec_m61",
    "freivalds_bf16_matvec_m61", "freivalds_conv1d_m61", "freivalds_dist2_m61",
    "kulisch92_dot_f64", "kulisch32_dot_f32",
    "welford_mean_f32", "welford_var_f32",
    "valuation_rbf_ucut", "valuation_rbf_keep_f32",
    "hist_logsumexp_u8",
    "up_signsafe", "down_signsafe", "box_dot_ub", "box_abs_lb",
}

RESERVED_FNS = (
    MATH1 | MATH2 | MATH3 | SPEAR1 | SPEAR2 | FAST1 | FAST2 | STR_FNS | HEAP_FNS
    | PACKED_FNS | VIEW_FNS | WARP_FNS | JEWELS_FNS
    | {
        "min", "max", "select", "bits_f32", "from_bits_f32", "lcg_next", "popcount",
        "ternlog_u32", "cert_eval", "print", "newline",
    }
)

ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"'}

_INT_RANK = {
    "i8": (8, True), "u8": (8, False),
    "i16": (16, True), "u16": (16, False),
    "i32": (32, True), "u32": (32, False),
    "i64": (64, True), "u64": (64, False),
    "usize": (64, False),
}


@dataclass
class Tok:
    kind: str          # id | num | str | punct | eof
    val: str
    line: int
    col: int


class XLError(Exception):
    def __init__(
        self,
        msg: str,
        line: Optional[int] = None,
        col: Optional[int] = None,
        file: Optional[str] = None,
    ):
        super().__init__(msg)
        self.msg = msg
        self.line = line
        self.col = col
        self.file = file


@dataclass
class TypeRef:
    base: str
    dims: list[Any] = field(default_factory=list)
    ptr: bool = False


@dataclass
class Type:
    base: str
    dims: tuple[Dim, ...] = ()
    ptr: bool = False

    @property
    def is_array(self) -> bool:
        return bool(self.dims)

    @property
    def is_static_shape(self) -> bool:
        return all(isinstance(d, int) for d in self.dims)

    @property
    def is_dynamic(self) -> bool:
        return any(isinstance(d, str) for d in self.dims)

    @property
    def flat(self) -> int:
        p = 1
        for d in self.dims:
            if not isinstance(d, int):
                raise ValueError(f"dynamic array type {self} has no static flat length")
            p *= d
        return p

    def flat_c_expr(self) -> str:
        if not self.dims:
            return "1"
        if self.is_static_shape:
            return str(self.flat)
        return " * ".join(
            str(d) if isinstance(d, int) else f"(size_t)({d})"
            for d in self.dims
        )

    def __str__(self) -> str:
        return ("&" if self.ptr else "") + self.base + "".join(f"[{d}]" for d in self.dims)


class Node:
    ty: Optional[Type] = None
    line: int = 0
    col: int = 0
    file: Optional[str] = None


@dataclass
class Num(Node):
    raw: str


@dataclass
class BoolLit(Node):
    value: bool


@dataclass
class StrLit(Node):
    value: str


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
    base: Node
    lo: Node
    hi: Node
    lo_v: Optional[int] = None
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
    name: str


@dataclass
class StaticAssert(Node):
    cond: Node
    msg: str = ""
    line: int = 0
    col: int = 0


@dataclass
class ConstDecl:
    name: str
    type_ref: TypeRef
    expr: Node
    name_line: int = 0
    name_col: int = 0


@dataclass
class StructDecl:
    name: str
    fields: list[tuple[str, TypeRef]]
    attrs: dict[str, Any] = field(default_factory=dict)
    align: int = 0
    packed: bool = False
    pack_fmt: str = ""
    soa: bool = False
    soa_align: int = 0
    soa_rows: int = 0
    name_line: int = 0
    name_col: int = 0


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
    generics: list[str] = field(default_factory=list)
    name_line: int = 0
    name_col: int = 0


@dataclass
class Program:
    decls: list[Any]


# ---- Type predicates & helpers -------------------------------------------

def is_str(t: Type) -> bool:
    return not t.ptr and not t.dims and t.base == "str"


def is_heap_ptr(t: Type) -> bool:
    return t.ptr and t.base == "u8" and not t.dims


def is_float(t: Type) -> bool:
    return not t.ptr and t.base in ("f32", "f64")


def is_int(t: Type) -> bool:
    return not t.ptr and t.base in _INT_RANK


def is_num(t: Type) -> bool:
    return is_float(t) or is_int(t)


def is_signed_int(t: Type) -> bool:
    return not t.ptr and t.base in _INT_RANK and _INT_RANK[t.base][1]


def promote_numeric(a: Type, b: Type) -> Type:
    """Common arithmetic/ternary numeric type matching C99 usual arithmetic conversions."""
    if is_float(a) or is_float(b):
        return Type("f64") if ("f64" in (a.base, b.base)) else Type("f32")
    if a.base == b.base:
        return Type(a.base)
    wa, sa = _INT_RANK[a.base]
    wb, sb = _INT_RANK[b.base]
    if wa > wb:
        return Type(a.base)
    if wb > wa:
        return Type(b.base)
    # Equal bit width: prefer usize only if both are 64-bit unsigned with usize, else unsigned beats signed.
    if sa != sb:
        return Type(b.base if sa else a.base)
    if "usize" in (a.base, b.base):
        return Type("usize")
    return Type(a.base)


def num_is_float(raw: str) -> bool:
    r = raw.lower()
    if r.startswith(("0x", "0b", "0o")):
        return False
    return "." in r or "e" in r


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


def cval(v: Any, ty: Optional[Type] = None) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        if v == -0x8000000000000000:
            return "(-9223372036854775807LL - 1LL)"
        if ty is not None and not ty.ptr and not ty.is_array:
            if ty.base == "u64":
                return f"{v}ULL"
            if ty.base == "i64":
                return f"{v}LL"
            if ty.base == "usize" and v > 0x7FFFFFFF:
                return f"{v}ULL"
            if ty.base == "u32" and v >= 0x80000000:
                return f"{v}U"
        if v > 0x7FFFFFFFFFFFFFFF:
            return f"{v}ULL"
        if v > 0x7FFFFFFF or v < -0x80000000:
            return f"{v}LL"
    return repr(v)


def lvalue_key(e: Node) -> Any:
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
        return ("slice", k, e.lo_v, e.hi_v)
    return None


def slice_span(e: Node, prov: dict[str, Any]) -> Any:
    if isinstance(e, Ident) and e.ty is not None and e.ty.is_array:
        p = prov.get(e.name)
        if p is not None:
            return p
        if isinstance(e.ty.dims[0], int):
            return (e.name, 0, e.ty.dims[0])
        return None
    if isinstance(e, Slice):
        s = slice_span(e.base, prov)
        if s is None or e.lo_v is None or e.hi_v is None:
            return None
        return (s[0], s[1] + e.lo_v, s[1] + e.hi_v)
    return None


def subst_ident(node: Any, old: str, new: str) -> Any:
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
            if k in ("ty", "line", "col", "file") or k.startswith("_"):
                continue
            kwargs[k] = subst_ident(v, old, new)
        out = cls(**kwargs)
        out.ty = node.ty
        out.line, out.col, out.file = node.line, node.col, node.file
        for k, v in vars(node).items():
            if k.startswith("_"):
                setattr(out, k, v)
        return out
    if isinstance(node, list):
        return [subst_ident(x, old, new) for x in node]
    if isinstance(node, tuple):
        return tuple(subst_ident(x, old, new) for x in node)
    return node


def collect_names(node: Any) -> set[str]:
    """Every string in the AST (identifiers, operators, attribute keys)."""
    out: set[str] = set()

    def walk(n: Any) -> None:
        if isinstance(n, Node):
            for k, v in vars(n).items():
                if not k.startswith("_"):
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


def walk_stmts(b: Block):
    for s in b.stmts:
        yield s
        if isinstance(s, (For, While)):
            yield from walk_stmts(s.body)
        elif isinstance(s, If):
            yield from walk_stmts(s.then)
            if s.otherwise is not None:
                ob = s.otherwise if isinstance(s.otherwise, Block) else Block([s.otherwise])
                yield from walk_stmts(ob)
