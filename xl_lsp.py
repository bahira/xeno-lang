#!/usr/bin/env python3
"""xl_lsp v3 - Language Server Protocol server for XL v2.0.

Editor-agnostic JSON-RPC over stdio:
  initialize / initialized / shutdown / exit
  textDocument/didOpen, didChange (full sync), didSave, didClose
  textDocument/hover
  textDocument/completion (triggers: '@', '.' with struct/view field + in-scope local completion)
  textDocument/definition (top-level, params, locals, loop vars, struct fields)
  textDocument/documentSymbol
  textDocument/references (scope-aware, multi-file + unsaved buffer overlay)
  textDocument/prepareRename, textDocument/rename
  textDocument/signatureHelp (triggers: '(', ',')
  textDocument/formatting (indentation normalization, preserves comments/strings)
  textDocument/codeAction (quick-fixes for @pure/@no_alloc/@no_io & unknown attrs)
  textDocument/semanticTokens/full (UTF-16 delta-encoded 5-tuples)
  textDocument/inlayHint (inferred `let` types & >=2-arg call param hints)
  textDocument/foldingRange (`{...}` blocks, `/*...*/` comments, contiguous `import` runs)
  textDocument/documentHighlight (scope-aware read/write highlights, UTF-16 safe)
  textDocument/selectionRange (cursor/word -> line -> enclosing `{...}` blocks -> document)
  textDocument/codeLens (XL: Run / XL: Bench on `@export`, XL: Check Properties on `@prop`)
  textDocument/typeDefinition (variable/param/field types -> struct definition)
  textDocument/documentLink (`import`, `@certified("...")`, `@proof("...")` -> `file://` URIs)
  textDocument/prepareCallHierarchy, callHierarchy/incomingCalls, callHierarchy/outgoingCalls
  workspace/symbol (open docs + bounded <=256 `.xl` workspace walk)
  -> textDocument/publishDiagnostics (multi-error via Parser.parse_all() + Checker.check_all(),
     stdlib lib/ import resolution, unsaved buffer overlay, UTF-16 positions,
     proper RFC 8089 URI decoding)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import xlc  # noqa: E402

try:
    from xlc_core.fmt import format_document as _core_format_document
except Exception:  # pragma: no cover - graceful fallback when xlc_core.fmt unavailable
    _core_format_document = None

SUPPORTED_POS_KEYS = {"line", "character"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MiB safety cap

_SEMANTIC_TOKEN_TYPES = [
    "namespace",
    "type",
    "struct",
    "parameter",
    "variable",
    "function",
    "keyword",
    "comment",
    "string",
    "number",
    "operator",
    "decorator",
    "property",
]
_SEMANTIC_TOKEN_MODIFIERS = [
    "declaration",
    "readonly",
    "defaultLibrary",
]
_ST_TYPE_IDX = {name: idx for idx, name in enumerate(_SEMANTIC_TOKEN_TYPES)}
_ST_MOD_DECL = 1 << 0
_ST_MOD_READONLY = 1 << 1
_ST_MOD_DEFAULT_LIB = 1 << 2

_SEMANTIC_KEYWORDS = set(xlc.KEYWORDS) | {"struct", "import", "extern"}
_SEMANTIC_TYPES = set(xlc.BASE_TYPES) | {"view1d", "view2d"}
_SEMANTIC_OPERATORS = {
    "..", "->", "==", "!=", "<=", ">=", "&&", "||",
    "+=", "-=", "*=", "/=", "%=", "<<=", ">>=", "&=", "|=", "^=",
    "<<", ">>", "+", "-", "*", "/", "%", "=", "<", ">", "!", "?", "&", "|", "^", "~",
}

_WS_SKIP_DIRS = frozenset({".git", "build", "dist", "node_modules", "__pycache__"})
_WS_MAX_FILES = 256
_WS_MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB per-file safety guard

_RESERVED_NON_RENAME = (
    set(xlc.KEYWORDS)
    | set(xlc.BASE_TYPES)
    | set(xlc.RESERVED_FNS)
    | {"struct", "import", "extern", "view1d", "view2d"}
)
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_ATTR_DOCS = {
    "export": "Export function as C/WASM/CUDA/WGSL entry point (`xl_<name>`).",
    "inline": "Hint compiler to inline helper function.",
    "align": "Align struct memory layout (`@align(64)`).",
    "stream": "Emit streaming non-temporal store hints for write-only loops (with runtime alignment guard).",
    "spear_fast": "Prefer pure-ALU SPEAR fast-slot activations.",
    "parallel_det": "Deterministic sharded parallel reduction (`@parallel_det(shards)`).",
    "verify_freivalds": "Emit Freivalds O(n^2) matmul verification (f32 or exact F_{2^61-1} for i64/u64).",
    "persistent": "Persistent Mode deadline budget (`@persistent(deadline_s)`).",
    "packed": "Zero-padding struct / packed codec format (`raw|xbt1|tcq8|b243|int4|fitq2|exl3`).",
    "warp_reduce": "Warp-shuffle tree reduction width (`@warp_reduce(16|32)`).",
    "kulisch": "Exact compensated Kulisch TwoSum/TwoProd accumulation; `@kulisch(\"exact\")` lowers f64/f32 dot loops to superaccumulators.",
    "certified": "Bind SHA-256 / Ed25519 verified `kernel-forge` Bernstein certificate (`@certified(\"name\")`).",
    "pure": "Enforce zero-I/O, zero-heap-alloc purity transitively.",
    "no_alloc": "Enforce zero heap/string allocations and no extern calls transitively.",
    "no_io": "Enforce zero I/O (`print`/`newline`) and no extern calls transitively.",
    "prop": "Mark a scalar predicate (`-> bool|i32`) for `xlc --check-props` testing & shrinking.",
    "proof": "Link a Lean 4 theorem/proof artifact (`@proof(\"file.lean#theorem\")`) to a declaration.",
    "soa": "Structure-of-Arrays aligned column layout (`@soa(64)`).",
}

# Complete documentation covering 100% of xlc.RESERVED_FNS (119 builtins).
# Entry format: "name(arg: type, ...) -> ret — description" (parsed by signatureHelp).
_BUILTIN_DOCS: dict[str, str] = {
    # MATH1 (26)
    "abs": "abs(x: T) -> T — absolute value of a numeric scalar.",
    "acos": "acos(x: T) -> T — arc cosine (radians) for floating-point scalar.",
    "asin": "asin(x: T) -> T — arc sine (radians) for floating-point scalar.",
    "atan": "atan(x: T) -> T — arc tangent (radians).",
    "ceil": "ceil(x: T) -> T — round upward to the nearest integer value.",
    "cos": "cos(x: T) -> T — cosine (radians).",
    "cosh": "cosh(x: T) -> T — hyperbolic cosine.",
    "erf": "erf(x: T) -> T — Gauss error function.",
    "erfc": "erfc(x: T) -> T — complementary Gauss error function (1 - erf(x)).",
    "exp": "exp(x: T) -> T — natural exponential e^x.",
    "exp2": "exp2(x: T) -> T — base-2 exponential 2^x.",
    "expm1": "expm1(x: T) -> T — accurate e^x - 1 near zero.",
    "fabs": "fabs(x: T) -> T — floating-point absolute value.",
    "floor": "floor(x: T) -> T — round downward to the nearest integer value.",
    "log": "log(x: T) -> T — natural logarithm ln(x).",
    "log1p": "log1p(x: T) -> T — accurate ln(1 + x) near zero.",
    "log2": "log2(x: T) -> T — base-2 logarithm.",
    "round": "round(x: T) -> T — round to nearest integer value.",
    "rsqrt": "rsqrt(x: T) -> T — reciprocal square root 1 / sqrt(x).",
    "sigmoid": "sigmoid(x: T) -> T — logistic sigmoid 1 / (1 + exp(-x)).",
    "sin": "sin(x: T) -> T — sine (radians).",
    "sinh": "sinh(x: T) -> T — hyperbolic sine.",
    "sqrt": "sqrt(x: T) -> T — square root.",
    "tan": "tan(x: T) -> T — tangent (radians).",
    "tanh": "tanh(x: T) -> T — hyperbolic tangent.",
    "trunc": "trunc(x: T) -> T — truncate fractional part toward zero.",
    # MATH2 (5)
    "atan2": "atan2(y: T, x: T) -> T — two-argument arc tangent (radians).",
    "copysign": "copysign(x: T, y: T) -> T — magnitude of x with the sign of y.",
    "fmax": "fmax(a: T, b: T) -> T — floating-point maximum.",
    "fmin": "fmin(a: T, b: T) -> T — floating-point minimum.",
    "pow": "pow(x: T, y: T) -> T — raise x to the power y.",
    # MATH3 (2)
    "clamp": "clamp(x: T, lo: T, hi: T) -> T — clamp x to the closed interval [lo, hi].",
    "fma": "fma(a: T, b: T, c: T) -> T — fused multiply-add (a * b + c).",
    # SPEAR1 (7)
    "huber": "huber(x: T) -> T — smooth Huber loss activation.",
    "lorentz": "lorentz(x: T) -> T — Lorentzian activation 1 / (1 + x^2).",
    "mish": "mish(x: T) -> T — Mish activation x * tanh(softplus(x)).",
    "normcdf": "normcdf(x: T) -> T — standard normal CDF 0.5 * (1 + erf(x / sqrt(2))).",
    "smootherstep": "smootherstep(x: T) -> T — C2 quintic smootherstep on [0, 1].",
    "smoothstep": "smoothstep(x: T) -> T — C1 cubic smoothstep on [0, 1].",
    "softplus": "softplus(x: T) -> T — softplus activation ln(1 + exp(x)).",
    # SPEAR2 (1)
    "swiglu": "swiglu(x: T, g: T) -> T — SwiGLU gated activation x * silu(g).",
    # FAST1 (17, f32-only)
    "erf_fast": "erf_fast(x: f32) -> f32 — fast f32-only error function approximation.",
    "exp_fast": "exp_fast(x: f32) -> f32 — fast f32-only exponential approximation.",
    "gelu_fast": "gelu_fast(x: f32) -> f32 — fast f32-only GELU approximation.",
    "log_fast": "log_fast(x: f32) -> f32 — fast f32-only natural logarithm approximation.",
    "mish_fast": "mish_fast(x: f32) -> f32 — fast f32-only Mish approximation.",
    "normcdf_fast": "normcdf_fast(x: f32) -> f32 — fast f32-only normal CDF approximation.",
    "sigmoid_fast": "sigmoid_fast(x: f32) -> f32 — fast f32-only logistic sigmoid approximation.",
    "silu_fast": "silu_fast(x: f32) -> f32 — fast f32-only SiLU approximation x * sigmoid(x).",
    "softplus_fast": "softplus_fast(x: f32) -> f32 — fast f32-only softplus approximation.",
    "spear_fast_gelu": "spear_fast_gelu(x: f32) -> f32 — pure-ALU SPEAR fast-slot GELU (f32-only).",
    "spear_fast_mish": "spear_fast_mish(x: f32) -> f32 — pure-ALU SPEAR fast-slot Mish (f32-only).",
    "spear_fast_normcdf": "spear_fast_normcdf(x: f32) -> f32 — pure-ALU SPEAR fast-slot normal CDF (f32-only).",
    "spear_fast_sigmoid": "spear_fast_sigmoid(x: f32) -> f32 — pure-ALU SPEAR fast-slot sigmoid (f32-only).",
    "spear_fast_silu": "spear_fast_silu(x: f32) -> f32 — pure-ALU SPEAR fast-slot SiLU (f32-only).",
    "spear_fast_softplus": "spear_fast_softplus(x: f32) -> f32 — pure-ALU SPEAR fast-slot softplus (f32-only).",
    "spear_fast_tanh": "spear_fast_tanh(x: f32) -> f32 — pure-ALU SPEAR fast-slot tanh (f32-only).",
    "tanh_fast": "tanh_fast(x: f32) -> f32 — fast f32-only hyperbolic tangent approximation.",
    # FAST2 (2, f32-only)
    "spear_fast_swiglu": "spear_fast_swiglu(x: f32, g: f32) -> f32 — pure-ALU SPEAR fast-slot SwiGLU (f32-only).",
    "swiglu_fast": "swiglu_fast(x: f32, g: f32) -> f32 — fast f32-only SwiGLU gated activation.",
    # STR_FNS (5)
    "str_cmp": "str_cmp(a: str, b: str) -> i32 — lexicographical comparison of two strings (<0, 0, >0).",
    "str_concat": "str_concat(a: str, b: str) -> str — allocate and return concatenated string.",
    "str_eq": "str_eq(a: str, b: str) -> bool — byte-exact string equality.",
    "str_free": "str_free(s: str) -> void — release heap-allocated string buffer (flow-checked).",
    "str_len": "str_len(s: str) -> usize — byte length of string.",
    # HEAP_FNS (2)
    "alloc": "alloc(count: int) -> &u8 — allocate `count` bytes on the heap (flow-checked).",
    "free": "free(ptr: &u8) -> void — release heap pointer returned by `alloc` (flow-checked).",
    # PACKED_FNS (10)
    "b243_pack5": "b243_pack5(t0: int, t1: int, t2: int, t3: int, t4: int) -> u8 — pack 5 balanced trits into 1 byte.",
    "b243_unpack": "b243_unpack(byte: u8, idx: u32) -> i32 — unpack trit index 0..4.",
    "bf16_to_f32": "bf16_to_f32(bits: u16) -> f32 — widen BF16 bit pattern to IEEE-754 f32.",
    "dp4a_s8": "dp4a_s8(a: u32, b: u32, acc: i32) -> i32 — 4-lane packed signed int8 dot accumulate.",
    "dp4a_u8s8": "dp4a_u8s8(a: u32, b: u32, acc: i32) -> i32 — 4-lane packed u8*s8 dot accumulate (FITQ 2.0).",
    "f32_to_bf16": "f32_to_bf16(x: f32) -> u16 — round IEEE-754 f32 to BF16 bit pattern.",
    "fitq2_hash_u32": "fitq2_hash_u32(st: u32, lane: u32) -> u32 — FITQ 2.0 frozen multiplicative hash step.",
    "int4_hi": "int4_hi(byte: u8) -> i32 — unpack high signed 4-bit nibble from byte.",
    "int4_lo": "int4_lo(byte: u8) -> i32 — unpack low signed 4-bit nibble from byte.",
    "int4_pack2": "int4_pack2(lo: int, hi: int) -> u8 — pack two 4-bit integers into 1 byte.",
    # VIEW_FNS (9)
    "view1d_get": "view1d_get(v: view1d<T>, i: usize) -> T — read element at logical index i.",
    "view1d_make": "view1d_make(arr: &T, len: usize, stride: i64) -> view1d<T> — construct 1D strided view.",
    "view1d_set": "view1d_set(v: view1d<T>, i: usize, val: T) -> void — write element at logical index i.",
    "view1d_slice": "view1d_slice(v: view1d<T>, start: usize, len: usize, step: i64, out: &view1d<T>) -> i32 — zero-copy 1D slice.",
    "view2d_get": "view2d_get(v: view2d<T>, r: usize, c: usize) -> T — read element at (r, c).",
    "view2d_make": "view2d_make(arr: &T, rows: usize, cols: usize, row_stride: i64, col_stride: i64) -> view2d<T> — construct 2D strided view.",
    "view2d_set": "view2d_set(v: view2d<T>, r: usize, c: usize, val: T) -> void — write element at (r, c).",
    "view2d_subview": "view2d_subview(v: view2d<T>, r0: usize, c0: usize, rows: usize, cols: usize, out: &view2d<T>) -> i32 — zero-copy 2D subview.",
    "view2d_transpose": "view2d_transpose(v: view2d<T>) -> view2d<T> — zero-copy transpose.",
    # WARP_FNS (3)
    "warp_reduce_max_f32": "warp_reduce_max_f32(x: f32) -> f32 — warp-level maximum reduction across lanes.",
    "warp_reduce_sum_f32": "warp_reduce_sum_f32(x: f32) -> f32 — warp-level sum reduction across lanes (f32).",
    "warp_reduce_sum_f64": "warp_reduce_sum_f64(x: f64) -> f64 — warp-level sum reduction across lanes (f64).",
    # Algebraic Jewels (19)
    "add_m61": "add_m61(a: u64, b: u64) -> u64 — addition mod 2^61 - 1.",
    "box_abs_lb": "box_abs_lb(q: f32[], L: f32[], U: f32[], dim: usize) -> f64 — sound lower bound on |<q, x>| for x in [L, U].",
    "box_dot_ub": "box_dot_ub(q: f32[], L: f32[], U: f32[], dim: usize) -> f64 — sound upper bound on <q, x> for x in [L, U].",
    "down_signsafe": "down_signsafe(x: f64, eta_rel: f64, delta_abs: f64) -> f64 — sign-safe lower rounding bound.",
    "freivalds_bf16_matvec_m61": "freivalds_bf16_matvec_m61(W_bf16, x_bf16, y_m61, rows, cols, seed) -> i32 — exact dyadic BF16 matvec check over F_{2^61-1}.",
    "freivalds_conv1d_m61": "freivalds_conv1d_m61(x, nx, w, nw, y, seed) -> i32 — exact O(nx+nw) valid 1D conv check over F_{2^61-1}.",
    "freivalds_dist2_m61": "freivalds_dist2_m61(Q, K, D, nq, nk, dim, seed) -> i32 — exact O((nq+nk)d+nq*nk) squared L2 distance check over F_{2^61-1}.",
    "freivalds_matmul_m61": "freivalds_matmul_m61(C, A, B, m, k, n, seed) -> i32 — exact O(n^2) matmul check over F_{2^61-1}.",
    "freivalds_matvec_m61": "freivalds_matvec_m61(y, A, x, m, n, seed) -> i32 — exact O(mn) matvec check over F_{2^61-1}.",
    "hist_logsumexp_u8": "hist_logsumexp_u8(codes: u8[], n: usize, lut256: f32[], beta: f64) -> f64 — 256-bin histogram thermodynamic Log-Sum-Exp.",
    "kulisch32_dot_f32": "kulisch32_dot_f32(a: f32[], b: f32[], n: usize) -> f32 — exact 16x48-bit superaccumulator dot (0 ULP, 0 malloc).",
    "kulisch92_dot_f64": "kulisch92_dot_f64(a: f64[], b: f64[], n: usize) -> f64 — exact 92x48-bit superaccumulator dot (0 ULP, 0 malloc).",
    "mul_m61": "mul_m61(a: u64, b: u64) -> u64 — multiplication mod 2^61 - 1 (branchless/portable).",
    "sub_m61": "sub_m61(a: u64, b: u64) -> u64 — subtraction mod 2^61 - 1.",
    "up_signsafe": "up_signsafe(x: f64, eta_rel: f64, delta_abs: f64) -> f64 — sign-safe upper rounding bound.",
    "valuation_rbf_keep_f32": "valuation_rbf_keep_f32(x: f32, u_cut: u32) -> i32 — 0-mul integer bit-pattern RBF prefilter.",
    "valuation_rbf_ucut": "valuation_rbf_ucut(tau: f32) -> u32 — IEEE-754 order-preserving cutoff for exp(-x^2) >= tau (0 false negatives).",
    "welford_mean_f32": "welford_mean_f32(x: f32[], n: usize) -> f64 — exact 16-limb mean (zero malloc).",
    "welford_var_f32": "welford_var_f32(x: f32[], n: usize) -> f64 — exact centered population variance via 92-limb accumulator (zero malloc).",
    # Misc (11)
    "bits_f32": "bits_f32(x: f32) -> u32 — reinterpret IEEE-754 f32 bits as u32.",
    "cert_eval": "cert_eval(name: str, x: f32|f64) -> f32|f64 — evaluate domain-clamped verified Bernstein Horner polynomial.",
    "from_bits_f32": "from_bits_f32(bits: u32) -> f32 — reinterpret u32 bit pattern as IEEE-754 f32.",
    "lcg_next": "lcg_next(state: u32) -> u32 — advance 32-bit linear congruential PRNG state.",
    "max": "max(a: T, b: T) -> T — maximum of two scalar values.",
    "min": "min(a: T, b: T) -> T — minimum of two scalar values.",
    "newline": "newline() -> void — write a newline to stdout.",
    "popcount": "popcount(x: int) -> i32 — count set bits in integer scalar.",
    "print": "print(x: str|scalar) -> void — print string or scalar value to stdout.",
    "select": "select(cond: bool|scalar, a: T, b: T) -> T — branchless select (cond ? a : b).",
    "ternlog_u32": "ternlog_u32(a: u32, b: u32, c: u32, imm8: u32) -> u32 — 3-input boolean truth table (vpternlogd/lop3).",
}

_VIEW_FIELDS: dict[str, list[tuple[str, str]]] = {
    "view1d": [("data", "&T"), ("len", "usize"), ("stride", "i64")],
    "view1d_f32": [("data", "&f32"), ("len", "usize"), ("stride", "i64")],
    "view1d_f64": [("data", "&f64"), ("len", "usize"), ("stride", "i64")],
    "view2d": [
        ("data", "&T"), ("rows", "usize"), ("cols", "usize"),
        ("row_stride", "i64"), ("col_stride", "i64"),
    ],
    "view2d_f32": [
        ("data", "&f32"), ("rows", "usize"), ("cols", "usize"),
        ("row_stride", "i64"), ("col_stride", "i64"),
    ],
    "view2d_f64": [
        ("data", "&f64"), ("rows", "usize"), ("cols", "usize"),
        ("row_stride", "i64"), ("col_stride", "i64"),
    ],
}

_ALL_BUILTINS = sorted(xlc.RESERVED_FNS)


class _LspError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class _SymDef:
    key: tuple[Any, ...]
    name: str
    kind: int
    detail: str
    uri: str
    file_norm: str
    line: int  # 0-based
    col: int   # 0-based Unicode codepoint col
    local: bool
    var_type: str | None = None
    renamable: bool = True
    role: str = ""  # fn | struct | const | field | param | local | for


@dataclass
class _SymRef:
    key: tuple[Any, ...]
    uri: str
    file_norm: str
    line: int  # 0-based
    col: int   # 0-based Unicode codepoint col
    length: int
    is_decl: bool = False
    is_write: bool = False


@dataclass
class _DocIndex:
    root_uri: str
    root_norm: str
    prog: xlc.Program | None = None
    ck: xlc.Checker | None = None
    # flat map for completion/hover backward compatibility (local overrides imported)
    top: dict[str, dict[str, Any]] = field(default_factory=dict)
    # ordered list of all top-level decls in current file (no collision overwrite)
    local_top_list: list[_SymDef] = field(default_factory=list)
    # top-level maps by name (first local wins, else first imported)
    top_defs: dict[str, _SymDef] = field(default_factory=dict)
    top_fn_defs: dict[str, _SymDef] = field(default_factory=dict)
    top_struct_defs: dict[str, _SymDef] = field(default_factory=dict)
    struct_fields: dict[str, dict[str, _SymDef]] = field(default_factory=dict)
    defs_by_key: dict[tuple[Any, ...], _SymDef] = field(default_factory=dict)
    # per-file (file_norm, line, cp_col) -> _SymRef for exact cursor lookup
    ref_at: dict[tuple[str, int, int], _SymRef] = field(default_factory=dict)
    # key -> list[_SymRef] across all indexed files
    refs_by_key: dict[tuple[Any, ...], list[_SymRef]] = field(default_factory=dict)
    # file_norm -> list[str] source lines
    file_lines: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class _CacheEntry:
    version: int | None
    text_hash: str
    deps_digest: str
    index: _DocIndex
    prog: xlc.Program | None
    ck: xlc.Checker | None


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def _split_lines(text: str) -> list[str]:
    if not text:
        return [""]
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def cp_to_utf16(line_text: str, cp_col: int) -> int:
    """Convert a 0-based Unicode codepoint column to a UTF-16 code-unit offset."""
    clamped = max(0, min(cp_col, len(line_text)))
    return len(line_text[:clamped].encode("utf-16-le")) // 2


def utf16_to_cp(line_text: str, u16_col: int) -> int:
    """Convert a 0-based UTF-16 code-unit offset to a Unicode codepoint column."""
    if u16_col <= 0:
        return 0
    units = 0
    for idx, ch in enumerate(line_text):
        width = 2 if ord(ch) > 0xFFFF else 1
        if units + width > u16_col:
            return idx
        units += width
    return len(line_text)


def _u16_range(lines: list[str], line: int, start_cp: int, end_cp: int) -> dict[str, Any]:
    ln = max(0, line)
    lt = lines[ln] if 0 <= ln < len(lines) else ""
    s = cp_to_utf16(lt, start_cp)
    e = cp_to_utf16(lt, end_cp)
    if e < s:
        e = s
    return {
        "start": {"line": ln, "character": s},
        "end": {"line": ln, "character": e},
    }


def read_message() -> dict | None:
    while True:
        headers: dict[bytes, bytes] = {}
        saw_header = False
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            line = line.strip()
            if not line:
                break
            saw_header = True
            if b":" in line:
                k, v = line.split(b":", 1)
                headers[k.strip().lower()] = v.strip()
        if not saw_header:
            return None
        raw_len = headers.get(b"content-length")
        if raw_len is None:
            send({"jsonrpc": "2.0", "id": None,
                  "error": {"code": -32600, "message": "missing Content-Length header"}})
            return None
        try:
            n = int(raw_len)
        except ValueError:
            send({"jsonrpc": "2.0", "id": None,
                  "error": {"code": -32700, "message": "invalid Content-Length header"}})
            return None
        if n <= 0 or n > MAX_CONTENT_LENGTH:
            send({"jsonrpc": "2.0", "id": None,
                  "error": {"code": -32600, "message": f"Content-Length out of range (1..{MAX_CONTENT_LENGTH})"}})
            return None
        body = sys.stdin.buffer.read(n)
        if len(body) != n:
            return None
        try:
            msg = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as ex:
            send({"jsonrpc": "2.0", "id": None,
                  "error": {"code": -32700, "message": f"parse error: {ex}"}})
            continue
        if not isinstance(msg, dict):
            send({"jsonrpc": "2.0", "id": None,
                  "error": {"code": -32600, "message": "expected JSON object"}})
            continue
        return msg


def send(msg: dict) -> None:
    body = json.dumps(msg).encode("utf-8")
    sys.stdout.buffer.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
    sys.stdout.buffer.flush()


def uri_to_path(uri: str) -> str:
    if uri.startswith("file://"):
        parsed = urlparse(uri)
        p = unquote(parsed.path)
        if os.name == "nt" and len(p) >= 3 and p[0] == "/" and p[2] == ":":
            p = p[1:]
        return p
    return unquote(uri)


def path_to_uri(path: str) -> str:
    return Path(os.path.abspath(path)).as_uri()


def span_of(line_text: str, col: int) -> tuple[int, int]:
    """Codepoint span of the token starting at 1-based `col` (0-based result)."""
    start = max(0, col - 1)
    m = re.match(r"[A-Za-z0-9_\.]+", line_text[start:])
    end = start + (len(m.group(0)) if m else 1)
    return start, end


def word_at(text: str, line: int, character: int, *, is_utf16: bool = True) -> tuple[str, bool]:
    """Return (identifier_or_attr_at_cursor, is_attr)."""
    lines = _split_lines(text)
    if line < 0 or line >= len(lines):
        return "", False
    ln = lines[line]
    pos = utf16_to_cp(ln, character) if is_utf16 else max(0, min(character, len(ln)))
    left = pos
    while left > 0 and (ln[left - 1].isalnum() or ln[left - 1] == "_"):
        left -= 1
    right = pos
    while right < len(ln) and (ln[right].isalnum() or ln[right] == "_"):
        right += 1
    word = ln[left:right]
    is_attr = left > 0 and ln[left - 1] == "@"
    return word, is_attr


def _build_overlay(docs: dict[str, str] | None) -> dict[str, tuple[str, str]]:
    """Map normalized path -> (uri, text) for unsaved open buffers."""
    overlay: dict[str, tuple[str, str]] = {}
    if not docs:
        return overlay
    for u, t in docs.items():
        if u:
            overlay[_norm_path(uri_to_path(u))] = (u, t)
    return overlay


def _parse_with_recovery(
    text: str,
    file_path: str | None,
) -> tuple[xlc.Program, list[xlc.XLError]]:
    """Parse `text` using `Parser.parse_all()` when available, else recover top-level decls."""
    toks = xlc.lex(text)
    parser = xlc.Parser(toks, file=file_path)
    parse_all = getattr(parser, "parse_all", None)
    if callable(parse_all):
        prog, errs = parse_all()
        out_errs = list(errs)
        for ex in out_errs:
            if ex.file is None:
                ex.file = file_path
        return prog, out_errs
    # Graceful fallback if Parser.parse_all() is unavailable
    decls: list[Any] = []
    errs: list[xlc.XLError] = []
    n = len(toks)
    starters = {"fn", "struct", "const", "extern", "import"}
    while parser.i < n and parser.peek().kind != "eof":
        start_i = parser.i
        try:
            if parser.at("@"):
                attrs = parser.parse_attrs()
                if parser.at("struct"):
                    decls.append(parser.parse_struct(attrs))
                else:
                    decls.append(parser.parse_fn(attrs))
            elif parser.at("import"):
                decls.append(parser.parse_import())
            elif parser.at("const"):
                decls.append(parser.parse_const())
            elif parser.at("extern"):
                decls.append(parser.parse_extern())
            elif parser.at("struct"):
                decls.append(parser.parse_struct())
            else:
                decls.append(parser.parse_fn())
        except (xlc.XLError, IndexError) as ex:
            if isinstance(ex, xlc.XLError):
                if ex.file is None:
                    ex.file = file_path
                errs.append(ex)
            else:
                eof_tok = toks[-1] if toks else xlc.Tok("eof", "", 1, 1)
                errs.append(xlc.XLError("unexpected end of file", eof_tok.line, eof_tok.col, file_path))
            if parser.i <= start_i:
                parser.i = min(start_i + 1, n - 1)
            depth = 0
            while parser.i < n and parser.peek().kind != "eof":
                tk = parser.peek()
                if tk.kind == "punct" and tk.val == "{":
                    depth += 1
                    parser.i += 1
                    continue
                if tk.kind == "punct" and tk.val == "}":
                    if depth > 0:
                        depth -= 1
                    parser.i += 1
                    continue
                if depth == 0 and (
                    (tk.kind == "punct" and tk.val == "@")
                    or (tk.kind == "id" and tk.val in starters)
                ):
                    break
                parser.i += 1
    return xlc.Program(decls), errs


def _load_merged_program(
    text: str,
    uri: str | None,
    docs: dict[str, str] | None = None,
    *,
    parse_errors: list[xlc.XLError] | None = None,
    include_dirs: list[str] | None = None,
) -> tuple[xlc.Program, dict[str, int], dict[str, str], dict[str, str]]:
    """Parse buffer `text` and resolve `import` decls with unsaved buffer overlay.

    Matches `xlc.load_modules()` import resolution (deduplicated candidates, skips
    self-import when a distinct file exists in `search_extra`, reports all searched
    paths on missing import). When `parse_errors` is passed, uses `Parser.parse_all()`
    recovery so syntax/import errors do not nuke valid sibling declarations.

    Returns `(program, imp_lines_by_norm_path, mod_sources_by_norm_path, mod_uris_by_norm_path)`.
    """
    root_path = uri_to_path(uri) if uri else None
    root_norm = _norm_path(root_path) if root_path else ""
    if parse_errors is not None:
        try:
            parsed, root_errs = _parse_with_recovery(text, root_path)
            parse_errors.extend(root_errs)
        except xlc.XLError as ex:
            if ex.file is None:
                ex.file = root_path
            parse_errors.append(ex)
            parsed = xlc.Program([])
    else:
        parsed = xlc.Parser(xlc.lex(text), file=root_path).parse()

    mod_sources: dict[str, str] = {}
    mod_uris: dict[str, str] = {}
    if root_path and uri:
        mod_sources[root_norm] = text
        mod_uris[root_norm] = uri
    imports = [d for d in parsed.decls if isinstance(d, xlc.Import)]
    if not imports:
        for d in parsed.decls:
            if getattr(d, "file", None) is None and root_path:
                d.file = root_path
        return parsed, {}, mod_sources, mod_uris
    if not uri or root_path is None:
        imp = imports[0]
        err = xlc.XLError("import needs a file URI to resolve against", imp.line, imp.col)
        if parse_errors is not None:
            parse_errors.append(err)
            rem = [d for d in parsed.decls if not isinstance(d, xlc.Import)]
            return xlc.Program(rem), {}, mod_sources, mod_uris
        raise err

    overlay = _build_overlay(docs)
    overlay[root_norm] = (uri, text)
    search_extra = [os.fspath(d) for d in (include_dirs or [])]
    lib_dir = str(xlc.find_lib_dir())
    if lib_dir not in search_extra:
        search_extra.append(lib_dir)
    done: set[str] = set()
    decls: list[Any] = []
    imp_lines: dict[str, int] = {}

    def _resolve_import(importer_path: str, name: str) -> tuple[str, str | None, list[str]]:
        rel = name + ".xl"
        importer_key = _norm_path(importer_path)
        candidates: list[str] = []
        seen_keys: set[str] = set()

        def _add_candidate(p: str) -> None:
            norm = os.path.normpath(p)
            k = _norm_path(norm)
            if k not in seen_keys:
                seen_keys.add(k)
                candidates.append(norm)

        _add_candidate(os.path.join(os.path.dirname(importer_path), rel))
        for d in search_extra:
            _add_candidate(os.path.join(d, rel))

        self_match: tuple[str, str | None] | None = None
        for cand in candidates:
            nk = _norm_path(cand)
            has_ovr = nk in overlay
            exists = has_ovr or os.path.isfile(cand)
            if not exists:
                continue
            ovr_src = overlay[nk][1] if has_ovr else None
            if nk == importer_key:
                if self_match is None:
                    self_match = (cand, ovr_src)
                continue
            return cand, ovr_src, candidates
        if self_match is not None:
            return self_match[0], self_match[1], candidates
        return candidates[0], None, candidates

    def _visit(
        mod_path: str,
        src_override: str | None,
        imp: xlc.Import,
        top_imp_line: int,
        stack: list[tuple[str, str]],
        searched: list[str],
    ) -> None:
        nk = _norm_path(mod_path)
        if nk in done:
            return
        for k in range(len(stack)):
            if stack[k][0] == nk:
                chain = " -> ".join(os.path.basename(p) for _, p in stack[k:])
                err = xlc.XLError(
                    f"import cycle: {chain} -> {os.path.basename(mod_path)}",
                    imp.line, imp.col, imp.file or root_path,
                )
                if parse_errors is not None:
                    parse_errors.append(err)
                    return
                raise err
        if src_override is not None:
            src = src_override
            mod_uri = overlay[nk][0] if nk in overlay else path_to_uri(mod_path)
        else:
            try:
                with open(mod_path, "r", encoding="utf-8") as f:
                    src = f.read()
            except UnicodeDecodeError as ex:
                err = xlc.XLError(
                    f"cannot decode {os.path.basename(mod_path)} as UTF-8: {ex.reason} at byte {ex.start}",
                    imp.line, imp.col, imp.file or root_path,
                )
                if parse_errors is not None:
                    parse_errors.append(err)
                    return
                raise err from None
            except FileNotFoundError:
                searched_str = ", ".join(searched) if searched else mod_path
                err = xlc.XLError(
                    f"cannot import {imp.name!r}: not found (searched: {searched_str})",
                    imp.line, imp.col, imp.file or root_path,
                )
                if parse_errors is not None:
                    parse_errors.append(err)
                    return
                raise err from None
            mod_uri = path_to_uri(mod_path)
        mod_sources[nk] = src
        mod_uris[nk] = mod_uri
        imp_lines.setdefault(nk, top_imp_line)
        if parse_errors is not None:
            try:
                mod_prog, mod_errs = _parse_with_recovery(src, mod_path)
                parse_errors.extend(mod_errs)
            except xlc.XLError as ex:
                if ex.file is None:
                    ex.file = mod_path
                parse_errors.append(ex)
                mod_prog = xlc.Program([])
        else:
            mod_prog = xlc.Parser(xlc.lex(src), file=mod_path).parse()
        sub_stack = stack + [(nk, mod_path)]
        for sub in mod_prog.decls:
            if isinstance(sub, xlc.Import):
                sub_path, sub_ovr, sub_searched = _resolve_import(mod_path, sub.name)
                _visit(sub_path, sub_ovr, sub, top_imp_line, sub_stack, sub_searched)
        done.add(nk)
        for md in mod_prog.decls:
            if not isinstance(md, xlc.Import):
                md.file = mod_path
                decls.append(md)

    for imp in imports:
        mod_path, src_ovr, searched = _resolve_import(root_path, imp.name)
        _visit(mod_path, src_ovr, imp, imp.line or 1, [(root_norm, root_path)], searched)

    done.add(root_norm)
    for d in parsed.decls:
        if not isinstance(d, xlc.Import):
            d.file = root_path
            decls.append(d)
    return xlc.Program(decls), imp_lines, mod_sources, mod_uris


def _err_to_diag(
    ex: xlc.XLError,
    text: str,
    root_norm: str | None,
    imp_lines: dict[str, int],
) -> dict[str, Any]:
    lines = _split_lines(text)
    ex_file_norm = _norm_path(ex.file) if ex.file else None
    if root_norm and ex_file_norm and ex_file_norm != root_norm:
        imp_line = imp_lines.get(ex_file_norm, 1)
        lt = lines[imp_line - 1] if 0 < imp_line <= len(lines) else ""
        msg = f"in imported {os.path.basename(ex.file or '')}: {ex.msg}"
        return {
            "range": _u16_range(lines, max(0, imp_line - 1), 0, max(1, len(lt)) if lt else 1),
            "severity": 1,
            "source": "xlc",
            "message": msg,
        }
    line = ex.line or 1
    col = ex.col or 1
    line_text = lines[line - 1] if 0 < line <= len(lines) else ""
    start_cp, end_cp = span_of(line_text, col)
    return {
        "range": _u16_range(lines, max(0, line - 1), start_cp, end_cp),
        "severity": 1,
        "source": "xlc",
        "message": ex.msg,
    }


def diagnose(text: str, uri: str | None = None, docs: dict[str, str] | None = None) -> list[dict]:
    root_norm = _norm_path(uri_to_path(uri)) if uri else None
    imp_lines: dict[str, int] = {}
    parse_errs: list[xlc.XLError] = []
    try:
        prog, imp_lines, _, _ = _load_merged_program(
            text, uri, docs=docs, parse_errors=parse_errs,
        )
        ck = xlc.Checker(prog)
        check_errs = ck.check_all()
        all_errs = parse_errs + check_errs
        if not all_errs:
            return []
        diags: list[dict] = []
        seen: set[tuple[int, int, int, int, str]] = set()
        for ex in all_errs:
            d = _err_to_diag(ex, text, root_norm, imp_lines)
            key = (
                d["range"]["start"]["line"],
                d["range"]["start"]["character"],
                d["range"]["end"]["line"],
                d["range"]["end"]["character"],
                d["message"],
            )
            if key not in seen:
                seen.add(key)
                diags.append(d)
        return diags
    except xlc.XLError as ex:
        return [_err_to_diag(ex, text, root_norm, imp_lines)]
    except OSError as ex:
        return [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
                 "severity": 1, "source": "xlc", "message": str(ex)}]
    except RecursionError:
        return [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
                 "severity": 1, "source": "xlc", "message": "input is nested too deeply to compile"}]


def _fmt_tr(tr: xlc.TypeRef | None) -> str:
    if tr is None:
        return "void"
    dims = "".join(
        f"[{d.name}]" if isinstance(d, xlc.Ident) else (f"[{d}]" if isinstance(d, (int, str)) else "[?]")
        for d in tr.dims
    )
    return ("&" if tr.ptr else "") + tr.base + dims


def _safe_lex(text: str) -> list[xlc.Tok]:
    try:
        return xlc.lex(text)
    except Exception:
        return []


def _find_decl_name_pos(
    node: Any,
    toks: list[xlc.Tok],
    lines: list[str],
    kind_kw: str,
    name: str,
) -> tuple[int, int]:
    """Return 0-based (line, codepoint_col) of identifier `name` for a decl/stmt node."""
    nl = getattr(node, "name_line", None)
    nc = getattr(node, "name_col", None)
    if isinstance(nl, int) and isinstance(nc, int) and nl > 0 and nc > 0:
        return nl - 1, nc - 1
    dline = getattr(node, "line", 1) or 1
    dcol = getattr(node, "col", 1) or 1
    n = len(toks)
    for i, t in enumerate(toks):
        if (t.line, t.col) < (dline, dcol):
            continue
        if t.kind == "id" and t.val == kind_kw:
            if i + 1 < n and toks[i + 1].kind == "id" and toks[i + 1].val == name:
                return toks[i + 1].line - 1, toks[i + 1].col - 1
        if kind_kw in ("fn", "struct", "const") and t.line > dline + 20:
            break
    for lidx in range(max(0, dline - 1), min(len(lines), dline + 10)):
        lt = lines[lidx].split("//", 1)[0]
        m = re.search(rf"\b{re.escape(kind_kw)}\s+({re.escape(name)})\b", lt)
        if m:
            return lidx, m.start(1)
    return max(0, dline - 1), max(0, dcol - 1)


def _match_punct(toks: list[xlc.Tok], start_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for j in range(start_idx, len(toks)):
        t = toks[j]
        if t.kind == "punct":
            if t.val == open_ch:
                depth += 1
            elif t.val == close_ch:
                depth -= 1
                if depth == 0:
                    return j
    return -1


_ASSIGN_OPS = frozenset({
    "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=",
})


def _is_assign_target(toks: list[xlc.Tok], idx: int, close_idx: int) -> bool:
    """Return True if identifier token at `idx` is written by an assignment operator."""
    j = idx + 1
    while j < close_idx and toks[j].kind == "punct" and toks[j].val == "[":
        bclose = _match_punct(toks, j, "[", "]")
        if bclose < 0 or bclose >= close_idx:
            return False
        j = bclose + 1
    return j < close_idx and toks[j].kind == "punct" and toks[j].val in _ASSIGN_OPS


def _find_matching_param_close(toks: list[xlc.Tok], open_idx: int) -> int:
    """Match `(` .. `)` for a fn param list without crossing `{`, `}`, or top-level decls."""
    depth = 0
    for j in range(open_idx, len(toks)):
        t = toks[j]
        if t.kind == "eof":
            return -1
        if t.kind == "punct":
            if t.val == "(":
                depth += 1
            elif t.val == ")":
                depth -= 1
                if depth == 0:
                    return j
            elif t.val in ("{", "}"):
                return -1
        elif t.kind == "id" and t.val in ("fn", "struct", "const", "extern", "import"):
            return -1
    return -1


def _find_fn_body_end(toks: list[xlc.Tok], open_idx: int) -> int:
    """Match `{` .. `}` for a fn body; if unclosed, stop before next top-level decl."""
    close = _match_punct(toks, open_idx, "{", "}")
    if close >= 0:
        return close
    for j in range(open_idx + 1, len(toks)):
        t = toks[j]
        if t.kind == "eof":
            return j
        if t.kind == "id" and t.val in ("fn", "struct", "const", "extern", "import"):
            return j
        if t.kind == "punct" and t.val == "@":
            return j
    return len(toks)


def _parse_type_base(toks: list[xlc.Tok], idx: int) -> tuple[str | None, int]:
    """Read `&? base ([...])* (<...>)?` starting at `idx`, returning (base_name, next_idx)."""
    j = idx
    n = len(toks)
    while j < n and toks[j].kind == "punct" and toks[j].val == "&":
        j += 1
    if j >= n or toks[j].kind != "id":
        return None, j
    base = toks[j].val
    j += 1
    # Optional generic `<...>` (e.g. view1d<f32>)
    if j < n and toks[j].kind == "punct" and toks[j].val == "<":
        depth = 0
        while j < n:
            if toks[j].kind == "punct" and toks[j].val == "<":
                depth += 1
            elif toks[j].kind == "punct" and toks[j].val == ">":
                depth -= 1
                j += 1
                if depth == 0:
                    break
                continue
            j += 1
    # Optional array dimensions `[...]`
    while j < n and toks[j].kind == "punct" and toks[j].val == "[":
        close = _match_punct(toks, j, "[", "]")
        if close < 0:
            break
        j = close + 1
    return base, j


def _add_ref(index: _DocIndex, ref: _SymRef) -> None:
    pos_key = (ref.file_norm, ref.line, ref.col)
    index.ref_at[pos_key] = ref
    bucket = index.refs_by_key.setdefault(ref.key, [])
    # Avoid duplicate identical occurrences
    if not any(
        r.file_norm == ref.file_norm and r.line == ref.line and r.col == ref.col
        for r in bucket
    ):
        bucket.append(ref)


def _index_file_tokens(
    index: _DocIndex,
    file_norm: str,
    file_uri: str,
    text: str,
    *,
    is_root: bool,
    structs_only: bool = False,
) -> None:
    """Walk tokens of a single file to index params, locals, loop vars, and all identifier refs."""
    toks = _safe_lex(text)
    if not toks:
        return
    n = len(toks)
    i = 0
    while i < n:
        t = toks[i]
        if t.kind == "eof":
            break
        # Skip @attr(...)
        if t.kind == "punct" and t.val == "@":
            i += 1
            if i < n and toks[i].kind == "id":
                i += 1
            if i < n and toks[i].kind == "punct" and toks[i].val == "(":
                close = _find_matching_param_close(toks, i)
                i = (close + 1) if close >= 0 else (i + 1)
            continue
        # Skip `import <name>`
        if t.kind == "id" and t.val == "import":
            i += 2
            continue
        # `struct Name { field: Type ... }`
        if t.kind == "id" and t.val == "struct" and i + 1 < n and toks[i + 1].kind == "id":
            name_tok = toks[i + 1]
            sname = name_tok.val
            sdef = index.top_struct_defs.get(sname)
            if sdef is not None:
                _add_ref(index, _SymRef(sdef.key, file_uri, file_norm, name_tok.line - 1, name_tok.col - 1, len(sname), is_decl=True))
            if i + 2 < n and toks[i + 2].kind == "punct" and toks[i + 2].val == "{":
                close = _match_punct(toks, i + 2, "{", "}")
                end_b = close if close >= 0 else _find_fn_body_end(toks, i + 2)
                j = i + 3
                fmap = index.struct_fields.setdefault(sname, {})
                while j < end_b:
                    ft = toks[j]
                    if ft.kind == "id" and j + 1 < end_b and toks[j + 1].kind == "punct" and toks[j + 1].val == ":":
                        fname = ft.val
                        ftype_base, next_j = _parse_type_base(toks, j + 2)
                        fdef = fmap.get(fname)
                        if fdef is None:
                            fkey = ("field", sname, fname, file_uri, ft.line - 1, ft.col - 1)
                            fdef = _SymDef(
                                key=fkey, name=fname, kind=8,
                                detail=f"{sname}.{fname}: {ftype_base or '?'}",
                                uri=file_uri, file_norm=file_norm,
                                line=ft.line - 1, col=ft.col - 1,
                                local=is_root, var_type=ftype_base, role="field",
                            )
                            fmap[fname] = fdef
                            index.defs_by_key[fkey] = fdef
                        else:
                            # Ensure field declaration position matches token position
                            fdef.line = ft.line - 1
                            fdef.col = ft.col - 1
                            fdef.uri = file_uri
                            fdef.file_norm = file_norm
                            fdef.role = "field"
                            if fdef.var_type is None and ftype_base:
                                fdef.var_type = ftype_base
                        _add_ref(index, _SymRef(fdef.key, file_uri, file_norm, ft.line - 1, ft.col - 1, len(fname), is_decl=True))
                        # Also link referenced struct types in field type annotations
                        if ftype_base and ftype_base in index.top_struct_defs:
                            for tk in range(j + 2, next_j):
                                if toks[tk].kind == "id" and toks[tk].val == ftype_base:
                                    ts = index.top_struct_defs[ftype_base]
                                    _add_ref(index, _SymRef(ts.key, file_uri, file_norm, toks[tk].line - 1, toks[tk].col - 1, len(ftype_base)))
                                    break
                        j = next_j
                        continue
                    j += 1
                i = (close + 1) if close >= 0 else end_b
                continue
            i += 2
            continue
        if structs_only:
            i += 1
            continue
        # `const NAME (: type)? = expr`
        if t.kind == "id" and t.val == "const" and i + 1 < n and toks[i + 1].kind == "id":
            name_tok = toks[i + 1]
            cname = name_tok.val
            cdef = index.top_defs.get(cname)
            if cdef is not None and cdef.kind == 14:
                _add_ref(index, _SymRef(cdef.key, file_uri, file_norm, name_tok.line - 1, name_tok.col - 1, len(cname), is_decl=True))
            j = i + 2
            while j < n and toks[j].kind != "eof":
                if toks[j].kind == "id" and toks[j].val in ("fn", "struct", "const", "extern", "import"):
                    break
                if toks[j].kind == "punct" and toks[j].val == "@":
                    break
                if toks[j].kind == "id" and toks[j].val in index.top_defs:
                    tdef = index.top_defs[toks[j].val]
                    _add_ref(index, _SymRef(tdef.key, file_uri, file_norm, toks[j].line - 1, toks[j].col - 1, len(toks[j].val)))
                j += 1
            i = j
            continue
        # `(extern)? fn NAME ( params ) (-> ret)? { body }`
        if t.kind == "id" and t.val == "fn" and i + 1 < n and toks[i + 1].kind == "id":
            name_tok = toks[i + 1]
            fname = name_tok.val
            fdef = index.top_fn_defs.get(fname)
            fn_scope_id = (file_norm, fname, name_tok.line - 1, name_tok.col - 1)
            if fdef is not None:
                _add_ref(index, _SymRef(fdef.key, file_uri, file_norm, name_tok.line - 1, name_tok.col - 1, len(fname), is_decl=True))
            j = i + 2
            params_scope: dict[str, _SymDef] = {}
            # Optional generic params `<N>`
            if j < n and toks[j].kind == "punct" and toks[j].val == "<":
                while j < n and not (toks[j].kind == "punct" and toks[j].val in (">", "{", "}")):
                    j += 1
                if j < n and toks[j].kind == "punct" and toks[j].val == ">":
                    j += 1
            if j < n and toks[j].kind == "punct" and toks[j].val == "(":
                pclose = _find_matching_param_close(toks, j)
                if pclose >= 0:
                    end_p = pclose
                else:
                    # Unclosed param list: stop before `{`, `}`, or next top-level decl
                    end_p = j + 1
                    while end_p < n and toks[end_p].kind != "eof":
                        et = toks[end_p]
                        if (et.kind == "punct" and et.val in ("{", "}")) or (
                            et.kind == "id" and et.val in ("fn", "struct", "const", "extern", "import")
                        ):
                            break
                        end_p += 1
                k = j + 1
                while k < end_p:
                    pt = toks[k]
                    if pt.kind == "id" and k + 1 < end_p and toks[k + 1].kind == "punct" and toks[k + 1].val == ":":
                        pname = pt.val
                        ptype_base, next_k = _parse_type_base(toks, k + 2)
                        ptype_txt = " ".join(toks[m].val for m in range(k + 2, next_k))
                        ptype_txt = re.sub(r"\s*([\[\]<>,&])\s*", r"\1", ptype_txt)
                        pkey = ("local", fn_scope_id, pname, pt.line - 1, pt.col - 1)
                        pdef = _SymDef(
                            key=pkey, name=pname, kind=13,
                            detail=f"param {pname}: {ptype_txt or ptype_base or '?'}",
                            uri=file_uri, file_norm=file_norm,
                            line=pt.line - 1, col=pt.col - 1,
                            local=is_root, var_type=ptype_base, role="param",
                        )
                        params_scope[pname] = pdef
                        index.defs_by_key[pkey] = pdef
                        _add_ref(index, _SymRef(pkey, file_uri, file_norm, pt.line - 1, pt.col - 1, len(pname), is_decl=True))
                        # Reference struct type in param annotation
                        if ptype_base and ptype_base in index.top_struct_defs:
                            for tk in range(k + 2, next_k):
                                if toks[tk].kind == "id" and toks[tk].val == ptype_base:
                                    ts = index.top_struct_defs[ptype_base]
                                    _add_ref(index, _SymRef(ts.key, file_uri, file_norm, toks[tk].line - 1, toks[tk].col - 1, len(ptype_base)))
                                    break
                        k = next_k
                        continue
                    k += 1
                j = (pclose + 1) if pclose >= 0 else end_p
            # Optional return type `-> T`
            if j < n and toks[j].kind == "punct" and toks[j].val == "->":
                rtype_base, next_j = _parse_type_base(toks, j + 1)
                if rtype_base and rtype_base in index.top_struct_defs:
                    for tk in range(j + 1, next_j):
                        if toks[tk].kind == "id" and toks[tk].val == rtype_base:
                            ts = index.top_struct_defs[rtype_base]
                            _add_ref(index, _SymRef(ts.key, file_uri, file_norm, toks[tk].line - 1, toks[tk].col - 1, len(rtype_base)))
                            break
                j = next_j
            # Function body `{ ... }`
            if j < n and toks[j].kind == "punct" and toks[j].val == "{":
                bclose = _match_punct(toks, j, "{", "}")
                end_b = bclose if bclose >= 0 else _find_fn_body_end(toks, j)
                _index_fn_body(index, file_norm, file_uri, is_root, fn_scope_id, toks, j, end_b, params_scope)
                i = (bclose + 1) if bclose >= 0 else end_b
                continue
            i = j
            continue
        i += 1


def _lookup_scope(scopes: list[dict[str, _SymDef]], name: str) -> _SymDef | None:
    for sc in reversed(scopes):
        if name in sc:
            return sc[name]
    return None


def _index_fn_body(
    index: _DocIndex,
    file_norm: str,
    file_uri: str,
    is_root: bool,
    fn_scope_id: tuple[Any, ...],
    toks: list[xlc.Tok],
    open_idx: int,
    close_idx: int,
    params_scope: dict[str, _SymDef],
) -> None:
    scopes: list[dict[str, _SymDef]] = [dict(params_scope)]
    pending_for: tuple[str, xlc.Tok] | None = None
    pending_let: _SymDef | None = None
    pending_let_line: int | None = None
    k = open_idx + 1
    while k < close_idx:
        tok = toks[k]
        if tok.kind == "punct":
            if tok.val == "{":
                if pending_let is not None:
                    scopes[-1][pending_let.name] = pending_let
                    pending_let = None
                    pending_let_line = None
                child: dict[str, _SymDef] = {}
                if pending_for is not None:
                    vname, vtok = pending_for
                    vkey = ("local", fn_scope_id, vname, vtok.line - 1, vtok.col - 1)
                    vdef = _SymDef(
                        key=vkey, name=vname, kind=13,
                        detail=f"for {vname}: usize",
                        uri=file_uri, file_norm=file_norm,
                        line=vtok.line - 1, col=vtok.col - 1,
                        local=is_root, var_type="usize", role="for",
                    )
                    child[vname] = vdef
                    index.defs_by_key[vkey] = vdef
                    _add_ref(index, _SymRef(vkey, file_uri, file_norm, vtok.line - 1, vtok.col - 1, len(vname), is_decl=True))
                    pending_for = None
                scopes.append(child)
                k += 1
                continue
            if tok.val == "}":
                if pending_let is not None:
                    scopes[-1][pending_let.name] = pending_let
                    pending_let = None
                    pending_let_line = None
                if len(scopes) > 1:
                    scopes.pop()
                k += 1
                continue
            if tok.val == ";":
                if pending_let is not None:
                    scopes[-1][pending_let.name] = pending_let
                    pending_let = None
                    pending_let_line = None
                k += 1
                continue
            if tok.val == "." and k + 1 < close_idx and toks[k + 1].kind == "id":
                # Field access `var.field`
                field_tok = toks[k + 1]
                prev = toks[k - 1] if k > open_idx + 1 else None
                if prev is not None and prev.kind == "id":
                    vdef = _lookup_scope(scopes, prev.val)
                    if vdef and vdef.var_type and vdef.var_type in index.struct_fields:
                        fdef = index.struct_fields[vdef.var_type].get(field_tok.val)
                        if fdef is not None:
                            _add_ref(index, _SymRef(
                                fdef.key, file_uri, file_norm,
                                field_tok.line - 1, field_tok.col - 1, len(field_tok.val),
                                is_write=_is_assign_target(toks, k + 1, close_idx),
                            ))
                k += 2
                continue
            k += 1
            continue
        if tok.kind == "id":
            if pending_let is not None and pending_let_line is not None and tok.line > pending_let_line:
                # Commit previous let binding on next line (XL statements are newline-delimited)
                prev_tok = toks[k - 1]
                if not (prev_tok.kind == "punct" and prev_tok.val in ("=", "+", "-", "*", "/", "%", "(", ",", "&&", "||")):
                    scopes[-1][pending_let.name] = pending_let
                    pending_let = None
                    pending_let_line = None
            if tok.val == "let" and k + 1 < close_idx and toks[k + 1].kind == "id":
                vtok = toks[k + 1]
                vname = vtok.val
                vtype_base: str | None = None
                detail = f"let {vname}"
                next_k = k + 2
                if next_k < close_idx and toks[next_k].kind == "punct" and toks[next_k].val == ":":
                    vtype_base, type_end = _parse_type_base(toks, next_k + 1)
                    type_txt = " ".join(toks[m].val for m in range(next_k + 1, type_end))
                    type_txt = re.sub(r"\s*([\[\]<>,&])\s*", r"\1", type_txt)
                    detail = f"let {vname}: {type_txt or vtype_base or '?'}"
                    if vtype_base and vtype_base in index.top_struct_defs:
                        for tk in range(next_k + 1, type_end):
                            if toks[tk].kind == "id" and toks[tk].val == vtype_base:
                                ts = index.top_struct_defs[vtype_base]
                                _add_ref(index, _SymRef(ts.key, file_uri, file_norm, toks[tk].line - 1, toks[tk].col - 1, len(vtype_base)))
                                break
                    next_k = type_end
                lkey = ("local", fn_scope_id, vname, vtok.line - 1, vtok.col - 1)
                ldef = _SymDef(
                    key=lkey, name=vname, kind=13,
                    detail=detail, uri=file_uri, file_norm=file_norm,
                    line=vtok.line - 1, col=vtok.col - 1,
                    local=is_root, var_type=vtype_base, role="local",
                )
                index.defs_by_key[lkey] = ldef
                _add_ref(index, _SymRef(lkey, file_uri, file_norm, vtok.line - 1, vtok.col - 1, len(vname), is_decl=True))
                pending_let = ldef
                pending_let_line = vtok.line
                k = next_k
                continue
            if tok.val == "for" and k + 1 < close_idx and toks[k + 1].kind == "id":
                pending_for = (toks[k + 1].val, toks[k + 1])
                k += 2
                continue
            if tok.val in xlc.KEYWORDS or tok.val in xlc.BASE_TYPES or tok.val in xlc.RESERVED_FNS:
                k += 1
                continue
            # Function call callee?
            if k + 1 < close_idx and toks[k + 1].kind == "punct" and toks[k + 1].val == "(":
                fdef = index.top_fn_defs.get(tok.val)
                if fdef is not None:
                    _add_ref(index, _SymRef(fdef.key, file_uri, file_norm, tok.line - 1, tok.col - 1, len(tok.val)))
                    k += 1
                    continue
            # Variable / const / struct resolution (innermost scope first)
            local_def = _lookup_scope(scopes, tok.val)
            if local_def is not None:
                _add_ref(index, _SymRef(
                    local_def.key, file_uri, file_norm,
                    tok.line - 1, tok.col - 1, len(tok.val),
                    is_write=_is_assign_target(toks, k, close_idx),
                ))
            elif tok.val in index.top_defs:
                tdef = index.top_defs[tok.val]
                _add_ref(index, _SymRef(tdef.key, file_uri, file_norm, tok.line - 1, tok.col - 1, len(tok.val)))
        k += 1
    if pending_let is not None:
        scopes[-1][pending_let.name] = pending_let


def _index_doc(
    text: str,
    uri: str,
    docs: dict[str, str] | None = None,
) -> tuple[_DocIndex, xlc.Program | None, xlc.Checker | None]:
    """Build scoped symbol index + parsed program/checker for a document and its imports."""
    root_path = uri_to_path(uri)
    root_norm = _norm_path(root_path)
    index = _DocIndex(root_uri=uri, root_norm=root_norm)
    index.file_lines[root_norm] = _split_lines(text)
    mod_sources: dict[str, str] = {root_norm: text}
    mod_uris: dict[str, str] = {root_norm: uri}
    parse_errs: list[xlc.XLError] = []
    try:
        prog, _, ms, mu = _load_merged_program(
            text, uri, docs=docs, parse_errors=parse_errs,
        )
        mod_sources.update(ms)
        mod_uris.update(mu)
    except Exception:
        try:
            prog, _ = _parse_with_recovery(text, root_path)
        except Exception:
            return index, None, None
    index.prog = prog
    ck: xlc.Checker | None = None
    try:
        ck = xlc.Checker(prog)
        ck.check_all()
    except Exception:
        pass
    index.ck = ck

    file_toks: dict[str, list[xlc.Tok]] = {}
    for nf, src in mod_sources.items():
        index.file_lines[nf] = _split_lines(src)
        file_toks[nf] = _safe_lex(src)

    # Pass 1: top-level declarations
    for d in prog.decls:
        loc_file = getattr(d, "file", None) or root_path
        loc_norm = _norm_path(loc_file)
        is_local = loc_norm == root_norm
        loc_uri = mod_uris.get(loc_norm) or (path_to_uri(loc_file) if os.path.isabs(loc_file) else uri)
        lines = index.file_lines.get(loc_norm)
        if lines is None and os.path.isfile(loc_file):
            try:
                src = Path(loc_file).read_text(encoding="utf-8")
                mod_sources[loc_norm] = src
                mod_uris[loc_norm] = loc_uri
                lines = _split_lines(src)
                index.file_lines[loc_norm] = lines
                file_toks[loc_norm] = _safe_lex(src)
            except OSError:
                lines = []
        toks = file_toks.get(loc_norm, [])
        lines = lines or []
        if isinstance(d, xlc.Fn):
            ln, col = _find_decl_name_pos(d, toks, lines, "fn", d.name)
            if ck and d.name in ck.fns:
                params, ret = ck.fns[d.name]
                sig = f"fn {d.name}(" + ", ".join(f"{n}: {t}" for n, t in params) + f") -> {ret}"
            else:
                sig = f"fn {d.name}(" + ", ".join(f"{p.name}: {_fmt_tr(p.type_ref)}" for p in d.params) + f") -> {_fmt_tr(d.ret)}"
            key = ("top", "fn", d.name, loc_uri, ln, col)
            sdef = _SymDef(key=key, name=d.name, kind=12, detail=sig, uri=loc_uri, file_norm=loc_norm, line=ln, col=col, local=is_local, role="fn")
            index.defs_by_key[key] = sdef
            if is_local:
                index.local_top_list.append(sdef)
                index.top_fn_defs[d.name] = sdef
                index.top_defs[d.name] = sdef
                index.top[d.name] = {"kind": 12, "detail": sig, "uri": loc_uri, "line": ln, "col": col, "local": True}
            else:
                index.top_fn_defs.setdefault(d.name, sdef)
                index.top_defs.setdefault(d.name, sdef)
                index.top.setdefault(d.name, {"kind": 12, "detail": sig, "uri": loc_uri, "line": ln, "col": col, "local": False})
        elif isinstance(d, xlc.StructDecl):
            ln, col = _find_decl_name_pos(d, toks, lines, "struct", d.name)
            fmap = ck.structs.get(d.name, {}) if ck else {}
            fields_str = ", ".join(f"{fn}: {ft}" for fn, ft in fmap.items()) if fmap else ", ".join(f"{fn}: {_fmt_tr(tr)}" for fn, tr in d.fields)
            detail = f"struct {d.name} {{ {fields_str} }}"
            key = ("top", "struct", d.name, loc_uri, ln, col)
            sdef = _SymDef(key=key, name=d.name, kind=23, detail=detail, uri=loc_uri, file_norm=loc_norm, line=ln, col=col, local=is_local, role="struct")
            index.defs_by_key[key] = sdef
            if is_local:
                index.local_top_list.append(sdef)
                index.top_struct_defs[d.name] = sdef
                index.top_defs[d.name] = sdef
                index.top[d.name] = {"kind": 23, "detail": detail, "uri": loc_uri, "line": ln, "col": col, "local": True}
            else:
                index.top_struct_defs.setdefault(d.name, sdef)
                index.top_defs.setdefault(d.name, sdef)
                index.top.setdefault(d.name, {"kind": 23, "detail": detail, "uri": loc_uri, "line": ln, "col": col, "local": False})
        elif isinstance(d, xlc.ConstDecl):
            ln, col = _find_decl_name_pos(d, toks, lines, "const", d.name)
            val = ck.consts.get(d.name, "?") if ck else "?"
            detail = f"const {d.name} = {val}"
            key = ("top", "const", d.name, loc_uri, ln, col)
            sdef = _SymDef(key=key, name=d.name, kind=14, detail=detail, uri=loc_uri, file_norm=loc_norm, line=ln, col=col, local=is_local, role="const")
            index.defs_by_key[key] = sdef
            if is_local:
                index.local_top_list.append(sdef)
                index.top_defs[d.name] = sdef
                index.top[d.name] = {"kind": 14, "detail": detail, "uri": loc_uri, "line": ln, "col": col, "local": True}
            else:
                index.top_defs.setdefault(d.name, sdef)
                index.top.setdefault(d.name, {"kind": 14, "detail": detail, "uri": loc_uri, "line": ln, "col": col, "local": False})

    # Pass 2a: struct fields first (supports forward references & cross-file structs)
    ordered_files = sorted(mod_sources.keys(), key=lambda k: (1 if k == root_norm else 0, k))
    for nf in ordered_files:
        _index_file_tokens(index, nf, mod_uris.get(nf, uri), mod_sources[nf], is_root=(nf == root_norm), structs_only=True)
    # Pass 2b: scoped token walk across all participating files (imports first, then root)
    for nf in ordered_files:
        _index_file_tokens(index, nf, mod_uris.get(nf, uri), mod_sources[nf], is_root=(nf == root_norm))

    return index, prog, ck


def _find_ref_at(index: _DocIndex, file_norm: str, line: int, cp_col: int) -> _SymRef | None:
    best: _SymRef | None = None
    for (fn, ln, col), ref in index.ref_at.items():
        if fn != file_norm or ln != line:
            continue
        if col <= cp_col < col + ref.length:
            return ref
        if cp_col == col + ref.length:
            best = ref
    return best


def _field_completions_for_var(
    text: str,
    uri: str,
    line_idx: int,
    var_name: str,
    *,
    index: _DocIndex | None = None,
    docs: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Resolve `var_name`'s type in the enclosing function and return its fields."""
    if index is None:
        index, prog, ck = _index_doc(text, uri, docs=docs)
    else:
        prog, ck = index.prog, index.ck
    struct_fields: dict[str, list[tuple[str, str]]] = {}
    if prog is not None:
        for d in prog.decls:
            if isinstance(d, xlc.StructDecl):
                if ck and d.name in ck.structs:
                    struct_fields[d.name] = [(fn, str(ft)) for fn, ft in ck.structs[d.name].items()]
                else:
                    def _fmt(tr: xlc.TypeRef) -> str:
                        return ("&" if tr.ptr else "") + tr.base + "".join("[?]" for _ in tr.dims)
                    struct_fields[d.name] = [(fn, _fmt(tr)) for fn, tr in d.fields]
    for sm in re.finditer(r"\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", text):
        sname = sm.group(1)
        if sname not in struct_fields:
            flds: list[tuple[str, str]] = []
            for fm in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^\n;,}]+)", sm.group(2)):
                flds.append((fm.group(1), fm.group(2).strip()))
            struct_fields[sname] = flds
    target_line = line_idx + 1
    var_type: str | None = None
    if prog is not None:
        fns = [d for d in prog.decls if isinstance(d, xlc.Fn) and (getattr(d, "line", 0) or 0) <= target_line]
        if fns:
            enclosing = max(fns, key=lambda f: getattr(f, "line", 0) or 0)
            for p in enclosing.params:
                if p.name == var_name:
                    var_type = p.type_ref.base
                    break
            if var_type is None:
                for st in xlc.walk_stmts(enclosing.body):
                    if isinstance(st, xlc.Let) and st.name == var_name and st.type_ref is not None:
                        var_type = st.type_ref.base
                        break
    if var_type is None:
        prefix = "\n".join(_split_lines(text)[: line_idx + 1])
        m = re.findall(rf"\b(?:let\s+)?{re.escape(var_name)}\s*:\s*&?([A-Za-z_][A-Za-z0-9_]*)", prefix)
        if m:
            var_type = m[-1]
    if var_type is None:
        return []
    if var_type in _VIEW_FIELDS:
        return [
            {"label": fn, "kind": 5, "detail": f"{var_type}.{fn}: {ft}"}
            for fn, ft in _VIEW_FIELDS[var_type]
        ]
    if var_type in struct_fields:
        return [
            {"label": fn, "kind": 5, "detail": f"{var_type}.{fn}: {ft}"}
            for fn, ft in struct_fields[var_type]
        ]
    return []


def _parse_sig_doc(doc: str) -> tuple[str, list[str], str]:
    """Split `'name(p1, p2) -> ret — desc'` into `(label, [p1, p2], desc)`."""
    if " — " in doc:
        label, desc = doc.split(" — ", 1)
    else:
        label, desc = doc, ""
    lpar = label.find("(")
    rpar = label.rfind(")")
    params: list[str] = []
    if 0 <= lpar < rpar:
        raw = label[lpar + 1 : rpar].strip()
        if raw:
            depth = 0
            cur: list[str] = []
            for ch in raw:
                if ch in "<([":
                    depth += 1
                elif ch in ">)]":
                    depth -= 1
                elif ch == "," and depth == 0:
                    params.append("".join(cur).strip())
                    cur = []
                    continue
                cur.append(ch)
            tail = "".join(cur).strip()
            if tail:
                params.append(tail)
    return label.strip(), params, desc.strip()


def _find_call_context(text: str, line: int, u16_char: int) -> tuple[str, int] | None:
    """Scan backward from cursor to find enclosing `(callee, active_param_index)`."""
    lines = _split_lines(text)
    if line < 0 or line >= len(lines):
        return None
    cp_col = utf16_to_cp(lines[line], u16_char)
    prefix_lines = lines[:line] + [lines[line][:cp_col]]
    src = "\n".join(prefix_lines)
    # Strip comments and string literals safely while preserving structure
    cleaned: list[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            i = n if j < 0 else j
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            if j < 0:
                return None
            i = j + 2
            continue
        if c == '"':
            cleaned.append(" ")
            i += 1
            while i < n and src[i] != '"':
                i += 2 if src[i] == "\\" else 1
            i += 1
            continue
        cleaned.append(c)
        i += 1
    buf = "".join(cleaned)
    pdepth = 0
    bdepth = 0
    commas = 0
    for idx in range(len(buf) - 1, -1, -1):
        ch = buf[idx]
        if ch == ")":
            pdepth += 1
        elif ch == "]":
            bdepth += 1
        elif ch == "[":
            if bdepth > 0:
                bdepth -= 1
        elif ch == "(":
            if pdepth > 0:
                pdepth -= 1
            elif bdepth == 0:
                m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", buf[:idx])
                if m:
                    return m.group(1), commas
                return None
        elif ch == "," and pdepth == 0 and bdepth == 0:
            commas += 1
        elif ch in "{}" and pdepth == 0 and bdepth == 0:
            return None
    return None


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


def format_document(text: str, *, tab_size: int = 2, insert_spaces: bool = True) -> str:
    """Clean, idempotent XL indentation formatter preserving comments and strings."""
    if _core_format_document is not None:
        return _core_format_document(text, tab_size=tab_size, insert_spaces=insert_spaces)
    if not text:
        return ""
    indent_unit = (" " * max(1, tab_size)) if insert_spaces else "\t"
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


def _ranges_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    a0 = (a["start"]["line"], a["start"]["character"])
    a1 = (a["end"]["line"], a["end"]["character"])
    b0 = (b["start"]["line"], b["start"]["character"])
    b1 = (b["end"]["line"], b["end"]["character"])
    return a0 <= b1 and b0 <= a1


def _remove_attr_edit(lines: list[str], line_idx: int, attr: str) -> dict[str, Any] | None:
    if line_idx < 0 or line_idx >= len(lines):
        return None
    lt = lines[line_idx]
    m = re.search(rf"@{re.escape(attr)}(?:\([^)]*\))?", lt)
    if not m:
        return None
    if lt[: m.start()].strip() == "" and lt[m.end() :].strip() == "":
        if line_idx + 1 < len(lines):
            rng = {"start": {"line": line_idx, "character": 0}, "end": {"line": line_idx + 1, "character": 0}}
        else:
            rng = _u16_range(lines, line_idx, 0, len(lt))
        return {"range": rng, "newText": ""}
    start_cp = m.start()
    end_cp = m.end()
    if end_cp < len(lt) and lt[end_cp] == " ":
        end_cp += 1
    return {"range": _u16_range(lines, line_idx, start_cp, end_cp), "newText": ""}


def _scan_comments(text: str) -> list[tuple[int, int, int]]:
    """Return single-line comment spans as 0-based `(line, start_cp, end_cp)`."""
    if not text:
        return []
    lines = _split_lines(text)
    spans: list[tuple[int, int, int]] = []
    in_block = False
    for lidx, line in enumerate(lines):
        i, n = 0, len(line)
        while i < n:
            if in_block:
                end = line.find("*/", i)
                if end < 0:
                    if n > i:
                        spans.append((lidx, i, n))
                    break
                spans.append((lidx, i, end + 2))
                in_block = False
                i = end + 2
                continue
            ch = line[i]
            if ch == '"':
                i += 1
                while i < n and line[i] != '"':
                    i += 2 if line[i] == "\\" else 1
                i += 1
                continue
            if ch == "/" and i + 1 < n and line[i + 1] == "/":
                spans.append((lidx, i, n))
                break
            if ch == "/" and i + 1 < n and line[i + 1] == "*":
                end = line.find("*/", i + 2)
                if end < 0:
                    spans.append((lidx, i, n))
                    in_block = True
                    break
                spans.append((lidx, i, end + 2))
                i = end + 2
                continue
            i += 1
    return spans


def _compute_semantic_tokens(text: str, uri: str, index: _DocIndex) -> list[int]:
    """Compute UTF-16 delta-encoded LSP semantic tokens 5-tuple array."""
    if not text:
        return []
    lines = _split_lines(text)
    file_norm = _norm_path(uri_to_path(uri))
    raw_spans: list[tuple[int, int, int, int, int]] = []

    t_comment = _ST_TYPE_IDX["comment"]
    for ln, s_cp, e_cp in _scan_comments(text):
        if e_cp > s_cp:
            raw_spans.append((ln, s_cp, e_cp, t_comment, 0))

    toks = _safe_lex(text)
    n = len(toks)
    i = 0
    while i < n:
        t = toks[i]
        if t.kind == "eof":
            break
        ln = t.line - 1
        col0 = t.col - 1
        if t.kind == "punct":
            if t.val == "@":
                if (
                    i + 1 < n
                    and toks[i + 1].kind == "id"
                    and toks[i + 1].line == t.line
                    and toks[i + 1].col == t.col + 1
                ):
                    raw_spans.append((ln, col0, col0 + 1 + len(toks[i + 1].val), _ST_TYPE_IDX["decorator"], 0))
                    i += 2
                    continue
                raw_spans.append((ln, col0, col0 + 1, _ST_TYPE_IDX["decorator"], 0))
                if i + 1 < n and toks[i + 1].kind == "id":
                    nt = toks[i + 1]
                    raw_spans.append((nt.line - 1, nt.col - 1, nt.col - 1 + len(nt.val), _ST_TYPE_IDX["decorator"], 0))
                    i += 2
                    continue
                i += 1
                continue
            if t.val in _SEMANTIC_OPERATORS:
                raw_spans.append((ln, col0, col0 + len(t.val), _ST_TYPE_IDX["operator"], 0))
            i += 1
            continue
        if t.kind == "str":
            line_len = len(lines[ln]) if 0 <= ln < len(lines) else (col0 + len(t.val) + 2)
            end_cp = min(line_len, col0 + len(t.val) + 2)
            raw_spans.append((ln, col0, end_cp, _ST_TYPE_IDX["string"], 0))
            i += 1
            continue
        if t.kind == "num":
            raw_spans.append((ln, col0, col0 + len(t.val), _ST_TYPE_IDX["number"], 0))
            i += 1
            continue
        if t.kind == "id":
            prev = toks[i - 1] if i > 0 else None
            nxt = toks[i + 1] if i + 1 < n else None
            ttype_name = "variable"
            mods = 0
            if prev is not None and prev.kind == "id" and prev.val == "import":
                ttype_name = "namespace"
            elif prev is not None and prev.kind == "punct" and prev.val == ".":
                ttype_name = "property"
            elif t.val in _SEMANTIC_KEYWORDS:
                ttype_name = "keyword"
            elif t.val in _SEMANTIC_TYPES:
                ttype_name = "type"
                mods = _ST_MOD_DEFAULT_LIB
            else:
                ref = index.ref_at.get((file_norm, ln, col0))
                sdef = index.defs_by_key.get(ref.key) if ref is not None else None
                if ref is not None and sdef is not None:
                    decl_mod = _ST_MOD_DECL if ref.is_decl else 0
                    role = sdef.role
                    if role == "field" or sdef.kind == 8:
                        ttype_name = "property"
                        mods = decl_mod
                    elif role == "fn" or sdef.kind == 12:
                        ttype_name = "function"
                        mods = decl_mod
                    elif role == "struct" or sdef.kind == 23:
                        ttype_name = "struct"
                        mods = decl_mod
                    elif role == "const" or sdef.kind == 14:
                        ttype_name = "variable"
                        mods = _ST_MOD_READONLY | decl_mod
                    elif role == "param" or sdef.detail.startswith("param "):
                        ttype_name = "parameter"
                        mods = decl_mod
                    else:
                        ttype_name = "variable"
                        mods = decl_mod
                elif t.val in xlc.RESERVED_FNS:
                    ttype_name = "function"
                    mods = _ST_MOD_DEFAULT_LIB
                elif prev is not None and prev.kind == "id" and prev.val == "fn":
                    ttype_name = "function"
                    mods = _ST_MOD_DECL
                elif prev is not None and prev.kind == "id" and prev.val == "struct":
                    ttype_name = "struct"
                    mods = _ST_MOD_DECL
                elif prev is not None and prev.kind == "id" and prev.val == "const":
                    ttype_name = "variable"
                    mods = _ST_MOD_READONLY | _ST_MOD_DECL
                elif t.val in index.top_struct_defs:
                    ttype_name = "struct"
                elif t.val in index.top_fn_defs or (nxt is not None and nxt.kind == "punct" and nxt.val == "("):
                    ttype_name = "function"
                elif t.val in index.top_defs and index.top_defs[t.val].kind == 14:
                    ttype_name = "variable"
                    mods = _ST_MOD_READONLY
            raw_spans.append((ln, col0, col0 + len(t.val), _ST_TYPE_IDX[ttype_name], mods))
        i += 1

    raw_spans.sort(key=lambda item: (item[0], item[1], item[2]))
    data: list[int] = []
    prev_line = 0
    prev_start_u16 = 0
    prev_end_u16 = 0
    has_prev = False
    for line0, start_cp, end_cp, ttype, tmods in raw_spans:
        if line0 < 0 or line0 >= len(lines):
            continue
        lt = lines[line0]
        start_u16 = cp_to_utf16(lt, start_cp)
        end_u16 = cp_to_utf16(lt, end_cp)
        length_u16 = end_u16 - start_u16
        if length_u16 <= 0:
            continue
        if has_prev and line0 == prev_line and start_u16 < prev_end_u16:
            continue
        if not has_prev or line0 != prev_line:
            delta_line = (line0 - prev_line) if has_prev else line0
            delta_start = start_u16
        else:
            delta_line = 0
            delta_start = start_u16 - prev_start_u16
        data.extend((delta_line, delta_start, length_u16, ttype, tmods))
        prev_line = line0
        prev_start_u16 = start_u16
        prev_end_u16 = end_u16
        has_prev = True
    return data


def _walk_exprs(node: Any):
    """Yield every expression AST node inside `node` in preorder."""
    if node is None or not isinstance(node, xlc.Node):
        return
    yield node
    if isinstance(node, xlc.Call):
        for arg in node.args:
            yield from _walk_exprs(arg)
    elif isinstance(node, xlc.Bin):
        yield from _walk_exprs(node.left)
        yield from _walk_exprs(node.right)
    elif isinstance(node, (xlc.Un, xlc.Cast, xlc.AddrOf)):
        yield from _walk_exprs(node.expr)
    elif isinstance(node, xlc.Ternary):
        yield from _walk_exprs(node.cond)
        yield from _walk_exprs(node.a)
        yield from _walk_exprs(node.b)
    elif isinstance(node, xlc.Index):
        yield from _walk_exprs(node.base)
        for ix in node.indices:
            yield from _walk_exprs(ix)
    elif isinstance(node, xlc.Slice):
        yield from _walk_exprs(node.base)
        yield from _walk_exprs(node.lo)
        yield from _walk_exprs(node.hi)
    elif isinstance(node, xlc.Field):
        yield from _walk_exprs(node.base)
    elif isinstance(node, xlc.ArrayLit):
        for el in node.elems:
            yield from _walk_exprs(el)


def _pos_in_range(line: int, ch_u16: int, rng: dict[str, Any] | None) -> bool:
    if rng is None:
        return True
    s = rng.get("start")
    e = rng.get("end")
    if not isinstance(s, dict) or not isinstance(e, dict):
        return True
    pos = (line, ch_u16)
    return (int(s["line"]), int(s["character"])) <= pos <= (int(e["line"]), int(e["character"]))


def _compute_inlay_hints(
    text: str,
    uri: str,
    index: _DocIndex,
    req_range: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Emit `: <ty>` type hints for unannotated `let`s and `param:` hints for >=2-arg calls."""
    prog, ck = index.prog, index.ck
    if prog is None:
        return []
    lines = _split_lines(text)
    toks = _safe_lex(text)
    root_norm = _norm_path(uri_to_path(uri))

    fn_params: dict[str, list[str]] = {}
    for d in prog.decls:
        if isinstance(d, xlc.Fn):
            fn_params[d.name] = [p.name for p in d.params]
    if ck is not None:
        for fname, (fparams, _) in ck.fns.items():
            fn_params.setdefault(fname, [n for n, _ in fparams])

    builtin_params_cache: dict[str, list[str]] = {}

    def _param_names(callee: str) -> list[str]:
        if callee in fn_params:
            return fn_params[callee]
        if callee in _BUILTIN_DOCS:
            cached = builtin_params_cache.get(callee)
            if cached is None:
                _, plabels, _ = _parse_sig_doc(_BUILTIN_DOCS[callee])
                cached = [p.split(":", 1)[0].strip() for p in plabels]
                builtin_params_cache[callee] = cached
            return cached
        return []

    hints: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()

    def _emit_hint(ln: int, ch_u16: int, label: str, kind: int, *, pad_right: bool) -> None:
        if not _pos_in_range(ln, ch_u16, req_range):
            return
        hk = (ln, ch_u16, label)
        if hk in seen:
            return
        seen.add(hk)
        hints.append({
            "position": {"line": ln, "character": ch_u16},
            "label": label,
            "kind": kind,
            "paddingLeft": False,
            "paddingRight": pad_right,
        })

    def _collect_call_hints(expr: Any) -> None:
        for sub in _walk_exprs(expr):
            if not isinstance(sub, xlc.Call) or len(sub.args) < 2:
                continue
            pnames = _param_names(sub.name)
            if not pnames:
                continue
            for arg, pname in zip(sub.args, pnames):
                if not pname:
                    continue
                if isinstance(arg, xlc.Ident) and arg.name == pname:
                    continue
                aline = getattr(arg, "line", 0) or 0
                acol = getattr(arg, "col", 0) or 0
                if aline <= 0 or acol <= 0:
                    continue
                ln = aline - 1
                if ln < 0 or ln >= len(lines):
                    continue
                ch_u16 = cp_to_utf16(lines[ln], acol - 1)
                _emit_hint(ln, ch_u16, f"{pname}:", 2, pad_right=True)

    for d in prog.decls:
        d_file = getattr(d, "file", None)
        if d_file is not None and _norm_path(d_file) != root_norm:
            continue
        if isinstance(d, xlc.Fn) and not d.extern:
            for st in xlc.walk_stmts(d.body):
                if isinstance(st, xlc.Let):
                    if st.type_ref is None and st.expr is not None and st.expr.ty is not None:
                        ln, col = _find_decl_name_pos(st, toks, lines, "let", st.name)
                        if 0 <= ln < len(lines):
                            ch_u16 = cp_to_utf16(lines[ln], col + len(st.name))
                            _emit_hint(ln, ch_u16, f": {st.expr.ty}", 1, pad_right=False)
                    if st.expr is not None:
                        _collect_call_hints(st.expr)
                elif isinstance(st, xlc.Assign):
                    _collect_call_hints(st.target)
                    _collect_call_hints(st.expr)
                elif isinstance(st, xlc.Return):
                    if st.expr is not None:
                        _collect_call_hints(st.expr)
                elif isinstance(st, xlc.ExprStmt):
                    _collect_call_hints(st.expr)
                elif isinstance(st, xlc.For):
                    _collect_call_hints(st.start)
                    _collect_call_hints(st.end)
                elif isinstance(st, (xlc.While, xlc.If)):
                    _collect_call_hints(st.cond)
        elif isinstance(d, xlc.ConstDecl):
            _collect_call_hints(d.expr)

    hints.sort(key=lambda h: (h["position"]["line"], h["position"]["character"], h["kind"], h["label"]))
    return hints


def _compute_folding_ranges(text: str) -> list[dict[str, Any]]:
    """Compute LSP folding ranges for `{...}` blocks, multiline `/*...*/` comments, and contiguous `import` runs."""
    if not text:
        return []
    lines = _split_lines(text)
    ranges: list[dict[str, Any]] = []
    brace_stack: list[int] = []
    in_block_comment = False
    comment_start_line = -1
    import_lines: list[int] = []

    for lidx, line in enumerate(lines):
        i, n = 0, len(line)
        line_started_in_comment = in_block_comment
        has_code = False
        while i < n:
            if in_block_comment:
                end = line.find("*/", i)
                if end < 0:
                    i = n
                    break
                if lidx > comment_start_line >= 0:
                    ranges.append({
                        "startLine": comment_start_line,
                        "endLine": lidx,
                        "kind": "comment",
                    })
                in_block_comment = False
                comment_start_line = -1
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
                    in_block_comment = True
                    comment_start_line = lidx
                    break
                i = end + 2
                continue
            if ch == '"':
                has_code = True
                i += 1
                while i < n and line[i] != '"':
                    i += 2 if line[i] == "\\" else 1
                i += 1
                continue
            has_code = True
            if ch == "{":
                brace_stack.append(lidx)
            elif ch == "}":
                if brace_stack:
                    open_line = brace_stack.pop()
                    if lidx > open_line:
                        ranges.append({
                            "startLine": open_line,
                            "endLine": lidx,
                            "kind": "region",
                        })
            i += 1

        if not line_started_in_comment and not in_block_comment and has_code:
            stripped = line.lstrip(" \t")
            if re.match(r"^import\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:;)?\s*(?://.*|/\*.*\*/\s*)?$", stripped):
                import_lines.append(lidx)

    if import_lines:
        run_start = import_lines[0]
        run_prev = import_lines[0]
        for ln in import_lines[1:]:
            if ln == run_prev + 1:
                run_prev = ln
            else:
                if run_prev > run_start:
                    ranges.append({"startLine": run_start, "endLine": run_prev, "kind": "imports"})
                run_start = ln
                run_prev = ln
        if run_prev > run_start:
            ranges.append({"startLine": run_start, "endLine": run_prev, "kind": "imports"})

    ranges.sort(key=lambda r: (r["startLine"], r["endLine"], r["kind"]))
    return ranges


def _u16_span(lines: list[str], sl: int, scp: int, el: int, ecp: int) -> dict[str, Any]:
    s_line = lines[sl] if 0 <= sl < len(lines) else ""
    e_line = lines[el] if 0 <= el < len(lines) else ""
    return {
        "start": {"line": max(0, sl), "character": cp_to_utf16(s_line, scp)},
        "end": {"line": max(0, el), "character": cp_to_utf16(e_line, ecp)},
    }


def _span_contains(
    outer: tuple[int, int, int, int],
    inner: tuple[int, int, int, int],
) -> bool:
    return (outer[0], outer[1]) <= (inner[0], inner[1]) and (inner[2], inner[3]) <= (outer[2], outer[3])


def _scan_brace_blocks(lines: list[str]) -> list[tuple[int, int, int, int]]:
    """Return matched `{...}` block spans as 0-based `(start_line, start_cp, end_line, end_cp)`."""
    blocks: list[tuple[int, int, int, int]] = []
    stack: list[tuple[int, int]] = []
    in_block = False
    for lidx, line in enumerate(lines):
        i, n = 0, len(line)
        while i < n:
            if in_block:
                end = line.find("*/", i)
                if end < 0:
                    break
                in_block = False
                i = end + 2
                continue
            ch = line[i]
            if ch == "/" and i + 1 < n and line[i + 1] == "/":
                break
            if ch == "/" and i + 1 < n and line[i + 1] == "*":
                end = line.find("*/", i + 2)
                if end < 0:
                    in_block = True
                    break
                i = end + 2
                continue
            if ch == '"':
                i += 1
                while i < n and line[i] != '"':
                    i += 2 if line[i] == "\\" else 1
                i += 1
                continue
            if ch == "{":
                stack.append((lidx, i))
            elif ch == "}" and stack:
                sl, sc = stack.pop()
                blocks.append((sl, sc, lidx, i + 1))
            i += 1
    return blocks


def _compute_selection_ranges(text: str, positions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build nested SelectionRange chains: cursor/word -> line -> enclosing `{...}` blocks -> document."""
    if not positions:
        return []
    lines = _split_lines(text)
    last_line = len(lines) - 1
    doc_span = (0, 0, last_line, len(lines[last_line]))
    blocks = _scan_brace_blocks(lines) if text else []

    out: list[dict[str, Any]] = []
    for pos in positions:
        raw_line = int(pos.get("line", 0))
        line = max(0, min(raw_line, last_line))
        ln = lines[line]
        cp_col = utf16_to_cp(ln, int(pos.get("character", 0)))

        left = cp_col
        while left > 0 and (ln[left - 1].isalnum() or ln[left - 1] == "_"):
            left -= 1
        right = cp_col
        while right < len(ln) and (ln[right].isalnum() or ln[right] == "_"):
            right += 1
        word_span = (line, left, line, right) if left < right else (line, cp_col, line, cp_col)
        line_span = (line, 0, line, len(ln))

        enclosing = [
            b for b in blocks
            if (b[0], b[1]) <= (line, cp_col) <= (b[2], b[3])
        ]
        single_line_blocks = sorted(
            (b for b in enclosing if b[0] == b[2]),
            key=lambda b: (-b[1], b[3]),
        )
        multi_line_blocks = sorted(
            (b for b in enclosing if b[0] < b[2]),
            key=lambda b: (-b[0], -b[1], b[2], b[3]),
        )

        candidates = [word_span, *single_line_blocks, line_span, *multi_line_blocks, doc_span]
        chain: list[tuple[int, int, int, int]] = []
        for cand in candidates:
            if not chain:
                chain.append(cand)
            elif cand != chain[-1] and _span_contains(cand, chain[-1]):
                chain.append(cand)

        node: dict[str, Any] | None = None
        for sl, scp, el, ecp in reversed(chain):
            rng = _u16_span(lines, sl, scp, el, ecp)
            if node is None:
                node = {"range": rng}
            else:
                node = {"range": rng, "parent": node}
        assert node is not None
        out.append(node)
    return out


def _fn_header_line(lines: list[str], fn_node: xlc.Fn) -> int:
    """Return 0-based line of the topmost attribute above `fn_node` (or the `fn` line)."""
    line0 = max(0, (getattr(fn_node, "line", 1) or 1) - 1)
    if line0 >= len(lines):
        return max(0, len(lines) - 1)
    # Parser._parse_decl() consumes @attrs before parse_fn(attrs), so fn_node.line
    # points at `fn`; walk upward across contiguous attribute lines.
    anchor = line0
    while anchor > 0 and lines[anchor - 1].lstrip(" \t").startswith("@"):
        anchor -= 1
    return anchor


def _compute_code_lens(text: str, uri: str, index: _DocIndex) -> list[dict[str, Any]]:
    """Emit CodeLens items above `@export` and `@prop` functions."""
    prog = index.prog
    if prog is None or not text:
        return []
    lines = _split_lines(text)
    root_norm = _norm_path(uri_to_path(uri))
    lenses: list[dict[str, Any]] = []
    for d in prog.decls:
        if not isinstance(d, xlc.Fn) or d.extern:
            continue
        d_file = getattr(d, "file", None)
        if d_file is not None and _norm_path(d_file) != root_norm:
            continue
        attrs = getattr(d, "attrs", None) or {}
        has_export = "export" in attrs
        has_prop = "prop" in attrs
        if not (has_export or has_prop):
            continue
        anchor = _fn_header_line(lines, d)
        line_len = len(lines[anchor]) if 0 <= anchor < len(lines) else 0
        rng = _u16_range(lines, anchor, 0, line_len)
        if has_export:
            lenses.append({
                "range": rng,
                "command": {"title": "XL: Run", "command": "xl.run", "arguments": [uri, d.name]},
            })
            lenses.append({
                "range": rng,
                "command": {"title": "XL: Bench", "command": "xl.bench", "arguments": [uri, d.name]},
            })
        if has_prop:
            lenses.append({
                "range": rng,
                "command": {"title": "XL: Check Properties", "command": "xl.test", "arguments": [uri, d.name]},
            })
    return lenses


def _collect_in_scope_locals(
    text: str,
    cursor_line0: int,
    cursor_cp: int,
    index: _DocIndex | None = None,
) -> list[tuple[str, str]]:
    """Collect enclosing function parameters, `let` locals, and active `for` vars in scope at cursor."""
    if cursor_line0 < 0 or not text:
        return []
    toks = _safe_lex(text)
    if not toks:
        lines = _split_lines(text)
        prefix = "\n".join(lines[: cursor_line0 + 1])
        toks = _safe_lex(prefix)
        if not toks and cursor_line0 > 0:
            toks = _safe_lex("\n".join(lines[:cursor_line0]))
        if not toks:
            return []

    inferred_let_types: dict[tuple[int, str], str] = {}
    if index is not None and index.prog is not None:
        for d in index.prog.decls:
            if not isinstance(d, xlc.Fn) or d.extern:
                continue
            d_file = getattr(d, "file", None)
            if d_file is not None and _norm_path(d_file) != index.root_norm:
                continue
            for st in xlc.walk_stmts(d.body):
                if isinstance(st, xlc.Let) and st.expr is not None and st.expr.ty is not None:
                    st_line0 = max(0, (getattr(st, "line", 1) or 1) - 1)
                    inferred_let_types[(st_line0, st.name)] = str(st.expr.ty)

    cursor_pos = (cursor_line0, cursor_cp)
    n = len(toks)
    i = 0
    while i < n:
        t = toks[i]
        if t.kind == "eof":
            break
        if t.kind == "punct" and t.val == "@":
            i += 1
            if i < n and toks[i].kind == "id":
                i += 1
            if i < n and toks[i].kind == "punct" and toks[i].val == "(":
                close = _find_matching_param_close(toks, i)
                i = (close + 1) if close >= 0 else (i + 1)
            continue
        if t.kind == "id" and t.val == "fn" and i + 1 < n and toks[i + 1].kind == "id":
            j = i + 2
            params_scope: dict[str, str] = {}
            if j < n and toks[j].kind == "punct" and toks[j].val == "<":
                gk = j + 1
                while gk < n and not (toks[gk].kind == "punct" and toks[gk].val in (">", "{", "}")):
                    if toks[gk].kind == "id" and gk + 1 < n and toks[gk + 1].kind == "punct" and toks[gk + 1].val in (":", ",", ">"):
                        gname = toks[gk].val
                        if gname not in _SEMANTIC_TYPES and gname not in _SEMANTIC_KEYWORDS:
                            params_scope[gname] = f"const {gname}: usize"
                    gk += 1
                j = (gk + 1) if (gk < n and toks[gk].kind == "punct" and toks[gk].val == ">") else gk
            if j < n and toks[j].kind == "punct" and toks[j].val == "(":
                pclose = _find_matching_param_close(toks, j)
                end_p = pclose if pclose >= 0 else j + 1
                k = j + 1
                while k < end_p:
                    pt = toks[k]
                    if pt.kind == "id" and k + 1 < end_p and toks[k + 1].kind == "punct" and toks[k + 1].val == ":":
                        pname = pt.val
                        ptype_base, next_k = _parse_type_base(toks, k + 2)
                        ptype_txt = " ".join(toks[m].val for m in range(k + 2, next_k))
                        ptype_txt = re.sub(r"\s*([\[\]<>,&])\s*", r"\1", ptype_txt)
                        params_scope[pname] = f"param {pname}: {ptype_txt or ptype_base or '?'}"
                        k = next_k
                        continue
                    k += 1
                j = (pclose + 1) if pclose >= 0 else end_p
            if j < n and toks[j].kind == "punct" and toks[j].val == "->":
                _, j = _parse_type_base(toks, j + 1)
            if j < n and toks[j].kind == "punct" and toks[j].val == "{":
                bclose = _match_punct(toks, j, "{", "}")
                end_b = bclose if bclose >= 0 else _find_fn_body_end(toks, j)
                open_pos = (toks[j].line - 1, toks[j].col - 1)
                if bclose >= 0:
                    close_pos = (toks[bclose].line - 1, toks[bclose].col - 1)
                else:
                    close_pos = (10**9, 10**9)
                if open_pos <= cursor_pos <= close_pos:
                    scopes: list[dict[str, str]] = [dict(params_scope)]
                    pending_for: str | None = None
                    pending_let: tuple[str, str] | None = None
                    pending_let_line: int | None = None
                    k = j + 1
                    while k < end_b:
                        tok = toks[k]
                        tpos = (tok.line - 1, tok.col - 1)
                        if tpos >= cursor_pos:
                            break
                        if tok.kind == "punct":
                            if tok.val == "{":
                                if pending_let is not None:
                                    scopes[-1][pending_let[0]] = pending_let[1]
                                    pending_let = None
                                    pending_let_line = None
                                child: dict[str, str] = {}
                                if pending_for is not None:
                                    child[pending_for] = f"for {pending_for}: usize"
                                    pending_for = None
                                scopes.append(child)
                                k += 1
                                continue
                            if tok.val == "}":
                                if pending_let is not None:
                                    scopes[-1][pending_let[0]] = pending_let[1]
                                    pending_let = None
                                    pending_let_line = None
                                if len(scopes) > 1:
                                    scopes.pop()
                                k += 1
                                continue
                            if tok.val == ";":
                                if pending_let is not None:
                                    scopes[-1][pending_let[0]] = pending_let[1]
                                    pending_let = None
                                    pending_let_line = None
                                k += 1
                                continue
                            k += 1
                            continue
                        if tok.kind == "id":
                            if pending_let is not None and pending_let_line is not None and tok.line > pending_let_line:
                                prev_tok = toks[k - 1]
                                if not (prev_tok.kind == "punct" and prev_tok.val in ("=", "+", "-", "*", "/", "%", "(", ",", "&&", "||")):
                                    scopes[-1][pending_let[0]] = pending_let[1]
                                    pending_let = None
                                    pending_let_line = None
                            if tok.val == "let" and k + 1 < end_b and toks[k + 1].kind == "id":
                                vtok = toks[k + 1]
                                vname = vtok.val
                                next_k = k + 2
                                detail = f"let {vname}"
                                if next_k < end_b and toks[next_k].kind == "punct" and toks[next_k].val == ":":
                                    vtype_base, type_end = _parse_type_base(toks, next_k + 1)
                                    type_txt = " ".join(toks[m].val for m in range(next_k + 1, type_end))
                                    type_txt = re.sub(r"\s*([\[\]<>,&])\s*", r"\1", type_txt)
                                    detail = f"let {vname}: {type_txt or vtype_base or '?'}"
                                    next_k = type_end
                                else:
                                    inf_ty = inferred_let_types.get((vtok.line - 1, vname))
                                    if inf_ty:
                                        detail = f"let {vname}: {inf_ty}"
                                pending_let = (vname, detail)
                                pending_let_line = vtok.line
                                k = next_k
                                continue
                            if tok.val == "for" and k + 1 < end_b and toks[k + 1].kind == "id":
                                pending_for = toks[k + 1].val
                                k += 2
                                continue
                        k += 1
                    if pending_let is not None and pending_let_line is not None and pending_let_line < cursor_line0 + 1:
                        scopes[-1][pending_let[0]] = pending_let[1]
                    merged: dict[str, str] = {}
                    for sc in scopes:
                        merged.update(sc)
                    return list(merged.items())
                i = (bclose + 1) if bclose >= 0 else end_b
                continue
            i = j
            continue
        i += 1
    return []


def _extract_file_top_symbols(
    path: str,
    uri: str,
    text: str,
) -> list[tuple[str, int, str, dict[str, Any]]]:
    """Fast top-level symbol extractor for unopened workspace `.xl` files."""
    lines = _split_lines(text)
    toks = _safe_lex(text)
    try:
        prog, _ = _parse_with_recovery(text, path)
    except Exception:
        return []
    out: list[tuple[str, int, str, dict[str, Any]]] = []
    for d in prog.decls:
        if isinstance(d, xlc.Fn):
            ln, col = _find_decl_name_pos(d, toks, lines, "fn", d.name)
            out.append((d.name, 12, uri, _u16_range(lines, ln, col, col + len(d.name))))
        elif isinstance(d, xlc.StructDecl):
            ln, col = _find_decl_name_pos(d, toks, lines, "struct", d.name)
            out.append((d.name, 23, uri, _u16_range(lines, ln, col, col + len(d.name))))
        elif isinstance(d, xlc.ConstDecl):
            ln, col = _find_decl_name_pos(d, toks, lines, "const", d.name)
            out.append((d.name, 14, uri, _u16_range(lines, ln, col, col + len(d.name))))
    return out


def _infer_local_type_base(prog: xlc.Program | None, sdef: _SymDef) -> str | None:
    """Resolve inferred base type name for an unannotated `let` binding from checked AST."""
    if prog is None:
        return None
    target_line = sdef.line + 1
    for d in prog.decls:
        if not isinstance(d, xlc.Fn) or d.extern:
            continue
        d_file = getattr(d, "file", None)
        if d_file is not None and _norm_path(d_file) != sdef.file_norm:
            continue
        for st in xlc.walk_stmts(d.body):
            if not isinstance(st, xlc.Let) or st.name != sdef.name:
                continue
            st_line = getattr(st, "line", 0) or 0
            if st_line != target_line:
                continue
            if st.type_ref is not None and st.type_ref.base:
                return st.type_ref.base
            if st.expr is not None and st.expr.ty is not None and st.expr.ty.base:
                return st.expr.ty.base
    return None


def _string_token_inner_end(line_text: str, start_cp: int, fallback_len: int) -> int:
    """Find 0-based closing quote codepoint index on `line_text` starting right after opening `"`."""
    i = start_cp
    n = len(line_text)
    while i < n:
        ch = line_text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == '"':
            return i
        i += 1
    return min(n, start_cp + fallback_len)


def _compute_document_links(
    text: str,
    uri: str,
    *,
    docs: dict[str, str] | None = None,
    workspace_roots: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Emit clickable `file://` links for `import foo`, `@certified("...")`, and `@proof("...")`."""
    if not uri or not text:
        return []
    root_path = uri_to_path(uri)
    root_dir = os.path.dirname(root_path)
    root_norm = _norm_path(root_path)
    lines = _split_lines(text)
    toks = _safe_lex(text)
    if not toks:
        return []
    overlay = _build_overlay(docs)
    lib_dir = str(xlc.find_lib_dir())
    try:
        from xlc_core.paths import find_proofs_dir as _find_proofs_dir
        proofs_dir = str(_find_proofs_dir())
    except Exception:
        proofs_dir = os.path.join(ROOT, "proofs")

    def _existing_uri(candidates: list[str], *, skip_self: bool = False) -> str | None:
        seen_k: set[str] = set()
        self_uri: str | None = None
        for cand in candidates:
            norm = os.path.normpath(cand)
            nk = _norm_path(norm)
            if nk in seen_k:
                continue
            seen_k.add(nk)
            if nk in overlay:
                cand_uri = overlay[nk][0]
            elif os.path.isfile(norm):
                cand_uri = path_to_uri(norm)
            else:
                continue
            if skip_self and nk == root_norm:
                if self_uri is None:
                    self_uri = cand_uri
                continue
            return cand_uri
        return self_uri

    links: list[dict[str, Any]] = []
    seen_links: set[tuple[int, int, int, int, str]] = set()

    def _add_link(ln: int, scp: int, ecp: int, target_uri: str) -> None:
        rng = _u16_range(lines, ln, scp, ecp)
        key = (
            rng["start"]["line"],
            rng["start"]["character"],
            rng["end"]["line"],
            rng["end"]["character"],
            target_uri,
        )
        if key not in seen_links:
            seen_links.add(key)
            links.append({"range": rng, "target": target_uri})

    n = len(toks)
    i = 0
    while i < n:
        t = toks[i]
        if t.kind == "eof":
            break
        prev = toks[i - 1] if i > 0 else None
        # `import foo`
        if (
            t.kind == "id"
            and t.val == "import"
            and not (prev is not None and prev.kind == "punct" and prev.val == ".")
            and i + 1 < n
            and toks[i + 1].kind == "id"
        ):
            nt = toks[i + 1]
            rel = nt.val + ".xl"
            cands = [os.path.join(root_dir, rel), os.path.join(lib_dir, rel)]
            target_uri = _existing_uri(cands, skip_self=True)
            if target_uri:
                _add_link(nt.line - 1, nt.col - 1, nt.col - 1 + len(nt.val), target_uri)
            i += 2
            continue
        # `@certified("...")` / `@proof("...")`
        if (
            t.kind == "punct"
            and t.val == "@"
            and i + 4 < n
            and toks[i + 1].kind == "id"
            and toks[i + 1].val in ("certified", "proof")
            and toks[i + 2].kind == "punct"
            and toks[i + 2].val == "("
            and toks[i + 3].kind == "str"
            and toks[i + 4].kind == "punct"
            and toks[i + 4].val == ")"
        ):
            attr_name = toks[i + 1].val
            st = toks[i + 3]
            raw_arg = st.val.strip()
            if raw_arg:
                arg_path = raw_arg.split("#", 1)[0].strip() if attr_name == "proof" else raw_arg
                cands: list[str] = []
                if arg_path:
                    if os.path.isabs(arg_path):
                        cands.append(arg_path)
                    else:
                        base_dirs: list[str] = [root_dir]
                        for wr in (workspace_roots or []):
                            if wr and wr not in base_dirs:
                                base_dirs.append(wr)
                        if attr_name == "proof":
                            for extra in (proofs_dir, os.path.join(ROOT, "proofs")):
                                if extra and extra not in base_dirs:
                                    base_dirs.append(extra)
                        else:
                            for extra in (os.path.join(ROOT, "certs"), os.path.join(ROOT, "proofs")):
                                if extra and extra not in base_dirs:
                                    base_dirs.append(extra)
                        for bd in base_dirs:
                            cands.append(os.path.join(bd, arg_path))
                            if attr_name == "certified":
                                if not arg_path.endswith(".json"):
                                    cands.append(os.path.join(bd, arg_path + ".json"))
                                    cands.append(os.path.join(bd, arg_path + ".cert.json"))
                                cands.append(os.path.join(bd, "certs", arg_path))
                                if not arg_path.endswith(".json"):
                                    cands.append(os.path.join(bd, "certs", arg_path + ".json"))
                            else:
                                if not arg_path.endswith(".lean"):
                                    cands.append(os.path.join(bd, arg_path + ".lean"))
                                cands.append(os.path.join(bd, "proofs", arg_path))
                                if not arg_path.endswith(".lean"):
                                    cands.append(os.path.join(bd, "proofs", arg_path + ".lean"))
                target_uri = _existing_uri(cands)
                if target_uri:
                    ln = st.line - 1
                    line_text = lines[ln] if 0 <= ln < len(lines) else ""
                    start_cp = st.col
                    end_cp = _string_token_inner_end(line_text, start_cp, len(st.val))
                    if end_cp > start_cp:
                        _add_link(ln, start_cp, end_cp, target_uri)
            i += 5
            continue
        i += 1

    links.sort(key=lambda lk: (
        lk["range"]["start"]["line"],
        lk["range"]["start"]["character"],
        lk["target"],
    ))
    return links


def _find_fn_node(prog: xlc.Program | None, file_norm: str, fn_name: str) -> xlc.Fn | None:
    if prog is None:
        return None
    for d in prog.decls:
        if not isinstance(d, xlc.Fn) or d.name != fn_name:
            continue
        d_file = getattr(d, "file", None)
        if d_file is None or _norm_path(d_file) == file_norm:
            return d
    return None


def _fn_full_span(lines: list[str], toks: list[xlc.Tok], fn_node: xlc.Fn) -> tuple[int, int, int, int]:
    """Return 0-based `(start_line, start_cp, end_line, end_cp)` spanning attrs/header through closing `}`."""
    start_line = _fn_header_line(lines, fn_node)
    fn_line = max(1, getattr(fn_node, "line", 1) or 1)
    if fn_node.extern:
        el = min(max(0, fn_line - 1), max(0, len(lines) - 1))
        ec = len(lines[el]) if lines else 0
        return start_line, 0, el, ec
    n = len(toks)
    for i, t in enumerate(toks):
        if t.line < fn_line:
            continue
        if t.kind == "id" and t.val == "fn" and i + 1 < n and toks[i + 1].kind == "id" and toks[i + 1].val == fn_node.name:
            j = i + 2
            while j < n and toks[j].kind != "eof":
                if toks[j].kind == "punct" and toks[j].val == "{":
                    bclose = _match_punct(toks, j, "{", "}")
                    if bclose >= 0:
                        ct = toks[bclose]
                        return start_line, 0, max(start_line, ct.line - 1), ct.col
                    end_idx = min(_find_fn_body_end(toks, j), n - 1)
                    et = toks[max(j, end_idx - 1)]
                    return start_line, 0, max(start_line, et.line - 1), et.col - 1 + len(et.val)
                j += 1
            break
    el = min(max(start_line, fn_line - 1), max(0, len(lines) - 1))
    ec = len(lines[el]) if lines else 0
    return start_line, 0, el, ec


def _make_call_hierarchy_item(
    fn_node: xlc.Fn,
    uri: str,
    lines: list[str],
    toks: list[xlc.Tok],
    ck: xlc.Checker | None = None,
) -> dict[str, Any]:
    sel_ln, sel_col = _find_decl_name_pos(fn_node, toks, lines, "fn", fn_node.name)
    sel_rng = _u16_range(lines, sel_ln, sel_col, sel_col + len(fn_node.name))
    sl, sc, el, ec = _fn_full_span(lines, toks, fn_node)
    full_rng = _u16_span(lines, sl, sc, el, ec)
    # Guarantee LSP invariant: range contains selectionRange
    if (full_rng["start"]["line"], full_rng["start"]["character"]) > (sel_rng["start"]["line"], sel_rng["start"]["character"]):
        full_rng["start"] = dict(sel_rng["start"])
    if (full_rng["end"]["line"], full_rng["end"]["character"]) < (sel_rng["end"]["line"], sel_rng["end"]["character"]):
        full_rng["end"] = dict(sel_rng["end"])
    if ck is not None and fn_node.name in ck.fns:
        params, ret = ck.fns[fn_node.name]
        sig = f"fn {fn_node.name}(" + ", ".join(f"{n}: {t}" for n, t in params) + f") -> {ret}"
    else:
        sig = f"fn {fn_node.name}(" + ", ".join(f"{p.name}: {_fmt_tr(p.type_ref)}" for p in fn_node.params) + f") -> {_fmt_tr(fn_node.ret)}"
    return {
        "name": fn_node.name,
        "kind": 12,
        "detail": sig,
        "uri": uri,
        "range": full_rng,
        "selectionRange": sel_rng,
        "data": {"uri": uri, "name": fn_node.name},
    }


def _iter_fn_call_nodes(fn_node: xlc.Fn):
    """Yield every `xlc.Call` AST node inside `fn_node.body`."""
    if fn_node.extern or fn_node.body is None:
        return
    for st in xlc.walk_stmts(fn_node.body):
        exprs: list[Any] = []
        if isinstance(st, xlc.Let) and st.expr is not None:
            exprs.append(st.expr)
        elif isinstance(st, xlc.Assign):
            exprs.append(st.target)
            exprs.append(st.expr)
        elif isinstance(st, xlc.Return) and st.expr is not None:
            exprs.append(st.expr)
        elif isinstance(st, xlc.ExprStmt):
            exprs.append(st.expr)
        elif isinstance(st, xlc.For):
            exprs.append(st.start)
            exprs.append(st.end)
        elif isinstance(st, (xlc.While, xlc.If)):
            exprs.append(st.cond)
        for root_expr in exprs:
            for sub in _walk_exprs(root_expr):
                if isinstance(sub, xlc.Call):
                    yield sub


class Server:
    def __init__(self) -> None:
        self.docs: dict[str, str] = {}
        self.doc_versions: dict[str, int] = {}
        self._cache: dict[str, _CacheEntry] = {}
        self.workspace_roots: list[str] = []
        self._ws_sym_cache: dict[str, tuple[int, int, list[tuple[str, int, str, dict[str, Any]]]]] = {}
        self.shutdown_seen = False
        self.exit_code = 0

    def _set_workspace_roots(self, params: dict[str, Any]) -> None:
        roots: list[str] = []
        seen: set[str] = set()

        def _add_path(p: str) -> None:
            ap = os.path.abspath(p)
            nk = _norm_path(ap)
            if nk not in seen:
                seen.add(nk)
                roots.append(ap)

        def _add_uri(u: Any) -> None:
            if isinstance(u, str) and u:
                _add_path(uri_to_path(u))

        ws_folders = params.get("workspaceFolders")
        if isinstance(ws_folders, list):
            for folder in ws_folders:
                if isinstance(folder, dict):
                    _add_uri(folder.get("uri"))
        _add_uri(params.get("rootUri"))
        root_path = params.get("rootPath")
        if isinstance(root_path, str) and root_path:
            _add_path(root_path)
        self.workspace_roots = roots

    def _update_workspace_folders(self, params: dict[str, Any]) -> None:
        ev = params.get("event")
        if not isinstance(ev, dict):
            return
        removed = {
            _norm_path(os.path.abspath(uri_to_path(f["uri"])))
            for f in (ev.get("removed") or [])
            if isinstance(f, dict) and isinstance(f.get("uri"), str) and f.get("uri")
        }
        roots = [r for r in self.workspace_roots if _norm_path(r) not in removed]
        seen = {_norm_path(r) for r in roots}
        for f in (ev.get("added") or []):
            if isinstance(f, dict) and isinstance(f.get("uri"), str) and f.get("uri"):
                ap = os.path.abspath(uri_to_path(f["uri"]))
                nk = _norm_path(ap)
                if nk not in seen:
                    seen.add(nk)
                    roots.append(ap)
        self.workspace_roots = roots

    def _deps_digest(self) -> str:
        items = sorted((_norm_path(uri_to_path(u)), _sha256(t)) for u, t in self.docs.items())
        h = hashlib.sha256()
        for p, d in items:
            h.update(p.encode("utf-8", errors="surrogatepass"))
            h.update(b"\0")
            h.update(d.encode("ascii"))
            h.update(b"\n")
        return h.hexdigest()

    def _get_doc_index(self, uri: str) -> _CacheEntry:
        text = self.docs.get(uri, "")
        ver = self.doc_versions.get(uri)
        thash = _sha256(text)
        ddigest = self._deps_digest()
        key = _norm_path(uri_to_path(uri))
        cached = self._cache.get(key)
        if cached and cached.text_hash == thash and cached.version == ver and cached.deps_digest == ddigest:
            return cached
        index, prog, ck = _index_doc(text, uri, docs=self.docs)
        entry = _CacheEntry(version=ver, text_hash=thash, deps_digest=ddigest, index=index, prog=prog, ck=ck)
        self._cache[key] = entry
        return entry

    def _index_open_dependents(self, target_key: tuple[Any, ...], base_index: _DocIndex) -> list[_SymRef]:
        """Collect refs for top-level symbols across base_index and any other open docs importing the target."""
        refs = list(base_index.refs_by_key.get(target_key, []))
        seen = {(r.file_norm, r.line, r.col) for r in refs}
        if target_key[0] != "top":
            return refs
        for open_uri in list(self.docs.keys()):
            open_norm = _norm_path(uri_to_path(open_uri))
            if open_norm in base_index.file_lines:
                continue
            entry = self._get_doc_index(open_uri)
            for r in entry.index.refs_by_key.get(target_key, []):
                rk = (r.file_norm, r.line, r.col)
                if rk not in seen:
                    seen.add(rk)
                    refs.append(r)
                    base_index.file_lines.setdefault(r.file_norm, entry.index.file_lines.get(r.file_norm, []))
        return refs

    def _resolve_at_pos(self, uri: str, pos: dict[str, Any]) -> tuple[_CacheEntry, _SymRef, _SymDef] | None:
        entry = self._get_doc_index(uri)
        text = self.docs.get(uri, "")
        lines = _split_lines(text)
        line = int(pos["line"])
        if line < 0 or line >= len(lines):
            return None
        cp_col = utf16_to_cp(lines[line], int(pos["character"]))
        fn = _norm_path(uri_to_path(uri))
        ref = _find_ref_at(entry.index, fn, line, cp_col)
        if ref is None:
            return None
        sdef = entry.index.defs_by_key.get(ref.key)
        if sdef is None:
            return None
        return entry, ref, sdef

    def publish(self, uri: str) -> None:
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
              "params": {"uri": uri, "diagnostics": diagnose(self.docs.get(uri, ""), uri, docs=self.docs)}})

    def _hover(self, params: dict) -> dict | None:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        text = self.docs.get(uri, "")
        word, is_attr = word_at(text, pos["line"], pos["character"], is_utf16=True)
        if not word:
            return None
        if is_attr and word in _ATTR_DOCS:
            return {"contents": {"kind": "markdown", "value": f"**`@{word}`** — {_ATTR_DOCS[word]}"}}
        if word in _BUILTIN_DOCS:
            return {"contents": {"kind": "markdown", "value": f"```xl\n{_BUILTIN_DOCS[word]}\n```"}}
        resolved = self._resolve_at_pos(uri, pos)
        if resolved is not None:
            _, _, sdef = resolved
            return {"contents": {"kind": "markdown", "value": f"```xl\n{sdef.detail}\n```"}}
        entry = self._get_doc_index(uri)
        if word in entry.index.top:
            return {"contents": {"kind": "markdown", "value": f"```xl\n{entry.index.top[word]['detail']}\n```"}}
        return None

    def _completion(self, params: dict) -> dict:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        text = self.docs.get(uri, "")
        lines = _split_lines(text)
        ln = lines[pos["line"]] if 0 <= pos["line"] < len(lines) else ""
        ch = utf16_to_cp(ln, pos["character"])
        before = ln[:ch]
        if re.search(r"@[A-Za-z0-9_]*$", before):
            items = [
                {"label": attr, "kind": 14, "detail": _ATTR_DOCS.get(attr, "XL attribute")}
                for attr in sorted(xlc.ATTRS)
            ]
            return {"isIncomplete": False, "items": items}
        mdot = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\.[A-Za-z0-9_]*$", before)
        if mdot:
            var_name = mdot.group(1)
            entry = self._get_doc_index(uri)
            fitems = _field_completions_for_var(text, uri, pos["line"], var_name, index=entry.index, docs=self.docs)
            if not fitems:
                cleaned_lines = list(lines)
                cleaned_lines[pos["line"]] = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\.[A-Za-z0-9_]*$", "", before) + ln[ch:]
                fitems = _field_completions_for_var("\n".join(cleaned_lines), uri, pos["line"], var_name, docs=self.docs)
            return {"isIncomplete": False, "items": fitems}
        items: list[dict[str, Any]] = []
        entry = self._get_doc_index(uri)
        local_names: set[str] = set()
        for lname, ldetail in _collect_in_scope_locals(text, int(pos["line"]), ch, index=entry.index):
            local_names.add(lname)
            items.append({"label": lname, "kind": 6, "detail": ldetail})
        for kw in sorted(xlc.KEYWORDS):
            items.append({"label": kw, "kind": 14, "detail": "keyword"})
        for bt in sorted(xlc.BASE_TYPES):
            items.append({"label": bt, "kind": 25, "detail": "type"})
        for vt in ("view1d<f32>", "view1d<f64>", "view2d<f32>", "view2d<f64>"):
            items.append({"label": vt, "kind": 25, "detail": "dynamic strided view type"})
        for fn in _ALL_BUILTINS:
            items.append({"label": fn, "kind": 3, "detail": _BUILTIN_DOCS.get(fn, "XL builtin")})
        for name, info in entry.index.top.items():
            if name not in local_names:
                items.append({"label": name, "kind": info["kind"], "detail": info["detail"]})
        return {"isIncomplete": False, "items": items}

    def _definition(self, params: dict) -> dict | None:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        resolved = self._resolve_at_pos(uri, pos)
        if resolved is not None:
            entry, _, sdef = resolved
            lines = entry.index.file_lines.get(sdef.file_norm) or _split_lines(self.docs.get(sdef.uri, ""))
            return {
                "uri": sdef.uri,
                "range": _u16_range(lines, sdef.line, sdef.col, sdef.col + len(sdef.name)),
            }
        text = self.docs.get(uri, "")
        word, _ = word_at(text, pos["line"], pos["character"], is_utf16=True)
        if not word:
            return None
        entry = self._get_doc_index(uri)
        info = entry.index.top.get(word)
        if info is None:
            return None
        fn = _norm_path(uri_to_path(info["uri"]))
        lines = entry.index.file_lines.get(fn) or _split_lines(self.docs.get(info["uri"], ""))
        return {
            "uri": info["uri"],
            "range": _u16_range(lines, info["line"], info["col"], info["col"] + len(word)),
        }

    def _document_symbols(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        entry = self._get_doc_index(uri)
        lines = _split_lines(self.docs.get(uri, ""))
        out = []
        for sdef in entry.index.local_top_list:
            out.append({
                "name": sdef.name,
                "kind": sdef.kind,
                "location": {
                    "uri": sdef.uri,
                    "range": _u16_range(lines, sdef.line, sdef.col, sdef.col + len(sdef.name)),
                },
            })
        return out

    def _references(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        include_decl = bool((params.get("context") or {}).get("includeDeclaration", True))
        resolved = self._resolve_at_pos(uri, pos)
        if resolved is None:
            return []
        entry, _, sdef = resolved
        refs = self._index_open_dependents(sdef.key, entry.index)
        out: list[dict] = []
        for r in sorted(refs, key=lambda x: (x.uri, x.line, x.col)):
            if not include_decl and r.is_decl:
                continue
            lines = entry.index.file_lines.get(r.file_norm) or _split_lines(self.docs.get(r.uri, ""))
            out.append({
                "uri": r.uri,
                "range": _u16_range(lines, r.line, r.col, r.col + r.length),
            })
        return out

    def _prepare_rename(self, params: dict) -> dict | None:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        resolved = self._resolve_at_pos(uri, pos)
        if resolved is None:
            return None
        entry, ref, sdef = resolved
        if not sdef.renamable or sdef.name in _RESERVED_NON_RENAME:
            return None
        lines = entry.index.file_lines.get(ref.file_norm) or _split_lines(self.docs.get(uri, ""))
        return {
            "range": _u16_range(lines, ref.line, ref.col, ref.col + ref.length),
            "placeholder": sdef.name,
        }

    def _rename(self, params: dict) -> dict:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        new_name = str(params.get("newName", ""))
        if not _IDENT_RE.match(new_name) or new_name in _RESERVED_NON_RENAME:
            raise _LspError(-32602, f"invalid identifier for rename: {new_name!r}")
        resolved = self._resolve_at_pos(uri, pos)
        if resolved is None:
            raise _LspError(-32602, "symbol cannot be renamed")
        entry, _, sdef = resolved
        if not sdef.renamable or sdef.name in _RESERVED_NON_RENAME:
            raise _LspError(-32602, f"cannot rename reserved symbol {sdef.name!r}")
        refs = self._index_open_dependents(sdef.key, entry.index)
        changes: dict[str, list[dict[str, Any]]] = {}
        seen: set[tuple[str, int, int, int]] = set()
        for r in sorted(refs, key=lambda x: (x.uri, x.line, x.col)):
            lines = entry.index.file_lines.get(r.file_norm) or _split_lines(self.docs.get(r.uri, ""))
            rng = _u16_range(lines, r.line, r.col, r.col + r.length)
            dedup = (r.uri, rng["start"]["line"], rng["start"]["character"], rng["end"]["character"])
            if dedup in seen:
                continue
            seen.add(dedup)
            changes.setdefault(r.uri, []).append({"range": rng, "newText": new_name})
        return {"changes": changes}

    def _signature_help(self, params: dict) -> dict | None:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        text = self.docs.get(uri, "")
        ctx = _find_call_context(text, pos["line"], pos["character"])
        if ctx is None:
            return None
        callee, active_param = ctx
        label = ""
        param_labels: list[str] = []
        doc_text = ""
        if callee in _BUILTIN_DOCS:
            label, param_labels, doc_text = _parse_sig_doc(_BUILTIN_DOCS[callee])
        else:
            entry = self._get_doc_index(uri)
            fdef = entry.index.top_fn_defs.get(callee)
            if fdef is None:
                return None
            label, param_labels, _ = _parse_sig_doc(fdef.detail)
        sig: dict[str, Any] = {
            "label": label,
            "parameters": [{"label": p} for p in param_labels],
        }
        if doc_text:
            sig["documentation"] = {"kind": "markdown", "value": doc_text}
        return {
            "signatures": [sig],
            "activeSignature": 0,
            "activeParameter": min(active_param, max(0, len(param_labels) - 1)) if param_labels else 0,
        }

    def _formatting(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        opts = params.get("options") or {}
        tab_size = int(opts.get("tabSize", 2))
        insert_spaces = bool(opts.get("insertSpaces", True))
        text = self.docs.get(uri, "")
        formatted = format_document(text, tab_size=tab_size, insert_spaces=insert_spaces)
        if formatted == text:
            return []
        lines = _split_lines(text)
        end_line = len(lines) - 1
        end_char = cp_to_utf16(lines[end_line], len(lines[end_line]))
        return [{
            "range": {"start": {"line": 0, "character": 0}, "end": {"line": end_line, "character": end_char}},
            "newText": formatted,
        }]

    def _code_actions(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        req_range = params.get("range") or {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 0}}
        diags = (params.get("context") or {}).get("diagnostics") or []
        text = self.docs.get(uri, "")
        lines = _split_lines(text)
        actions: list[dict[str, Any]] = []
        entry = self._get_doc_index(uri)
        root_norm = _norm_path(uri_to_path(uri))

        # 1. Diagnostic-driven quick-fixes (remove unknown or violating @attr)
        for diag in diags:
            msg = str(diag.get("message", ""))
            d_rng = diag.get("range") or req_range
            d_line = int(d_rng["start"]["line"])
            m_unk = re.search(r"unknown attribute @([A-Za-z_][A-Za-z0-9_]*)", msg)
            if m_unk:
                attr = m_unk.group(1)
                edit = _remove_attr_edit(lines, d_line, attr)
                if edit:
                    actions.append({
                        "title": f"Remove unknown attribute @{attr}",
                        "kind": "quickfix",
                        "diagnostics": [diag],
                        "edit": {"changes": {uri: [edit]}},
                    })
                continue
            m_viol = re.search(r"@(pure|no_alloc|no_io) function '([^']+)' cannot call", msg)
            if m_viol:
                attr, fname = m_viol.group(1), m_viol.group(2)
                # Search up from fn declaration line (or diag line) for @<attr>
                search_start = d_line
                fdef = entry.index.top_fn_defs.get(fname)
                if fdef is not None and fdef.file_norm == root_norm:
                    search_start = fdef.line
                edit = None
                for li in range(search_start, max(-1, search_start - 10), -1):
                    edit = _remove_attr_edit(lines, li, attr)
                    if edit:
                        break
                if edit:
                    actions.append({
                        "title": f"Remove @{attr} from '{fname}'",
                        "kind": "quickfix",
                        "diagnostics": [diag],
                        "edit": {"changes": {uri: [edit]}},
                    })

        # 2. Inferred purity/capability attribute suggestions from Checker.fn_effects
        prog, ck = entry.prog, entry.ck
        if prog is not None and ck is not None and hasattr(ck, "fn_effects"):
            for d in prog.decls:
                if not isinstance(d, xlc.Fn) or d.extern or "prop" in d.attrs:
                    continue
                loc_file = getattr(d, "file", None) or uri_to_path(uri)
                if _norm_path(loc_file) != root_norm:
                    continue
                eff = ck.fn_effects.get(d.name)
                if not eff:
                    continue
                fn_def = entry.index.top_fn_defs.get(d.name)
                fn_line = fn_def.line if fn_def else max(0, (getattr(d, "line", 1) or 1) - 1)
                fn_col = fn_def.col if fn_def else 0
                fn_rng = _u16_range(lines, fn_line, 0, max(1, fn_col + len(d.name)))
                if not _ranges_overlap(req_range, fn_rng):
                    continue
                insert_line = max(0, (getattr(d, "line", 1) or 1) - 1)
                # Prefer placing above the fn declaration line
                if fn_def and fn_def.line < insert_line:
                    insert_line = fn_def.line
                lead_ws = re.match(r"[ \t]*", lines[insert_line]).group(0) if 0 <= insert_line < len(lines) else ""
                suggestions: list[tuple[str, bool]] = [
                    ("pure", bool(eff.get("inferred_pure"))),
                    ("no_alloc", bool(eff.get("inferred_zero_alloc"))),
                    ("no_io", bool(eff.get("inferred_zero_io"))),
                ]
                for attr, ok in suggestions:
                    if ok and attr not in d.attrs:
                        actions.append({
                            "title": f"Add @{attr} to '{d.name}'",
                            "kind": "quickfix",
                            "edit": {
                                "changes": {
                                    uri: [{
                                        "range": {
                                            "start": {"line": insert_line, "character": 0},
                                            "end": {"line": insert_line, "character": 0},
                                        },
                                        "newText": f"{lead_ws}@{attr}\n",
                                    }]
                                }
                            },
                        })
        return actions

    def _semantic_tokens_full(self, params: dict) -> dict:
        uri = params["textDocument"]["uri"]
        text = self.docs.get(uri, "")
        entry = self._get_doc_index(uri)
        return {"data": _compute_semantic_tokens(text, uri, entry.index)}

    def _inlay_hints(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        req_range = params.get("range")
        text = self.docs.get(uri, "")
        entry = self._get_doc_index(uri)
        return _compute_inlay_hints(text, uri, entry.index, req_range=req_range)

    def _folding_ranges(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        text = self.docs.get(uri, "")
        return _compute_folding_ranges(text)

    def _document_highlight(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        resolved = self._resolve_at_pos(uri, pos)
        if resolved is None:
            return []
        entry, _, sdef = resolved
        root_norm = _norm_path(uri_to_path(uri))
        lines = entry.index.file_lines.get(root_norm) or _split_lines(self.docs.get(uri, ""))
        refs = [r for r in entry.index.refs_by_key.get(sdef.key, []) if r.file_norm == root_norm]
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, int, int]] = set()
        for r in sorted(refs, key=lambda x: (x.line, x.col)):
            rng = _u16_range(lines, r.line, r.col, r.col + r.length)
            dedup = (rng["start"]["line"], rng["start"]["character"], rng["end"]["character"])
            if dedup in seen:
                continue
            seen.add(dedup)
            out.append({
                "range": rng,
                "kind": 3 if (r.is_decl or r.is_write) else 2,
            })
        return out

    def _selection_range(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        positions = params.get("positions") or []
        text = self.docs.get(uri, "")
        return _compute_selection_ranges(text, positions)

    def _code_lens(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        text = self.docs.get(uri, "")
        entry = self._get_doc_index(uri)
        return _compute_code_lens(text, uri, entry.index)

    def _workspace_symbols(self, params: dict) -> list[dict]:
        query = str(params.get("query") or "").strip().lower()
        results: list[dict[str, Any]] = []
        seen_files: set[str] = set()
        seen_entries: set[tuple[str, int, int, str]] = set()

        def _maybe_add(name: str, kind: int, uri: str, rng: dict[str, Any]) -> None:
            if query and query not in name.lower():
                return
            ek = (uri, rng["start"]["line"], rng["start"]["character"], name)
            if ek in seen_entries:
                return
            seen_entries.add(ek)
            results.append({
                "name": name,
                "kind": kind,
                "location": {"uri": uri, "range": rng},
            })

        # 1. Open documents (unsaved overlay takes precedence over disk)
        for uri in sorted(self.docs.keys()):
            norm = _norm_path(uri_to_path(uri))
            seen_files.add(norm)
            entry = self._get_doc_index(uri)
            lines = _split_lines(self.docs.get(uri, ""))
            for sdef in entry.index.local_top_list:
                rng = _u16_range(lines, sdef.line, sdef.col, sdef.col + len(sdef.name))
                _maybe_add(sdef.name, sdef.kind, sdef.uri, rng)

        # 2. Bounded workspace walk (<= 256 unopened `.xl` files)
        scanned = 0
        for root_dir in self.workspace_roots:
            if scanned >= _WS_MAX_FILES:
                break
            if not os.path.isdir(root_dir):
                continue
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames[:] = sorted(d for d in dirnames if d not in _WS_SKIP_DIRS)
                for fname in sorted(filenames):
                    if not fname.endswith(".xl"):
                        continue
                    if scanned >= _WS_MAX_FILES:
                        break
                    fpath = os.path.join(dirpath, fname)
                    fnorm = _norm_path(fpath)
                    if fnorm in seen_files:
                        continue
                    seen_files.add(fnorm)
                    scanned += 1
                    try:
                        st = os.stat(fpath)
                    except OSError:
                        continue
                    if st.st_size > _WS_MAX_FILE_BYTES:
                        continue
                    cached = self._ws_sym_cache.get(fnorm)
                    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                        file_syms = cached[2]
                    else:
                        try:
                            src = Path(fpath).read_text(encoding="utf-8")
                        except (OSError, UnicodeDecodeError):
                            continue
                        file_syms = _extract_file_top_symbols(fpath, path_to_uri(fpath), src)
                        self._ws_sym_cache[fnorm] = (st.st_mtime_ns, st.st_size, file_syms)
                    for sname, skind, suri, srng in file_syms:
                        _maybe_add(sname, skind, suri, srng)
                if scanned >= _WS_MAX_FILES:
                    break

        results.sort(key=lambda r: (
            r["name"].lower(),
            r["location"]["uri"],
            r["location"]["range"]["start"]["line"],
            r["location"]["range"]["start"]["character"],
        ))
        return results

    def _type_definition(self, params: dict) -> dict | None:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        entry = self._get_doc_index(uri)
        resolved = self._resolve_at_pos(uri, pos)
        type_name: str | None = None
        if resolved is not None:
            entry, _, sdef = resolved
            if sdef.role == "struct" or sdef.kind == 23:
                lines = entry.index.file_lines.get(sdef.file_norm) or _split_lines(self.docs.get(sdef.uri, ""))
                return {
                    "uri": sdef.uri,
                    "range": _u16_range(lines, sdef.line, sdef.col, sdef.col + len(sdef.name)),
                }
            type_name = sdef.var_type
            if not type_name and sdef.role == "local":
                type_name = _infer_local_type_base(entry.prog, sdef)
            if not type_name and sdef.role == "field" and entry.ck is not None:
                sname = sdef.key[1] if len(sdef.key) > 1 else ""
                fmap = entry.ck.structs.get(sname) or {}
                fty = fmap.get(sdef.name)
                if fty is not None:
                    type_name = getattr(fty, "base", None) or str(fty).lstrip("&").split("[", 1)[0]
        else:
            text = self.docs.get(uri, "")
            word, _ = word_at(text, pos["line"], pos["character"], is_utf16=True)
            if word and word in entry.index.top_struct_defs:
                type_name = word
        if not type_name:
            return None
        target = entry.index.top_struct_defs.get(type_name)
        if target is None:
            return None
        lines = entry.index.file_lines.get(target.file_norm) or _split_lines(self.docs.get(target.uri, ""))
        return {
            "uri": target.uri,
            "range": _u16_range(lines, target.line, target.col, target.col + len(target.name)),
        }

    def _document_link(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        text = self.docs.get(uri, "")
        if not uri or not text:
            return []
        return _compute_document_links(
            text, uri, docs=self.docs, workspace_roots=self.workspace_roots,
        )

    def _load_file_for_call_hierarchy(
        self,
        file_uri: str,
        file_norm: str,
        fallback_index: _DocIndex | None = None,
    ) -> tuple[str, xlc.Program | None, list[str], list[xlc.Tok], xlc.Checker | None]:
        for open_uri in self.docs:
            if _norm_path(uri_to_path(open_uri)) == file_norm:
                entry = self._get_doc_index(open_uri)
                src = self.docs.get(open_uri, "")
                return open_uri, entry.prog, _split_lines(src), _safe_lex(src), entry.ck
        if fallback_index is not None and file_norm in fallback_index.file_lines:
            lines = fallback_index.file_lines[file_norm]
            src = "\n".join(lines)
            return file_uri, fallback_index.prog, lines, _safe_lex(src), fallback_index.ck
        fpath = uri_to_path(file_uri)
        if os.path.isfile(fpath):
            try:
                src = Path(fpath).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return file_uri, None, [], [], None
            prog, _ = _parse_with_recovery(src, fpath)
            ck: xlc.Checker | None = None
            try:
                ck = xlc.Checker(prog)
                ck.check_all()
            except Exception:
                pass
            return file_uri, prog, _split_lines(src), _safe_lex(src), ck
        return file_uri, None, [], [], None

    def _prepare_call_hierarchy(self, params: dict) -> list[dict] | None:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        resolved = self._resolve_at_pos(uri, pos)
        sdef: _SymDef | None = None
        entry: _CacheEntry | None = None
        if resolved is not None:
            entry, _, cand = resolved
            if cand.role == "fn" or cand.kind == 12:
                sdef = cand
        else:
            text = self.docs.get(uri, "")
            word, _ = word_at(text, pos["line"], pos["character"], is_utf16=True)
            if word:
                entry = self._get_doc_index(uri)
                sdef = entry.index.top_fn_defs.get(word)
        if sdef is None or entry is None:
            return None
        def_uri, def_prog, def_lines, def_toks, def_ck = self._load_file_for_call_hierarchy(
            sdef.uri, sdef.file_norm, fallback_index=entry.index,
        )
        fn_node = _find_fn_node(def_prog, sdef.file_norm, sdef.name)
        if fn_node is not None:
            return [_make_call_hierarchy_item(fn_node, def_uri, def_lines, def_toks, ck=def_ck)]
        # Fallback if AST recovery omitted node body
        lines = def_lines or entry.index.file_lines.get(sdef.file_norm) or _split_lines(self.docs.get(sdef.uri, ""))
        sel_rng = _u16_range(lines, sdef.line, sdef.col, sdef.col + len(sdef.name))
        return [{
            "name": sdef.name,
            "kind": 12,
            "detail": sdef.detail,
            "uri": sdef.uri,
            "range": sel_rng,
            "selectionRange": sel_rng,
            "data": {"uri": sdef.uri, "name": sdef.name},
        }]

    def _call_hierarchy_outgoing(self, params: dict) -> list[dict]:
        item = params.get("item")
        if not isinstance(item, dict):
            return []
        data = item.get("data") if isinstance(item.get("data"), dict) else {}
        target_name = str(data.get("name") or item.get("name") or "")
        target_uri = str(data.get("uri") or item.get("uri") or "")
        if not target_name or not target_uri:
            return []
        target_norm = _norm_path(uri_to_path(target_uri))
        entry_index: _DocIndex | None = None
        caller_prog: xlc.Program | None = None
        caller_lines: list[str] = []
        caller_ck: xlc.Checker | None = None
        open_match: str | None = None
        for open_uri in self.docs:
            if _norm_path(uri_to_path(open_uri)) == target_norm:
                open_match = open_uri
                break
        if open_match is not None:
            entry = self._get_doc_index(open_match)
            entry_index = entry.index
            caller_prog = entry.prog
            caller_lines = _split_lines(self.docs.get(open_match, ""))
            caller_ck = entry.ck
        else:
            fpath = uri_to_path(target_uri)
            if not os.path.isfile(fpath):
                return []
            try:
                src = Path(fpath).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return []
            entry_index, caller_prog, caller_ck = _index_doc(src, target_uri, docs=self.docs)
            caller_lines = _split_lines(src)
        caller_fn = _find_fn_node(caller_prog, target_norm, target_name)
        if caller_fn is None or caller_fn.extern:
            return []
        grouped: dict[str, list[dict[str, Any]]] = {}
        seen_ranges: dict[str, set[tuple[int, int, int]]] = {}
        for call in _iter_fn_call_nodes(caller_fn):
            if call.name not in entry_index.top_fn_defs:
                continue
            ln = max(0, (call.line or 1) - 1)
            cp = max(0, (call.col or 1) - 1)
            rng = _u16_range(caller_lines, ln, cp, cp + len(call.name))
            rk = (rng["start"]["line"], rng["start"]["character"], rng["end"]["character"])
            sbucket = seen_ranges.setdefault(call.name, set())
            if rk in sbucket:
                continue
            sbucket.add(rk)
            grouped.setdefault(call.name, []).append(rng)
        out: list[dict[str, Any]] = []
        for callee_name, from_ranges in grouped.items():
            cdef = entry_index.top_fn_defs.get(callee_name)
            if cdef is None:
                continue
            def_uri, def_prog, def_lines, def_toks, def_ck = self._load_file_for_call_hierarchy(
                cdef.uri, cdef.file_norm, fallback_index=entry_index,
            )
            callee_fn = _find_fn_node(def_prog, cdef.file_norm, callee_name)
            if callee_fn is not None:
                to_item = _make_call_hierarchy_item(callee_fn, def_uri, def_lines, def_toks, ck=def_ck or caller_ck)
            else:
                lines = def_lines or entry_index.file_lines.get(cdef.file_norm) or caller_lines
                sel_rng = _u16_range(lines, cdef.line, cdef.col, cdef.col + len(cdef.name))
                to_item = {
                    "name": cdef.name,
                    "kind": 12,
                    "detail": cdef.detail,
                    "uri": cdef.uri,
                    "range": sel_rng,
                    "selectionRange": sel_rng,
                    "data": {"uri": cdef.uri, "name": cdef.name},
                }
            from_ranges.sort(key=lambda r: (r["start"]["line"], r["start"]["character"]))
            out.append({"to": to_item, "fromRanges": from_ranges})
        out.sort(key=lambda c: (
            c["to"]["uri"],
            c["to"]["selectionRange"]["start"]["line"],
            c["to"]["name"],
        ))
        return out

    def _call_hierarchy_incoming(self, params: dict) -> list[dict]:
        item = params.get("item")
        if not isinstance(item, dict):
            return []
        data = item.get("data") if isinstance(item.get("data"), dict) else {}
        target_name = str(data.get("name") or item.get("name") or "")
        target_uri = str(data.get("uri") or item.get("uri") or "")
        if not target_name or not target_uri:
            return []
        target_norm = _norm_path(uri_to_path(target_uri))
        visited: set[str] = set()
        results: list[dict[str, Any]] = []
        seen_callers: set[tuple[str, int, int, str]] = set()

        def _scan_program(
            furi: str,
            fnorm: str,
            prog: xlc.Program | None,
            lines: list[str],
            toks: list[xlc.Tok],
            ck: xlc.Checker | None,
        ) -> None:
            if prog is None:
                return
            for d in prog.decls:
                if not isinstance(d, xlc.Fn) or d.extern:
                    continue
                d_file = getattr(d, "file", None)
                if d_file is not None and _norm_path(d_file) != fnorm:
                    continue
                call_ranges: list[dict[str, Any]] = []
                seen_r: set[tuple[int, int, int]] = set()
                for call in _iter_fn_call_nodes(d):
                    if call.name != target_name:
                        continue
                    ln = max(0, (call.line or 1) - 1)
                    cp = max(0, (call.col or 1) - 1)
                    rng = _u16_range(lines, ln, cp, cp + len(call.name))
                    rk = (rng["start"]["line"], rng["start"]["character"], rng["end"]["character"])
                    if rk not in seen_r:
                        seen_r.add(rk)
                        call_ranges.append(rng)
                if not call_ranges:
                    continue
                call_ranges.sort(key=lambda r: (r["start"]["line"], r["start"]["character"]))
                from_item = _make_call_hierarchy_item(d, furi, lines, toks, ck=ck)
                ckey = (
                    from_item["uri"],
                    from_item["selectionRange"]["start"]["line"],
                    from_item["selectionRange"]["start"]["character"],
                    from_item["name"],
                )
                if ckey in seen_callers:
                    continue
                seen_callers.add(ckey)
                results.append({"from": from_item, "fromRanges": call_ranges})

        # 1. Open documents (unsaved buffers take precedence)
        for open_uri in sorted(self.docs.keys()):
            open_norm = _norm_path(uri_to_path(open_uri))
            visited.add(open_norm)
            entry = self._get_doc_index(open_uri)
            if open_norm != target_norm:
                resolved_fn = entry.index.top_fn_defs.get(target_name)
                if resolved_fn is None or resolved_fn.file_norm != target_norm:
                    continue
            src = self.docs.get(open_uri, "")
            _scan_program(open_uri, open_norm, entry.prog, _split_lines(src), _safe_lex(src), entry.ck)

        # 2. Target file on disk (if unopened)
        if target_norm not in visited:
            tpath = uri_to_path(target_uri)
            if os.path.isfile(tpath):
                visited.add(target_norm)
                try:
                    tsrc = Path(tpath).read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    tsrc = ""
                if tsrc and target_name in tsrc:
                    tprog, _ = _parse_with_recovery(tsrc, tpath)
                    _scan_program(target_uri, target_norm, tprog, _split_lines(tsrc), _safe_lex(tsrc), None)

        # 3. Bounded unopened workspace `.xl` files
        scanned = 0
        for root_dir in self.workspace_roots:
            if scanned >= _WS_MAX_FILES or not os.path.isdir(root_dir):
                continue
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames[:] = sorted(d for d in dirnames if d not in _WS_SKIP_DIRS)
                for fname in sorted(filenames):
                    if not fname.endswith(".xl"):
                        continue
                    if scanned >= _WS_MAX_FILES:
                        break
                    fpath = os.path.join(dirpath, fname)
                    fnorm = _norm_path(fpath)
                    if fnorm in visited:
                        continue
                    visited.add(fnorm)
                    scanned += 1
                    try:
                        st = os.stat(fpath)
                    except OSError:
                        continue
                    if st.st_size > _WS_MAX_FILE_BYTES:
                        continue
                    try:
                        src = Path(fpath).read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        continue
                    if target_name not in src:
                        continue
                    furi = path_to_uri(fpath)
                    fidx, fprog, fck = _index_doc(src, furi, docs=self.docs)
                    resolved_fn = fidx.top_fn_defs.get(target_name)
                    if resolved_fn is None or resolved_fn.file_norm != target_norm:
                        continue
                    _scan_program(furi, fnorm, fprog, _split_lines(src), _safe_lex(src), fck)
                if scanned >= _WS_MAX_FILES:
                    break

        results.sort(key=lambda c: (
            c["from"]["uri"],
            c["from"]["selectionRange"]["start"]["line"],
            c["from"]["name"],
        ))
        return results

    def handle(self, msg: dict) -> bool:
        """Return False to stop the loop."""
        method = msg.get("method")
        params = msg.get("params") or {}
        req_id = msg.get("id")
        try:
            if method == "initialize":
                self._set_workspace_roots(params)
                send({"jsonrpc": "2.0", "id": req_id, "result": {
                    "capabilities": {
                        "textDocumentSync": 1,  # full
                        "positionEncoding": "utf-16",
                        "hoverProvider": True,
                        "completionProvider": {"triggerCharacters": ["@", "."]},
                        "definitionProvider": True,
                        "documentSymbolProvider": True,
                        "referencesProvider": True,
                        "renameProvider": {"prepareProvider": True},
                        "signatureHelpProvider": {"triggerCharacters": ["(", ","]},
                        "documentFormattingProvider": True,
                        "codeActionProvider": {"codeActionKinds": ["quickfix"]},
                        "semanticTokensProvider": {
                            "legend": {
                                "tokenTypes": list(_SEMANTIC_TOKEN_TYPES),
                                "tokenModifiers": list(_SEMANTIC_TOKEN_MODIFIERS),
                            },
                            "full": True,
                        },
                        "inlayHintProvider": True,
                        "foldingRangeProvider": True,
                        "documentHighlightProvider": True,
                        "selectionRangeProvider": True,
                        "codeLensProvider": {"resolveProvider": False},
                        "typeDefinitionProvider": True,
                        "documentLinkProvider": {"resolveProvider": False},
                        "callHierarchyProvider": True,
                        "workspaceSymbolProvider": True,
                    },
                    "serverInfo": {"name": "xl_lsp", "version": xlc.__version__},
                }})
            elif method == "workspace/didChangeWorkspaceFolders":
                self._update_workspace_folders(params)
            elif method == "shutdown":
                self.shutdown_seen = True
                send({"jsonrpc": "2.0", "id": req_id, "result": None})
            elif method == "exit":
                self.exit_code = 0 if self.shutdown_seen else 1
                return False
            elif method == "textDocument/didOpen":
                doc = params["textDocument"]
                uri = doc["uri"]
                self.docs[uri] = doc.get("text", "")
                if "version" in doc:
                    self.doc_versions[uri] = doc["version"]
                self.publish(uri)
            elif method == "textDocument/didChange":
                td = params["textDocument"]
                uri = td["uri"]
                changes = params.get("contentChanges") or []
                if changes:
                    self.docs[uri] = changes[-1].get("text", self.docs.get(uri, ""))
                if "version" in td:
                    self.doc_versions[uri] = td["version"]
                self.publish(uri)
            elif method == "textDocument/didSave":
                uri = params["textDocument"]["uri"]
                self.publish(uri)
            elif method == "textDocument/didClose":
                uri = params["textDocument"]["uri"]
                self.docs.pop(uri, None)
                self.doc_versions.pop(uri, None)
                self._cache.pop(_norm_path(uri_to_path(uri)), None)
                send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
                      "params": {"uri": uri, "diagnostics": []}})
            elif method == "textDocument/hover":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._hover(params)})
            elif method == "textDocument/completion":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._completion(params)})
            elif method == "textDocument/definition":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._definition(params)})
            elif method == "textDocument/typeDefinition":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._type_definition(params)})
            elif method == "textDocument/documentSymbol":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._document_symbols(params)})
            elif method == "textDocument/references":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._references(params)})
            elif method == "textDocument/prepareRename":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._prepare_rename(params)})
            elif method == "textDocument/rename":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._rename(params)})
            elif method == "textDocument/signatureHelp":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._signature_help(params)})
            elif method == "textDocument/formatting":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._formatting(params)})
            elif method == "textDocument/codeAction":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._code_actions(params)})
            elif method == "textDocument/semanticTokens/full":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._semantic_tokens_full(params)})
            elif method == "textDocument/inlayHint":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._inlay_hints(params)})
            elif method == "textDocument/foldingRange":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._folding_ranges(params)})
            elif method == "textDocument/documentHighlight":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._document_highlight(params)})
            elif method == "textDocument/selectionRange":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._selection_range(params)})
            elif method == "textDocument/codeLens":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._code_lens(params)})
            elif method == "textDocument/documentLink":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._document_link(params)})
            elif method == "textDocument/prepareCallHierarchy":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._prepare_call_hierarchy(params)})
            elif method == "callHierarchy/incomingCalls":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._call_hierarchy_incoming(params)})
            elif method == "callHierarchy/outgoingCalls":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._call_hierarchy_outgoing(params)})
            elif method == "workspace/symbol":
                send({"jsonrpc": "2.0", "id": req_id, "result": self._workspace_symbols(params)})
            elif req_id is not None:
                send({"jsonrpc": "2.0", "id": req_id,
                      "error": {"code": -32601, "message": f"Method not found: {method}"}})
        except _LspError as ex:
            if req_id is not None:
                send({"jsonrpc": "2.0", "id": req_id,
                      "error": {"code": ex.code, "message": ex.message}})
        return True

    def run(self) -> int:
        while True:
            msg = read_message()
            if msg is None:
                break
            if not self.handle(msg):
                break
        return self.exit_code


def main(argv: list[str] | None = None) -> int:
    """Console-script entry point installed as xl-lsp."""
    args = list(sys.argv[1:] if argv is None else argv)
    for a in args:
        if a in ("-h", "--help"):
            print(
                f"usage: xl-lsp [--stdio] [--version] [--help]\n\n"
                f"XL Language Server Protocol (LSP) server v{xlc.__version__} (JSON-RPC over stdio)."
            )
            return 0
        if a in ("-V", "--version"):
            print(f"xl-lsp {xlc.__version__}")
            return 0
        if a == "--stdio":
            continue
        print(f"xl-lsp: error: unrecognized option {a!r}", file=sys.stderr)
        return 2
    return Server().run()


if __name__ == "__main__":
    raise SystemExit(main())
