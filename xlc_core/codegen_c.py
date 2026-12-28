"""C99 (AVX-512F/AVX2/NEON/scalar) and freestanding 0-import WASM32 SIMD128 codegen."""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Any, Optional

from .facts import build_facts_report

from .ast_nodes import (
    CTYPE,
    FAST1,
    FAST2,
    HEAP_FNS,
    MATH1,
    MATH2,
    MATH3,
    SPEAR1,
    SPEAR2,
    STR_FNS,
    AddrOf,
    ArrayLit,
    Assign,
    Bin,
    Block,
    BoolLit,
    Break,
    Call,
    Cast,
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
    StrLit,
    StructDecl,
    Ternary,
    Type,
    Un,
    While,
    XLError,
    c_string,
    collect_names,
    cval,
    is_signed_int,
    is_str,
    num_is_float,
    subst_ident,
    walk_stmts,
)
from .certs import cert_verification_mode, emit_cert_c, safe_cert_symbol, verify_cert_payload
from .checker import Checker
from .ir import LoopAnalyzer
from .wasm import verify_wasm_zero_imports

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

VLANES = {"avx512": 16, "avx2": 8, "neon": 4, "wasm128": 4}


def _dim_c(d: int | str) -> str:
    return str(d) if isinstance(d, int) else f"(size_t)({d})"


def _stride_expr(dims: tuple[int | str, ...]) -> str:
    if not dims:
        return "1"
    if all(isinstance(d, int) for d in dims):
        p = 1
        for d in dims:
            p *= int(d)
        return str(p)
    parts = [str(d) if isinstance(d, int) else f"(size_t)({d})" for d in dims]
    return "(" + " * ".join(parts) + ")"


class Codegen:
    def __init__(
        self,
        prog: Program,
        checker: Checker,
        *,
        bounds_check: bool = False,
        line_directives: bool = False,
    ):
        self.prog = prog
        self.ck = checker
        self.bounds_check = bounds_check
        self.line_directives = line_directives
        self._cur_file: Optional[str] = None
        self._last_line_loc: tuple[Optional[str], Optional[int]] = (None, None)
        self.analyzer = LoopAnalyzer(prog, checker)
        self.lines: list[str] = []
        self.ind = 0
        self.used = collect_names(prog)
        self.fn_attrs: dict[str, Any] = {}
        self.used_stream = False
        self.simd = False
        self._in_parallel_det = False
        self._freivalds_info: Optional[tuple[str, str, str, str, str, str, str]] = None
        self._fn_ret = Type("void")
        self._kulisch_accs: dict[str, tuple[str, str]] = {}
        self._kulisch_declared: set[str] = set()
        self._kulisch_raw_depth: int = 0
        self._kulisch_exact: bool = False
        self._ren: dict[str, str] = {}
        self.certs: Optional[list[dict[str, Any]]] = None
        self.fn_asts: dict[str, Fn] = {
            d.name: d for d in prog.decls
            if isinstance(d, Fn) and not d.extern and not d.generics
        }
        self.pure_u8_f32: set[str] = {
            name for name, fn in self.fn_asts.items() if self._is_pure_u8_f32(fn)
        }
        self.fn_facts: dict[str, dict[str, Any]] = {}
        self._cur_loops: list[dict[str, Any]] = []
        self._cur_while_loops: int = 0
        self._recording_facts: bool = True

    def _record_loop(self, entry: dict[str, Any]) -> None:
        if self._recording_facts:
            self._cur_loops.append(entry)

    def _cond_expr(self, e: Node) -> str:
        s = self.expr(e)
        if isinstance(e, Bin) and s.startswith("(") and s.endswith(")"):
            depth = 0
            balanced = True
            for idx, ch in enumerate(s):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and idx < len(s) - 1:
                        balanced = False
                        break
            if balanced and depth == 0:
                return s[1:-1]
        return s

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
            return (
                self._is_pure_expr(e.cond, seen_calls)
                and self._is_pure_expr(e.a, seen_calls)
                and self._is_pure_expr(e.b, seen_calls)
            )
        if isinstance(e, Index):
            return self._is_pure_expr(e.base, seen_calls) and all(
                self._is_pure_expr(x, seen_calls) for x in e.indices
            )
        if isinstance(e, Field):
            return self._is_pure_expr(e.base, seen_calls)
        if isinstance(e, Call):
            if e.name in STR_FNS or e.name in HEAP_FNS or e.name in ("print", "newline"):
                return False
            if e.name in self.ck.fns:
                return False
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
            return f"{self.ctype(t)}{r}{name}" if t.ptr else f"{self.ctype(t)} *{r}{name}"
        return f"{self.ctype(t)} {name}"

    def gen_struct(self, d: StructDecl) -> list[str]:
        if d.packed:
            fmt_comment = f' /* @packed("{d.pack_fmt}") */' if d.pack_fmt else ""
            lines = [f"typedef struct __attribute__((packed)) {d.name} {{{fmt_comment}"]
            for fname, ft in self.ck.structs[d.name].items():
                if ft.is_array:
                    lines.append(f"    {self.ctype(ft)} {fname}[{ft.flat}];")
                else:
                    lines.append(f"    {self.ctype(ft)} {fname};")
            lines.append(f"}} {d.name};")
            return lines
        attr = f" __attribute__((aligned({d.align})))" if d.align else ""
        lines = []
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
        return fn.name + "__gen_" + "_".join(f"{g}{binds[g]}" for g in fn.generics)

    def specializations(self) -> list[tuple[Fn, dict[str, int], str, list[tuple[str, Type]], Type]]:
        out = []
        for fn in self.prog.decls:
            if not (isinstance(fn, Fn) and fn.generics):
                continue
            entries = sorted(
                ((k, sig) for k, sig in self.ck.instances.items() if k[0] == fn.name),
                key=lambda kv: kv[0][1],
            )
            for key, sig in entries:
                binds = dict(zip(fn.generics, key[1]))
                out.append((fn, binds, self.spec_name(fn, binds), sig[0], sig[1]))
        return out

    def generate(self) -> str:
        fns: list[str] = []
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                fns.extend(self.gen_fn(d))
                fns.append("")
        out = [
            "/* generated by xlc v2.0 - do not edit */",
            '#include "xl_runtime.h"',
        ]
        if self.bounds_check:
            out.append("#define XL_BOUNDS_CHECK 1")
        if self.simd:
            out.extend(SIMD_PREAMBLE)
        if getattr(self, "certs", None):
            out.append(emit_cert_c(self.certs, cuda=False))
        out.append("")
        for d in self.prog.decls:
            if isinstance(d, StructDecl):
                out.extend(self.gen_struct(d))
                out.append("")
        for d in self.prog.decls:
            if isinstance(d, Fn) and d.extern:
                params, ret = self.ck.fns[d.name]
                sig = ", ".join(self.param_decl(n, t, restrict=False) for n, t in params) or "void"
                out.append(f"extern {self.ctype(ret)} {d.name}({sig});")
        specs = self.specializations()
        clash = {s[2] for s in specs} & (set(self.ck.fns) | set(self.ck.gfns))
        if clash:
            raise XLError(
                f"function name {sorted(clash)[0]!r} collides with a generated "
                "generic specialization (the `__gen_` suffix is reserved)"
            )
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                params, ret = self.ck.fns[d.name]
                sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
                quals = "XL_EXPORT " if ("export" in d.attrs or "prop" in d.attrs) else "static inline "
                out.append(f"{quals}{self.ctype(ret)} xl_{d.name}({sig});")
        for fn, _, name, params, ret in specs:
            sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
            quals = "XL_EXPORT " if ("export" in fn.attrs or "prop" in fn.attrs) else "static inline "
            out.append(f"{quals}{self.ctype(ret)} xl_{name}({sig});")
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

    def _freivalds_spec(
        self, fn: Fn, params: list[tuple[str, Type]]
    ) -> Optional[tuple[str, str, str, str, str, str, str]]:
        if "verify_freivalds" not in fn.attrs:
            return None
        f32_2d = [(n, t) for n, t in params if t.is_array and t.base == "f32" and len(t.dims) == 2]
        i64_2d = [(n, t) for n, t in params if t.is_array and t.base in ("i64", "u64") and len(t.dims) == 2]
        if len(f32_2d) >= 3:
            (cn, ct), (an, at), (bn, bt) = f32_2d[0], f32_2d[1], f32_2d[2]
            mode = "f32"
        elif len(i64_2d) >= 3:
            (cn, ct), (an, at), (bn, bt) = i64_2d[0], i64_2d[1], i64_2d[2]
            mode = i64_2d[0][1].base
        else:
            raise XLError(
                "@verify_freivalds requires 3 2-D f32 or i64/u64 tensor parameters (C, A, B)",
                fn.line, fn.col,
            )
        args = fn.attrs["verify_freivalds"]
        if len(args) == 3:
            m = self.ck.eval_const(args[0])
            k = self.ck.eval_const(args[1])
            n = self.ck.eval_const(args[2])
            if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (m, k, n)):
                raise XLError("@verify_freivalds dimensions must be positive integers", fn.line, fn.col)
            return (cn, an, bn, str(m), str(k), str(n), mode)
        m, n = ct.dims
        m2, k = at.dims
        k2, n2 = bt.dims
        if m != m2 or k != k2 or n != n2:
            raise XLError(
                f"@verify_freivalds shape mismatch: C[{m},{n}] vs A[{m2},{k}] * B[{k2},{n2}]",
                fn.line, fn.col,
            )
        return (cn, an, bn, str(m), str(k), str(n), mode)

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
        return args[0].value if args else "raw"

    def _warp_reduce_width(self, fn: Fn) -> Optional[int]:
        if "warp_reduce" not in fn.attrs:
            return None
        args = fn.attrs["warp_reduce"]
        return int(self.ck.eval_const(args[0])) if args else 32

    def _match_kulisch_update(self, s: Assign) -> Optional[tuple[str, str, Node]]:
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
        if isinstance(node, AddrOf) and isinstance(node.expr, Ident) and node.expr.name == name:
            return True
        if isinstance(node, Node):
            for k, v in vars(node).items():
                if not k.startswith("_") and self._has_addr_of(v, name):
                    return True
        elif isinstance(node, (list, tuple)):
            for v in node:
                if self._has_addr_of(v, name):
                    return True
        return False

    def _find_kulisch_accs(self, fn: Fn) -> dict[str, tuple[str, str]]:
        if "kulisch" not in fn.attrs:
            return {}
        declared: dict[str, str] = {}
        updated: set[str] = set()
        for s in walk_stmts(fn.body):
            if isinstance(s, Let):
                t = (
                    self.ck.resolve(s.type_ref, allow_dynamic=False)
                    if s.type_ref is not None
                    else (s.expr.ty if s.expr is not None else None)
                )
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
        for s in walk_stmts(b):
            if isinstance(s, Assign) and isinstance(s.target, Ident) and s.target.name in self._kulisch_accs:
                return True
        return False

    def _emit_kulisch_update(self, name: str, sign: str, rhs: Node) -> None:
        base, kc = self._kulisch_accs[name]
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

    def _try_emit_kulisch_exact_dot(self, s: For, env: dict[str, Type]) -> bool:
        """Lower `@kulisch("exact")` `for i in 0..N { acc += a[i] * b[i] }` to Kulisch92/32."""
        if not self._kulisch_exact:
            return False
        if self._const_int_or_none(s.start) != 0 or len(s.body.stmts) != 1:
            return False
        st = s.body.stmts[0]
        if not isinstance(st, Assign):
            return False
        m = self._match_kulisch_update(st)
        if m is None or m[1] != "+":
            return False
        acc, _, rhs = m
        at = env.get(acc)
        if at is None or at.is_array or at.ptr or at.base not in ("f32", "f64"):
            return False
        if not (isinstance(rhs, Bin) and rhs.op == "*"):
            return False
        la, rb = rhs.left, rhs.right
        if not (isinstance(la, Index) and isinstance(rb, Index)):
            return False
        if not (len(la.indices) == 1 and isinstance(la.indices[0], Ident) and la.indices[0].name == s.var):
            return False
        if not (len(rb.indices) == 1 and isinstance(rb.indices[0], Ident) and rb.indices[0].name == s.var):
            return False
        if la.ty is None or rb.ty is None or la.ty.base != rb.ty.base or la.ty.base not in ("f32", "f64"):
            return False
        elem = la.ty.base
        fn_sym = "xl_kulisch92_dot_f64" if elem == "f64" else "xl_kulisch32_dot_f32"
        end_expr = self._safe_loop_end(s.end)
        a_ptr = self.expr(la.base)
        b_ptr = self.expr(rb.base)
        if acc in self._kulisch_accs:
            base, kc = self._kulisch_accs[acc]
            self.emit(f"xl_kulisch_add_{base}(&{acc}, &{kc}, ({self.ctype(at)}){fn_sym}({a_ptr}, {b_ptr}, {end_expr}));")
        else:
            self.emit(f"{acc} += ({self.ctype(at)}){fn_sym}({a_ptr}, {b_ptr}, {end_expr});")
        return True

    def _safe_loop_end(self, e: Node) -> str:
        raw = self.expr(e)
        if e.ty is not None and is_signed_int(e.ty):
            return f"(({raw}) > 0 ? (size_t)({raw}) : (size_t)0)"
        return f"(size_t)({raw})"

    def _emit_loop_bounds(self, s: For) -> tuple[str, str]:
        """Emit safe start/end size_t temporaries (clamping negative signed bounds to 0)."""
        start_v = self.fresh("_start")
        end_v = self.fresh("_end")
        if s.start.ty is not None and is_signed_int(s.start.ty):
            sr = self.fresh("_sr")
            self.emit(f"const ptrdiff_t {sr} = (ptrdiff_t)({self.expr(s.start)});")
            self.emit(f"const size_t {start_v} = ({sr} > 0) ? (size_t){sr} : (size_t)0;")
        else:
            self.emit(f"const size_t {start_v} = (size_t)({self.expr(s.start)});")
        if s.end.ty is not None and is_signed_int(s.end.ty):
            er = self.fresh("_er")
            self.emit(f"const ptrdiff_t {er} = (ptrdiff_t)({self.expr(s.end)});")
            self.emit(f"const size_t {end_v} = ({er} > 0) ? (size_t){er} : (size_t)0;")
        else:
            self.emit(f"const size_t {end_v} = (size_t)({self.expr(s.end)});")
        return start_v, end_v

    def _match_warp_reduce_loop(self, s: For, env: dict[str, Type]) -> Optional[dict[str, Any]]:
        if not (isinstance(s.start, Num) and not num_is_float(s.start.raw) and int(s.start.raw, 0) == 0):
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
            if (
                isinstance(c, Bin) and c.op == ">" and isinstance(c.right, Ident)
                and isinstance(a, Assign) and a.op == "="
                and isinstance(a.target, Ident) and a.target.name == c.right.name
                and a.expr == c.left
            ):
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
        self.emit(f"const size_t {end} = {self._safe_loop_end(s.end)};")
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
        rhs_sub = subst_ident(rhs, var, iv)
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
        cn, an, bn, m, k, n, mode = self._freivalds_info
        if mode in ("i64", "u64"):
            self.emit(
                f"xl_freivalds_matmul_m61((const int64_t *){cn}, (const int64_t *){an}, "
                f"(const int64_t *){bn}, (size_t)({m}), (size_t)({k}), (size_t)({n}), 0ULL);"
            )
        else:
            ms = m if str(m).isdigit() else f"(int)({m})"
            ks = k if str(k).isdigit() else f"(int)({k})"
            ns = n if str(n).isdigit() else f"(int)({n})"
            self.emit(
                f"xl_freivalds_verify_f32({cn}, {an}, {bn}, "
                f"{ms}, {ks}, {ns}, 2, 2e-6f);"
            )

    def gen_fn(
        self,
        fn: Fn,
        cname: Optional[str] = None,
        params: Optional[list[tuple[str, Type]]] = None,
        ret: Optional[Type] = None,
    ) -> list[str]:
        self.lines = []
        self.ind = 0
        self._cur_file = getattr(fn, "file", None)
        self._last_line_loc = (None, None)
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
        self._kulisch_exact = (
            "kulisch" in fn.attrs
            and len(fn.attrs["kulisch"]) == 1
            and isinstance(fn.attrs["kulisch"][0], StrLit)
            and fn.attrs["kulisch"][0].value == "exact"
        )
        self._kulisch_accs = self._find_kulisch_accs(fn)
        self._kulisch_declared = set()
        self._kulisch_raw_depth = 0
        self._cur_loops = []
        self._cur_while_loops = 0
        self._recording_facts = True
        self.gen_block(fn.body, env, top=True)
        if self.used_stream:
            self.emit("#if defined(__AVX2__) || defined(__AVX512F__)")
            self.emit("_mm_sfence();")
            self.emit("#endif")
        if ret.base == "void" and self._freivalds_info is not None:
            self._emit_freivalds_check()
        self._freivalds_info = None
        self._kulisch_accs = {}
        self._kulisch_declared = set()
        self._kulisch_exact = False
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
        if self.line_directives and getattr(s, "line", None):
            ln = int(s.line)
            fn_file = getattr(s, "file", None) or self._cur_file
            loc = (fn_file, ln)
            if loc != self._last_line_loc:
                self._last_line_loc = loc
                if fn_file:
                    esc = str(fn_file).replace("\\", "/").replace('"', '\\"')
                    self.lines.append(f'#line {ln} "{esc}"')
                else:
                    self.lines.append(f"#line {ln}")
        if isinstance(s, Let):
            t = self.ck.resolve(s.type_ref, allow_dynamic=False) if s.type_ref is not None else s.expr.ty  # type: ignore[union-attr]
            env[s.name] = t
            if t.is_array:
                if t.ptr:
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
            if (
                isinstance(s.target, Ident)
                and s.target.name in self._kulisch_accs
                and s.target.name in self._kulisch_declared
                and s.target.name not in getattr(self, "_ren", {})
            ):
                m = self._match_kulisch_update(s)
                if m is not None:
                    if m[0] not in collect_names(m[2]):
                        self._emit_kulisch_update(m[0], m[1], m[2])
                    else:
                        _, kc = self._kulisch_accs[m[0]]
                        ct = self.ctype(Type(self._kulisch_accs[m[0]][0]))
                        tv = self.fresh("_kt")
                        r_s = self.expr(m[2])
                        if m[1] == "-":
                            r_s = f"-({r_s})"
                        self.emit(f"{ct} {tv} = {r_s};")
                        self.emit(f"xl_kulisch_add_{self._kulisch_accs[m[0]][0]}(&{m[0]}, &{kc}, {tv});")
                    return
                _, kc = self._kulisch_accs[s.target.name]
                ct = self.ctype(Type(self._kulisch_accs[s.target.name][0]))
                if s.op == "=":
                    rhs_s = self.expr(s.expr)
                    self.emit(f"{s.target.name} = {rhs_s}; {kc} = ({ct})0;")
                    return
                # Compound ops (*=, /=, etc.): avoid illegal `(acc + acc_kc) *= rhs;`
                tv = self.fresh("_kt")
                rhs_s = self.expr(s.expr)
                base_op = s.op[:-1]
                self.emit(f"{ct} {tv} = ({s.target.name} + {kc}) {base_op} ({rhs_s});")
                self.emit(f"{s.target.name} = {tv}; {kc} = ({ct})0;")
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
                self.emit(f"memset({tmp}, 0, (size_t)({count}) * sizeof(*{tmp}));")
                self._record_loop({
                    "line": getattr(s, "line", 0),
                    "var": s.var,
                    "vectorized": False,
                    "lowering": "memset_zero",
                    "isas": {},
                })
                return
            if self._try_emit_kulisch_exact_dot(s, env):
                self._record_loop({
                    "line": getattr(s, "line", 0),
                    "var": s.var,
                    "vectorized": False,
                    "lowering": "kulisch_exact_dot",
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
            start_v, end_v = self._emit_loop_bounds(s)
            self.emit(f"for (size_t {v} = {start_v}; {v} < {end_v}; ++{v}) {{")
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
            self.emit(f"while ({self._cond_expr(s.cond)}) {{")
            self.ind += 1
            self.gen_block(s.body, dict(env))
            self.ind -= 1
            self.emit("}")
            return
        if isinstance(s, If):
            self.emit(f"if ({self._cond_expr(s.cond)}) {{")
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
        self.emit(f"if ({self._cond_expr(s.cond)}) {{")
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

    # ---- SIMD codegen ----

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
                ops = {"+": "_mm512_add_ps", "-": "_mm512_sub_ps", "*": "_mm512_mul_ps", "/": "_mm512_div_ps"}
            elif isa == "avx2":
                ops = {"+": "_mm256_add_ps", "-": "_mm256_sub_ps", "*": "_mm256_mul_ps", "/": "_mm256_div_ps"}
            elif isa == "wasm128":
                ops = {"+": "wasm_f32x4_add", "-": "wasm_f32x4_sub", "*": "wasm_f32x4_mul", "/": "wasm_f32x4_div"}
            else:
                ops = {"+": "vaddq_f32", "-": "vsubq_f32", "*": "vmulq_f32", "/": "vdivq_f32"}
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
        if isa == "avx512":
            return f"_mm512_fmadd_ps({a}, {b}, {c})"
        if isa == "avx2":
            return f"xl_vfmadd_ps_256({a}, {b}, {c})"
        if isa == "neon":
            return f"xl_vfmadd_f32({a}, {b}, {c})"
        return f"wasm_f32x4_add(wasm_f32x4_mul({a}, {b}), {c})"

    def vfmsub(self, isa: str, a: str, b: str, c: str) -> str:
        if isa == "avx512":
            return f"_mm512_fmsub_ps({a}, {b}, {c})"
        if isa == "avx2":
            return f"xl_vfmsub_ps_256({a}, {b}, {c})"
        if isa == "neon":
            return f"xl_vfmsub_f32({a}, {b}, {c})"
        return f"wasm_f32x4_sub(wasm_f32x4_mul({a}, {b}), {c})"

    def vfnmadd(self, isa: str, a: str, b: str, c: str) -> str:
        if isa == "avx512":
            return f"_mm512_fnmadd_ps({a}, {b}, {c})"
        if isa == "avx2":
            return f"xl_vfnmadd_ps_256({a}, {b}, {c})"
        if isa == "neon":
            return f"xl_vfnmadd_f32({a}, {b}, {c})"
        return f"wasm_f32x4_sub({c}, wasm_f32x4_mul({a}, {b}))"

    def vload(self, isa: str, kind: str, addr: str) -> str:
        if isa == "avx512":
            return (
                f"_mm512_loadu_ps({addr})" if kind == "f32"
                else f"_mm512_loadu_si512((const __m512i *)({addr}))"
            )
        if isa == "avx2":
            return (
                f"_mm256_loadu_ps({addr})" if kind == "f32"
                else f"_mm256_loadu_si256((const __m256i *)({addr}))"
            )
        if isa == "wasm128":
            return f"wasm_v128_load({addr})"
        return f"vld1q_f32({addr})" if kind == "f32" else f"vld1q_s32({addr})"

    def vstore(self, isa: str, elem: str, addr: str, v: tuple[str, str]) -> Optional[str]:
        kind, c = v
        stream = isa in ("avx512", "avx2") and "stream" in self.fn_attrs
        if elem == "f32" and kind == "f32":
            if stream:
                self.used_stream = True
                if isa == "avx512":
                    return f"if ((((uintptr_t)({addr})) & 63u) == 0u) _mm512_stream_ps({addr}, {c}); else _mm512_storeu_ps({addr}, {c});"
                return f"if ((((uintptr_t)({addr})) & 31u) == 0u) _mm256_stream_ps({addr}, {c}); else _mm256_storeu_ps({addr}, {c});"
            if isa == "avx512":
                return f"_mm512_storeu_ps({addr}, {c});"
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, {c});"
            return f"_mm256_storeu_ps({addr}, {c});" if isa == "avx2" else f"vst1q_f32({addr}, {c});"
        if elem == "i32" and kind == "i32":
            if stream:
                self.used_stream = True
                if isa == "avx512":
                    return (
                        f"if ((((uintptr_t)({addr})) & 63u) == 0u) _mm512_stream_si512((__m512i *)({addr}), {c}); "
                        f"else _mm512_storeu_si512((__m512i *)({addr}), {c});"
                    )
                return (
                    f"if ((((uintptr_t)({addr})) & 31u) == 0u) _mm256_stream_si256((__m256i *)({addr}), {c}); "
                    f"else _mm256_storeu_si256((__m256i *)({addr}), {c});"
                )
            if isa == "avx512":
                return f"_mm512_storeu_si512((__m512i *)({addr}), {c});"
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, {c});"
            return (
                f"_mm256_storeu_si256((__m256i *)({addr}), {c});" if isa == "avx2"
                else f"vst1q_s32({addr}, {c});"
            )
        if elem == "i8" and kind in ("i8", "i32"):
            c = v[1]
            if isa == "avx512":
                return f"_mm_storeu_si128((__m128i *)({addr}), _mm512_cvtepi32_epi8({c}));"
            if isa == "avx2":
                return (
                    f"{{ __m256i _w = {c}; "
                    "_w = _mm256_and_si256(_w, _mm256_set1_epi32(0xFF)); "
                    "_w = _mm256_sub_epi32(_w, _mm256_and_si256("
                    "_mm256_cmpgt_epi32(_w, _mm256_set1_epi32(127)), "
                    "_mm256_set1_epi32(256))); "
                    "__m128i _p16 = _mm_packs_epi32(_mm256_castsi256_si128(_w), "
                    "_mm256_extracti128_si256(_w, 1)); "
                    "__m128i _p8 = _mm_packs_epi16(_p16, _p16); "
                    f"_mm_storel_epi64((__m128i *)({addr}), _p8); }}"
                )
            if isa == "wasm128":
                return (
                    f"{{ v128_t _w = wasm_v128_and({c}, wasm_i32x4_splat(0xFF)); "
                    "_w = wasm_i32x4_sub(_w, wasm_v128_and("
                    "wasm_i32x4_gt(_w, wasm_i32x4_splat(127)), "
                    "wasm_i32x4_splat(256))); "
                    "v128_t _p16 = wasm_i16x8_narrow_i32x4(_w, _w); "
                    "v128_t _p8 = wasm_i8x16_narrow_i16x8(_p16, _p16); "
                    "int32_t _pk = wasm_i32x4_extract_lane(_p8, 0); "
                    f"memcpy({addr}, &_pk, 4); }}"
                )
            return (
                f"{{ int16x4_t _p16 = vmovn_s32({c}); "
                "int8x8_t _p8 = vmovn_s16(vcombine_s16(_p16, _p16)); "
                "int32_t _w = vget_lane_s32(vreinterpret_s32_s8(_p8), 0); "
                f"memcpy({addr}, &_w, 4); }}"
            )
        return None

    def vacc_store(self, isa: str, elem: str, addr: str, v: tuple[str, str]) -> Optional[str]:
        kind, c = v
        if elem == "f32" and kind == "f32":
            if isa == "avx512":
                return f"_mm512_storeu_ps({addr}, _mm512_add_ps(_mm512_loadu_ps({addr}), {c}));"
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, wasm_f32x4_add(wasm_v128_load({addr}), {c}));"
            return (
                f"_mm256_storeu_ps({addr}, _mm256_add_ps(_mm256_loadu_ps({addr}), {c}));"
                if isa == "avx2"
                else f"vst1q_f32({addr}, vaddq_f32(vld1q_f32({addr}), {c}));"
            )
        if elem == "i32" and kind == "i32":
            if isa == "avx512":
                return (
                    f"_mm512_storeu_si512((__m512i *)({addr}), _mm512_add_epi32("
                    f"_mm512_loadu_si512((const __m512i *)({addr})), {c}));"
                )
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, wasm_i32x4_add(wasm_v128_load({addr}), {c}));"
            return (
                f"_mm256_storeu_si256((__m256i *)({addr}), _mm256_add_epi32("
                f"_mm256_loadu_si256((const __m256i *)({addr})), {c}));"
                if isa == "avx2"
                else f"vst1q_s32({addr}, vaddq_s32(vld1q_s32({addr}), {c}));"
            )
        return None

    def vaddr(self, e: Index, var: str, off: str = "0") -> Optional[str]:
        base_ty = e.base.ty
        if base_ty is None or not e.indices or self.bounds_check:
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
            stride = _stride_expr(base_ty.dims[k + 1:])
            idx = self.expr(ix)
            if not isinstance(ix, Num) and not (ix.ty and ix.ty.base == "usize"):
                idx = f"(size_t)({idx})"
            parts.append(idx if stride == "1" else f"({idx})*{stride}")
        addr = " + ".join(parts)
        if sub != "0":
            addr = f"({addr}) + ({sub})"
        if off != "0":
            addr = f"({addr}) + ({off})"
        return f"({addr}) + {var}"

    def vexpr(
        self,
        e: Node,
        isa: str,
        vmap: dict[str, tuple[str, str]],
        var: str,
        off: str = "0",
        pre: Optional[list[str]] = None,
        luts: Optional[dict[str, str]] = None,
    ) -> Optional[tuple[str, str]]:
        if isinstance(e, Num):
            kind = "f32" if num_is_float(e.raw) else "i32"
            return (kind, self.vset1(isa, kind, self.expr(e)))
        if isinstance(e, Ident):
            if e.name == var:
                return None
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
                    if (
                        la is not None and lb is not None and rc is not None
                        and la[0] == "f32" and lb[0] == "f32" and rc[0] == "f32"
                    ):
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
                    if (
                        la is not None and rb is not None and rc is not None
                        and la[0] == "f32" and rb[0] == "f32" and rc[0] == "f32"
                    ):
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
            t = self.ck.resolve(e.type, allow_dynamic=False)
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
                    return (
                        "f32",
                        f"_mm256_cvtepi32_ps({c})" if isa == "avx2" else f"vcvtq_f32_s32({c})",
                    )
            if t.base == "i32":
                if kind == "i32":
                    return v
                if kind == "f32":
                    if isa == "avx512":
                        return ("i32", f"_mm512_cvttps_epi32({c})")
                    if isa == "wasm128":
                        return ("i32", f"wasm_i32x4_trunc_sat_f32x4({c})")
                    return (
                        "i32",
                        f"_mm256_cvttps_epi32({c})" if isa == "avx2" else f"vcvtq_s32_f32({c})",
                    )
            if t.base == "i8" and kind == "f32":
                if isa == "avx512":
                    return ("i32", f"_mm512_cvttps_epi32({c})")
                if isa == "wasm128":
                    return ("i32", f"wasm_i32x4_trunc_sat_f32x4({c})")
                return (
                    "i32",
                    f"_mm256_cvttps_epi32({c})" if isa == "avx2" else f"vcvtq_s32_f32({c})",
                )
            if t.base == "i8" and kind == "i32":
                return ("i8", c)
            return None
        if isinstance(e, Call):
            n = e.name
            if (
                luts is not None and pre is not None and n in self.pure_u8_f32
                and len(e.args) == 1 and isinstance(e.args[0], Index)
            ):
                arg_ix = e.args[0]
                if arg_ix.ty is not None and arg_ix.ty.base == "u8" and not arg_ix.ty.is_array and not arg_ix.ty.ptr:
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
                if (
                    isinstance(sh, Bin) and sh.op == "<<"
                    and isinstance(sh.right, Num) and not num_is_float(sh.right.raw)
                    and int(sh.right.raw, 0) == 16
                    and isinstance(sh.left, Cast)
                    and self.ck.resolve(sh.left.type, allow_dynamic=False).base == "u32"
                    and isinstance(sh.left.expr, Index)
                ):
                    ix = sh.left.expr
                    if ix.ty is not None and ix.ty.base == "u16" and not ix.ty.is_array and not ix.ty.ptr:
                        addr = self.vaddr(ix, var, off)
                        if addr is not None:
                            if isa == "avx512":
                                return (
                                    "f32",
                                    f"_mm512_castsi512_ps(_mm512_slli_epi32("
                                    f"_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)({addr}))), 16))",
                                )
                            if isa == "avx2":
                                return (
                                    "f32",
                                    f"_mm256_castsi256_ps(_mm256_slli_epi32("
                                    f"_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)({addr}))), 16))",
                                )
                            if isa == "wasm128":
                                return (
                                    "f32",
                                    f"wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(wasm_v128_load64_zero({addr})), 16)",
                                )
                            return (
                                "f32",
                                f"vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16({addr})), 16))",
                            )
            if n in self.ck.fns:
                return None
            args = [self.vexpr(a, isa, vmap, var, off, pre, luts) for a in e.args]
            if any(a is None for a in args):
                return None
            kinds = [a[0] for a in args]  # type: ignore[index]
            cs = [a[1] for a in args]  # type: ignore[index]
            if (
                "spear_fast" in self.fn_attrs and isa == "avx512"
                and n in ("gelu_fast", "spear_fast_gelu") and kinds[0] == "f32"
            ):
                return ("f32", f"xl_vspear_gelu_quintic_512({cs[0]})")
            if n == "fabs" and kinds[0] == "f32":
                if isa == "avx512":
                    return (
                        "f32",
                        f"_mm512_castsi512_ps(_mm512_andnot_si512("
                        f"_mm512_set1_epi32((int)0x80000000u), _mm512_castps_si512({cs[0]})))",
                    )
                if isa == "wasm128":
                    return ("f32", f"wasm_f32x4_abs({cs[0]})")
                return (
                    "f32",
                    f"_mm256_andnot_ps(_mm256_set1_ps(-0.0f), {cs[0]})"
                    if isa == "avx2" else f"vabsq_f32({cs[0]})",
                )
            if n == "round" and kinds[0] == "f32":
                if isa == "avx512":
                    return ("f32", f"xl_vround_ps_512({cs[0]})")
                if isa == "wasm128":
                    return ("f32", f"xl_vround_wasm128({cs[0]})")
                return (
                    "f32",
                    f"xl_vround_ps({cs[0]})" if isa == "avx2" else f"xl_vround_f32({cs[0]})",
                )
            if n == "clamp" and len(kinds) == 3:
                if all(k == "f32" for k in kinds):
                    if isa == "avx512":
                        return ("f32", f"_mm512_max_ps({cs[1]}, _mm512_min_ps({cs[2]}, {cs[0]}))")
                    if isa == "wasm128":
                        # Fix NaN propagation: pmax(lo, pmin(hi, x)) keeps x when x is NaN
                        return ("f32", f"wasm_f32x4_pmax(wasm_f32x4_pmin({cs[0]}, {cs[2]}), {cs[1]})")
                    mn = (
                        f"_mm256_min_ps({cs[2]}, {cs[0]})" if isa == "avx2"
                        else f"vminq_f32({cs[2]}, {cs[0]})"
                    )
                    mx = (
                        f"_mm256_max_ps({cs[1]}, {mn})" if isa == "avx2"
                        else f"vmaxq_f32({cs[1]}, {mn})"
                    )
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
            if (
                vl is None or vr is None or va is None or vb is None
                or vl[0] != "f32" or vr[0] != "f32" or va[0] != "f32" or vb[0] != "f32"
            ):
                return None
            preds = {
                "<": "_CMP_LT_OQ", "<=": "_CMP_LE_OQ",
                ">": "_CMP_GT_OQ", ">=": "_CMP_GE_OQ",
                "==": "_CMP_EQ_OQ", "!=": "_CMP_NEQ_UQ",
            }
            if isa == "avx512":
                return (
                    "f32",
                    f"_mm512_mask_mov_ps({vb[1]}, _mm512_cmp_ps_mask({vl[1]}, {vr[1]}, {preds[c.op]}), {va[1]})",
                )
            if isa == "avx2":
                return (
                    "f32",
                    f"_mm256_blendv_ps({vb[1]}, {va[1]}, _mm256_cmp_ps({vl[1]}, {vr[1]}, {preds[c.op]}))",
                )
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

    def vplan(
        self,
        body: Block,
        isa: str,
        var: str,
        off: str = "0",
        luts: Optional[dict[str, str]] = None,
    ) -> Optional[dict[str, Any]]:
        vmap: dict[str, tuple[str, str]] = {}
        pre: list[str] = []
        lines: list[str] = []
        reds: list[dict[str, Any]] = []
        sum_accs: set[str] = set()
        seen_names: set[str] = set()
        for st in body.stmts:
            if isinstance(st, Let):
                if st.type_ref is not None and self.ck.resolve(st.type_ref, allow_dynamic=False).is_array:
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
                tmp = self.fresh(f"_v{st.name}")
                pre.append(f"{self.vtype(isa, v[0])} {tmp} = {v[1]};")
                vmap[st.name] = (v[0], tmp)
                continue
            # Match BOTH `acc += expr` AND `acc = acc + expr` / `acc = expr + acc`
            add_match = None
            if isinstance(st, Assign) and isinstance(st.target, Ident):
                if st.op == "+=":
                    add_match = (st.target.name, st.expr)
                elif st.op == "=" and isinstance(st.expr, Bin) and st.expr.op == "+":
                    if isinstance(st.expr.left, Ident) and st.expr.left.name == st.target.name:
                        add_match = (st.target.name, st.expr.right)
                    elif isinstance(st.expr.right, Ident) and st.expr.right.name == st.target.name:
                        add_match = (st.target.name, st.expr.left)
            if add_match is not None:
                if luts or any(r["kind"] != "sum" for r in reds):
                    return None
                acc_name, add_rhs = add_match
                if acc_name == var or acc_name in vmap or acc_name in sum_accs:
                    return None
                rhs_names = collect_names(add_rhs)
                if acc_name in seen_names or acc_name in rhs_names or (rhs_names & sum_accs):
                    return None
                fma_ab: Optional[tuple[str, str]] = None
                v: Optional[tuple[str, str]] = None
                if isinstance(add_rhs, Bin) and add_rhs.op == "*":
                    sub_pre: list[str] = []
                    vl = self.vexpr(add_rhs.left, isa, vmap, var, off, sub_pre)
                    vr = self.vexpr(add_rhs.right, isa, vmap, var, off, sub_pre)
                    if vl is not None and vr is not None and vl[0] == "f32" and vr[0] == "f32":
                        pre.extend(sub_pre)
                        fma_ab = (vl[1], vr[1])
                        v = ("f32", self.vbin(isa, "*", "f32", vl[1], vr[1]) or "")
                if v is None:
                    v = self.vexpr(add_rhs, isa, vmap, var, off, pre)
                if v is None or v[0] != "f32":
                    return None
                seen_names |= rhs_names
                sum_accs.add(acc_name)
                r_entry: dict[str, Any] = {"kind": "sum", "acc": acc_name, "vexpr": v[1]}
                if fma_ab is not None:
                    r_entry["fma_ab"] = fma_ab
                reds.append(r_entry)
                continue
            if isinstance(st, Assign) and isinstance(st.target, Index) and st.op in ("=", "+="):
                addr = self.vaddr(st.target, var, off)
                t = st.target.ty
                if addr is None or t is None:
                    return None
                if st.op == "+=" and t.base == "f32" and isinstance(st.expr, Bin) and st.expr.op == "*":
                    sub_pre = []
                    sub_luts = dict(luts) if luts is not None else None
                    vl = self.vexpr(st.expr.left, isa, vmap, var, off, sub_pre, sub_luts)
                    vr = self.vexpr(st.expr.right, isa, vmap, var, off, sub_pre, sub_luts)
                    if vl is not None and vr is not None and vl[0] == "f32" and vr[0] == "f32":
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
                line = self.vacc_store(isa, t.base, addr, v) if st.op == "+=" else self.vstore(isa, t.base, addr, v)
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
                    if not (
                        isinstance(a, Assign) and a.op == "="
                        and isinstance(a.target, Ident)
                        and a.target.name == c.right.name
                        and a.expr == c.left
                    ):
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
                    if not (
                        isinstance(a0, Assign) and a0.op == "="
                        and isinstance(a0.target, Ident)
                        and a0.target.name == c.right.name
                        and a0.expr == c.left
                    ):
                        return None
                    if not (
                        isinstance(a1, Assign) and a1.op == "="
                        and isinstance(a1.target, Ident)
                        and a1.target.name != c.right.name
                        and a1.target.name != var
                    ):
                        return None
                    idx_cast = ""
                    if isinstance(a1.expr, Ident) and a1.expr.name == var:
                        pass
                    elif isinstance(a1.expr, Cast) and isinstance(a1.expr.expr, Ident) and a1.expr.expr.name == var:
                        ct = self.ck.resolve(a1.expr.type, allow_dynamic=False)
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
            return None
        red = reds[0] if len(reds) == 1 else None
        return {
            "lanes": VLANES[isa], "pre": pre, "lines": lines,
            "red": red, "reds": reds,
            "luts": dict(luts) if luts is not None else {},
        }

    def zero_fill(self, s: For) -> Optional[tuple[str, Type, int]]:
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
        if not (isinstance(cur, Assign) and cur.op == "=" and self.is_zero(cur.expr) and isinstance(cur.target, Index)):
            return None
        ix = cur.target
        if len(ix.indices) != len(vars_) or not all(
            isinstance(x, Ident) and x.name == v for x, v in zip(ix.indices, vars_)
        ):
            return None
        bt = ix.base.ty
        if bt is None or not bt.is_array or bt.ptr or bt.base in self.ck.structs or not bt.is_static_shape:
            return None
        cur = s
        for dim in bt.dims:
            if not isinstance(cur, For) or const_int(cur.end) != dim:
                return None
            cur = cur.body.stmts[0]
        return (self.expr(ix.base), bt, bt.flat)

    def _match_guarded_call(self, s: For) -> Optional[dict[str, Any]]:
        if not (isinstance(s.start, Num) and not num_is_float(s.start.raw) and int(s.start.raw, 0) == 0):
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
        if (
            g.otherwise is not None or len(g.then.stmts) != 1
            or not isinstance(g.then.stmts[0], Return)
            or g.then.stmts[0].expr is not None
        ):
            return None
        c = g.cond
        pval_name: Optional[str] = None
        parr_ref: Optional[Index] = None
        if (
            isinstance(c, Un) and c.op == "!" and isinstance(c.expr, Bin)
            and c.expr.op == ">" and isinstance(c.expr.left, Ident)
            and isinstance(c.expr.right, Index)
        ):
            pval_name, parr_ref = c.expr.left.name, c.expr.right
        elif (
            isinstance(c, Bin) and c.op == "<=" and isinstance(c.left, Ident)
            and isinstance(c.right, Index)
        ):
            pval_name, parr_ref = c.left.name, c.right
        else:
            return None
        if (
            not isinstance(parr_ref.base, Ident) or len(parr_ref.indices) != 1
            or not isinstance(parr_ref.indices[0], Num)
            or num_is_float(parr_ref.indices[0].raw)
        ):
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
        if not isinstance(arr_arg, Ident) or arr_arg.ty is None or not arr_arg.ty.is_array or arr_arg.ty.base != "f32":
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

    def _vexpr_u32_512(self, e: Node, vmap: dict[str, str], var: str, found: list[bool]) -> Optional[str]:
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
                    lt = self.ck.resolve(st.type_ref, allow_dynamic=False)
                    if lt.is_array or lt.ptr or lt.base not in ("u32", "i32"):
                        return False
                ve = self._vexpr_u32_512(st.expr, vmap, s.var, found)
                if ve is None:
                    return False
                tmp = self.fresh(f"_vt{st.name}")
                pre.append(f"__m512i {tmp} = {ve};")
                vmap[st.name] = tmp
            elif (
                isinstance(st, Assign) and st.op == "="
                and isinstance(st.target, Index) and st.target.ty is not None
                and st.target.ty.base in ("u32", "i32")
            ):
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
        self.emit(f"const size_t {end} = {self._safe_loop_end(s.end)};")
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
        """Delegate soundness check to shared LoopAnalyzer (rejects RAW/WAW & impure calls)."""
        return self.analyzer.is_parallel_safe_outer(s, outer_locals)

    def _emit_shard_f32_sum(
        self, s: For, lo: str, hi: str, sa: str, acc_name: str,
        inner: dict[str, Type], isa: str,
    ) -> None:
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
                store = (
                    f"_mm256_storeu_ps({tl}, {va});" if isa == "avx2"
                    else f"vst1q_f32({tl}, {va});"
                )
                self.emit(store)
                for k in range(lanes):
                    self.emit(f"{sa} += {tl}[{k}];")
        self.emit(f"for (; {s.var} < {hi}; ++{s.var}) {{")
        self.ind += 1
        for st in s.body.stmts:
            if isinstance(st, Assign) and isinstance(st.target, Ident) and st.op == "+=" and st.target.name == acc_name:
                self.emit(f"{sa} += {self.expr(st.expr)};")
            else:
                self.gen_stmt(st, inner)
        self.ind -= 1
        self.emit("}")

    def gen_parallel_det_for(self, s: For, env: dict[str, Type]) -> bool:
        attr_args = self.fn_attrs["parallel_det"]
        shards = 4
        if len(attr_args) == 1:
            sv = self._const_int_or_none(attr_args[0])
            if sv is None or not (1 <= sv <= 64):
                raise XLError("@parallel_det shard count must be a constant integer in 1..64")
            shards = sv
        inner = dict(env)
        inner[s.var] = Type("usize")

        p512 = self.vplan(s.body, "avx512", s.var)
        p_any = p512 or self.vplan(s.body, "avx2", s.var)
        if p_any is not None and p_any["red"] is not None and p_any["red"]["kind"] == "sum":
            acc_name = p_any["red"]["acc"]
            self.simd = True
            start_v, end_v = self._emit_loop_bounds(s)
            span_v = self.fresh("_pspan")
            sh_acc = self.fresh("_sh_acc")
            sh_i = self.fresh("_sh")
            lo_v = self.fresh("_slo")
            hi_v = self.fresh("_shi")
            sa_v = self.fresh("_sa")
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
                self.emit("#elif defined(__ARM_NEON)")
                self._emit_shard_f32_sum(s, lo_v, hi_v, sa_v, acc_name, inner, "neon")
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

        if self._is_parallel_safe_outer(s, set(env.keys())):
            start_v, end_v = self._emit_loop_bounds(s)
            span_v = self.fresh("_pspan")
            sh_i = self.fresh("_sh")
            lo_v = self.fresh("_slo")
            hi_v = self.fresh("_shi")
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
        self.emit(f"const size_t {end} = {self._safe_loop_end(s.end)};")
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
                cmps = [f"(unsigned)_mm512_cmp_ps_mask({vc}, {vth}, _CMP_GT_OQ)" for _, vc in chunks]
                mvar = self.fresh("_gm")
                self.emit(f"unsigned {mvar} = {' | '.join(cmps)};")
                hit_cond = mvar
            elif isa == "avx2":
                cmps = [f"_mm256_movemask_ps(_mm256_cmp_ps({vc}, {vth}, _CMP_GT_OQ))" for _, vc in chunks]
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
            st_sub = subst_ident(info["st"], var, si)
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
        if not (isinstance(s.start, Num) and not num_is_float(s.start.raw) and int(s.start.raw, 0) == 0):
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
        self.emit(f"const size_t {end} = {self._safe_loop_end(s.end)};")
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

    def _emit_argmax_step(self, chunks: list[dict[str, Any]], var: str, acc: str, isa: str, lanes: int) -> None:
        red0 = chunks[0]["red"]
        bv, bi, idx_cast = red0["acc"], red0["idx"], red0["idx_cast"]
        step = lanes * len(chunks)
        for p in chunks:
            for line in p["pre"]:
                self.emit(line)
        if isa == "avx512":
            cmps = [f"(unsigned)_mm512_cmp_ps_mask({p['red']['vexpr']}, {acc}, _CMP_GT_OQ)" for p in chunks]
            mvar = self.fresh("_am")
            self.emit(f"unsigned {mvar} = {' | '.join(cmps)};")
            hit_cond = mvar
        elif isa == "avx2":
            cmps = [f"_mm256_movemask_ps(_mm256_cmp_ps({p['red']['vexpr']}, {acc}, _CMP_GT_OQ))" for p in chunks]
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
                self.emit(
                    f"_mm256_storeu_ps({chunk_arr} + {off}, {p['red']['vexpr']});"
                    if isa == "avx2"
                    else f"vst1q_f32({chunk_arr} + {off}, {p['red']['vexpr']});"
                )
        ak = self.fresh("_ak")
        self.emit(f"for (size_t {ak} = 0; {ak} < {step}; ++{ak}) {{")
        self.ind += 1
        self.emit(f"if ({chunk_arr}[{ak}] > {bv}) {{ {bv} = {chunk_arr}[{ak}]; {bi} = {idx_cast}({var} + {ak}); }}")
        self.ind -= 1
        self.emit("}")
        self.emit(f"{acc} = {self.vset1(isa, 'f32', bv)};")
        self.ind -= 1
        self.emit("}")

    def emit_plan(self, plans: list[dict[str, Any]], s: For, end: str, env: dict[str, Type], isa: str) -> None:
        var, lanes, red = s.var, VLANES[isa], plans[0]["red"]
        reds = plans[0].get("reds") or ([red] if red is not None else [])
        is_sum = bool(reds) and all(r["kind"] == "sum" for r in reds)
        is_argmax = len(reds) == 1 and reds[0]["kind"] == "argmax"
        is_single_sum = len(reds) == 1 and reds[0]["kind"] == "sum"
        is_single_max = len(reds) == 1 and reds[0]["kind"] == "max"
        max_fn = "_mm512_max_ps" if isa == "avx512" else ("_mm256_max_ps" if isa == "avx2" else "vmaxq_f32")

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
            init = r["acc"] if r["kind"] == "argmax" else ("0" if r["kind"] == "sum" else "-INFINITY")
            self.emit(f"{self.vtype(isa, 'f32')} {acc} = {self.vset1(isa, 'f32', init)};")
            accs.append(acc)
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
                    self.emit(
                        f"_mm256_storeu_ps({tmp}, {acc});" if isa == "avx2" else f"vst1q_f32({tmp}, {acc});"
                    )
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
            if num_is_float(e.raw):
                if e.ty and e.ty.base == "f64":
                    return e.raw
                if e.ty and e.ty.base == "f32":
                    return e.raw + "f"
                return e.raw
            val = int(e.raw, 0)
            if e.ty and e.ty.base == "u64" and val > 0x7FFFFFFFFFFFFFFF:
                return f"{e.raw}ULL"
            if e.ty and e.ty.base == "i64" and (val > 0x7FFFFFFF or val < -0x80000000):
                return f"{e.raw}LL"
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
            if (
                e.name in self._kulisch_accs
                and e.name in self._kulisch_declared
                and self._kulisch_raw_depth == 0
                and e.name not in getattr(self, "_ren", {})
            ):
                _, kc = self._kulisch_accs[e.name]
                return f"({e.name} + {kc})"
            return e.name
        if isinstance(e, Cast):
            t = self.ck.resolve(e.type, allow_dynamic=False)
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
            if e.base.ty is not None and e.base.ty.ptr:
                return f"({base})->{e.name}"
            return f"{base}.{e.name}"
        if isinstance(e, Index):
            ptr, off, _dims = self.index_parts(e)
            if e.ty and e.ty.is_array:
                return f"({ptr} + {off})"
            return f"({ptr})[{off}]"
        if isinstance(e, Slice):
            bt = e.base.ty
            stride = _stride_expr(bt.dims[1:]) if bt is not None else "1"
            off = self.expr(e.lo) if stride == "1" else f"({self.expr(e.lo)})*{stride}"
            return f"({self.expr(e.base)} + {off})"
        raise XLError(f"codegen: unhandled expr {type(e).__name__}")

    def index_parts(self, e: Index) -> tuple[str, str, tuple[int | str, ...]]:
        base_ty = e.base.ty
        assert base_ty is not None
        ptr = self.expr(e.base) if base_ty.is_array else ""
        if isinstance(e.base, Ident):
            ptr = e.base.name
        elif isinstance(e.base, Index):
            ptr = self.expr(e.base)
        elif base_ty.ptr and not base_ty.dims:
            ptr = self.expr(e.base)
        terms = []
        loc = f"{os.path.basename(e.file or 'module.xl')}:{e.line}"
        for k, ix in enumerate(e.indices):
            stride = _stride_expr(base_ty.dims[k + 1:])
            idx = self.expr(ix)
            if not isinstance(ix, Num) and not (ix.ty and ix.ty.base == "usize"):
                idx = f"(size_t)({idx})"
            if self.bounds_check and base_ty.is_array and k < len(base_ty.dims):
                dim_expr = _dim_c(base_ty.dims[k])
                idx = f'xl_bounds_check((size_t)({idx}), {dim_expr}, "{loc}")'
            terms.append(idx if stride == "1" else f"({idx})*{stride}")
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
                return f"(1.0f/({('sqrtf' if suff else 'sqrt')}({args[0]})))" if suff == "f" else f"(1.0/(sqrt({args[0]})))"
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
            return (
                f"xl_ternlog_u32((uint32_t)({args[0]}), (uint32_t)({args[1]}), "
                f"(uint32_t)({args[2]}), (uint32_t)({args[3]}))"
            )
        if n == "b243_pack5":
            return (
                f"xl_b243_pack5((int32_t)({args[0]}), (int32_t)({args[1]}), "
                f"(int32_t)({args[2]}), (int32_t)({args[3]}), (int32_t)({args[4]}))"
            )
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
        # ---- Algebraic Jewels builtins ----
        if n in ("add_m61", "sub_m61", "mul_m61"):
            return f"xl_{n}((uint64_t)({args[0]}) % XL_MERSENNE61, (uint64_t)({args[1]}) % XL_MERSENNE61)"
        if n == "freivalds_matmul_m61":
            return (
                f"xl_freivalds_matmul_m61((const int64_t *)({args[0]}), (const int64_t *)({args[1]}), "
                f"(const int64_t *)({args[2]}), (size_t)({args[3]}), (size_t)({args[4]}), "
                f"(size_t)({args[5]}), (uint64_t)({args[6]}))"
            )
        if n == "freivalds_matvec_m61":
            return (
                f"xl_freivalds_matvec_m61((const int64_t *)({args[0]}), (const int64_t *)({args[1]}), "
                f"(const int64_t *)({args[2]}), (size_t)({args[3]}), (size_t)({args[4]}), "
                f"(uint64_t)({args[5]}))"
            )
        if n == "kulisch92_dot_f64":
            return f"xl_kulisch92_dot_f64({args[0]}, {args[1]}, (size_t)({args[2]}))"
        if n == "kulisch32_dot_f32":
            return f"xl_kulisch32_dot_f32({args[0]}, {args[1]}, (size_t)({args[2]}))"
        if n == "welford_mean_f32":
            return f"xl_welford_mean_f32({args[0]}, (size_t)({args[1]}))"
        if n == "welford_var_f32":
            return f"xl_welford_var_f32({args[0]}, (size_t)({args[1]}))"
        if n == "valuation_rbf_ucut":
            return f"xl_valuation_rbf_ucut((float)({args[0]}))"
        if n == "valuation_rbf_keep_f32":
            return f"xl_valuation_rbf_keep_f32((float)({args[0]}), (uint32_t)({args[1]}))"
        if n == "hist_logsumexp_u8":
            return f"xl_hist_logsumexp_u8({args[0]}, (size_t)({args[1]}), {args[2]}, (double)({args[3]}))"
        if n == "freivalds_bf16_matvec_m61":
            return (
                f"xl_freivalds_bf16_matvec_m61((const uint16_t *)({args[0]}), (const uint16_t *)({args[1]}), "
                f"(const uint64_t *)({args[2]}), (size_t)({args[3]}), (size_t)({args[4]}), (uint64_t)({args[5]}))"
            )
        if n == "freivalds_conv1d_m61":
            return (
                f"xl_freivalds_conv1d_m61((const int64_t *)({args[0]}), (size_t)({args[1]}), "
                f"(const int64_t *)({args[2]}), (size_t)({args[3]}), (const int64_t *)({args[4]}), (uint64_t)({args[5]}))"
            )
        if n == "freivalds_dist2_m61":
            return (
                f"xl_freivalds_dist2_m61((const int64_t *)({args[0]}), (const int64_t *)({args[1]}), "
                f"(const int64_t *)({args[2]}), (size_t)({args[3]}), (size_t)({args[4]}), (size_t)({args[5]}), (uint64_t)({args[6]}))"
            )
        if n in ("up_signsafe", "down_signsafe"):
            return f"xl_{n}((double)({args[0]}), (double)({args[1]}), (double)({args[2]}))"
        if n in ("box_dot_ub", "box_abs_lb"):
            return f"xl_{n}({args[0]}, {args[1]}, {args[2]}, (size_t)({args[3]}))"
        # ---- Cert / Views / Warp / IO / Heap ----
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
            return (
                f"xl_view2d_{elem}_make({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}), "
                f"(ptrdiff_t)({args[3]}), (ptrdiff_t)({args[4]}))"
            )
        if n == "view2d_transpose":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view2d_f32"
            return f"xl_{vb}_transpose({args[0]})"
        if n == "view2d_subview":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view2d_f32"
            return (
                f"xl_{vb}_subview({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}), "
                f"(size_t)({args[3]}), (size_t)({args[4]}), {args[5]})"
            )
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
    "/* generated by xlc v2.0 --target wasm (freestanding, 0 imports) - do not edit */",
    "#include <stdbool.h>",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#define XL_MERSENNE61 ((1ULL << 61) - 1ULL)",
    "#define XL_EFT_VOL volatile",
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
    "/* freestanding memory ops (zero libc imports) */",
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
    "/* overflow- and OOM-safe bump allocator over linear memory */",
    "#if defined(__wasm__)",
    "extern unsigned char __heap_base;",
    "static size_t _xl_wasm_top = 0;",
    '__attribute__((export_name("xl_wasm_reset")))',
    "void xl_wasm_reset(void) { _xl_wasm_top = (size_t)&__heap_base; }",
    '__attribute__((export_name("xl_wasm_alloc")))',
    "uint32_t xl_wasm_alloc(uint32_t bytes) {",
    "    if (_xl_wasm_top == 0) _xl_wasm_top = (size_t)&__heap_base;",
    "    if (_xl_wasm_top > (size_t)UINT32_MAX - 15u) return 0u;",
    "    size_t aligned = (_xl_wasm_top + 15u) & ~(size_t)15u;",
    "    if ((size_t)bytes > (size_t)UINT32_MAX - aligned) return 0u;",
    "    size_t next = aligned + (size_t)bytes;",
    "    size_t mem_bytes = (size_t)__builtin_wasm_memory_size(0) * 65536u;",
    "    if (next > mem_bytes) {",
    "        size_t delta = next - mem_bytes;",
    "        if (delta > (size_t)UINT32_MAX - 65535u) return 0u;",
    "        size_t need = (delta + 65535u) / 65536u;",
    "        size_t prev = __builtin_wasm_memory_grow(0, need);",
    "        if (prev == (size_t)-1) return 0u;",
    "    }",
    "    _xl_wasm_top = next;",
    "    return (uint32_t)aligned;",
    "}",
    "#endif",
    "",
    "/* bit reinterpretation */",
    "static inline uint32_t xl_bits_f32(float x) { uint32_t u; xl_wasm_memcpy(&u, &x, 4); return u; }",
    "static inline float xl_from_bits_f32(uint32_t u) { float x; xl_wasm_memcpy(&x, &u, 4); return x; }",
    "static inline uint64_t xl_bits_f64(double x) { uint64_t u; xl_wasm_memcpy(&u, &x, 8); return u; }",
    "static inline double xl_from_bits_f64(uint64_t u) { double x; xl_wasm_memcpy(&x, &u, 8); return x; }",
    "static inline uint32_t xl_lcg_next(uint32_t s) { return s * 1664525u + 1013904223u; }",
    "static inline int xl_popcount(uint64_t x) { return __builtin_popcountll(x); }",
    "static inline float xl_clamp_f(float x, float lo, float hi) { return x != x ? x : (x < lo ? lo : (x > hi ? hi : x)); }",
    "static inline double xl_clamp_d(double x, double lo, double hi) { return x != x ? x : (x < lo ? lo : (x > hi ? hi : x)); }",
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
    "    if (x != x) return x;",
    "    if (x > 88.7f) return INFINITY;",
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
    "    if (x != x) return x;",
    "    if (x > 709.78) return xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    if (x < -708.0) return 0.0;",
    "    double k = __builtin_floor(x * 1.4426950408889634 + 0.5);",
    "    double r = x - k * 0.6931471805599453;",
    "    double p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666 + r * (0.041666666666666664 + r * (0.008333333333333333 + r * (0.001388888888888889 + r * 0.0001984126984126984))))));",
    "    int ki = (int)k + 1023;",
    "    if (ki <= 0) return 0.0;",
    "    if (ki >= 2047) return xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    return p * xl_from_bits_f64((uint64_t)ki << 52);",
    "}",
    "static inline float xl_exp2_f32(float x) { return xl_exp_fast(x * 0.6931471805599453f); }",
    "static inline float xl_log_fast(float x) {",
    "    if (x != x) return x;",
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
    "static inline double xl_log_d(double x) {",
    "    if (x != x) return x;",
    "    if (x <= 0.0) return -xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    uint64_t u = xl_bits_f64(x);",
    "    int e = (int)((u >> 52) & 0x7FFu) - 1023;",
    "    double m = xl_from_bits_f64((u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL);",
    "    if (m > 1.4142135623730951) { m *= 0.5; e += 1; }",
    "    double t = (m - 1.0) / (m + 1.0);",
    "    double t2 = t * t;",
    "    double l = 2.0 * t * (1.0 + t2 * (1.0/3.0 + t2 * (1.0/5.0 + t2 * (1.0/7.0 + t2 * (1.0/9.0 + t2 * (1.0/11.0 + t2 * (1.0/13.0)))))));",
    "    return l + (double)e * 0.6931471805599453;",
    "}",
    "static inline float xl_log2_f32(float x) { return xl_log_fast(x) * 1.4426950408889634f; }",
    "static inline float xl_pow_f32(float a, float b) { return a == 0.0f ? (b > 0.0f ? 0.0f : 1.0f) : xl_exp_fast(b * xl_log_fast(xl_fabsf(a))); }",
    "static inline float xl_sin_f32(float x) {",
    "    const float inv2p = 0.15915494309189535f, tp = 6.283185307179586f;",
    "    x -= tp * __builtin_floorf(x * inv2p + 0.5f);",
    "    float x2 = x * x;",
    "    return x * (1.0f + x2 * (-0.16666667f + x2 * (0.008333334f + x2 * (-0.0001984127f + x2 * 2.7557319e-6f))));",
    "}",
    "static inline float xl_cos_f32(float x) { return xl_sin_f32(x + 1.5707963267948966f); }",
    "static inline float xl_tan_f32(float x) { return xl_sin_f32(x) / xl_cos_f32(x); }",
    "static inline float xl_sigmoid_f(float x) { return 1.0f / (1.0f + xl_exp_fast(-x)); }",
    "static inline double xl_sigmoid_d(double x) { return 1.0 / (1.0 + xl_exp_d(-x)); }",
    "static inline float xl_sigmoid_fast(float x) { return xl_sigmoid_f(x); }",
    "static inline float xl_silu_fast(float x) { return x * xl_sigmoid_f(x); }",
    "static inline float xl_tanh_fast(float x) {",
    "    if (x != x) return x;",
    "    if (x > 15.0f) return 1.0f;",
    "    if (x < -15.0f) return -1.0f;",
    "    float e2 = xl_exp_fast(2.0f * x);",
    "    return (e2 - 1.0f) / (e2 + 1.0f);",
    "}",
    "static inline double xl_tanh_d(double x) {",
    "    if (x != x) return x;",
    "    if (x > 20.0) return 1.0;",
    "    if (x < -20.0) return -1.0;",
    "    double e2 = xl_exp_d(2.0 * x);",
    "    return (e2 - 1.0) / (e2 + 1.0);",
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
    "static inline double xl_erf_d(double x) { return (double)xl_erf_fast((float)x); }",
    "static inline float xl_normcdf(float x) { return 0.5f * (1.0f + xl_erf_fast(x * 0.7071067811865476f)); }",
    "static inline float xl_normcdf_fast(float x) { return xl_normcdf(x); }",
    "static inline float xl_spear_gelu_quintic_f32(float x) {",
    "    const float xl_a = 0.200055340257f, xl_off = 0.01104961f;",
    "    float t = xl_a * x + 0.5f;",
    "    if (t <= 0.0f) return -xl_off;",
    "    if (t >= 1.0f) return x - xl_off;",
    "    float t2 = t * t;",
    "    return x * (t2 * t * (6.0f * t2 - 15.0f * t + 10.0f)) - xl_off;",
    "}",
    "static inline float xl_spear_tanh_v2_f32(float x) {",
    "    float ax = x < 0.0f ? -x : x;",
    "    if (ax > 4.0f) return x < 0.0f ? -1.0f : 1.0f;",
    "    float y = x * x;",
    "    float num = (5.3489803050918937e-4f * y + 9.698180983083457e-2f) * y + 9.996715537478188e-1f;",
    "    float den = (1.1314013257928818e-2f * y + 4.2892962681839714e-1f) * y + 1.0f;",
    "    return x * (num / den);",
    "}",
    "static inline float xl_spear_erf_v2_f32(float x) {",
    "    static const float en[5] = {1.1284175126690328f,0.1834827719482301f,0.05733736747309768f,0.002484300602066104f,3.7278535047574997e-6f};",
    "    static const float ed[6] = {1.0f,0.49647158967186056f,0.11491028209626303f,0.016171742220534337f,1.8665647760964934e-4f,-1.7440180740707955e-7f};",
    "    float sgn = x < 0.0f ? -1.0f : 1.0f, ax = x < 0.0f ? -x : x;",
    "    if (ax > 3.5f) return sgn;",
    "    float y = ax * ax;",
    "    float num = (((en[4]*y + en[3])*y + en[2])*y + en[1])*y + en[0];",
    "    float den = ((((ed[5]*y + ed[4])*y + ed[3])*y + ed[2])*y + ed[1])*y + ed[0];",
    "    return sgn * ax * (num / den);",
    "}",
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
    "static inline uint64_t xl_add_m61(uint64_t a, uint64_t b) { uint64_t s = a + b; return s >= XL_MERSENNE61 ? s - XL_MERSENNE61 : s; }",
    "static inline uint64_t xl_sub_m61(uint64_t a, uint64_t b) { return a >= b ? a - b : a + XL_MERSENNE61 - b; }",
    "static inline uint64_t xl_mul_m61(uint64_t a, uint64_t b) { uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32, b0 = b & 0xFFFFFFFFULL, b1 = b >> 32; uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1; uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL); uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32); uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32); uint64_t s = (lo & XL_MERSENNE61) + ((hi << 3) | (lo >> 61)); if (s >= XL_MERSENNE61) s -= XL_MERSENNE61; if (s >= XL_MERSENNE61) s -= XL_MERSENNE61; return s; }",
    "static inline uint32_t xl_valuation_rbf_ucut(float tau) { if (!(tau > 0.0f)) return 0x7F800000u; if (tau >= 1.0f) return 0u; double neg_l = -xl_log_d((double)tau); double xt = __builtin_sqrt(neg_l > 0.0 ? neg_l * (1.0 + 1e-10) : 0.0); float xf = (float)xt; uint32_t u = xl_bits_f32(xf) & 0x7FFFFFFFu; if ((double)xf < xt && u < 0x7F800000u) u += 1u; return u; }",
    "static inline int32_t xl_valuation_rbf_keep_f32(float x, uint32_t u_cut) { uint32_t u = xl_bits_f32(x) & 0x7FFFFFFFu; return (u <= u_cut || u > 0x7F800000u) ? 1 : 0; }",
    "static inline double xl_up_signsafe(double x, double eta_rel, double delta_abs) { return x + xl_fabs(x) * eta_rel + delta_abs; }",
    "static inline double xl_down_signsafe(double x, double eta_rel, double delta_abs) { return x - xl_fabs(x) * eta_rel - delta_abs; }",
    "static inline double xl_box_dot_ub(const float *q, const float *lo_box, const float *hi_box, size_t dim) { if (!q || !lo_box || !hi_box || dim == 0) return 0.0; double hi = 0.0, abs_sum = 0.0; for (size_t i = 0; i < dim; ++i) { double qi = (double)q[i]; double t = qi >= 0.0 ? qi * (double)hi_box[i] : qi * (double)lo_box[i]; hi += t; abs_sum += xl_fabs(t); } return hi + abs_sum * ((double)(dim + 2) * 4.440892098500626e-16); }",
    "static inline double xl_box_abs_lb(const float *q, const float *lo_box, const float *hi_box, size_t dim) { if (!q || !lo_box || !hi_box || dim == 0) return 0.0; double lo = 0.0, hi = 0.0, abs_lo = 0.0, abs_hi = 0.0; for (size_t i = 0; i < dim; ++i) { double qi = (double)q[i]; double tl = qi >= 0.0 ? qi * (double)lo_box[i] : qi * (double)hi_box[i]; double th = qi >= 0.0 ? qi * (double)hi_box[i] : qi * (double)lo_box[i]; lo += tl; hi += th; abs_lo += xl_fabs(tl); abs_hi += xl_fabs(th); } double eta = (double)(dim + 2) * 4.440892098500626e-16; double lb = lo - abs_lo * eta; double ub = hi + abs_hi * eta; if (lb <= 0.0 && ub >= 0.0) return 0.0; return lb > 0.0 ? lb : -ub; }",
    "static inline double xl_hist_logsumexp_u8(const uint8_t *codes, size_t n, const float *lut256, double beta) { uint32_t hist[256] = {0}; for (size_t i = 0; i < n; ++i) hist[codes[i]]++; double m = -1e308; for (int b = 0; b < 256; ++b) if (hist[b]) { double v = beta * (double)lut256[b]; if (v > m) m = v; } if (m == -1e308) return m; double s = 0.0; for (int b = 0; b < 256; ++b) if (hist[b]) s += (double)hist[b] * xl_exp_d(beta * (double)lut256[b] - m); return m + xl_log_d(s); }",
    "/* packed format built-ins */",
    "static inline uint8_t xl_b243_pack5(int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4) { int32_t d0 = t0 < -1 ? 0 : (t0 > 1 ? 2 : t0 + 1); int32_t d1 = t1 < -1 ? 0 : (t1 > 1 ? 2 : t1 + 1); int32_t d2 = t2 < -1 ? 0 : (t2 > 1 ? 2 : t2 + 1); int32_t d3 = t3 < -1 ? 0 : (t3 > 1 ? 2 : t3 + 1); int32_t d4 = t4 < -1 ? 0 : (t4 > 1 ? 2 : t4 + 1); return (uint8_t)(d0 + 3 * (d1 + 3 * (d2 + 3 * (d3 + 3 * d4)))); }",
    "static inline int32_t xl_b243_unpack(uint8_t b, uint32_t idx) { static const uint32_t p3[5] = {1u, 3u, 9u, 27u, 81u}; if (idx >= 5u) return 0; return (int32_t)(((uint32_t)b / p3[idx]) % 3u) - 1; }",
    "static inline uint8_t xl_int4_pack2(int32_t lo, int32_t hi) { return (uint8_t)(((uint32_t)lo & 0xFu) | (((uint32_t)hi & 0xFu) << 4)); }",
    "static inline int32_t xl_int4_lo(uint8_t b) { int32_t v = (int32_t)((uint32_t)b & 0xFu); return (v >= 8) ? (v - 16) : v; }",
    "static inline int32_t xl_int4_hi(uint8_t b) { int32_t v = (int32_t)(((uint32_t)b >> 4) & 0xFu); return (v >= 8) ? (v - 16) : v; }",
    "static inline float xl_bf16_to_f32(uint16_t bits) { return xl_from_bits_f32((uint32_t)bits << 16); }",
    "static inline uint16_t xl_f32_to_bf16(float x) { uint32_t u = xl_bits_f32(x); if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (uint16_t)((u >> 16) | 0x0040u); return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }",
    "/* Kulisch EFT with volatile intermediates + pure Veltkamp TwoProd (zero libm fma import) */",
    "static inline void xl_kulisch_add_f64(double *sum, double *comp, double x) { XL_EFT_VOL double s0 = *sum; XL_EFT_VOL double x0 = x; XL_EFT_VOL double s = s0 + x0; XL_EFT_VOL double v = s - s0; XL_EFT_VOL double bv = s - v; XL_EFT_VOL double da = s0 - bv; XL_EFT_VOL double db = x0 - v; *sum = s; *comp += da + db; }",
    "static inline void xl_kulisch_add_f32(float *sum, float *comp, float x) { XL_EFT_VOL float s0 = *sum; XL_EFT_VOL float x0 = x; XL_EFT_VOL float s = s0 + x0; XL_EFT_VOL float v = s - s0; XL_EFT_VOL float bv = s - v; XL_EFT_VOL float da = s0 - bv; XL_EFT_VOL float db = x0 - v; *sum = s; *comp += da + db; }",
    "static inline void xl_kulisch_fma_f64(double *sum, double *comp, double a, double b) { XL_EFT_VOL double p = a * b; XL_EFT_VOL double ca = 134217729.0 * a; XL_EFT_VOL double ah = ca - (ca - a); XL_EFT_VOL double al = a - ah; XL_EFT_VOL double cb = 134217729.0 * b; XL_EFT_VOL double bh = cb - (cb - b); XL_EFT_VOL double bl = b - bh; XL_EFT_VOL double pe = ((ah * bh - p) + ah * bl + al * bh) + al * bl; xl_kulisch_add_f64(sum, comp, p); *comp += pe; }",
    "static inline void xl_kulisch_fma_f32(float *sum, float *comp, float a, float b) { XL_EFT_VOL float p = a * b; XL_EFT_VOL float ca = 4097.0f * a; XL_EFT_VOL float ah = ca - (ca - a); XL_EFT_VOL float al = a - ah; XL_EFT_VOL float cb = 4097.0f * b; XL_EFT_VOL float bh = cb - (cb - b); XL_EFT_VOL float bl = b - bh; XL_EFT_VOL float pe = ((ah * bh - p) + ah * bl + al * bh) + al * bl; xl_kulisch_add_f32(sum, comp, p); *comp += pe; }",
    "static inline void xl_kulisch_combine_f64(double *s1, double *c1, double s2, double c2) { xl_kulisch_add_f64(s1, c1, s2); *c1 += c2; }",
    "static inline void xl_kulisch_combine_f32(float *s1, float *c1, float s2, float c2) { xl_kulisch_add_f32(s1, c1, s2); *c1 += c2; }",
    "static inline float xl_warp_reduce_sum_f32(float v) { return v; }",
    "static inline float xl_warp_reduce_max_f32(float v) { return v; }",
    "static inline double xl_warp_reduce_sum_f64(double v) { return v; }",
    "static inline int32_t xl_dp4a_s8(uint32_t a, uint32_t b, int32_t acc) { int32_t sum = acc; for (int k = 0; k < 4; ++k) { uint32_t ba = (a >> (k * 8)) & 0xFFu; uint32_t bb = (b >> (k * 8)) & 0xFFu; int32_t sa = (ba >= 128u) ? ((int32_t)ba - 256) : (int32_t)ba; int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb; sum += sa * sb; } return sum; }",
    "static inline int32_t xl_dp4a_u8s8(uint32_t a, uint32_t b, int32_t acc) { int32_t sum = acc; for (int k = 0; k < 4; ++k) { int32_t ua = (int32_t)((a >> (k * 8)) & 0xFFu); uint32_t bb = (b >> (k * 8)) & 0xFFu; int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb; sum += ua * sb; } return sum; }",
    "static inline uint32_t xl_fitq2_hash_u32(uint32_t st, uint32_t lane) { static const uint32_t k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u}; static const uint32_t k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u}; uint32_t ph = lane & 3u; return (lane & 4u) ? (st * k1[ph]) : (st * k0[ph]); }",
    "/* dynamic & strided views (overflow-safe, freestanding) */",
    "typedef struct { float *data; size_t len; ptrdiff_t stride; } xl_view1d_f32;",
    "typedef struct { float *data; size_t rows; size_t cols; ptrdiff_t row_stride; ptrdiff_t col_stride; } xl_view2d_f32;",
    "static inline xl_view1d_f32 xl_view1d_f32_make(float *data, size_t len, ptrdiff_t stride) { xl_view1d_f32 v = {data, len, stride}; return v; }",
    "static inline int xl_view1d_f32_slice(xl_view1d_f32 src, size_t start, size_t len, ptrdiff_t step, xl_view1d_f32 *out) { if (!out || step == 0) return -1; if (len == 0) { out->data = src.data; out->len = 0; out->stride = src.stride * step; return 0; } if (start >= src.len) return -1; ptrdiff_t last = (ptrdiff_t)start + (ptrdiff_t)(len - 1) * step; if (last < 0 || (size_t)last >= src.len) return -1; out->data = src.data + (ptrdiff_t)start * src.stride; out->len = len; out->stride = src.stride * step; return 0; }",
    "static inline float xl_view1d_f32_get(xl_view1d_f32 v, size_t i) { return v.data[(ptrdiff_t)i * v.stride]; }",
    "static inline void xl_view1d_f32_set(xl_view1d_f32 v, size_t i, float val) { v.data[(ptrdiff_t)i * v.stride] = val; }",
    "static inline xl_view2d_f32 xl_view2d_f32_make(float *data, size_t rows, size_t cols, ptrdiff_t rs, ptrdiff_t cs) { xl_view2d_f32 v = {data, rows, cols, rs, cs}; return v; }",
    "static inline xl_view2d_f32 xl_view2d_f32_transpose(xl_view2d_f32 v) { xl_view2d_f32 t = {v.data, v.cols, v.rows, v.col_stride, v.row_stride}; return t; }",
    "static inline int xl_view2d_f32_subview(xl_view2d_f32 src, size_t r0, size_t c0, size_t rows, size_t cols, xl_view2d_f32 *out) { if (!out || r0 > src.rows || rows > src.rows - r0 || c0 > src.cols || cols > src.cols - c0) return -1; out->data = src.data + (ptrdiff_t)r0 * src.row_stride + (ptrdiff_t)c0 * src.col_stride; out->rows = rows; out->cols = cols; out->row_stride = src.row_stride; out->col_stride = src.col_stride; return 0; }",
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
    "static inline int xl_view2d_f64_subview(xl_view2d_f64 src, size_t r0, size_t c0, size_t rows, size_t cols, xl_view2d_f64 *out) { if (!out || r0 > src.rows || rows > src.rows - r0 || c0 > src.cols || cols > src.cols - c0) return -1; out->data = src.data + (ptrdiff_t)r0 * src.row_stride + (ptrdiff_t)c0 * src.col_stride; out->rows = rows; out->cols = cols; out->row_stride = src.row_stride; out->col_stride = src.col_stride; return 0; }",
    "static inline double xl_view2d_f64_get(xl_view2d_f64 v, size_t r, size_t c) { return v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride]; }",
    "static inline void xl_view2d_f64_set(xl_view2d_f64 v, size_t r, size_t c, double val) { v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride] = val; }",
    "",
]

_WASM_JEWELS_EXT_SYMS = (
    "xl_kulisch92_dot_f64",
    "xl_kulisch32_dot_f32",
    "xl_welford_mean_f32",
    "xl_welford_var_f32",
    "xl_freivalds_matmul_m61",
    "xl_freivalds_matvec_m61",
    "xl_freivalds_bf16_matvec_m61",
    "xl_freivalds_conv1d_m61",
    "xl_freivalds_dist2_m61",
)

WASM_JEWELS_EXTENDED: list[str] = [
    "/* Lazy freestanding Algebraic Jewels (0 libc imports, 0 __multi3, arena scratch > 512) */",
    "static uint64_t _xl_w_fv_nonce = 0ULL;",
    "static inline uint64_t xl_w_fv_splitmix64(uint64_t *st) { uint64_t z = (*st += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }",
    "static inline uint64_t xl_w_rand_m61(uint64_t *rng) { uint64_t v = xl_w_fv_splitmix64(rng) & XL_MERSENNE61; return v == XL_MERSENNE61 ? 0ULL : v; }",
    "static inline void xl_w_mul64_128(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo) { uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32, b0 = b & 0xFFFFFFFFULL, b1 = b >> 32; uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1; uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL); *lo = (p00 & 0xFFFFFFFFULL) | (mid << 32); *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32); }",
    "static inline uint64_t xl_w_i64_to_m61(int64_t v) { if (v >= 0) return (uint64_t)v % XL_MERSENNE61; uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL; uint64_t r = mag % XL_MERSENNE61; return r == 0ULL ? 0ULL : (XL_MERSENNE61 - r); }",
    "static inline uint64_t xl_w_bf16_dyadic_to_m61(uint16_t bits) { uint64_t sign = (uint64_t)(bits >> 15); int exp = (int)((bits >> 7) & 0xFFu); uint64_t frac = (uint64_t)(bits & 0x7Fu); if (exp == 0xFF) return 0ULL; uint64_t mant; int e; if (exp == 0) { if (frac == 0ULL) return 0ULL; mant = frac; e = -133; } else { mant = 128ULL + frac; e = exp - 134; } int emod = ((e % 61) + 61) % 61; uint64_t v = xl_mul_m61(mant, 1ULL << (unsigned)emod); return (sign && v != 0ULL) ? (XL_MERSENNE61 - v) : v; }",
    "static inline uint64_t *xl_w_scratch_u64(size_t n, uint64_t *stk, size_t *saved_top, int *used_arena) {",
    "    if (n <= 512) return stk;",
    "#if defined(__wasm__)",
    "    if (_xl_wasm_top == 0) _xl_wasm_top = (size_t)&__heap_base;",
    "    *saved_top = _xl_wasm_top;",
    "    if (n > (size_t)UINT32_MAX / 8u) return (uint64_t *)0;",
    "    uint32_t ptr = xl_wasm_alloc((uint32_t)(n * 8u));",
    "    if (!ptr) { _xl_wasm_top = *saved_top; return (uint64_t *)0; }",
    "    *used_arena = 1;",
    "    return (uint64_t *)(uintptr_t)ptr;",
    "#else",
    "    (void)saved_top; (void)used_arena;",
    "    return (uint64_t *)0;",
    "#endif",
    "}",
    "static inline void xl_w_scratch_restore(size_t saved_top, int used_arena) {",
    "#if defined(__wasm__)",
    "    if (used_arena) _xl_wasm_top = saved_top;",
    "#else",
    "    (void)saved_top; (void)used_arena;",
    "#endif",
    "}",
    "static inline int xl_freivalds_matmul_m61(const int64_t *mat_c, const int64_t *mat_a, const int64_t *mat_b, size_t m, size_t k, size_t n, uint64_t seed) {",
    "    if (m == 0 || k == 0 || n == 0) return 1;",
    "    if (!mat_c || !mat_a || !mat_b) return 0;",
    "    uint64_t r_stk[512], u_stk[512]; size_t s1 = 0, s2 = 0; int a1 = 0, a2 = 0;",
    "    uint64_t *r = xl_w_scratch_u64(n, r_stk, &s1, &a1); if (!r) return 0;",
    "    uint64_t *u = xl_w_scratch_u64(k, u_stk, &s2, &a2); if (!u) { xl_w_scratch_restore(s1, a1); return 0; }",
    "    uint64_t rng = seed ? seed : (0x9e3779b97f4a7c15ULL ^ ((uint64_t)m * 1315423911ULL) ^ ((uint64_t)k * 2654435761ULL) ^ ((uint64_t)n * 2246822519ULL) ^ ((++_xl_w_fv_nonce) * 0xbf58476d1ce4e5b9ULL));",
    "    int ok = 1;",
    "    for (int probe = 0; probe < 2 && ok; ++probe) {",
    "        for (size_t j = 0; j < n; ++j) r[j] = xl_w_rand_m61(&rng);",
    "        for (size_t t = 0; t < k; ++t) { const int64_t *bt = mat_b + t * n; uint64_t acc = 0ULL; for (size_t j = 0; j < n; ++j) acc = xl_add_m61(acc, xl_mul_m61(xl_w_i64_to_m61(bt[j]), r[j])); u[t] = acc; }",
    "        for (size_t i = 0; i < m; ++i) { const int64_t *ai = mat_a + i * k; const int64_t *ci = mat_c + i * n; uint64_t lhs = 0ULL, rhs = 0ULL; for (size_t t = 0; t < k; ++t) lhs = xl_add_m61(lhs, xl_mul_m61(xl_w_i64_to_m61(ai[t]), u[t])); for (size_t j = 0; j < n; ++j) rhs = xl_add_m61(rhs, xl_mul_m61(xl_w_i64_to_m61(ci[j]), r[j])); if (lhs != rhs) { ok = 0; break; } }",
    "    }",
    "    xl_w_scratch_restore(s2, a2); xl_w_scratch_restore(s1, a1);",
    "    return ok;",
    "}",
    "static inline int xl_freivalds_matvec_m61(const int64_t *y, const int64_t *mat_a, const int64_t *x, size_t m, size_t n, uint64_t seed) {",
    "    if (m == 0 || n == 0) return 1;",
    "    if (!y || !mat_a || !x) return 0;",
    "    uint64_t r_stk[512]; size_t s1 = 0; int a1 = 0;",
    "    uint64_t *r = xl_w_scratch_u64(m, r_stk, &s1, &a1); if (!r) return 0;",
    "    uint64_t rng = seed ? seed : (0x517cc1b727220a95ULL ^ ((uint64_t)m * 1315423911ULL) ^ ((uint64_t)n * 2654435761ULL) ^ ((++_xl_w_fv_nonce) * 0x94d049bb133111ebULL));",
    "    int ok = 1;",
    "    for (int probe = 0; probe < 2 && ok; ++probe) {",
    "        uint64_t ry = 0ULL; for (size_t i = 0; i < m; ++i) { r[i] = xl_w_rand_m61(&rng); ry = xl_add_m61(ry, xl_mul_m61(r[i], xl_w_i64_to_m61(y[i]))); }",
    "        uint64_t rAx = 0ULL; for (size_t j = 0; j < n; ++j) { uint64_t col = 0ULL; for (size_t i = 0; i < m; ++i) col = xl_add_m61(col, xl_mul_m61(r[i], xl_w_i64_to_m61(mat_a[i * n + j]))); rAx = xl_add_m61(rAx, xl_mul_m61(col, xl_w_i64_to_m61(x[j]))); }",
    "        if (ry != rAx) ok = 0;",
    "    }",
    "    xl_w_scratch_restore(s1, a1);",
    "    return ok;",
    "}",
    "static inline int xl_freivalds_bf16_matvec_m61(const uint16_t *w_bf16, const uint16_t *x, const uint64_t *y, size_t rows, size_t cols, uint64_t seed) {",
    "    if (rows == 0 || cols == 0) return 1;",
    "    if (!w_bf16 || !x || !y) return 0;",
    "    uint64_t r_stk[512]; size_t s1 = 0; int a1 = 0;",
    "    uint64_t *r = xl_w_scratch_u64(rows, r_stk, &s1, &a1); if (!r) return 0;",
    "    uint64_t rng = seed ? seed : (0x728f2f5c31e9a4d7ULL ^ ((uint64_t)rows * 1315423911ULL) ^ ((uint64_t)cols * 2654435761ULL) ^ ((++_xl_w_fv_nonce) * 0xbf58476d1ce4e5b9ULL));",
    "    int ok = 1;",
    "    for (int probe = 0; probe < 2 && ok; ++probe) {",
    "        uint64_t ry = 0ULL; for (size_t i = 0; i < rows; ++i) { r[i] = xl_w_rand_m61(&rng); ry = xl_add_m61(ry, xl_mul_m61(r[i], y[i] % XL_MERSENNE61)); }",
    "        uint64_t rWx = 0ULL; for (size_t j = 0; j < cols; ++j) { uint64_t col = 0ULL; for (size_t i = 0; i < rows; ++i) col = xl_add_m61(col, xl_mul_m61(r[i], xl_w_bf16_dyadic_to_m61(w_bf16[i * cols + j]))); rWx = xl_add_m61(rWx, xl_mul_m61(col, xl_w_bf16_dyadic_to_m61(x[j]))); }",
    "        if (ry != rWx) ok = 0;",
    "    }",
    "    xl_w_scratch_restore(s1, a1);",
    "    return ok;",
    "}",
    "static inline int xl_freivalds_conv1d_m61(const int64_t *x, size_t nx, const int64_t *w, size_t nw, const int64_t *y, uint64_t seed) {",
    "    if (nw == 0) return 1;",
    "    if (!x || !w || !y || nx < nw) return 0;",
    "    size_t ny = nx - nw + 1;",
    "    uint64_t rng = seed ? seed : (0x3c6ef372fe94f82aULL ^ ((uint64_t)nx * 1315423911ULL) ^ ((uint64_t)nw * 2654435761ULL) ^ ((++_xl_w_fv_nonce) * 0x9e3779b97f4a7c15ULL));",
    "    int ok = 1;",
    "    for (int probe = 0; probe < 2 && ok; ++probe) {",
    "        uint64_t r = xl_w_rand_m61(&rng); if (r == 0ULL) r = 1ULL;",
    "        uint64_t rpow = 1ULL, py = 0ULL;",
    "        for (size_t t = 0; t < ny; ++t) { py = xl_add_m61(py, xl_mul_m61(xl_w_i64_to_m61(y[t]), rpow)); rpow = xl_mul_m61(rpow, r); }",
    "        uint64_t r_ny = rpow, s = 0ULL, pxw = 0ULL;",
    "        for (size_t i = 0; i < nx; ++i) { s = xl_mul_m61(s, r); if (i < nw) s = xl_add_m61(s, xl_w_i64_to_m61(w[i])); if (i >= ny) s = xl_sub_m61(s, xl_mul_m61(xl_w_i64_to_m61(w[i - ny]), r_ny)); pxw = xl_add_m61(pxw, xl_mul_m61(xl_w_i64_to_m61(x[i]), s)); }",
    "        if (py != pxw) ok = 0;",
    "    }",
    "    return ok;",
    "}",
    "static inline int xl_freivalds_dist2_m61(const int64_t *q_mat, const int64_t *k_mat, const int64_t *d_mat, size_t nq, size_t nk, size_t dim, uint64_t seed) {",
    "    if (nq == 0 || nk == 0 || dim == 0) return 1;",
    "    if (!q_mat || !k_mat || !d_mat) return 0;",
    "    uint64_t u_stk[512]; size_t s1 = 0; int a1 = 0;",
    "    uint64_t *u = xl_w_scratch_u64(dim, u_stk, &s1, &a1); if (!u) return 0;",
    "    uint64_t rng = seed ? seed : (0xa54ff53a5f1d36f1ULL ^ ((uint64_t)nq * 1315423911ULL) ^ ((uint64_t)nk * 2654435761ULL) ^ ((uint64_t)dim * 2246822519ULL) ^ ((++_xl_w_fv_nonce) * 0x94d049bb133111ebULL));",
    "    int ok = 1;",
    "    for (int probe = 0; probe < 2 && ok; ++probe) {",
    "        uint64_t ps = xl_w_fv_splitmix64(&rng), r1 = ps, sum_r = 0ULL, s_kn = 0ULL;",
    "        for (size_t d = 0; d < dim; ++d) u[d] = 0ULL;",
    "        for (size_t j = 0; j < nk; ++j) { uint64_t rj = xl_w_rand_m61(&r1); sum_r = xl_add_m61(sum_r, rj); const int64_t *kj = k_mat + j * dim; uint64_t kn = 0ULL; for (size_t d = 0; d < dim; ++d) { uint64_t kv = xl_w_i64_to_m61(kj[d]); kn = xl_add_m61(kn, xl_mul_m61(kv, kv)); u[d] = xl_add_m61(u[d], xl_mul_m61(rj, kv)); } s_kn = xl_add_m61(s_kn, xl_mul_m61(rj, kn)); }",
    "        for (size_t i = 0; i < nq; ++i) { uint64_t r2 = ps; const int64_t *qi = q_mat + i * dim; const int64_t *di = d_mat + i * nk; uint64_t qn = 0ULL, qu = 0ULL; for (size_t d = 0; d < dim; ++d) { uint64_t qv = xl_w_i64_to_m61(qi[d]); qn = xl_add_m61(qn, xl_mul_m61(qv, qv)); qu = xl_add_m61(qu, xl_mul_m61(qv, u[d])); } uint64_t rhs = xl_sub_m61(xl_add_m61(xl_mul_m61(qn, sum_r), s_kn), xl_add_m61(qu, qu)); uint64_t lhs = 0ULL; for (size_t j = 0; j < nk; ++j) lhs = xl_add_m61(lhs, xl_mul_m61(xl_w_i64_to_m61(di[j]), xl_w_rand_m61(&r2))); if (lhs != rhs) { ok = 0; break; } }",
    "    }",
    "    xl_w_scratch_restore(s1, a1);",
    "    return ok;",
    "}",
    "#define XL_WK92_LIMBS 92",
    "#define XL_WK92_BIAS 2160",
    "#define XL_WK16_LIMBS 16",
    "#define XL_WK16_BIAS 336",
    "#define XL_WK_MASK48 ((1ULL << 48) - 1ULL)",
    "typedef struct { uint64_t pos[XL_WK92_LIMBS]; uint64_t neg[XL_WK92_LIMBS]; int has_nan, pos_inf, neg_inf; } xl_wk92_acc;",
    "typedef struct { uint64_t pos[XL_WK16_LIMBS]; uint64_t neg[XL_WK16_LIMBS]; int has_nan, pos_inf, neg_inf; } xl_wk16_acc;",
    "static inline void xl_wk_add_u128(uint64_t *limbs, size_t nl, uint64_t hi, uint64_t lo, int pos) {",
    "    size_t idx = (size_t)(pos / 48); unsigned off = (unsigned)(pos % 48);",
    "    uint64_t v0 = lo & XL_WK_MASK48, v1 = (lo >> 48) | ((hi & 0xFFFFFFFFULL) << 16), v2 = hi >> 32, add[4];",
    "    if (off == 0u) { add[0] = v0; add[1] = v1; add[2] = v2; add[3] = 0ULL; }",
    "    else { add[0] = (v0 << off) & XL_WK_MASK48; add[1] = ((v1 << off) | (v0 >> (48u - off))) & XL_WK_MASK48; add[2] = ((v2 << off) | (v1 >> (48u - off))) & XL_WK_MASK48; add[3] = v2 >> (48u - off); }",
    "    uint64_t carry = 0ULL;",
    "    for (int j = 0; j < 4 && idx + (size_t)j < nl; ++j) { uint64_t s = limbs[idx + (size_t)j] + add[j] + carry; limbs[idx + (size_t)j] = s & XL_WK_MASK48; carry = s >> 48; }",
    "    for (size_t j = idx + 4; carry && j < nl; ++j) { uint64_t s = limbs[j] + carry; limbs[j] = s & XL_WK_MASK48; carry = s >> 48; }",
    "}",
    "static inline uint32_t xl_wk_bit(const uint64_t *l, int i) { return i < 0 ? 0u : (uint32_t)((l[i / 48] >> (unsigned)(i % 48)) & 1ULL); }",
    "static inline int xl_wk_cmp(const uint64_t *a, const uint64_t *b, size_t n) { for (size_t j = n; j-- > 0; ) if (a[j] != b[j]) return a[j] > b[j] ? 1 : -1; return 0; }",
    "static inline void xl_wk_sub(uint64_t *dst, const uint64_t *a, const uint64_t *b, size_t n) { uint64_t br = 0ULL; for (size_t i = 0; i < n; ++i) { uint64_t bi = b[i] + br; if (a[i] >= bi) { dst[i] = a[i] - bi; br = 0ULL; } else { dst[i] = (a[i] + (1ULL << 48)) - bi; br = 1ULL; } } }",
    "static inline int xl_wk_msb(const uint64_t *m, size_t n) { for (size_t j = n; j-- > 0; ) if (m[j]) { int b = 47; while (b > 0 && !((m[j] >> (unsigned)b) & 1ULL)) --b; return (int)(j * 48) + b; } return -1; }",
    "static inline int xl_wk_sticky(const uint64_t *m, int top) { if (top <= 0) return 0; int full = top / 48, rem = top % 48; for (int i = 0; i < full; ++i) if (m[i]) return 1; if (rem > 0 && (m[full] & ((1ULL << (unsigned)rem) - 1ULL))) return 1; return 0; }",
    "static inline double xl_wk_round_f64(const uint64_t *pos, const uint64_t *neg, size_t nl, int bias) {",
    "    int cmp = xl_wk_cmp(pos, neg, nl); if (cmp == 0) return 0.0;",
    "    uint64_t mag[XL_WK92_LIMBS]; uint64_t sbit = 0ULL;",
    "    if (cmp > 0) xl_wk_sub(mag, pos, neg, nl); else { xl_wk_sub(mag, neg, pos, nl); sbit = 1ULL << 63; }",
    "    int msb_bit = xl_wk_msb(mag, nl); if (msb_bit < 0) return 0.0; int exp_val = msb_bit - bias;",
    "    if (exp_val > 1023) return xl_from_bits_f64(0x7FF0000000000000ULL | sbit);",
    "    if (exp_val >= -1022) { uint64_t mant = 0ULL; for (int k = 0; k < 53; ++k) mant = (mant << 1) | (uint64_t)xl_wk_bit(mag, msb_bit - k); uint32_t g = xl_wk_bit(mag, msb_bit - 53); int st = xl_wk_sticky(mag, msb_bit - 53); if (g && (st || (mant & 1ULL))) ++mant; if (mant == (1ULL << 53)) { mant = 1ULL << 52; if (++exp_val > 1023) return xl_from_bits_f64(0x7FF0000000000000ULL | sbit); } return xl_from_bits_f64(sbit | ((uint64_t)(exp_val + 1023) << 52) | (mant & 0x000FFFFFFFFFFFFFULL)); }",
    "    int lsb = bias - 1074; if (msb_bit < lsb - 1) return xl_from_bits_f64(sbit);",
    "    uint64_t frac = 0ULL; for (int i = lsb + 51; i >= lsb; --i) frac = (frac << 1) | (uint64_t)xl_wk_bit(mag, i);",
    "    if (xl_wk_bit(mag, lsb - 1) && (xl_wk_sticky(mag, lsb - 1) || (frac & 1ULL))) ++frac;",
    "    return xl_from_bits_f64(sbit | frac);",
    "}",
    "static inline void xl_wk92_add_prod(xl_wk92_acc *acc, double a, double b) {",
    "    uint64_t ua = xl_bits_f64(a), ub = xl_bits_f64(b);",
    "    uint64_t ea = (ua >> 52) & 0x7FFULL, eb = (ub >> 52) & 0x7FFULL;",
    "    uint64_t fa = ua & 0x000FFFFFFFFFFFFFULL, fb = ub & 0x000FFFFFFFFFFFFFULL, sgn = (ua ^ ub) >> 63;",
    "    int an = (ea == 0x7FFULL && fa != 0ULL), bn = (eb == 0x7FFULL && fb != 0ULL), ai = (ea == 0x7FFULL && fa == 0ULL), bi = (eb == 0x7FFULL && fb == 0ULL), az = (ea == 0ULL && fa == 0ULL), bz = (eb == 0ULL && fb == 0ULL);",
    "    if (an || bn || (ai && bz) || (bi && az)) { acc->has_nan = 1; return; }",
    "    if (ai || bi) { if (sgn) acc->neg_inf = 1; else acc->pos_inf = 1; return; }",
    "    if (az || bz) return;",
    "    uint64_t ma = ea ? ((1ULL << 52) | fa) : fa, mb = eb ? ((1ULL << 52) | fb) : fb;",
    "    int pa = ea ? ((int)ea - 1075) : -1074, pb = eb ? ((int)eb - 1075) : -1074;",
    "    uint64_t hi = 0ULL, lo = 0ULL; xl_w_mul64_128(ma, mb, &hi, &lo);",
    "    xl_wk_add_u128(sgn ? acc->neg : acc->pos, XL_WK92_LIMBS, hi, lo, pa + pb + XL_WK92_BIAS);",
    "}",
    "static inline double xl_kulisch92_dot_f64(const double *a, const double *b, size_t n) {",
    "    xl_wk92_acc acc; xl_wasm_memset(&acc, 0, sizeof acc);",
    "    for (size_t i = 0; i < n; ++i) xl_wk92_add_prod(&acc, a[i], b[i]);",
    "    if (acc.has_nan || (acc.pos_inf && acc.neg_inf)) return __builtin_nan(\"\");",
    "    if (acc.pos_inf) return xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    if (acc.neg_inf) return xl_from_bits_f64(0xFFF0000000000000ULL);",
    "    return xl_wk_round_f64(acc.pos, acc.neg, XL_WK92_LIMBS, XL_WK92_BIAS);",
    "}",
    "static inline void xl_wk16_add_f32(xl_wk16_acc *acc, float x) {",
    "    uint32_t u = xl_bits_f32(x), e = (u >> 23) & 0xFFu, f = u & 0x007FFFFFu, sgn = u >> 31;",
    "    if (e == 0xFFu) { if (f) acc->has_nan = 1; else if (sgn) acc->neg_inf = 1; else acc->pos_inf = 1; return; }",
    "    if (!e && !f) return;",
    "    xl_wk_add_u128(sgn ? acc->neg : acc->pos, XL_WK16_LIMBS, 0ULL, e ? ((1ULL << 23) | (uint64_t)f) : (uint64_t)f, (e ? ((int)e - 150) : -149) + XL_WK16_BIAS);",
    "}",
    "static inline float xl_kulisch32_dot_f32(const float *a, const float *b, size_t n) {",
    "    xl_wk16_acc acc; xl_wasm_memset(&acc, 0, sizeof acc);",
    "    for (size_t i = 0; i < n; ++i) {",
    "        uint32_t ua = xl_bits_f32(a[i]), ub = xl_bits_f32(b[i]);",
    "        uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu, fa = ua & 0x007FFFFFu, fb = ub & 0x007FFFFFu, sgn = (ua ^ ub) >> 31;",
    "        int an = (ea == 0xFFu && fa), bn = (eb == 0xFFu && fb), ai = (ea == 0xFFu && !fa), bi = (eb == 0xFFu && !fb), az = (!ea && !fa), bz = (!eb && !fb);",
    "        if (an || bn || (ai && bz) || (bi && az)) { acc.has_nan = 1; continue; }",
    "        if (ai || bi) { if (sgn) acc.neg_inf = 1; else acc.pos_inf = 1; continue; }",
    "        if (az || bz) continue;",
    "        uint64_t ma = ea ? ((1ULL << 23) | (uint64_t)fa) : (uint64_t)fa, mb = eb ? ((1ULL << 23) | (uint64_t)fb) : (uint64_t)fb;",
    "        xl_wk_add_u128(sgn ? acc.neg : acc.pos, XL_WK16_LIMBS, 0ULL, ma * mb, (ea ? ((int)ea - 150) : -149) + (eb ? ((int)eb - 150) : -149) + XL_WK16_BIAS);",
    "    }",
    "    if (acc.has_nan || (acc.pos_inf && acc.neg_inf)) return __builtin_nanf(\"\");",
    "    if (acc.pos_inf) return INFINITY;",
    "    if (acc.neg_inf) return -INFINITY;",
    "    int cmp = xl_wk_cmp(acc.pos, acc.neg, XL_WK16_LIMBS); if (cmp == 0) return 0.0f;",
    "    uint64_t mag[XL_WK16_LIMBS]; uint32_t sbit = 0u;",
    "    if (cmp > 0) xl_wk_sub(mag, acc.pos, acc.neg, XL_WK16_LIMBS); else { xl_wk_sub(mag, acc.neg, acc.pos, XL_WK16_LIMBS); sbit = 0x80000000u; }",
    "    int msb_bit = xl_wk_msb(mag, XL_WK16_LIMBS); if (msb_bit < 0) return 0.0f; int exp_val = msb_bit - XL_WK16_BIAS;",
    "    if (exp_val > 127) return xl_from_bits_f32(0x7F800000u | sbit);",
    "    if (exp_val >= -126) { uint32_t mant = 0u; for (int k = 0; k < 24; ++k) mant = (mant << 1) | xl_wk_bit(mag, msb_bit - k); if (xl_wk_bit(mag, msb_bit - 24) && (xl_wk_sticky(mag, msb_bit - 24) || (mant & 1u))) ++mant; if (mant == 0x01000000u) { mant = 0x00800000u; if (++exp_val > 127) return xl_from_bits_f32(0x7F800000u | sbit); } return xl_from_bits_f32(sbit | ((uint32_t)(exp_val + 127) << 23) | (mant & 0x007FFFFFu)); }",
    "    int lsb = XL_WK16_BIAS - 149; if (msb_bit < lsb - 1) return xl_from_bits_f32(sbit);",
    "    uint32_t frac = 0u; for (int i = lsb + 22; i >= lsb; --i) frac = (frac << 1) | xl_wk_bit(mag, i);",
    "    if (xl_wk_bit(mag, lsb - 1) && (xl_wk_sticky(mag, lsb - 1) || (frac & 1u))) ++frac;",
    "    return xl_from_bits_f32(sbit | frac);",
    "}",
    "static inline void xl_welford_bucket_f32(const float *x, size_t n, double *out_mean, double *out_var) {",
    "    if (!x || n == 0) { if (out_mean) *out_mean = 0.0; if (out_var) *out_var = 0.0; return; }",
    "    xl_wk16_acc s1; xl_wasm_memset(&s1, 0, sizeof s1);",
    "    for (size_t i = 0; i < n; ++i) xl_wk16_add_f32(&s1, x[i]);",
    "    if (s1.has_nan || (s1.pos_inf && s1.neg_inf)) { if (out_mean) *out_mean = __builtin_nan(\"\"); if (out_var) *out_var = __builtin_nan(\"\"); return; }",
    "    if (s1.pos_inf || s1.neg_inf) { if (out_mean) *out_mean = s1.pos_inf ? xl_from_bits_f64(0x7FF0000000000000ULL) : xl_from_bits_f64(0xFFF0000000000000ULL); if (out_var) *out_var = __builtin_nan(\"\"); return; }",
    "    double mean = xl_wk_round_f64(s1.pos, s1.neg, XL_WK16_LIMBS, XL_WK16_BIAS) / (double)n;",
    "    xl_wk92_acc s2; xl_wasm_memset(&s2, 0, sizeof s2);",
    "    for (size_t i = 0; i < n; ++i) { XL_EFT_VOL double a = (double)x[i], b = -mean, dh = a + b, v = dh - a, dl = (a - (dh - v)) + (b - v); xl_wk92_add_prod(&s2, dh, dh); if (dl != 0.0) { xl_wk92_add_prod(&s2, dh, dl); xl_wk92_add_prod(&s2, dh, dl); xl_wk92_add_prod(&s2, dl, dl); } }",
    "    double var = (s2.has_nan || (s2.pos_inf && s2.neg_inf)) ? __builtin_nan(\"\") : xl_wk_round_f64(s2.pos, s2.neg, XL_WK92_LIMBS, XL_WK92_BIAS) / (double)n;",
    "    if (var < 0.0) var = 0.0;",
    "    if (out_mean) *out_mean = mean; if (out_var) *out_var = var;",
    "}",
    "static inline double xl_welford_mean_f32(const float *x, size_t n) { double m = 0.0; xl_welford_bucket_f32(x, n, &m, (double *)0); return m; }",
    "static inline double xl_welford_var_f32(const float *x, size_t n) { double v = 0.0; xl_welford_bucket_f32(x, n, (double *)0, &v); return v; }",
    "",
]


class WasmCodegen(Codegen):
    """Emit freestanding, zero-import C99 tailored for clang --target=wasm32 -msimd128."""

    def gen_fn(
        self,
        fn: Fn,
        cname: Optional[str] = None,
        params: Optional[list[tuple[str, Type]]] = None,
        ret: Optional[Type] = None,
    ) -> list[str]:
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
        spec_fns: list[str] = []
        specs = self.specializations()
        for fn, binds, name, _, _ in specs:
            params, ret = self.ck.recheck_instance(fn, binds)
            old = self.ck.genv
            self.ck.genv = dict(binds)
            try:
                spec_fns.extend(self.gen_fn(fn, cname=name, params=params, ret=ret))
            finally:
                self.ck.genv = old
            spec_fns.append("")
        body_text = "\n".join(fns + spec_fns)
        need_jewels_ext = any(sym in body_text for sym in _WASM_JEWELS_EXT_SYMS)
        out = list(WASM_PREAMBLE)
        if need_jewels_ext:
            out.extend(WASM_JEWELS_EXTENDED)
        if getattr(self, "certs", None):
            out.append(emit_cert_c(self.certs, cuda=False))
        for d in self.prog.decls:
            if isinstance(d, StructDecl):
                out.extend(self.gen_struct(d))
                out.append("")
        for d in self.prog.decls:
            if isinstance(d, Fn) and d.extern:
                raise XLError(
                    f"wasm target: extern function {d.name!r} would require a host import (0-import invariant)",
                    d.line, d.col,
                )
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
        out.extend(spec_fns)
        return "\n".join(out) + "\n"

    def call(self, e: Call) -> str:
        n = e.name
        if n in ("print", "newline", "alloc", "free") or n in STR_FNS:
            raise XLError(
                f"wasm target: builtin {n!r} requires host/libc imports (violates 0-import invariant)",
                e.line, e.col,
            )
        args = [self.expr(a) for a in e.args]
        f64 = any(a.ty and a.ty.base == "f64" for a in e.args)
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
        if n == "exp2":
            return f"xl_exp_d((double)({args[0]}) * 0.6931471805599453)" if f64 else f"xl_exp2_f32({args[0]})"
        if n == "log":
            return f"xl_log_d({args[0]})" if f64 else f"xl_log_fast({args[0]})"
        if n == "log2":
            return f"(xl_log_d({args[0]}) * 1.4426950408889634)" if f64 else f"xl_log2_f32({args[0]})"
        if n == "pow":
            return f"xl_exp_d((double)({args[1]}) * xl_log_d(__builtin_fabs({args[0]})))" if f64 else f"xl_pow_f32({args[0]}, {args[1]})"
        if n == "sin":
            return f"(double)xl_sin_f32((float)({args[0]}))" if f64 else f"xl_sin_f32({args[0]})"
        if n == "cos":
            return f"(double)xl_cos_f32((float)({args[0]}))" if f64 else f"xl_cos_f32({args[0]})"
        if n == "tan":
            return f"(double)xl_tan_f32((float)({args[0]}))" if f64 else f"xl_tan_f32({args[0]})"
        if n == "tanh":
            if "spear_fast" in self.fn_attrs and not f64:
                return f"xl_spear_tanh_v2_f32({args[0]})"
            return f"xl_tanh_d({args[0]})" if f64 else f"xl_tanh_fast({args[0]})"
        if n == "erf":
            if "spear_fast" in self.fn_attrs and not f64:
                return f"xl_spear_erf_v2_f32({args[0]})"
            return f"xl_erf_d({args[0]})" if f64 else f"xl_erf_fast({args[0]})"
        if n == "fma":
            return f"(({args[0]}) * ({args[1]}) + ({args[2]}))"
        if n == "rsqrt":
            return f"(1.0/(__builtin_sqrt({args[0]})))" if f64 else f"(1.0f/(__builtin_sqrtf({args[0]})))"
        return super().call(e)


# --------------------------------------------------------------------------
# Shared driver helpers
# --------------------------------------------------------------------------

def validate_program_certs(
    ck: Checker,
    certs: Optional[list[dict[str, Any]]],
    *,
    require_if_used: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
) -> list[dict[str, Any]]:
    verified: list[dict[str, Any]] = []
    by_sym: dict[str, dict[str, Any]] = {}
    if certs:
        for raw in certs:
            vc = verify_cert_payload(
                raw,
                error_cls=XLError,
                expected_pubkey=expected_pubkey,
                require_signature=require_signature,
            )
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


def manifest_entries(
    prog: Program,
    ck: Checker,
    cg: Codegen,
    target: str = "c",
    certs: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    cert_map: dict[str, dict[str, Any]] = {}
    if certs:
        for raw in certs:
            vc = verify_cert_payload(raw, error_cls=XLError)
            cert_map[safe_cert_symbol(vc["name"])] = vc
    manifest = []

    def entry(name: str, params: list[tuple[str, Type]], ret: Type, d: Fn) -> dict[str, Any]:
        e: dict[str, Any] = {
            "name": name,
            "target": target,
            "ret": str(ret),
            "ret_base": ret.base,
            "args": [
                {
                    "name": n,
                    "type": str(t),
                    "base": t.base,
                    "dims": list(t.dims),
                    "len": t.flat if (t.is_array and t.is_static_shape) else (None if t.is_dynamic else 1),
                    "array": t.is_array,
                    "dynamic": t.is_dynamic,
                    "ptr": t.ptr,
                }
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
            kargs = d.attrs["kulisch"]
            e["kulisch"] = kargs[0].value if kargs else True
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
                    "verification": cert_verification_mode(vc),
                }
                if vc.get("ed25519_pubkey"):
                    e["certified"]["ed25519_pubkey"] = vc["ed25519_pubkey"]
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


def _checker_only_facts(
    prog: Program,
    ck: Checker,
    *,
    target: str,
    source_name: Optional[str] = None,
    compiler_version: str = "2.0.0",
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
        fn_facts, target=target, compiler_version=compiler_version, source_name=source_name
    )


def generate_with_facts(
    prog: Program,
    *,
    target: str = "c",
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    line_directives: bool = False,
    source_name: Optional[str] = None,
    compiler_version: str = "2.0.0",
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Check a merged program and return ``(code, manifest, signed_facts_report)``."""
    ck = Checker(prog)
    ck.check()
    verified = validate_program_certs(
        ck, certs,
        require_if_used=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
    )
    if target == "wasm":
        c: Codegen = WasmCodegen(prog, ck, bounds_check=bounds_check)
    else:
        c = Codegen(prog, ck, bounds_check=bounds_check, line_directives=line_directives)
    c.certs = verified
    code = c.generate()
    manifest = manifest_entries(prog, ck, c, target=target, certs=verified)
    facts = build_facts_report(
        list(c.fn_facts.values()),
        target=target,
        compiler_version=compiler_version,
        source_name=source_name,
    )
    return code, manifest, facts


def compile_source_with_facts(
    src: str,
    *,
    target: str = "c",
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    line_directives: bool = False,
    compiler_version: str = "2.0.0",
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Compile an XL source string and return ``(code, manifest, signed_facts_report)``."""
    from .ast_nodes import Import
    from .lexer import lex
    from .parser import Parser

    prog = Parser(lex(src)).parse()
    for d in prog.decls:
        if isinstance(d, Import):
            raise XLError(
                "import needs a file to resolve against: compile the file",
                d.line, d.col,
            )
    return generate_with_facts(
        prog,
        target=target,
        certs=certs,
        require_certs=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
        bounds_check=bounds_check,
        line_directives=line_directives,
        compiler_version=compiler_version,
    )


def compile_wasm_program(
    prog: Program,
    out_wasm: str,
    *,
    clang: str = "clang",
    extra_flags: tuple[str, ...] = (),
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
) -> dict[str, Any]:
    """Compile a resolved XL Program (supports imports!) -> freestanding 0-import wasm32 binary."""
    ck = Checker(prog)
    ck.check()
    verified = validate_program_certs(
        ck, certs,
        require_if_used=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
    )
    cg = WasmCodegen(prog, ck, bounds_check=bounds_check)
    cg.certs = verified
    c_code = cg.generate()
    manifest = manifest_entries(prog, ck, cg, target="wasm", certs=verified)

    with tempfile.TemporaryDirectory() as tmp:
        c_path = os.path.join(tmp, "module.c")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(c_code)
        cmd = [
            clang, "--target=wasm32", "-O3", "-msimd128", "-mbulk-memory",
            "-fno-math-errno", "-ffreestanding", "-nostdlib",
            "-Wl,--no-entry", "-Wl,--export-memory",
            *extra_flags, c_path, "-o", out_wasm,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise XLError(f"wasm32 clang failed:\n{r.stderr}")
    with open(out_wasm, "rb") as f:
        info = verify_wasm_zero_imports(f.read(), error_cls=XLError)
    if info["imports"] != 0:
        raise XLError(f"wasm32 binary has {info['imports']} imports (expected 0)")
    info["manifest"] = manifest
    return info
