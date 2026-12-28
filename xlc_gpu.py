#!/usr/bin/env python3
"""xlc_gpu - GPU backends (WGSL / CUDA) and SIMD helpers for the XL compiler.

Provides:
  - WGSLCodegen: emits WebGPU compute shaders (@compute @workgroup_size(64))
    with @group(0) @binding(k) storage/uniform buffers for @export kernels.
  - CUDACodegen: emits extern "C" __global__ CUDA kernels for @export kernels.
  - compile_gpu_source: standalone entrypoint and CLI
    (`python xlc_gpu.py module.xl --target wgsl -o module.wgsl`).

Parallel mapping (both targets): an @export kernel is emitted as a parallel
kernel only when every top-level `for` loop can be proven independent and no
statement outside those loops writes memory. Each such loop is then either
  - elementwise: no write depends on another iteration -> grid-stride loop
    over the whole launch, or
  - reduction: the loop only updates one accumulator declared outside it
    (`s = s + e`, `m = m * e`, `if v > m { m = v }`, ...) -> per-thread
    partials plus a block/workgroup tree reduction, result broadcast to all
    threads.
Otherwise the kernel keeps the old single-thread form (`if (_gid.x > 0u)
return;` / `if (blockIdx.x != 0 || threadIdx.x != 0) return;`) with a comment
naming the reason, so nothing races and nothing silently changes meaning.
Device helper functions (non-@export) are always serial: they run inside a
thread.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional

import xlc

WGSL_TYPE = {
    "f32": "f32",
    "i8": "i32", "i16": "i32", "i32": "i32",
    "u8": "u32", "u16": "u32", "u32": "u32",
    "usize": "u32", "bool": "bool", "void": "void",
}

_PURE_BUILTINS = {
    "fabs", "abs", "fmax", "fmin", "sqrt", "exp", "log", "sin", "cos", "tan",
    "tanh", "sinh", "cosh", "asin", "acos", "atan", "atan2", "floor", "ceil",
    "round", "trunc", "pow", "exp_fast", "tanh_fast", "silu_fast", "gelu_fast",
    "sigmoid_fast", "sigmoid", "mish", "mish_fast", "softplus", "softplus_fast",
    "swiglu", "swiglu_fast", "normcdf", "normcdf_fast", "log_fast", "erf_fast",
    "clamp", "select", "spear_fast_silu", "spear_fast_gelu",
    "spear_fast_sigmoid", "spear_fast_tanh", "spear_fast_softplus",
    "spear_fast_mish", "spear_fast_normcdf", "spear_fast_swiglu", "ternlog_u32",
    "b243_pack5", "b243_unpack", "int4_pack2", "int4_lo", "int4_hi",
    "bf16_to_f32", "f32_to_bf16", "dp4a_s8", "dp4a_u8s8", "fitq2_hash_u32",
    "warp_reduce_sum_f32", "warp_reduce_max_f32", "warp_reduce_sum_f64",
    "cert_eval",
}

_WGSL_MISSING_BUILTINS = {
    "log_fast", "erf_fast", "softplus", "softplus_fast",
    "normcdf", "normcdf_fast", "sinh", "cosh", "erff", "log1pf",
}

WGSL_WG = 64  # @workgroup_size


# --------------------------------------------------------------------------
# Shared parallel-loop analysis
# --------------------------------------------------------------------------

class ParInfo:
    """Classification of one top-level loop."""

    def __init__(self, kind: str, loop: "xlc.For",
                 acc: Optional[str] = None, op: Optional[str] = None,
                 acc_type: Optional["xlc.Type"] = None) -> None:
        self.kind = kind          # "elementwise" | "reduction"
        self.loop = loop
        self.acc = acc            # reduction accumulator name
        self.op = op              # "+", "*", "max", "min"
        self.acc_type = acc_type


def _is_node(v: Any) -> bool:
    return hasattr(v, "__dataclass_fields__")


def _stmts(b) -> list:
    return b.stmts if hasattr(b, "stmts") else b


def _children(n: xlc.Node) -> list[xlc.Node]:
    out = []
    for v in getattr(n, "__dict__", {}).values():
        if _is_node(v):
            out.append(v)
        elif isinstance(v, list):
            out.extend(x for x in v if _is_node(x))
    return out


def _names_in(e: Optional[xlc.Node]) -> set[str]:
    if e is None:
        return set()
    out = set()
    stack = [e]
    while stack:
        n = stack.pop()
        if isinstance(n, xlc.Ident):
            out.add(n.name)
        stack.extend(_children(n))
    return out


def _expr_key(e: Optional[xlc.Node]) -> str:
    return repr(e)


def _reads_of(node: xlc.Node, name: str) -> list[tuple[Optional[xlc.Node], str]]:
    """(index expression or None, key) for every read of array `name`."""
    out = []
    stack: list[Any] = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, xlc.Index) and isinstance(n.base, xlc.Ident) and n.base.name == name:
            ix = n.indices[0] if len(n.indices) == 1 else None
            out.append((ix, _expr_key(ix)))
            # Do not visit n.base again (that would look like a whole-array read).
            stack.extend(n.indices)
            continue
        if isinstance(n, xlc.Ident) and n.name == name:
            out.append((None, ""))
            continue
        stack.extend(_children(n))
    return out


def _red_expr(op: str, is_float: bool, dialect: str, base: str = "f32") -> str:
    if op == "+":
        return "(_a) + (_b)"
    if op == "*":
        return "(_a) * (_b)"
    if dialect == "wgsl":
        return "max(_a, _b)" if op == "max" else "min(_a, _b)"
    if is_float:
        if base == "f64":
            return "fmax(_a, _b)" if op == "max" else "fmin(_a, _b)"
        return "fmaxf(_a, _b)" if op == "max" else "fminf(_a, _b)"
    return "(_a > _b ? _a : _b)" if op == "max" else "(_a < _b ? _a : _b)"


class ParMapper:
    """Mixin: classify the top-level loops of an @export kernel body."""

    prog: "xlc.Program"
    ck: "xlc.Checker"

    def _user_fn(self, name: str) -> Optional["xlc.Fn"]:
        for d in self.prog.decls:
            if isinstance(d, xlc.Fn) and d.name == name and not d.extern:
                return d
        return None

    def _pos_const_int(self, e: xlc.Node) -> Optional[int]:
        if isinstance(e, xlc.Num) and not xlc.num_is_float(e.raw):
            v = int(e.raw, 0)
            return v if v > 0 else None
        if isinstance(e, xlc.Ident) and e.name in getattr(self, "ck", object()).__dict__.get("consts", {}):
            v = self.ck.consts[e.name]
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                return v
        return None

    def _is_loop_invariant_scalar(self, e: xlc.Node, lv: str, mutated: set[str]) -> bool:
        if isinstance(e, xlc.Num):
            return not xlc.num_is_float(e.raw)
        if isinstance(e, xlc.Ident):
            return e.name != lv and e.name not in mutated
        if isinstance(e, xlc.Un) and e.op in ("+", "-"):
            return self._is_loop_invariant_scalar(e.expr, lv, mutated)
        if isinstance(e, xlc.Bin) and e.op in ("+", "-", "*"):
            return (self._is_loop_invariant_scalar(e.left, lv, mutated)
                    and self._is_loop_invariant_scalar(e.right, lv, mutated))
        return False

    def _is_injective_index(self, ix: xlc.Node, lv: str, mutated: set[str]) -> bool:
        """True only if `ix` is provably affine-injective in loop variable `lv`."""
        if lv in mutated:
            return False
        if isinstance(ix, xlc.Ident):
            return ix.name == lv
        if isinstance(ix, xlc.Bin):
            if ix.op in ("+", "-"):
                l_has = lv in _names_in(ix.left)
                r_has = lv in _names_in(ix.right)
                if l_has and not r_has:
                    return (self._is_injective_index(ix.left, lv, mutated)
                            and self._is_loop_invariant_scalar(ix.right, lv, mutated))
                if ix.op == "+" and r_has and not l_has:
                    return (self._is_injective_index(ix.right, lv, mutated)
                            and self._is_loop_invariant_scalar(ix.left, lv, mutated))
                return False
            if ix.op == "*":
                l_pos = self._pos_const_int(ix.left)
                r_pos = self._pos_const_int(ix.right)
                if l_pos is not None:
                    return self._is_injective_index(ix.right, lv, mutated)
                if r_pos is not None:
                    return self._is_injective_index(ix.left, lv, mutated)
                return False
        return False

    def _fn_writes_params(self, fn: "xlc.Fn", seen: Optional[set[str]] = None) -> bool:
        seen = seen or set()
        if fn.name in seen:
            return True  # recursive: assume the worst
        seen.add(fn.name)
        params = {p.name for p in fn.params}
        hit = [False]

        def visit_expr(e):
            if isinstance(e, xlc.Call):
                if e.name not in _PURE_BUILTINS:
                    callee = self._user_fn(e.name)
                    if callee is None or self._fn_writes_params(callee, seen):
                        hit[0] = True
            for ch in _children(e):
                visit_expr(ch)

        def visit(s):
            if isinstance(s, xlc.Let) and s.expr is not None:
                visit_expr(s.expr)
            elif isinstance(s, xlc.Assign):
                t = s.target
                if isinstance(t, xlc.Ident) and t.name in params:
                    hit[0] = True
                if isinstance(t, xlc.Index) and isinstance(t.base, xlc.Ident) and t.base.name in params:
                    hit[0] = True
                visit_expr(s.expr)
            elif isinstance(s, xlc.ExprStmt):
                visit_expr(s.expr)
            elif isinstance(s, xlc.Return) and s.expr is not None:
                visit_expr(s.expr)
            elif isinstance(s, xlc.Call):
                visit_expr(s)
            elif isinstance(s, (xlc.For, xlc.While)):
                for x in _stmts(s.body):
                    visit(x)
            elif isinstance(s, xlc.If):
                visit_expr(s.cond)
                for x in _stmts(s.then):
                    visit(x)
                if isinstance(s.otherwise, xlc.If):
                    visit(s.otherwise)
                elif s.otherwise:
                    for x in _stmts(s.otherwise):
                        visit(x)
        for st in _stmts(fn.body):
            visit(st)
        return hit[0]

    def _call_is_pure(self, name: str) -> bool:
        if name in _PURE_BUILTINS:
            return True
        fn = self._user_fn(name)
        if fn is None:
            return False  # unknown / extern function: assume impure
        return not self._fn_writes_params(fn)

    def classify_loop(self, loop: "xlc.For", types: dict[str, "xlc.Type"]) -> Optional[ParInfo]:
        """Return a ParInfo if the loop is provably parallel, else None."""
        lv = loop.var
        local: set[str] = set()
        mutated: set[str] = set()
        acc_updates: dict[str, list[tuple[xlc.Assign, Optional[xlc.If]]]] = {}
        write_nodes: list[tuple[str, Optional[xlc.Node]]] = []
        writes: dict[str, list[str]] = {}          # array -> index keys
        bad = [False]

        def check_calls(e: Optional[xlc.Node]) -> None:
            if e is None:
                return
            stack = [e]
            while stack:
                n = stack.pop()
                if isinstance(n, xlc.Call) and not self._call_is_pure(n.name):
                    bad[0] = True
                stack.extend(_children(n))

        def visit(s, guard=None):
            if isinstance(s, xlc.Let):
                local.add(s.name)
                check_calls(s.expr)
            elif isinstance(s, xlc.Assign):
                check_calls(s.expr)
                t = s.target
                if isinstance(t, xlc.Ident):
                    mutated.add(t.name)
                    if t.name in local:
                        return
                    acc_updates.setdefault(t.name, []).append((s, guard))
                elif isinstance(t, xlc.Index) and isinstance(t.base, xlc.Ident):
                    check_calls(t)
                    ix = t.indices[0] if len(t.indices) == 1 else None
                    write_nodes.append((t.base.name, ix))
                    writes.setdefault(t.base.name, []).append(_expr_key(ix))
                else:
                    bad[0] = True
            elif isinstance(s, xlc.Return):
                bad[0] = True
            elif isinstance(s, xlc.ExprStmt):
                check_calls(s.expr)
            elif isinstance(s, xlc.Call):
                if not self._call_is_pure(s.name):
                    bad[0] = True
            elif isinstance(s, xlc.If):
                check_calls(s.cond)

        def visit_block(stmts, guard=None):
            for s in _stmts(stmts):
                visit(s, guard)
                if isinstance(s, (xlc.For, xlc.While)):
                    visit_block(s.body)
                elif isinstance(s, xlc.If):
                    then = _stmts(s.then)
                    g = s if (len(then) == 1 and isinstance(then[0], xlc.Assign)) else None
                    visit_block(then, g)
                    if isinstance(s.otherwise, xlc.If):
                        visit_block([s.otherwise])
                    elif s.otherwise:
                        visit_block(s.otherwise)

        visit_block(loop.body)
        if bad[0]:
            return None

        # Every indexed write must be provably affine-injective in `lv`.
        for _, ix in write_nodes:
            if ix is None or not self._is_injective_index(ix, lv, mutated):
                return None

        # Read-after-write across iterations is only allowed at the exact same index;
        # whole-array references (`ix is None`) are rejected conservatively.
        for name, wkeys in writes.items():
            for ix, key in _reads_of(loop.body, name):
                if ix is None or key not in wkeys:
                    return None

        # Also disallow aliasing writes if an array param or local alias overlaps.
        kparams = getattr(self, "_kernel_params", set())
        if not acc_updates and writes:
            return ParInfo("elementwise", loop)
        if len(acc_updates) == 1 and not writes:
            acc, updates = next(iter(acc_updates.items()))
            if acc in kparams:
                return None
            op = self._reduction_op(acc, updates)
            if op is not None:
                return ParInfo("reduction", loop, acc, op, types.get(acc))
        return None

    def _reduction_op(self, acc: str, updates: list[tuple[xlc.Assign, Optional[xlc.If]]]) -> Optional[str]:
        op: Optional[str] = None
        for a, guard in updates:
            if a.op in ("+=", "*="):
                cur = {"+=": "+", "*=": "*"}[a.op]
            elif a.op == "=":
                e = a.expr
                if isinstance(e, xlc.Bin) and e.op in ("+", "*") and (
                        (isinstance(e.left, xlc.Ident) and e.left.name == acc)
                        or (isinstance(e.right, xlc.Ident) and e.right.name == acc)):
                    cur = e.op
                elif guard is not None and isinstance(guard.cond, xlc.Bin) and guard.cond.op in (">", "<"):
                    c = guard.cond
                    if isinstance(c.right, xlc.Ident) and c.right.name == acc:
                        cur = "max" if c.op == ">" else "min"
                    elif isinstance(c.left, xlc.Ident) and c.left.name == acc:
                        cur = "max" if c.op == "<" else "min"
                    else:
                        return None
                else:
                    return None
            else:
                return None  # '-', '/', '=', ... are not associative
            if op is None:
                op = cur
            elif op != cur:
                return None
        return op

    def _kernel_plan(self, body, env: dict[str, "xlc.Type"]) -> tuple[bool, str]:
        """(parallelizable, reason) for a whole @export kernel body."""
        self._kernel_params = set(env.keys())
        saw_reduction = False
        cur_env = dict(env)
        for s in _stmts(body):
            if isinstance(s, xlc.For):
                info = self.classify_loop(s, cur_env)
                if info is None:
                    return False, f"loop at line {getattr(s, 'line', '?')} cannot be proven parallel"
                if info.kind == "reduction":
                    saw_reduction = True
            elif isinstance(s, xlc.Let):
                t = self.ck.resolve(s.type_ref) if s.type_ref is not None else getattr(s.expr, "ty", None)
                if t is not None:
                    cur_env[s.name] = t
                continue
            elif isinstance(s, xlc.Assign) and saw_reduction and s.op == "=":
                if (isinstance(s.target, xlc.Index) and isinstance(s.target.base, xlc.Ident)
                        and len(s.target.indices) == 1
                        and isinstance(s.target.indices[0], xlc.Num)
                        and not xlc.num_is_float(s.target.indices[0].raw)):
                    continue
                return False, f"top-level {type(s).__name__} is not parallel-safe"
            elif isinstance(s, xlc.ExprStmt):
                if isinstance(s.expr, xlc.Call) and not self._call_is_pure(s.expr.name):
                    return False, "impure call outside a loop"
            else:
                return False, f"top-level {type(s).__name__} is not parallel-safe"
        return True, ""


# --------------------------------------------------------------------------
# WGSL
# --------------------------------------------------------------------------

class WGSLCodegen(ParMapper, xlc.Codegen):
    """Emit WebGPU Shading Language (WGSL) compute shaders for @export kernels."""

    def wtype(self, t: xlc.Type) -> str:
        if t.base not in WGSL_TYPE:
            raise xlc.XLError(f"wgsl target: unsupported type {t.base!r}")
        return WGSL_TYPE[t.base]

    certs: Optional[list[dict[str, Any]]] = None

    def generate(self) -> str:
        self._wg_globals: list[str] = []
        self._red = 0
        header = [
            "// generated by xlc_gpu --target wgsl - do not edit",
            "fn xl_silu(x: f32) -> f32 { return x / (1.0 + exp(-clamp(x, -87.0, 88.0))); }",
            "fn xl_gelu(x: f32) -> f32 { let u = 0.7978845608 * (x + 0.044715 * x * x * x); return 0.5 * x * (1.0 + tanh(clamp(u, -15.0, 15.0))); }",
            "fn xl_mish(x: f32) -> f32 { let sp = select(log(1.0 + exp(x)), x, x > 30.0); return x * tanh(sp); }",
            "fn xl_ternlog_u32(a: u32, b: u32, c: u32, imm8: u32) -> u32 { let na = ~a; let nb = ~b; let nc = ~c; var r = 0u; r |= (na & nb & nc) & (0u - ((imm8 >> 0u) & 1u)); r |= (na & nb & c) & (0u - ((imm8 >> 1u) & 1u)); r |= (na & b & nc) & (0u - ((imm8 >> 2u) & 1u)); r |= (na & b & c) & (0u - ((imm8 >> 3u) & 1u)); r |= (a & nb & nc) & (0u - ((imm8 >> 4u) & 1u)); r |= (a & nb & c) & (0u - ((imm8 >> 5u) & 1u)); r |= (a & b & nc) & (0u - ((imm8 >> 6u) & 1u)); r |= (a & b & c) & (0u - ((imm8 >> 7u) & 1u)); return r; }",
            "fn xl_spear_fast_silu(x: f32) -> f32 { return 1.016356 * max(0.0, x) - 0.1584898; }",
            "fn xl_spear_fast_gelu(x: f32) -> f32 { return 1.0107188 * max(0.0, x) - 0.0576841; }",
            "fn xl_spear_fast_sigmoid(x: f32) -> f32 { return 0.619014 * x / (1.369594 + abs(x)) + 0.5; }",
            "fn xl_spear_fast_tanh(x: f32) -> f32 { return 1.0070474 * clamp(x, -0.808092, 1.0) - 0.0675871; }",
            "fn xl_spear_fast_softplus(x: f32) -> f32 { return 0.940496 * max(0.0, x) + 0.2599381; }",
            "fn xl_spear_fast_mish(x: f32) -> f32 { return 1.0300377 * max(0.0, x) - 0.1372095; }",
            "fn xl_spear_fast_normcdf(x: f32) -> f32 { return 0.598605 * x / (0.745251 + abs(x)) + 0.5; }",
            "fn xl_b243_pack5(t0: i32, t1: i32, t2: i32, t3: i32, t4: i32) -> u32 { let d0 = clamp(t0 + 1, 0, 2); let d1 = clamp(t1 + 1, 0, 2); let d2 = clamp(t2 + 1, 0, 2); let d3 = clamp(t3 + 1, 0, 2); let d4 = clamp(t4 + 1, 0, 2); return u32(d0 + 3 * (d1 + 3 * (d2 + 3 * (d3 + 3 * d4)))); }",
            "fn xl_b243_unpack(b: u32, idx: u32) -> i32 { var p = 1u; if (idx == 1u) { p = 3u; } else if (idx == 2u) { p = 9u; } else if (idx == 3u) { p = 27u; } else if (idx == 4u) { p = 81u; } else if (idx >= 5u) { return 0; } return i32((b / p) % 3u) - 1; }",
            "fn xl_int4_pack2(lo: i32, hi: i32) -> u32 { return (u32(lo) & 0xFu) | ((u32(hi) & 0xFu) << 4u); }",
            "fn xl_int4_lo(b: u32) -> i32 { let v = i32(b & 0xFu); return select(v, v - 16, v >= 8); }",
            "fn xl_int4_hi(b: u32) -> i32 { let v = i32((b >> 4u) & 0xFu); return select(v, v - 16, v >= 8); }",
            "fn xl_bf16_to_f32(bits: u32) -> f32 { return bitcast<f32>(bits << 16u); }",
            "fn xl_f32_to_bf16(x: f32) -> u32 { let u = bitcast<u32>(x); if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) { return (u >> 16u) | 0x0040u; } return (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u; }",
            "fn xl_dp4a_s8(a: u32, b: u32, acc: i32) -> i32 { var s = acc; for (var k: u32 = 0u; k < 4u; k = k + 1u) { let sh = k * 8u; let ba = i32((a >> sh) & 0xFFu); let bb = i32((b >> sh) & 0xFFu); let sa = select(ba, ba - 256, ba >= 128); let sb = select(bb, bb - 256, bb >= 128); s = s + sa * sb; } return s; }",
            "fn xl_dp4a_u8s8(a: u32, b: u32, acc: i32) -> i32 { var s = acc; for (var k: u32 = 0u; k < 4u; k = k + 1u) { let sh = k * 8u; let ua = i32((a >> sh) & 0xFFu); let bb = i32((b >> sh) & 0xFFu); let sb = select(bb, bb - 256, bb >= 128); s = s + ua * sb; } return s; }",
            "fn xl_fitq2_hash_u32(st: u32, lane: u32) -> u32 { let ph = lane & 3u; var k = 0xA4B0A0D3u; if ((lane & 4u) == 0u) { if (ph == 1u) { k = 0x56A38BFBu; } else if (ph == 2u) { k = 0x67BC822Du; } else if (ph == 3u) { k = 0xED744423u; } } else { k = 0xCA260199u; if (ph == 1u) { k = 0xE0A3BAE7u; } else if (ph == 2u) { k = 0x30541CA5u; } else if (ph == 3u) { k = 0x6764AA37u; } } return st * k; }",
            "",
        ]
        if self.certs:
            header.append(xlc.emit_cert_wgsl(self.certs))
        fns: list[str] = []
        exported = [
            d for d in self.prog.decls
            if isinstance(d, xlc.Fn) and not d.extern and not d.generics and "export" in d.attrs
        ]
        if not exported:
            raise xlc.XLError("wgsl target: requires at least one @export fn")
        for fn in exported:
            params, ret = self.ck.fns[fn.name]
            if ret.base != "void":
                raise xlc.XLError(f"wgsl target: @export fn {fn.name} must return void")
            # one global namespace per WGSL module: suffix the bindings per kernel
            k = getattr(self, "_kernel_no", 0)
            self._kernel_no = k + 1
            self._base_ren = {pname: f"{pname}_{k}" for pname, _ in params}
            self._ren = self._base_ren
            binds = []
            for idx, (pname, pt) in enumerate(params):
                gname = self._base_ren[pname]
                if pt.is_array:
                    binds.append(
                        f"@group(0) @binding({idx}) var<storage, read_write> {gname}: array<{self.wtype(pt)}, {pt.flat}>;"
                    )
                else:
                    binds.append(f"@group(0) @binding({idx}) var<uniform> {gname}: {self.wtype(pt)};")
            self.lines = binds + [""]
            self.ind = 0
            env = {n: t for n, t in params}
            par, reason = self._kernel_plan(fn.body, env)
            self.emit("@compute @workgroup_size(%d)" % WGSL_WG)
            self.emit("fn xl_%s(@builtin(global_invocation_id) _gid: vec3<u32>, "
                      "@builtin(local_invocation_id) _lid: vec3<u32>, "
                      "@builtin(num_workgroups) _nwg: vec3<u32>) {" % fn.name)
            self.ind += 1
            if not par:
                self.emit(f"// single-thread fallback: {reason}")
                self.emit("if (_gid.x > 0u) { return; }")
            self._parallel = par
            self.gen_block(fn.body, env, top=True)
            self.ind -= 1
            self.emit("}")
            fns.extend(self.lines)
            fns.append("")
        return "\n".join(header + self._wg_globals + fns) + "\n"

    # -- statement emission with parallel mapping --------------------------

    def gen_stmt(self, s: xlc.Node, env: dict[str, xlc.Type]) -> None:
        if isinstance(s, xlc.For) and getattr(self, "_top_level", False) and getattr(self, "_parallel", False):
            info = self.classify_loop(s, env)
            if info is not None:
                self._emit_parallel_for(info, env)
                return
        if isinstance(s, xlc.Let):
            t = self.ck.resolve(s.type_ref) if s.type_ref is not None else s.expr.ty  # type: ignore[union-attr]
            env[s.name] = t
            if t.is_array:
                if isinstance(s.expr, xlc.ArrayLit):
                    vals = ", ".join(self.expr(el) for el in s.expr.elems)
                    self.emit(
                        f"var {s.name}: array<{self.wtype(t)}, {t.flat}> = array<{self.wtype(t)}, {t.flat}>({vals});"
                    )
                else:
                    self.emit(f"var {s.name}: array<{self.wtype(t)}, {t.flat}>;")
                    if s.expr is not None and not self.is_zero(s.expr):
                        k = self.fresh("_i")
                        val = self.expr(s.expr)
                        self.emit(
                            f"for (var {k}: u32 = 0u; {k} < {t.flat}u; {k} = {k} + 1u) {{ {s.name}[{k}] = {val}; }}"
                        )
            else:
                init = (
                    self.expr(s.expr)
                    if s.expr is not None
                    else ("false" if t.base == "bool" else ("0.0" if xlc.is_float(t) else "0"))
                )
                self.emit(f"var {s.name}: {self.wtype(t)} = {init};")
            return
        if isinstance(s, xlc.Assign):
            if (getattr(self, "_top_level", False) and getattr(self, "_parallel", False)
                    and getattr(self, "_red", 0) > 0 and isinstance(s.target, xlc.Index)):
                self.emit(f"if (_gid.x == 0u) {{ {self.expr(s.target)} {s.op} {self.expr(s.expr)}; }}")
                return
            self.emit(f"{self.expr(s.target)} {s.op} {self.expr(s.expr)};")
            return
        if isinstance(s, xlc.For):
            v = s.var
            end = self.fresh("_end")
            self.emit(f"let {end}: u32 = u32({self.expr(s.end)});")
            self.emit(f"for (var {v}: u32 = u32({self.expr(s.start)}); {v} < {end}; {v} = {v} + 1u) {{")
            self.ind += 1
            inner = dict(env)
            inner[v] = xlc.Type("usize")
            self.gen_block(s.body, inner)
            self.ind -= 1
            self.emit("}")
            return
        if isinstance(s, xlc.While):
            self.emit(f"while ({self.expr(s.cond)}) {{")
            self.ind += 1
            self.gen_block(s.body, dict(env))
            self.ind -= 1
            self.emit("}")
            return
        if isinstance(s, xlc.If):
            self.emit(f"if ({self.expr(s.cond)}) {{")
            self.ind += 1
            self.gen_block(s.then, dict(env))
            self.ind -= 1
            if s.otherwise is not None:
                self.emit("} else {")
                if isinstance(s.otherwise, xlc.If):
                    self.ind += 1
                    self.gen_stmt(s.otherwise, env)
                    self.ind -= 1
                else:
                    self.gen_block(s.otherwise, dict(env))
            self.emit("}")
            return
        if isinstance(s, xlc.Return):
            self.emit("return" + (f" {self.expr(s.expr)}" if s.expr else "") + ";")
            return
        if isinstance(s, xlc.Break):
            self.emit("break;")
            return
        if isinstance(s, xlc.Continue):
            self.emit("continue;")
            return
        if isinstance(s, xlc.ExprStmt):
            self.emit(f"{self.expr(s.expr)};")
            return
        raise xlc.XLError(f"wgsl target: unhandled {type(s).__name__}")

    def gen_block(self, b, env, top=False):
        prev = getattr(self, "_top_level", False)
        self._top_level = top
        try:
            return super().gen_block(b, env)
        finally:
            self._top_level = prev

    def _emit_parallel_for(self, info: ParInfo, env: dict[str, xlc.Type]) -> None:
        loop = info.loop
        n = self.fresh("_n")
        self.emit(f"let {n}: u32 = u32({self.expr(loop.end)});")
        stride = f"{WGSL_WG}u * _nwg.x"
        start = self.expr(loop.start)
        if info.kind == "elementwise":
            self.emit(f"for (var {loop.var}: u32 = u32({start}) + _gid.x; {loop.var} < {n}; "
                      f"{loop.var} = {loop.var} + {stride}) {{")
            self.ind += 1
            inner = dict(env)
            inner[loop.var] = xlc.Type("usize")
            self.gen_block(loop.body, inner)
            self.ind -= 1
            self.emit("}")
            return
        # reduction: per-thread partial, workgroup tree, broadcast
        k = self._red
        self._red += 1
        acc = info.acc
        at = info.acc_type or xlc.Type("f32")
        ct = self.wtype(at)
        self.emit("// reduction spans the workgroup: dispatch exactly one workgroup")
        self._wg_globals.insert(0, f"var<workgroup> _xl_red{k}: array<{ct}, {WGSL_WG}>;")
        self.emit(f"var _acc{k}: {ct} = {acc};")
        self.emit(f"for (var {loop.var}: u32 = u32({start}) + _gid.x; {loop.var} < {n}; "
                  f"{loop.var} = {loop.var} + {stride}) {{")
        self.ind += 1
        inner = dict(env)
        inner[loop.var] = xlc.Type("usize")
        self._ren = dict(self._base_ren, **{acc: f"_acc{k}"})
        self.gen_block(loop.body, inner)
        self._ren = self._base_ren
        self.ind -= 1
        self.emit("}")
        self.emit(f"_xl_red{k}[_lid.x] = _acc{k};")
        self.emit("workgroupBarrier();")
        self.emit(f"for (var _s: u32 = {WGSL_WG}u >> 1u; _s > 0u; _s = _s >> 1u) {{")
        self.ind += 1
        self.emit("if (_lid.x < _s) {")
        self.ind += 1
        expr = _red_expr(info.op, xlc.is_float(at), "wgsl")
        self.emit(f"_xl_red{k}[_lid.x] = {expr};"
                  .replace("_a", f"_xl_red{k}[_lid.x]").replace("_b", f"_xl_red{k}[_lid.x + _s]"))
        self.ind -= 1
        self.emit("}")
        self.emit("workgroupBarrier();")
        self.ind -= 1
        self.emit("}")
        self.emit(f"{acc} = _xl_red{k}[0];")
        self.emit("workgroupBarrier();")

    # -- expression emission ----------------------------------------------

    def expr(self, e: xlc.Node) -> str:
        if isinstance(e, xlc.Num):
            if xlc.num_is_float(e.raw):
                return f"f32({e.raw})"
            return (
                f"{int(e.raw, 0)}u"
                if (e.ty and e.ty.base in ("u8", "u16", "u32", "u64", "usize"))
                else str(int(e.raw, 0))
            )
        if isinstance(e, xlc.BoolLit):
            return "true" if e.value else "false"
        if isinstance(e, xlc.Ident):
            name = getattr(self, "_ren", {}).get(e.name, e.name)
            if name != e.name:
                return name
            if e.name in self.ck.genv:
                return f"{self.ck.genv[e.name]}u"
            if e.name in self.ck.consts:
                v = self.ck.consts[e.name]
                if isinstance(v, bool):
                    return "true" if v else "false"
                if isinstance(v, float):
                    return f"f32({v})"
                ct = self.ck.const_types.get(e.name, xlc.Type("usize"))
                return f"{v}u" if ct.base in ("u8", "u16", "u32", "u64", "usize") else str(v)
            return e.name
        if isinstance(e, xlc.Cast):
            t = self.ck.resolve(e.type)
            return f"{self.wtype(t)}({self.expr(e.expr)})"
        if isinstance(e, xlc.Un):
            return f"({e.op}{self.expr(e.expr)})"
        if isinstance(e, xlc.Bin):
            return f"({self.expr(e.left)} {e.op} {self.expr(e.right)})"
        if isinstance(e, xlc.Ternary):
            return f"select({self.expr(e.b)}, {self.expr(e.a)}, {self.expr(e.cond)})"
        if isinstance(e, xlc.Index):
            ptr, off, _ = self.index_parts(e)
            ptr = getattr(self, "_ren", {}).get(ptr, ptr)
            return f"{ptr}[{off}]"
        if isinstance(e, xlc.Call):
            n = e.name
            if n == "cert_eval":
                if e.args[1].ty is not None and e.args[1].ty.base == "f64":
                    raise xlc.XLError("wgsl target: cert_eval does not support f64")
                sym = xlc.safe_cert_symbol(e.args[0].value)
                return f"xl_cert_eval_{sym}_f32(f32({self.expr(e.args[1])}))"
            args = [self.expr(a) for a in e.args]
            if n in ("fabs", "abs"):
                return f"abs({args[0]})"
            if n == "fmax":
                return f"max({args[0]}, {args[1]})"
            if n == "fmin":
                return f"min({args[0]}, {args[1]})"
            if n == "exp_fast":
                return f"exp(clamp({args[0]}, -87.0, 88.0))"
            if n == "tanh_fast":
                return f"tanh(clamp({args[0]}, -15.0, 15.0))"
            if n == "silu_fast":
                return f"xl_silu({args[0]})"
            if n == "gelu_fast":
                return f"xl_gelu({args[0]})"
            if n in ("sigmoid_fast", "sigmoid"):
                return f"(1.0 / (1.0 + exp(-({args[0]}))))"
            if n in ("mish", "mish_fast"):
                return f"xl_mish({args[0]})"
            if n in ("swiglu", "swiglu_fast"):
                return f"(({args[1]}) * xl_silu({args[0]}))"
            if n == "spear_fast_swiglu":
                return f"(({args[1]}) * (1.020356 * max(0.0, {args[0]}) - 0.198136))"
            if n in ("spear_fast_silu", "spear_fast_gelu", "spear_fast_sigmoid", "spear_fast_tanh", "spear_fast_softplus", "spear_fast_mish", "spear_fast_normcdf"):
                return f"xl_{n}({args[0]})"
            if n == "select":
                return f"select({args[2]}, {args[1]}, {args[0]})"
            if n == "ternlog_u32":
                return f"xl_ternlog_u32(u32({args[0]}), u32({args[1]}), u32({args[2]}), u32({args[3]}))"
            if n == "b243_pack5":
                return f"xl_b243_pack5(i32({args[0]}), i32({args[1]}), i32({args[2]}), i32({args[3]}), i32({args[4]}))"
            if n == "b243_unpack":
                return f"xl_b243_unpack(u32({args[0]}), u32({args[1]}))"
            if n == "int4_pack2":
                return f"xl_int4_pack2(i32({args[0]}), i32({args[1]}))"
            if n in ("int4_lo", "int4_hi"):
                return f"xl_{n}(u32({args[0]}))"
            if n == "bf16_to_f32":
                return f"xl_bf16_to_f32(u32({args[0]}))"
            if n == "f32_to_bf16":
                return f"xl_f32_to_bf16(f32({args[0]}))"
            if n in ("dp4a_s8", "dp4a_u8s8"):
                return f"xl_{n}(u32({args[0]}), u32({args[1]}), i32({args[2]}))"
            if n == "fitq2_hash_u32":
                return f"xl_fitq2_hash_u32(u32({args[0]}), u32({args[1]}))"
            if n in ("warp_reduce_sum_f32", "warp_reduce_max_f32"):
                return f"({args[0]})"
            if n in _WGSL_MISSING_BUILTINS:
                raise xlc.XLError(f"wgsl target: builtin {n!r} is not implemented for WGSL")
            if self._user_fn(n) is not None:
                raise xlc.XLError(f"wgsl target: call to non-@export helper {n!r} is not supported (helpers are not emitted)")
            return f"{n}({', '.join(args)})"
        raise xlc.XLError(f"wgsl target: unhandled expr {type(e).__name__}")


# --------------------------------------------------------------------------
# CUDA
# --------------------------------------------------------------------------

class CUDACodegen(ParMapper, xlc.Codegen):
    """Emit CUDA __global__ kernels for @export functions."""

    host = False        # --host: also emit the host launchers (allocate, launch, copy back)
    cuda_graph = False  # --cuda-graph: emit CUDA Graphs capture/replay wrappers

    def param_decl(self, name: str, t: xlc.Type, restrict: bool = True) -> str:
        # nvcc compiles .cu as C++, where `restrict` is not a keyword
        r = "__restrict__ " if restrict else ""
        if t.is_array:
            return f"{self.ctype(t)}{r}{name}" if t.ptr else f"{self.ctype(t)} *{r}{name}"
        return f"{self.ctype(t)} {name}"

    def generate(self) -> str:
        self._red = 0
        fns: list[str] = []
        launchers: list[str] = []
        graphs: list[str] = []
        for d in self.prog.decls:
            if isinstance(d, xlc.Fn) and not d.extern and not d.generics:
                params, ret = self.ck.fns[d.name]
                if "export" in d.attrs and ret.base != "void":
                    raise xlc.XLError(f"cuda target: @export fn {d.name} must return void")
                self.lines = []
                self.ind = 0
                self._ren = {}
                self._red = 0  # per function: "reduction emitted" is a property of this kernel
                self._kulisch_accs = self._find_kulisch_accs(d)
                self._kulisch_declared = set()
                self._kulisch_raw_depth = 0
                sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
                env = {n: t for n, t in params}
                self._is_export = "export" in d.attrs
                pfmt = self._packed_fmt(d)
                if pfmt is not None:
                    self.emit(f'#define XL_PACKED_{d.name.upper()}_FMT "{pfmt}"')
                wwidth = self._warp_reduce_width(d)
                if wwidth is not None:
                    self.emit(f"#define XL_WARP_REDUCE_{d.name.upper()}_WIDTH {wwidth}")
                par, reason = (self._kernel_plan(d.body, env) if self._is_export else (False, "device helper"))
                if self._is_export:
                    self.emit(f'extern "C" __global__ void xl_{d.name}({sig}) {{')
                    self.ind += 1
                    if not par:
                        self.emit(f"// single-thread fallback: {reason}")
                        self.emit("if (blockIdx.x != 0 || threadIdx.x != 0) return;")
                else:
                    self.emit(f"__device__ __forceinline__ {self.ctype(ret)} xl_{d.name}({sig}) {{")
                    self.ind += 1
                self._parallel = par
                self.fn_attrs = d.attrs
                self.gen_block(d.body, env, top=True)
                self._kulisch_accs = {}
                self._kulisch_declared = set()
                self.ind -= 1
                self.emit("}")
                if self._is_export and self.host:
                    launchers.extend(self.host_launcher(d.name, params, par, self._red > 0))
                if self._is_export and self.cuda_graph:
                    graphs.extend(self.cuda_graph_launcher(d.name, params, par, self._red > 0))
                fns.extend(self.lines)
                fns.append("")
        out = [
            "// generated by xlc_gpu --target cuda - do not edit",
            "#include <cuda_runtime.h>",
            "#include <stdint.h>",
            "#include <stddef.h>",
            "#include <math.h>",
            "#include <string.h>",
            "",
            "// device-side math the XL runtime provides on the host",
            "#ifndef XL_GPU_FAST_MATH",
            "#define XL_GPU_FAST_MATH",
            "static __device__ __forceinline__ float xl_clamp(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }",
            "static __device__ __forceinline__ int xl_clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }",
            "#if defined(__CUDA_ARCH__)",
            "static __device__ __forceinline__ float xl_exp_fast(float x) { return __expf(x); }",
            "static __device__ __forceinline__ float xl_tanh_fast(float x) { return tanhf(x); }",
            "static __device__ __forceinline__ float xl_sigmoid_fast(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }",
            "static __device__ __forceinline__ float xl_silu_fast(float x) { return __fdividef(x, 1.0f + __expf(-x)); }",
            "static __device__ __forceinline__ float xl_gelu_fast(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }",
            "static __device__ __forceinline__ float xl_softplus(float x) { float ax = fabsf(x); return fmaxf(x, 0.0f) + log1pf(__expf(-ax)); }",
            "static __device__ __forceinline__ float xl_softplus_fast(float x) { return xl_softplus(x); }",
            "static __device__ __forceinline__ float xl_mish(float x) { return x * tanhf(xl_softplus(x)); }",
            "static __device__ __forceinline__ float xl_mish_fast(float x) { return xl_mish(x); }",
            "static __device__ __forceinline__ float xl_swiglu(float g, float u) { return u * xl_silu_fast(g); }",
            "static __device__ __forceinline__ float xl_swiglu_fast(float g, float u) { return xl_swiglu(g, u); }",
            "static __device__ __forceinline__ float xl_normcdf(float x) { return 0.5f * (1.0f + erff(x * 0.7071067811865476f)); }",
            "static __device__ __forceinline__ float xl_normcdf_fast(float x) { return xl_normcdf(x); }",
            "static __device__ __forceinline__ float xl_log_fast(float x) { return __logf(fmaxf(x, 1e-30f)); }",
            "static __device__ __forceinline__ float xl_erf_fast(float x) { return erff(x); }",
            "static __device__ __forceinline__ float xl_spear_fast_silu(float x) { return 1.016356f * fmaxf(0.0f, x) - 0.1584898f; }",
            "static __device__ __forceinline__ float xl_spear_fast_gelu(float x) { return 1.0107188f * fmaxf(0.0f, x) - 0.0576841f; }",
            "static __device__ __forceinline__ float xl_spear_fast_sigmoid(float x) { return __fdividef(0.619014f * x, 1.369594f + fabsf(x)) + 0.5f; }",
            "static __device__ __forceinline__ float xl_spear_fast_tanh(float x) { return 1.0070474f * xl_clamp(x, -0.808092f, 1.0f) - 0.0675871f; }",
            "static __device__ __forceinline__ float xl_spear_fast_softplus(float x) { return 0.940496f * fmaxf(0.0f, x) + 0.2599381f; }",
            "static __device__ __forceinline__ float xl_spear_fast_mish(float x) { return 1.0300377f * fmaxf(0.0f, x) - 0.1372095f; }",
            "static __device__ __forceinline__ float xl_spear_fast_normcdf(float x) { return __fdividef(0.598605f * x, 0.745251f + fabsf(x)) + 0.5f; }",
            "static __device__ __forceinline__ float xl_spear_fast_swiglu(float g, float u) { return u * (1.020356f * fmaxf(0.0f, g) - 0.198136f); }",
            "#else",
            "static __device__ __forceinline__ float xl_exp_fast(float x) { return expf(x); }",
            "static __device__ __forceinline__ float xl_tanh_fast(float x) { return tanhf(x); }",
            "static __device__ __forceinline__ float xl_sigmoid_fast(float x) { return 1.0f / (1.0f + expf(-x)); }",
            "static __device__ __forceinline__ float xl_silu_fast(float x) { return x / (1.0f + expf(-x)); }",
            "static __device__ __forceinline__ float xl_gelu_fast(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }",
            "static __device__ __forceinline__ float xl_softplus(float x) { float ax = fabsf(x); return fmaxf(x, 0.0f) + log1pf(expf(-ax)); }",
            "static __device__ __forceinline__ float xl_softplus_fast(float x) { return xl_softplus(x); }",
            "static __device__ __forceinline__ float xl_mish(float x) { return x * tanhf(xl_softplus(x)); }",
            "static __device__ __forceinline__ float xl_mish_fast(float x) { return xl_mish(x); }",
            "static __device__ __forceinline__ float xl_swiglu(float g, float u) { return u * xl_silu_fast(g); }",
            "static __device__ __forceinline__ float xl_swiglu_fast(float g, float u) { return xl_swiglu(g, u); }",
            "static __device__ __forceinline__ float xl_normcdf(float x) { return 0.5f * (1.0f + erff(x * 0.7071067811865476f)); }",
            "static __device__ __forceinline__ float xl_normcdf_fast(float x) { return xl_normcdf(x); }",
            "static __device__ __forceinline__ float xl_log_fast(float x) { return logf(fmaxf(x, 1e-30f)); }",
            "static __device__ __forceinline__ float xl_erf_fast(float x) { return erff(x); }",
            "static __device__ __forceinline__ float xl_spear_fast_silu(float x) { return 1.016356f * fmaxf(0.0f, x) - 0.1584898f; }",
            "static __device__ __forceinline__ float xl_spear_fast_gelu(float x) { return 1.0107188f * fmaxf(0.0f, x) - 0.0576841f; }",
            "static __device__ __forceinline__ float xl_spear_fast_sigmoid(float x) { return 0.619014f * x / (1.369594f + fabsf(x)) + 0.5f; }",
            "static __device__ __forceinline__ float xl_spear_fast_tanh(float x) { return 1.0070474f * xl_clamp(x, -0.808092f, 1.0f) - 0.0675871f; }",
            "static __device__ __forceinline__ float xl_spear_fast_softplus(float x) { return 0.940496f * fmaxf(0.0f, x) + 0.2599381f; }",
            "static __device__ __forceinline__ float xl_spear_fast_mish(float x) { return 1.0300377f * fmaxf(0.0f, x) - 0.1372095f; }",
            "static __device__ __forceinline__ float xl_spear_fast_normcdf(float x) { return 0.598605f * x / (0.745251f + fabsf(x)) + 0.5f; }",
            "static __device__ __forceinline__ float xl_spear_fast_swiglu(float g, float u) { return u * (1.020356f * fmaxf(0.0f, g) - 0.198136f); }",
            "#endif",
            "static __device__ __forceinline__ uint32_t xl_bits_f32(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }",
            "static __device__ __forceinline__ float xl_from_bits_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }",
            "static __device__ __forceinline__ uint8_t xl_b243_pack5(int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4) {",
            "  int32_t d0 = t0 < -1 ? 0 : (t0 > 1 ? 2 : t0 + 1);",
            "  int32_t d1 = t1 < -1 ? 0 : (t1 > 1 ? 2 : t1 + 1);",
            "  int32_t d2 = t2 < -1 ? 0 : (t2 > 1 ? 2 : t2 + 1);",
            "  int32_t d3 = t3 < -1 ? 0 : (t3 > 1 ? 2 : t3 + 1);",
            "  int32_t d4 = t4 < -1 ? 0 : (t4 > 1 ? 2 : t4 + 1);",
            "  return (uint8_t)(d0 + 3 * (d1 + 3 * (d2 + 3 * (d3 + 3 * d4))));",
            "}",
            "static __device__ __forceinline__ int32_t xl_b243_unpack(uint8_t b, uint32_t idx) {",
            "  const uint32_t p3[5] = {1u, 3u, 9u, 27u, 81u};",
            "  if (idx >= 5u) return 0;",
            "  return (int32_t)(((uint32_t)b / p3[idx]) % 3u) - 1;",
            "}",
            "static __device__ __forceinline__ uint8_t xl_int4_pack2(int32_t lo, int32_t hi) {",
            "  return (uint8_t)(((uint32_t)lo & 0xFu) | (((uint32_t)hi & 0xFu) << 4));",
            "}",
            "static __device__ __forceinline__ int32_t xl_int4_lo(uint8_t b) {",
            "  int32_t v = (int32_t)((uint32_t)b & 0xFu);",
            "  return (v >= 8) ? (v - 16) : v;",
            "}",
            "static __device__ __forceinline__ int32_t xl_int4_hi(uint8_t b) {",
            "  int32_t v = (int32_t)(((uint32_t)b >> 4) & 0xFu);",
            "  return (v >= 8) ? (v - 16) : v;",
            "}",
            "static __device__ __forceinline__ float xl_bf16_to_f32(uint16_t bits) {",
            "  return xl_from_bits_f32((uint32_t)bits << 16);",
            "}",
            "static __device__ __forceinline__ uint16_t xl_f32_to_bf16(float x) {",
            "  uint32_t u = xl_bits_f32(x);",
            "  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (uint16_t)((u >> 16) | 0x0040u);",
            "  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);",
            "}",
            "/* @kulisch: IEEE-rounded TwoSum + TwoProd (safe under --use_fast_math) */",
            "static __device__ __forceinline__ void xl_kulisch_add_f64(double *sum, double *comp, double x) {",
            "#if defined(__CUDA_ARCH__)",
            "  double s = __dadd_rn(*sum, x);",
            "  double v = __dadd_rn(s, -(*sum));",
            "  double e = __dadd_rn(__dadd_rn(*sum, -__dadd_rn(s, -v)), __dadd_rn(x, -v));",
            "#else",
            "  double s = *sum + x;",
            "  double v = s - *sum;",
            "  double e = (*sum - (s - v)) + (x - v);",
            "#endif",
            "  *sum = s;",
            "  *comp += e;",
            "}",
            "static __device__ __forceinline__ void xl_kulisch_add_f32(float *sum, float *comp, float x) {",
            "#if defined(__CUDA_ARCH__)",
            "  float s = __fadd_rn(*sum, x);",
            "  float v = __fadd_rn(s, -(*sum));",
            "  float e = __fadd_rn(__fadd_rn(*sum, -__fadd_rn(s, -v)), __fadd_rn(x, -v));",
            "#else",
            "  float s = *sum + x;",
            "  float v = s - *sum;",
            "  float e = (*sum - (s - v)) + (x - v);",
            "#endif",
            "  *sum = s;",
            "  *comp += e;",
            "}",
            "static __device__ __forceinline__ void xl_kulisch_fma_f64(double *sum, double *comp, double a, double b) {",
            "#if defined(__CUDA_ARCH__)",
            "  double p = __dmul_rn(a, b);",
            "#else",
            "  double p = a * b;",
            "#endif",
            "  double pe = fma(a, b, -p);",
            "  xl_kulisch_add_f64(sum, comp, p);",
            "  *comp += pe;",
            "}",
            "static __device__ __forceinline__ void xl_kulisch_fma_f32(float *sum, float *comp, float a, float b) {",
            "#if defined(__CUDA_ARCH__)",
            "  float p = __fmul_rn(a, b);",
            "#else",
            "  float p = a * b;",
            "#endif",
            "  float pe = fmaf(a, b, -p);",
            "  xl_kulisch_add_f32(sum, comp, p);",
            "  *comp += pe;",
            "}",
            "static __device__ __forceinline__ void xl_kulisch_combine_f64(double *s1, double *c1, double s2, double c2) {",
            "  xl_kulisch_add_f64(s1, c1, s2);",
            "  *c1 += c2;",
            "}",
            "static __device__ __forceinline__ void xl_kulisch_combine_f32(float *s1, float *c1, float s2, float c2) {",
            "  xl_kulisch_add_f32(s1, c1, s2);",
            "  *c1 += c2;",
            "}",
            "/* @warp_reduce: warp-shuffle helpers */",
            "static __device__ __forceinline__ float xl_warp_reduce_sum_f32(float v) {",
            "#if defined(__CUDA_ARCH__)",
            "  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);",
            "  return __shfl_sync(0xffffffffu, v, 0);",
            "#else",
            "  return v;",
            "#endif",
            "}",
            "static __device__ __forceinline__ float xl_warp_reduce_max_f32(float v) {",
            "#if defined(__CUDA_ARCH__)",
            "  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));",
            "  return __shfl_sync(0xffffffffu, v, 0);",
            "#else",
            "  return v;",
            "#endif",
            "}",
            "static __device__ __forceinline__ double xl_warp_reduce_sum_f64(double v) {",
            "#if defined(__CUDA_ARCH__)",
            "  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);",
            "  return __shfl_sync(0xffffffffu, v, 0);",
            "#else",
            "  return v;",
            "#endif",
            "}",
            "static __device__ __forceinline__ uint32_t xl_ternlog_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t imm8) {",
            "  uint32_t na = ~a, nb = ~b, nc = ~c, r = 0u;",
            "  r |= (na & nb & nc) & (0u - ((imm8 >> 0) & 1u));",
            "  r |= (na & nb &  c) & (0u - ((imm8 >> 1) & 1u));",
            "  r |= (na &  b & nc) & (0u - ((imm8 >> 2) & 1u));",
            "  r |= (na &  b &  c) & (0u - ((imm8 >> 3) & 1u));",
            "  r |= ( a & nb & nc) & (0u - ((imm8 >> 4) & 1u));",
            "  r |= ( a & nb &  c) & (0u - ((imm8 >> 5) & 1u));",
            "  r |= ( a &  b & nc) & (0u - ((imm8 >> 6) & 1u));",
            "  r |= ( a &  b &  c) & (0u - ((imm8 >> 7) & 1u));",
            "  return r;",
            "}",
            "template <int IMM>",
            "static __device__ __forceinline__ uint32_t xl_ternlog_u32_imm(uint32_t a, uint32_t b, uint32_t c) {",
            "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500",
            "  uint32_t r;",
            '  asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(IMM));',
            "  return r;",
            "#else",
            "  return xl_ternlog_u32(a, b, c, (uint32_t)IMM);",
            "#endif",
            "}",
            "/* FITQ 2.0 / EXL3 dp4a & frozen hash helpers */",
            "static __device__ __forceinline__ int32_t xl_dp4a_s8(uint32_t a, uint32_t b, int32_t acc) {",
            "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610",
            "  return __dp4a((int)a, (int)b, acc);",
            "#else",
            "  int32_t sum = acc;",
            "  for (int k = 0; k < 4; ++k) {",
            "    uint32_t ba = (a >> (k * 8)) & 0xFFu;",
            "    uint32_t bb = (b >> (k * 8)) & 0xFFu;",
            "    int32_t sa = (ba >= 128u) ? ((int32_t)ba - 256) : (int32_t)ba;",
            "    int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb;",
            "    sum += sa * sb;",
            "  }",
            "  return sum;",
            "#endif",
            "}",
            "static __device__ __forceinline__ int32_t xl_dp4a_u8s8(uint32_t a, uint32_t b, int32_t acc) {",
            "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610",
            "  int32_t res;",
            '  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(acc));',
            "  return res;",
            "#else",
            "  int32_t sum = acc;",
            "  for (int k = 0; k < 4; ++k) {",
            "    int32_t ua = (int32_t)((a >> (k * 8)) & 0xFFu);",
            "    uint32_t bb = (b >> (k * 8)) & 0xFFu;",
            "    int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb;",
            "    sum += ua * sb;",
            "  }",
            "  return sum;",
            "#endif",
            "}",
            "static __device__ __forceinline__ uint32_t xl_fitq2_hash_u32(uint32_t st, uint32_t lane) {",
            "  const uint32_t k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};",
            "  const uint32_t k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};",
            "  uint32_t ph = lane & 3u;",
            "  return (lane & 4u) ? (st * k1[ph]) : (st * k0[ph]);",
            "}",
            "#endif",
            "",
        ]
        if getattr(self, "certs", None):
            out.append(xlc.emit_cert_c(self.certs, cuda=True))
        for d in self.prog.decls:
            if isinstance(d, xlc.StructDecl):
                out.extend(self.gen_struct(d))
                out.append("")
        out.extend(fns)
        if launchers:
            out.append("// ----------------------------------------------------------------")
            out.append("// host launchers: allocate, transfer, launch, copy back, free")
            out.append("")
            out.extend(launchers)
        if graphs:
            out.append("// ----------------------------------------------------------------")
            out.append("// CUDA Graphs: capture once, replay with minimal launch overhead")
            out.append("")
            out.extend(graphs)
            out.extend(self.cuda_graph_pipeline_helpers())
        return "\n".join(out) + "\n"

    def cuda_graph_pipeline_helpers(self) -> list[str]:
        return [
            "typedef struct xl_graph_pipeline_t {",
            "  cudaGraph_t graph;",
            "  cudaGraphExec_t exec;",
            "  cudaStream_t stream;",
            "  int captured;",
            "} xl_graph_pipeline_t;",
            "static inline int xl_graph_pipeline_begin(xl_graph_pipeline_t *p, cudaStream_t stream) {",
            "  p->graph = nullptr; p->exec = nullptr; p->stream = stream; p->captured = 0;",
            "  return cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess ? 0 : 1;",
            "}",
            "static inline int xl_graph_pipeline_end(xl_graph_pipeline_t *p) {",
            "  if (cudaStreamEndCapture(p->stream, &p->graph) != cudaSuccess) return 1;",
            "#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000",
            "  if (cudaGraphInstantiate(&p->exec, p->graph, 0) != cudaSuccess) return 1;",
            "#else",
            "  if (cudaGraphInstantiate(&p->exec, p->graph, nullptr, nullptr, 0) != cudaSuccess) return 1;",
            "#endif",
            "  p->captured = 1;",
            "  return 0;",
            "}",
            "static inline int xl_graph_pipeline_replay(xl_graph_pipeline_t *p) {",
            "  if (!p->captured) return 1;",
            "  return cudaGraphLaunch(p->exec, p->stream) == cudaSuccess ? 0 : 1;",
            "}",
            "static inline void xl_graph_pipeline_destroy(xl_graph_pipeline_t *p) {",
            "  if (p->exec) { cudaGraphExecDestroy(p->exec); p->exec = nullptr; }",
            "  if (p->graph) { cudaGraphDestroy(p->graph); p->graph = nullptr; }",
            "  p->captured = 0;",
            "}",
            "",
        ]

    def cuda_graph_launcher(self, name: str, params: list, par: bool, red: bool) -> list[str]:
        """Emit CUDA Graph capture / replay / destroy wrappers for one kernel."""
        if any(t.ptr for _, t in params):
            return [f"// xl_graph_{name}: not emitted (view or pointer parameter)"]
        if any(not t.is_array and t.base not in (
                "f32", "f64", "i32", "u32", "i64", "u64", "usize", "i8", "u8", "i16", "u16", "bool")
               for _, t in params):
            return [f"// xl_graph_{name}: not emitted (struct parameter)"]
        T = 256
        arrays = [(n, t) for n, t in params if t.is_array]
        maxn = max([t.flat for _, t in arrays] or [1])
        blocks = 1 if (red or not par) else min(max(1, (maxn + T - 1) // T), 4096)
        threads = 1 if not par else T
        sig_parts = [f"{self.ctype(t)} *d_{n}" if t.is_array else f"{self.ctype(t)} {n}" for n, t in params]
        sig = ", ".join(sig_parts + ["cudaStream_t stream"]) if sig_parts else "cudaStream_t stream"
        kargs = ", ".join(f"d_{n}" if t.is_array else n for n, t in params)
        return [
            f"typedef struct xl_graph_{name}_t {{",
            "  cudaGraph_t graph;",
            "  cudaGraphExec_t exec;",
            "  cudaStream_t stream;",
            "  int captured;",
            f"}} xl_graph_{name}_t;",
            f"static inline int xl_graph_{name}_capture(xl_graph_{name}_t *g, {sig}) {{",
            "  g->graph = nullptr; g->exec = nullptr; g->stream = stream; g->captured = 0;",
            "  if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) return 1;",
            f"  xl_{name}<<<dim3({blocks}), dim3({threads}), 0, stream>>>({kargs});",
            "  if (cudaGetLastError() != cudaSuccess) { cudaGraph_t _tmp = nullptr; cudaStreamEndCapture(stream, &_tmp); if (_tmp) cudaGraphDestroy(_tmp); return 1; }",
            "  if (cudaStreamEndCapture(stream, &g->graph) != cudaSuccess) return 1;",
            "#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000",
            "  if (cudaGraphInstantiate(&g->exec, g->graph, 0) != cudaSuccess) return 1;",
            "#else",
            "  if (cudaGraphInstantiate(&g->exec, g->graph, nullptr, nullptr, 0) != cudaSuccess) return 1;",
            "#endif",
            "  g->captured = 1;",
            "  return 0;",
            "}",
            f"static inline int xl_graph_{name}_replay(xl_graph_{name}_t *g) {{",
            "  if (!g->captured) return 1;",
            "  return cudaGraphLaunch(g->exec, g->stream) == cudaSuccess ? 0 : 1;",
            "}",
            f"static inline void xl_graph_{name}_destroy(xl_graph_{name}_t *g) {{",
            "  if (g->exec) { cudaGraphExecDestroy(g->exec); g->exec = nullptr; }",
            "  if (g->graph) { cudaGraphDestroy(g->graph); g->graph = nullptr; }",
            "  g->captured = 0;",
            "}",
            "",
        ]

    def host_launcher(self, name: str, params: list, par: bool, red: bool) -> list[str]:
        """The host-side wrapper for one kernel: `int xl_launch_<name>(same args)`."""
        arrays = [(n, t) for n, t in params if t.is_array]
        if any(t.ptr for _, t in params):
            return [f"// xl_launch_{name}: not emitted (view or pointer parameter)"]
        if any(not t.is_array and t.base not in ("f32", "f64", "i32", "u32", "i64", "u64", "usize", "i8", "u8", "i16", "u16", "bool")
               for _, t in params):
            return [f"// xl_launch_{name}: not emitted (struct or pointer parameter)"]
        T = 256
        maxn = max([t.flat for _, t in arrays] or [1])
        blocks = 1 if (red or not par) else min(max(1, (maxn + T - 1) // T), 4096)
        threads = 1 if not par else T
        sig = ", ".join(f"{self.ctype(t)} *{n}" if t.is_array else f"{self.ctype(t)} {n}" for n, t in params)
        args = ", ".join(f"({self.ctype(t)} *)d_{n}" if t.is_array else n for n, t in params)
        code = [f"// launch: dim3({blocks}), dim3({threads})" + (" - one block: the reduction is block-wide" if red else ""),
                f"static int xl_launch_{name}({sig}) {{",
                "  int _rc = 1;"]
        for n, t in arrays:
            code.append(f"  void *d_{n} = nullptr;")
        for n, t in arrays:
            code.append(f'  if (cudaMalloc(&d_{n}, sizeof({self.ctype(t)}) * {t.flat}) != cudaSuccess) goto done;')
            code.append(f'  if (cudaMemcpy(d_{n}, {n}, sizeof({self.ctype(t)}) * {t.flat}, cudaMemcpyHostToDevice) != cudaSuccess) goto done;')
        code.append(f"  xl_{name}<<<dim3({blocks}), dim3({threads})>>>({args});")
        code.append("  if (cudaGetLastError() != cudaSuccess) goto done;")
        code.append("  if (cudaDeviceSynchronize() != cudaSuccess) goto done;")
        for n, t in arrays:
            code.append(f'  if (cudaMemcpy({n}, d_{n}, sizeof({self.ctype(t)}) * {t.flat}, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;')
        code.append("  _rc = 0;")
        code.append("done:")
        for n, t in arrays:
            code.append(f"  cudaFree(d_{n});")
        code.append("  return _rc;")
        code.append("}")
        code.append("")
        return code

    def gen_vec_for(self, s: xlc.For, env: dict[str, xlc.Type]) -> bool:
        return False

    def gen_warp_reduce_for(self, s: xlc.For, env: dict[str, xlc.Type]) -> bool:
        return False

    # -- statement emission with parallel mapping --------------------------

    def gen_stmt(self, s: xlc.Node, env: dict[str, xlc.Type]) -> None:
        if isinstance(s, xlc.For) and getattr(self, "_top_level", False) and getattr(self, "_parallel", False):
            info = self.classify_loop(s, env)
            if info is not None:
                self._emit_parallel_for(info, env)
                return
        if (isinstance(s, xlc.Assign) and getattr(self, "_top_level", False)
                and getattr(self, "_parallel", False) and getattr(self, "_red", 0) > 0
                and isinstance(s.target, xlc.Index)):
            self.emit(f"if (blockIdx.x == 0 && threadIdx.x == 0) {{ {self.expr(s.target)} {s.op} {self.expr(s.expr)}; }}")
            return
        super().gen_stmt(s, env)
        if isinstance(s, xlc.Let):
            t = self.ck.resolve(s.type_ref) if s.type_ref is not None else s.expr.ty  # type: ignore[union-attr]
            env[s.name] = t

    def gen_block(self, b, env, top=False):
        prev = getattr(self, "_top_level", False)
        self._top_level = top
        try:
            return super().gen_block(b, env)
        finally:
            self._top_level = prev

    def _emit_parallel_for(self, info: ParInfo, env: dict[str, xlc.Type]) -> None:
        loop = info.loop
        n = self.fresh("_n")
        self.emit(f"const size_t {n} = (size_t)({self.expr(loop.end)});")
        stride = "(size_t)(blockDim.x * gridDim.x)"
        tid = "(size_t)(blockIdx.x * blockDim.x + threadIdx.x)"
        start = self.expr(loop.start)
        if info.kind == "elementwise":
            self.emit(f"for (size_t {loop.var} = (size_t)({start}) + {tid}; {loop.var} < {n}; "
                      f"{loop.var} += {stride}) {{")
            self.ind += 1
            inner = dict(env)
            inner[loop.var] = xlc.Type("usize")
            self.gen_block(loop.body, inner)
            self.ind -= 1
            self.emit("}")
            return
        # reduction across the block: launch with exactly one block
        k = self._red
        self._red += 1
        acc = info.acc
        at = info.acc_type or xlc.Type("f32")
        ct = self.ctype(at)
        use_warp = "warp_reduce" in self.fn_attrs
        use_k = acc in self._kulisch_accs and info.op == "+" and at.base in ("f32", "f64")
        if use_warp:
            width = int(self.ck.eval_const(self.fn_attrs["warp_reduce"][0])) if self.fn_attrs.get("warp_reduce") else 32
            half_mask = "((threadIdx.x & 31u) < 16u) ? 0x0000ffffu : 0xffff0000u"
            mask_expr = "0xffffffffu" if width == 32 else f"({half_mask})"
            self.emit(f"// @warp_reduce({width}): __shfl_down_sync + compact cross-warp reduction (gridDim.x == 1)")
            self.emit(f"__shared__ {ct} _wred{k}[64];")
            if use_k:
                self.emit(f"__shared__ {ct} _wred_kc{k}[64];")
            if use_k:
                # Thread 0 seeds with initial acc; other threads start at (0, 0).
                _, orig_kc = self._kulisch_accs[acc]
                self.emit(f"{ct} _acc{k} = (threadIdx.x == 0) ? {acc} : ({ct})0;")
                self.emit(f"{ct} _acc_kc{k} = (threadIdx.x == 0) ? {orig_kc} : ({ct})0;")
                saved_accs = dict(self._kulisch_accs)
                self._kulisch_accs[acc] = (at.base, f"_acc_kc{k}")
                # Track renamed accumulator target in loop body via a temporary alias.
                self.emit(f"for (size_t {loop.var} = (size_t)({start}) + {tid}; {loop.var} < {n}; "
                          f"{loop.var} += {stride}) {{")
                self.ind += 1
                inner = dict(env)
                inner[loop.var] = xlc.Type("usize")
                # Emit loop body using Kulisch pair (_acc{k}, _acc_kc{k})
                for st in loop.body.stmts:
                    if isinstance(st, xlc.Assign):
                        m = self._match_kulisch_update(st)
                        if m is not None and m[0] == acc:
                            rhs = m[2]
                            if isinstance(rhs, xlc.Bin) and rhs.op == "*":
                                self.emit(
                                    f"xl_kulisch_fma_{at.base}(&_acc{k}, &_acc_kc{k}, "
                                    f"{self.expr(rhs.left)}, {self.expr(rhs.right)});"
                                )
                            else:
                                self.emit(
                                    f"xl_kulisch_add_{at.base}(&_acc{k}, &_acc_kc{k}, "
                                    f"{self.expr(rhs)});"
                                )
                            continue
                    self.gen_stmt(st, inner)
                self.ind -= 1
                self.emit("}")
                self._kulisch_accs = saved_accs
            else:
                self.emit(f"{ct} _acc{k} = {acc};")
                self.emit(f"for (size_t {loop.var} = (size_t)({start}) + {tid}; {loop.var} < {n}; "
                          f"{loop.var} += {stride}) {{")
                self.ind += 1
                inner = dict(env)
                inner[loop.var] = xlc.Type("usize")
                self._ren = {acc: f"_acc{k}"}
                self.gen_block(loop.body, inner)
                self._ren = {}
                self.ind -= 1
                self.emit("}")
            self.emit(f"unsigned _wmask{k} = {mask_expr};")
            self.emit(f"unsigned _wlane{k} = threadIdx.x & {width - 1}u;")
            self.emit(f"unsigned _wid{k} = threadIdx.x / {width}u;")
            self.emit(f"unsigned _nwarps{k} = (blockDim.x + {width - 1}u) / {width}u;")
            self.emit("#if defined(__CUDA_ARCH__)")
            self.emit(f"for (int _off = {width >> 1}; _off > 0; _off >>= 1) {{")
            self.ind += 1
            if use_k:
                self.emit(f"{ct} _os = __shfl_down_sync(_wmask{k}, _acc{k}, _off, {width});")
                self.emit(f"{ct} _oc = __shfl_down_sync(_wmask{k}, _acc_kc{k}, _off, {width});")
                self.emit(f"xl_kulisch_combine_{at.base}(&_acc{k}, &_acc_kc{k}, _os, _oc);")
            else:
                expr = _red_expr(info.op, xlc.is_float(at), "cuda", at.base)
                shfl = f"__shfl_down_sync(_wmask{k}, _acc{k}, _off, {width})"
                rhs_expr = expr.replace("_a", f"_acc{k}").replace("_b", shfl)
                self.emit(f"_acc{k} = {rhs_expr};")
            self.ind -= 1
            self.emit("}")
            self.emit("#endif")
            self.emit(f"if (_wlane{k} == 0u) {{")
            self.ind += 1
            self.emit(f"_wred{k}[_wid{k}] = _acc{k};")
            if use_k:
                self.emit(f"_wred_kc{k}[_wid{k}] = _acc_kc{k};")
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            self.emit(f"if (_wid{k} == 0u) {{")
            self.ind += 1
            init_val = "0" if info.op == "+" else ("1" if info.op == "*" else f"_wred{k}[0]")
            self.emit(f"_acc{k} = (_wlane{k} < _nwarps{k}) ? _wred{k}[_wlane{k}] : ({ct})({init_val});")
            if use_k:
                self.emit(f"_acc_kc{k} = (_wlane{k} < _nwarps{k}) ? _wred_kc{k}[_wlane{k}] : ({ct})0;")
            self.emit("#if defined(__CUDA_ARCH__)")
            self.emit(f"for (int _off = {width >> 1}; _off > 0; _off >>= 1) {{")
            self.ind += 1
            if use_k:
                self.emit(f"{ct} _os = __shfl_down_sync(_wmask{k}, _acc{k}, _off, {width});")
                self.emit(f"{ct} _oc = __shfl_down_sync(_wmask{k}, _acc_kc{k}, _off, {width});")
                self.emit(f"xl_kulisch_combine_{at.base}(&_acc{k}, &_acc_kc{k}, _os, _oc);")
            else:
                expr = _red_expr(info.op, xlc.is_float(at), "cuda", at.base)
                shfl = f"__shfl_down_sync(_wmask{k}, _acc{k}, _off, {width})"
                rhs_expr = expr.replace("_a", f"_acc{k}").replace("_b", shfl)
                self.emit(f"_acc{k} = {rhs_expr};")
            self.ind -= 1
            self.emit("}")
            self.emit("#endif")
            if use_k:
                self.emit(f"if (_wlane{k} == 0u) {{ _wred{k}[0] = _acc{k}; _wred_kc{k}[0] = _acc_kc{k}; }}")
            else:
                self.emit(f"if (_wlane{k} == 0u) _wred{k}[0] = _acc{k};")
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            if use_k:
                _, orig_kc = self._kulisch_accs[acc]
                self.emit(f"{acc} = _wred{k}[0]; {orig_kc} = _wred_kc{k}[0];")
            else:
                self.emit(f"{acc} = _wred{k}[0];")
            self.emit("__syncthreads();")
            return
        self.emit(f"// reduction across the grid: launch with exactly one block (gridDim.x == 1)")
        self.emit(f"__shared__ {ct} _red{k}[1024];")
        if use_k:
            _, orig_kc = self._kulisch_accs[acc]
            self.emit(f"__shared__ {ct} _red_kc{k}[1024];")
            self.emit(f"{ct} _acc{k} = (threadIdx.x == 0) ? {acc} : ({ct})0;")
            self.emit(f"{ct} _acc_kc{k} = (threadIdx.x == 0) ? {orig_kc} : ({ct})0;")
            saved_accs = dict(self._kulisch_accs)
            self._kulisch_accs[acc] = (at.base, f"_acc_kc{k}")
            self.emit(f"for (size_t {loop.var} = (size_t)({start}) + {tid}; {loop.var} < {n}; "
                      f"{loop.var} += {stride}) {{")
            self.ind += 1
            inner = dict(env)
            inner[loop.var] = xlc.Type("usize")
            for st in loop.body.stmts:
                if isinstance(st, xlc.Assign):
                    m = self._match_kulisch_update(st)
                    if m is not None and m[0] == acc:
                        rhs = m[2]
                        if isinstance(rhs, xlc.Bin) and rhs.op == "*":
                            self.emit(
                                f"xl_kulisch_fma_{at.base}(&_acc{k}, &_acc_kc{k}, "
                                f"{self.expr(rhs.left)}, {self.expr(rhs.right)});"
                            )
                        else:
                            self.emit(
                                f"xl_kulisch_add_{at.base}(&_acc{k}, &_acc_kc{k}, "
                                f"{self.expr(rhs)});"
                            )
                        continue
                self.gen_stmt(st, inner)
            self.ind -= 1
            self.emit("}")
            self._kulisch_accs = saved_accs
            self.emit(f"_red{k}[threadIdx.x] = _acc{k};")
            self.emit(f"_red_kc{k}[threadIdx.x] = _acc_kc{k};")
            self.emit("__syncthreads();")
            self.emit("for (unsigned _s = blockDim.x >> 1; _s > 0; _s >>= 1) {")
            self.ind += 1
            self.emit("if (threadIdx.x < _s) {")
            self.ind += 1
            self.emit(
                f"xl_kulisch_combine_{at.base}(&_red{k}[threadIdx.x], &_red_kc{k}[threadIdx.x], "
                f"_red{k}[threadIdx.x + _s], _red_kc{k}[threadIdx.x + _s]);"
            )
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            self.ind -= 1
            self.emit("}")
            self.emit(f"{acc} = _red{k}[0]; {orig_kc} = _red_kc{k}[0];")
            self.emit("__syncthreads();")
            return
        self.emit(f"{ct} _acc{k} = {acc};")
        self.emit(f"for (size_t {loop.var} = (size_t)({start}) + {tid}; {loop.var} < {n}; "
                  f"{loop.var} += {stride}) {{")
        self.ind += 1
        inner = dict(env)
        inner[loop.var] = xlc.Type("usize")
        self._ren = {acc: f"_acc{k}"}
        self.gen_block(loop.body, inner)
        self._ren = {}
        self.ind -= 1
        self.emit("}")
        self.emit(f"_red{k}[threadIdx.x] = _acc{k};")
        self.emit("__syncthreads();")
        expr = _red_expr(info.op, xlc.is_float(at), "cuda", at.base)
        if at.base in ("f32", "f64", "i32", "u32"):
            self.emit("#if defined(__CUDA_ARCH__)")
            self.emit("if (blockDim.x >= 32u) {")
            self.ind += 1
            self.emit("for (unsigned _s = blockDim.x >> 1; _s >= 32u; _s >>= 1) {")
            self.ind += 1
            self.emit("if (threadIdx.x < _s) {")
            self.ind += 1
            self.emit(f"_red{k}[threadIdx.x] = {expr};"
                      .replace("_a", f"_red{k}[threadIdx.x]").replace("_b", f"_red{k}[threadIdx.x + _s]"))
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            self.ind -= 1
            self.emit("}")
            self.emit("if (threadIdx.x < 32u) {")
            self.ind += 1
            self.emit(f"{ct} _wval = _red{k}[threadIdx.x];")
            self.emit("#pragma unroll")
            self.emit("for (int _off = 16; _off > 0; _off >>= 1) {")
            self.ind += 1
            self.emit(f"{ct} _wother = __shfl_down_sync(0xffffffffu, _wval, _off);")
            self.emit(f"_wval = {expr};".replace("_a", "_wval").replace("_b", "_wother"))
            self.ind -= 1
            self.emit("}")
            self.emit(f"if (threadIdx.x == 0u) _red{k}[0] = _wval;")
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            self.ind -= 1
            self.emit("} else {")
            self.ind += 1
            self.emit("for (unsigned _s = blockDim.x >> 1; _s > 0; _s >>= 1) {")
            self.ind += 1
            self.emit("if (threadIdx.x < _s) {")
            self.ind += 1
            self.emit(f"_red{k}[threadIdx.x] = {expr};"
                      .replace("_a", f"_red{k}[threadIdx.x]").replace("_b", f"_red{k}[threadIdx.x + _s]"))
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            self.emit("#else")
        self.emit("for (unsigned _s = blockDim.x >> 1; _s > 0; _s >>= 1) {")
        self.ind += 1
        self.emit("if (threadIdx.x < _s) {")
        self.ind += 1
        self.emit(f"_red{k}[threadIdx.x] = {expr};"
                  .replace("_a", f"_red{k}[threadIdx.x]").replace("_b", f"_red{k}[threadIdx.x + _s]"))
        self.ind -= 1
        self.emit("}")
        self.emit("__syncthreads();")
        self.ind -= 1
        self.emit("}")
        if at.base in ("f32", "f64", "i32", "u32"):
            self.emit("#endif")
        self.emit(f"{acc} = _red{k}[0];")
        self.emit("__syncthreads();")

    def expr(self, e: xlc.Node) -> str:
        if isinstance(e, xlc.Ident):
            name = getattr(self, "_ren", {}).get(e.name, e.name)
            if name != e.name:
                return name
        if isinstance(e, xlc.Call) and e.name == "ternlog_u32" and len(e.args) == 4:
            a, b, c, imm = (self.expr(e.args[0]), self.expr(e.args[1]),
                            self.expr(e.args[2]), e.args[3])
            if isinstance(imm, xlc.Num) and not xlc.num_is_float(imm.raw):
                val = int(imm.raw, 0)
                if 0 <= val <= 255:
                    return (f"xl_ternlog_u32_imm<{val}>((uint32_t)({a}), "
                            f"(uint32_t)({b}), (uint32_t)({c}))")
            return (f"xl_ternlog_u32((uint32_t)({a}), (uint32_t)({b}), "
                    f"(uint32_t)({c}), (uint32_t)({self.expr(imm)}))")
        return xlc.Codegen.expr(self, e)


def _norm_red_op(op: str) -> str:
    if op == "sum":
        return "+"
    if op == "prod":
        return "*"
    return op


def _red_identity(op: str, dialect: str) -> str:
    op = _norm_red_op(op)
    if op == "+":
        return "0.0" if dialect == "wgsl" else "0.0f"
    if op == "*":
        return "1.0" if dialect == "wgsl" else "1.0f"
    if op == "max":
        return "-3.4028234e38" if dialect == "wgsl" else "-3.4028234e38f"
    if op == "min":
        return "3.4028234e38" if dialect == "wgsl" else "3.4028234e38f"
    raise xlc.XLError(f"unsupported 2-pass reduction op {op!r} (expected 'sum'/'+', 'prod'/'*', 'max', 'min')")


def _red_combine(op: str, a: str, b: str, dialect: str) -> str:
    op = _norm_red_op(op)
    return _red_expr(op, True, dialect).replace("_a", a).replace("_b", b)


def emit_cuda_reduce2pass(op: str = "sum", kernel_prefix: str = "xl_reduce2pass", block_size: int = 256) -> str:
    """Emit T4-verified 2-pass cross-block CUDA reduction (pass1 partials + pass2 final)."""
    ident = _red_identity(op, "cuda")
    cmb_thread = _red_combine(op, "acc", "x[i]", "cuda")
    cmb_s_thread = _red_combine(op, "acc", "scratch[i]", "cuda")
    cmb_tree = _red_combine(op, "smem[threadIdx.x]", "smem[threadIdx.x + s]", "cuda")
    return "\n".join([
        "// Auto-generated 2-pass cross-workgroup CUDA reduction (xlc_gpu, issue #38)",
        "#include <cuda_runtime.h>",
        "#include <math.h>",
        "",
        f'extern "C" __global__ void {kernel_prefix}_pass1(const float * __restrict__ x, float * __restrict__ scratch, unsigned int n) {{',
        f"  __shared__ float smem[{block_size}];",
        f"  float acc = {ident};",
        "  unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;",
        "  unsigned int stride = blockDim.x * gridDim.x;",
        f"  for (unsigned int i = tid; i < n; i += stride) {{ acc = {cmb_thread}; }}",
        "  smem[threadIdx.x] = acc;",
        "  __syncthreads();",
        "  for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {",
        f"    if (threadIdx.x < s) {{ smem[threadIdx.x] = {cmb_tree}; }}",
        "    __syncthreads();",
        "  }",
        "  if (threadIdx.x == 0u) { scratch[blockIdx.x] = smem[0]; }",
        "}",
        "",
        f'extern "C" __global__ void {kernel_prefix}_pass2(const float * __restrict__ scratch, float * __restrict__ out, unsigned int nblocks) {{',
        f"  __shared__ float smem[{block_size}];",
        f"  float acc = {ident};",
        f"  for (unsigned int i = threadIdx.x; i < nblocks; i += blockDim.x) {{ acc = {cmb_s_thread}; }}",
        "  smem[threadIdx.x] = acc;",
        "  __syncthreads();",
        "  for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {",
        f"    if (threadIdx.x < s) {{ smem[threadIdx.x] = {cmb_tree}; }}",
        "    __syncthreads();",
        "  }",
        "  if (threadIdx.x == 0u) { out[0] = smem[0]; }",
        "}",
        "",
    ])


def emit_wgsl_reduce2pass(op: str = "sum", kernel_prefix: str = "xl_reduce2pass", wg_size: int = 64) -> str:
    """Emit WebGPU/WGSL 2-pass cross-workgroup reduction using a scratch storage buffer."""
    ident = _red_identity(op, "wgsl")
    cmb_thread = _red_combine(op, "acc", "x[i]", "wgsl")
    cmb_s_thread = _red_combine(op, "acc", "scratch[i]", "wgsl")
    cmb_tree = _red_combine(op, "smem[lid.x]", "smem[lid.x + s]", "wgsl")
    return "\n".join([
        "// Auto-generated 2-pass cross-workgroup WGSL reduction (xlc_gpu, issue #38)",
        f"@group(0) @binding(0) var<storage, read> x: array<f32>;",
        f"@group(0) @binding(1) var<storage, read_write> scratch: array<f32>;",
        f"@group(0) @binding(2) var<storage, read_write> out: array<f32>;",
        f"@group(0) @binding(3) var<uniform> params: vec4<u32>; // x=n, y=nwg",
        f"var<workgroup> smem: array<f32, {wg_size}>;",
        "",
        f"@compute @workgroup_size({wg_size})",
        f"fn {kernel_prefix}_pass1(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{",
        f"  var acc: f32 = {ident};",
        f"  let stride: u32 = {wg_size}u * nwg.x;",
        f"  for (var i: u32 = gid.x; i < params.x; i = i + stride) {{ acc = {cmb_thread}; }}",
        "  smem[lid.x] = acc;",
        "  workgroupBarrier();",
        f"  for (var s: u32 = {wg_size}u >> 1u; s > 0u; s = s >> 1u) {{",
        f"    if (lid.x < s) {{ smem[lid.x] = {cmb_tree}; }}",
        "    workgroupBarrier();",
        "  }",
        "  if (lid.x == 0u) { scratch[wid.x] = smem[0]; }",
        "}",
        "",
        f"@compute @workgroup_size({wg_size})",
        f"fn {kernel_prefix}_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {{",
        f"  var acc: f32 = {ident};",
        f"  for (var i: u32 = lid.x; i < params.y; i = i + {wg_size}u) {{ acc = {cmb_s_thread}; }}",
        "  smem[lid.x] = acc;",
        "  workgroupBarrier();",
        f"  for (var s: u32 = {wg_size}u >> 1u; s > 0u; s = s >> 1u) {{",
        f"    if (lid.x < s) {{ smem[lid.x] = {cmb_tree}; }}",
        "    workgroupBarrier();",
        "  }",
        "  if (lid.x == 0u) { out[0] = smem[0]; }",
        "}",
        "",
    ])


# --------------------------------------------------------------------------

def _build_gpu_manifest(prog: "xlc.Program", ck: "xlc.Checker", target: str,
                        cuda_graph: bool = False,
                        certs: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
    cert_map: dict[str, dict[str, Any]] = {}
    if certs:
        for raw in certs:
            vc = xlc.verify_cert_payload(raw, error_cls=xlc.XLError)
            cert_map[xlc.safe_cert_symbol(vc["name"])] = vc
    manifest = []
    for d in prog.decls:
        if isinstance(d, xlc.Fn) and "export" in d.attrs and not d.generics:
            params, ret = ck.fns[d.name]
            entry: dict[str, Any] = {
                "name": d.name,
                "target": target,
                "ret": str(ret),
                "args": [
                    {"name": n, "type": str(t), "base": t.base,
                     "dims": list(t.dims), "len": t.flat if t.is_array else 1,
                     "array": t.is_array}
                    for n, t in params
                ],
            }
            if "packed" in d.attrs:
                entry["packed"] = d.attrs["packed"][0].value if d.attrs["packed"] else "raw"
            if "warp_reduce" in d.attrs:
                entry["warp_reduce"] = int(ck.eval_const(d.attrs["warp_reduce"][0])) if d.attrs["warp_reduce"] else 32
            if "kulisch" in d.attrs:
                entry["kulisch"] = True
            if "pure" in d.attrs:
                entry["pure"] = True
            if "no_alloc" in d.attrs:
                entry["no_alloc"] = True
            if "no_io" in d.attrs:
                entry["no_io"] = True
            if "prop" in d.attrs:
                entry["prop"] = True
            if "certified" in d.attrs and cert_map:
                cname = ck.fn_cert_names.get(d.name)
                if cname is not None:
                    vc = cert_map[xlc.safe_cert_symbol(cname)]
                elif len(cert_map) == 1:
                    vc = next(iter(cert_map.values()))
                else:
                    vc = None
                if vc is not None:
                    entry["certified"] = {
                        "name": vc["name"],
                        "sha256": vc["sha256"],
                        "sup_bound": vc["sup_bound"],
                        "domain": vc["domain"],
                    }
            if cuda_graph and target == "cuda":
                entry["cuda_graph"] = True
            manifest.append(entry)
    return manifest


def compile_gpu_source(
    src: str = "",
    target: str = "wgsl",
    host: bool = False,
    cuda_graph: bool = False,
    reduce2pass: Optional[str] = None,
    path: Optional[str] = None,
    source_dir: Optional[str] = None,
    certs: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, list[dict[str, Any]]]:
    sources: dict[str, str] = {}
    if path is not None:
        prog = xlc.load_modules(path, sources)
    else:
        parsed = xlc.Parser(xlc.lex(src)).parse()
        imports = [d for d in parsed.decls if isinstance(d, xlc.Import)]
        if imports:
            if source_dir is None:
                imp = imports[0]
                raise xlc.XLError(
                    "import needs a file to resolve against: pass path=... or source_dir=...",
                    imp.line, imp.col,
                )
            import os
            decls: list[Any] = []
            seen_files: set[str] = set()
            for imp in imports:
                mod_path = os.path.normpath(os.path.join(source_dir, imp.name + ".xl"))
                mod_sources: dict[str, str] = {}
                mod_prog = xlc.load_modules(mod_path, mod_sources)
                for md in mod_prog.decls:
                    f_key = os.path.normcase(os.path.abspath(md.file)) if getattr(md, "file", None) else None
                    if f_key is not None and f_key in seen_files:
                        continue
                    decls.append(md)
                for p in mod_sources:
                    seen_files.add(os.path.normcase(os.path.abspath(p)))
            decls.extend(d for d in parsed.decls if not isinstance(d, xlc.Import))
            prog = xlc.Program(decls)
        else:
            prog = parsed
    ck = xlc.Checker(prog)
    ck.check()
    verified_certs = xlc._validate_program_certs(ck, certs, require_if_used=False)
    if target == "wgsl":
        cg: xlc.Codegen = WGSLCodegen(prog, ck)
        cg.certs = verified_certs
    elif target == "cuda":
        cg = CUDACodegen(prog, ck)
        cg.host = host
        cg.cuda_graph = cuda_graph
        cg.certs = verified_certs
    else:
        raise xlc.XLError(f"unknown GPU target {target!r} (expected 'wgsl' or 'cuda')")
    code = cg.generate()
    if reduce2pass:
        r2p = emit_cuda_reduce2pass(reduce2pass) if target == "cuda" else emit_wgsl_reduce2pass(reduce2pass)
        code = code + "\n" + r2p
    manifest = _build_gpu_manifest(prog, ck, target, cuda_graph=cuda_graph, certs=verified_certs)
    return code, manifest


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="XL GPU codegen (WGSL / CUDA)")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--target", choices=["wgsl", "cuda"], default="wgsl")
    ap.add_argument("--host", action="store_true",
                    help="cuda: also emit the host launchers (allocate, launch, copy back)")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="cuda: also emit CUDA Graphs capture/replay/destroy wrappers")
    ap.add_argument("--reduce2pass", choices=["sum", "prod", "max", "min"], default=None,
                    help="also emit 2-pass cross-workgroup reduction kernels (issue #38)")
    ap.add_argument("--cert-json", action="append", default=[],
                    help="kernel-forge Bernstein cert JSON to verify and embed (repeatable)")
    ap.add_argument("--manifest")
    args = ap.parse_args(argv)
    if args.host and args.target != "cuda":
        raise xlc.XLError("--host is implemented for the cuda target only (the WebGPU host side would be JavaScript)")
    if args.cuda_graph and args.target != "cuda":
        raise xlc.XLError("--cuda-graph is implemented for the cuda target only")
    certs = [xlc.load_and_verify_cert(p, error_cls=xlc.XLError) for p in args.cert_json]
    code, manifest = compile_gpu_source(
        target=args.target, host=args.host, cuda_graph=args.cuda_graph,
        reduce2pass=args.reduce2pass, path=args.input, certs=certs or None,
    )
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(code)
    if args.manifest:
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump({"target": args.target, "output": args.output, "kernels": manifest}, f, indent=2)
    print(f"xlc_gpu: {args.input} -> {args.output} [{args.target}]")
    return 0


def cli() -> int:
    """Console-script entry point installed as xlc-gpu."""
    return main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(cli())
