"""Bridge lowering bahira/superspear symbolic ASTs / ledger JSON directly into XL (.xl)."""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Optional

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SAFE_RE = re.compile(r"[^A-Za-z0-9_]")

_RESERVED_WORDS = {
    "fn", "let", "for", "in", "if", "else", "while", "return", "break", "continue",
    "const", "true", "false", "struct", "import", "extern",
    "auto", "bool", "case", "char", "default", "do", "double", "enum", "float",
    "goto", "inline", "int", "long", "register", "restrict", "short", "signed",
    "sizeof", "static", "switch", "typedef", "union", "unsigned", "void", "volatile",
    "f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "usize", "str",
}

_BINARY_OPS = {"add", "sub", "mul", "pdiv", "max", "min"}
_UNARY_OPS = {
    "relu", "abs", "neg", "sq", "cube", "sqrt",
    "exp", "sin", "cos", "atan", "asin", "tanh", "acos", "erf", "log",
}
_FAST_MAP = {
    "exp": "exp_fast",
    "tanh": "tanh_fast",
    "erf": "erf_fast",
    "log": "log_fast",
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _fmt_num(val: float, dtype: str) -> str:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"non-finite constant in superspear AST: {val!r}")
    s = repr(fv)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    if fv < 0.0:
        return f"({s})"
    return s


def _select_tree(payload: dict[str, Any], fast: bool) -> tuple[dict[str, Any], str]:
    if not isinstance(payload, dict):
        raise ValueError("superspear payload must be a JSON object")
    if "o" in payload:
        return payload, "champion"
    if fast:
        if payload.get("fast", {}).get("deploy") is True and isinstance(payload.get("fastTree"), dict):
            return payload["fastTree"], "fast"
        if isinstance(payload.get("fastTree"), dict):
            return payload["fastTree"], "fast"
    if isinstance(payload.get("tree"), dict):
        return payload["tree"], "champion"
    raise ValueError("superspear payload missing 'tree' or raw AST 'o' field")


def _collect_vars(node: dict[str, Any], out: set[str]) -> None:
    if not isinstance(node, dict) or "o" not in node:
        raise ValueError(f"invalid superspear AST node: {node!r}")
    op = node["o"]
    if op == "var":
        name = node.get("n")
        if not isinstance(name, str) or not _IDENT_RE.match(name):
            raise ValueError(f"invalid variable name in superspear AST: {name!r}")
        out.add(name)
        return
    if op == "const":
        v = node.get("v")
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            raise ValueError(f"invalid constant value in superspear AST: {v!r}")
        return
    children = node.get("c") or []
    if op in _BINARY_OPS:
        if len(children) != 2:
            raise ValueError(f"binary op {op!r} expects 2 children, got {len(children)}")
    elif op in _UNARY_OPS:
        if len(children) != 1:
            raise ValueError(f"unary op {op!r} expects 1 child, got {len(children)}")
    else:
        raise ValueError(f"unsupported superspear op: {op!r}")
    for ch in children:
        _collect_vars(ch, out)


def eval_superspear_ast(node: dict[str, Any], env: dict[str, float]) -> float:
    """Pure-Python reference oracle matching bahira/superspear/src/lib/spear/engine.ts."""
    if not isinstance(node, dict) or "o" not in node:
        raise ValueError(f"invalid superspear AST node: {node!r}")
    op = node["o"]
    if op == "var":
        return float(env[node["n"]])
    if op == "const":
        return float(node["v"])
    ch = node.get("c") or []
    if op == "add":
        return eval_superspear_ast(ch[0], env) + eval_superspear_ast(ch[1], env)
    if op == "sub":
        return eval_superspear_ast(ch[0], env) - eval_superspear_ast(ch[1], env)
    if op == "mul":
        return eval_superspear_ast(ch[0], env) * eval_superspear_ast(ch[1], env)
    if op == "pdiv":
        a = eval_superspear_ast(ch[0], env)
        b = eval_superspear_ast(ch[1], env)
        return a / b if abs(b) > 1e-12 else 0.0
    if op == "max":
        return max(eval_superspear_ast(ch[0], env), eval_superspear_ast(ch[1], env))
    if op == "min":
        return min(eval_superspear_ast(ch[0], env), eval_superspear_ast(ch[1], env))
    a = eval_superspear_ast(ch[0], env)
    if op == "relu":
        return a if a > 0.0 else 0.0
    if op == "abs":
        return abs(a)
    if op == "neg":
        return -a
    if op == "sq":
        return a * a
    if op == "cube":
        return a * a * a
    if op == "sqrt":
        return math.sqrt(abs(a))
    if op == "exp":
        return math.exp(_clamp(a, -50.0, 50.0))
    if op == "sin":
        return math.sin(a)
    if op == "cos":
        return math.cos(a)
    if op == "atan":
        return math.atan(a)
    if op == "asin":
        return math.asin(_clamp(a, -1.0, 1.0))
    if op == "tanh":
        return math.tanh(a)
    if op == "acos":
        return math.acos(_clamp(a, -1.0, 1.0))
    if op == "erf":
        return math.erf(a)
    if op == "log":
        return math.log(a if a > 1e-30 else 1e-30)
    raise ValueError(f"unsupported superspear op: {op!r}")


def lower_superspear_to_xl(
    payload: dict[str, Any],
    *,
    fast: bool = False,
    n: Optional[int] = 256,
    dtype: str = "f32",
    fn_name: Optional[str] = None,
    spear_fast: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Lower a superspear ledger entry or raw AST JSON to a standalone @pure @export XL kernel.

    Pass `n=None` to emit a dynamic-shape kernel taking `(n: usize, ..., out: dtype[n])`.
    """
    if dtype not in ("f32", "f64"):
        raise ValueError(f"unsupported dtype {dtype!r} (expected 'f32' or 'f64')")
    if n is not None and n <= 0:
        raise ValueError(f"vector length n must be positive, got {n}")
    tree, slot = _select_tree(payload, fast=fast)
    var_set: set[str] = set()
    _collect_vars(tree, var_set)
    variables = sorted(var_set)
    if not variables:
        raise ValueError("superspear AST has no input variables")
    if "out" in variables:
        raise ValueError("superspear AST variable name 'out' collides with output buffer parameter")

    # Avoid collisions with XL/C keywords, loop index, shape constant/param, and CSE temps.
    taken: set[str] = {"out"}
    loop_var = "i"
    if loop_var in variables:
        loop_var = "_xl_idx"
        while loop_var in variables or loop_var in taken:
            loop_var += "_"
    taken.add(loop_var)

    dim_ident = "N" if n is not None else "n"
    if dim_ident in variables:
        dim_ident = "_xl_len"
        while dim_ident in variables or dim_ident in taken:
            dim_ident += "_"
    taken.add(dim_ident)

    var_map: dict[str, str] = {}
    for v in variables:
        if v in _RESERVED_WORDS or v in taken:
            cand = f"_v_{v}"
            while cand in taken or cand in variables or cand in _RESERVED_WORDS:
                cand += "_"
            var_map[v] = cand
            taken.add(cand)
        else:
            var_map[v] = v
            taken.add(v)

    raw_id = fn_name or payload.get("taskId") or "kernel"
    safe_id = _SAFE_RE.sub("_", str(raw_id))
    if not safe_id or not (safe_id[0].isalpha() or safe_id[0] == "_"):
        safe_id = "k_" + safe_id
    xl_fn_name = safe_id if fn_name else f"spear_{safe_id}"

    # CSE / temporary emission with structural memoization
    stmts: list[str] = []
    memo: dict[str, str] = {}
    tmp_idx = [0]

    def emit_tmp(expr_str: str) -> str:
        while True:
            t = f"_s{tmp_idx[0]}"
            tmp_idx[0] += 1
            if t not in taken:
                taken.add(t)
                break
        stmts.append(f"    let {t}: {dtype} = {expr_str}")
        return t

    def lower(node: dict[str, Any]) -> str:
        key = json.dumps(node, sort_keys=True, separators=(",", ":"))
        if key in memo:
            return memo[key]
        op = node["o"]
        if op == "var":
            res = f"{var_map[node['n']]}[{loop_var}]"
            memo[key] = res
            return res
        if op == "const":
            res = _fmt_num(node["v"], dtype)
            memo[key] = res
            return res
        ch = node["c"]
        if op in _BINARY_OPS:
            a = lower(ch[0])
            b = lower(ch[1])
            if op == "add":
                res = emit_tmp(f"({a} + {b})")
            elif op == "sub":
                res = emit_tmp(f"({a} - {b})")
            elif op == "mul":
                res = emit_tmp(f"({a} * {b})")
            elif op == "pdiv":
                res = emit_tmp(f"(fabs({b}) > 1e-12 ? ({a} / {b}) : 0.0)")
            elif op == "max":
                res = emit_tmp(f"({a} > {b} ? {a} : {b})")
            else:  # min
                res = emit_tmp(f"({a} < {b} ? {a} : {b})")
        else:
            a = lower(ch[0])
            fn = _FAST_MAP.get(op, op) if (spear_fast and dtype == "f32") else op
            if op == "relu":
                res = emit_tmp(f"({a} > 0.0 ? {a} : 0.0)")
            elif op == "abs":
                res = emit_tmp(f"fabs({a})")
            elif op == "neg":
                res = emit_tmp(f"(-({a}))")
            elif op == "sq":
                res = emit_tmp(f"({a} * {a})")
            elif op == "cube":
                res = emit_tmp(f"({a} * {a} * {a})")
            elif op == "sqrt":
                res = emit_tmp(f"sqrt(fabs({a}))")
            elif op == "exp":
                clamped = emit_tmp(f"clamp({a}, -50.0, 50.0)")
                res = emit_tmp(f"{fn}({clamped})")
            elif op == "asin":
                clamped = emit_tmp(f"clamp({a}, -1.0, 1.0)")
                res = emit_tmp(f"asin({clamped})")
            elif op == "acos":
                clamped = emit_tmp(f"clamp({a}, -1.0, 1.0)")
                res = emit_tmp(f"acos({clamped})")
            elif op == "log":
                guarded = emit_tmp(f"({a} > 1e-30 ? {a} : 1e-30)")
                res = emit_tmp(f"{fn}({guarded})")
            else:
                res = emit_tmp(f"{fn}({a})")
        memo[key] = res
        return res

    out_expr = lower(tree)
    ast_canonical = json.dumps(tree, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ast_sha256 = hashlib.sha256(ast_canonical).hexdigest()

    arr_params = [f"{var_map[v]}: {dtype}[{dim_ident}]" for v in variables] + [f"out: {dtype}[{dim_ident}]"]
    if n is None:
        params = f"{dim_ident}: usize, " + ", ".join(arr_params)
        header_lines = [f"// Auto-lowered from superspear AST (dynamic, slot={slot}, sha256={ast_sha256})"]
    else:
        params = ", ".join(arr_params)
        header_lines = [
            f"// Auto-lowered from superspear AST (slot={slot}, sha256={ast_sha256})",
            f"const {dim_ident}: usize = {n}",
            "",
        ]
    attrs = ["@no_alloc", "@no_io"]
    if spear_fast:
        attrs.append("@spear_fast")
    attrs.append("@export")

    lines = [
        *header_lines,
        *attrs,
        f"fn {xl_fn_name}({params}) -> void {{",
        f"  for {loop_var} in 0..{dim_ident} {{",
        *stmts,
        f"    out[{loop_var}] = {out_expr}",
        "  }",
        "}",
        "",
    ]
    meta = {
        "fn_name": xl_fn_name,
        "task_id": raw_id,
        "slot": slot,
        "variables": variables,
        "var_map": var_map,
        "n": n,
        "dynamic": n is None,
        "dtype": dtype,
        "spear_fast": spear_fast,
        "ast_sha256": ast_sha256,
        "tree": tree,
    }
    return "\n".join(lines), meta
