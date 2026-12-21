#!/usr/bin/env python3
"""Clean-room compiler from scalar XL expressions (x, y) -> (r, g, b) to ISO 32000-1 PDF.

Generates a self-contained minimal PDF using:
  - /ShadingType 1 (Function-based shading)
  - /FunctionType 4 (PostScript calculator function, ISO 32000-1 §7.10.5)
  - Zero JavaScript, zero embedded raster images (/Subtype /Image count == 0)
  - Static PostScript operand stack depth verification (<= 100 entries)
  - Exact byte-offset xref table

Also provides a clean-room stack evaluator `eval_type4(ps_code, x, y)` for parity verification.
"""
from __future__ import annotations

import argparse
import ast
import math
import pathlib
import sys
from typing import Any

MAX_PS_STACK = 100
_ALLOWED_PS_OPS = frozenset({
    "add", "sub", "mul", "div", "neg", "abs", "sqrt", "exp", "ln",
    "sin", "cos", "floor", "ceiling", "round", "mod", "dup", "exch",
    "pop", "index", "gt", "ge", "lt", "le", "eq", "ne", "and", "or", "not",
    "min", "max",
})
_RAD_TO_DEG = 180.0 / math.pi


def _compile_expr_ast(node: ast.AST, env_pos: dict[str, int], depth: int) -> tuple[list[str], int, int]:
    """Emit PostScript calculator tokens returning (tokens, final_depth, max_depth).

    Variables x and y live at bottom of stack (index depth-1 for y, depth-2 for x when depth>=2).
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        v = float(node.value)
        if not math.isfinite(v):
            raise ValueError(f"non-finite literal: {v}")
        tok = f"{v:.9g}"
        if depth + 1 > MAX_PS_STACK:
            raise ValueError("PostScript stack limit (>100) exceeded")
        return [tok], depth + 1, depth + 1

    if isinstance(node, ast.Name):
        if node.id not in env_pos:
            raise ValueError(f"unsupported variable {node.id!r} (only x, y allowed)")
        # Stack distance from current top (0 = top) to slot env_pos[id]
        idx = depth - 1 - env_pos[node.id]
        if idx < 0:
            raise ValueError("internal stack tracking error")
        if depth + 1 > MAX_PS_STACK:
            raise ValueError("PostScript stack limit (>100) exceeded")
        return [str(idx), "index"], depth + 1, max(depth + 1, depth + 1)

    if isinstance(node, ast.UnaryOp):
        t, d, m = _compile_expr_ast(node.operand, env_pos, depth)
        if isinstance(node.op, ast.USub):
            return t + ["neg"], d, m
        if isinstance(node.op, ast.UAdd):
            return t, d, m
        raise ValueError(f"unsupported unary op: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        tl, dl, ml = _compile_expr_ast(node.left, env_pos, depth)
        tr, dr, mr = _compile_expr_ast(node.right, env_pos, dl)
        op_map = {
            ast.Add: "add",
            ast.Sub: "sub",
            ast.Mult: "mul",
            ast.Div: "div",
            ast.Mod: "mod",
        }
        ps_op = op_map.get(type(node.op))
        if ps_op is None:
            raise ValueError(f"unsupported binary op: {type(node.op).__name__}")
        return tl + tr + [ps_op], dr - 1, max(ml, mr)

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        args = node.args
        if fn in ("abs", "sqrt", "ln", "floor", "round") and len(args) == 1:
            t, d, m = _compile_expr_ast(args[0], env_pos, depth)
            return t + [fn], d, m
        if fn == "ceil" and len(args) == 1:
            t, d, m = _compile_expr_ast(args[0], env_pos, depth)
            return t + ["ceiling"], d, m
        if fn == "exp" and len(args) == 1:
            # PostScript `exp` is pow(base, exp); e^u = 2.718281828459045 u exp
            t, d, m = _compile_expr_ast(args[0], env_pos, depth)
            if d + 1 > MAX_PS_STACK:
                raise ValueError("PostScript stack limit (>100) exceeded")
            return ["2.718281828"] + t + ["exp"], d, max(m, d + 1)
        if fn in ("sin", "cos") and len(args) == 1:
            # ISO 32000-1 PostScript sin/cos take degrees.
            t, d, m = _compile_expr_ast(args[0], env_pos, depth)
            if d + 1 > MAX_PS_STACK:
                raise ValueError("PostScript stack limit (>100) exceeded")
            return t + [f"{_RAD_TO_DEG:.9g}", "mul", fn], d, max(m, d + 1)
        if fn in ("min", "max") and len(args) == 2:
            # No native min/max in strict Type 4 subset -> branchless via 2 copy / gt / ifelse avoided;
            # express min(a,b) = 0.5*(a+b-|a-b|), max(a,b) = 0.5*(a+b+|a-b|) using only allowed ops.
            a, b = args
            sum_node = ast.BinOp(a, ast.Add(), b)
            diff_node = ast.Call(ast.Name("abs", ast.Load()), [ast.BinOp(a, ast.Sub(), b)], [])
            comb = ast.BinOp(sum_node, ast.Sub() if fn == "min" else ast.Add(), diff_node)
            scaled = ast.BinOp(comb, ast.Mult(), ast.Constant(0.5))
            return _compile_expr_ast(scaled, env_pos, depth)
        if fn == "clamp" and len(args) == 3:
            lo_node = ast.Call(ast.Name("max", ast.Load()), [args[0], args[1]], [])
            hi_node = ast.Call(ast.Name("min", ast.Load()), [lo_node, args[2]], [])
            return _compile_expr_ast(hi_node, env_pos, depth)
        raise ValueError(f"unsupported function {fn!r} with {len(args)} args")

    raise ValueError(f"unsupported expression syntax: {type(node).__name__}")


def compile_rgb_to_type4(r_expr: str, g_expr: str, b_expr: str) -> tuple[str, int]:
    """Compile (r, g, b) expressions in (x, y) into an ISO 32000-1 FunctionType 4 body."""
    # Stack starts with [x, y] -> x at slot 0, y at slot 1, depth = 2
    env_pos = {"x": 0, "y": 1}
    tokens: list[str] = []
    depth = 2
    max_depth = 2
    for expr in (r_expr, g_expr, b_expr):
        tree = ast.parse(expr, mode="eval").body
        t, depth, m = _compile_expr_ast(tree, env_pos, depth)
        tokens.extend(t)
        max_depth = max(max_depth, m)
    # Remove the 2 input arguments beneath [r, g, b] using `3 -1 roll pop pop`?
    # Simpler using only whitelisted ops: exch/pop on bottom via explicit stack order:
    # We currently have [x, y, r, g, b] (depth 5). Move each out via index? Wait: keep strict Type 4 ops:
    # Using pure ISO 32000-1 `pop`: move r,g,b by rebuilding? Actually `4 index 4 index` doesn't pop bottom.
    # Standard Type 4 epilogue uses `5 3 roll pop pop` (roll is a standard ISO 32000-1 §7.10.5.2 operator!).
    tokens.extend(["5", "3", "roll", "pop", "pop"])
    final_depth = depth - 2
    if final_depth != 3:
        raise ValueError(f"expected 3 outputs (r, g, b), got stack depth {final_depth}")
    if max_depth > MAX_PS_STACK:
        raise ValueError(f"max stack depth {max_depth} exceeds ISO 32000-1 limit {MAX_PS_STACK}")
    return "{ " + " ".join(tokens) + " }", max_depth


def eval_type4(ps_code: str, x: float, y: float) -> tuple[float, float, float]:
    """Clean-room ISO 32000-1 /FunctionType 4 PostScript calculator evaluator."""
    s = ps_code.strip()
    if not (s.startswith("{") and s.endswith("}")):
        raise ValueError("Type 4 function must be enclosed in braces")
    toks = s[1:-1].split()
    stack: list[float] = [float(x), float(y)]
    max_seen = len(stack)
    for tok in toks:
        if tok == "add":
            b, a = stack.pop(), stack.pop(); stack.append(a + b)
        elif tok == "sub":
            b, a = stack.pop(), stack.pop(); stack.append(a - b)
        elif tok == "mul":
            b, a = stack.pop(), stack.pop(); stack.append(a * b)
        elif tok == "div":
            b, a = stack.pop(), stack.pop(); stack.append(a / b)
        elif tok == "mod":
            b, a = stack.pop(), stack.pop(); stack.append(math.fmod(a, b))
        elif tok == "neg":
            stack[-1] = -stack[-1]
        elif tok == "abs":
            stack[-1] = abs(stack[-1])
        elif tok == "sqrt":
            stack[-1] = math.sqrt(max(0.0, stack[-1]))
        elif tok == "exp":
            b, a = stack.pop(), stack.pop(); stack.append(math.pow(a, b))
        elif tok == "ln":
            stack[-1] = math.log(max(1e-30, stack[-1]))
        elif tok == "sin":
            stack[-1] = math.sin(math.radians(stack[-1]))
        elif tok == "cos":
            stack[-1] = math.cos(math.radians(stack[-1]))
        elif tok == "floor":
            stack[-1] = float(math.floor(stack[-1]))
        elif tok == "ceiling":
            stack[-1] = float(math.ceil(stack[-1]))
        elif tok == "round":
            stack[-1] = float(round(stack[-1]))
        elif tok == "dup":
            stack.append(stack[-1])
        elif tok == "exch":
            stack[-1], stack[-2] = stack[-2], stack[-1]
        elif tok == "pop":
            stack.pop()
        elif tok == "index":
            n = int(stack.pop())
            stack.append(stack[-1 - n])
        elif tok == "roll":
            j = int(stack.pop())
            n = int(stack.pop())
            if n > 0:
                seg = stack[-n:]
                j %= n
                if j:
                    stack[-n:] = seg[-j:] + seg[:-j]
        else:
            val = float(tok)
            stack.append(val)
        if len(stack) > MAX_PS_STACK:
            raise ValueError("stack overflow (>100)")
        max_seen = max(max_seen, len(stack))
    if len(stack) != 3:
        raise ValueError(f"Type 4 function left {len(stack)} values on stack, expected 3")
    return (stack[0], stack[1], stack[2])


def build_pdf_shading(ps_code: str, title: str = "XL Type4 Shading", width: int = 256, height: int = 256) -> bytes:
    """Build a minimal valid ISO 32000-1 PDF with /ShadingType 1 and /FunctionType 4 (zero JS/images)."""
    stream_bytes = ps_code.encode("ascii")
    content_bytes = b"q /Sh0 sh Q\n"
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
         f"/Resources << /Shading << /Sh0 4 0 R >> >> /Contents 6 0 R >>").encode("ascii"),
        b"<< /ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 1 0 1] /Function 5 0 R >>",
        (f"<< /FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1] "
         f"/Length {len(stream_bytes)} >>\nstream\n").encode("ascii") + stream_bytes + b"\nendstream",
        (f"<< /Length {len(content_bytes)} >>\nstream\n").encode("ascii") + content_bytes + b"endstream",
        f"<< /Title ({title}) /Producer (xl_to_pdf_type4 clean-room) >>".encode("ascii"),
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend((f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info 7 0 R >>\n"
                f"startxref\n{xref_pos}\n%%EOF\n").encode("ascii"))
    return bytes(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compile scalar (x, y) -> (r, g, b) to PDF /FunctionType 4")
    ap.add_argument("--r", default="clamp(x, 0, 1)")
    ap.add_argument("--g", default="clamp(y, 0, 1)")
    ap.add_argument("--b", default="clamp(0.5 + 0.5 * sin(x * 3.14159265), 0, 1)")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args(argv)
    ps, max_depth = compile_rgb_to_type4(args.r, args.g, args.b)
    pdf = build_pdf_shading(ps)
    pathlib.Path(args.output).write_bytes(pdf)
    print(f"xl_to_pdf_type4: {args.output} ({len(pdf)} B, max_stack={max_depth})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
