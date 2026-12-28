#!/usr/bin/env python3
"""xl_lsp v3 - Language Server Protocol server for XL v2.0.

Editor-agnostic JSON-RPC over stdio:
  initialize / initialized / shutdown / exit
  textDocument/didOpen, didChange (full sync), didSave, didClose
  textDocument/hover
  textDocument/completion (triggers: '@', '.' with struct/view field completion)
  textDocument/definition
  textDocument/documentSymbol
  -> textDocument/publishDiagnostics (multi-error via Checker.check_all(),
     stdlib lib/ import resolution, proper RFC 8089 URI decoding)
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import xlc  # noqa: E402

SUPPORTED_POS_KEYS = {"line", "character"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MiB safety cap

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
    "soa": "Structure-of-Arrays aligned column layout (`@soa(64)`).",
}

_BUILTIN_DOCS = {
    "cert_eval": "cert_eval(name: str, x: f32|f64) -> f32|f64 — evaluate domain-clamped verified Bernstein Horner polynomial.",
    "dp4a_s8": "dp4a_s8(a: u32, b: u32, acc: i32) -> i32 — 4-lane packed signed int8 dot accumulate.",
    "dp4a_u8s8": "dp4a_u8s8(a: u32, b: u32, acc: i32) -> i32 — 4-lane packed u8*s8 dot accumulate (FITQ 2.0).",
    "fitq2_hash_u32": "fitq2_hash_u32(st: u32, lane: u32) -> u32 — FITQ 2.0 frozen multiplicative hash step.",
    "view1d_make": "view1d_make(arr, len: usize, stride: i64) -> view1d<T>",
    "view1d_slice": "view1d_slice(v: view1d<T>, start: usize, len: usize, step: i64, out: &view1d<T>) -> i32",
    "view1d_get": "view1d_get(v: view1d<T>, i: usize) -> T",
    "view1d_set": "view1d_set(v: view1d<T>, i: usize, val: T) -> void",
    "view2d_make": "view2d_make(arr, rows: usize, cols: usize, row_stride: i64, col_stride: i64) -> view2d<T>",
    "view2d_transpose": "view2d_transpose(v: view2d<T>) -> view2d<T> — zero-copy transpose.",
    "view2d_subview": "view2d_subview(v: view2d<T>, r0: usize, c0: usize, rows: usize, cols: usize, out: &view2d<T>) -> i32",
    "view2d_get": "view2d_get(v: view2d<T>, r: usize, c: usize) -> T",
    "view2d_set": "view2d_set(v: view2d<T>, r: usize, c: usize, val: T) -> void",
    "b243_pack5": "b243_pack5(t0, t1, t2, t3, t4) -> u8 — pack 5 balanced trits into 1 byte.",
    "b243_unpack": "b243_unpack(byte: u8, idx: u32) -> i32 — unpack trit index 0..4.",
    "ternlog_u32": "ternlog_u32(a, b, c, imm8) -> u32 — 3-input boolean truth table (vpternlogd/lop3).",
    # Algebraic Jewels (XL v2.0)
    "add_m61": "add_m61(a: u64, b: u64) -> u64 — addition mod 2^61 - 1.",
    "sub_m61": "sub_m61(a: u64, b: u64) -> u64 — subtraction mod 2^61 - 1.",
    "mul_m61": "mul_m61(a: u64, b: u64) -> u64 — multiplication mod 2^61 - 1 (branchless/portable).",
    "freivalds_matmul_m61": "freivalds_matmul_m61(C, A, B, m, k, n, seed) -> i32 — exact O(n^2) matmul check over F_{2^61-1}.",
    "freivalds_matvec_m61": "freivalds_matvec_m61(y, A, x, m, n, seed) -> i32 — exact O(mn) matvec check over F_{2^61-1}.",
    "kulisch92_dot_f64": "kulisch92_dot_f64(a: f64[], b: f64[], n: usize) -> f64 — exact 92x48-bit superaccumulator dot (0 ULP, 0 malloc).",
    "kulisch32_dot_f32": "kulisch32_dot_f32(a: f32[], b: f32[], n: usize) -> f32 — exact 16x48-bit superaccumulator dot (0 ULP, 0 malloc).",
    "welford_mean_f32": "welford_mean_f32(x: f32[], n: usize) -> f64 — exact 16-limb mean (zero malloc).",
    "welford_var_f32": "welford_var_f32(x: f32[], n: usize) -> f64 — exact centered population variance via 92-limb accumulator (zero malloc).",
    "valuation_rbf_ucut": "valuation_rbf_ucut(tau: f32) -> u32 — IEEE-754 order-preserving cutoff for exp(-x^2) >= tau (0 false negatives).",
    "valuation_rbf_keep_f32": "valuation_rbf_keep_f32(x: f32, u_cut: u32) -> i32 — 0-mul integer bit-pattern RBF prefilter.",
    "hist_logsumexp_u8": "hist_logsumexp_u8(codes: u8[], n: usize, lut256: f32[], beta: f64) -> f64 — 256-bin histogram thermodynamic Log-Sum-Exp.",
    "freivalds_bf16_matvec_m61": "freivalds_bf16_matvec_m61(W_bf16, x_bf16, y_m61, rows, cols, seed) -> i32 — exact dyadic BF16 matvec check over F_{2^61-1}.",
    "freivalds_conv1d_m61": "freivalds_conv1d_m61(x, nx, w, nw, y, seed) -> i32 — exact O(nx+nw) valid 1D conv check over F_{2^61-1}.",
    "freivalds_dist2_m61": "freivalds_dist2_m61(Q, K, D, nq, nk, dim, seed) -> i32 — exact O((nq+nk)d+nq*nk) squared L2 distance check over F_{2^61-1}.",
    "up_signsafe": "up_signsafe(x: f64, eta_rel: f64, delta_abs: f64) -> f64 — sign-safe upper rounding bound.",
    "down_signsafe": "down_signsafe(x: f64, eta_rel: f64, delta_abs: f64) -> f64 — sign-safe lower rounding bound.",
    "box_dot_ub": "box_dot_ub(q: f32[], L: f32[], U: f32[], dim: usize) -> f64 — sound upper bound on <q, x> for x in [L, U].",
    "box_abs_lb": "box_abs_lb(q: f32[], L: f32[], U: f32[], dim: usize) -> f64 — sound lower bound on |<q, x>| for x in [L, U].",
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

_ALL_BUILTINS = sorted(
    xlc.MATH1 | xlc.MATH2 | xlc.MATH3 | xlc.SPEAR1 | xlc.SPEAR2 | xlc.FAST1 | xlc.FAST2
    | xlc.STR_FNS | xlc.HEAP_FNS | xlc.PACKED_FNS | xlc.VIEW_FNS | xlc.WARP_FNS
    | getattr(xlc, "JEWELS_FNS", set())
    | {"min", "max", "select", "bits_f32", "from_bits_f32", "lcg_next", "popcount",
       "ternlog_u32", "cert_eval", "print", "newline"}
)


def read_message() -> dict | None:
    while True:
        headers = {}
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
        # Windows drive letters: file:///C:/... -> C:/...
        if os.name == "nt" and len(p) >= 3 and p[0] == "/" and p[2] == ":":
            p = p[1:]
        return p
    return unquote(uri)


def path_to_uri(path: str) -> str:
    return Path(os.path.abspath(path)).as_uri()


def span_of(line_text: str, col: int) -> tuple[int, int]:
    """Character span of the token starting at 1-based `col` (0-based result)."""
    start = max(0, col - 1)
    m = re.match(r"[A-Za-z0-9_\.]+", line_text[start:])
    end = start + (len(m.group(0)) if m else 1)
    return start, end


def word_at(text: str, line: int, character: int) -> tuple[str, bool]:
    """Return (identifier_or_attr_at_cursor, is_attr)."""
    lines = text.splitlines()
    if line < 0 or line >= len(lines):
        return "", False
    ln = lines[line]
    pos = max(0, min(character, len(ln)))
    left = pos
    while left > 0 and (ln[left - 1].isalnum() or ln[left - 1] == "_"):
        left -= 1
    right = pos
    while right < len(ln) and (ln[right].isalnum() or ln[right] == "_"):
        right += 1
    word = ln[left:right]
    is_attr = left > 0 and ln[left - 1] == "@"
    return word, is_attr


def _load_merged_program(
    text: str, uri: str | None
) -> tuple[xlc.Program, dict[str, int]]:
    """Parse buffer `text` and resolve `import` decls (including stdlib lib/).

    Returns `(program, import_lines_by_abs_path)` so errors inside imported files
    can be mapped back to the importing line in the active document.
    """
    root_path = uri_to_path(uri) if uri else None
    parsed = xlc.Parser(xlc.lex(text), file=root_path).parse()
    imports = [d for d in parsed.decls if isinstance(d, xlc.Import)]
    if not imports:
        return parsed, {}
    if not uri or root_path is None:
        imp = imports[0]
        raise xlc.XLError("import needs a file URI to resolve against", imp.line, imp.col)
    base_dir = os.path.dirname(root_path)
    lib_dir = str(xlc.find_lib_dir())
    include_dirs = [lib_dir] if lib_dir != base_dir else []
    decls: list[Any] = []
    seen: set[str] = {os.path.normcase(os.path.abspath(root_path))}
    imp_lines: dict[str, int] = {}
    for imp in imports:
        local_cand = os.path.normpath(os.path.join(base_dir, imp.name + ".xl"))
        lib_cand = os.path.normpath(os.path.join(lib_dir, imp.name + ".xl"))
        mod_path = local_cand if os.path.isfile(local_cand) else (lib_cand if os.path.isfile(lib_cand) else local_cand)
        if not os.path.isfile(mod_path):
            raise xlc.XLError(
                f"cannot import {imp.name!r}: {local_cand} not found",
                imp.line, imp.col, root_path,
            )
        mod_sources: dict[str, str] = {}
        mod_prog = xlc.load_modules(mod_path, mod_sources, include_dirs=include_dirs)
        for p in mod_sources:
            np = os.path.normcase(os.path.abspath(p))
            imp_lines[np] = imp.line or 1
        for md in mod_prog.decls:
            key = os.path.normcase(os.path.abspath(md.file)) if getattr(md, "file", None) else None
            if key is not None and key in seen:
                continue
            decls.append(md)
        for p in mod_sources:
            seen.add(os.path.normcase(os.path.abspath(p)))
    for d in parsed.decls:
        if not isinstance(d, xlc.Import):
            d.file = root_path
            decls.append(d)
    return xlc.Program(decls), imp_lines


def _err_to_diag(
    ex: xlc.XLError,
    text: str,
    root_norm: str | None,
    imp_lines: dict[str, int],
) -> dict[str, Any]:
    lines = text.splitlines()
    ex_file_norm = os.path.normcase(os.path.abspath(ex.file)) if ex.file else None
    if root_norm and ex_file_norm and ex_file_norm != root_norm:
        imp_line = imp_lines.get(ex_file_norm, 1)
        lt = lines[imp_line - 1] if 0 < imp_line <= len(lines) else ""
        msg = f"in imported {os.path.basename(ex.file or '')}: {ex.msg}"
        return {
            "range": {
                "start": {"line": max(0, imp_line - 1), "character": 0},
                "end": {"line": max(0, imp_line - 1), "character": max(1, len(lt))},
            },
            "severity": 1,
            "source": "xlc",
            "message": msg,
        }
    line = ex.line or 1
    col = ex.col or 1
    line_text = lines[line - 1] if 0 < line <= len(lines) else ""
    start, end = span_of(line_text, col)
    return {
        "range": {
            "start": {"line": max(0, line - 1), "character": start},
            "end": {"line": max(0, line - 1), "character": end},
        },
        "severity": 1,
        "source": "xlc",
        "message": ex.msg,
    }


def diagnose(text: str, uri: str | None = None) -> list[dict]:
    root_norm = os.path.normcase(os.path.abspath(uri_to_path(uri))) if uri else None
    imp_lines: dict[str, int] = {}
    try:
        prog, imp_lines = _load_merged_program(text, uri)
        ck = xlc.Checker(prog)
        errs = ck.check_all()
        if not errs:
            return []
        return [_err_to_diag(ex, text, root_norm, imp_lines) for ex in errs]
    except xlc.XLError as ex:
        return [_err_to_diag(ex, text, root_norm, imp_lines)]
    except OSError as ex:
        return [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
                 "severity": 1, "source": "xlc", "message": str(ex)}]
    except RecursionError:
        return [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
                 "severity": 1, "source": "xlc", "message": "input is nested too deeply to compile"}]


def _index_doc(text: str, uri: str) -> tuple[dict[str, dict[str, Any]], xlc.Program | None, xlc.Checker | None]:
    """Best-effort symbol table + parsed program/checker for hover, completion, definition, symbols."""
    syms: dict[str, dict[str, Any]] = {}
    root_path = uri_to_path(uri)
    try:
        prog, _ = _load_merged_program(text, uri)
    except Exception:
        try:
            prog = xlc.Parser(xlc.lex(text), file=root_path).parse()
        except Exception:
            return syms, None, None
    ck: xlc.Checker | None = None
    try:
        ck = xlc.Checker(prog)
        ck.check_all()
    except Exception:
        pass

    def _fmt_tr(tr: xlc.TypeRef | None) -> str:
        if tr is None:
            return "void"
        dims = "".join(f"[{d}]" if isinstance(d, (int, str)) else "[?]" for d in tr.dims)
        return ("&" if tr.ptr else "") + tr.base + dims

    for d in prog.decls:
        loc_file = getattr(d, "file", None) or root_path
        loc_uri = path_to_uri(loc_file) if os.path.isabs(loc_file) else uri
        ln = max(0, (getattr(d, "line", 1) or 1) - 1)
        col = max(0, (getattr(d, "col", 1) or 1) - 1)
        if isinstance(d, xlc.Fn):
            if ck and d.name in ck.fns:
                params, ret = ck.fns[d.name]
                sig = f"fn {d.name}(" + ", ".join(f"{n}: {t}" for n, t in params) + f") -> {ret}"
            else:
                sig = f"fn {d.name}(" + ", ".join(f"{p.name}: {_fmt_tr(p.type_ref)}" for p in d.params) + f") -> {_fmt_tr(d.ret)}"
            syms[d.name] = {"kind": 12, "detail": sig, "uri": loc_uri, "line": ln, "col": col, "local": loc_file == root_path}
        elif isinstance(d, xlc.StructDecl):
            fmap = ck.structs.get(d.name, {}) if ck else {}
            fields = ", ".join(f"{fn}: {ft}" for fn, ft in fmap.items()) if fmap else ", ".join(f"{fn}: {_fmt_tr(tr)}" for fn, tr in d.fields)
            syms[d.name] = {"kind": 23, "detail": f"struct {d.name} {{ {fields} }}", "uri": loc_uri, "line": ln, "col": col, "local": loc_file == root_path}
        elif isinstance(d, xlc.ConstDecl):
            val = ck.consts.get(d.name, "?") if ck else "?"
            syms[d.name] = {"kind": 14, "detail": f"const {d.name} = {val}", "uri": loc_uri, "line": ln, "col": col, "local": loc_file == root_path}
    return syms, prog, ck


def _field_completions_for_var(
    text: str,
    uri: str,
    line_idx: int,
    var_name: str,
) -> list[dict[str, Any]]:
    """Resolve `var_name`'s type in the enclosing function and return its fields."""
    _, prog, ck = _index_doc(text, uri)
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
    # Regex fallback for struct declarations when sibling lines are half-typed
    for sm in re.finditer(r"\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", text):
        sname = sm.group(1)
        if sname not in struct_fields:
            flds: list[tuple[str, str]] = []
            for fm in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^\n;,}]+)", sm.group(2)):
                flds.append((fm.group(1), fm.group(2).strip()))
            struct_fields[sname] = flds
    target_line = line_idx + 1  # 1-based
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
        prefix = "\n".join(text.splitlines()[: line_idx + 1])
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


class Server:
    def __init__(self) -> None:
        self.docs: dict[str, str] = {}
        self.exit_code = 0

    def publish(self, uri: str) -> None:
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
              "params": {"uri": uri, "diagnostics": diagnose(self.docs.get(uri, ""), uri)}})

    def _hover(self, params: dict) -> dict | None:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        text = self.docs.get(uri, "")
        word, is_attr = word_at(text, pos["line"], pos["character"])
        if not word:
            return None
        if is_attr and word in _ATTR_DOCS:
            return {"contents": {"kind": "markdown", "value": f"**`@{word}`** — {_ATTR_DOCS[word]}"}}
        if word in _BUILTIN_DOCS:
            return {"contents": {"kind": "markdown", "value": f"```xl\n{_BUILTIN_DOCS[word]}\n```"}}
        syms, _, _ = _index_doc(text, uri)
        if word in syms:
            return {"contents": {"kind": "markdown", "value": f"```xl\n{syms[word]['detail']}\n```"}}
        return None

    def _completion(self, params: dict) -> dict:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        text = self.docs.get(uri, "")
        lines = text.splitlines()
        ln = lines[pos["line"]] if 0 <= pos["line"] < len(lines) else ""
        ch = max(0, min(pos["character"], len(ln)))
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
            fitems = _field_completions_for_var(text, uri, pos["line"], var_name)
            # If the full buffer failed to parse due to trailing `var.`, retry with `var` stripped
            if not fitems:
                cleaned_lines = list(lines)
                cleaned_lines[pos["line"]] = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\.[A-Za-z0-9_]*$", "", before) + ln[ch:]
                fitems = _field_completions_for_var("\n".join(cleaned_lines), uri, pos["line"], var_name)
            return {"isIncomplete": False, "items": fitems}
        items: list[dict[str, Any]] = []
        for kw in sorted(xlc.KEYWORDS):
            items.append({"label": kw, "kind": 14, "detail": "keyword"})
        for bt in sorted(xlc.BASE_TYPES):
            items.append({"label": bt, "kind": 25, "detail": "type"})
        for vt in ("view1d<f32>", "view1d<f64>", "view2d<f32>", "view2d<f64>"):
            items.append({"label": vt, "kind": 25, "detail": "dynamic strided view type"})
        for fn in _ALL_BUILTINS:
            items.append({"label": fn, "kind": 3, "detail": _BUILTIN_DOCS.get(fn, "XL builtin")})
        syms, _, _ = _index_doc(text, uri)
        for name, info in syms.items():
            items.append({"label": name, "kind": info["kind"], "detail": info["detail"]})
        return {"isIncomplete": False, "items": items}

    def _definition(self, params: dict) -> dict | None:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        text = self.docs.get(uri, "")
        word, _ = word_at(text, pos["line"], pos["character"])
        if not word:
            return None
        syms, _, _ = _index_doc(text, uri)
        if word not in syms:
            return None
        info = syms[word]
        return {
            "uri": info["uri"],
            "range": {
                "start": {"line": info["line"], "character": info["col"]},
                "end": {"line": info["line"], "character": info["col"] + len(word)},
            },
        }

    def _document_symbols(self, params: dict) -> list[dict]:
        uri = params["textDocument"]["uri"]
        text = self.docs.get(uri, "")
        syms, _, _ = _index_doc(text, uri)
        out = []
        for name, info in syms.items():
            if not info["local"]:
                continue
            out.append({
                "name": name,
                "kind": info["kind"],
                "location": {
                    "uri": info["uri"],
                    "range": {
                        "start": {"line": info["line"], "character": info["col"]},
                        "end": {"line": info["line"], "character": info["col"] + len(name)},
                    },
                },
            })
        return out

    def handle(self, msg: dict) -> bool:
        """Return False to stop the loop."""
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": msg["id"], "result": {
                "capabilities": {
                    "textDocumentSync": 1,  # full
                    "positionEncoding": "utf-16",
                    "hoverProvider": True,
                    "completionProvider": {"triggerCharacters": ["@", "."]},
                    "definitionProvider": True,
                    "documentSymbolProvider": True,
                },
                "serverInfo": {"name": "xl_lsp", "version": xlc.__version__},
            }})
        elif method == "shutdown":
            send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
        elif method == "exit":
            return False
        elif method == "textDocument/didOpen":
            doc = params["textDocument"]
            self.docs[doc["uri"]] = doc.get("text", "")
            self.publish(doc["uri"])
        elif method == "textDocument/didChange":
            uri = params["textDocument"]["uri"]
            changes = params.get("contentChanges") or []
            if changes:
                self.docs[uri] = changes[-1].get("text", self.docs.get(uri, ""))
            self.publish(uri)
        elif method == "textDocument/didSave":
            uri = params["textDocument"]["uri"]
            self.publish(uri)
        elif method == "textDocument/didClose":
            uri = params["textDocument"]["uri"]
            self.docs.pop(uri, None)
            send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
                  "params": {"uri": uri, "diagnostics": []}})
        elif method == "textDocument/hover":
            send({"jsonrpc": "2.0", "id": msg["id"], "result": self._hover(params)})
        elif method == "textDocument/completion":
            send({"jsonrpc": "2.0", "id": msg["id"], "result": self._completion(params)})
        elif method == "textDocument/definition":
            send({"jsonrpc": "2.0", "id": msg["id"], "result": self._definition(params)})
        elif method == "textDocument/documentSymbol":
            send({"jsonrpc": "2.0", "id": msg["id"], "result": self._document_symbols(params)})
        elif msg.get("id") is not None:
            send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
        return True

    def run(self) -> int:
        while True:
            msg = read_message()
            if msg is None:
                break
            if not self.handle(msg):
                break
        return self.exit_code


def main() -> int:
    """Console-script entry point installed as xl-lsp."""
    return Server().run()


if __name__ == "__main__":
    raise SystemExit(main())
