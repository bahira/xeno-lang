#!/usr/bin/env python3
"""xl_lsp - a Language Server Protocol server for XL (v2).

Editor-agnostic: speaks JSON-RPC over stdio, so VS Code, Neovim, Emacs or
anything else that can start a process gets live diagnostics, hover,
completion, go-to-definition, and document symbols directly from xlc.

Supported:
  initialize / initialized / shutdown / exit
  textDocument/didOpen, didChange (full sync), didSave, didClose
  textDocument/hover
  textDocument/completion (triggers: '@', '.')
  textDocument/definition
  textDocument/documentSymbol
  -> textDocument/publishDiagnostics (supports multi-file `import` resolution)
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

SUPPORTED_POS_KEYS = {"line", "character"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MiB safety cap

_ATTR_DOCS = {
    "export": "Export function as C/WASM/CUDA/WGSL entry point (`xl_<name>`).",
    "inline": "Hint compiler to inline helper function.",
    "align": "Align struct memory layout (`@align(64)`).",
    "stream": "Emit streaming non-temporal store hints for write-only loops.",
    "spear_fast": "Prefer pure-ALU SPEAR fast-slot activations.",
    "parallel_det": "Deterministic sharded parallel reduction (`@parallel_det(shards)`).",
    "verify_freivalds": "Emit Freivalds probabilistic matmul verification over F_{2^61-1}.",
    "persistent": "Persistent Mode deadline budget (`@persistent(deadline_s)`).",
    "packed": "Zero-padding struct / packed codec format (`raw|xbt1|tcq8|b243|int4|fitq2|exl3`).",
    "warp_reduce": "Warp-shuffle tree reduction width (`@warp_reduce(16|32)`).",
    "kulisch": "Exact compensated Kulisch TwoSum/TwoProd accumulation.",
    "certified": "Bind cryptographically verified `kernel-forge` Bernstein certificate (`@certified(\"name\")`).",
    "pure": "Enforce zero-I/O, zero-heap-alloc purity transitively.",
    "no_alloc": "Enforce zero heap/string allocations and no extern calls transitively.",
    "no_io": "Enforce zero I/O (`print`/`newline`) and no extern calls transitively.",
    "prop": "Mark a scalar predicate (`-> bool|i32`) for `xlc --check-props` testing & shrinking.",
    "soa": "Structure-of-Arrays aligned column layout (`@soa(64)`).",
}

_BUILTIN_DOCS = {
    "cert_eval": "cert_eval(name: str, x: f32|f64) -> f32|f64 — evaluate verified Bernstein Horner polynomial.",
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
}

_ALL_BUILTINS = sorted(
    xlc.MATH1 | xlc.MATH2 | xlc.MATH3 | xlc.SPEAR1 | xlc.SPEAR2 | xlc.FAST1 | xlc.FAST2
    | xlc.STR_FNS | xlc.HEAP_FNS | xlc.PACKED_FNS | xlc.VIEW_FNS | xlc.WARP_FNS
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
    p = uri[7:] if uri.startswith("file://") else uri
    return p.replace("%20", " ")


def path_to_uri(path: str) -> str:
    abs_p = os.path.abspath(path)
    return "file://" + abs_p.replace(" ", "%20")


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


def _load_merged_program(text: str, uri: str | None) -> xlc.Program:
    """Parse buffer `text` and resolve `import` decls relative to `uri` when available."""
    parsed = xlc.Parser(xlc.lex(text), file=uri_to_path(uri) if uri else None).parse()
    imports = [d for d in parsed.decls if isinstance(d, xlc.Import)]
    if not imports:
        return parsed
    if not uri:
        imp = imports[0]
        raise xlc.XLError("import needs a file URI to resolve against", imp.line, imp.col)
    root_path = uri_to_path(uri)
    base_dir = os.path.dirname(root_path)
    decls: list[Any] = []
    seen: set[str] = {os.path.normcase(os.path.abspath(root_path))}
    for imp in imports:
        mod_path = os.path.normpath(os.path.join(base_dir, imp.name + ".xl"))
        mod_sources: dict[str, str] = {}
        mod_prog = xlc.load_modules(mod_path, mod_sources)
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
    return xlc.Program(decls)


def diagnose(text: str, uri: str | None = None) -> list[dict]:
    try:
        prog = _load_merged_program(text, uri)
        xlc.generate(prog)
        return []
    except xlc.XLError as ex:
        line = ex.line or 1
        col = ex.col or 1
        line_text = text.splitlines()[line - 1] if 0 < line <= len(text.splitlines()) else ""
        start, end = span_of(line_text, col)
        return [{
            "range": {"start": {"line": line - 1, "character": start},
                      "end": {"line": line - 1, "character": end}},
            "severity": 1,  # Error
            "source": "xlc",
            "message": ex.msg,
        }]
    except OSError as ex:
        return [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
                 "severity": 1, "source": "xlc", "message": str(ex)}]
    except RecursionError:
        return [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
                 "severity": 1, "source": "xlc", "message": "input is nested too deeply to compile"}]


def _index_doc(text: str, uri: str) -> dict[str, dict[str, Any]]:
    """Best-effort symbol table for hover, completion, definition, and documentSymbol."""
    syms: dict[str, dict[str, Any]] = {}
    root_path = uri_to_path(uri)
    try:
        prog = _load_merged_program(text, uri)
    except Exception:
        try:
            prog = xlc.Parser(xlc.lex(text), file=root_path).parse()
        except Exception:
            return syms
    ck: xlc.Checker | None = None
    try:
        ck = xlc.Checker(prog)
        ck.check()
    except Exception:
        ck = None

    def _fmt_tr(tr: xlc.TypeRef | None) -> str:
        if tr is None:
            return "void"
        dims = "".join("[?]" for _ in tr.dims)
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
            fields = ", ".join(f"{fn}: {ft}" for fn, ft in (ck.structs[d.name].items() if (ck and d.name in ck.structs) else []))
            syms[d.name] = {"kind": 23, "detail": f"struct {d.name} {{ {fields} }}", "uri": loc_uri, "line": ln, "col": col, "local": loc_file == root_path}
        elif isinstance(d, xlc.ConstDecl):
            val = ck.consts.get(d.name, "?") if ck else "?"
            syms[d.name] = {"kind": 14, "detail": f"const {d.name} = {val}", "uri": loc_uri, "line": ln, "col": col, "local": loc_file == root_path}
    return syms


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
        syms = _index_doc(text, uri)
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
        items: list[dict[str, Any]] = []
        for kw in sorted(xlc.KEYWORDS):
            items.append({"label": kw, "kind": 14, "detail": "keyword"})
        for bt in sorted(xlc.BASE_TYPES):
            items.append({"label": bt, "kind": 25, "detail": "type"})
        for vt in ("view1d<f32>", "view1d<f64>", "view2d<f32>", "view2d<f64>"):
            items.append({"label": vt, "kind": 25, "detail": "dynamic strided view type"})
        for fn in _ALL_BUILTINS:
            items.append({"label": fn, "kind": 3, "detail": _BUILTIN_DOCS.get(fn, "XL builtin")})
        for name, info in _index_doc(text, uri).items():
            items.append({"label": name, "kind": info["kind"], "detail": info["detail"]})
        return {"isIncomplete": False, "items": items}

    def _definition(self, params: dict) -> dict | None:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        text = self.docs.get(uri, "")
        word, _ = word_at(text, pos["line"], pos["character"])
        if not word:
            return None
        syms = _index_doc(text, uri)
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
        syms = _index_doc(text, uri)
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
            # unknown request: answer instead of leaving the client hanging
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
