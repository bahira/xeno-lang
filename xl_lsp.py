#!/usr/bin/env python3
"""xl_lsp - a Language Server Protocol server for XL.

Editor-agnostic: speaks JSON-RPC over stdio, so VS Code, Neovim, Emacs or
anything else that can start a process gets live diagnostics from the same
compiler that builds the code.

Supported:
  initialize / initialized / shutdown / exit
  textDocument/didOpen, didChange (full sync), didSave, didClose
  -> textDocument/publishDiagnostics (one per compile error, with the span of
     the failing token when it can be located in the line)

Usage (an editor config starts it, you rarely do):
    python xl_lsp.py

Diagnostics come from xlc.compile_source(): the same parser and checker as a
real build, so an error here is an error there.
"""
from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

SUPPORTED_POS_KEYS = {"line", "character"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MiB safety cap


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


def span_of(line_text: str, col: int) -> tuple[int, int]:
    """Character span of the token starting at 1-based `col` (0-based result)."""
    start = max(0, col - 1)
    m = re.match(r"[A-Za-z0-9_\.]+", line_text[start:])
    end = start + (len(m.group(0)) if m else 1)
    return start, end


def diagnose(text: str) -> list[dict]:
    try:
        xlc.compile_source(text)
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
    except RecursionError:
        return [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
                 "severity": 1, "source": "xlc", "message": "input is nested too deeply to compile"}]


class Server:
    def __init__(self) -> None:
        self.docs: dict[str, str] = {}
        self.exit_code = 0

    def publish(self, uri: str) -> None:
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
              "params": {"uri": uri, "diagnostics": diagnose(self.docs.get(uri, ""))}})

    def handle(self, msg: dict) -> bool:
        """Return False to stop the loop."""
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": msg["id"], "result": {
                "capabilities": {
                    "textDocumentSync": 1,  # full
                    "positionEncoding": "utf-16",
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
