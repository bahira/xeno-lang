#!/usr/bin/env python3
"""Protocol test for xl_lsp.py v2: diagnostics, multi-file imports, hover, completion, definition, documentSymbol.

Run: python tests/test_lsp.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Client:
    def __init__(self) -> None:
        self.p = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "xl_lsp.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def send(self, msg: dict) -> None:
        body = json.dumps(msg).encode()
        self.p.stdin.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
        self.p.stdin.flush()

    def recv(self) -> dict:
        headers = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise EOFError("server closed the stream")
            line = line.strip()
            if not line:
                break
            k, v = line.split(b":", 1)
            headers[k.lower()] = v.strip()
        return json.loads(self.p.stdout.read(int(headers[b"content-length"])))

    def close(self) -> None:
        try:
            self.send({"jsonrpc": "2.0", "id": 99, "method": "shutdown"})
            self.recv()
            self.send({"jsonrpc": "2.0", "method": "exit"})
            self.p.wait(timeout=10)
        finally:
            for s in (self.p.stdin, self.p.stdout, self.p.stderr):
                s.close()


GOOD = (
    "@pure\n"
    "@export\n"
    "fn add(a: f32[8], b: f32[8]) -> f32 {\n"
    "  let s: f32 = 0.0\n"
    "  for i in 0..8 { s += a[i] + b[i] }\n"
    "  return s\n"
    "}\n"
)
BAD = (
    "fn add(a: f32[8], b: f32[8]) -> f32 {\n"
    "  let s: f32 = 0.0\n"
    "  for i in 0..8 { s += a[i] + c[i] }\n"
    "  return s\n"
    "}\n"
)


class TestLsp(unittest.TestCase):
    def test_protocol(self):
        c = Client()
        try:
            c.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"processId": None, "rootUri": None, "capabilities": {}}})
            init = c.recv()
            self.assertEqual(init["id"], 1)
            self.assertEqual(init["result"]["serverInfo"]["name"], "xl_lsp")
            caps = init["result"]["capabilities"]
            self.assertEqual(caps["textDocumentSync"], 1)
            self.assertTrue(caps["hoverProvider"])
            self.assertTrue(caps["definitionProvider"])
            self.assertTrue(caps["documentSymbolProvider"])
            c.send({"jsonrpc": "2.0", "method": "initialized", "params": {}})

            uri = "file:///tmp/test.xl"
            c.send({"jsonrpc": "2.0", "method": "textDocument/didOpen",
                    "params": {"textDocument": {"uri": uri, "languageId": "xl",
                                                "version": 1, "text": GOOD}}})
            good = c.recv()
            self.assertEqual(good["method"], "textDocument/publishDiagnostics")
            self.assertEqual(good["params"]["diagnostics"], [])

            # Hover on @pure attribute
            c.send({"jsonrpc": "2.0", "id": 2, "method": "textDocument/hover",
                    "params": {"textDocument": {"uri": uri}, "position": {"line": 0, "character": 2}}})
            hv = c.recv()
            self.assertEqual(hv["id"], 2)
            self.assertIn("@pure", hv["result"]["contents"]["value"])

            # Hover on function name `add`
            c.send({"jsonrpc": "2.0", "id": 3, "method": "textDocument/hover",
                    "params": {"textDocument": {"uri": uri}, "position": {"line": 2, "character": 4}}})
            hv2 = c.recv()
            self.assertIn("fn add(a: f32[8], b: f32[8]) -> f32", hv2["result"]["contents"]["value"])

            # Completion after '@'
            c.send({"jsonrpc": "2.0", "id": 4, "method": "textDocument/completion",
                    "params": {"textDocument": {"uri": uri}, "position": {"line": 0, "character": 1}}})
            comp = c.recv()
            labels = {item["label"] for item in comp["result"]["items"]}
            self.assertIn("certified", labels)
            self.assertIn("pure", labels)
            self.assertIn("soa", labels)

            # Document symbols
            c.send({"jsonrpc": "2.0", "id": 5, "method": "textDocument/documentSymbol",
                    "params": {"textDocument": {"uri": uri}}})
            ds = c.recv()
            self.assertTrue(any(s["name"] == "add" for s in ds["result"]))

            # Go-to-definition
            c.send({"jsonrpc": "2.0", "id": 6, "method": "textDocument/definition",
                    "params": {"textDocument": {"uri": uri}, "position": {"line": 2, "character": 4}}})
            df = c.recv()
            self.assertEqual(df["result"]["range"]["start"]["line"], 2)

            c.send({"jsonrpc": "2.0", "method": "textDocument/didChange",
                    "params": {"textDocument": {"uri": uri, "version": 2},
                               "contentChanges": [{"text": BAD}]}})
            bad = c.recv()
            diags = bad["params"]["diagnostics"]
            self.assertEqual(len(diags), 1, diags)
            d = diags[0]
            self.assertIn("c", d["message"])
            self.assertEqual(d["range"]["start"]["line"], 2)  # 0-based line of the error
            self.assertEqual(d["source"], "xlc")

            c.send({"jsonrpc": "2.0", "method": "textDocument/didClose",
                    "params": {"textDocument": {"uri": uri}}})
            closed = c.recv()
            self.assertEqual(closed["params"]["diagnostics"], [])
        finally:
            c.close()

    def test_multifile_import_diagnostics_and_definition(self):
        with tempfile.TemporaryDirectory() as td:
            helper = os.path.join(td, "helper.xl")
            main_xl = os.path.join(td, "main.xl")
            with open(helper, "w", encoding="utf-8") as f:
                f.write("fn double_it(x: f32) -> f32 { return x * 2.0 }\n")
            src = "import helper\nfn run(x: f32) -> f32 { return double_it(x) }\n"
            with open(main_xl, "w", encoding="utf-8") as f:
                f.write(src)
            uri = "file://" + main_xl
            c = Client()
            try:
                c.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {"processId": None, "rootUri": None, "capabilities": {}}})
                c.recv()
                c.send({"jsonrpc": "2.0", "method": "textDocument/didOpen",
                        "params": {"textDocument": {"uri": uri, "languageId": "xl",
                                                    "version": 1, "text": src}}})
                diag_msg = c.recv()
                self.assertEqual(diag_msg["params"]["diagnostics"], [], diag_msg)

                c.send({"jsonrpc": "2.0", "id": 2, "method": "textDocument/definition",
                        "params": {"textDocument": {"uri": uri}, "position": {"line": 1, "character": 33}}})
                loc = c.recv()["result"]
                self.assertTrue(loc["uri"].endswith("helper.xl"), loc)
                self.assertEqual(loc["range"]["start"]["line"], 0)
            finally:
                c.close()

    def test_v3_multidiag_field_completion_uri_and_stdlib(self):
        with tempfile.TemporaryDirectory() as td:
            # URI with space and %23 ('#')
            sub = os.path.join(td, "dir #1")
            os.makedirs(sub, exist_ok=True)
            f_path = os.path.join(sub, "mod.xl")
            from pathlib import Path
            uri = Path(f_path).as_uri()
            multi_bad = (
                "fn a() -> i32 { return miss_one }\n"
                "fn b() -> i32 { return miss_two }\n"
            )
            c = Client()
            try:
                c.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {"processId": None, "rootUri": None, "capabilities": {}}})
                init = c.recv()
                self.assertTrue(init["result"]["serverInfo"]["version"].startswith("2."))

                # Multi-diagnostics
                c.send({"jsonrpc": "2.0", "method": "textDocument/didOpen",
                        "params": {"textDocument": {"uri": uri, "languageId": "xl",
                                                    "version": 1, "text": multi_bad}}})
                diags = c.recv()["params"]["diagnostics"]
                msgs = " ".join(d["message"] for d in diags)
                self.assertGreaterEqual(len(diags), 2, diags)
                self.assertIn("miss_one", msgs)
                self.assertIn("miss_two", msgs)

                # Struct + view dot completion
                dot_src = (
                    "struct Point {\n"
                    "  x: f32\n"
                    "  y: f32\n"
                    "}\n"
                    "fn f(p: &Point, v: view2d<f32>) -> void {\n"
                    "  let z: f32 = p.\n"
                    "  let w: usize = v.\n"
                    "}\n"
                )
                c.send({"jsonrpc": "2.0", "method": "textDocument/didChange",
                        "params": {"textDocument": {"uri": uri, "version": 2},
                                   "contentChanges": [{"text": dot_src}]}})
                c.recv()  # diagnostics
                c.send({"jsonrpc": "2.0", "id": 2, "method": "textDocument/completion",
                        "params": {"textDocument": {"uri": uri}, "position": {"line": 5, "character": 17}}})
                p_items = {it["label"] for it in c.recv()["result"]["items"]}
                self.assertIn("x", p_items)
                self.assertIn("y", p_items)

                c.send({"jsonrpc": "2.0", "id": 3, "method": "textDocument/completion",
                        "params": {"textDocument": {"uri": uri}, "position": {"line": 6, "character": 19}}})
                v_items = {it["label"] for it in c.recv()["result"]["items"]}
                self.assertTrue({"rows", "cols", "row_stride", "col_stride"}.issubset(v_items), v_items)

                # Stdlib lib/ import resolution
                std_src = "import tensor\n@export fn t_ok(t: &Tensor) -> bool { return tensor_init(t, 2, 2) }\n"
                c.send({"jsonrpc": "2.0", "method": "textDocument/didChange",
                        "params": {"textDocument": {"uri": uri, "version": 3},
                                   "contentChanges": [{"text": std_src}]}})
                std_diags = c.recv()["params"]["diagnostics"]
                self.assertEqual(std_diags, [], std_diags)
            finally:
                c.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
