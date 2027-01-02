# SPDX-License-Identifier: MIT
"""Tests for xl_lsp v3.1 (documentHighlight, selectionRange, codeLens) and VS Code snippets/commands."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import xlc  # noqa: E402
import xl_lsp  # noqa: E402


class LspClient:
    def __init__(self) -> None:
        self.p = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "xl_lsp.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._id = 0

    def next_id(self) -> int:
        self._id += 1
        return self._id

    def send(self, msg: dict) -> None:
        body = json.dumps(msg).encode("utf-8")
        assert self.p.stdin is not None
        self.p.stdin.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
        self.p.stdin.flush()

    def recv(self) -> dict:
        assert self.p.stdout is not None
        headers: dict[bytes, bytes] = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise EOFError("server closed stdout")
            line = line.strip()
            if not line:
                break
            k, v = line.split(b":", 1)
            headers[k.strip().lower()] = v.strip()
        n = int(headers[b"content-length"])
        return json.loads(self.p.stdout.read(n).decode("utf-8"))

    def req(self, method: str, params: dict | None = None) -> dict:
        rid = self.next_id()
        msg: dict = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        while True:
            resp = self.recv()
            if resp.get("id") == rid:
                return resp

    def notify(self, method: str, params: dict | None = None) -> None:
        msg: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)

    def initialize(self, *, root_uri: str | None = None) -> dict:
        resp = self.req("initialize", {"processId": None, "rootUri": root_uri, "capabilities": {}})
        self.notify("initialized", {})
        return resp

    def open_doc(self, uri: str, text: str, version: int = 1) -> list[dict]:
        self.notify("textDocument/didOpen", {
            "textDocument": {"uri": uri, "languageId": "xl", "version": version, "text": text},
        })
        msg = self.recv()
        assert msg["method"] == "textDocument/publishDiagnostics", msg
        return msg["params"]["diagnostics"]

    def shutdown_and_exit(self) -> int:
        try:
            self.req("shutdown")
            self.notify("exit")
            return self.p.wait(timeout=10)
        finally:
            for s in (self.p.stdin, self.p.stdout, self.p.stderr):
                if s is not None:
                    s.close()


def _u16_col(line_text: str, substr: str, occ: int = 0) -> int:
    start = 0
    for _ in range(occ + 1):
        idx = line_text.index(substr, start)
        start = idx + len(substr)
    return len(line_text[:idx].encode("utf-16-le")) // 2


def _range_pos(rng: dict) -> tuple[tuple[int, int], tuple[int, int]]:
    return (
        (rng["start"]["line"], rng["start"]["character"]),
        (rng["end"]["line"], rng["end"]["character"]),
    )


def _flatten_chain(node: dict) -> list[dict]:
    chain: list[dict] = []
    cur: dict | None = node
    while cur is not None:
        chain.append(cur["range"])
        cur = cur.get("parent")
    return chain


def _strip_snippet_placeholders(body_lines: list[str]) -> str:
    text = "\n".join(body_lines)
    # Replace choice tabstops `${1|a,b|}` with first choice `a`
    text = re.sub(r"\$\{\d+\|([^,|]+)[^}]*\}", r"\1", text)
    # Resolve nested or simple `${n:default}` placeholders iteratively
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\$\{\d+:([^{}]*)\}", r"\1", text)
    # Replace bare tabstops `$0`, `${1}`
    text = re.sub(r"\$\{\d+\}", "", text)
    text = re.sub(r"\$\d+", "", text)
    return text


class TestLspV31Providers(unittest.TestCase):
    def test_capabilities_advertised(self) -> None:
        c = LspClient()
        try:
            init = c.initialize()
            caps = init["result"]["capabilities"]
            self.assertIs(caps["documentHighlightProvider"], True)
            self.assertIs(caps["selectionRangeProvider"], True)
            self.assertEqual(caps["codeLensProvider"], {"resolveProvider": False})
            # Existing capabilities remain intact
            self.assertIs(caps["hoverProvider"], True)
            self.assertIs(caps["referencesProvider"], True)
            self.assertIs(caps["inlayHintProvider"], True)
            self.assertIs(caps["foldingRangeProvider"], True)
            self.assertIs(caps["workspaceSymbolProvider"], True)
            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_document_highlight_scope_read_write_and_utf16(self) -> None:
        src = (
            "struct Acc {\n"
            "  val: f32\n"
            "}\n"
            "fn work(p: &Acc, out: f32[4], x: f32[4]) -> f32 {\n"
            "  /* \U0001f600 */ let acc: f32 = 0.0\n"
            "  for i in 0..4 {\n"
            "    acc += x[i]\n"
            "    out[i] = acc\n"
            "  }\n"
            "  if acc == 0.0 {\n"
            "    acc = acc + 1.0\n"
            "  }\n"
            "  p.val = p.val + acc\n"
            "  return sqrt(acc)\n"
            "}\n"
            "fn other(acc: f32) -> f32 {\n"
            "  return acc * 2.0\n"
            "}\n"
        )
        lines = src.split("\n")
        uri = "file:///tmp/v27_highlight.xl"
        c = LspClient()
        try:
            c.initialize()
            self.assertEqual(c.open_doc(uri, src), [])

            # Query on `acc` in line 4 (`/* 😀 */ let acc: f32 = 0.0`) with UTF-16 offset
            acc_l4_u16 = _u16_col(lines[4], "acc")
            hl = c.req("textDocument/documentHighlight", {
                "textDocument": {"uri": uri},
                "position": {"line": 4, "character": acc_l4_u16 + 1},
            })["result"]
            by_pos = {(h["range"]["start"]["line"], h["range"]["start"]["character"]): h["kind"] for h in hl}
            expected = {
                (4, acc_l4_u16): 3,                      # let acc (decl -> write)
                (6, _u16_col(lines[6], "acc")): 3,       # acc += (compound assign -> write)
                (7, _u16_col(lines[7], "acc")): 2,       # out[i] = acc (read)
                (9, _u16_col(lines[9], "acc")): 2,       # if acc == 0.0 (read)
                (10, _u16_col(lines[10], "acc", 0)): 3,  # acc = ... (assign -> write)
                (10, _u16_col(lines[10], "acc", 1)): 2,  # ... = acc + 1.0 (read)
                (12, _u16_col(lines[12], "acc")): 2,     # + acc (read)
                (13, _u16_col(lines[13], "acc")): 2,     # sqrt(acc) (read)
            }
            self.assertEqual(by_pos, expected, hl)
            # Scope isolation: `other(acc: f32)` on lines 15..16 must NOT appear
            self.assertTrue(all(h["range"]["start"]["line"] < 15 for h in hl), hl)

            # Array element write `out[i] = acc` -> param decl (3) and indexed write (3)
            out_hl = c.req("textDocument/documentHighlight", {
                "textDocument": {"uri": uri},
                "position": {"line": 7, "character": _u16_col(lines[7], "out")},
            })["result"]
            self.assertEqual(
                [((h["range"]["start"]["line"], h["range"]["start"]["character"]), h["kind"]) for h in out_hl],
                [
                    ((3, _u16_col(lines[3], "out")), 3),
                    ((7, _u16_col(lines[7], "out")), 3),
                ],
            )

            # Index variable `i` in `out[i]` is read (2), NOT write!
            i_hl = c.req("textDocument/documentHighlight", {
                "textDocument": {"uri": uri},
                "position": {"line": 7, "character": _u16_col(lines[7], "i]")},
            })["result"]
            i_map = {(h["range"]["start"]["line"], h["range"]["start"]["character"]): h["kind"] for h in i_hl}
            self.assertEqual(i_map[(5, _u16_col(lines[5], " i ") + 1)], 3)  # for i decl
            self.assertEqual(i_map[(6, _u16_col(lines[6], "i]"))], 2)       # x[i]
            self.assertEqual(i_map[(7, _u16_col(lines[7], "i]"))], 2)       # out[i]

            # Struct field write `p.val = p.val + acc`
            val_hl = c.req("textDocument/documentHighlight", {
                "textDocument": {"uri": uri},
                "position": {"line": 12, "character": _u16_col(lines[12], "val", 0)},
            })["result"]
            self.assertEqual(
                [((h["range"]["start"]["line"], h["range"]["start"]["character"]), h["kind"]) for h in val_hl],
                [
                    ((1, _u16_col(lines[1], "val")), 3),     # field decl
                    ((12, _u16_col(lines[12], "val", 0)), 3),  # p.val = (write)
                    ((12, _u16_col(lines[12], "val", 1)), 2),  # p.val + ... (read)
                ],
            )

            # Builtin `sqrt` has no local/top _SymRef -> empty list
            sqrt_hl = c.req("textDocument/documentHighlight", {
                "textDocument": {"uri": uri},
                "position": {"line": 13, "character": _u16_col(lines[13], "sqrt")},
            })["result"]
            self.assertEqual(sqrt_hl, [])

            # Top-level highlight stays strictly inside current document even with open importer
            with tempfile.TemporaryDirectory() as td:
                lib_p = Path(td) / "libmod.xl"
                app_p = Path(td) / "app.xl"
                lib_src = "fn shared(z: f32) -> f32 { return z + 1.0 }\nfn use_it(z: f32) -> f32 { return shared(z) }\n"
                app_src = "import libmod\nfn main_fn(z: f32) -> f32 { return shared(z) }\n"
                lib_p.write_text(lib_src, encoding="utf-8")
                c.open_doc(lib_p.as_uri(), lib_src)
                c.open_doc(app_p.as_uri(), app_src)
                lib_hl = c.req("textDocument/documentHighlight", {
                    "textDocument": {"uri": lib_p.as_uri()},
                    "position": {"line": 0, "character": 4},
                })["result"]
                self.assertEqual(len(lib_hl), 2, lib_hl)
                self.assertEqual([h["kind"] for h in lib_hl], [3, 2])

            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_selection_range_hierarchy_utf16_and_ignored_braces(self) -> None:
        src = (
            "fn demo(x: f32) -> f32 {\n"
            '  let note: str = "{ not a block }"\n'
            "  /* { also ignored } */\n"
            "  for i in 0..4 {\n"
            "    /* \U0001f600 */ let total: f32 = x\n"
            "  }\n"
            "  return x\n"
            "}\n"
            "fn oneline(v: f32) -> f32 { return v }\n"
        )
        lines = src.split("\n")
        uri = "file:///tmp/v27_sel.xl"
        c = LspClient()
        try:
            c.initialize()
            c.open_doc(uri, src)

            total_u16 = _u16_col(lines[4], "total")
            v_u16 = _u16_col(lines[8], "v", 1)
            res = c.req("textDocument/selectionRange", {
                "textDocument": {"uri": uri},
                "positions": [
                    {"line": 4, "character": total_u16 + 2},
                    {"line": 8, "character": v_u16},
                ],
            })["result"]
            self.assertEqual(len(res), 2)

            # Chain 0: `total` -> line 4 -> for block (3..5) -> fn block (0..7) -> full doc (0..9)
            c0 = _flatten_chain(res[0])
            self.assertEqual(len(c0), 5, c0)
            self.assertEqual(_range_pos(c0[0]), ((4, total_u16), (4, total_u16 + len("total"))))
            self.assertEqual(_range_pos(c0[1]), ((4, 0), (4, len(lines[4].encode("utf-16-le")) // 2)))
            self.assertEqual(_range_pos(c0[2]), ((3, lines[3].index("{")), (5, lines[5].index("}") + 1)))
            self.assertEqual(_range_pos(c0[3]), ((0, lines[0].index("{")), (7, lines[7].index("}") + 1)))
            self.assertEqual(_range_pos(c0[4]), ((0, 0), (9, 0)))

            # Chain 1: single-line block `v` -> `{ return v }` -> line 8 -> full doc
            c1 = _flatten_chain(res[1])
            self.assertEqual(len(c1), 4, c1)
            self.assertEqual(_range_pos(c1[0]), ((8, v_u16), (8, v_u16 + 1)))
            self.assertEqual(_range_pos(c1[1]), ((8, lines[8].index("{")), (8, lines[8].index("}") + 1)))
            self.assertEqual(_range_pos(c1[2]), ((8, 0), (8, len(lines[8]))))
            self.assertEqual(_range_pos(c1[3]), ((0, 0), (9, 0)))

            # Strict containment invariant across every link
            for chain in (c0, c1):
                for inner, outer in zip(chain, chain[1:]):
                    is_, ie_ = _range_pos(inner)
                    os_, oe_ = _range_pos(outer)
                    self.assertTrue(os_ <= is_ and ie_ <= oe_ and (os_, oe_) != (is_, ie_), (inner, outer))

            # Empty document safety
            c.notify("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": 2},
                "contentChanges": [{"text": ""}],
            })
            c.recv()
            empty_sel = c.req("textDocument/selectionRange", {
                "textDocument": {"uri": uri},
                "positions": [{"line": 0, "character": 0}],
            })["result"]
            self.assertEqual(empty_sel, [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 0}}}])

            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_code_lens_export_prop_recovery_and_imports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            helper_p = Path(td) / "dep.xl"
            helper_p.write_text("@export\nfn dep_kernel(x: f32) -> f32 { return x }\n", encoding="utf-8")
            main_p = Path(td) / "main.xl"
            src = (
                "import dep\n"
                "extern fn ext_fn(x: f32) -> f32\n"
                "fn helper(x: f32) -> f32 { return x + 1.0 }\n"
                "@pure\n"
                "@export\n"
                "fn compute(x: f32) -> f32 {\n"
                "  return helper(x)\n"
                "}\n"
                "@prop\n"
                "fn prop_id(x: i32) -> bool {\n"
                "  return x == x\n"
                "}\n"
            )
            uri = main_p.as_uri()
            c = LspClient()
            try:
                c.initialize(root_uri=Path(td).as_uri())
                self.assertEqual(c.open_doc(uri, src), [])
                lenses = c.req("textDocument/codeLens", {"textDocument": {"uri": uri}})["result"]
                summary = [
                    (ln["range"]["start"]["line"], ln["command"]["title"], ln["command"]["command"], ln["command"]["arguments"])
                    for ln in lenses
                ]
                self.assertEqual(
                    summary,
                    [
                        (3, "XL: Run", "xl.run", [uri, "compute"]),
                        (3, "XL: Bench", "xl.bench", [uri, "compute"]),
                        (8, "XL: Check Properties", "xl.test", [uri, "prop_id"]),
                    ],
                )

                # Syntax error in another fn must not drop valid sibling CodeLenses
                broken = (
                    "fn broken(x: f32 -> f32 {\n"
                    "@export\n"
                    "fn ok_export(x: f32) -> f32 { return x }\n"
                    "@prop\n"
                    "fn ok_prop(x: i32) -> bool { return x == x }\n"
                )
                c.notify("textDocument/didChange", {
                    "textDocument": {"uri": uri, "version": 2},
                    "contentChanges": [{"text": broken}],
                })
                c.recv()
                lenses2 = c.req("textDocument/codeLens", {"textDocument": {"uri": uri}})["result"]
                cmds2 = {ln["command"]["command"] for ln in lenses2}
                self.assertEqual(cmds2, {"xl.run", "xl.bench", "xl.test"}, lenses2)

                # Empty document returns []
                c.notify("textDocument/didChange", {
                    "textDocument": {"uri": uri, "version": 3},
                    "contentChanges": [{"text": ""}],
                })
                c.recv()
                self.assertEqual(c.req("textDocument/codeLens", {"textDocument": {"uri": uri}})["result"], [])

                self.assertEqual(c.shutdown_and_exit(), 0)
            except Exception:
                c.p.kill()
                raise


class TestVscodeSnippetsAndCommands(unittest.TestCase):
    def test_snippets_json_and_xl_syntax(self) -> None:
        snippets_path = Path(ROOT) / "editors" / "vscode" / "snippets" / "xl.json"
        self.assertTrue(snippets_path.is_file(), f"missing {snippets_path}")
        data = json.loads(snippets_path.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)

        expected_prefixes = {
            "export", "pure", "noalloc", "certified", "prop", "persistent",
            "fn", "for", "struct", "matmul", "letarr", "import",
        }
        seen_prefixes: set[str] = set()
        for name, entry in data.items():
            self.assertIsInstance(entry, dict, name)
            prefix = entry.get("prefix")
            body = entry.get("body")
            desc = entry.get("description")
            self.assertIsInstance(prefix, str, name)
            self.assertTrue(prefix, name)
            self.assertIsInstance(body, list, name)
            self.assertTrue(body and all(isinstance(line, str) for line in body), name)
            self.assertIsInstance(desc, str, name)
            self.assertTrue(desc, name)
            seen_prefixes.add(prefix)

        self.assertEqual(seen_prefixes, expected_prefixes)
        self.assertEqual(len(data), 12)

        # Verify top-level declaration snippets parse cleanly via xlc after stripping tabstops
        top_level_prefixes = {"export", "pure", "noalloc", "certified", "prop", "persistent", "fn", "struct", "import"}
        for entry in data.values():
            if entry["prefix"] in top_level_prefixes:
                rendered = _strip_snippet_placeholders(entry["body"]) + "\n"
                if entry["prefix"] == "fn":
                    rendered = rendered.replace("{\n  \n}", "{\n  return x\n}")
                prog = xlc.Parser(xlc.lex(rendered)).parse()
                self.assertTrue(prog.decls, entry["prefix"])
            elif entry["prefix"] == "matmul":
                rendered = _strip_snippet_placeholders(entry["body"]).replace("[M]", "[4]").replace("[K]", "[4]").replace("[N]", "[4]")
                rendered = rendered.replace("0..M", "0..4").replace("0..K", "0..4").replace("0..N", "0..4")
                prog = xlc.Parser(xlc.lex(rendered)).parse()
                self.assertEqual(len(prog.decls), 1)
            elif entry["prefix"] in ("for", "letarr"):
                body = _strip_snippet_placeholders(entry["body"])
                wrapped = f"fn _snip(n: usize) -> void {{\n  {body}\n}}\n"
                if entry["prefix"] == "letarr":
                    wrapped = wrapped.replace("[N]", "[8]")
                prog = xlc.Parser(xlc.lex(wrapped)).parse()
                self.assertEqual(len(prog.decls), 1)

    def test_package_json_registers_snippets_and_commands(self) -> None:
        vs_dir = Path(ROOT) / "editors" / "vscode"
        pkg = json.loads((vs_dir / "package.json").read_text(encoding="utf-8"))
        self.assertEqual(pkg["version"], xlc.__version__)

        snippets = pkg["contributes"].get("snippets") or []
        self.assertIn({"language": "xl", "path": "./snippets/xl.json"}, snippets)
        self.assertTrue((vs_dir / "snippets" / "xl.json").is_file())

        cmd_map = {c["command"]: c["title"] for c in pkg["contributes"]["commands"]}
        self.assertEqual(cmd_map.get("xl.init"), "XL: Init Project")
        self.assertEqual(cmd_map.get("xl.doctor"), "XL: Doctor")
        for existing in ("xl.check", "xl.build", "xl.run", "xl.test", "xl.facts"):
            self.assertIn(existing, cmd_map)


if __name__ == "__main__":
    unittest.main(verbosity=2)
