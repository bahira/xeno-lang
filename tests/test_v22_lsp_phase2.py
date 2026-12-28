#!/usr/bin/env python3
"""Phase 2 modern IDE provider tests for xl_lsp.py (v2.2)."""
from __future__ import annotations

import json
import os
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

    def initialize(
        self,
        *,
        root_uri: str | None = None,
        workspace_folders: list[dict] | None = None,
    ) -> dict:
        params: dict = {"processId": None, "rootUri": root_uri, "capabilities": {}}
        if workspace_folders is not None:
            params["workspaceFolders"] = workspace_folders
        resp = self.req("initialize", params)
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


def _utf16_slice(line_text: str, start_u16: int, length_u16: int) -> str:
    raw = line_text.encode("utf-16-le")
    seg = raw[start_u16 * 2 : (start_u16 + length_u16) * 2]
    return seg.decode("utf-16-le")


def _decode_semantic_tokens(text: str, data: list[int], legend: dict) -> list[dict]:
    assert len(data) % 5 == 0, f"semantic token data length not multiple of 5: {len(data)}"
    token_types = legend["tokenTypes"]
    token_mods = legend["tokenModifiers"]
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[dict] = []
    cur_line = 0
    cur_col = 0
    for i in range(0, len(data), 5):
        dl, ds, length, ttype, tmod = data[i : i + 5]
        assert dl >= 0 and ds >= 0 and length > 0, (dl, ds, length)
        if dl > 0:
            cur_line += dl
            cur_col = ds
        else:
            cur_col += ds
        mods = {token_mods[b] for b in range(len(token_mods)) if (tmod & (1 << b))}
        tok_text = _utf16_slice(lines[cur_line], cur_col, length)
        out.append({
            "line": cur_line,
            "col": cur_col,
            "length": length,
            "type": token_types[ttype],
            "mods": mods,
            "text": tok_text,
        })
    return out


class TestLspPhase2Providers(unittest.TestCase):
    def test_advertised_capabilities(self):
        c = LspClient()
        try:
            init = c.initialize()
            caps = init["result"]["capabilities"]
            st = caps["semanticTokensProvider"]
            self.assertTrue(st["full"])
            self.assertEqual(
                st["legend"]["tokenTypes"],
                [
                    "namespace", "type", "struct", "parameter", "variable",
                    "function", "keyword", "comment", "string", "number",
                    "operator", "decorator", "property",
                ],
            )
            self.assertEqual(
                st["legend"]["tokenModifiers"],
                ["declaration", "readonly", "defaultLibrary"],
            )
            self.assertTrue(caps["inlayHintProvider"])
            self.assertTrue(caps["foldingRangeProvider"])
            self.assertTrue(caps["workspaceSymbolProvider"])
            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_semantic_tokens_utf16_emoji_and_roles(self):
        with tempfile.TemporaryDirectory() as td:
            helper_p = Path(td) / "helper.xl"
            helper_p.write_text("fn ext_scale(v: f32) -> f32 { return v * 2.0 }\n", encoding="utf-8")
            main_p = Path(td) / "main.xl"
            src = (
                "import helper\n"
                "const SCALE: f32 = 2.0\n"
                "struct Vec2 {\n"
                "  x: f32\n"
                "  y: f32\n"
                "}\n"
                "/* multi\n"
                "   comment */\n"
                "@pure\n"
                "fn compute(p: &Vec2, val: f32) -> f32 {\n"
                '  /* \U0001f600 */ let acc = clamp(p.x + val, 0.0, SCALE)\n'
                '  let tag: str = "hi\U0001f600!"\n'
                "  return ext_scale(acc) + sqrt(val)\n"
                "}\n"
            )
            uri = main_p.as_uri()
            c = LspClient()
            try:
                init = c.initialize(root_uri=Path(td).as_uri())
                legend = init["result"]["capabilities"]["semanticTokensProvider"]["legend"]
                diags = c.open_doc(uri, src)
                self.assertEqual(diags, [], diags)

                res = c.req("textDocument/semanticTokens/full", {"textDocument": {"uri": uri}})["result"]
                decoded = _decode_semantic_tokens(src, res["data"], legend)

                # Verify no overlapping tokens on the same line
                for a, b in zip(decoded, decoded[1:]):
                    if a["line"] == b["line"]:
                        self.assertLessEqual(a["col"] + a["length"], b["col"], (a, b))

                def find_tok(text: str, line: int | None = None) -> dict:
                    matches = [t for t in decoded if t["text"] == text and (line is None or t["line"] == line)]
                    self.assertTrue(matches, f"Token {text!r} (line={line}) not found in {decoded}")
                    return matches[0]

                # Namespace import
                self.assertEqual(find_tok("helper", 0)["type"], "namespace")
                # Readonly const declaration and use
                c_decl = find_tok("SCALE", 1)
                self.assertEqual(c_decl["type"], "variable")
                self.assertEqual(c_decl["mods"], {"declaration", "readonly"})
                c_use = find_tok("SCALE", 10)
                self.assertEqual(c_use["type"], "variable")
                self.assertEqual(c_use["mods"], {"readonly"})
                # Struct declaration + field declaration + struct type ref + field access
                s_decl = find_tok("Vec2", 2)
                self.assertEqual(s_decl["type"], "struct")
                self.assertIn("declaration", s_decl["mods"])
                f_decl = find_tok("x", 3)
                self.assertEqual(f_decl["type"], "property")
                self.assertIn("declaration", f_decl["mods"])
                s_ref = find_tok("Vec2", 9)
                self.assertEqual(s_ref["type"], "struct")
                self.assertNotIn("declaration", s_ref["mods"])
                f_use = find_tok("x", 10)
                self.assertEqual(f_use["type"], "property")
                self.assertNotIn("declaration", f_use["mods"])
                # Multiline comment split across lines 6 and 7
                self.assertEqual(find_tok("/* multi", 6)["type"], "comment")
                self.assertEqual(find_tok("   comment */", 7)["type"], "comment")
                # Decorator
                self.assertEqual(find_tok("@pure", 8)["type"], "decorator")
                # Function declaration + param declaration
                fn_decl = find_tok("compute", 9)
                self.assertEqual(fn_decl["type"], "function")
                self.assertIn("declaration", fn_decl["mods"])
                p_decl = find_tok("val", 9)
                self.assertEqual(p_decl["type"], "parameter")
                self.assertIn("declaration", p_decl["mods"])
                # Emoji line 10: verify UTF-16 columns after `/* 😀 */`
                line10 = src.split("\n")[10]
                let_tok = find_tok("let", 10)
                expected_let_u16 = len(line10[: line10.index("let")].encode("utf-16-le")) // 2
                self.assertEqual(let_tok["col"], expected_let_u16)
                self.assertEqual(let_tok["type"], "keyword")
                # Local variable declaration vs use (not readonly, not param)
                acc_decl = find_tok("acc", 10)
                self.assertEqual(acc_decl["type"], "variable")
                self.assertEqual(acc_decl["mods"], {"declaration"})
                acc_use = find_tok("acc", 12)
                self.assertEqual(acc_use["type"], "variable")
                self.assertEqual(acc_use["mods"], set())
                # Param use on line 10 & 12
                val_use = find_tok("val", 10)
                self.assertEqual(val_use["type"], "parameter")
                self.assertEqual(val_use["mods"], set())
                # Builtin defaultLibrary functions & types
                clamp_tok = find_tok("clamp", 10)
                self.assertEqual(clamp_tok["type"], "function")
                self.assertEqual(clamp_tok["mods"], {"defaultLibrary"})
                sqrt_tok = find_tok("sqrt", 12)
                self.assertEqual(sqrt_tok["type"], "function")
                self.assertEqual(sqrt_tok["mods"], {"defaultLibrary"})
                f32_tok = find_tok("f32", 9)
                self.assertEqual(f32_tok["type"], "type")
                self.assertEqual(f32_tok["mods"], {"defaultLibrary"})
                # User imported function call (no defaultLibrary)
                ext_tok = find_tok("ext_scale", 12)
                self.assertEqual(ext_tok["type"], "function")
                self.assertEqual(ext_tok["mods"], set())
                # Emoji string literal UTF-16 length: `"hi😀!"` = 6 codepoints, 7 UTF-16 units
                str_tok = find_tok('"hi\U0001f600!"', 11)
                self.assertEqual(str_tok["type"], "string")
                self.assertEqual(str_tok["length"], 7)

                self.assertEqual(c.shutdown_and_exit(), 0)
            except Exception:
                c.p.kill()
                raise

    def test_inlay_hints_let_types_and_call_params(self):
        src = (
            "fn blend(lo: f32, hi: f32, alpha: f32) -> f32 {\n"
            "  return lo + (hi - lo) * alpha\n"
            "}\n"
            "fn demo(x: f32, hi: f32) -> f32 {\n"
            "  /* \U0001f600 */ let clipped = clamp(x, 0.0, 1.0)\n"
            "  let explicit: f32 = sqrt(clipped)\n"
            "  let mixed = blend(0.0, hi, 0.5)\n"
            "  return explicit + mixed\n"
            "}\n"
        )
        uri = "file:///tmp/v22_inlay.xl"
        c = LspClient()
        try:
            c.initialize()
            self.assertEqual(c.open_doc(uri, src), [])

            all_hints = c.req("textDocument/inlayHint", {
                "textDocument": {"uri": uri},
                "range": {"start": {"line": 0, "character": 0}, "end": {"line": 9, "character": 0}},
            })["result"]

            by_line: dict[int, list[dict]] = {}
            for h in all_hints:
                by_line.setdefault(h["position"]["line"], []).append(h)

            # Line 4: `/* 😀 */ let clipped = clamp(x, 0.0, 1.0)`
            line4 = src.split("\n")[4]
            l4_labels = [h["label"] for h in by_line[4]]
            self.assertEqual(l4_labels, [": f32", "lo:", "hi:"], by_line[4])
            # Type hint sits right after `clipped` in UTF-16 coordinates
            clipped_end_u16 = len(line4[: line4.index("clipped") + len("clipped")].encode("utf-16-le")) // 2
            self.assertEqual(by_line[4][0]["position"]["character"], clipped_end_u16)
            self.assertEqual(by_line[4][0]["kind"], 1)
            # `x:` is skipped because arg is `Ident("x")` matching param `x`; `lo:`/`hi:` sit at 0.0 / 1.0
            lo_u16 = len(line4[: line4.index("0.0")].encode("utf-16-le")) // 2
            hi_u16 = len(line4[: line4.index("1.0")].encode("utf-16-le")) // 2
            self.assertEqual(by_line[4][1]["position"]["character"], lo_u16)
            self.assertEqual(by_line[4][1]["kind"], 2)
            self.assertEqual(by_line[4][2]["position"]["character"], hi_u16)
            self.assertEqual(by_line[4][2]["kind"], 2)

            # Line 5: annotated `let explicit: f32 = sqrt(clipped)` -> no type hint, no 1-arg call hint
            self.assertNotIn(5, by_line)

            # Line 6: `let mixed = blend(0.0, hi, 0.5)` -> `: f32`, `lo:`, `alpha:` (`hi:` skipped!)
            l6_labels = [h["label"] for h in by_line[6]]
            self.assertEqual(l6_labels, [": f32", "lo:", "alpha:"], by_line[6])

            # Sub-range query returns only line 6 hints
            sub_hints = c.req("textDocument/inlayHint", {
                "textDocument": {"uri": uri},
                "range": {"start": {"line": 6, "character": 0}, "end": {"line": 6, "character": 80}},
            })["result"]
            self.assertEqual([h["label"] for h in sub_hints], [": f32", "lo:", "alpha:"])

            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_folding_ranges_all_three_kinds(self):
        src = (
            "import nn\n"
            "import quant\n"
            "import tensor\n"
            "\n"
            "/* block comment\n"
            "   spanning lines\n"
            "   with { ignored brace } */\n"
            "fn work(x: f32) -> f32 {\n"
            '  let s: str = "{ not a block }"\n'
            "  let acc: f32 = x\n"
            "  for i in 0..4 {\n"
            "    acc += 1.0\n"
            "  }\n"
            "  /* single-line comment */\n"
            "  return acc\n"
            "}\n"
            "fn oneliner(x: f32) -> f32 { return x }\n"
        )
        uri = "file:///tmp/v22_fold.xl"
        c = LspClient()
        try:
            c.initialize()
            c.open_doc(uri, src)
            folds = c.req("textDocument/foldingRange", {"textDocument": {"uri": uri}})["result"]
            self.assertIn({"startLine": 0, "endLine": 2, "kind": "imports"}, folds)
            self.assertIn({"startLine": 4, "endLine": 6, "kind": "comment"}, folds)
            self.assertIn({"startLine": 7, "endLine": 15, "kind": "region"}, folds)
            self.assertIn({"startLine": 10, "endLine": 12, "kind": "region"}, folds)
            # Single-line block & single-line comment must NOT produce folding ranges
            self.assertFalse(any(f["startLine"] == 13 or f["startLine"] == 16 for f in folds), folds)
            self.assertEqual(len(folds), 4, folds)
            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_workspace_symbol_unopened_skip_dirs_and_bound(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sub = root / "kernels"
            sub.mkdir()
            unopened = sub / "warp_ops.xl"
            unopened.write_text(
                "const WARP_LIMIT: i32 = 32\n"
                "struct LatticeNode {\n"
                "  val: f32\n"
                "}\n"
                "fn QuantumWarpKernel(x: f32) -> f32 {\n"
                "  return x\n"
                "}\n",
                encoding="utf-8",
            )
            open_file = root / "active.xl"
            open_file.write_text("fn StaleOnDisk() -> i32 { return 0 }\n", encoding="utf-8")

            # Files in skipped directories MUST be ignored
            for skip in (".git", "build", "dist", "node_modules", "__pycache__"):
                d = root / skip
                d.mkdir()
                (d / "ignored.xl").write_text(
                    f"fn Ignored_{skip.strip('_')}_Warp() -> i32 {{ return 1 }}\n",
                    encoding="utf-8",
                )

            c = LspClient()
            try:
                c.initialize(workspace_folders=[{"uri": root.as_uri(), "name": "ws"}])
                # Open unsaved overlay replacing StaleOnDisk with LiveOverlayWarp
                c.open_doc(
                    open_file.as_uri(),
                    "fn LiveOverlayWarp() -> i32 { return 42 }\n",
                )

                # Case-insensitive substring query hits unopened + open overlay, skips ignored dirs
                syms_warp = c.req("workspace/symbol", {"query": "wArP"})["result"]
                names_warp = {s["name"] for s in syms_warp}
                self.assertIn("QuantumWarpKernel", names_warp)
                self.assertIn("WARP_LIMIT", names_warp)
                self.assertIn("LiveOverlayWarp", names_warp)
                self.assertNotIn("StaleOnDisk", names_warp)
                self.assertFalse(any(n.startswith("Ignored_") for n in names_warp), names_warp)

                # Verify location points to unopened file URI & exact identifier column
                q_sym = next(s for s in syms_warp if s["name"] == "QuantumWarpKernel")
                self.assertEqual(q_sym["location"]["uri"], unopened.as_uri())
                self.assertEqual(q_sym["location"]["range"]["start"], {"line": 4, "character": 3})

                # Empty query finds struct too
                all_syms = c.req("workspace/symbol", {"query": ""})["result"]
                self.assertIn("LatticeNode", {s["name"] for s in all_syms})
                self.assertEqual(c.shutdown_and_exit(), 0)
            except Exception:
                c.p.kill()
                raise

        # Verify bounded <= 256 `.xl` workspace walk
        with tempfile.TemporaryDirectory() as td2:
            r2 = Path(td2)
            for idx in range(270):
                (r2 / f"m_{idx:03d}.xl").write_text(f"fn sym_{idx:03d}() -> i32 {{ return {idx} }}\n", encoding="utf-8")
            srv = xl_lsp.Server()
            srv._set_workspace_roots({"rootUri": r2.as_uri()})
            found = srv._workspace_symbols({"query": "sym_"})
            self.assertLessEqual(len(found), 256)
            self.assertEqual(len(found), 256)

    def test_completion_in_scope_params_and_locals(self):
        src = (
            "fn other(other_param: f32) -> f32 {\n"
            "  let other_local: f32 = other_param\n"
            "  return other_local\n"
            "}\n"
            "fn compute(scale: f32, bias: f32) -> f32 {\n"
            "  let local_acc = scale * 2.0\n"
            "  for idx in 0..4 {\n"
            "    let inner_tmp: f32 = local_acc + bias\n"
            "    local_acc += inner_tmp\n"
            "  }\n"
            "  let later_var: f32 = 1.0\n"
            "  return local_acc + later_var\n"
            "}\n"
        )
        uri = "file:///tmp/v22_comp.xl"
        c = LspClient()
        try:
            c.initialize()
            self.assertEqual(c.open_doc(uri, src), [])

            # Inside `for` block (line 8, col 17): scale, bias, local_acc, idx, inner_tmp are in scope;
            # other_param, other_local, and later_var (declared on line 10) are NOT in scope!
            comp_inner = c.req("textDocument/completion", {
                "textDocument": {"uri": uri},
                "position": {"line": 8, "character": 17},
            })["result"]["items"]
            inner_map = {it["label"]: it for it in comp_inner}
            for expected in ("scale", "bias", "local_acc", "idx", "inner_tmp"):
                self.assertIn(expected, inner_map)
                self.assertEqual(inner_map[expected]["kind"], 6)
            self.assertIn("f32", inner_map["local_acc"]["detail"])
            for excluded in ("other_param", "other_local", "later_var"):
                self.assertNotIn(excluded, inner_map)

            # After `for` block closes (line 11, col 10): idx & inner_tmp are out of scope;
            # scale, bias, local_acc, later_var ARE in scope!
            comp_outer = c.req("textDocument/completion", {
                "textDocument": {"uri": uri},
                "position": {"line": 11, "character": 10},
            })["result"]["items"]
            outer_labels = {it["label"] for it in comp_outer}
            for expected in ("scale", "bias", "local_acc", "later_var"):
                self.assertIn(expected, outer_labels)
            for excluded in ("idx", "inner_tmp", "other_param", "other_local"):
                self.assertNotIn(excluded, outer_labels)

            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_sibling_syntax_error_survival_and_import_parity(self):
        broken_src = (
            "fn broken(x: f32 -> f32 {\n"
            "  let bad = \n"
            "}\n"
            "struct Good {\n"
            "  a: f32\n"
            "}\n"
            "fn healthy(v: f32) -> f32 {\n"
            "  let res = clamp(v, 0.0, 1.0)\n"
            "  return res\n"
            "}\n"
        )
        uri = "file:///tmp/v22_recovery.xl"
        c = LspClient()
        try:
            init = c.initialize()
            legend = init["result"]["capabilities"]["semanticTokensProvider"]["legend"]
            diags = c.open_doc(uri, broken_src)
            self.assertTrue(diags, "Expected diagnostic for syntax error in broken()")

            # documentSymbol STILL returns valid siblings `Good` and `healthy`
            syms = c.req("textDocument/documentSymbol", {"textDocument": {"uri": uri}})["result"]
            sym_names = {s["name"] for s in syms}
            self.assertIn("healthy", sym_names, syms)
            self.assertIn("Good", sym_names, syms)

            # hover STILL works on valid sibling `healthy`
            hv = c.req("textDocument/hover", {
                "textDocument": {"uri": uri},
                "position": {"line": 6, "character": 5},
            })["result"]
            self.assertIsNotNone(hv)
            self.assertIn("fn healthy(v: f32) -> f32", hv["contents"]["value"])

            # inlayHint STILL works on valid sibling `healthy`
            hints = c.req("textDocument/inlayHint", {
                "textDocument": {"uri": uri},
                "range": {"start": {"line": 6, "character": 0}, "end": {"line": 9, "character": 1}},
            })["result"]
            self.assertEqual([h["label"] for h in hints], [": f32", "x:", "lo:", "hi:"])

            # semanticTokens STILL highlights `healthy` as function
            st = c.req("textDocument/semanticTokens/full", {"textDocument": {"uri": uri}})["result"]
            decoded = _decode_semantic_tokens(broken_src, st["data"], legend)
            h_tok = next(t for t in decoded if t["text"] == "healthy" and t["line"] == 6)
            self.assertEqual(h_tok["type"], "function")

            # Incomplete-line local completion still surfaces in-scope params and locals
            typing_src = (
                "fn typing_fn(gain: f32) -> f32 {\n"
                "  let bias = gain + 1.0\n"
                "  let out = \n"
                "}\n"
            )
            c.notify("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": 2},
                "contentChanges": [{"text": typing_src}],
            })
            c.recv()  # diagnostics
            comp_typing = c.req("textDocument/completion", {
                "textDocument": {"uri": uri},
                "position": {"line": 2, "character": 12},
            })["result"]["items"]
            typing_labels = {it["label"] for it in comp_typing}
            self.assertIn("gain", typing_labels)
            self.assertIn("bias", typing_labels)
            self.assertNotIn("out", typing_labels)

            # Empty document safety across all 4 Phase 2 providers
            c.notify("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": 3},
                "contentChanges": [{"text": ""}],
            })
            c.recv()
            self.assertEqual(
                c.req("textDocument/semanticTokens/full", {"textDocument": {"uri": uri}})["result"],
                {"data": []},
            )
            self.assertEqual(
                c.req("textDocument/inlayHint", {"textDocument": {"uri": uri}})["result"],
                [],
            )
            self.assertEqual(
                c.req("textDocument/foldingRange", {"textDocument": {"uri": uri}})["result"],
                [],
            )

            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

        # Import lookup parity: missing import lists all searched paths, self-import shim resolves lib/, true cycle errors
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            miss_p = td_p / "miss.xl"
            miss_src = "import nonexistent_xyz\nfn f() -> i32 { return 1 }\n"
            miss_diags = xl_lsp.diagnose(miss_src, miss_p.as_uri())
            self.assertTrue(miss_diags)
            self.assertIn("not found (searched:", miss_diags[0]["message"])
            self.assertIn(str(td_p / "nonexistent_xyz.xl"), miss_diags[0]["message"])
            self.assertIn(str(xlc.find_lib_dir()), miss_diags[0]["message"])
            # Valid local fn still indexed even when an import is missing
            srv = xl_lsp.Server()
            srv.docs[miss_p.as_uri()] = miss_src
            self.assertIn("f", {s["name"] for s in srv._document_symbols({"textDocument": {"uri": miss_p.as_uri()}})})

            # Self-import forwarding shim (tensor.xl importing stdlib lib/tensor.xl)
            shim_p = td_p / "tensor.xl"
            shim_src = "import tensor\nfn ok_shim(t: &Tensor) -> bool { return tensor_init(t, 2, 2) }\n"
            shim_p.write_text(shim_src, encoding="utf-8")
            self.assertEqual(xl_lsp.diagnose(shim_src, shim_p.as_uri()), [])

            # True self-import cycle (no lib/solo_cycle.xl exists)
            cyc_p = td_p / "solo_cycle.xl"
            cyc_src = "import solo_cycle\nfn g() -> i32 { return 1 }\n"
            cyc_p.write_text(cyc_src, encoding="utf-8")
            cyc_diags = xl_lsp.diagnose(cyc_src, cyc_p.as_uri())
            self.assertTrue(cyc_diags)
            self.assertIn("import cycle", cyc_diags[0]["message"])

    def test_format_document_delegates_to_xlc_core_fmt(self):
        from xlc_core import fmt as core_fmt

        self.assertIs(xl_lsp._core_format_document, core_fmt.format_document)
        sample = "fn f(x: f32) -> f32 {\nreturn x\n}\n"
        self.assertEqual(
            xl_lsp.format_document(sample, tab_size=2, insert_spaces=True),
            core_fmt.format_document(sample, tab_size=2, insert_spaces=True),
        )
        self.assertEqual(
            xl_lsp.format_document(sample, tab_size=4, insert_spaces=False),
            core_fmt.format_document(sample, tab_size=4, insert_spaces=False),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
