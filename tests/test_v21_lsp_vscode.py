#!/usr/bin/env python3
"""Comprehensive v2.1 tests for xl_lsp.py and editors/vscode/."""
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

    def send_raw(self, raw: bytes) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(raw)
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

    def initialize(self) -> dict:
        resp = self.req(
            "initialize",
            {"processId": None, "rootUri": None, "capabilities": {}},
        )
        self.notify("initialized", {})
        return resp

    def shutdown_and_exit(self) -> int:
        try:
            self.req("shutdown")
            self.notify("exit")
            return self.p.wait(timeout=10)
        finally:
            for s in (self.p.stdin, self.p.stdout, self.p.stderr):
                if s is not None:
                    s.close()


class TestLspV21ProtocolAndFeatures(unittest.TestCase):
    def test_builtin_docs_100pct_parity(self):
        missing = sorted(set(xlc.RESERVED_FNS) - set(xl_lsp._BUILTIN_DOCS))
        self.assertEqual(missing, [], f"Missing _BUILTIN_DOCS entries: {missing}")
        self.assertTrue(set(xlc.RESERVED_FNS) <= set(xl_lsp._BUILTIN_DOCS))
        self.assertTrue(set(xlc.ATTRS) <= set(xl_lsp._ATTR_DOCS))
        # Every entry should follow "name(...) -> ret — desc" for signatureHelp
        for fn in xlc.RESERVED_FNS:
            doc = xl_lsp._BUILTIN_DOCS[fn]
            self.assertIn(f"{fn}(", doc, f"Bad doc header for {fn}: {doc}")
            self.assertIn(" -> ", doc, f"Missing return type for {fn}: {doc}")
            self.assertIn(" — ", doc, f"Missing description separator for {fn}: {doc}")

    def test_cli_help_and_version(self):
        r_help = subprocess.run(
            [sys.executable, os.path.join(ROOT, "xl_lsp.py"), "--help"],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        self.assertIn("usage: xl-lsp", r_help.stdout)
        self.assertIn(xlc.__version__, r_help.stdout)

        r_ver = subprocess.run(
            [sys.executable, os.path.join(ROOT, "xl_lsp.py"), "--version"],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(r_ver.returncode, 0, r_ver.stderr)
        self.assertEqual(r_ver.stdout.strip(), f"xl-lsp {xlc.__version__}")

    def test_exit_without_shutdown_returns_1(self):
        c = LspClient()
        try:
            c.initialize()
            c.notify("exit")
            rc = c.p.wait(timeout=10)
            self.assertEqual(rc, 1)
        finally:
            for s in (c.p.stdin, c.p.stdout, c.p.stderr):
                if s is not None:
                    s.close()

    def test_missing_content_length_emits_error(self):
        c = LspClient()
        try:
            c.send_raw(b"X-Bogus: 123\r\n\r\n")
            resp = c.recv()
            self.assertEqual(resp["error"]["code"], -32600)
            self.assertIn("Content-Length", resp["error"]["message"])
            c.p.wait(timeout=10)
        finally:
            for s in (c.p.stdin, c.p.stdout, c.p.stderr):
                if s is not None:
                    s.close()

    def test_unknown_method_and_capabilities(self):
        c = LspClient()
        try:
            init = c.initialize()
            caps = init["result"]["capabilities"]
            self.assertEqual(caps["positionEncoding"], "utf-16")
            self.assertTrue(caps["referencesProvider"])
            self.assertEqual(caps["renameProvider"], {"prepareProvider": True})
            self.assertIn("(", caps["signatureHelpProvider"]["triggerCharacters"])
            self.assertIn(",", caps["signatureHelpProvider"]["triggerCharacters"])
            self.assertTrue(caps["documentFormattingProvider"])
            self.assertTrue(caps["codeActionProvider"])

            unk = c.req("textDocument/doesNotExist", {})
            self.assertIn("error", unk)
            self.assertEqual(unk["error"]["code"], -32601)
            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_decl_identifier_cols_and_local_param_def(self):
        src = (
            "@export\n"
            "fn hello(alpha: i32) -> i32 {\n"
            "  let beta: i32 = alpha + 1\n"
            "  return beta\n"
            "}\n"
            "extern fn extf(z: i32) -> i32\n"
            "struct Vec2 {\n"
            "  x: f32\n"
            "  y: f32\n"
            "}\n"
            "const LIMIT: i32 = 10\n"
        )
        uri = "file:///tmp/v21_spans.xl"
        c = LspClient()
        try:
            c.initialize()
            c.notify("textDocument/didOpen", {
                "textDocument": {"uri": uri, "languageId": "xl", "version": 1, "text": src}
            })
            c.recv()  # publishDiagnostics

            syms = {s["name"]: s for s in c.req("textDocument/documentSymbol", {"textDocument": {"uri": uri}})["result"]}
            # `fn hello` -> col 3..8 (NOT 0..5!)
            self.assertEqual(syms["hello"]["location"]["range"]["start"], {"line": 1, "character": 3})
            self.assertEqual(syms["hello"]["location"]["range"]["end"], {"line": 1, "character": 8})
            # `extern fn extf` -> col 10..14 (NOT 0..4!)
            self.assertEqual(syms["extf"]["location"]["range"]["start"], {"line": 5, "character": 10})
            self.assertEqual(syms["extf"]["location"]["range"]["end"], {"line": 5, "character": 14})
            # `struct Vec2` -> col 7..11
            self.assertEqual(syms["Vec2"]["location"]["range"]["start"], {"line": 6, "character": 7})
            # `const LIMIT` -> col 6..11
            self.assertEqual(syms["LIMIT"]["location"]["range"]["start"], {"line": 10, "character": 6})

            # Definition on param `alpha` use (line 2, col 18) -> param decl (line 1, col 9..14)
            d_alpha = c.req("textDocument/definition", {
                "textDocument": {"uri": uri}, "position": {"line": 2, "character": 19}
            })["result"]
            self.assertEqual(d_alpha["range"]["start"], {"line": 1, "character": 9})
            self.assertEqual(d_alpha["range"]["end"], {"line": 1, "character": 14})

            # Definition on local `beta` use (line 3, col 9) -> local decl (line 2, col 6..10)
            d_beta = c.req("textDocument/definition", {
                "textDocument": {"uri": uri}, "position": {"line": 3, "character": 10}
            })["result"]
            self.assertEqual(d_beta["range"]["start"], {"line": 2, "character": 6})
            self.assertEqual(d_beta["range"]["end"], {"line": 2, "character": 10})

            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_utf16_emoji_positions(self):
        line0 = "fn f() -> f32 { /* \U0001f600 */ return miss }"
        # Codepoint start of `miss`: 31; UTF-16 offset: 32 (emoji is surrogate pair)
        cp_start = line0.index("miss")
        u16_start = len(line0[:cp_start].encode("utf-16-le")) // 2
        self.assertEqual(u16_start, cp_start + 1)

        src = line0 + "\n"
        uri = "file:///tmp/v21_emoji.xl"
        c = LspClient()
        try:
            c.initialize()
            c.notify("textDocument/didOpen", {
                "textDocument": {"uri": uri, "languageId": "xl", "version": 1, "text": src}
            })
            diags = c.recv()["params"]["diagnostics"]
            self.assertEqual(len(diags), 1, diags)
            self.assertEqual(diags[0]["range"]["start"]["character"], u16_start)
            self.assertEqual(diags[0]["range"]["end"]["character"], u16_start + 4)

            # Hover on builtin after an emoji on the same line
            line_ok = "fn f(x: f32) -> f32 { /* \U0001f600 */ return sqrt(x) }\n"
            sqrt_u16 = len(line_ok[:line_ok.index("sqrt")].encode("utf-16-le")) // 2
            c.notify("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": 2},
                "contentChanges": [{"text": line_ok}],
            })
            self.assertEqual(c.recv()["params"]["diagnostics"], [])
            hv = c.req("textDocument/hover", {
                "textDocument": {"uri": uri}, "position": {"line": 0, "character": sqrt_u16 + 1}
            })["result"]
            self.assertIn("sqrt(x: T) -> T", hv["contents"]["value"])
            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_unsaved_import_buffer_refs_rename(self):
        with tempfile.TemporaryDirectory() as td:
            helper_path = os.path.join(td, "helper.xl")
            main_path = os.path.join(td, "main.xl")
            Path(helper_path).write_text("fn old_fn(x: f32) -> f32 { return x }\n", encoding="utf-8")
            helper_uri = Path(helper_path).as_uri()
            main_uri = Path(main_path).as_uri()
            main_src = (
                "import helper\n"
                "fn run(x: f32) -> f32 { return new_fn(x) + new_fn(1.0) }\n"
                "fn other(x: f32) -> f32 { return x + 1.0 }\n"
            )
            c = LspClient()
            try:
                c.initialize()
                # Open unsaved edit of helper.xl renaming old_fn -> new_fn (NOT written to disk!)
                helper_unsaved = "fn new_fn(x: f32) -> f32 { return x * 2.0 }\n"
                c.notify("textDocument/didOpen", {
                    "textDocument": {"uri": helper_uri, "languageId": "xl", "version": 1, "text": helper_unsaved}
                })
                self.assertEqual(c.recv()["params"]["diagnostics"], [])

                c.notify("textDocument/didOpen", {
                    "textDocument": {"uri": main_uri, "languageId": "xl", "version": 1, "text": main_src}
                })
                diags = c.recv()["params"]["diagnostics"]
                self.assertEqual(diags, [], f"Expected unsaved import overlay to resolve new_fn: {diags}")

                # Definition jumps to unsaved helper.xl identifier column (col 3)
                defn = c.req("textDocument/definition", {
                    "textDocument": {"uri": main_uri}, "position": {"line": 1, "character": 32}
                })["result"]
                self.assertEqual(defn["uri"], helper_uri)
                self.assertEqual(defn["range"]["start"], {"line": 0, "character": 3})

                # References with includeDeclaration=True (1 decl + 2 calls) and False (2 calls)
                refs_all = c.req("textDocument/references", {
                    "textDocument": {"uri": main_uri},
                    "position": {"line": 1, "character": 32},
                    "context": {"includeDeclaration": True},
                })["result"]
                self.assertEqual(len(refs_all), 3, refs_all)
                refs_uses = c.req("textDocument/references", {
                    "textDocument": {"uri": main_uri},
                    "position": {"line": 1, "character": 32},
                    "context": {"includeDeclaration": False},
                })["result"]
                self.assertEqual(len(refs_uses), 2, refs_uses)

                # Local param `x` in `run` must NOT collide with `x` in `other` or `helper.new_fn`
                x_refs = c.req("textDocument/references", {
                    "textDocument": {"uri": main_uri},
                    "position": {"line": 1, "character": 7},
                    "context": {"includeDeclaration": True},
                })["result"]
                self.assertEqual(len(x_refs), 2, x_refs)
                self.assertTrue(all(r["uri"] == main_uri and r["range"]["start"]["line"] == 1 for r in x_refs))

                # prepareRename + rename across helper.xl and main.xl
                prep = c.req("textDocument/prepareRename", {
                    "textDocument": {"uri": main_uri}, "position": {"line": 1, "character": 32}
                })["result"]
                self.assertEqual(prep["placeholder"], "new_fn")

                ren = c.req("textDocument/rename", {
                    "textDocument": {"uri": main_uri},
                    "position": {"line": 1, "character": 32},
                    "newName": "scale2",
                })["result"]
                self.assertEqual(len(ren["changes"][helper_uri]), 1)
                self.assertEqual(len(ren["changes"][main_uri]), 2)

                # Invalid rename target returns -32602
                bad_ren = c.req("textDocument/rename", {
                    "textDocument": {"uri": main_uri},
                    "position": {"line": 1, "character": 32},
                    "newName": "return",
                })
                self.assertEqual(bad_ren["error"]["code"], -32602)

                self.assertEqual(c.shutdown_and_exit(), 0)
            except Exception:
                c.p.kill()
                raise

    def test_signature_help_formatting_and_code_action(self):
        src = (
            "fn helper(a: f32, b: f32, c: f32) -> f32 {\n"
            "  return fma(a, b, c)\n"
            "}\n"
            "fn caller(x: f32) -> f32 {\n"
            "  return helper(x, 1.0, 2.0)\n"
            "}\n"
        )
        uri = "file:///tmp/v21_ide.xl"
        c = LspClient()
        try:
            c.initialize()
            c.notify("textDocument/didOpen", {
                "textDocument": {"uri": uri, "languageId": "xl", "version": 1, "text": src}
            })
            self.assertEqual(c.recv()["params"]["diagnostics"], [])

            # Builtin signatureHelp on 3rd arg of `fma(a, b, c)`
            sh_b = c.req("textDocument/signatureHelp", {
                "textDocument": {"uri": uri}, "position": {"line": 1, "character": 19}
            })["result"]
            self.assertIn("fma(a: T, b: T, c: T) -> T", sh_b["signatures"][0]["label"])
            self.assertEqual(sh_b["activeParameter"], 2)

            # User fn signatureHelp on 2nd arg of `helper(x, 1.0, 2.0)`
            sh_u = c.req("textDocument/signatureHelp", {
                "textDocument": {"uri": uri}, "position": {"line": 4, "character": 19}
            })["result"]
            self.assertIn("fn helper(a: f32, b: f32, c: f32) -> f32", sh_u["signatures"][0]["label"])
            self.assertEqual(sh_u["activeParameter"], 1)

            # CodeAction suggests @pure, @no_alloc, @no_io for `helper`
            cas = c.req("textDocument/codeAction", {
                "textDocument": {"uri": uri},
                "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 10}},
                "context": {"diagnostics": []},
            })["result"]
            titles = {a["title"] for a in cas}
            self.assertIn("Add @pure to 'helper'", titles)
            self.assertIn("Add @no_alloc to 'helper'", titles)
            self.assertIn("Add @no_io to 'helper'", titles)

            # CodeAction offers removing violating @pure
            impure = "@pure\nfn noisy() -> void {\n  print(1)\n}\n"
            c.notify("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": 2},
                "contentChanges": [{"text": impure}],
            })
            imp_diags = c.recv()["params"]["diagnostics"]
            self.assertTrue(imp_diags)
            imp_cas = c.req("textDocument/codeAction", {
                "textDocument": {"uri": uri},
                "range": imp_diags[0]["range"],
                "context": {"diagnostics": imp_diags},
            })["result"]
            self.assertTrue(any("Remove @pure" in a["title"] for a in imp_cas), imp_cas)

            # CodeAction offers removing unknown @bogus
            unk_attr = "@bogus\nfn ok() -> i32 { return 1 }\n"
            c.notify("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": 3},
                "contentChanges": [{"text": unk_attr}],
            })
            unk_diags = c.recv()["params"]["diagnostics"]
            self.assertTrue(unk_diags)
            unk_cas = c.req("textDocument/codeAction", {
                "textDocument": {"uri": uri},
                "range": unk_diags[0]["range"],
                "context": {"diagnostics": unk_diags},
            })["result"]
            self.assertTrue(any("@bogus" in a["title"] for a in unk_cas), unk_cas)

            # Formatting preserves comments and strings and is idempotent
            messy = (
                "\n\n"
                "fn f(x: f32) -> f32 {   \n"
                "// keep comment  \n"
                "/* multi\n"
                "   line { block } */\n"
                'let s: str = "  { not_a_brace }  "\n'
                "    return x\n\n\n"
                "  }\n\n"
            )
            c.notify("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": 4},
                "contentChanges": [{"text": messy}],
            })
            c.recv()
            edits = c.req("textDocument/formatting", {
                "textDocument": {"uri": uri},
                "options": {"tabSize": 2, "insertSpaces": True},
            })["result"]
            self.assertEqual(len(edits), 1)
            formatted = edits[0]["newText"]
            self.assertIn('// keep comment', formatted)
            self.assertIn('/* multi\n   line { block } */', formatted)
            self.assertIn('  let s: str = "  { not_a_brace }  "', formatted)
            self.assertIn('  return x', formatted)
            self.assertTrue(formatted.startswith("fn f("))
            self.assertTrue(formatted.endswith("}\n"))
            # Idempotency check
            c.notify("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": 5},
                "contentChanges": [{"text": formatted}],
            })
            c.recv()
            edits2 = c.req("textDocument/formatting", {
                "textDocument": {"uri": uri},
                "options": {"tabSize": 2, "insertSpaces": True},
            })["result"]
            self.assertEqual(edits2, [])

            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_index_doc_cache_and_rename_builtin_rejected(self):
        srv = xl_lsp.Server()
        uri = "file:///tmp/cache_test.xl"
        srv.docs[uri] = "fn add1(x: f32) -> f32 { return sqrt(x) }\n"
        srv.doc_versions[uri] = 1
        e1 = srv._get_doc_index(uri)
        e2 = srv._get_doc_index(uri)
        self.assertIs(e1, e2)
        # Builtin `sqrt` is not renamable
        self.assertIsNone(srv._prepare_rename({"textDocument": {"uri": uri}, "position": {"line": 0, "character": 33}}))
        with self.assertRaises(xl_lsp._LspError) as ctx:
            srv._rename({"textDocument": {"uri": uri}, "position": {"line": 0, "character": 33}, "newName": "my_sqrt"})
        self.assertEqual(ctx.exception.code, -32602)
        # Forward-referenced struct field resolution
        srv.docs[uri] = (
            "fn get_x(p: &Point) -> f32 {\n"
            "  return p.x\n"
            "}\n"
            "struct Point {\n"
            "  x: f32\n"
            "  y: f32\n"
            "}\n"
        )
        e3 = srv._get_doc_index(uri)
        self.assertIsNot(e1, e3)
        fdef = srv._definition({"textDocument": {"uri": uri}, "position": {"line": 1, "character": 11}})
        self.assertIsNotNone(fdef)
        self.assertEqual(fdef["range"]["start"], {"line": 4, "character": 2})
        frefs = srv._references({
            "textDocument": {"uri": uri},
            "position": {"line": 1, "character": 11},
            "context": {"includeDeclaration": True},
        })
        self.assertEqual(len(frefs), 2, frefs)
        hv_p = srv._hover({"textDocument": {"uri": uri}, "position": {"line": 1, "character": 9}})
        self.assertIn("param p: &Point", hv_p["contents"]["value"])



class TestVscodeExtensionV21(unittest.TestCase):
    def test_package_json_and_vscodeignore(self):
        vs_dir = Path(ROOT) / "editors" / "vscode"
        pkg = json.loads((vs_dir / "package.json").read_text(encoding="utf-8"))
        self.assertEqual(pkg["version"], xlc.__version__)
        self.assertIn("vscode-languageclient", pkg.get("dependencies", {}))
        cmds = {c["command"] for c in pkg["contributes"]["commands"]}
        self.assertTrue({"xl.check", "xl.build", "xl.run", "xl.test", "xl.facts"} <= cmds)
        props = pkg["contributes"]["configuration"]["properties"]
        self.assertTrue(
            {"xl.lsp.enabled", "xl.lsp.command", "xl.lsp.args", "xl.lsp.trace.server", "xl.compiler.command"}
            <= set(props)
        )
        self.assertTrue((vs_dir / ".vscodeignore").is_file())

    def test_tmlanguage_parity_with_xlc(self):
        tm_path = Path(ROOT) / "editors" / "vscode" / "syntaxes" / "xl.tmLanguage.json"
        tm = json.loads(tm_path.read_text(encoding="utf-8"))
        attr_pat = tm["repository"]["attributes"]["match"]
        m_attr = re.match(r"^@\((.+)\)\\b$", attr_pat)
        self.assertIsNotNone(m_attr, attr_pat)
        tm_attrs = set(m_attr.group(1).split("|"))
        self.assertEqual(tm_attrs, set(xlc.ATTRS))

        fn_pat = tm["repository"]["builtins"]["match"]
        m_fn = re.match(r"^\\b\((.+)\)\\b$", fn_pat)
        self.assertIsNotNone(m_fn, fn_pat)
        tm_fns = set(m_fn.group(1).split("|"))
        self.assertEqual(tm_fns, set(xlc.RESERVED_FNS))

    def test_extension_js_syntax_and_lifecycle_mock(self):
        ext_js = str(Path(ROOT) / "editors" / "vscode" / "extension.js")
        chk = subprocess.run(["node", "--check", ext_js], capture_output=True, text=True, timeout=10)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        script = r"""
const assert = require("assert");
const Module = require("module");
const path = require("path");

const extPath = process.argv[1];
const origLoad = Module._load;

function makeHarness({ hasClientMod = true, lspEnabled = true, failStart = false } = {}) {
  const logs = [];
  const errors = [];
  const commands = {};
  let starts = 0;
  let stops = 0;

  const mockVscode = {
    workspace: {
      getConfiguration: (section) => ({
        get: (key, def) => {
          if (section === "xl.lsp" && key === "enabled") return lspEnabled;
          if (section === "xl.lsp" && key === "command") return process.execPath;
          if (section === "xl.lsp" && key === "args") return [];
          return def;
        },
      }),
    },
    window: {
      activeTextEditor: null,
      createOutputChannel: () => ({
        appendLine: (m) => logs.push(m),
        append: (m) => logs.push(m),
        clear: () => {},
        show: () => {},
        dispose: () => {},
      }),
      showErrorMessage: (m) => errors.push(m),
      showWarningMessage: (m) => logs.push(m),
    },
    commands: {
      registerCommand: (name, fn) => {
        commands[name] = fn;
        return { dispose: () => { delete commands[name]; } };
      },
    },
  };

  class MockLanguageClient {
    constructor(id, name, serverOptions, clientOptions) {
      this.id = id;
      this.name = name;
      this.serverOptions = serverOptions;
      this.clientOptions = clientOptions;
    }
    start() {
      starts += 1;
      if (failStart) return Promise.reject(new Error("boom"));
      return Promise.resolve("started");
    }
    stop() {
      stops += 1;
      return Promise.resolve("stopped");
    }
  }

  Module._load = function (request, parent, isMain) {
    if (request === "vscode") return mockVscode;
    if (request === "vscode-languageclient/node") {
      if (!hasClientMod) throw new Error("missing");
      return { LanguageClient: MockLanguageClient };
    }
    return origLoad.apply(this, arguments);
  };
  delete require.cache[require.resolve(extPath)];
  const ext = require(extPath);
  const ctx = { subscriptions: [] };
  return {
    ext, ctx, commands, logs, errors,
    getCounts: () => ({ starts, stops }),
    restore: () => { Module._load = origLoad; },
  };
}

(async () => {
  // 1. Happy path: start + dispose/deactivate stops once, registers 5 commands
  let h = makeHarness();
  await h.ext.activate(h.ctx);
  assert.strictEqual(h.getCounts().starts, 1);
  for (const c of ["xl.check", "xl.build", "xl.run", "xl.test", "xl.facts"]) {
    assert.strictEqual(typeof h.commands[c], "function", `missing command ${c}`);
  }
  const stopRes = await h.ext.deactivate();
  assert.strictEqual(stopRes, "stopped");
  assert.strictEqual(h.getCounts().stops, 1);
  // Disposable wrapper must NOT double-stop
  for (const s of h.ctx.subscriptions) {
    if (s && typeof s.dispose === "function") await s.dispose();
  }
  assert.strictEqual(h.getCounts().stops, 1);
  h.restore();

  // 2. Rejected start shows error message and clears client
  h = makeHarness({ failStart: true });
  await h.ext.activate(h.ctx);
  assert.strictEqual(h.errors.length, 1);
  assert.match(h.errors[0], /boom/);
  assert.strictEqual(h.ext.deactivate(), undefined);
  h.restore();

  // 3. Disabled LSP skips LanguageClient start
  h = makeHarness({ lspEnabled: false });
  await h.ext.activate(h.ctx);
  assert.strictEqual(h.getCounts().starts, 0);
  assert.strictEqual(h.ext.deactivate(), undefined);
  h.restore();

  // 4. Missing vscode-languageclient runs --help fallback probe
  h = makeHarness({ hasClientMod: false });
  await h.ext.activate(h.ctx);
  assert.strictEqual(h.getCounts().starts, 0);
  assert.ok(h.logs.some((m) => m.includes("xl-lsp detected") || m.includes("--help")));
  h.restore();
})();
"""
        run = subprocess.run(["node", "-e", script, ext_js], capture_output=True, text=True, timeout=15)
        self.assertEqual(run.returncode, 0, f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
