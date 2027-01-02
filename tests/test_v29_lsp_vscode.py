# SPDX-License-Identifier: MIT
"""Tests for xl_lsp v3.2 (typeDefinition, documentLink, callHierarchy) and VS Code grammar/commands."""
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


def _range_contains(outer: dict, inner: dict) -> bool:
    o0 = (outer["start"]["line"], outer["start"]["character"])
    o1 = (outer["end"]["line"], outer["end"]["character"])
    i0 = (inner["start"]["line"], inner["start"]["character"])
    i1 = (inner["end"]["line"], inner["end"]["character"])
    return o0 <= i0 and i1 <= o1


class TestLspV32Providers(unittest.TestCase):
    def test_v32_capabilities_advertised(self) -> None:
        c = LspClient()
        try:
            init = c.initialize()
            caps = init["result"]["capabilities"]
            self.assertIs(caps["typeDefinitionProvider"], True)
            self.assertEqual(caps["documentLinkProvider"], {"resolveProvider": False})
            self.assertIs(caps["callHierarchyProvider"], True)
            # Earlier v3.x capabilities remain intact
            self.assertIs(caps["documentHighlightProvider"], True)
            self.assertIs(caps["selectionRangeProvider"], True)
            self.assertEqual(caps["codeLensProvider"], {"resolveProvider": False})
            self.assertIs(caps["hoverProvider"], True)
            self.assertIs(caps["definitionProvider"], True)
            self.assertIs(caps["workspaceSymbolProvider"], True)
            self.assertEqual(c.shutdown_and_exit(), 0)
        except Exception:
            c.p.kill()
            raise

    def test_type_definition_var_param_field_inferred_crossfile_utf16(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            geom_p = Path(td) / "geom.xl"
            geom_src = (
                "/* \U0001f600 */ struct Vec2 {\n"
                "  x: f32\n"
                "  y: f32\n"
                "}\n"
            )
            geom_p.write_text(geom_src, encoding="utf-8")
            geom_lines = geom_src.split("\n")
            vec2_col = _u16_col(geom_lines[0], "Vec2")

            main_p = Path(td) / "main.xl"
            clean_src = (
                "import geom\n"
                "struct Box {\n"
                "  center: Vec2\n"
                "  radius: f32\n"
                "}\n"
                "fn use_all(b: &Box, v: &Vec2, s: f32) -> f32 {\n"
                "  /* \U0001f600 */ let copy_b: &Box = b\n"
                "  let inferred = copy_b\n"
                "  return b.center.x + v.y + inferred.radius + s\n"
                "}\n"
            )
            main_lines = clean_src.split("\n")
            uri = main_p.as_uri()
            geom_uri = geom_p.as_uri()
            box_col = _u16_col(main_lines[1], "Box")

            c = LspClient()
            try:
                c.initialize(root_uri=Path(td).as_uri())
                diags = c.open_doc(uri, clean_src)
                self.assertEqual(diags, [], diags)

                # 1. Param `v: &Vec2` -> cross-file `struct Vec2` with UTF-16 offset
                td_v = c.req("textDocument/typeDefinition", {
                    "textDocument": {"uri": uri},
                    "position": {"line": 8, "character": _u16_col(main_lines[8], "v.y")},
                })["result"]
                self.assertEqual(td_v["uri"], geom_uri)
                self.assertEqual(td_v["range"]["start"], {"line": 0, "character": vec2_col})
                self.assertEqual(td_v["range"]["end"], {"line": 0, "character": vec2_col + len("Vec2")})

                # 2. Param `b: &Box` at decl -> `struct Box`
                td_b = c.req("textDocument/typeDefinition", {
                    "textDocument": {"uri": uri},
                    "position": {"line": 5, "character": _u16_col(main_lines[5], "b:")},
                })["result"]
                self.assertEqual(td_b["uri"], uri)
                self.assertEqual(td_b["range"]["start"], {"line": 1, "character": box_col})

                # 3. Typed local `copy_b: Box` after emoji comment -> `struct Box`
                td_local = c.req("textDocument/typeDefinition", {
                    "textDocument": {"uri": uri},
                    "position": {"line": 6, "character": _u16_col(main_lines[6], "copy_b") + 1},
                })["result"]
                self.assertEqual(td_local["uri"], uri)
                self.assertEqual(td_local["range"]["start"], {"line": 1, "character": box_col})

                # 4. Inferred unannotated local `let inferred = copy_b` -> `struct Box`
                td_inf = c.req("textDocument/typeDefinition", {
                    "textDocument": {"uri": uri},
                    "position": {"line": 7, "character": _u16_col(main_lines[7], "inferred")},
                })["result"]
                self.assertEqual(td_inf["uri"], uri)
                self.assertEqual(td_inf["range"]["start"], {"line": 1, "character": box_col})

                # 5. Struct field `b.center` (and decl `center: Vec2`) -> cross-file `struct Vec2`
                for ln, ch in (
                    (2, _u16_col(main_lines[2], "center")),
                    (8, _u16_col(main_lines[8], "center")),
                ):
                    td_fld = c.req("textDocument/typeDefinition", {
                        "textDocument": {"uri": uri},
                        "position": {"line": ln, "character": ch},
                    })["result"]
                    self.assertEqual(td_fld["uri"], geom_uri)
                    self.assertEqual(td_fld["range"]["start"], {"line": 0, "character": vec2_col})

                # 6. Struct name itself -> self
                td_self = c.req("textDocument/typeDefinition", {
                    "textDocument": {"uri": uri},
                    "position": {"line": 1, "character": box_col + 1},
                })["result"]
                self.assertEqual(td_self["uri"], uri)
                self.assertEqual(td_self["range"]["start"], {"line": 1, "character": box_col})

                # 7. Primitive param `s: f32` -> None
                td_prim = c.req("textDocument/typeDefinition", {
                    "textDocument": {"uri": uri},
                    "position": {"line": 5, "character": _u16_col(main_lines[5], "s:")},
                })["result"]
                self.assertIsNone(td_prim)

                self.assertEqual(c.shutdown_and_exit(), 0)
            except Exception:
                c.p.kill()
                raise

    def test_document_links_import_certified_proof_and_utf16(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            helper_p = Path(td) / "helper.xl"
            helper_p.write_text("fn id_fn(x: f32) -> f32 { return x }\n", encoding="utf-8")
            cert_p = Path(td) / "tanh_cert.json"
            cert_p.write_text('{"name":"tanh"}', encoding="utf-8")
            proofs_dir = Path(ROOT) / "proofs"
            xenomind_lean = proofs_dir / "XenoMind.lean"
            self.assertTrue(xenomind_lean.is_file())
            tropical_xl = Path(ROOT) / "lib" / "tropical.xl"
            self.assertTrue(tropical_xl.is_file())

            main_p = Path(td) / "app.xl"
            src = (
                "import helper\n"
                "import tropical\n"
                "import nonexistent_mod\n"
                "// import helper\n"
                '/* @certified("tanh_cert.json") */\n'
                '/* \U0001f600 */ @certified("tanh_cert")\n'
                '@proof("XenoMind.lean")\n'
                '@proof("XenoMind.lean#some_thm")\n'
                '@certified("missing_cert_name")\n'
                "fn run(x: f32) -> f32 { return id_fn(x) }\n"
            )
            lines = src.split("\n")
            uri = main_p.as_uri()
            c = LspClient()
            try:
                c.initialize(root_uri=Path(td).as_uri())
                c.open_doc(uri, src)
                links = c.req("textDocument/documentLink", {"textDocument": {"uri": uri}})["result"]
                got = [
                    (
                        lk["range"]["start"]["line"],
                        lk["range"]["start"]["character"],
                        lk["range"]["end"]["character"],
                        lk["target"],
                    )
                    for lk in links
                ]
                expected = [
                    (
                        0,
                        _u16_col(lines[0], "helper"),
                        _u16_col(lines[0], "helper") + len("helper"),
                        helper_p.as_uri(),
                    ),
                    (
                        1,
                        _u16_col(lines[1], "tropical"),
                        _u16_col(lines[1], "tropical") + len("tropical"),
                        tropical_xl.as_uri(),
                    ),
                    (
                        5,
                        _u16_col(lines[5], "tanh_cert"),
                        _u16_col(lines[5], "tanh_cert") + len("tanh_cert"),
                        cert_p.as_uri(),
                    ),
                    (
                        6,
                        _u16_col(lines[6], "XenoMind.lean"),
                        _u16_col(lines[6], "XenoMind.lean") + len("XenoMind.lean"),
                        xenomind_lean.as_uri(),
                    ),
                    (
                        7,
                        _u16_col(lines[7], "XenoMind.lean#some_thm"),
                        _u16_col(lines[7], "XenoMind.lean#some_thm") + len("XenoMind.lean#some_thm"),
                        xenomind_lean.as_uri(),
                    ),
                ]
                self.assertEqual(got, expected, links)
                self.assertTrue(all(lk["target"].startswith("file://") for lk in links))
                self.assertEqual(c.shutdown_and_exit(), 0)
            except Exception:
                c.p.kill()
                raise

    def test_call_hierarchy_incoming_outgoing_crossfile_and_utf16(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lib_p = Path(td) / "mathlib.xl"
            lib_src = (
                "fn leaf(x: f32) -> f32 {\n"
                "  return sqrt(x)\n"
                "}\n"
                "fn mid(x: f32) -> f32 {\n"
                "  /* \U0001f600 */ return leaf(x) + leaf(x + 1.0)\n"
                "}\n"
                "fn rec(n: i32) -> i32 {\n"
                "  if n <= 0 { return 0 }\n"
                "  return rec(n - 1)\n"
                "}\n"
            )
            lib_p.write_text(lib_src, encoding="utf-8")
            lib_lines = lib_src.split("\n")

            open_caller_p = Path(td) / "open_caller.xl"
            open_caller_src = (
                "import mathlib\n"
                "fn entry_open(x: f32) -> f32 {\n"
                "  let acc: f32 = 0.0\n"
                "  for i in 0..4 {\n"
                "    acc += mid(x)\n"
                "  }\n"
                "  return acc + leaf(x)\n"
                "}\n"
            )

            ws_caller_p = Path(td) / "ws_caller.xl"
            ws_caller_src = (
                "import mathlib\n"
                "fn entry_ws(x: f32) -> f32 {\n"
                "  return leaf(x)\n"
                "}\n"
            )
            ws_caller_p.write_text(ws_caller_src, encoding="utf-8")

            # Unrelated file defining its own `leaf` must NOT pollute incomingCalls for mathlib.leaf
            other_p = Path(td) / "other.xl"
            other_src = (
                "fn leaf(x: f32) -> f32 { return x }\n"
                "fn unrelated(x: f32) -> f32 { return leaf(x) }\n"
            )
            other_p.write_text(other_src, encoding="utf-8")

            c = LspClient()
            try:
                c.initialize(root_uri=Path(td).as_uri())
                self.assertEqual(c.open_doc(lib_p.as_uri(), lib_src), [])
                self.assertEqual(c.open_doc(open_caller_p.as_uri(), open_caller_src), [])

                # 1. prepareCallHierarchy on non-function -> None
                non_fn = c.req("textDocument/prepareCallHierarchy", {
                    "textDocument": {"uri": lib_p.as_uri()},
                    "position": {"line": 1, "character": _u16_col(lib_lines[1], "sqrt")},
                })["result"]
                self.assertIsNone(non_fn)

                # 2. prepareCallHierarchy on `mid` decl
                prep_mid = c.req("textDocument/prepareCallHierarchy", {
                    "textDocument": {"uri": lib_p.as_uri()},
                    "position": {"line": 3, "character": _u16_col(lib_lines[3], "mid") + 1},
                })["result"]
                self.assertEqual(len(prep_mid), 1)
                mid_item = prep_mid[0]
                self.assertEqual(mid_item["name"], "mid")
                self.assertEqual(mid_item["kind"], 12)
                self.assertEqual(mid_item["uri"], lib_p.as_uri())
                self.assertTrue(_range_contains(mid_item["range"], mid_item["selectionRange"]))

                # 3. outgoingCalls of `mid` -> `leaf` with 2 UTF-16 call ranges
                out_mid = c.req("callHierarchy/outgoingCalls", {"item": mid_item})["result"]
                self.assertEqual(len(out_mid), 1, out_mid)
                self.assertEqual(out_mid[0]["to"]["name"], "leaf")
                self.assertTrue(_range_contains(out_mid[0]["to"]["range"], out_mid[0]["to"]["selectionRange"]))
                expected_leaf_cols = [
                    _u16_col(lib_lines[4], "leaf", 0),
                    _u16_col(lib_lines[4], "leaf", 1),
                ]
                got_leaf_cols = [r["start"]["character"] for r in out_mid[0]["fromRanges"]]
                self.assertEqual(got_leaf_cols, expected_leaf_cols)

                # 4. incomingCalls of `leaf` -> `mid` (same file), `entry_open` (open importer), `entry_ws` (unopened ws importer)
                leaf_item = out_mid[0]["to"]
                inc_leaf = c.req("callHierarchy/incomingCalls", {"item": leaf_item})["result"]
                by_name = {it["from"]["name"]: it for it in inc_leaf}
                self.assertEqual(set(by_name.keys()), {"mid", "entry_open", "entry_ws"}, inc_leaf)
                self.assertEqual(len(by_name["mid"]["fromRanges"]), 2)
                self.assertEqual([r["start"]["character"] for r in by_name["mid"]["fromRanges"]], expected_leaf_cols)
                self.assertEqual(len(by_name["entry_open"]["fromRanges"]), 1)
                self.assertEqual(len(by_name["entry_ws"]["fromRanges"]), 1)
                for entry in inc_leaf:
                    self.assertTrue(_range_contains(entry["from"]["range"], entry["from"]["selectionRange"]))

                # 5. prepareCallHierarchy on call site in open_caller.xl -> resolves to mathlib.mid
                oc_lines = open_caller_src.split("\n")
                prep_site = c.req("textDocument/prepareCallHierarchy", {
                    "textDocument": {"uri": open_caller_p.as_uri()},
                    "position": {"line": 4, "character": _u16_col(oc_lines[4], "mid")},
                })["result"]
                self.assertEqual(prep_site[0]["uri"], lib_p.as_uri())
                self.assertEqual(prep_site[0]["name"], "mid")

                # 6. Recursive self-call
                prep_rec = c.req("textDocument/prepareCallHierarchy", {
                    "textDocument": {"uri": lib_p.as_uri()},
                    "position": {"line": 6, "character": _u16_col(lib_lines[6], "rec")},
                })["result"][0]
                self.assertEqual([x["to"]["name"] for x in c.req("callHierarchy/outgoingCalls", {"item": prep_rec})["result"]], ["rec"])
                self.assertEqual([x["from"]["name"] for x in c.req("callHierarchy/incomingCalls", {"item": prep_rec})["result"]], ["rec"])

                # 7. Builtin-only outgoing calls -> []
                out_leaf = c.req("callHierarchy/outgoingCalls", {"item": leaf_item})["result"]
                self.assertEqual(out_leaf, [])

                self.assertEqual(c.shutdown_and_exit(), 0)
            except Exception:
                c.p.kill()
                raise


class TestVscodeV29GrammarAndCommands(unittest.TestCase):
    def test_tmlanguage_v29_rules_and_parity(self) -> None:
        tm_path = Path(ROOT) / "editors" / "vscode" / "syntaxes" / "xl.tmLanguage.json"
        tm = json.loads(tm_path.read_text(encoding="utf-8"))
        repo = tm["repository"]

        # Preserve exact parity with xlc.ATTRS and xlc.RESERVED_FNS
        attr_pat = repo["attributes"]["match"]
        m_attr = re.match(r"^@\((.+)\)\\b$", attr_pat)
        self.assertIsNotNone(m_attr, attr_pat)
        self.assertEqual(set(m_attr.group(1).split("|")), set(xlc.ATTRS))

        fn_pat = repo["builtins"]["match"]
        m_fn = re.match(r"^\\b\((.+)\)\\b$", fn_pat)
        self.assertIsNotNone(m_fn, fn_pat)
        self.assertEqual(set(m_fn.group(1).split("|")), set(xlc.RESERVED_FNS))

        # Required attributes highlighted (including @proof)
        includes = [p.get("include") for p in tm["patterns"]]
        self.assertIn("#view_helpers", includes)
        attr_re = re.compile(attr_pat)
        for req_attr in (
            "export", "pure", "no_alloc", "no_io", "prop", "certified", "proof",
            "persistent", "spear_fast", "parallel_det", "verify_freivalds",
            "soa", "kulisch", "warp_reduce", "packed",
        ):
            self.assertRegex(f"@{req_attr}", attr_re)

        # static_assert highlighted
        kw_re = re.compile(repo["keywords"]["match"])
        self.assertRegex("static_assert", kw_re)

        # view1d_* / view2d_* highlighted
        vh_re = re.compile(repo["view_helpers"]["match"])
        for sym in ("view1d_get", "view1d_set", "view1d_custom", "view2d_transpose", "view2d_tile"):
            self.assertRegex(sym, vh_re)

        # Binary, hex, and underscore numeric literals match in full
        num_re = re.compile(repo["numbers"]["match"])
        for lit in ("0b1010_0101", "0B01_10", "0xDE_AD_BE_EF", "0X1f_2a", "1_000_000", "3_141.592_653f", "0o75_5"):
            m = num_re.fullmatch(lit)
            self.assertIsNotNone(m, f"number literal {lit!r} failed fullmatch against {repo['numbers']['match']}")

    def test_package_json_keeps_280_and_registers_fmt_bench(self) -> None:
        vs_dir = Path(ROOT) / "editors" / "vscode"
        pkg = json.loads((vs_dir / "package.json").read_text(encoding="utf-8"))
        self.assertEqual(pkg["version"], "2.9.0")
        self.assertEqual(pkg["version"], xlc.__version__)
        cmds = {c["command"]: c["title"] for c in pkg["contributes"]["commands"]}
        self.assertIn("xl.fmt", cmds)
        self.assertIn("xl.bench", cmds)
        for existing in ("xl.check", "xl.build", "xl.run", "xl.test", "xl.facts", "xl.init", "xl.doctor"):
            self.assertIn(existing, cmds)

    def test_extension_js_fmt_and_bench_commands(self) -> None:
        ext_js = str(Path(ROOT) / "editors" / "vscode" / "extension.js")
        chk = subprocess.run(["node", "--check", ext_js], capture_output=True, text=True, timeout=10)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        script = r"""
const assert = require("assert");
const Module = require("module");
const cp = require("child_process");
const { pathToFileURL } = require("url");

const extPath = process.argv[1];
const origLoad = Module._load;
const origExecFile = cp.execFile;
const calls = [];
cp.execFile = (cmd, args, opts, cb) => {
  calls.push({ cmd, args });
  if (typeof cb === "function") cb(null, "ok\n", "");
};

const commands = {};
const mockVscode = {
  workspace: {
    getConfiguration: (section) => ({
      get: (key, def) => {
        if (section === "xl.lsp" && key === "enabled") return false;
        if (section === "xl.compiler" && key === "command") return "xlc-mock";
        return def;
      },
    }),
  },
  window: {
    activeTextEditor: { document: { uri: { fsPath: "/tmp/demo_active.xl" } } },
    createOutputChannel: () => ({ clear() {}, show() {}, append() {}, appendLine() {} }),
    showErrorMessage: () => {},
    showWarningMessage: () => {},
  },
  commands: {
    registerCommand: (id, fn) => {
      commands[id] = fn;
      return { dispose() {} };
    },
  },
};

Module._load = function (request, parent, isMain) {
  if (request === "vscode") return mockVscode;
  return origLoad.apply(this, arguments);
};

try {
  delete require.cache[require.resolve(extPath)];
  const ext = require(extPath);
  const ctx = { subscriptions: [] };
  ext.activate(ctx);
  assert.strictEqual(typeof commands["xl.fmt"], "function");
  assert.strictEqual(typeof commands["xl.bench"], "function");

  commands["xl.fmt"]();
  assert.deepStrictEqual(calls.pop(), { cmd: "xlc-mock", args: ["fmt", "-w", "/tmp/demo_active.xl"] });

  const uriArg = pathToFileURL("/tmp/codelens_target.xl").href;
  commands["xl.fmt"](uriArg);
  assert.deepStrictEqual(calls.pop(), { cmd: "xlc-mock", args: ["fmt", "-w", "/tmp/codelens_target.xl"] });

  commands["xl.bench"]();
  assert.deepStrictEqual(calls.pop(), { cmd: "xlc-mock", args: ["bench", "/tmp/demo_active.xl"] });

  commands["xl.bench"](uriArg, "compute");
  assert.deepStrictEqual(calls.pop(), { cmd: "xlc-mock", args: ["bench", "/tmp/codelens_target.xl", "--fn", "compute"] });

  ext.deactivate();
  console.log("FMT_BENCH_OK");
} finally {
  cp.execFile = origExecFile;
  Module._load = origLoad;
}
"""
        res = subprocess.run(["node", "-e", script, ext_js], capture_output=True, text=True, timeout=10)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("FMT_BENCH_OK", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
