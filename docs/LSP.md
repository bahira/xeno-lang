# Editor support (LSP & VS Code)

`xl_lsp.py` is a Language Server Protocol server, also installed as the
`xl-lsp` console command. It speaks JSON-RPC over stdio using the same parser
and checker as `xlc` (`Parser.parse_all()` + `Checker.check_all()`), including
multi-error syntax recovery (valid sibling functions retain `documentSymbol`
and `hover` across syntax errors), transitive stdlib `lib/` import resolution
with searched-paths diagnostics, unsaved buffer overlays, and per-version
caching.

## CLI flags

```bash
xl-lsp --help
xl-lsp --version
```

- Speaks LSP JSON-RPC over stdio (`positionEncoding: "utf-16"`, with full
  codepoint <-> UTF-16 conversion for non-ASCII / emoji buffers).
- Exits with code `1` if `exit` arrives before `shutdown` (LSP spec).
- Returns JSON-RPC error `-32601` for unknown request methods with an `id`.

## VS Code (`editors/vscode/`)

The repository ships a VS Code extension in
[`editors/vscode/`](https://github.com/bahira/xeno-lang/blob/main/editors/vscode/README.md)
with TextMate highlighting (`syntaxes/xl.tmLanguage.json` synced to `xlc.ATTRS`
and `xlc.RESERVED_FNS`), `vscode-languageclient` lifecycle management, and
packaging ignore rules (`.vscodeignore`).

- **Commands**: `xl.check`, `xl.build`, `xl.run`, `xl.test`, `xl.facts`, `xl.init`, `xl.doctor`, `xl.fmt`, `xl.bench`.
- **LSP v3.2 features**: `textDocument/typeDefinition`, `textDocument/documentLink` (`import`/`@certified`/`@proof`), and `textDocument/prepareCallHierarchy` (`incomingCalls`/`outgoingCalls`).
- **Settings**: `xl.lsp.enabled`, `xl.compiler.command`, `xl.lsp.trace.server`.
- **Generic fallback**: install `pip install xl-lang` and point any generic
  LSP client at command `xl-lsp`, language id `xl`, extension `.xl`.

## Neovim (0.11+, built-in LSP)

```lua
vim.lsp.config("xl", {
  cmd = { "xl-lsp" },
  filetypes = { "xl" },
  root_markers = { ".git" },
})
vim.lsp.enable("xl")
vim.filetype.add({ extension = { xl = "xl" } })
```

## Protocol surface (v2.0 + v2.1 + v2.2)

| Method | Behaviour |
|---|---|
| `initialize` | stores `workspaceFolders`/`rootUri`, advertises `positionEncoding: "utf-16"`, `textDocumentSync: 1`, serverInfo `xl_lsp`, and all providers below |
| `textDocument/didOpen`, `didChange`, `didSave` | overlays unsaved imports, runs `Parser.parse_all()` + `Checker.check_all()`, publishes diagnostics (UTF-16 ranges, imported-error line mapping, searched-paths import errors) |
| `textDocument/didClose` | clears diagnostics and drops cached state |
| `textDocument/hover` | docs for all 119 `xlc.RESERVED_FNS`, all 17 `xlc.ATTRS`, types, and user symbols (preserved across sibling syntax errors via `Parser.parse_all()`) |
| `textDocument/completion` | keywords, builtins, in-scope enclosing-function params & locals, `@` attributes, and `.` fields on `struct`, generic `view1d`/`view2d`, and typed `view1d_*`/`view2d_*` |
| `textDocument/definition` | identifier-token (`name_line`/`name_col`) jumps for top-level decls plus scoped params, locals, and struct fields |
| `textDocument/documentSymbol` | outline entries pointing at identifier spans (preserved across sibling syntax errors) |
| `textDocument/references` | finds declaration and references using scoped indexing |
| `textDocument/prepareRename`, `rename` | validates identifier rename and emits workspace edits |
| `textDocument/signatureHelp` | displays parameter signatures and active parameter index |
| `textDocument/semanticTokens/full` | UTF-16 delta-encoded 5-tuples distinguishing decorators, params, locals, readonly consts, structs, fields, functions, and `defaultLibrary` builtins |
| `textDocument/inlayHint` | inferred `: <type>` hints for unannotated `let` bindings and `param:` hints on calls with `>= 2` arguments |
| `textDocument/foldingRange` | foldable `{ ... }` blocks (`region`), multiline `/* ... */` comments (`comment`), and contiguous `import` runs (`imports`) |
| `workspace/symbol` | case-insensitive substring symbol lookup across open buffers and bounded workspace `.xl` files |
| `textDocument/formatting` | delegates to `xlc_core.fmt.format_document` (same idempotent formatter as `xlc fmt`, preserving comments and strings) |
| `textDocument/codeAction` | quick-fixes (e.g. `@no_alloc`, `@no_io`, `@pure` capability attribute suggestions) |
| `shutdown`, `exit` | clean stop (`rc=0` after `shutdown`, `rc=1` without prior `shutdown`) |

Tested by `tests/test_lsp.py`, `tests/test_v21_lsp_vscode.py`, and
`tests/test_v22_lsp_phase2.py` (protocol round-trips, UTF-16 emoji ranges and
semantic token deltas, inlay hints, folding ranges, workspace symbols, local
completion, `Parser.parse_all()` syntax-error resilience, `name_col` spans,
unsaved imports, builtin and TextMate parity, and Node mock lifecycle checks
for `extension.js`).
