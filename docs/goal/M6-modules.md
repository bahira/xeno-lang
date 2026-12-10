# M6: modules - multiple .xl files (issue #4)

Status: done in the main tree. `python tests/test_xlc.py` -> **Ran 55 tests ... OK**
(47 before, 8 new module tests).

## Syntax chosen

```xl
import vec      // loads vec.xl from the directory of the importing file
```

`import` takes a module name (an identifier), not a string: it avoids Windows
backslash escaping in paths, and the file is always `name.xl` next to the
importer. Imports are top-level declarations like `const`/`struct`/`fn`.

## Design

The module graph is resolved before checking, then compiled as one program.
Pipeline changes, all in `xlc.py`:

| Stage | Change |
|---|---|
| AST | `Import(name)` declaration; `Node.file` and `XLError.file` (optional) |
| Parser | `import name` at top level; the parser records the source file on every declaration and statement |
| Loader | `load_modules(root, sources)`: depth-first over imports, dependencies first, each file once |
| Checker | unchanged rules; duplicate constant/struct/function errors now name the other file |
| Codegen | unchanged: the merged program becomes one C translation unit |
| Manifest | each `@export` entry gains `module` (the declaring file's stem) |

Semantics:

- **Resolution**: `name.xl` next to the importing file. Subdirectories are not
  supported (a shortcut: no path syntax).
- **Flat namespace**: all declarations of the graph share one namespace, so
  cross-file name resolution is just the existing checker. Two files cannot
  both declare `helper`; that is a duplicate-definition error.
- **Visibility**: imports are transitive; there is no `private`.
- **Order**: imported declarations are appended before the importer's own, so
  an imported struct is a complete C type when the importer uses it. Constants
  resolve on demand anyway.
- **Dedup**: a file reached through several paths (diamond) is loaded once,
  keyed by `normcase(abspath(path))`.
- **Cycle**: detected with a DFS stack, reported at the import that closes it:
  `xlc: error: b.xl:1:1: import cycle: a.xl -> b.xl -> a.xl`.
- **Missing import**:
  `xlc: error: cannot import 'nope': nope.xl not found` at the import.
- **Duplicate**: `duplicate function 'helper' (also defined in a.xl)`,
  located in the second file.
- **Errors**: single-file compiles keep `xlc: error: line:col: ...`; once more
  than one file is involved the message is `xlc: error: file:line:col: ...`
  with the source line and caret from the right file.
- **One translation unit**: no separate objects or linker step.

## Tests added (tests/test_xlc.py, class TestModules)

- `test_module_import_codegen`: imported const/struct/function used by the
  importer; struct emitted before the importer's code; manifest `module` tags.
- `test_module_diamond_import_once`: `d` imported by `b` and `c` is emitted once.
- `test_module_missing_import`, `test_module_cycle` (two-file and self-import),
  `test_module_duplicate_definition`, `test_module_import_requires_file`.
- `test_module_end_to_end_gcc`: two files through the CLI
  (`python xlc.py main.xl -o out.c --manifest out.json`), then
  `gcc -std=c11 -O2 -Wall -Wextra -Werror`, run, result checked (10.0).
- `test_module_cli_error_names_file`: the CLI cycle error is prefixed with the
  offending file name.

## What was verified

- Full suite green (55 tests), including the gcc end-to-end module test.
- Generated C for a module graph was compiled by gcc with `-Wall -Wextra
  -Werror` and executed.
- Single-file behavior (including the golden error format and the 47 earlier
  tests) is unchanged.

## What was not verified / residual risk

- No namespaces or selective imports: a large graph must keep every global
  name unique, and any helper name collision is a hard error.
- Imports only resolve in the importing file's directory; there is no search
  path, package layout or `--module-path`.
- `@export` from an imported module is emitted in the same translation unit,
  so linking the same module into two separate compilations would duplicate
  the symbol (not an issue for one-shot compiles).
- Error locations inside an imported function body are attributed to its
  enclosing declaration's file; nested expression nodes carry the file too,
  but the checker's line/col is still the expression's own.
- No incremental compilation or cached parse trees: every compile re-reads and
  re-parses the whole graph.
