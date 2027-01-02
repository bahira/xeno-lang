# XL CLI Reference

`xlc` ships both the single-command legacy interface and structured subcommands (`build`, `run`, `check`, `test`, `fmt`, `bench`, `cert`, `info`, `init`, `doctor`, and `completions`), alongside `xlc-gpu`, `xl-lsp`, `xl-mind`, and `xl-mind-mcp`.

Current release: `2.9.0`.

## Environment & toolchain check

```bash
xlc info
xlc doctor [--json]
```

- `xlc info` prints JSON with detected `version`, `runtime_dir`, `lib_dir`, `simd_flags`, `default_cflags`, `clang`, `gcc`, `wasm_ld`, `wasm_toolchain`, `nvcc`, and `node`.
- `xlc doctor [--json]` runs environment and toolchain health checks (C compiler, WASM toolchain, runtime headers, optional `node`) with human-readable or JSON output.

## Project scaffolding (`xlc init`)

```bash
xlc init <dir>
```

Scaffolds a minimal XL project directory under `<dir>` ready for `xlc check`, `xlc test`, and `xlc build`.

## Multi-error syntax & type checking (`xlc check`)

```bash
xlc check module.xl [-I dir ...] [--json] [--facts report.json] [--cert-json cert.json ...] [--cert-pubkey hex_or_path] [--require-cert-sig]
```

Runs `Parser.parse_all()` + `Checker.check_all()` and reports **all** syntax, type, purity, `@no_alloc`/`@no_io` capability, alias, dynamic-shape, and use-after-free diagnostics in one pass. `--json` emits structured machine-readable diagnostics on `stdout`. Missing imports list every searched path (`cannot import '<mod>': not found (searched: ...)`). Passing `--facts report.json` emits a signed `xlc.facts.v1` JSON receipt (`receipt_sha256`). Imports resolve in order:
1. Importing file's directory
2. Each `-I` / `--include-dir` directory
3. Bundled XL stdlib directory (`xlc.find_lib_dir()`)

## Property-based kernel testing (`xlc test` / `--check-props`)

```bash
xlc test module.xl [-I dir ...] [--json] [--prop-runs 200] [--prop-seed 20261228] [--prop-json prop.json] \
    [--bounds-check] [--cert-json cert.json ...] [--cert-pubkey hex_or_path] [--require-cert-sig]
```

Compiles `@prop` kernels (scalars as well as static and dynamic arrays with linked `usize` dims) strictly inside a temporary directory and runs deterministic SIMD-tail-stratified random + boundary trials with two-stage counterexample shrinking (dims then elements). `--json` prints a structured `xl.test.v1` report (`ok`, `total`, `passed`, `failed`, `cases`) to `stdout`; with `--prop-json`, writes a signed `xlc.propcheck.v1` receipt (`receipt_sha256`).

## Canonical formatting (`xlc fmt`)

```bash
xlc fmt [files... | -] [--check] [--diff] [--json] [-w | --write] [--indent 4] [--stdin-filename path.xl]
xlc build module.xl --target c|cpp|js|wgsl|cuda|rust [--dry-run]
xlc completions bash|zsh|fish
```

Applies the canonical idempotent XL formatter (`xlc_core.fmt.format_document`, shared with `xl-lsp`), preserving `//` and `/* */` comments and string literals verbatim:
- Default (no flags): prints formatted output to `stdout` (accepts `-` or empty args for `stdin`).
- `--check`: exits `1` if any file would be reformatted, `0` if already formatted.
- `--diff`: prints a unified diff of formatting changes.
- `--json`: prints a structured `xl.fmt.v1` report (`ok`, `check`, `files: [{path, changed}]`) to `stdout`.
- `-w` / `--write`: rewrites files in place.
- `--indent N`: indentation width in spaces (default `4`).
- `--stdin-filename path.xl`: labels `stdin` entries in `--diff` / `--json` reports.
- `xlc build --dry-run`: prints an `xl.build_plan.v1` JSON plan without invoking compilers; `--target rust` emits `Cargo.toml`/`build.rs`/`src/lib.rs`, and `c`/`cpp` also emit `<stem>Config.cmake` and `<stem>.pc`.
- `xlc completions bash|zsh|fish`: emits shell completion scripts on `stdout`.

## Native kernel microbenchmarking (`xlc bench`)

```bash
xlc bench module.xl [--fn NAME] [--dim k=v ...] [--warmup 20] [--iters 200] \
    [--bounds-check] [--cc CC] [--cflags "..."] [-I dir ...] \
    [--cert cert.json ...] [--cert-pubkey hex_or_path] [--require-cert-sig] [--json bench.json]
```

Compiles `module.xl` inside a temporary directory with `-O3` + host `default_simd_flags()` (zero artifacts left in the working tree), allocates 64-byte aligned buffers for static and dynamic arrays (`--dim NAME=INT`, default `1024`), prevents dead-code elimination via a `volatile` sink, and prints `min_ns`, `median_ns`, `p95_ns`, estimated `gb_per_s`, and SIMD loop counts. With `--json bench.json`, writes a SHA-256 signed `xlc.bench.v1` receipt (`receipt_sha256`).

## One-command builds (`xlc build`)

```bash
xlc build kernel.xl --target python -o dist_py/  [--bounds-check] [--line-directives] [--facts report.json] [--cc clang|gcc] [--cflags "..."]
xlc build kernel.xl --target js     -o dist_js/  [--bounds-check] [--facts report.json]
xlc build kernel.xl --target c      -o dist_c/   [--bounds-check] [--line-directives] [--facts report.json]
xlc build kernel.xl --target cpp    -o dist_cpp/ [--bounds-check] [--line-directives] [--facts report.json] 
```

Outputs:
- `--target c`: `<stem>.c`, `<stem>.h`, `<stem>_manifest.json` (`--line-directives` emits `#line` mappings back to `.xl`).
- `--target cpp`: emits a C++17 `.hpp` header wrapper alongside the generated C99 output and manifest for typed C++ integration.
- `--target python`: `<stem>.c`, `<stem>.h`, `lib<stem>.so` (`.dylib`/`.dll`), zero-dep `<stem>.py` (`ctypes` wrapper accepting `list`, `array.array`, `memoryview`, `ctypes`, `numpy.ndarray`, inferring dynamic dimensions and allocating `None` outputs), `<stem>_manifest.json`.
- `--target js`: `<stem>.wasm.c`, 0-import `<stem>.wasm` (verified via opcode-level scanner), browser-safe `<stem>.mjs` ES module (`loadModule()` using dynamic `await import('node:fs/promises')` under Node and `fetch()` in browsers, snapshotting live `memory.buffer` views before `xl_wasm_reset()`, exposing `alloc`/`reset`/`view`, 2D nested/flat shape inference, read-only no-writeback, `BigInt` coercion, and typed `bool` returns), `<stem>.d.ts` TypeScript declarations (emitted automatically alongside `<stem>.mjs`), and `<stem>_manifest.json`.
- Unwrapped `@export` functions (e.g., by-value `struct` or `view1d`/`view2d` params) are reported in JSON `skipped_exports` and trigger a concise warning on `stderr` (keeping `stdout` pure JSON).

## Compile & run (`xlc run`)

```bash
xlc run module.xl [--fn entry] [--bounds-check] [-- arg1 arg2 ...]
```

Compiles to a temporary native executable in `/tmp` (deleted automatically) and invokes `xl_<entry>(...)`.

## Inline & file Python JIT (`xlc.jit`)

```python
from pathlib import Path
import xlc

mod = xlc.jit(xl_source)                   # SHA-256 cached .so + ctypes module
mod_file = xlc.jit(Path("kernel.xl"))      # or xlc.jit("kernel.xl"), resolves relative imports
f = xlc.jit(xl_source, fn="saxpy")         # bind one exported function directly

@xlc.jit
def sq(x):
    """@export fn sq(x: f32) -> f32 { return x * x }"""
```

## Cryptographic certificate tooling (`xlc cert`)

Pure-stdlib RFC 8032 Ed25519 signing and verification over `b"xl-cert-v1:" + pubkey_bytes + bytes.fromhex(sha256)` (preserving `kernel-forge` content-addressed `sha256` without embedding `ed25519_pubkey` inside the hashed object):

```bash
xlc cert keygen --out-priv key.priv --out-pub key.pub
xlc cert sign   cert.json --key key.priv -o cert_signed.json
xlc cert verify cert_signed.json --pubkey key.pub --require-signature
```

## XENO-MIND CLI (`xl-mind`)

Zero-dependency Python 3.10+ stdlib CLI (no NumPy required; `.so` cache under `<tempdir>/xl_mind_cache`):

```bash
xl-mind info [--json]
xl-mind doctor [--json]
xl-mind qubo --input problem.json [--decomp] [--block-size 20] [--max-sweeps 6] [--max-nodes 50000000] [--json]
xl-mind tans (--compress IN | --decompress IN) -o OUT [--json]
xl-mind tans --check-trace trace.json [--threshold 0.35] [--json]
xl-mind lie [--dim 64] [--steps 100] [--scale 0.08] [--no-backtrack] [--json]
xl-mind se3 [--scenario quadruped_gait|drone_6dof_dock|arm_grasp] [--horizon 12] [--switch-penalty F] \
    [--max-nodes 0] [--latent-dim 24] [--receipt] [--sign-seed-hex HEX64] [--json]
xl-mind pot [--wasm path.wasm] [--tamper none|logit|weight|state|nonce] [--json]
xl-mind vertical (portfolio|placement|scheduling) (--input file.json | --csv file.csv) \
    [--target-k K] [--max-per-sector M] [--verify] [--sign-seed-hex HEX64] \
    [--decomp] [--block-size 20] [--max-sweeps 6] [--max-nodes 50000000] [--json]
xl-mind mcp
xl-mind mcp-config
```

Notes:
- Passing `--receipt` or `--sign-seed-hex` to `xl-mind se3` emits a canonical sorted-JSON SHA-256 `xl.mind.se3.receipt.v1` receipt (optionally Ed25519-signed when `--sign-seed-hex` is supplied; never use demo seeds like `"01" * 32` in production).
- `xl-mind vertical portfolio` supports `max_per_sector=1` and exact binary slack-bit cardinality encoding for `max_per_sector > 1`.

## MCP server (`xl-mind-mcp`)

Zero-dependency stdio MCP `2025-06-18` JSON-RPC 2.0 server (also launched via `xl-mind mcp`). Auto-detects and echoes NDJSON or `Content-Length` framing; diagnostics go strictly to `stderr`:

```bash
xl-mind-mcp --self-test      # initialize handshake, tools/list, doctor, NQ=4 QUBO check
xl-mind-mcp --print-config   # print copy-pasteable mcpServers JSON
xl-mind-mcp                  # run stdio server
```

See [`docs/MCP.md`](MCP.md) for tools (15 tools incl. `xl_mind_verify_wasm`, `xl_mind_verify_chain`, `xl_mind_conformal_predict`, `xl_mind_check_xl`), resources & templates, prompts, client configs, and security notes.

## Legacy compilation flags

```bash
xlc input.xl -o out.c|out.wasm|out.cu|out.wgsl|out_dir/
    [--target c|wasm|cuda|wgsl|all]
    [-I dir ...]
    [--bounds-check] [--line-directives]
    [--host] [--cuda-graph]
    [--cert-json cert.json ...] [--cert-pubkey hex_or_path] [--require-cert-sig]
    [--from-superspear] [--spear-fast] [--spear-n 256] [--emit-xl path]
    [--manifest manifest.json]
    [--facts report.json]
    [--check-props] [--prop-runs 200] [--prop-seed 20261228] [--prop-json prop.json]
```

Notes:
- `--target wasm -o out.wasm` supports multi-file `import` modules and enforces `imports == 0` with real WASM bytecode opcode verification.
- `-I dir` / `--include-dir` is forwarded across all targets (`c`, `wasm`, `cuda`, `wgsl`, and `all`).
- Under `--target all`, if WGSL lowering cannot compile a module (e.g., `f64` kernels), `xlc` emits `xlc: warning: wgsl target skipped (...)` to `stderr` instead of silently dropping `.wgsl`.
- `--facts` writes a signed `xlc.facts.v1` JSON receipt (`receipt_sha256`); `--check-props` runs `@prop` kernels with `--prop-runs`, `--prop-seed`, and optional `--prop-json`.

## GPU compiler (`xlc-gpu`)

```bash
xlc-gpu input.xl --target wgsl|cuda -o out.wgsl|out.cu
        [-I dir ...]
        [--host] [--cuda-graph]
        [--reduce2pass sum|prod|max|min]
        [--auto-2pass]
        [--skip-non-void]
        [--cert-json cert.json ...] [--cert-pubkey hex_or_path] [--require-cert-sig]
        [--manifest manifest.json]
```

`-I` / `--include-dir` resolves imported `.xl` modules during GPU compilation. `--auto-2pass` automatically emits `<fn>_pass1` and `<fn>_pass2` cross-workgroup reductions for exported 1D `f32` reduction kernels. `--skip-non-void` emits non-`void` `@export` functions as `__device__` helpers in CUDA and omits them from WGSL compute roots (allowing full compilation of mixed modules such as `bench/kernels.xl`).

## Language server (`xl-lsp`) & VS Code extension

Speaks JSON-RPC over stdio (`--help`, `--version`, UTF-16 positions) with `Parser.parse_all()` + `Checker.check_all()` multi-error diagnostics, stdlib `lib/` import resolution, unsaved buffer overlays, hover (119/119 builtins), definition (`name_line`/`name_col` + scoped locals/params), document symbols, references, rename, signature help, `semanticTokens/full`, `inlayHint`, `foldingRange`, `workspace/symbol`, formatting (`xlc_core.fmt.format_document`), code actions, and in-scope param/local + `@` / `.` completion. VS Code extension: `editors/vscode/` (see [`docs/LSP.md`](https://github.com/bahira/xeno-lang/blob/main/docs/LSP.md)).
