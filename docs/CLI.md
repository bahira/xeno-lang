# XL CLI Reference (`v2.0.0`)

`xlc` ships both the single-command legacy interface and structured v2.0+ subcommands (`build`, `run`, `check`, `test`, `fmt`, `bench`, `cert`, `info`), plus `xlc-gpu` and `xl-lsp`.

## Environment & toolchain check

```bash
xlc info
```

Prints JSON with detected `version`, `runtime_dir`, `lib_dir`, `simd_flags`, `default_cflags`, `clang`, `gcc`, `wasm_ld`, `wasm_toolchain`, `nvcc`, and `node`.

## Multi-error syntax & type checking (`xlc check`)

```bash
xlc check module.xl [-I dir ...] [--facts report.json] [--cert-json cert.json ...] [--cert-pubkey hex_or_path] [--require-cert-sig]
```

Runs `Parser.parse_all()` + `Checker.check_all()` and reports **all** syntax, type, purity, `@no_alloc`/`@no_io` capability, alias, dynamic-shape, and use-after-free diagnostics in one pass. Missing imports list every searched path (`cannot import '<mod>': not found (searched: ...)`). Passing `--facts report.json` emits a signed `xlc.facts.v1` JSON receipt (`receipt_sha256`). Imports resolve in order:
1. Importing file's directory
2. Each `-I` / `--include-dir` directory
3. Bundled XL stdlib directory (`xlc.find_lib_dir()`)

## Property-based kernel testing (`xlc test` / `--check-props`)

```bash
xlc test module.xl [-I dir ...] [--prop-runs 200] [--prop-seed 20261228] [--prop-json prop.json] \
    [--bounds-check] [--cert-json cert.json ...] [--cert-pubkey hex_or_path] [--require-cert-sig]
```

Compiles `@prop` kernels (scalars as well as static and dynamic arrays with linked `usize` dims) strictly inside a temporary directory and runs deterministic SIMD-tail-stratified random + boundary trials with two-stage counterexample shrinking (dims then elements). With `--prop-json`, writes a signed `xlc.propcheck.v1` receipt (`receipt_sha256`).

## Canonical formatting (`xlc fmt`)

```bash
xlc fmt [files... | -] [--check] [--diff] [-w | --write] [--indent 4]
```

Applies the canonical idempotent XL formatter (`xlc_core.fmt.format_document`, shared with `xl-lsp`), preserving `//` and `/* */` comments and string literals verbatim:
- Default (no flags): prints formatted output to `stdout` (accepts `-` or empty args for `stdin`).
- `--check`: exits `1` if any file would be reformatted, `0` if already formatted.
- `--diff`: prints a unified diff of formatting changes.
- `-w` / `--write`: rewrites files in place.
- `--indent N`: indentation width in spaces (default `4`).

## Native kernel microbenchmarking (`xlc bench`)

```bash
xlc bench module.xl [--fn NAME] [--dim k=v ...] [--warmup 20] [--iters 200] \
    [--bounds-check] [--cc CC] [--cflags "..."] [-I dir ...] \
    [--cert cert.json ...] [--cert-pubkey hex_or_path] [--require-cert-sig] [--json bench.json]
```

Compiles `module.xl` inside a temporary directory with `-O3` + host `default_simd_flags()` (zero artifacts left in the working tree), allocates 64-byte aligned buffers for static and dynamic arrays (`--dim NAME=INT`, default `1024`), prevents dead-code elimination via a `volatile` sink, and prints `min_ns`, `median_ns`, `p95_ns`, estimated `gb_per_s`, and SIMD loop counts. With `--json bench.json`, writes a SHA-256 signed `xlc.bench.v1` receipt (`receipt_sha256`).

## One-command builds (`xlc build`)

```bash
xlc build kernel.xl --target python -o dist_py/ [--bounds-check] [--line-directives] [--facts report.json] [--cc clang|gcc] [--cflags "..."]
xlc build kernel.xl --target js     -o dist_js/ [--bounds-check] [--facts report.json]
xlc build kernel.xl --target c      -o dist_c/  [--bounds-check] [--line-directives] [--facts report.json]
```

Outputs:
- `--target c`: `<stem>.c`, `<stem>.h`, `<stem>_manifest.json` (`--line-directives` emits `#line` mappings back to `.xl`).
- `--target python`: `<stem>.c`, `<stem>.h`, `lib<stem>.so` (`.dylib`/`.dll`), zero-dep `<stem>.py` (`ctypes` wrapper accepting `list`, `array.array`, `memoryview`, `ctypes`, `numpy.ndarray`, inferring dynamic dimensions and allocating `None` outputs), `<stem>_manifest.json`.
- `--target js`: `<stem>.wasm.c`, 0-import `<stem>.wasm` (verified via opcode-level scanner), browser-safe `<stem>.mjs` ES module (`loadModule()` using dynamic `await import('node:fs/promises')` under Node and `fetch()` in browsers, snapshotting live `memory.buffer` views before `xl_wasm_reset()`, exposing `alloc`/`reset`/`view`, 2D nested/flat shape inference, read-only no-writeback, `BigInt` coercion, and typed `bool` returns), `<stem>.d.ts` TypeScript declarations, `<stem>_manifest.json`.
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
