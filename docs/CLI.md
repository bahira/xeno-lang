# XL CLI Reference (`v2.0.0`)

`xlc` ships both the single-command legacy interface and structured v2.0 subcommands (`build`, `run`, `check`, `cert`, `info`), plus `xlc-gpu` and `xl-lsp`.

## Environment & toolchain check

```bash
xlc info
```

Prints JSON with detected `version`, `runtime_dir`, `lib_dir`, `simd_flags`, `default_cflags`, `clang`, `gcc`, `wasm_ld`, `wasm_toolchain`, `nvcc`, and `node`.

## Multi-error type checking

```bash
xlc check module.xl [-I dir ...] [--cert-json cert.json ...] [--cert-pubkey hex_or_path] [--require-cert-sig]
```

Runs `Checker.check_all()` and reports **all** type, purity, alias, dynamic-shape, and use-after-free diagnostics in one pass. Imports resolve in order:
1. Importing file's directory
2. Each `-I` / `--include-dir` directory
3. Bundled XL stdlib directory (`xlc.find_lib_dir()`)

## One-command builds (`xlc build`)

```bash
xlc build kernel.xl --target python -o dist_py/ [--bounds-check] [--line-directives] [--cc clang|gcc] [--cflags "..."]
xlc build kernel.xl --target js     -o dist_js/ [--bounds-check]
xlc build kernel.xl --target c      -o dist_c/  [--bounds-check] [--line-directives]
```

Outputs:
- `--target c`: `<stem>.c`, `<stem>.h`, `<stem>_manifest.json` (`--line-directives` emits `#line` mappings back to `.xl`).
- `--target python`: `<stem>.c`, `<stem>.h`, `lib<stem>.so` (`.dylib`/`.dll`), zero-dep `<stem>.py` (`ctypes` wrapper accepting `list`, `array.array`, `memoryview`, `ctypes`, `numpy.ndarray`, inferring dynamic dimensions and allocating `None` outputs), `<stem>_manifest.json`.
- `--target js`: `<stem>.wasm.c`, 0-import `<stem>.wasm` (verified via opcode-level scanner), browser-safe `<stem>.mjs` ES module (`loadModule()` using dynamic `await import('node:fs/promises')` under Node and `fetch()` in browsers), `<stem>.d.ts` TypeScript declarations, `<stem>_manifest.json`.
- Unwrapped `@export` functions (e.g., by-value `struct` or `view1d`/`view2d` params) are reported in JSON `skipped_exports` and trigger a concise warning on `stderr` (keeping `stdout` pure JSON).

## Compile & run (`xlc run`)

```bash
xlc run module.xl [--fn entry] [--bounds-check] [-- arg1 arg2 ...]
```

Compiles to a temporary native executable in `/tmp` (deleted automatically) and invokes `xl_<entry>(...)`.

## Inline Python JIT (`xlc.jit`)

```python
import xlc
mod = xlc.jit(xl_source)                   # SHA-256 cached .so + ctypes module
f = xlc.jit(xl_source, fn="saxpy")         # bind one exported function directly

@xlc.jit
def sq(x):
    """@export fn sq(x: f32) -> f32 { return x * x }"""
```

## Cryptographic certificate tooling (`xlc cert`)

Pure-stdlib RFC 8032 Ed25519 signing and verification over `b"xl-cert-v1:" + bytes.fromhex(sha256)`:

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
```

Note: `--target wasm -o out.wasm` supports multi-file `import` modules and enforces `imports == 0` with real WASM bytecode opcode verification.

## GPU compiler (`xlc-gpu`)

```bash
xlc-gpu input.xl --target wgsl|cuda -o out.wgsl|out.cu
        [--host] [--cuda-graph]
        [--reduce2pass sum|prod|max|min]
        [--auto-2pass]
        [--skip-non-void]
        [--cert-json cert.json ...] [--cert-pubkey hex_or_path] [--require-cert-sig]
        [--manifest manifest.json]
```

`--auto-2pass` automatically emits `<fn>_pass1` and `<fn>_pass2` cross-workgroup reductions for exported 1D `f32` reduction kernels. `--skip-non-void` emits non-`void` `@export` functions as `__device__` helpers in CUDA and omits them from WGSL compute roots (allowing full compilation of mixed modules such as `bench/kernels.xl`).

## Language server (`xl-lsp`) & VS Code extension

Speaks JSON-RPC over stdio with multi-error diagnostics, stdlib `lib/` import resolution, hover, definition, document symbols, and `@` / `.` completion (including `struct`, generic `view1d`/`view2d`, and typed `view1d_*`/`view2d_*` fields). Scaffold VS Code extension: `editors/vscode/`.
