# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 2.8.x | yes |
| 2.6.x | no |
| 2.5.x | no |
| 2.4.x and older | no |

Security fixes are developed against the latest 2.8.x release (`2.8.0`, matching
`xlc --version`). Users should upgrade before reporting issues against older
releases.

## Trust boundary

XL is a compiler, not a sandbox:

- `xlc.py` reads `.xl` sources and emits C99, freestanding WASM32, CUDA, or WGSL
  (with C++17 `.hpp` support planned for v2.7). It does not execute user code
  during compilation.
- Emitted C is compiled with `gcc`/`clang` and, in `xlc run`, `xlc test`,
  `xlc bench`, and `xlc.jit`, executed as native processes with the user's
  privileges. Generated code can read and write any memory the native process
  can access; do not compile and run untrusted XL without an OS-level sandbox.
- The compiler opens the input file, imported modules (resolved relative to the
  importing file, any `-I` / `--include-dir` directories, and the bundled XL
  stdlib `lib/`), optional `--cert-json` / key paths, and the output paths you
  pass. It makes no network access.
- `lib/xpv4py.py`, `lib/xenopy.py`, and `xlc_core/jit.py` compile XL to a shared
  library and load it through `ctypes`; the same native trust boundary applies.

### `xl-mind-mcp` (stdio MCP `2025-06-18` server)

- `xl-mind-mcp` (`xlc_core/mcp_mind.py`) is a zero-dependency stdio JSON-RPC 2.0
  server supporting NDJSON and `Content-Length` framing with a 64 MiB frame-size
  guard (`_MAX_CONTENT_LENGTH`). Diagnostics go strictly to `stderr`; `stdout`
  carries JSON-RPC responses only. It makes no network requests.
- Tool handlers compile and load C99 runtime headers (`share/xl/runtime/*.h`)
  with the host C compiler into `<tempdir>/xl_mind_cache` and execute them in
  process via `ctypes` with the caller's privileges. Treat MCP tool access as
  local code execution equivalent to running `xl-mind`.
- Optional `sign_seed_hex` inputs (64 hex chars / 32 bytes) are decoded in
  memory for signing receipts and are not logged to `stdout`. Never pass or
  commit hard-coded demo seeds (such as `"01" * 32`) in production; inject
  CSPRNG seeds from a KMS or secret store at runtime.

### Freestanding WASM32 binaries

- WASM targets (`xlc --target wasm`, `xlc build --target js`, and shipped
  `docs/assets/*.wasm`) compile with `-ffreestanding -nostdlib` and pass
  `verify_wasm_zero_imports()`, an opcode-level bytecode scanner enforcing
  `imports == 0` (no WASI, filesystem, network, or host imports).
- Zero-import verification guarantees the module cannot call external host
  imports; it does not prove that untrusted WASM logic is free of bugs,
  infinite loops, or linear-memory exhaustion inside the WebAssembly runtime.
- `xl_mind_pot_verify` performs live WASM execution (`mode="live_node"`) only
  when `node` is on `PATH`; otherwise it performs static bytecode inspection
  only (`mode="static_only"`, `tamper_detected=null`).
- Shipped browser demos (`docs/*.html`) and `xl_unified.wasm` make zero
  external CDN or network requests.

### Ed25519 receipt and certificate verification

- `xlc cert`, `xlc_core/certs.py`, `xlc_core/ed25519.py`, and
  `xlc_core/verticals.py` implement pure-stdlib RFC 8032 Ed25519 signing and
  verification (mirrored in pure JS in `docs/xeno_receipt_verifier.html`).
- Bernstein certificates (`kernelforge.bernstein_cert/1.0`) sign
  `b"xl-cert-v1:" + bytes.fromhex(ed25519_pubkey) + bytes.fromhex(sha256)`.
- Decision, score, and SE(3) receipts (`xl.mind.vertical.receipt.v1`,
  `xl.mind.score.receipt.v1`, `xl.mind.se3.receipt.v1`) commit to canonical
  sorted JSON via SHA-256 (`decision_sha256` or `receipt_sha256`) and
  optionally attach an Ed25519 signature over the digest bytes.
- A valid signature proves digest integrity and possession of the signing key
  only. Always verify against a trusted, pinned public key
  (`--pubkey`/`--require-signature` or `--cert-pubkey`/`--require-cert-sig`);
  never trust an unpinned `public_key_hex` embedded inside an untrusted receipt.
- `xlc_core/ed25519.py` is a pure-Python reference implementation intended for
  portability and auditability; it is not hardened for constant-time
  side-channel resistance during signing on hostile shared hosts.

## Reporting a vulnerability

Use the GitHub "Report a vulnerability" flow on
https://github.com/bahira/xeno-lang/security/advisories (private advisory).
Please include the XL source (or MCP request/receipt), the exact command, the
compiler version (`xlc --version`), and the platform. A crash of the compiler on
malformed input (the Python process raising an unhandled traceback instead of an
`XLError`), a bypass of `verify_wasm_zero_imports()`, or a forgery/acceptance
bug in receipt or certificate verification is in scope; a crash of a generated
C program caused by the XL program's own logic is not.
