# XL library API

Signatures extracted from the sources in `lib/` (`fn` lines, verbatim).
`@export` functions are part of the emitted C ABI (see the JSON manifest that
`xlc --manifest` writes); the others are internal helpers. Semantics are the
one-line summaries below the signature; read the source for the exact bounds.

## `lib/xeno.xl` - XENO codec (fixed shape `N = 32768`)

| Function | Semantics |
|---|---|
| `bf16_pack(out: u16[N], x: f32[N]) -> void` | f32 -> bf16, round-to-nearest-even, NaN quieted, sign kept |
| `bf16_rne(x: f32) -> u32` | the scalar core of the above: bf16 bits of one f32 |
| `bf16_unpack(out: f32[N], q: u16[N]) -> void` | bf16 -> f32 (`bits << 16`); 16 bits/weight, lossless for bf16 |
| `xeno_pack(enc: u8[ENC_N], x: f32[N]) -> void` | 9 bits/weight block format: per block of 8, one bf16 exponent + 1 byte/weight (`sign | 3-bit delta | 4-bit mantissa`) |
| `xeno_unpack(out: f32[N], enc: u8[ENC_N]) -> void` | inverse of `xeno_pack`; error bounded by one ulp of the block max |

`ENC_N = (N / 8) * 9 = 36864` bytes per block of 32768 weights. `xeno_pack`
is lossy; `bf16_*` is the exact path. Python binding: `lib/xenopy.py`
(`encode`, `decode`).

## `lib/xpv4.xl` - exact top-k retrieval (branch and bound)

| Function | Semantics |
|---|---|
| `m61_reduce(x: u64) -> u64` | reduce mod 2^61-1 |
| `m61_mul(a: u64, b: u64) -> u64` | multiply mod 2^61-1 |
| `m61_hash(x: u64) -> u64` | M61-based hash |
| `hamming64_sketch(out: u64[HW], in: f32[HN]) -> u32` | sign-bit Hamming sketch of 32768 f32 into 512 u64 words |
| `hamming_dist64(a: u64[HW], b: u64[HW]) -> u32` | Hamming distance between sketches |
| `xpv4_page_bounds(lo: f32[PAGES][D], hi: f32[PAGES][D], db: f32[ROWS][D]) -> void` | per-page `[L, U]` box of a flat row-major database |
| `xpv4_topk_prepared(idx: i32[K], score: f32[K], visited: i32[1], db: f32[ROWS][D], query: f32[D], lo: f32[PAGES][D], hi: f32[PAGES][D]) -> void` | exact top-k over precomputed page bounds (Hölder bound prunes pages; survivors reranked in f32) |
| `xpv4_topk_bb(idx: i32[K], score: f32[K], visited: i32[1], db: f32[ROWS][D], query: f32[D]) -> void` | same, computing the bounds first |
| `xpv4_reorder(db_out: f32[ROWS][D], order: i32[ROWS], db_in: f32[ROWS][D]) -> void` | apply a permutation to the database (locality reorder) |
| `xpv4_topk_bb_mapped(idx: i32[K], score: f32[K], visited: i32[1], db: f32[ROWS][D], query: f32[D], order: i32[ROWS]) -> void` | top-k in reordered space, indices mapped back through `order` |

Shapes are compile-time constants at the top of the file (`D`, `ROWS`,
`PAGES`, `K`); the Python binding `lib/xpv4py.py` substitutes them and caches
the compiled shared library on disk. Internal: `topk_insert` (descending
top-K, same ties as the C reference), `page_bounds` (per-page AABB) and
`page_ub` (the f64 Hölder upper bound).

## `lib/tensor.xl` - tensor ops

| Function | Semantics |
|---|---|
| `tensor_init(t: &Tensor, rows: usize, cols: usize) -> bool` | set the shape of a `Tensor` (fixed capacity `TCAP = 256` elements) |
| `tensor_add / tensor_mul (out, a, b) -> bool` | elementwise, shapes must match |
| `tensor_scale(out, a, s) -> bool` | multiply by a scalar |
| `tensor_relu(out, a) -> bool` | ReLU |
| `tensor_sum / tensor_max / tensor_mean(t) -> f32` | reductions |
| `tensor_matmul(out, a, b) -> bool` | 2-D matrix product, shape-checked |
| `tensor_softmax(out, a) -> bool` | row-wise softmax |

The shape-generic core (`fn tadd<S: usize>`, `tadd_row<M, N>`, `tmatmul<M, K, N>`, ...)
monomorphizes per shape; the `@export` wrappers at the bottom (`add8`, `sum32`,
`matmul` with `[3][5] = [3][4] x [4][5]`, ...) are the fixed-shape entry points.
Internal: `tensor_same(a, b)` is the shape-equality test every checked op uses.

## `lib/autodiff.xl` - reverse-mode AD

Tape of fixed capacity `ADCAP = 64` nodes. Ops: `OP_LEAF`, `OP_ADD`, `OP_MUL`,
`OP_MATMUL`, `OP_SUM`, `OP_RELU`, `OP_SOFTMAX`.

| Function | Semantics |
|---|---|
| `tape_init(t: &Tape) -> void` | reset the tape |
| `ad_leaf(t, x: &Tensor) -> usize` | push a leaf; returns its node id |
| `ad_add / ad_mul / ad_matmul (t, a, b) -> usize` | push a binary op node |
| `ad_sum / ad_relu / ad_softmax (t, a) -> usize` | push a unary op node |
| `ad_backward(t) -> void` | reverse sweep, accumulating gradients on the tape |
| `ad_value(t, i, out: &Tensor) -> bool` | copy the forward value of node `i` |
| `ad_grad(t, i, out: &Tensor) -> bool` | copy the gradient of node `i` |

A push that does not fit returns `ADNONE` (`4294967295`), never a valid index.
Internally `tape_push` appends a node and `ad_backward_node` propagates one
node's adjoint during the sweep; `ad_backward` walks the tape with it.

## `lib/spear.xl` - SuperSpear primitives (shape-generic)

| Function | Semantics |
|---|---|
| `spear_softmax<S: usize>(x: f32[S], out: f32[S]) -> void` | numerically stable softmax |
| `spear_logsumexp<S: usize>(x: f32[S]) -> f32` | log-sum-exp |
| `spear_pareto_exp<S: usize>(x: f32[S], out: f32[S]) -> void` | Pareto-tail exponential |

`lib/spear_bench.xl` wraps them at `W = 1024` / `N = 65536` for the benchmark.

## `lib/kan.xl` - 1D Kolmogorov-Arnold Network spline primitives

| Function | Semantics |
|---|---|
| `kan_lut256_f32(out: f32[256], x: f32[256], lut: f32[256], lo: f32, inv_step: f32) -> void` | 256-bin piecewise-linear LUT interpolation on `[lo, hi]` (`NaN`-guarded index) |
| `kan_cubic_horner_f32(out: f32[256], x: f32[256], c0..c3: f32[64], lo: f32, inv_step: f32) -> void` | piecewise-cubic Horner evaluation over 64 SoA segments |

## `lib/ternlog.xl` - bit-sliced ternary logic helpers (`M3`)

Constants `TERNLOG_AND3` (`0x80`), `TERNLOG_OR3` (`0xFE`), `TERNLOG_CSA_SUM` (`0x96`), `TERNLOG_CSA_CARRY` (`0xE8`), `TERNLOG_MUX` (`0xCA`), plus internal helpers `tl_csa_sum_u32`, `tl_csa_carry_u32`, `tl_mux_u32`, `csa_stage_words`, and `ternlog_net_step` over `ternlog_u32(a, b, c, imm8)` (runtime AVX-512 `vpternlogd` / CUDA `lop3.b32` / WGSL).

## `lib/nn.xl` & `lib/quant.xl` - AI & quantization stdlib (`v2.0.0+`)

Reusable stdlib modules shipped under `share/xl/lib/`:
- `lib/nn.xl`: `rmsnorm_f32`, `layernorm_f32`, `softmax_stable_f32`, `gelu_f32`, `swiglu_f32`, `rope_half_f32`, `matvec_f32`.
- `lib/quant.xl`: `f16_pack_f32` / `f16_unpack_f32` (IEEE binary16 incl. subnormals/zero/inf/NaN), `bf16_pack_f32` / `bf16_unpack_f32`, `int8_sym_quant_f32` / `int8_sym_dequant_f32`, `q4_pack_u8` / `q4_unpack_u8`.

## `libxl` - the versioned runtime library

`lib/xl.h` (whole API of `runtime/xl_runtime.h`, header-only) plus
`XL_VERSION_MAJOR/MINOR/PATCH`, `XL_VERSION`, `XL_VERSION_STRING "2.7.0"`,
`xl_version()` and `xl_version_string()`. Static archive: `python lib/build_libxl.py`
-> `lib/build/libxl.a`.

## `xlc_core.facts`, `xlc_core.propcheck`, `xlc_core.jit`

| Module | Public API | Role |
|---|---|---|
| `xlc_core.facts` | `canonical_sha256`, `sign_facts_receipt`, `verify_facts_receipt`, `build_facts_report` | Assembles and signs `xlc.facts.v1` JSON reports (`receipt_sha256`) compatible with `xeno-audit-cli --verify-receipt` |
| `xlc_core.propcheck` | `PROP_SCALAR_CTYPES`, `shrink_args`, `check_kernel_property`, `check_xl_properties` | Deterministic boundary + random property runner for `@prop` kernels with counterexample shrinking and signed `xlc.propcheck.v1` receipts |
| `xlc_core.jit` | `compile_and_load`, `jit` | Inline XL compilation to content-hashed `.so` + zero-dependency `ctypes` wrapper (module, `fn=...`, or `@xlc.jit` decorator mode; cache under `$TMPDIR/xl_jit_cache` or `cache_dir=...`) |

## Algebraic Jewels (`v2.0.0`, Parts 1 & 2 — C99, freestanding WASM32, CUDA)

Built-in primitives adapted clean-room from [`bahira/xeno-algebraic-jewels`](https://github.com/bahira/xeno-algebraic-jewels) (MIT):

| Builtin | Semantics | Targets |
|---|---|---|
| `add_m61 / sub_m61 / mul_m61(a, b) -> u64` | Arithmetic mod $2^{61}-1$ (portable 32-bit split multiply, zero `__multi3`) | C99, WASM32, CUDA |
| `freivalds_matmul_m61(C, A, B, m, k, n, seed) -> i32` | Exact $O(mk+kn+mn)$ matmul verifier over $\mathbb{F}_{2^{61}-1}$ | C99, WASM32 (lazy), CUDA (lazy) |
| `freivalds_matvec_m61(y, A, x, m, n, seed) -> i32` | Exact $O(mn)$ matvec verifier over $\mathbb{F}_{2^{61}-1}$ | C99, WASM32 (lazy), CUDA (lazy) |
| `freivalds_bf16_matvec_m61(W_bf16, x_bf16, y_m61, rows, cols, seed) -> i32` | Exact dyadic BF16 matvec verifier over $\mathbb{F}_{2^{61}-1}$ | C99, WASM32 (lazy), CUDA (lazy) |
| `freivalds_conv1d_m61(x, nx, w, nw, y, seed) -> i32` | Exact $O(n_x + n_w)$ valid 1D conv verifier over $\mathbb{F}_{2^{61}-1}$ | C99, WASM32 (lazy), CUDA (lazy) |
| `freivalds_dist2_m61(Q, K, D, nq, nk, dim, seed) -> i32` | Exact squared L2 matrix verifier over $\mathbb{F}_{2^{61}-1}$ | C99, WASM32 (lazy), CUDA (lazy) |
| `kulisch92_dot_f64(a, b, n) -> f64` | Exact 92×48-bit superaccumulator dot (0 ULP, 0 malloc) | C99, WASM32 (lazy), CUDA (lazy) |
| `kulisch32_dot_f32(a, b, n) -> f32` | Exact 16×48-bit superaccumulator dot (0 ULP, 0 malloc) | C99, WASM32 (lazy), CUDA (lazy) |
| `welford_mean_f32 / welford_var_f32(x, n) -> f64` | Exact zero-malloc Welford-Bucket mean / variance | C99, WASM32 (lazy), CUDA (lazy) |
| `valuation_rbf_ucut(tau) -> u32` / `valuation_rbf_keep_f32(x, u_cut) -> i32` | 0-mul IEEE-754 RBF prefilter (0 false negatives; `xl_log_d` in C99/WASM, `+2u` pad in WGSL) | C99, WASM32, CUDA, WGSL |
| `hist_logsumexp_u8(codes, n, lut256, beta) -> f64` | 256-bin histogram thermodynamic Log-Sum-Exp | C99, WASM32, CUDA (lazy) |
| `up_signsafe / down_signsafe(x, eta_rel, delta_abs) -> f64` | Sign-safe upper / lower rounding bounds (`f32` in WGSL) | C99, WASM32, CUDA, WGSL |
| `box_dot_ub / box_abs_lb(q, L, U, dim) -> f64` | Sound upper bound on $\langle q, x\rangle$ and lower bound on $|\langle q, x\rangle|$ over $[L, U]$ | C99, WASM32, CUDA |

## XENO-MIND runtime & receipt APIs (`2.7.0`)

| Surface | API / Schema | Status & notes |
|---|---|---|
| `xlc_core.verticals` | `plan_se3_receipt(...)`, `verify_receipt(...)` (`xl.mind.se3.receipt.v1`) | Live since `2.6.1`: canonical sorted-JSON SHA-256 (`receipt_sha256`), optional RFC 8032 Ed25519 signature, `_check_se3_consistency` (mirrors `xl.mind.vertical.receipt.v1` and `xl.mind.score.receipt.v1`) |
| `xlc_core.verticals` | `optimize_portfolio(..., max_per_sector=M)` | `2.7.0` supports `max_per_sector=1` and exact binary slack-bit cardinality encoding for `max_per_sector > 1` |
| `runtime/xl_tans11.h` | `xl_tans11_*_with_scratch(...)` | Live in `2.7.0`: zero-malloc caller-owned scratch variants for GPR-only `tANS-11` (`xl_tans11_compress` / `xl_tans11_decompress` remain ABI-compatible) |
| `xlc_core.mcp_mind` | `xl_mind_check_xl`, `xl-mind://lean-proofs`, `se3_motion_audit` | Live in `2.7.0`: 12th MCP tool, 4th resource, and 3rd prompt (see [`docs/MCP.md`](MCP.md)) |

## Caveats

- Extracted from the `fn` lines on 2026-12-14, re-audited against `lib/*.xl` on
  2026-12-15, and extended with v2.0.0 Algebraic Jewels, `xlc_core.{facts,propcheck,jit}`,
  `lib/kan.xl`, `lib/ternlog.xl`, `lib/nn.xl`, `lib/quant.xl` on 2026-12-28, and
  XENO-MIND `2.7.0` notes on 2027-01-02.
- `lib/xpv4.xl` and `lib/xeno.xl` have fixed compile-time shapes: changing
  `D`/`ROWS`/`K`/`N` means editing the constants (the Python bindings do it
  programmatically).
