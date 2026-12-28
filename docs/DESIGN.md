# XL design and material integration

## 1. Thesis

AI code is a small set of shape-parametric array kernels repeated at scale.
XL makes the shape a compile-time fact and the kernel a language primitive:

1. **Static shapes.** `f32[256][128]` is checked at compile time; indexing is
   lowered to `base[i*128 + j]` with no bounds check in the hot loop.
2. **Flat, explicit memory.** Arrays are row-major, parameters are
   `T *restrict`, locals are fixed-size and zero-initialized. No hidden
   allocation in a kernel.
3. **AI vocabulary.** Activations, normalizations, attention, quantization,
   sampling and XENO/SuperSpear primitives have one canonical meaning, so the
   backend - not every user - decides how they are implemented.
4. **Backend freedom.** v2.0.0 lowers one XL AST through the modular
   `xlc_core/` pipeline to portable C99 (with AVX-512F/AVX2/NEON SIMD),
   freestanding 0-import WASM32 SIMD128, CUDA (with optional `--host` /
   `--cuda-graph` / `--auto-2pass`), and WGSL (`xlc_gpu.py`).

## 2. Compiler pipeline (`xlc.py` -> `xlc_core/`)

```
source .xl
  -> lexer            (xlc_core/lexer.py: tokens, comments, hex/float literals)
  -> recursive-descent parser (xlc_core/parser.py -> ast_nodes.py)
  -> shape & capability checker (xlc_core/checker.py: constants, dynamic dims,
                                 @pure/@no_alloc/@no_io/@certified/@prop)
  -> loop analyzer    (xlc_core/ir.py: shared dependency/parallelism analysis)
  -> backends         (codegen_c.py, wasm.py, xlc_gpu.py)
  -> module.c/.wasm/.cu/.wgsl + manifest.json + signed xlc.facts.v1 (--facts)
```

The manifest is the contract with the benchmark driver and `xlc build`
(`--target python|js|c`) wrappers: it lists every exported function with each
argument's base type, dimensions, flat length and array-ness, plus the return
type. The driver is generated from it, so the XL and host sides cannot drift
silently.

## 3. Numeric contract

- XL's benchmark build is fast-math (`-ffast-math`), matching what production
  inference kernels actually compile with. The C reference is strict scalar
  C. Parity is therefore verified numerically before timing, with a declared
  per-kernel tolerance (1e-5 to 1e-3 relative).
- Integer kernels are required to match bit-exactly.
- `exp`, `log`, `tanh`, ... are libm; XL does not silently swap in an
  approximation. Approximations (`xl_exp_fast`, `@spear_fast`) are opt-in
  runtime functions.

## 4. What was mined, and where it went

Four audits were produced in parallel and are kept verbatim in
`docs/materials/`.

| Source | What was extracted | Where it is used in XL |
|---|---|---|
| **37 papers** (`papers/`, `docs/research/`) | Histogram softmax, Sinkhorn-Knopp, Pareto exp, XPv4 dual bounds, exact BF16 dot, KV rank, thermodynamic monitor | `histogram_softmax_f32`, `sinkhorn_4x4_f32`, `pareto_exp_f32`, `xpv4_topk_f32` benchmark kernels; `xl_exp_fast`; `xl_v04_bucket_xpv4.h` |
| **SuperSpear** (`../superspear`, `SPEAR-FAST-SLOTS.md`) | Discovered fast formulas, dual precise/fast operating points, parity-audit method, MISRA/C/WASM codegen | Runtime primitives (`mish`, `swiglu`, `normcdf`, `huber`, `smoothstep`, `smootherstep`, `lorentz`); `--from-superspear` lowering |
| **XENO-2765** (`core/`, `benchmarks/`, `xenocc/`) | Kernel corpus, XENO-CC lowering/codegen pattern, BF16 lane format, ledger-driven codegen | `xeno_bf16_pack_unpack_f32`, `int8_*`, `softmax_*`, `layernorm_*` benchmark kernels; compiler design (manifest, shape specialization); runtime naming |
| **bahira repos** (`../xeno-repos`, `../bahira`) | 155 remote repos enumerated (69 cloned), grouped by capability | `bahira/xeno-algebraic-jewels` (M61 Freivalds, Kulisch92/32, Welford-Bucket, Valuation RBF, Hist-LSE), `kernel-forge` Bernstein certs, `xeno-audit-cli` receipts |

The audits list exact file paths, what was actually read, and what was
skipped. Nothing in this repo's source was modified to build XL.

## 5. Benchmark protocol

- 79 kernels (77 archived in `docs/RESULTS_50.md` + `online_evict_step` +
  `decode_hist_softmax_f64`) across elementwise, normalization, softmax,
  reduction, GEMV/GEMM, attention, quantization, sampling, loss, optimizer,
  tensor plumbing, and XENO/XPv4/SuperSpear kernels.
- Fixed sizes fit in L2 (64 KB - 768 KB working sets), deterministic
  `splitmix64` inputs, all outputs compared against the C reference.
- Median of N timed runs after warmups, with per-call batching so the timer
  resolution is negligible.
- Three builds from one generated driver: C `-O2` (primary baseline),
  C native (control), XL (`-O3 -mavx2 -mfma -ffast-math -fopenmp-simd`).

## 6. Version status (v2.0.0)

- **Shipped (v0.2–v1.8)**: XPv4 retrieval & XENO BF16 codec (`lib/xpv4.xl`,
  `lib/xeno.xl`, `lib/ternlog.xl`, `lib/kan.xl`), shape generics,
  AVX-512/AVX2/NEON SIMD backend, reverse-mode autodiff (`lib/autodiff.xl`),
  modules, `@packed`, `@warp_reduce`, `@kulisch`, `@persistent`, CUDA & WGSL
  backends.
- **Shipped (v2.0.0 + PR #60)**: modular `xlc_core/`, dynamic parameter shapes
  (`f32[n]`, `f32[m][n]`), `xlc build` (`python`/`js`/`c`), `xlc run|check|info|cert`,
  `xlc.jit`, Algebraic Jewels (Parts 1 & 2), Ed25519 `@certified` Bernstein
  proofs, `--facts` signed `xlc.facts.v1` receipts, `@no_alloc`/`@no_io`
  capabilities, `@prop` property-based shrinking (`--check-props`, `xlc test`),
  `lib/nn.xl` & `lib/quant.xl` stdlib additions, and `xl_lsp` + `editors/vscode/`.
