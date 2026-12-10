# XL benchmark / tooling / library audit

Scope: `bench/run_bench.py`, `bench/kernels.xl`, `bench/cref.c`, `bench/verify_codex.py`,
`docs/RESULTS_50.md`, `tests/test_xlc.py`, `tests/test_runtime.c`, `runtime/xl_runtime.h`,
`xlc.py`, `docs/{DESIGN,LANGUAGE,PLAN,CODEX_AUDIT,FASTSLOT_PASS}.md`,
`docs/materials/FUNCTIONS_50.md`. Repo `C:\Users\Yuri\Documents\xeno-lang`, git `7c292ef`.

No tracked file was modified. This report is the only file written.

Method: every claim below is backed by a file path + line number + fragment, or by a
computation I did from the source. Where I could not verify something (timings are
machine-specific; I did not re-run the bench) it is marked UNVERIFIED.

Verdicts use the house format: a claim is TRUE / FALSE / UNVERIFIABLE against the code.

---

## Part A - `bench/run_bench.py` methodology

### G-B1 - Parity is verified on a DIFFERENT binary than the one that is timed
- Evidence: `bench/run_bench.py:369`
  `run(common + ["-O2", "-DVERIFY", str(driver), str(xl_c), str(cref), "-o", ... "verify.exe"])`
  versus `bench/run_bench.py:373-375`
  `xl_flags = ["-O3", "-mavx2", "-mfma", "-ffast-math", "-fopenmp-simd"]` and the timed
  `bench_xl.exe` built with `xl_flags`.
- Impact: the parity PASS and the `max abs/max rel err` columns in `docs/RESULTS_50.md`
  describe the XL kernels compiled at `-O2` **without** `-ffast-math` and **without**
  `-mavx2`. The timed binary is compiled with all of them. The exact numerical changes
  `-ffast-math` introduces (reassociation, reciprocal, vectorized reductions) and the
  AVX2/FMA code paths are therefore never checked for correctness. A kernel can pass
  parity at `-O2` yet be wrong (or differ far more) in the measured build.
- Size: **small** - build `verify.exe` with `xl_flags` too (or run parity twice, once per
  build).

### G-B2 - The primary baseline is compiled with strictly weaker flags than XL
- Evidence: `bench/run_bench.py:365` `common = ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror"]`;
  `:376-377` C base = `common + ["-O2", "-DUSE_C", ...]`; `:373` XL = `-O3 -mavx2 -mfma -ffast-math`.
  On baseline x86-64, `-O2` without `-march` cannot emit AVX2/FMA at all.
- Impact: the headline "50/50 faster than C -O2, geomean 7.85x" (`docs/RESULTS_50.md:62`)
  conflates language/codegen quality with compiler-flag advantage (-O3 vs -O2, AVX2+FMA vs
  SSE2, fast-math vs strict). The two biggest outliers are exactly fast-math artifacts:
  `int8_pack_f32` 84.99x vs base but 7.11x vs native (`docs/RESULTS_50.md:36`) and
  `adamw_step_f32` 68.20x vs base but 3.99x vs native (`docs/RESULTS_50.md:48`). The
  reciprocal/vectorized division and `sqrt` that fast-math enables account for the gap.
- Size: **small** - add a 4th build of `cref.c` at exactly `xl_flags` and report that as the
  fair primary comparison.

### G-B3 - The "native" control deliberately has its vectorizer disabled; the label is misleading
- Evidence: `bench/run_bench.py:381-383` adds `-fno-tree-vectorize -fno-tree-slp-vectorize`
  to the native build. Compare `docs/PLAN.md:43` which documents native as
  `gcc -O3 -march=native -ffast-math` (the "strongest C control") with no such disable.
- Impact: "beats C native 48/50" (`docs/RESULTS_50.md:63`) means "beats scalar,
  non-vectorized C compiled with fast-math". For compute kernels the win is entirely the
  vectorization the control forbids: `gemm_f32` 25.30x, `gemm_bias_relu_f32` 25.59x,
  `qk_dot_f32` 18.32x vs native (`docs/RESULTS_50.md:28-31`). Calling this "native C"
  overstates the result. `docs/RESULTS_50.md:68` does caveat it, but the summary line does not.
- Size: **small** - rename to `c_scalar_fast`, and add a true auto-vectorized `-O3 -march=native`
  build for honesty.

### G-B4 - In-place kernels are timed on mutated / degenerate state
- Evidence: `bench/run_bench.py:270-287`. Arrays are re-initialized once per rep (`:271-272`)
  but the inner timed loop calls the kernel `_reps` times on the same buffers (`:274-279`)
  with no reset. In-place kernels therefore evolve: `sgd_step_f32` subtracts `lr*grad`
  every call (`kernels.xl:620-622`), `adamw_step_f32` updates `m`, `v`, `param`
  (`kernels.xl:625-638`), `axpy_f32` accumulates into `y`, `rope_f32` rotates `q,k` each call.
- Impact: after warmup the timed data is huge/`inf`/`NaN` (and denormals may appear), whose
  execution cost differs from the clean input. The parity check (`:206-217`) runs the kernel
  exactly once on clean data, so it never validates the state that is actually timed.
- Size: **medium** - reset inputs inside the timed loop, or time out-of-place variants, or
  special-case in-place kernels with a per-call restore.

### G-B5 - Only element 0 of each output is checksummed (contradicts the spec doc)
- Evidence: `bench/run_bench.py:281-285` emits `g_sink ^= (uint64_t){a['name']}[0];` and
  `g_sink ^= (uint64_t)_r;`. `docs/materials/FUNCTIONS_50.md:146` states "every output byte
  is checksummed after timing so dead-code elimination is impossible".
- Impact: the anti-DCE guarantee is weaker than documented. Today XL and C live in separate
  TUs from the driver, so cross-TU dead-store elimination cannot happen and the practical
  risk is low; but with LTO or if kernels become `static inline`, stores to elements `1..n-1`
  are dead and could be removed. It also means a kernel that writes only `[0]` is not caught.
- Size: **small** - reduce over the whole buffer into `g_sink`.

### G-B6 - No variance / confidence interval; "min across rounds" is optimistic selection
- Evidence: `bench/run_bench.py:396-409` keeps `best[n] = min(...)` across `--rounds` process
  runs; `:288` returns the median of `trials`; the report (`:477-478`) prints point values only.
- Impact: with no stddev/IQR, a laptop's run-to-run noise cannot be separated from a real
  difference. `argmax_f32` 0.95x and `top_k_f32` 0.94x vs native (`docs/RESULTS_50.md:41-42`)
  and the 1.49-1.55x vs base are within typical noise, yet the 1.05 "near tie" cutoff
  (`run_bench.py:455`) is arbitrary and only applied to the base column. Taking the min of 3
  medians can only bias results faster and hides the spread.
- Size: **small** - report mean/stddev (or IQR) per kernel and interleave A/B runs.

### G-B7 - Single fixed input distribution; several kernels are degenerate
- Evidence: `bench/run_bench.py:58-70` (`init_call`), `:44` `POSITIVE = {"p","prob","probs","scale","mass"}`,
  `:102-107` `init_i32` uses `r % 64` for mode 0.
- Consequences:
  - `multinomial_f32`: `p` is filled with `[0.1,1.9)` (unnormalized), so `c` crosses `u in [0,1)`
    after ~1 element. The measured `6.3 ns` (`docs/RESULTS_50.md:44`) is an early-exit, not a
    32K categorical scan.
  - `kv_gather_f32`: `idx` values are `i % 64`, touching rows 0..63 of a 256-row KV cache.
  - `embedding_gather_f32`: `tokens` are `i % 64`, touching 64 of 1024 table rows (16 KB of
    256 KB) - it inflates the 5.32x (`docs/RESULTS_50.md:51`).
  - `cross_entropy_f32`: `target` only selects columns 0..63 of 128.
  - Scalar parameters are constant: `eps=0.5, wd=0.5, beta1=beta2=0.5, mass=0.5, t=5`
    (`:65-70`) - `eps=0.5` dominates `sqrt(v)` in AdamW and is not a realistic setting.
- Impact: several reported numbers measure a different (easier) workload than the kernel name
  implies.
- Size: **small-medium** - per-kernel input policies (normalized probabilities, full index
  ranges, realistic hyper-parameters).

### G-B8 - Inputs never exercise special values; some branches are unreachable
- Evidence: `bench/run_bench.py:80-93` - `init_f32` is `[-1,1)` or `[0.1,1.9)`; no `NaN`,
  `Inf`, `-0.0`, denormals, or all-zero blocks.
- Impact: the `s == 0.0` branch in `int8_pack_f32` (`kernels.xl:473-474`) can never fire
  (a full 128-element block of exact zeros has probability ~0 under a uniform fill). Parity
  cannot catch special-value bugs (NaN propagation, division by zero, denormal slowdown).
- Size: **small** - add a special-value verify pass per kernel.

### G-B9 - Parity tolerances are looser than the documented contract
- Evidence: `bench/run_bench.py:37-43` `TOL = {...}` with only 9 entries and `DEFAULT_TOL = 1e-4`.
  `docs/materials/FUNCTIONS_50.md:154-158` specifies 1e-5 for elementwise #1-8, 1e-12 for
  `kv_gather/kv_evict/embedding`, 1e-4 for reductions/norms/GEMV/losses, 1e-3 for attention.
- Impact: `relu/gelu/sigmoid/tanh/silu/axpy/residual/gelu_backward` are checked at 1e-4 instead
  of 1e-5, and the data-movement kernels at 1e-4 instead of 1e-12 - a regression 10x-100x
  larger than allowed can still PASS.
- Size: **small** - derive `TOL` from the spec table.

### G-B10 - The pass condition ORs two maxima and damps the relative error
- Evidence: `bench/run_bench.py:224-228` computes `_max_abs` and `_max_rel` independently,
  with `_r = _d / (fabs(out) + 1e-6)`; `:242-243` passes on
  `(_max_rel <= tol || _max_abs <= 1e-5) && _mismatch == 0`.
- Impact: for near-zero outputs the `+1e-6` denominator hides relative error; any kernel whose
  worst absolute error is <= 1e-5 passes regardless of relative error; and since the two maxima
  can come from different elements, the combined test is not a per-element guarantee.
- Size: **small** - require per-element `min(abs<=atol, rel<=rtol)` instead of maxima.

### G-B11 - `_times[64]` is a fixed size; CLI arguments are not validated
- Evidence: `bench/run_bench.py:256` `double _times[64];`, `:270` `for (... _rep < trials + 5 ...)`,
  `:286` `_times[_rep - 5] = ...`, `:294` `trials = atoi(argv[1])`, `:159` even-n median reads
  `v[n/2-1]`.
- Impact: `--trials 65` writes out of bounds on the stack; `--trials 0` makes `median` read
  `v[-1]`; `--rounds 0` silently produces all-`None` rows. No guard anywhere.
- Size: **small** - size the array from `trials` (or `if (trials > 64) trials = 64;`) and clamp.

### G-B12 - Repetition count comes from one cold call
- Evidence: `bench/run_bench.py:267-269` `_reps = 200000.0 / (_c1 - _c0)` from a single first
  call (includes page-fault cost), capped at 65536.
- Impact: minor timing noise; for sub-3 ns kernels the cap fixes the batch length anyway.
- Size: **small**.

### G-B13 - Result documents disagree and carry no provenance
- Evidence: `docs/RESULTS_50.md:62-63` (7.85x, 48/50 native) vs `docs/FASTSLOT_PASS.md:36-37`
  (7.23x, 50/50 native) vs `docs/CODEX_AUDIT.md:68-71` (7.85x, "argmax 1.05x, top_k 1.06x" -
  the reciprocals of the 0.95/0.94 in `docs/RESULTS_50.md:41-42`). `docs/PLAN.md:49` says
  "median of 5 trials" while the harness default is 15 (`run_bench.py:335`).
- Impact: a reader cannot tell which run each summary describes; there is no git hash, command
  line, or raw JSON reference inside the markdown beyond a prose pointer.
- Size: **small** - stamp each report with git hash, flags, date and the exact command.

---

## Part B - Missing kernels / tested behaviours

### G-B14 - Every working set fits in L2, so nothing measures real memory behaviour
- Evidence: `docs/DESIGN.md:66-67` "Fixed sizes fit in L2 (64 KB - 768 KB working sets)";
  `docs/materials/FUNCTIONS_50.md:7-10`. Largest buffer is `32768` f32 = 128 KB
  (`docs/CODEX_AUDIT.md:49-52`).
- Impact: the "memory" tier measures L2 bandwidth, not the DRAM traffic that dominates real
  inference. Speedups on a 512 KB L2 (this CPU) are optimistic for production shapes.
- Size: **large** - add streaming kernels with working sets well beyond L3.

### G-B15 - Missing kernel families for a real AI workload
- Evidence: `bench/kernels.xl` contains no convolution/pooling, no batched or strided GEMM,
  no GQA/MQA (only `HDIM=64, HEADS=4`, KV has 2 heads), no fused attention+KV-cache, no
  dropout, no embedding backward, no flash-attention backward, no RoPE variants/backward,
  no int4/fp8 dequant-GEMM, no fused residual+norm, no top-k with k>8, no beam search.
- Impact: the suite is a good "atoms" set but does not cover the shapes a transformer
  actually runs; regressions in those would be invisible.
- Size: **large**.

### G-B16 - One fixed shape per kernel: the shape-specialization thesis is untested
- Evidence: `bench/kernels.xl:4-10` are compile-time constants; each kernel has exactly one
  instantiation. `docs/DESIGN.md:8-9` sells "shape is a compile-time fact".
- Impact: nothing shows that changing a shape re-specializes correctly, or that rank-3/4
  indexing is right beyond `groupnorm`/`attention`. Also no scaling curve (time vs N).
- Size: **medium**.

### G-B17 - No test actually executes a compiled XL kernel and checks its numerics
- Evidence: `tests/test_xlc.py:31,45,57,69,79` are `assertIn(...)` on generated C text;
  `test_end_to_end_gcc` (`:107-111`) compiles with gcc but never runs the object.
  `tests/test_runtime.c` is never built or run by anything (grep finds no reference outside
  itself); `tests/mini`, `tests/smoke.xl`, `tests/spear.xl` have no runner.
- Impact: the only execution test of XL semantics is the bench parity, which has G-B1. A codegen
  bug that still emits the expected substring would pass.
- Size: **medium** - run the compiled kernel in `test_end_to_end_gcc` and compare to a Python
  reference; wire `test_runtime.c` into a test target.

---

## Part C - What a real AI library needs vs what exists

### G-B19 - No tensor type / views / strides / broadcast / dynamic shapes
- Evidence: `xlc.py:4` "no heap/structs/strings"; `Type` is only `base + dims`
  (`xlc.py:134-152`); arrays are flat row-major parameters.
- Impact: a library cannot express slicing, broadcasting, reshape-without-copy, or a dynamic
  batch; every op must be a bespoke static kernel.
- Size: **large**.

### G-B20 - No automatic differentiation
- Evidence: only three hand-written backward kernels exist:
  `gelu_backward_f32` (`kernels.xl:137`), `softmax_backward_f32` (`:258`),
  `layernorm_backward_f32` (`:656`). `docs/DESIGN.md:77` lists autodiff as v0.3.
- Impact: no training beyond these three ops; no compositional gradient.
- Size: **large**.

### G-B21 - The XENO codec is absent (only format primitives)
- Evidence: the format pieces that exist are `bf16_rne` (`kernels.xl:15`),
  `bf16_pack/unpack` (`:493-500`), `int8_pack/dequant` (`:464-490`) and the round-trip
  `xeno_bf16_pack_unpack_f32` (`:737`). There is no entropy coder (rANS), no bit-plane split,
  no Top-15 4-bit-exponent format, no decode path. `README.md:62-64` admits this.
- Impact: nothing encodes or decodes a XENO tensor; "codec" claims are aspirational.
- Promotable now: `bf16_rne`, int8 block quant, `exp_fast`/`tanh_fast` (in `xl_runtime.h`).
- Size: **large**.

### G-B22 - The XPv4 retrieval engine is a single top-k kernel
- Evidence: `xpv4_topk_f32` (`kernels.xl:748-758`) is dot-product + `top8_insert`. No index
  build, no Super-Page hierarchy, no pruning, no dual bounds, no memory layout - all of which
  `verify_codex.py:18-26` treats as real numbers of the design.
- Impact: the benchmark's "XPv4" is one GEMV+selection; the retrieval engine the codex
  describes does not exist in code.
- Size: **large**.

### G-B23 - No reusable library artifact
- Evidence: the same 50 kernels are re-declared in `cref.c`, `kernels.xl` and the generated
  driver (`bench/build/driver.c:10-109`); the runtime is a header of inlines
  (`runtime/xl_runtime.h`). There is no `libxl.a`/`.so`, no kernel header, no versioning, no
  package/module system (`README.md:60-61`).
- Impact: nothing can depend on XL; every consumer re-implements or re-declares.
- Size: **medium**.

### G-B24 - Numerics are thin: naive two-pass variance, no exact/compensated accumulation
- Evidence: `reduce_var_f32` (`kernels.xl:290-300`) is a naive two-pass sum; there is no
  Welford or Kahan. `docs/DESIGN.md:78` promises Kulisch/Welford later. There are no fp8/int4
  or bf16 as first-class types (bf16 is only a bit trick).
- Impact: large-magnitude data loses precision (the codex's own `-8 011 776` FP32 example is
  exactly this failure mode, `docs/CODEX_AUDIT.md:34-36`).
- Size: **medium**.

### G-B25 - Missing basic tensor stdlib ops
- Evidence: only `transpose_f32` (`kernels.xl:643`) and `embedding_gather_f32` (`:689`) exist
  as data-movement ops; no reshape/pad/concat/slice-copy/broadcast/ND-gather/scatter.
- Impact: cannot assemble real layers without writing each one by hand.
- Size: **medium**.

---

## Part D - CI

### G-B26 - No CI at all
- Evidence: no `.github` directory (verified by `Get-ChildItem -Force`); the only tests run
  manually (`README.md:17-21`).
- Impact: nothing guards the 7 unit tests, the codex verifier, or parity on push.
- Size: **small**.

### G-B27 - The harness is not portable to a Linux CI runner as written
- Evidence: `bench/run_bench.py:366` `link = ["-Wl,--stack,16777216"]` - a PE/MinGW linker
  option that ELF `ld` rejects. `:144-147` the non-Windows branch declares
  `static double g_freq;` and never uses it; with `-Wall -Wextra -Werror` (`:365`) that is an
  unused-variable error.
- Impact: an `ubuntu-latest` workflow cannot run `run_bench.py` without edits.
- Size: **small** - make `link` Windows-only and drop/guard `g_freq` on POSIX.

### G-B28 - What a minimal GitHub Actions workflow should run
- Size: **small**. A single `ubuntu-latest` job (gcc is preinstalled) with:
  1. `python tests/test_xlc.py` - the 7 compiler tests (one needs gcc).
  2. `gcc -std=c11 -Wall -Wextra -Werror -I runtime tests/test_runtime.c -lm -o rt && ./rt`
     - the runtime self-check that nobody runs today.
  3. `python bench/verify_codex.py` - deterministic, no hardware.
  4. A **verify-only** bench mode (add `--verify-only` to `run_bench.py`): compile
     `kernels.xl`, build the parity driver and fail on any mismatch. Run it with both the
     `-O2` flags and the `xl_flags` (see G-B1).
  5. A manifest <-> `cref.c` name-consistency check (the driver currently relies on the
     linker to catch a missing reference).
  Optionally a `windows-latest` job via `msys2/setup-msys2` because the project targets MinGW,
  and upload `docs/RESULTS_50.md` / `results.json` as artifacts.

---

## Part E - `bench/verify_codex.py`

### G-B29 - A check that computes nothing (tautology)
- Evidence: `verify_codex.py:75`
  `check("smallest BF16 subnormal * 2^134", ">= 1 integer", f"2^{134-133} = 2", 134-133 == 1)`.
  The only computation is `134-133 == 1`; the bf16 subnormal `2^-133` and the product are
  never formed.
- Impact: reported PASS without verifying the claim; `docs/CODEX_AUDIT.md:6` ("24/24 verified")
  overstates.
- Size: **small** - compute `float.fromhex('0x1p-133') * 2**134` and assert it is an integer.

### G-B30 - Lattice checks rest on hardcoded constants
- Evidence: `verify_codex.py:34-37` `G_leech = 0.065771` with the comment "known value", then
  only checks `(0.065771 - 1/12)/(1/12) = -21.07%`. `:42-43`
  `n_e8 = (8*7//2)*4 + 128` is constructed to equal 240.
- Impact: verifies arithmetic consistency with an assumed constant, not the mathematical claim;
  a wrong constant would still pass if the claimed percentage were derived from it.
- Size: **small** - derive the values (e.g. count minimal vectors by enumeration) or cite the
  source and state clearly that the constant is an input.

### G-B31 - Inconsistent operands and mislabeled hierarchy checks
- Evidence: `verify_codex.py:19` uses `4096*320` (= 1.25 MiB) for the Super-Page, but `:20`
  uses `2**20` (1 MiB) for "keys per chunk"; `:21` labels `65536//4096` as "chunks per
  Super-Page" although it is 4 KiB pages per 64 KiB chunk.
- Impact: the checks don't describe one coherent hierarchy; they pass by construction and
  cannot catch a wrong layout.
- Size: **small**.

### G-B32 - Range checks and loose tolerances instead of equality
- Evidence: `verify_codex.py:24` `3.7e5 < rem < 3.8e5`; `:29-30` tolerances 0.3 / 0.4 on
  ratios (440.6 claimed, 440.43 computed passes); `:76` `4.3e-19 +/- 1e-20`; `:84` `12.01 +/- 0.01`;
  `:94` `210.3 +/- 1.0`.
- Impact: values wrong by several percent can PASS, which is weaker than "verified".
- Size: **small** - tighten tolerances or report the delta.

### G-B33 - No negative controls and not wired into any runner
- Evidence: the script has no mutation test (nothing shows a wrong constant would FAIL); it is
  invoked by nothing (`README.md:42` only mentions it).
- Impact: a silent regression in the checks themselves is undetectable.
- Size: **small** - add a self-test that flips one operand and expects FAIL, and run it in CI
  (G-B28).

---

## Summary of verdicts
- G-B1, G-B2, G-B3, G-B4, G-B5, G-B7, G-B8, G-B9, G-B10, G-B11, G-B13, G-B26, G-B27,
  G-B29, G-B30, G-B31, G-B32: **TRUE** (confirmed directly in the source lines cited).
- G-B6, G-B12: **TRUE** but low severity.
- G-B14..G-B25, G-B28: gaps (absence confirmed); their impact estimates are judgement, not
  measurement.
- The absolute timings in `docs/RESULTS_50.md`: **UNVERIFIABLE** here (machine-specific; not
  re-run in this audit).

## Top 5 gaps ranked by impact / effort
1. **G-B1** - parity checks a different binary than the timed one (high impact, small fix).
2. **G-B2** - primary baseline uses weaker flags than XL (high impact, small fix).
3. **G-B3** - "native" control has its vectorizer disabled (high impact, small fix).
4. **G-B7** - degenerate inputs make `multinomial`, `embedding_gather`, `kv_gather` measure
   an easier workload than their names imply (high impact, small-medium fix).
5. **G-B26 / G-B27 / G-B28** - no CI, and the harness is not Linux-portable (medium impact,
   small fix; one workflow file plus two one-line portability changes).

Runners-up: **G-B4** (in-place kernels timed on degenerate state) and **G-B9** (tolerances
looser than the documented contract).
