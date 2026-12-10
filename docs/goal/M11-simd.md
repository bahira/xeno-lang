# M11 - Explicit SIMD codegen & `@align(64)` SoA structs

Issue: "Explicit SIMD codegen (AVX2/NEON) & @align(64) SoA layout in xlc.py".

Status: implemented and verified on this machine; the numeric target for
`int8_pack_f32` was **not** met (see Measurements).

## What was implemented

### `@align(n)` on structs (xlc.py: parser, checker, codegen)

`@align(64)` before a `struct` declaration emits
`__attribute__((aligned(64)))` on every field, so a struct of arrays is a flat
SoA block with each plane starting on its own cache line. The typedef inherits
the alignment, so a plain local (`let p: T`) is aligned too - no heap
allocation. The value is checked: exactly one argument, a positive power of
two; `@align` on a function is an error.

Verified by `tests/test_simd_codegen.py`: the generated C reports
`alignof(Block) == 64`, the address of a stack local is 64-aligned, and each
field plane is 64-aligned.

### Guarded SIMD loops (xlc.py `Codegen`)

A `for i in 0..end` loop is vectorized when its whole body is one recognized
pattern:

| pattern | XL shape | vector form |
|---|---|---|
| reduction | `acc += f(i)` | vector accumulator + horizontal fold |
| running max | `if f(i) > m { m = f(i) }` | `max(v, m)` (NaN order preserved) |
| map store | `out[... + i] = f(i)` | vector store |
| accumulate | `out[... + i] += f(i)` | vector load-add-store |
| narrowing | `q[... + i] = i8(v)` | int32 lanes packed to bytes |

where `f` is built from element loads at `... + i` (also `base + i` and
`a[i, j]` with `i` as the last subscript), scalars, `+ - * /`, numeric casts,
`fabs`, `round`, `clamp`. `let` bindings become vector temporaries so a later
store cannot change a value that the scalar code read earlier.

The emitted C is guarded and keeps the original loop as the scalar tail:

```c
#if defined(__AVX2__)      /* 8 f32 lanes */
#elif defined(__ARM_NEON)  /* 4 lanes (AArch64) */
#else                     /* the original scalar loop */
#endif
```

Map loops are unrolled 4x (four vectors per iteration) to give the back end
independent work; reductions stay 1x with one accumulator.

`round` is emulated exactly as C `roundf` (half away from zero):
`trunc(v + copysign(0.5, v))` for AVX2, which is exact for every value the
clamp can keep. The AVX2 `i8` store truncates like a C cast (mask to 8 bits,
sign-extend, then `_mm_packs_*`), not with the saturating pack.

In the benchmark module 39 of 73 kernels contain a SIMD loop, 69 loops total:
rope, axpy, residual_add, layernorm, rmsnorm, groupnorm, softmax_backward,
reduce_sum/max/mean/var, dot, gemv, gemm, gemm_bias_relu, qk_dot, attention,
flash_attention, kv_gather, kv_evict, int8_pack, top_k, top_p, mse,
layernorm_backward, embedding_gather, sinkhorn_4x4, xpv4_topk,
histogram_softmax, conv2d, batched_gemm, gqa_attention, fused_attn_kv_cache,
int4_dequant_gemm, embedding_backward, fused_residual_rmsnorm, top_k16,
stream_add, e8_quantize.

## What did not vectorize, and why

- Loops whose body is more than one pattern (a max scan followed by an
  `exp` loop, a softmax, a radix pass with gathers/scatters, attention's
  inner loop): the recognizer only takes a whole body that is one reduction
  or one set of stores.
- A body that mixes a store with a running reduction (`cnt[b] = sum; sum += c0`)
  is rejected: the store would see one value for the whole vector instead of
  the per-lane running value.
- `max`/`min` builtin calls: the hardware max returns the second operand on a
  NaN while the C ternary used by the builtin has its own rule, so they are
  left scalar (the `if x > m` max pattern is still vectorized).
- Ternary expressions, integer `/ %`, `i8`/`i16` loads, calls to user
  functions, string operations, `while` loops, and any index that is not
  affine with the loop variable in the last position.
- The `6x16` register-blocked micro-kernel with 12 YMM accumulators is **not**
  implemented. The generic vectorizer already covers the GEMM inner loop, and
  `gemm_f32` measures ~20-30x vs equal-flags C (the C reference is far slower
  than the tiled XL code), so a micro-kernel would not move the acceptance
  metric; it was left out rather than shipped unverified.
- The NEON branch is emitted but was **not compiled or run** here (x86 Windows
  host, no ARM toolchain). It uses AArch64 intrinsics (`vdivq_f32`,
  `vcvtq_*`), so an ARMv7 target would not accept it.
- The vector loop is not a gather: `x[idx[s] * stride + i]` is fine (the
  non-affine part is loop invariant), but a store through a computed index
  (`tmp[cnt[b]] = e`) is not vectorized.

## Measurements

Machine: Windows 11, gcc 15.2 (MinGW), AVX2 (Skylake-class). The host was
heavily loaded by other builds, so run-to-run spread was 20-30% - all numbers
below are mins over repeated runs.

Acceptance run (`python bench/run_bench.py --trials 3 --rounds 2 --no-native`):

- parity failures: **0** (73 kernels)
- special-value parity failures (0, -0, inf, -inf, nan, denormals): **0**
  over 49 kernels
- wins vs C equal flags: 69/73, geomean 3.27x
- `int8_pack_f32`: XL 44300 ns vs equal-flags C 33820 ns -> **0.76x**

`int8_pack_f32` across runs: 0.41x, 0.60x, 0.72x, 0.76x, 1.21x - i.e. at or
below parity, never 2.0x. The 2.0x acceptance target is **not met**.

Controlled comparison of the generated code before/after this change (both
compiled with the benchmark flags, alternating runs, min per kernel):

- geomean 0.994 - 1.022 over 73 kernels (neutral overall)
- wins: top_k 1.5-1.7x, batched_gemm 1.5x, transpose 1.6x, reductions
  (reduce_sum/max/var, dot, gemv) 1.1-1.16x, fused_residual_rmsnorm 1.3x
- losses: int8_pack ~0.65x, kv_gather ~0.6x, top_k16 ~0.7x

Why `int8_pack` does not reach 2x: the equal-flags C is already fully
auto-vectorized by gcc (the max scan, the `roundf`, the clamp and the int8
store all become AVX2), and the kernel is a short streaming loop, so the
explicit intrinsics mainly match it. The measured XL time is dominated by the
quantize loop; its 8-byte narrowing store and single-vector iterations are
slightly worse than gcc's 4x-unrolled 32-byte store sequence. Reaching 2x
would need a hand-tuned kernel (wider packing, multiple reduction
accumulators, fused max+quantize passes), not a generic pattern.

## Tests

- `python tests/test_xlc.py`: 57 tests, OK.
- `python tests/test_simd_codegen.py`: 7 tests, OK - `@align` layout and
  errors, guarded code shape, AVX2 vs scalar parity for pack/dot/rmax
  (including inf/nan/-0/denormal inputs), and the no-AVX2 fallback build.
