# M13: the XENO codec as an XL library (issue #6)

Issue #6: the benchmark only had a hand-written BF16 packing kernel. Acceptance:
encode/decode written in XL over the existing primitives, round-trip parity
against the reference in `bench/cref.c`, and bits/weight reported from a real
test.

Delivered in new files only (`lib/xeno.xl`, `tests/test_xeno.py`); the runtime,
`xlc.py`, `tests/test_xlc.py` and `bench/` were not touched.

## Design

`lib/xeno.xl` holds two formats over `f32[32768]`, both built from
`bits_f32` / `from_bits_f32` and integer ops:

1. **bf16** - `bf16_pack(out: u16[N], x)` / `bf16_unpack(out: f32[N], q)`.
   Round-to-nearest-even with the exact NaN path of `f32_to_bf16` in
   `bench/cref.c` (quiet NaN, sign kept), unpack is `bits << 16`.
   **16 bits/weight.**

2. **XENO block format** - `xeno_pack(enc: u8[ENC_N], x)` /
   `xeno_unpack(out: f32[N], enc)`. Blocks of `B = 8` weights share one bf16
   exponent byte (the block maximum); each weight is one byte:
   `sign(1) | exponent delta(3) | mantissa(4)`.

   - `ENC_N = (N / B) * (B + 1) = 36864` bytes for 32768 weights.
   - **9 bits/weight.**
   - Decoding restores the shared exponent minus the delta (clamped at 0) and
     rounds the 4-bit mantissa at its midpoint.
   - A weight more than 7 octaves below the block max shares delta 7, so the
     absolute error stays below one ulp of the block max.
   - A block whose shared exponent is 0 decodes to signed zeros.

Why the block format is lossy: a bf16 block of 8 needs up to 128 bits to be
lossless, i.e. 16 bits/weight in the worst case. No exact block scheme below
that exists, so the shared-exponent format trades dynamic range for ratio and
the 16-bit bf16 format is the one that can claim exact parity.

## Measured result

`python tests\test_xeno.py` (driver prints ratios from the real buffer sizes,
`sizeof(q) * 8 / N` and `sizeof(enc) * 8 / N`):

```
bf16 bits/weight: 16.00
xeno bits/weight: 9.00
xeno worst rel error: 0.0312
xeno worst abs error: 0.125
```

The 3.12% worst relative error is the design bound `4/128` (half an ulp of the
4-bit mantissa), reached on gaussian data. 1 test, OK.

## What was verified

- `xl_bf16_pack` is bit-identical to `cref_bf16_pack_f32` over 32768 mixed
  values, including `+0`, `-0`, `±inf`, NaN, `1e-40`, `-1e-40` and
  `3.4028235e38` (`memcmp` of the whole `u16` buffer).
- `xl_bf16_unpack` is bit-identical to `cref_bf16_unpack_f32`, and the XL
  round trip is bit-identical to `cref_xeno_bf16_pack_unpack_f32`.
- The block codec round-trips through the byte stream with
  `|out - bf16(x)| <= blockmax/32` for every element, and relative error
  `<= 5%` for elements within 4 octaves of the block max.
- gcc `-Wall -Wextra -Werror` on the generated C and the driver.

## Not verified / limits

- No throughput measurement; the codec is scalar and not benchmarked.
- No test of the delta-7 clamp at its worst case (elements > 7 octaves below
  the block max): only the absolute bound covers them.
- `xeno_unpack` of an all-zero block returns `-0` for a negative-zero input
  (sign is kept, exponent 0).
- `python tests\test_xlc.py`: **57 tests, 2 failures**, both
  `test_runtime_header` / `test_runtime_fast_math` failing on
  `acc.pos[0] == (uint32_t)ref` at `tests/test_runtime.c:302` - an assertion
  added by the in-flight, uncommitted runtime edits in this worktree
  (`runtime/xl_runtime.h`, `tests/test_runtime.c`), outside this issue's
  scope. Every other test passes, and neither failure touches `lib/xeno.xl`.

## Risks

- The block format is a demo of the shared-exponent idea, not a competitive
  weight codec: 9 bits/weight with 4-bit mantissas loses ~3% relative
  precision and caps the block dynamic range at 7 octaves.
- Exact parity is only claimed for the bf16 format; the block format is
  checked with bounds, not bit equality.
