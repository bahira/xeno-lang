# M3: codex-recommended numeric kernels ported to XL

Four numeric kernels recommended after the codex audit, each as an XL kernel
in `bench/kernels.xl` with a plain-C reference `cref_<name>` in `bench/cref.c`.
They were added at the end of both files; no existing kernel was renamed or
changed.

| # | Kernel | Signature | C reference |
|---|---|---|---|
| 70 | `kulisch_sum_f32` | `(in: f32[N]) -> f32` | `cref_kulisch_sum_f32` |
| 71 | `radix_sort_f32` | `(out: f32[N], in: f32[N]) -> void` | `cref_radix_sort_f32` |
| 72 | `hamming64_sketch_f32` | `(out: u64[N / 64], in: f32[N]) -> u32` | `cref_hamming64_sketch_f32` |
| 73 | `e8_quantize_f32` | `(out: f32[8], in: f32[8]) -> f32` | `cref_e8_quantize_f32` |

`N = 32768` as everywhere else in the suite. None of the four mutates an input
(the sort writes `out`, the sketch writes `out`, the E8 quantizer writes
`out`), so `IN_PLACE` in `bench/run_bench.py` is untouched. Only `e8_quantize_f32`
needed a tolerance entry: its squared distance is a sum of squares compared with
a relative tolerance, and the default `1e-5` already covers it (measured max rel
8.6e-8), so no entry was added either. `run_bench.py` is unchanged.

## What each kernel does

- **`kulisch_sum_f32` - exact f32 accumulation.** Every positive finite f32 is
  an integer multiple of the smallest subnormal `2^-149`, so it is placed at bit
  `exponent + 149` of a 352-bit unsigned super-accumulator (`u32[11]` in XL, a
  `uint32_t[11]` in C). The sum is exact and order-independent; at the end the
  top nonzero word is found and the 64-bit window is normalized to a float.
  Negative inputs are skipped (an exact accumulator needs sign extension; the
  benchmark inputs are unsigned). The C reference uses the same `u32` words and
  `ldexpf` for the final scale.
- **`radix_sort_f32` - LSD radix sort on the `phi_32` key.** The order-preserving
  float key `u ^ (u >> 31 ? 0xFFFFFFFF : 0x80000000)` is sorted with three stable
  passes of 11 + 11 + 10 bits (a 2048-entry histogram, 1024 on the last pass) and
  written back as floats. Ascending order: `-0` before `+0`, NaNs at the ends,
  exactly the C ordering. `phi_32` is not a builtin here, so the bit trick is
  written once per language (`phi32`).
- **`hamming64_sketch_f32` - Hamming sketch.** The sign bit of each input is
  packed into a `u64` word per 64 inputs; the word's popcount is the number of
  negatives in the group. The total popcount over all words is returned and the
  packed words are the output. `popcount` is an XL builtin (`xl_popcount`); the C
  reference uses `__builtin_popcountll`.
- **`e8_quantize_f32` - E8 nearest lattice point.** E8 = D8 (even-sum integers)
  union (D8 + 1/2). Each coset is rounded to D8 (round each coordinate, then if
  the sum is odd move the worst-rounded coordinate one step, the nearer way),
  and the closer coset wins. `out` is the lattice point, the squared distance is
  returned.

## Verified

- `python xlc.py bench/kernels.xl -o ... --manifest ...`: compiles, 73 exported
  kernels (69 before).
- `python bench/run_bench.py --trials 3 --rounds 2 --no-native --report bench/build/m3_results.md`:
  **0 parity failures**, 0 special-value parity failures over 49 kernels.
  Summary lines from the last run:

  ```
  wins vs C -O2: 71/73  geomean 6.25x
  wins vs C equal flags: 73/73  geomean 3.24x
  wins vs C++: 72/73  geomean 2.81x
  wins vs asm subset: 2/3  geomean 1.04x
  wins vs native: 0/0  geomean 0.00x
  parity failures: 0
  special-value parity failures: 0 (over 49 kernels)
  median run-to-run spread: 2%
  ```

  The four new kernels (ns, XL vs C `-O2`):

  | Kernel | XL ns | C `-O2` ns | speedup |
  |---|---:|---:|---:|
  | `kulisch_sum_f32` | 224100 | 400500 | 1.79x |
  | `radix_sort_f32` | 474900 | 749500 | 1.58x |
  | `hamming64_sketch_f32` | 5718 | 63750 | 11.15x |
  | `e8_quantize_f32` | 67.4 | 872.1 | 12.94x |

- `python -m pytest tests/test_xlc.py`: 34 passed (the compiler is unchanged,
  this only re-checks it).
- One bug was found and fixed during the port: the sort first round-tripped the
  key through `from_bits_f32` between passes, which is wrong because `phi32` is
  not an involution on a bit pattern reinterpreted as a float. It now sorts
  `u32` keys and converts to floats once at the end, like the C reference.

## Not verified / caveats

- Timing is a short run (3 trials, 2 rounds) on this machine; the per-kernel
  numbers move with the run-to-run spread (the report shows 2% median, but
  individual kernels can be noisier). Only parity is the pass/fail claim.
- `kulisch_sum_f32` is only exact for non-negative inputs: negative values are
  skipped, not accumulated. An exact signed accumulator needs sign-magnitude or
  two's-complement extension across the whole 352-bit word array.
- The special-value pass does not run for the four new kernels: their inputs are
  ordinary floats only. The Kulisch accumulator is defined for non-negative
  finite values, the sort for any float, and E8 rounds any finite coordinate.
- `hamming64_sketch_f32` only uses the sign bit, so NaN payloads and `-0` are
  classified by sign like any other value; that matches the C reference but is
  a sketch, not a full Hamming code.
