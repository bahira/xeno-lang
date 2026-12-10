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

- **`kulisch_sum_f32` - exact signed f32 accumulation.** Positive and negative
  magnitudes are kept separately as 352-bit integers in units of the smallest
  subnormal `2^-149` (`u32[11]` in XL, `uint32_t[11]` in C); at the end the
  smaller is subtracted from the larger and the larger's sign is kept. Every
  finite f32 contributes exactly (normal and subnormal, either sign), so the
  result is the exact sum, rounded once to f32 (nearest, ties to even), and is
  independent of the input order. `+-inf` and `NaN` are outside the contract and
  are ignored: a fixed-point accumulator cannot represent them, and the
  special-value pass does not run for this kernel.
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
  wins vs C -O2: 70/73  geomean 6.01x
  wins vs C equal flags: 41/73  geomean 1.93x
  wins vs C++: 45/73  geomean 1.95x
  wins vs asm subset: 2/3  geomean 1.07x
  wins vs native: 0/0  geomean 0.00x
  parity failures: 0
  special-value parity failures: 0 (over 49 kernels)
  median run-to-run spread: 21%
  ```

  The four new kernels (ns, XL vs C `-O2`, from the earlier, less noisy run;
  the Kulisch number is from the corrected run):

  | Kernel | XL ns | C `-O2` ns | speedup |
  |---|---:|---:|---:|
  | `kulisch_sum_f32` | 439600 | 632100 | 1.44x |
  | `radix_sort_f32` | 474900 | 749500 | 1.58x |
  | `hamming64_sketch_f32` | 5718 | 63750 | 11.15x |
  | `e8_quantize_f32` | 67.4 | 872.1 | 12.94x |

- `python -m pytest tests/test_xlc.py`: 34 passed (the compiler is unchanged,
  this only re-checks it).
- One bug was found and fixed during the port: the sort first round-tripped the
  key through `from_bits_f32` between passes, which is wrong because `phi32` is
  not an involution on a bit pattern reinterpreted as a float. It now sorts
  `u32` keys and converts to floats once at the end, like the C reference.

### Correction: the Kulisch accumulator is now exact for every finite f32

The first version of `kulisch_sum_f32` (commit `6a2f5c2`) silently dropped
negative inputs. Since the benchmark feeds values in `[-1, 1)`, negatives are
present, and the C reference dropped them the same way, so parity passed while
the result was not the exact sum: the "exact accumulation" claim was false for
the measured workload. Investigating it exposed a second bug: the LSB of the
accumulator was placed at `exponent + 149` instead of `exponent + 126`, so the
returned value was `2^23` times the true sum (also shared by both sides, also
invisible to parity).

The fix keeps a positive and a negative 352-bit magnitude and subtracts at the
end (same algorithm in XL and C), and the final rounding is nearest-even. A
scratch check (`kulisch_check.c`, kept outside the repo) compares both kernels
against a Neumaier-compensated double sum, which is exact to far below one f32
ulp for these magnitudes, and requires the f32-rounded reference to match both
kernels bit for bit:

| Input (N = 32768) | XL | C ref | f32(double ref) | verdict |
|---|---|---|---|---|
| uniform [-1, 1) | -1.680325470e+02 | -1.680325470e+02 | -1.680325470e+02 | EXACT |
| same, shuffled | -1.680325470e+02 | -1.680325470e+02 | -1.680325470e+02 | EXACT |
| cancellation at 1e7 | 1.000000100e+07 | 1.000000100e+07 | 1.000000100e+07 | EXACT |
| subnormal / zero mix | 9.999665841e-42 | 9.999665841e-42 | 9.999665841e-42 | EXACT |
| uniform [-1, 0) | -1.633465820e+04 | -1.633465820e+04 | -1.633465820e+04 | EXACT |

All five cases are bit-identical across the two kernels and the rounded
reference, and the shuffled case matches the ordered one (order independence).
The double reference itself differs from the f32 result in its last digits
because it is not rounded; the comparison is made on the f32 rounding.

## Not verified / caveats

- Timing is a short run (3 trials, 2 rounds) on this machine; the per-kernel
  numbers move with the run-to-run spread (the report shows 21% median in the
  corrected run, 2% earlier), and the Kulisch kernel shows 51%. Only parity is
  the pass/fail claim.
- `kulisch_sum_f32` handles every finite f32 exactly, including subnormals and
  both signs. It ignores `+-inf` and `NaN` (they are outside the contract; see
  the kernel comment). Sums of mixed huge magnitudes that overflow f32 return
  `+-inf`, which is the correctly rounded result of the exact sum.
- The special-value pass does not run for the four new kernels (ordinary float
  inputs only): the Kulisch accumulator excludes inf/NaN by contract, the sort
  handles any float, and E8 rounds any finite coordinate.
- `hamming64_sketch_f32` only uses the sign bit, so NaN payloads and `-0` are
  classified by sign like any other value; that matches the C reference but is
  a sketch, not a full Hamming code.
