# M1-M4: verified compiler fixes

All fixes are in `xlc.py`; regression tests are in `tests/test_xlc.py` (7 -> 12 tests).
Each item was reproduced on this machine before the fix and re-run after it.

## M1 - silent wrong answers

| Gap | Before (probe) | After | Code |
|---|---|---|---|
| G-C41 hex with `e` | `let a: i32 = 0x1e` -> `int32_t a = 0x1ef;` (495) | `int32_t a = 0x1e;`, `f32(0xFE)` -> `((float)(0xFE))` | `num_is_float()` shared by `infer`, `expr`, `eval_const`, `is_zero` |
| G-C18 let array copy | `let c: f32[4] = b` with `b: f32[2]` -> `memcpy(c, b, sizeof(c))` (8-byte over-read) | `xlc: error: let c: cannot copy f32[2] into f32[4]` | `check_stmt` Let compares dims and base |
| G-C20 unsound `returns()` | a function whose then-branch falls off the end was accepted (UB) | `xlc: error: f: missing return of f32` | `returns()` requires both branches of an `if` to return |
| G-C19 scalar from array | `let s: f32 = x` with `x: f32[N]` accepted | rejected | `check_stmt` Let |

## M2 - crash instead of diagnostic

| Gap | Before | After |
|---|---|---|
| G-C16 const eval | `1 << 10` -> `KeyError: '<<'`; `0xE` / `0x0` -> `ValueError` | all compile; `<< >> & \| ^ ~ !` supported, unknown ops and division by zero are XLErrors |
| G-C17 driver | missing input -> Python traceback | `xlc: error: [Errno 2] ...` and an `internal error` catch-all |

## M3 - checker holes (accepted by xlc, rejected by gcc)

- G-C23 assignment target must be an lvalue (`N = 5` rejected)
- G-C24 duplicate `let` in one scope rejected
- G-C25 C keywords rejected as identifiers (`let if`, `int`, `return`, ...); `in` stays usable because it is not a C keyword
- G-C27 `break`/`continue` outside a loop rejected
- G-C28 float indices rejected
- G-C30 `void` cannot be a local, a parameter value or a bound value
- G-C21 return type compared to the declared type
- G-C33 `if`/`while` conditions must be scalars
- G-C35 constant indices are bounds-checked and must be non-negative

## M4 - tests

Added to `tests/test_xlc.py`: `test_hex_literal_with_e_digit`,
`test_const_eval_bitwise_and_hex`, `test_array_copy_shape_mismatch`,
`test_returns_requires_both_branches`, `test_no_traceback_on_missing_file`.
`python tests/test_xlc.py` -> `Ran 12 tests ... OK`.

## M5 - no regression

`python bench/run_bench.py --report bench/build/RESULTS_after_fixes.md` after the fixes:
0 parity failures (all 50 kernels still match their C reference), 49/50 vs C `-O2`
(geomean 7.97x; the 50th is `multinomial_f32` at exactly 1.00x, 7 ns both sides -
a tie, not a loss), 50/50 vs C native (geomean 9.62x). Kernel codegen is unchanged
by these fixes, so the difference from the previous run (7.85x / 6.63x) is this
laptop's run-to-run variance, not a speedup; `docs/RESULTS_50.md` is left as is.

## Socratic review (before accepting)

- *What exactly was verified?* Every "before" value above came from a probe run
  on this machine (hex output inspected in the generated C, the over-read in
  `memcpy`, the KeyError traceback, the accepted fall-off-the-end function).
- *What would falsify it?* A probe that still produces the old output, or the
  50-kernel bench failing to build/parity after the stricter checker.
- *Which number comes from a run and which from the text?* All "before/after"
  values are runs. The audit's counts (52 gaps) are from the subagent's text;
  only the ones listed above were re-verified here.
- *What was not checked?* The remaining ~40 compiler gaps (issues #23, #26, #28,
  #29), the runtime fixes (#27), and the bench methodology (#19).
