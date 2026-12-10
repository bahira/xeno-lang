# Quest log - 2026-06-10/11 session

Every item below was reproduced on this machine before the fix and re-run
after it. `python tests/test_xlc.py` went from 7 to 32 tests, all green.

Re-verified on 2026-12-10 during triage: `python tests/test_xlc.py` is green
(33 tests), `bench/verify_codex.py` reports 25/25 checks, and a short bench run
reports 0 parity failures with spread and provenance columns. Every row marked
`yes` was commented with its evidence and closed on GitHub; #10 was left open
because the latest GitHub Actions run failed.

## Compiler quests

| Quest | What was closed | Evidence | Closed on GitHub |
|---|---|---|---|
| #22 | let array copy shape/base (8-byte over-read), scalar-from-array, unsound `returns()`, return type | `memcpy` over-read rejected; fall-off-the-end function rejected | yes |
| #23 | operator/operand types, scalar-only builtins, reserved names, void params, usize indices, call arg types | each case rejects with an XLError | yes |
| #24 | hex literals with `e`, promoted math suffix, f64 into f32-only primitives, `XL_EXPORT`, fill evaluated once, temp collisions | `0x1e` emits `0x1e`; `pow(f32, f64)` emits `pow` | yes |
| #25 | typed constants, duplicate constants, bool constants, forward references, cycle detection | `const A = B + 1` before `B`; `float t[5]` | yes |
| #26 | aliased arguments to `restrict` parameters | `g(x, x)` rejected, `g(x, y)` accepted | yes |
| #27 | 64-bit popcount, single-evaluation clamp, missing math builtins, `test_runtime.c` wired into the tests | runtime test runs and prints `runtime OK` | yes |
| #28 | newline after `return`, strict `for` (read-only var, integer bounds, hoisted end), unknown attributes | `_end` hoisted; `@exprot` rejected | yes |
| #29 | array literals, `extern fn` declarations | `{1.0f, ...}` initializer; `extern float sqrtf(float x);` links with gcc `-Werror` | yes |
| #5 | error spans: line:col, source line, caret | golden test asserts the exact stderr | yes |
| #10 | CI workflow + README badge | commands run locally; Actions itself is unverified | no - latest Actions run is red |
| #21 | verify_codex: real BF16 product, explicit inputs, exact-precision checks, negative control | `25/25 checks pass` | yes |

## Benchmark quests

| Quest | What was closed | Evidence | Closed on GitHub |
|---|---|---|---|
| #14 | per-element tolerance, whole-buffer checksum, trials clamp, in-place reset, spec tolerance | 0 parity failures at `DEFAULT_TOL = 1e-5` | yes |
| #19 | parity on the timed build, equal-flags C baseline | XL object at the timed flags, C reference at `-O2` | yes |
| #20 | variance reporting, provenance stamping | spread column + median, date/commit/compiler/machine in the report | yes |
| #15 | the end-to-end test now runs the compiled kernel and checks its numerics | dot product = 992 asserted at runtime | yes |

## Measured after the changes (short runs, 3 trials)

- Parity: 0 failures (per element, on the timed build).
- vs C `-O2`: 49-50/50, geomean 7.6-8.1x.
- vs C with the same flags: 30-42/50, geomean 2.2-2.3x (the honest comparison).
- Median run-to-run spread: 5-10%.

Near-ties and 0 ns baselines are noise at 3 trials; the full run is in
`docs/RESULTS_50.md`.

## Still open (not completable in one session)

#1-#4 (heap/strings, structs, generics, modules), #6-#9 (XENO codec, XPv4
engine, tensor stdlib, autodiff), #11 (GPU), #12 (v1.0 + docs site), #13, #16,
#17, #18 (bench coverage and tensor ops), #10 (CI is red on GitHub Actions),
and the f64 variants of the SuperSpear primitives (G-C50).
