# GOAL: next steps - fix the verified compiler bugs

Objective: after the two audits (52 compiler gaps, 33 bench gaps) the next step is to
stop documenting and start fixing. This goal takes the verified, high-severity
compiler bugs and closes them with a regression test each, without touching the
benchmark methodology work (tracked separately in issues #13-#21).

## Milestones

| # | Milestone | Done criterion | Size |
|---|---|---|---|
| M1 | Silent-wrong-answer bugs | `0x1e` compiles to 30, not 495; `let c: f32[4] = b` with `b: f32[2]` is rejected; a function that can fall off the end is rejected | quick win |
| M2 | Crash instead of diagnostic | `1 << 10`, `const N = 0xE`, `let t: f32[N] = 0x0`, and a missing input file all give `xlc: error: ...`, never a Python traceback | quick win |
| M3 | Checker holes with a gcc diagnostic | `let if`, `let v: void`, duplicate `let`, `a[1.5]`, `4 = 5`, `let s: f32 = array`, a wrong return type | medium |
| M4 | Regression tests | tests/test_xlc.py has a positive test per M1 fix and a negative test per M2/M3 fix; the suite is green | quick win |
| M5 | No regression | `python tests/test_xlc.py` green, `bench` builds and parity passes, results unchanged | verification |

Quick wins first: M1, M2, M4.

## Not in this goal
- The bench methodology gaps (G-B1/B2/B3, flagged in #19): separate.
- Large subsystems (heap, structs, generics, modules): issues #1-#4.
- Runtime fixes (G-C47..G-C50, #27) and `restrict` (#26): separate issues.

## Ledger
(milestones are mirrored as issues #22-#25 and ticked off below)

- [x] M1 silent-wrong-answer bugs (G-C41, G-C18, G-C20, G-C19) - see FIXES.md
- [x] M2 crash instead of diagnostic (G-C16, G-C17)
- [x] M3 checker holes (G-C21, G-C23, G-C24, G-C25, G-C27, G-C28, G-C30, G-C33, G-C35)
- [x] M4 regression tests (12 tests OK)
- [x] M5 no regression (0 parity failures; 49/50 vs C `-O2` with one exact tie; 50/50 vs native)

