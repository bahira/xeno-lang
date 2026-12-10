# Plan - finish the backlog

Objective: complete the remaining xeno-lang backlog (issues #1-#4, #6-#9,
#11, #12, #16, #17, the f64 SuperSpear variants, and the recommended codex
ports) as far as one session can honestly go, verifying everything.

## Milestones

| # | Milestone | Issue | Done when | Size |
|---|---|---|---|---|
| M1 | Bench: parameterized shapes + streaming kernels | #16 | the bench builds shapes from one table and has kernels beyond L3; short run 0 parity failures | S (quick win) |
| M2 | f64 SuperSpear variants | G-C50 | every SuperSpear primitive has an f64 form that compiles and passes parity | S (quick win) |
| M3 | Codex ports (Kulisch f32, radix via phi_32, Hamming-64, E8) | - | each ported kernel passes parity against its C reference | M |
| M4 | Structs and record types | #2 | struct decl, fields, literals, arrays of structs compile and are tested; LANGUAGE.md updated | M |
| M5 | Heap allocation and strings | #1 | alloc/free and string operations compile, are tested, and the runtime is documented | M |
| M6 | Modules: multiple .xl files | #4 | a program can import another .xl file; tested end to end | M |
| M7 | Docs site + v1.0 release notes | #12 | a static docs site builds from docs/ locally | S |
| M8 | Tensor ops: views/strides, data movement, compensated accumulation | #17 | each op exists in the runtime with a test | L |
| M9 | Tensor stdlib / autodiff / XENO / XPv4 libraries / GPU / generics | #3, #6-#9, #11 | - | XL |

## Ledger

Tracked here and mirrored on the GitHub issues (progress comments on each
issue when its milestone completes). Statuses: `todo`, `running`, `done`,
`blocked`.

| Milestone | Status | Notes |
|---|---|---|
| M1 | done | 84ce21b: reviewed (additions only, style matches); 69 kernels, 0 parity failures, linear scaling; final numbers re-verified in the closing run |
| M2 | done | SuperSpear primitives now have exact f64 forms (xl_*_d) selected by argument type; fast approximations stay f32-only; LANGUAGE.md updated |
| M3 | done | 4 kernels ported; Socratic review rejected the first Kulisch version (negatives silently dropped, then a 2^23 scale bug hidden by parity) -> fixed with a two-magnitude accumulator, exactness checked against a Neumaier double reference (max diff 0) and independently re-checked against a long double reference on 20 seeds + a cancellation case (0 mismatches) |
| M4 | done | bc85c51 + Socratic review (additions only, 7 new tests with a gcc end-to-end); merged as 547c59e, suite re-run in main |
| M5 | done | 6a065eb: alloc/free + str (xl_str slice) + 6 tests incl. a gcc end-to-end; 47 tests green; reviewed (malloc/free real, checker rejects double free / use after free in a block) |
| M6 | done | 49fe947: `import vec` resolves vec.xl next to the importer, diamond dedup, cycle/missing/duplicate errors, `module` in the manifest; 8 new tests incl. a two-file gcc end-to-end; 55 tests green |
| M7 | done | docs/site.py builds docs/_site (8 pages + dashboard); the v1.0 release tag itself remains |
| M8 | done | 6477e4f (worktree) merged: compensated accumulation (Neumaier/Kahan/fast-math-safe), data movement, strided views as stride helpers, all xl_rt_-prefixed; 2 new tests; documented what XL cannot express (no view type) |
| M9 | blocked | generics over shapes (#3), stdlib (#8), autodiff (#9), XENO (#6), XPv4 (#7), GPU (#11): multi-session features |
