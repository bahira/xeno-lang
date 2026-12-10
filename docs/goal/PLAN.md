# Plan - finish the remaining backlog (second goal session)

Objective: finish what is left open after the first goal session - issues #3,
#6, #7, #8, #9, #11, #12, #17 and the two new ones #30, #31 - as far as one
session can honestly go.

## Milestones

| # | Milestone | Issue | Done when | Size |
|---|---|---|---|---|
| M10 | phi32/phi16 bijections + bucket-factored dot in the runtime | #31 | exhaustive 16-bit parity in test_runtime.c, wired into verify_codex.py | S (quick win) |
| M11 | Explicit SIMD codegen + @align(64) SoA | #30 | int8_pack >= 2.0x vs equal-flags C, 0 parity regressions | L |
| M12 | Generics over shapes | #3 | `fn f<S: usize>` monomorphizes and is tested | L |
| M13 | XENO codec as an XL library | #6 | lib/xeno.xl round-trips against the C reference | M |
| M14 | XPv4 retrieval engine as an XL library | #7 | lib/xpv4.xl top-k matches the C reference | M |
| M15 | Tensor stdlib / autodiff | #8, #9 | lib/tensor.xl (+ autodiff if feasible) tested | L |
| M16 | v1.0 release notes | #12 | release notes in docs/ and the site rebuilt | S |
| - | GPU codegen | #11 | blocked: no GPU toolchain on this machine | XL |

## Ledger

| Milestone | Status | Notes |
|---|---|---|
| M10 | done | 090e911 + reviewed; merged, 57 tests OK (strict and fast-math), verify_codex 31/31; #31 closed (the plan had #30/#31 swapped, corrected) |
| M11 | partial | 9284d54 merged (conflict in generate() resolved by hand) after the Socratic review: SIMD codegen + @align, 69 loops vectorized, 0 parity failures; int8_pack 2.0x target NOT met (0.76x, noisy), NEON never compiled. #30 stays open |
| M12 | done | cf9575a + reviewed; merged, CI runs tests/test_generics.py (15 tests); #3 closed |
| M13 | running | subagent, main tree (new lib/xeno.xl + tests/test_xeno.py only) |
| M14 | done | c4cf78f (worktree): top-k branch-and-bound (parity bitwise vs cref, 84% pages pruned), Hamming sketch, M61 hash; parity test passes |
| M15 | done | 84d3856 + reviewed; merged, tests/test_tensor.py OK (bit-exact vs naive C refs); #8 closed |
| M16 | done | docs/RELEASE_v0.1.md + docs site page (3edfd46); the v1.0 git tag itself awaits approval |
| M17 | done | 4f8369d + reviewed; reverse-mode AD over lib/tensor.xl, gradcheck worst 2.2e-5 < 1e-4; #9 closed |
| M18 | done | 4775ebc + reviewed; libxl.a + versioned lib/xl.h, pad/concat/ND gather-scatter with numpy parity, 59 tests OK; #17 closed. Its "-Werror on autodiff C" claim is stale: both flag sets compile clean now (re-checked) |
