# M14: XPv4 retrieval engine as an XL library (issue #7)

New files only:

| File | Contents |
|---|---|
| `lib/xpv4.xl` | XL library: exact top-k with branch-and-bound page pruning, Hamming sketch + distance, M61 hashing |
| `tests/test_xpv4.py` | Compiles the library, links a C driver against `bench/cref.c` (included as-is) and asserts parity |
| `docs/goal/M14-xpv4.md` | This file |

Nothing else was touched: `runtime/xl_runtime.h`, `xlc.py`, `tests/test_xlc.py` and
`bench/` are unchanged. The library uses no generics (fixed static shapes,
arrays, loops, no structs).

## API

Shapes: `D = 64`, `ROWS = 1024`, `PAGES = 16`, `PPR = 64`, `K = 8`,
`HN = 32768`, `HW = 512`.

| XL export | Signature | Reference |
|---|---|---|
| `xpv4_topk_bb` | `(idx: i32[K], score: f32[K], visited: i32[1], db: f32[ROWS][D], query: f32[D]) -> void` | `cref_xpv4_topk_f32` |
| `hamming64_sketch` | `(out: u64[HW], in: f32[HN]) -> u32` | `cref_hamming64_sketch_f32` |
| `hamming_dist64` | `(a: u64[HW], b: u64[HW]) -> u32` | driver `__builtin_popcountll` |
| `m61_reduce` | `(x: u64) -> u64` | `x % (2^61-1)` |
| `m61_mul` | `(a: u64, b: u64) -> u64` | `(__int128)a * b % (2^61-1)` |
| `m61_hash` | `(x: u64) -> u64` | `(__int128)x * C % (2^61-1)` |

## What each piece does

- **Top-k with branch-and-bound.** Each page gets a per-dimension AABB
  (`min`/`max` over its 64 rows). For a query the page upper bound is the
  real-arithmetic maximum `sum_d max(q[d]*lo[d], q[d]*hi[d])` plus a **proven**
  bound on the `f32` dot rounding error (see below), all in `f64`. Pages are
  visited in decreasing upper-bound order; the scan stops as soon as the best
  remaining bound is below the current k-th score. The insertion list is the
  same descending top-8 insert as `bench/kernels.xl`, with the same tie rule as
  `cref.c` (a later equal value never displaces an earlier one). `visited[0]`
  reports how many pages were scanned. Rows inside a page are scanned in
  ascending row order, so the index tie-break matches the flat reference scan.

  **The bound.** For a dot of `n` terms in `f32`, `|fl(x) - x| <= gamma_n *
  sum|x_i|` with `gamma_n = n*u/(1 - n*u)`, `u = 2^-24` (Higham, Thm 3.1; valid
  for any summation order, and FMA only reduces the error). `sum|x_i|` is
  bounded from the same AABB data: `S = sum_d |q_d| * max(|lo_d|, |hi_d|)`.
  The `f64` accumulation of the bound itself contributes `gamma_n` at
  `u = 2^-53`; both terms are added, so `page_ub` can never under-cut a score
  the `f32` kernel could produce. A page is pruned only when
  `page_ub < score[K-1]` strictly.
- **Hamming sketch.** Sign bit of each input packed into one `u64` per 64
  inputs (`bits_f32(x) >> 31`), popcount per word, total returned.
  `hamming_dist64` is `popcount(a ^ b)` summed per word.
- **M61 hash.** `p = 2^61 - 1` is prime and `2^61 == 1 (mod p)`, so a 64-bit
  word folds by `(x & p) + (x >> 61)` (one more fold, then `p -> 0`).
  Multiplication is shift-and-add over the 61 bits of the reduced operand:
  XL has no 128-bit type, and every intermediate stays below `2^62`, so no
  partial product overflows. The multiplier is `0x9E3779B97F4A7C15 mod p =
  2177342782468422681`.

## Verified

Windows (`python tests\test_xpv4.py`) and Linux (WSL, same command) both print:

```
topk: 50 queries parity, pages visited 124/800, pruned queries 50
hamming: total 16428 parity, distance 32768
m61: 40090 products parity (edges + 20000 random pairs)
```

- 50 random queries over a clustered database (rows near a page centre):
  index and score match `cref_xpv4_topk_f32` bit for bit (score compared with
  `memcmp`), and branch-and-bound pruned pages in every query (124 pages
  scanned out of 800, ~84.5% pruned). With the proven bound the count moved
  from 125 to 124 pages: the rigorous error term costs almost nothing here.
- Hamming sketch words and total match `cref_hamming64_sketch_f32`; the
  distance to the complement sketch is 32768, as expected.
- M61: 9 edge values (0, 1, 2, p-1, p, p+1, 2^64-1, 2^61, 2^62+7) squared plus
  20000 random 64-bit pairs, compared against `unsigned __int128` arithmetic.

`python tests\test_xlc.py`: 57 tests, OK (exit code 0), unchanged compiler.

## Exchange: Socratic review of the pruning bound

**Question.** The Linux CI run fails with `topk score mismatch q=0 j=1`, while
Windows passes. The `1e-3 * (1 + |score|)` margin is a heuristic: on a different
FMA/rounding behaviour the real `f32` score can exceed the bound and a true
top-k element is pruned. Can the margin be replaced by a proven bound?

**Answer.** Yes, and it has been (see "The bound" above). But the premise needs
one correction, backed by evidence:

- The exact CI command
  (`wsl -d XenoUbuntu -- bash -lc "cd /mnt/c/Users/Yuri/Documents/xeno-lang && python3 tests/test_xpv4.py"`,
  gcc 13.3.0, Python 3.12.3) **passed before the change** on this WSL
  installation, printing `pages visited 125/800`. The `-O2` flags fixed by the
  test do not allow FP reassociation, so I could not reproduce a failure there.
- The exact symptom string *is* reproducible when the same driver is compiled
  with `-O3 -march=native` (FMA/AVX): `topk score mismatch q=0 j=1`. The
  driver reports `ids cref=468 xl=468` for that entry: the **same row** with a
  different score bit pattern. Pruning cannot change the score of a row that
  was visited, so that mismatch is the two dot loops rounding differently
  (FMA/vectorization on one side), not a pruned page. It is a parity-strictness
  issue of the bitwise `memcmp` score check, not a branch-and-bound bug.
- Under `-Ofast -march=native` the same build passes, which is consistent with
  both dots being vectorized the same way.

**Resolution.** The heuristic margin was removed and replaced by the proven
`gamma_n` bound, so the pruning decision is now safe for any rounding the
`f32` kernel could do. Pruning is still effective (124/800 pages). The
bitwise score parity remains exact only when both sides are compiled with the
same FP contraction, which is true for the test's fixed `-O2` flags on both
platforms.

## Caveats / risk

- **Bitwise score parity depends on compile flags.** The XL dot and the
  `cref.c` dot are separate loops; with FMA contraction enabled for one and
  not the other (`-O3 -march=native`), the same row can round differently and
  the `memcmp` score check fails. The test pins `-O2`, where both sides match
  on Windows and Linux. A tolerance-based comparison would remove the
  strictness but would weaken the exactness claim.
- **Index ties.** Rows are visited out of index order (pages are ordered by
  bound), so two exactly equal scores can keep the later row where the flat
  reference keeps the earlier one. Random data does not hit exact ties; the
  score parity check catches any that would change a score.
- **Pruning needs clustered data.** With a uniform random database the per-page
  AABB is nearly the whole space, every bound exceeds the top scores, and no
  page is pruned (parity still holds, just no speedup). That is the expected
  behaviour of AABB pruning, not a bug.
- `m61_mul` is 61 shift-and-add steps: exact and portable, not fast. It is a
  hash primitive, not a hot kernel; a 128-bit builtin would be the upgrade.
- The test runs in ~5-8 s, most of it `gcc -O2` on the driver plus `cref.c` and
  the 20000-pair M61 loop.
