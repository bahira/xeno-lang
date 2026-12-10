# M14: XPv4 retrieval engine as an XL library (issue #7)

New files only:

| File | Contents |
|---|---|
| `lib/xpv4.xl` | XL library: exact top-k with branch-and-bound page pruning, Hamming sketch + distance, M61 hashing |
| `tests/test_xpv4.py` | Compiles the library, links a C driver against `bench/cref.c` (included as-is) and asserts parity |
| `docs/goal/M14-xpv4.md` | This file |

Nothing else was touched: `runtime/xl_runtime.h`, `xlc.py`, `tests/test_xlc.py` and
`bench/` are unchanged. The worktree is at the M12 generics merge base; the
library uses no generics (fixed static shapes, arrays, loops, structs-free).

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
  (`min`/`max` over its 64 rows). For a query the page upper bound is
  `sum_d max(q[d]*lo[d], q[d]*hi[d])`, computed in `f64` so the sum is tighter
  than the `f32` scores. Pages are visited in decreasing upper-bound order; the
  scan stops as soon as the best remaining bound is below the current k-th
  score. The insertion list is the same descending top-8 insert as
  `bench/kernels.xl`, with the same tie rule as `cref.c` (a later equal value
  never displaces an earlier one). `visited[0]` reports how many pages were
  scanned. Rows inside a page are scanned in ascending row order, so the index
  tie-break matches the flat reference scan.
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

`python tests\test_xpv4.py`:

```
topk: 50 queries parity, pages visited 125/800, pruned queries 50
hamming: total 16428 parity, distance 32768
m61: 40090 products parity (edges + 20000 random pairs)
```

- 50 random queries over a clustered database (rows near a page centre):
  index and score match `cref_xpv4_topk_f32` bit for bit (score compared with
  `memcmp`), and branch-and-bound pruned pages in every query (125 pages
  scanned out of 800, ~84% pruned).
- Hamming sketch words and total match `cref_hamming64_sketch_f32`; the
  distance to the complement sketch is 32768, as expected.
- M61: 9 edge values (0, 1, 2, p-1, p, p+1, 2^64-1, 2^61, 2^62+7) squared plus
  20000 random 64-bit pairs, compared against `unsigned __int128` arithmetic.

`python tests\test_xlc.py`: 57 tests, OK (exit code 0), unchanged compiler.

## Caveats / risk

- **Pruning margin is a heuristic.** The page bound is exact in `f64`, but the
  scores are `f32` dots with rounding error. A page is only pruned when its
  bound is below the k-th score by more than `1e-3 * (1 + |score|)`, which
  covers the observed `f32` error (~1e-4 at this scale). It is marked
  `shortcut:` in `lib/xpv4.xl`. For adversarially large magnitudes the margin
  could be too small; a stricter bound would need interval arithmetic on the
  dot product. The parity test is the guard.
- **Pruning needs clustered data.** With a uniform random database the per-page
  AABB is nearly the whole space, every bound exceeds the top scores, and no
  page is pruned (parity still holds, just no speedup). That is the expected
  behaviour of AABB pruning, not a bug.
- `m61_mul` is 61 shift-and-add steps: exact and portable, not fast. It is a
  hash primitive, not a hot kernel; a 128-bit builtin would be the upgrade.
- The test runs in ~16 s, almost all of it `gcc -O2` on the driver plus
  `cref.c` and the 20000-pair M61 loop.
