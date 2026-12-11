# XPv4 at longer context - what the G-2 experiment tells us

Source: `https://bahira.github.io/experiments/G-2-xpv4-longer-context.md`
(repo `bahira/experiments`). Measured on real Qwen2.5-0.5B Q,K,V at
**T=8960** tokens (2.2x the earlier 4096), D=128 = two heads concatenated,
truncated to a multiple of PAGE_SZ=256.

## The G-2 results

| argmax probe | B=1 | B=8 | B=16 | speedup B=16 | min cos | dlogZ |
|---|---|---|---|---|---|---|
| int8 (default) | 1/1 | 2/8 | 4/16 | 31.5x | 0.9948 | 1.71 |
| FP32 (+ rerank) | 1/1 | 8/8 | 16/16 | 30.5x | 1.0000 | 0.00 |

Its conclusions: a longer context does not change the accuracy of the probe
(int8 stays 4/16, FP32 stays 16/16), pruning pays more as T grows (the speedup
goes from ~3.5x at T=4096 to ~30x at T=8960), and the int8 failure is the
quantization of the Tier-0 keys inside the probe, not the context length.

## How this maps onto our engine

`lib/xpv4.xl` scores every visited row in **exact f32** and prunes with a
**proven** f64 AABB upper bound that already includes the f32 dot rounding
error (Higham, Thm 3.1) plus the f64 accumulation of the bound itself. So:

- We are on the "FP32 + rerank" side by construction: there is no quantized
  probe deciding the argmax, so the int8 4/16 failure is a design we do not
  have. G-2 is an empirical argument for keeping it that way - if a probe is
  ever added for speed, it may order pages but must never decide the final
  argmax; rank the candidates with the exact f32 score.
- The pruning-wins-at-long-context result is the expected behaviour of a
  branch-and-bound over more pages: more pages, more of them below the
  running k-th score. Our bound is per-page and exact, so it benefits the same
  way, without the probe's accuracy loss.

## Caveats carried over

G-2 is one run on a shared machine: only the hits, `min_cos` and `dlogZ` are
exact; absolute times are noisy. We do not copy its speedup numbers - our own
benchmark parity checks and the test suite are the proof, not a single ratio.

The `bahira/experiments` repo holds the real-QKV extraction scripts
(`i08_extract_qkv.py`, `i08_export_bin.py`) and the compression baselines
(ZipNN, zstd, lzma). They are not runnable as-is (absolute paths, local HF
models, a private `xeno_py` codec), but the extracted tensors are a good test
set for XPv4 on real data instead of synthetic matrices.

## Measured on real data (T4 run, 2026-12-11)

`notebooks/validate_t4_colab.ipynb` runs the **real XL engine** on
Qwen2.5-0.5B keys of one head (D=64) for the last 16 query tokens, sweeping the
page granularity (ROWS=8960 fixed, so PPR = ROWS / PAGES):

```
PAGES=35  PPR=256  argmax_matches=16/16  avg_visited=35.00/35  prune=0.0%
PAGES=140 PPR=64   argmax_matches=16/16  avg_visited=140.00/140 prune=0.0%
PAGES=560 PPR=16   argmax_matches=16/16  avg_visited=560.00/560 prune=0.0%
```

Exactness holds at every granularity (16/16), but the AABB bound **never
prunes**, not even at 16 rows per page. That is the expected failure mode in
high dimension: the box corner takes the maximum of each coordinate
independently, so its dot with q grows like `sum_d |q_d| max|x_d| ~ D*sigma`,
while the best real score grows like `sqrt(D)*sigma`. The ratio is ~`sqrt(D)`
regardless of how few rows a page holds, so shrinking the page does not close
the gap.

That looked like "the box bound is the wrong tool", but the next run showed it
was the row order. Reordering the same keys by k-means (35 clusters, one per
page) and re-running the engine:

```
clustered        argmax_matches=16/16  avg_visited=12.25/35  prune=65.0%
shuffled-control argmax_matches=16/16  avg_visited=35.00/35  prune= 0.0%
```

So once a page is a coherent cluster the box bound prunes fine (65%); the
problem was that contiguous tokens are not neighbours in key space. This is the
classic inverted-file (IVF) layout: cluster offline, keep rows in cluster
order, then branch-and-bound prunes. The engine stays exact either way - only
the visited count changes. A finer page without clustering buys nothing (7b),
and clustering is what makes a page tight.

The honest summary: exactness is proven on real data; pruning is 0% on
contiguous pages and 65% after clustering. The actionable direction is to
build XPv4 indexes cluster-first (IVF), not to tighten the bound or the page
size.

## IVF helpers in the library

`lib/xpv4.xl` now exposes the two pieces needed to use that layout without
losing the original indices:

- `xpv4_reorder(db_out, order, db_in)` - `db_out[i] = db_in[order[i]]`, so the
  caller can lay the rows out cluster-first from a permutation (k-means done
  offline, in any language).
- `xpv4_topk_bb_mapped(idx, score, visited, db, query, order)` - runs the exact
  top-k on the reordered db and maps every returned index back through
  `order`, so `idx` is in the original space.

`tests/test_xpv4.py` checks the mapping: it reorders the rows by a bijection,
runs the mapped top-k, and requires the indices to equal the original-space
reference exactly.

## Wall clock, not just pages

Page count is a vanity metric. On synthetic clustered data (ROWS=8960, D=64,
PAGES=35, 300 reps, best time) per query:

| layout | flat scan | `topk_prepared` | `topk_bb` wrapper |
|---|---:|---:|---:|
| contiguous | 1.13 ms | 1.29 ms (0.88x) | 2.10 ms (0.54x) |
| clustered/IVF | 0.99 ms | 0.38 ms (**2.60x**) | 1.34 ms (0.74x) |

Two lessons:
- The original `xpv4_topk_bb` recomputed `page_bounds` (O(ROWS*D)) on **every**
  query, which more than cancels the pruning - that is why 65% fewer pages was
  still slower than a flat scan.
- With `xpv4_page_bounds` once + `xpv4_topk_prepared` per query, and the IVF
  layout, pruning becomes a real 2.6x. Without clustering there is nothing to
  prune and the bound computation is pure overhead (0.88x).

These are on this 2-core laptop with synthetic data; the real keys and timing
belong in the T4 notebook.

## Scale: the layout decides everything (Python binding)

End-to-end through `lib/xpv4py.py` (N keys, D=64, 100 queries, k=10), numpy
`argpartition` as baseline:

| N | layout | xpv4 vs numpy |
|---:|---|---:|
| 20k | k-means, 250 pages | 1.00x |
| 200k | quantile slabs, 200 pages | 0.78x |
| 200k | ideal IVF (one page per cluster) | **21x** |

Exact index parity vs numpy in all three. The honest reading: XPv4 does not
beat BLAS numpy by being clever, it wins when pages are tight. A loose layout
is pure overhead; a real IVF layout (faiss k-means on the keys) is the 65%-page
regime measured on Qwen keys, between the slab and ideal rows above. It also
never materializes the M*N score matrix (numpy: 80 MB at N=200k, M=100; 4 GB at
N=1M, M=1000), which is the advantage that grows where BLAS does not fit.
