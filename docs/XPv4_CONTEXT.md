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

Conclusion: a plain per-dimension box (or ball) bound is the wrong tool for
pruning in D=64. Recovering the G-2 style speedup needs a representation that
keeps correlations - product quantization, clustering with exact
centroid distances, or a quantized probe with an exact f32 rerank (the design
G-2 itself settles on, and the reason its int8 probe fails while FP32+rerank
does not). The v0.4 chunk-level dual bound in `runtime/xl_v04.h` is the
in-repo direction worth testing next; a finer page is not.

The honest summary: exactness is proven on real data; pruning is not, and the
page-granularity sweep shows it is not a matter of tuning.
