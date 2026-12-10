# M1 bench: shape parameterization + streaming kernels (issue #16)

G-B16 (one instantiation per kernel, no scaling curve) and G-B14 (every working
set fits in L2) from the bench audit.

## What changed

| File | Change |
|---|---|
| `bench/kernels.xl` | Shape table for one softmax family at 3 shapes; 2 streaming kernels at 16 MB per buffer |
| `bench/cref.c` | `cref_*` reference for each new kernel, same shape macros |
| `bench/run_bench.py` | Verify buffers are `static` (streaming sizes); scaling-curve section in the report |
| `docs/goal/M1-bench-shapes.md` | This document |

**Scope note.** The task named `bench/run_kernels.py`, which does not exist in
this tree (no branch or history has it). The runner is `bench/run_bench.py`, so
that is the file I edited, minimally. The shapes themselves are *not* in the
runner: it groups the family by the name prefix `softmax_scaling_` and reads N
from the compiler manifest.

### Shape parameterization (G-B16)

All shapes live in one table per implementation, and the exported kernels only
name the constants:

```xl
const SC_COLS: usize = 128
const SC_ROWS_S: usize = 128
const SC_ROWS_M: usize = 512
const SC_ROWS_L: usize = 2048
```

The body is shared by the three instantiations (`softmax_row_f32` takes one
`f32[SC_COLS]` row; XL prefix indexing passes `out[r]`/`in[r]`). The C reference
mirrors the table with `#define SC_*` and has the same shared row helper.
Existing shapes (`N`, `ROWS`, `COLS`, ...) are untouched, so the old results stay
comparable.

### Streaming kernels (G-B14)

`const STREAM_N: usize = 4 * 1024 * 1024` (16 MB per f32 buffer, 4 MB L3 on this
laptop):

| Kernel | Buffers | Working set |
|---|---:|---:|
| `stream_add_f32` | 3 x 16 MB | 48 MB |
| `stream_relu_f32` | 2 x 16 MB | 32 MB |

Both are elementwise, so parity is exact and does not depend on summation order.

The verify driver used to put each argument (and its reference copy) on the
stack; 16 MB buffers would overflow the 16 MB stack the benchmark links with.
They are now `static` in the generated verify function. Initialization writes
every element before use, so this changes no result.

## Verified

Command (as requested):

```
python bench\run_bench.py --trials 3 --rounds 2 --no-native --report bench\build\m1_results.md
```

Ended with:

```
      parity failures: 0
      special-value parity failures: 0 (over 49 kernels)
      scaling curve: N=16384: XL 21110.0 ns  N=65536: XL 76700.0 ns  N=262144: XL 323000.0 ns
      median run-to-run spread: 21%
- Kernels: 69
- Parity failures: 0
```

Scaling curve (same softmax family, N = rows x 128):

| N (elements) | XL ns | C -O2 ns | XL ns/elem |
|---:|---:|---:|---:|
| 16384 | 21110.0 | 144900.0 | 1.2885 |
| 65536 | 76700.0 | 585000.0 | 1.1703 |
| 262144 | 323000.0 | 2336700.0 | 1.2321 |

4x N costs 3.6x then 4.2x time (ns/elem stays ~1.2), i.e. the family scales
linearly and each shape re-specializes with correct parity.

Streaming rows (16 MB buffers):

| Kernel | XL ns | C -O2 ns | parity |
|---|---:|---:|---|
| `stream_add_f32` | 3418600 | 4277400 | PASS |
| `stream_relu_f32` | 2266300 | 5650000 | PASS |

At ~14 GB/s effective traffic these are DRAM-bandwidth-bound, not L2/L3-bound,
which is the memory tier the issue asked for.

## Not checked / residual risk

- `tests/test_xlc.py` was **not** run (the compiler is being edited in another
  worktree, per the task). The new kernels do compile through the unchanged
  `xlc.py` in this tree, and `kernels.xl` links against `cref.c` in the bench.
- `--no-native` was used, as requested; the native control column is empty.
- One machine, one run: the 21% median spread means the absolute timings are
  noisy. The scaling *shape* (linear) is stable, the exact constants are not.
- The streaming kernels are elementwise only. A streaming reduction was avoided
  on purpose: fast-math reorders the XL sum while the C reference sums serially,
  so parity at 4M elements would need a tolerance argument, not a real check.
- No AVX2 asm variant for the new kernels; `ASM_KERNELS` is unchanged.
- The 16 MB `static` verify buffers grow `.bss` by ~100 MB per verify build;
  harmless here, but worth knowing on an embedded target.
