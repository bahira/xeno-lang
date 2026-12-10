# M15 - Tensor stdlib (issue #8)

Status: done for the parts XL can express today.

## Issue

> Acceptance
> - a tensor type built on shapes, with broadcast, matmul and reductions
> - parity tests against numpy

## What was implemented

`lib/tensor.xl` has two layers, because XL has both static array shapes and
fixed-size records.

### 1. Shape-generic kernels (the "built on shapes" layer)

One body per op, polymorphic over compile-time dimensions:

| Kernel | Signature |
|---|---|
| `tadd` | `fn tadd<S: usize>(out: f32[S], a: f32[S], b: f32[S])` |
| `tmul` | `fn tmul<S: usize>(out: f32[S], a: f32[S], b: f32[S])` |
| `tscale` | `fn tscale<S: usize>(out: f32[S], a: f32[S], s: f32)` |
| `trelu` | `fn trelu<S: usize>(out: f32[S], a: f32[S])` |
| `tsum` | `fn tsum<S: usize>(x: f32[S]) -> f32` |
| `tmax` | `fn tmax<S: usize>(x: f32[S]) -> f32` |
| `tmean` | `fn tmean<S: usize>(x: f32[S]) -> f32` |
| `tsoftmax` | `fn tsoftmax<S: usize>(out: f32[S], x: f32[S])` |
| `tadd_row` | `fn tadd_row<M: usize, N: usize>(out: f32[M][N], a: f32[M][N], b: f32[N])` |
| `tadd_col` | `fn tadd_col<M: usize, N: usize>(out: f32[M][N], a: f32[M][N], b: f32[M])` |
| `tmatmul` | `fn tmatmul<M: usize, K: usize, N: usize>(out: f32[M][N], a: f32[M][K], b: f32[K][N])` |

`tmatmul` is the interesting one: three shape parameters inferred from three
arguments (`out` binds M and N, `a` binds M and K, `b` binds K and N).

A generic is only emitted where it is called, so the bottom of the file has
one-line `@export` wrappers that install each kernel at concrete shapes for a C
caller: `add8`, `add32`, `mul8`, `scale8`, `relu8`, `sum8`, `sum32`, `max8`,
`mean8`, `softmax8`, `addrow`, `addcol`, `matmul` (3x4 * 4x5). `add` and `sum`
appear at two shapes on purpose: one definition, two specializations
(`xl_tadd__gen_S8`, `xl_tadd__gen_S32`, `xl_tsum__gen_S8`, `xl_tsum__gen_S32`).

### 2. `Tensor` record (the run-time-shape layer)

```xl
const TCAP: usize = 256
struct Tensor { rows: usize cols: usize data: f32[TCAP] }
```

`TCAP` is the fixed capacity because a record is a fixed-size value and XL heap
pointers are byte buffers, not typed arrays. Exported ops:

`tensor_init`, `tensor_add`, `tensor_mul`, `tensor_scale`, `tensor_relu`,
`tensor_sum`, `tensor_max`, `tensor_mean`, `tensor_matmul`, `tensor_softmax`.
They take `&Tensor` (the only way to mutate a record in place), return `bool`
for the ops that can fail on shape or capacity, and propagate the shape to the
output. `tensor_softmax` is per row.

## Tests

`tests/test_tensor.py` compiles `lib/tensor.xl` with `xlc.compile_path`, checks
the manifest is exactly the 23 exports, links the generated C with a hand-written
C driver, and runs it.

- The driver contains an independent naive reference for every op (no
  `bench/cref.c`), compares with a per-op tolerance, and exits non-zero on any
  mismatch. All 22 checks report a worst relative error of **0**: the results
  are bit-exact against the references (the driver is built at `-O2` without
  `-ffast-math`).
- The driver also prints each XL result as hex floats (`%a`). When numpy is
  installed, the Python side parses them and re-derives 15 of the results with
  numpy (`np.testing.assert_allclose`, rtol/atol 1e-5), which is the issue's
  "parity against numpy" line. numpy is optional: without it the C-reference
  parity still runs.
- The driver also checks the error paths: shape mismatch in `tensor_add`,
  `2x4 * 2x4` matmul, `17x16 = 272 > TCAP` rejected, exactly `TCAP` accepted,
  and shape propagation.

Results on this worktree:

- `python tests\test_tensor.py` -> **1 test, OK**.
- `python tests\test_xlc.py` -> **57 tests, OK** (no regression; the new files
  are not imported by it).

## What XL cannot express (documented, not silently skipped)

- **Dynamic rank**: `Tensor` is rank 2. A record's fields are fixed at
  declaration time and there are no generic structs, so one type cannot carry
  an arbitrary number of dimensions.
- **Dynamically sized storage**: `TCAP` is a constant. `alloc` returns `&u8`
  and XL has no pointer casts, so a typed `f32` heap buffer cannot be built.
  A `Tensor` is a fixed-capacity value, not an owning view of a heap buffer.
- **Views, strides, reshape**: no view/slice type, no pointer arithmetic, no
  assignment through a strided view. The runtime has `xl_rt_strided_*` helpers,
  but they are C functions taking `(pointer, stride)`, not a language-level
  tensor view.
- **General broadcasting**: only static-axis broadcast is expressible
  (`b[N]` across rows, `b[M]` across columns). numpy's rank-promotion and
  zero-stride broadcast need a view type.
- **Negative strides / reversed views**: strides are `usize` (see M8).
- **Batched / N-D matmul**: only the 2-D `M,K,N` form is written. More shape
  parameters would express a 3-D batched version, but no caller needs it.
- **Array returns**: all ops write to an `out` parameter (XL cannot return an
  array).
- **Bounds checks**: only capacity and shape agreement are checked; `data[i]`
  beyond the extent is ordinary C out-of-bounds, as the rest of XL.
- **Empty tensors**: `tmax`, `tsoftmax` and `tensor_softmax` assume a non-empty
  extent (they read element 0). `tensor_max`/`tensor_mean` have explicit
  conventions for the 0-element record case.

## Risks

- The driver re-declares the `Tensor` C layout by hand (there is no generated
  header). A `_Static_assert` on `sizeof(Tensor)` guards against drift, but a
  field reorder with the same size would not be caught; the parity checks would
  catch it at run time.
- `out` must not alias an input: array parameters are `restrict` in C.
  Nothing enforces this.
- The test builds without `-ffast-math`. f64 accumulation was chosen to stay
  correct under the default `-ffast-math` build, but that combination was not
  exercised here.
- numpy parity is approximate by nature (numpy uses pairwise summation and may
  route matmul through BLAS), hence the 1e-5 tolerance; the C-reference check
  is the exact one.
