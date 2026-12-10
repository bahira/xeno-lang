# M8: tensor ops and numerics (issue #17)

Issue #17 (from the bench audit) asks for views/strides, the missing
data-movement ops and compensated accumulation, and its acceptance line
mentions a versioned `libxl` artifact with numpy parity.

This milestone was scoped to the runtime and the compiler's existing surface
(`runtime/xl_runtime.h`, `tests/`, `docs/LANGUAGE.md`), with no change to
`xlc.py` or `bench/`. It delivers the numeric and data-movement primitives as
callable runtime helpers, plus tests; the packaging part (`libxl`, G-B23) and
full numpy parity are not delivered (see "Not done").

## Implemented

All helpers live in `runtime/xl_runtime.h` under the `xl_rt_` prefix. That
prefix matters: compiled XL kernels are already `xl_<name>`, and a kernel
named `transpose_f32` produces `xl_transpose_f32`. A runtime helper with the
same name is a C type conflict (this was caught by the full suite).

| Helper | Kind | Notes |
|---|---|---|
| `xl_rt_fsum_f32 / _f64` | accumulator | Neumaier: running sum + correction |
| `xl_rt_fsum_add_f32 / _f64`, `xl_rt_fsum_value_f32 / _f64` | accumulator | add one term / read the compensated value |
| `xl_rt_neumaier_sum_f32 / _f64` | reduction | compensated sum over a flat array |
| `xl_rt_kahan_sum_f32 / _f64` | reduction | textbook Kahan form |
| `xl_rt_acc_f32`, `xl_rt_acc_add_f32`, `xl_rt_acc_value_f32`, `xl_rt_acc_sum_f32` | reduction | fast-math-safe: double running sum, volatile store |
| `xl_rt_fill_f32` | movement | fill n elements |
| `xl_rt_copy_f32` | movement | non-overlapping copy |
| `xl_rt_move_f32` | movement | overlapping copy (memmove) |
| `xl_rt_transpose_f32` | movement | 2-D transpose, dst is `cols x rows` |
| `xl_rt_gather_f32` | movement | `dst[i] = src[idx[i]]` |
| `xl_rt_scatter_f32` | movement | `dst[idx[i]] = src[i]`, last write wins on duplicates |
| `xl_rt_strided_copy_f32` | view | `dst[i*ds] = src[i*ss]`, zero stride broadcasts |
| `xl_rt_strided_dot_f32` | view | strided dot product, double accumulation |

The strided helpers are how a "view" is expressed without a view type: base
pointer plus element strides. `xl_rt_transpose_f32` is `strided_copy` with
swapped strides in disguise; `xl_rt_strided_copy_f32` with a stride of 0 is a
broadcast and with a stride of `k` is a slice with step `k`.

## Tests

`tests/test_runtime.c` (already run by the suite, extended here) checks every
helper against a naive reference:

- fill/copy/move (both overlap directions), transpose 3x5 (against the naive
  index formula, and transpose twice is the identity), gather/scatter round
  trip and duplicate-index last-write-wins, strided copy with strides 3 and 0,
  strided dot against the naive f32 dot.
- compensated summation: on `{1e8, 1, 1, 1, 1, -1e8}` the naive f32 sum is
  exactly `0` and the double accumulator is exactly `4`; the same in f64 with
  `1e16`. On 257 pseudo-random f32 values the compensated result is the
  correctly rounded exact sum and never farther from it than the naive sum.
- The Neumaier/Kahan assertions are compiled only when `__FAST_MATH__` is not
  defined, because fast-math may legally reassociate the correction away.

`tests/test_xlc.py` gained two methods:

- `test_runtime_fast_math`: compiles and runs the same C test with the default
  XL build flags (`-O3 -mavx2 -mfma -ffast-math`). It passes: the movement ops,
  the double accumulator and the strided ops hold; the strict-only assertions
  are skipped.
- `test_tensor_ops_from_xl`: compiles an XL kernel that calls
  `xl_rt_transpose_f32`, `xl_rt_gather_f32`, `xl_rt_strided_copy_f32` and
  `xl_rt_acc_sum_f32` through `extern fn` declarations, builds it with gcc and
  checks the result at runtime. This proves the helpers are usable from XL,
  not only from C.

Result: `python tests\test_xlc.py` -> **43 tests, OK** (41 before).

## Findings

- **Fast-math defeats textbook Kahan/Neumaier.** With the default flags the
  compiler folds `(s - t) + y` to `0`. Volatile temporaries do not save every
  form (the f32 correction still folded), so the runtime ships a fast-math-safe
  double accumulator (`xl_rt_acc_sum_f32`) next to the textbook forms, and the
  header says which is exact under which flags. A float sum of f32 inputs is
  exact in double, so the result is the correctly rounded f32 sum.
- **XL has no `const`**, so an `extern fn` declaration cannot match a runtime
  function with `const` parameters (conflicting types). The XL-facing helpers
  take plain pointers.
- **Runtime/kernel names can collide** (`xl_transpose_f32`). The `xl_rt_`
  prefix fixes it.
- **`&m[i]` on a sub-array is rejected** ("cannot take the address of an
  array"); `&a[i]` on an element is fine. This limits how a base pointer can be
  formed and is documented in LANGUAGE.md.

## Not done / not expressible

- **`libxl` artifact and header versioning (G-B23)**: no packaged library,
  versioned header, or module system exists in this repository; that is a
  build/packaging change outside the runtime-only scope. The helpers are
  header-only inlines, as the rest of the runtime is.
- **Full numpy parity**: no `reshape` (a flat array is already the reshape -
  only the index arithmetic changes), `pad`, `concat` or ND gather/scatter
  helpers were added. `concat` and `pad` are plain XL loops; ND forms can be
  built from 1-D gather/scatter plus flat index arithmetic. A first-class view
  type, dynamic rank and assignment through a strided view cannot be expressed
  in XL today (see LANGUAGE.md section 6).
- **Negative strides** (reversed views): the strided helpers use `size_t`
  strides, so a reversed view would need signed strides and an offset
  parameter; documented rather than silently omitted.
- **bf16 as a first-class type** (G-B24) and a Welford variance helper were
  not added: bf16 is a type-system change in `xlc.py`, and the existing
  `reduce_var_f32` lives in `bench/kernels.xl`, outside this worktree's scope.

## Risks

- The compensated sums are reassociation-sensitive. Under `-ffast-math` use
  `xl_rt_acc_sum_f32`; the Kahan/Neumaier forms are exact only in a
  non-fast-math translation unit. This is a contract, not a compiler check.
- `xl_rt_*` helpers do no bounds checking (consistent with the rest of the
  runtime): a wrong extent or index is out-of-bounds memory access.
- The C tests are the only verification; there is no benchmark comparing the
  new helpers for speed, and no parity run against numpy.
