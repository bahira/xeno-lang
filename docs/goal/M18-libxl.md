# M18: libxl and the remaining tensor ops (issue #17)

Issue #17's acceptance line: "a libxl artifact with a versioned header, the
missing ops with numpy parity, and compensated reductions". M8 delivered the
compensated reductions, the data movement, the strided helpers and their
tests. This milestone delivers the rest: the versioned `libxl` header and
archive, and the `pad`, `concat` and ND gather/scatter ops with a numpy parity
test.

## libxl

| File | What |
|---|---|
| `lib/xl.h` | public header: `XL_VERSION_MAJOR/MINOR/PATCH`, `XL_VERSION` (`major << 16 \| minor << 8 \| patch`), `XL_VERSION_STRING`, and `#include "../runtime/xl_runtime.h"` (the whole runtime API) |
| `lib/xl.c` | the non-inline part: `xl_version()` and `xl_version_string()` |
| `lib/build_libxl.py` | `gcc -c` + `ar rcs` -> `lib/build/libxl.a`; `--out`, `--cc`, `--ar` options, no new dependency |

Version is `0.1.0`, matching `docs/RELEASE_v0.1.md`.

Why the archive is small: the runtime is header-only (`static inline`), so
there are no external helper symbols to archive. A static archive of an empty
translation unit would have no symbol at all; the version query gives the
archive a real exported symbol, and the header carries the API. A first-class
`libxl` of compiled kernels (G-B23's "the 50 kernels are re-declared") was
probed by compiling `lib/*.xl` into one TU, but the generated autodiff code
does not pass `-Werror` (unused locals, an aggressive-loop-optimization UB
warning) and tying the archive to the XL stdlib's struct layouts by hand would
duplicate ABI definitions. That is a compiler/codegen task, out of this
worktree's scope; the versioned runtime library is what is delivered here.

## New runtime ops

All in `runtime/xl_runtime.h`, `xl_rt_` prefix, no bounds checks (the caller
owns extents), non-`const` pointers (XL has no `const`).

| Helper | Signature (abridged) |
|---|---|
| `xl_rt_pad_const_f32` | `(dst, src, rows, cols, pr, pc, value)` - dst is `(rows+2pr) x (cols+2pc)`, border filled with `value` |
| `xl_rt_pad_edge_f32` | `(dst, src, rows, cols, pr, pc)` - border repeats the nearest row/column; requires a non-empty source |
| `xl_rt_concat_last_f32` | `(dst, a, b, rows, ca, cb)` - joins `rows x ca` and `rows x cb` into `rows x (ca+cb)` |
| `xl_rt_flat_index` | `(idx, shape, ndim) -> size_t` - row-major offset (Horner form) |
| `xl_rt_gather_nd_f32` | `(dst, src, idx, shape, ndim, n)` - `idx` is `n * ndim` coordinates |
| `xl_rt_scatter_nd_f32` | `(dst, idx, src, shape, ndim, n)` - duplicate coordinates: last write wins |

`ndim` is a runtime argument, so 2-D, 3-D and higher are the same code path.
`reshape` needs no helper: a flat row-major buffer already is the reshape, only
the index arithmetic changes, and that is `xl_rt_flat_index`. Broadcasting is
`xl_rt_strided_copy_f32` with a zero stride (M8).

## Tests

`tests/test_runtime.c` (runs in the strict and the fast-math build):

- constant pad 3x4 -> 5x6 against the naive index formula, edge pad 3x4 -> 5x8
  against clamped indices, concat 2x3 ++ 2x2 -> 2x5 against row slices.
- 3-D gather over a 2x3x4 array, checking both `xl_rt_flat_index` and the
  gathered values against `i0*12 + i1*4 + i2`; scatter with one coordinate
  written three times (last wins), untouched elements stay zero, `n == 0` is a
  no-op.

`tests/test_xlc.py` gained two methods:

- `test_tensor_ops_numpy_parity`: a C driver prints the outputs of all five
  new ops as hex floats (`%a`); the test compares them against
  `numpy` (`np.pad` constant/edge, `np.concatenate`, `cube[coords.T]`,
  coordinate assignment). When numpy is not installed it falls back to an
  independent pure-Python reference (the docstring and the code say so); when
  numpy is installed the test also asserts the two references agree, so the
  fallback cannot rot. Exact equality: all values are exact small numbers.
- `test_libxl_build_and_link`: runs `lib/build_libxl.py` into a temp
  directory, then compiles and runs a tiny program with `-I lib` that links
  `libxl.a`, checks `xl_version() == XL_VERSION` and calls
  `xl_rt_copy_f32` through `lib/xl.h`.

Result: `python tests\test_xlc.py` -> **59 tests, OK** (57 before).

## What XL can and cannot express

- The new ops are callable from XL through `extern fn` declarations, like the
  M8 helpers (`tests/test_xlc.py::test_tensor_ops_from_xl` shows the pattern).
- A coordinate list `usize[n * ndim]` is a plain XL array, so ND gather/scatter
  is expressible from XL; the shape extents are `usize` arguments.
- Not expressible: a first-class view/reshape type, dynamic rank as a type,
  negative strides (the helpers use `size_t`), and `&m[i]` on a sub-array
  (LANGUAGE.md section 6).

## Risks

- No bounds checks: a coordinate outside `shape` is an out-of-bounds read or
  write. This matches the rest of the runtime, but an ND index is easier to get
  wrong than a 1-D one.
- `xl_rt_pad_edge_f32` requires `rows > 0 && cols > 0`; with an empty source it
  would compute `rows - 1` underflow. Constant pad has no such requirement.
- `libxl.a` contains only the version symbol; a consumer that expects the
  runtime helpers to be linkable symbols (rather than header inlines) will not
  find them. That is a property of the header-only runtime design.
- The archive is a local artifact (`lib/build/`); CI does not build it, but
  `test_libxl_build_and_link` does, so a broken script fails the suite.
