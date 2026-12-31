# XL v2.6.1 - Xeno-AI Language reference

XL is a statically and dynamically shaped, fast-math array language that compiles to C99 (with AVX-512F/AVX2/NEON SIMD), freestanding 0-import WASM32 SIMD128, CUDA, and WGSL.
Everything is a scalar, a flat row-major array, a fixed-size record, or an
immutable byte string. There is a small manual heap (`alloc`/`free`), but no
garbage collector, closure or exception.

## 1. Source shape

```xl
const N: usize = 32768
const M: usize = 256

@export
fn relu(out: f32[N], x: f32[N]) -> void {
  for i in 0..N {
    out[i] = x[i] > 0.0 ? x[i] : 0.0
  }
}

fn helper(a: f32[N], b: f32[N]) -> f32 { ... }   // internal, static inline
```

- Statements are separated by whitespace; `;` is accepted and ignored.
- `//` and `/* */` comments.
- Declarations: `import name`, `const name: type = const_expr`, `struct`, `fn`
  (optionally with shape parameters: `fn f<S: usize>(...)`), and `extern fn`
  (a C function declared elsewhere: emitted verbatim and callable directly).
- Attributes (`xlc.ATTRS`, 17 total): `@export`, `@inline`, `@align(n)`,
  `@stream`, `@spear_fast`, `@parallel_det`, `@verify_freivalds`,
  `@persistent(deadline_s)`, `@packed(fmt)`, `@warp_reduce(width)`, `@kulisch`,
  `@certified(name)`, `@pure`, `@soa`, `@no_alloc`, `@no_io`, and `@prop`.
  Any other attribute is a compile error; duplicate attributes on the same
  declaration are rejected.

### Modules

```xl
import vec          // loads vec.xl from the directory of this file
```

- `import name` loads `name.xl`, resolved next to the importing file. A file is
  loaded at most once, however many modules import it (a diamond is fine).
- The module graph is merged into one flat namespace, dependencies first: a
  declaration from an imported file is visible in the importer, and imported
  structs are declared before the importer's code (so fields may name them).
  There are no qualified names and no private declarations: every name in the
  graph must be unique (`vec` and `main` cannot both define `fn helper`).
- Imports are transitive: importing `b` also exposes what `b` imports.
- A cycle is rejected with `import cycle: a.xl -> b.xl -> a.xl` at the import
  that closes it; a missing file is `cannot import 'name': <path> not found`.
- The whole graph is compiled into a single C translation unit.
- `import` needs a file to resolve against, so `compile_source` (in-memory)
  rejects it; compile the file itself with `xlc.py`.

## 2. Types

Scalars: `f32 f64 i8 i16 i32 i64 u8 u16 u32 u64 usize bool void`, plus the
byte-string type `str` (see "Heap and strings").

Arrays: `base[d0][d1]...` where every dimension is a compile-time constant
expression over `const` declarations — or, on **function parameters**, a
dynamic dimension naming a read-only `usize` scalar parameter (e.g.
`fn axpy(out: f32[n], x: f32[n], n: usize)` or `f32[m][n]`). Arrays are
row-major and flat in C. Dynamic shapes are rejected inside `struct` fields
and local `let` arrays (no VLAs).

```xl
fn gemv(y: f32[256], A: f32[256][256], x: f32[256]) -> void {
  for i in 0..256 {
    let acc: f32 = 0.0
    for k in 0..256 { acc += A[i, k] * x[k] }
    y[i] = acc
  }
}
```

- Parameters: arrays become `T *restrict`, scalars and records become `T`,
  `&T` becomes `T *`.
- `let` locals: scalars, fixed-size arrays or records. Locals are
  zero-initialized (`let t: f32[64]` gives sixty-four zeros; `let t: f32[64] = 1.0`
  fills 1.0; `let t: f32[4] = [1.0, 2.0, 3.0, 4.0]` initializes element by
  element; `let p: Vec2` gives an all-zero record).
- No array return. Mutate an out parameter instead. Records may be returned by
  value.
- No global mutable state.

### Structs (record types)

```xl
struct Vec2 { x: f32 y: f32 }

struct Particle {
  pos: Vec2        // nested record
  vel: Vec2
  mass: f32
  history: f32[4]  // an array field
}
```

- A `struct` is a named, fixed-size record. Fields are `name: type`, separated
  by whitespace, `,` or `;`.
- A struct may only name a struct declared **earlier** in the file. Every
  record is therefore a complete C type, and recursive records are impossible
  (a struct cannot contain itself, directly or through another struct).
- `T` is a value: parameters and returns pass it by value, `let p: T` copies,
  `p = q` copies, `ps[i] = p` copies into an array element, and C struct
  assignment copies array fields too.
- `&T` is a pointer to `T`. It is created with `&lvalue` (`&p`, `&a[i]`,
  `&p.pos`) and is meant for mutation:
  `fn bump(p: &Vec2) { p.x += 1.0 }` then `bump(&v)`. Field access through a
  pointer auto-dereferences (`p.x` emits `p->x`).
- Arrays of records work like any other array: `Particle[4]` is a parameter of
  type `Particle *restrict`, and `let ps: Particle[4]` is zero-initialized.
- There are no struct literals: build a record with `let p: T` (all zero) plus
  field assignments, or return it from a function. There are no methods,
  generic structs, unions or inheritance. (Shape generics are a function
  feature: see below.)
- Codegen: each declaration becomes `typedef struct T { ... } T;`, so the
  generated C uses plain C structs.
- `@align(n)` on a struct declaration (n a positive power of two, e.g.
  `@align(64)`) makes every field plane `n`-aligned in C
  (`__attribute__((aligned(n)))` on each field), so a struct of arrays is a
  flat SoA block with one cache line per plane. The typedef inherits the
  alignment, so a plain local (`let p: T`) is aligned too: no heap allocation
  is needed. Alignment only pads the layout; field access and copies are
  unchanged. `@align` is only valid on structs.

Struct checking rules:

- Field access requires a record. `x.field` on a scalar, on a whole array
  (index it first: `a[i].field`) or an unknown field is a compile error.
- Records are not numbers: arithmetic, bitwise, ordering, logical operators,
  ternary, math builtins and compound assignment reject them. `==`/`!=` is
  only allowed on pointers to records, not on record values (C has no struct
  equality).
- `&` needs an lvalue and cannot take a whole array; pointer-to-pointer and
  pointer-to-array types are not supported. A pointer local is declared like
  any other: `let q: &Vec2 = &v` (emits `Vec2 *q = &(v);`).
- Casts of records or pointers are rejected (only numeric casts exist).
- A variable may not have the same name as a struct type (the C typedef would
  be hidden), and a struct needs at least one field.
- A record argument matches a record parameter exactly (same name, no pointer
  mismatch); an array of records matches an array parameter of the same shape.

### Shape generics (compile-time dimensions)

A function may take compile-time shape parameters, so one source kernel works
at several sizes:

```xl
fn sum<S: usize>(x: f32[S]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..S { acc += x[i] }
  return acc
}

@export
fn run(a: f32[4], b: f32[8]) -> f32 { return sum(a) + sum(b) }
```

- Syntax: `fn name<S: usize, T: usize>(...)`. `usize` is the only bound:
  these are dimensions, not type parameters. Unbounded or non-`usize`
  parameters are rejected.
- `S` may be used as an array dimension (`f32[S]`, `f32[S][S]`), as a `usize`
  value in the body (`S`, `for i in 0..S`), and in local types
  (`let t: f32[S]`). It may not be used as a type name or shadowed by a
  `let`/loop variable.
- Calls are monomorphized: each distinct shape becomes its own C function,
  named `xl_<fn>__gen_S4` (one `<name><value>` segment per parameter, in
  declaration order). The `__gen_` suffix is reserved. The same shape reached
  from several call sites is emitted once.
- Every argument must agree on each parameter: passing `f32[4]` and `f32[8]`
  for two `f32[S]` parameters is a compile error. Every parameter must be
  inferable from an argument; `fn f<S: usize>(n: usize)` called without an
  `S`-shaped argument is rejected.
- A generic dimension must be the bare parameter (`f32[S]`), not an
  expression such as `f32[2 * S]`.
- Recursion with the same shape is allowed. Recursion that would instantiate
  a different shape is rejected, since it would monomorphize forever.
- A generic function is checked once per instantiation. If it is never
  called its body is not checked and no code is emitted.
- `@export` on a generic function exports one symbol per instantiation and
  adds one manifest entry per shape (`dot__gen_S4`, `dot__gen_S8`, ...).

### Heap and strings

```xl
fn fill(n: usize) -> u8 {
  let buf: &u8 = alloc(n)
  for i in 0..n { buf[i] = u8(i) }
  let last: u8 = buf[n - 1]
  free(buf)
  return last
}

fn greet(name: str) -> str {
  let s: str = str_concat("hello, ", name)
  return s
}
```

- `alloc(n)` allocates `n` bytes with `malloc` and returns `&u8` (NULL when
  out of memory). `p[i]` on a heap pointer reads or writes byte `i`; there is
  no bounds check, exactly like C.
- `free(p)` releases a heap pointer. It is a no-op on NULL.
- XL has no GC, no lifetimes and no borrow checker. Ownership is manual:
  whoever calls `alloc` must call `free` exactly once on every path.
- The checker rejects the obvious misuse: `free` of a value that is not a heap
  pointer (a scalar, a `str`, a `&T` with `T` other than `u8`), double free, and
  any use of a variable after `free(p)` in the same block until it is assigned
  again. It does not track aliases: `let q: &u8 = p free(p) q[0]` is not caught
  and is undefined behaviour.
- A heap pointer is not an array: it has no shape, cannot be passed where an
  array is expected, and pointer casts do not exist. To hold typed elements,
  use a fixed-size array local; `alloc` is a byte buffer.
- `str` is an immutable byte slice (pointer + length + an owned flag), passed
  by value. `"text"` is a literal backed by static storage; `\n \t \r \0 \\ \"`
  escapes are supported.
- `str_concat(a, b)` allocates a new str; `str_free(s)` releases it (a no-op for
  literals). Strings are compared with `==`/`!=` (byte equality),
  `str_eq(a, b)`, `str_cmp(a, b)` (memcmp order: negative, zero, positive) and
  measured with `str_len(s)`. Ordering operators (`<`, `>`, ...) do not apply
  to str.
- Ownership of str is manual too: the result of `str_concat` must reach
  `str_free` or it leaks. A str is not indexable and cannot be cast.

## 3. Statements

`let`, assignment (`= += -= *= /= %= &= |= ^= <<= >>=`), `for i in a..b`,
`while`, `if`/`else if`/`else`, `return`, `break`, `continue`, expression
statements. Assignment targets are variables, array elements and record fields
(`p.x = ...`, `a[i].field += ...`); compound assignment is numeric only.

`for i in a..b` is `i: usize`, ascending by one, `a` inclusive, `b` exclusive.
The bounds must be integers, the end bound is evaluated once, and the loop
variable is read-only.

## 4. Expressions

- Arithmetic `+ - * / %`, comparisons `== != < <= > >=`, logic `&& || !`,
  bitwise `& | ^ ~ << >>`, ternary `c ? a : b`.
- Calls to user functions and to builtins.
- Indexing `a[i]`, `m[i, j]`, `t[i, j, k]` (a prefix of the dimensions yields a
  sub-array pointer, which can be passed to a function).
- Field access `p.x`, `p.pos.x` (nested). Through a pointer the access
  auto-dereferences: `p.x` with `p: &Vec2` is `p->x` in C.
- Address-of `&p`, `&a[i]`, `&p.pos` (lvalues only, no whole array).
- Casts: `f32(x)`, `i32(x)`, `u32(x)`, `u64(x)`, `u16(x)`, `i8(x)`, `usize(x)`,
  `bool(x)`, ... (C numeric conversion, not a bit reinterpretation).
- Literals: decimal, float (`1.0`, `1e-3`), hexadecimal (`0x7F800000`),
  `true`, `false`.

### Builtins

| Name | Arity | Notes |
|---|---|---|
| `sqrt rsqrt exp exp2 log log2 tanh erf sin cos tan atan floor ceil round fabs sigmoid trunc sinh cosh asin acos expm1 log1p erfc abs` | 1 | maps to libm (`f32` -> `*f`); `abs` is `fabs` for floats and `abs`/`llabs` for integers |
| `pow fmin fmax atan2 copysign` | 2 | libm |
| `fma` | 3 | fused multiply-add |
| `clamp(x, lo, hi)` | 3 | typed inline functions behind `_Generic`; each argument evaluated once |
| `min(a, b) max(a, b)` | 2 | ternary; arguments are evaluated twice |
| `select(c, a, b)` | 3 | `c ? a : b` |
| `bits_f32(x)` | 1 | `float -> u32` bit reinterpretation |
| `from_bits_f32(u)` | 1 | `u32 -> float` bit reinterpretation |
| `lcg_next(s)` | 1 | `u32 -> u32` LCG step |
| `popcount(u)` | 1 | population count, 64-bit |
| `softplus mish normcdf huber smoothstep smootherstep lorentz` | 1 | SuperSpear-derived primitives, `f32` by default and exact `f64` forms (`xl_*_d`) when an argument is `f64` |
| `swiglu(g, u)` | 2 | `u * silu(g)`, f32 or f64 |
| `print(x)` | 1 | writes a `str` or a scalar number/`bool` to stdout, no newline |
| `newline()` | 0 | writes `\n` |
| `alloc(n)` | 1 | `malloc(n)` bytes, returns `&u8` (NULL on failure) |
| `free(p)` | 1 | `free`; checker rejects non-heap pointers and use-after-free |
| `str_len(s)` | 1 | byte length |
| `str_eq(a, b)` | 2 | byte equality (`==`/`!=` on str emit this) |
| `str_cmp(a, b)` | 2 | memcmp order |
| `str_concat(a, b)` | 2 | new heap str (owned: must be `str_free`d) |
| `str_free(s)` | 1 | release an owned str; a no-op on literals |

`exp`, `log`, `pow`, ... are the libm functions: results match the C reference
exactly for the same expression order. The XL benchmark build uses
`-ffast-math`, so reassociation and reciprocal approximations are allowed; the
benchmark declares a per-kernel tolerance and verifies parity against the C
reference before timing.

## 5. Numeric contract

- Default build: `-O3 -mavx2 -mfma -ffast-math -fopenmp-simd`.
- Integer arithmetic wraps like C (signed overflow is UB in C; XL kernels must
  avoid it or use unsigned types).
- Float reductions may be reordered. Kernels compared with a tight tolerance
  must keep a deterministic accumulation order or use `f64`.
- No implicit array/pointer decay in arithmetic: index arrays explicitly.

## 6. Runtime tensor helpers

`runtime/xl_runtime.h` provides flat-array helpers that XL code calls through
`extern fn` declarations (they are not builtins):

```xl
extern fn xl_rt_transpose_f32(dst: f32[6], src: f32[6], rows: usize, cols: usize)
extern fn xl_rt_strided_copy_f32(dst: f32[6], src: f32[6], n: usize, ds: usize, ss: usize)
extern fn xl_rt_acc_sum_f32(x: f32[N], n: usize) -> f32
```

The `xl_rt_` prefix keeps them apart from compiled kernels: `fn transpose_f32`
becomes `xl_transpose_f32` in C, so a runtime helper with that name would
clash. Pointer parameters are not `const`: XL has no `const` in its type
system, and an `extern fn` declaration of a `const` parameter is a conflicting
type.

- Data movement (f32, flat row-major, no bounds checks; `n` is the caller's
  extent): `xl_rt_fill_f32`, `xl_rt_copy_f32` (non-overlapping),
  `xl_rt_move_f32` (overlapping), `xl_rt_transpose_f32` (2-D, dst is the
  transpose), `xl_rt_gather_f32`, `xl_rt_scatter_f32` (duplicate indices: last
  write wins).
- Padding and joining: `xl_rt_pad_const_f32` (border of one value) and
  `xl_rt_pad_edge_f32` (border repeats the nearest row/column) grow a 2-D
  array by `pr` rows and `pc` columns on every side; `xl_rt_concat_last_f32`
  joins two 2-D arrays with the same row count along the last axis.
- ND gather/scatter: `xl_rt_gather_nd_f32` and `xl_rt_scatter_nd_f32` take a
  flat array of `n * ndim` coordinates plus the per-dimension `shape`
  extents, and address a dense row-major array through
  `xl_rt_flat_index(idx, shape, ndim)`. Scatter with duplicate coordinates:
  last write wins. 2-D and 3-D are the same code path (`ndim` is an
  argument); `ndim` and the extents are the caller's.
- Accumulation: `xl_rt_acc_sum_f32` keeps the running sum in a double and
  returns the correctly rounded f32 sum; it is safe under `-ffast-math`.
  `xl_rt_neumaier_sum_f32/_f64` and `xl_rt_kahan_sum_f32/_f64` are the
  textbook compensated forms: exact when compiled without `-ffast-math`,
  because fast-math may reassociate the correction term away.
- Views/strides: `xl_rt_strided_copy_f32` and `xl_rt_strided_dot_f32` take a
  base pointer plus element strides (a zero stride broadcasts, a stride of
  `k` selects every `k`-th element). A "view" is therefore just
  `(pointer, stride)` handed over as two arguments.

### What XL can and cannot express

Expressible today:

- Flat arrays of any rank, row-major, with `a[i]`, `m[i, j]`, `t[i, j, k]`.
- A pointer to one element: `&a[i]` (type `&f32`), usable as a base pointer.
- A contiguous view with a static length: `x[a..b]` (constants, `0 <= a < b <= N`)
  has type `&T[b-a]` (the rest of the dims are kept: `m[a..b]` on `f64[4][8]`
  is `&f64[b-a][8]`). It is zero-copy - the C is `(x + a)` - usable as an
  argument, indexable (`v[i]`), sliceable again (`x[2..8][1..3]`), and storable
  in a `let`. Parameters may declare `&T[N]`; the restrict check compares
  ranges, so `f(x[0..64], x[64..128])` is accepted while `f(x, x[0..64])` and
  `f(x[0..4], x[2..6])` are rejected.
- Prefix indexing (`m[i]` gives the row pointer) to pass a sub-array to an
  array parameter.
- Whole arrays as arguments to array parameters, and scalar strides/extents
  as `usize` arguments to the helpers above.

Not expressible today (a runtime helper or a plain loop works around it):

- A strided, runtime-length or reshaped view: `x[a..b]` is contiguous and its
  bounds and length are compile-time constants. There is no alias with a
  different shape, and no assignment through a strided view (only helper
  functions write). The restrict check is best effort: a view bound to a `let`
  is traced back to its base array (and through nested bindings), but a view
  passed as a function parameter loses that provenance.
- Pointer arithmetic (`p + 1` is a type error), and `&m[i]` on a sub-array
  ("cannot take the address of an array") - use a slice instead.
- Broadcast as a zero-stride view at the language level; only a helper's
  stride argument can express it.
- In-place strided transforms over overlapping source and destination: the
  copy helpers do not check for overlap (use `xl_rt_move_f32` for shifts).

### libxl: the versioned library

`lib/xl.h` is the public header of the runtime library: it includes
`runtime/xl_runtime.h` (the whole runtime is header-only) and defines
`XL_VERSION_MAJOR`, `XL_VERSION_MINOR`, `XL_VERSION_PATCH`,
`XL_VERSION` (`major << 16 | minor << 8 | patch`) and `XL_VERSION_STRING`.
The static archive `libxl.a` carries the non-inline entry points
(`xl_version()`, `xl_version_string()`), built with:

```
python lib/build_libxl.py            # writes lib/build/libxl.a
gcc -I lib program.c lib/build/libxl.a -lm -o program
```

The build script uses only `gcc` and `ar` (no new dependency).

## 7. Compiler

```
python xeno-lang/xlc.py module.xl -o module.c --manifest module.json
gcc -std=c11 -O3 -mavx2 -mfma -ffast-math -fopenmp-simd \
    -I xeno-lang/runtime module.c driver.c -o bench.exe
```

The manifest lists every `@export` function with its arguments
(`name`, `base`, `dims`, `len`, `array`), its return type, and `module` (the
file stem that declared it); the benchmark driver is generated from it.

### SIMD codegen

A `for` loop is vectorized when its whole body is one recognized pattern:
a reduction (`acc += f(i)`), a running max (`if f(i) > m { m = f(i) }`) or a
store (`out[... + i] = f(i)`, `out[... + i] += f(i)`), where `f` is built from
element loads at `... + i`, scalars and elementwise ops (`+ - * /`, casts,
`fabs`, `round`, `clamp`, `min`, `max` are limited to the forms below). The
emitted C is guarded:

```c
#if defined(__AVX2__)      /* 8 f32 lanes */
...
#elif defined(__ARM_NEON)  /* 4 lanes (AArch64) */
...
#else                     /* the original scalar loop */
...
#endif
```

The vector loop is followed by the original scalar loop as its tail, so a
length that is not a multiple of the lane count stays exact. Notes:

- The NEON path is written for AArch64 (`vdivq_f32`, `vcvtq_*`); on ARMv7 the
  guard would still select it, so compile with an AArch64 target.
- `max`/`min` calls are not vectorized: the hardware max returns the second
  operand on a NaN while the C ternary used by the builtin has its own rule,
  and under `-ffast-math` NaN is outside the contract anyway.
- Reductions change the summation order (lane sums, then a horizontal fold).
  For `f32` that is within the benchmark tolerance; integer reductions are
  exact.
- A loop whose body mixes a store with a running reduction, or has several
  statements that depend on each other across iterations, is left scalar.

### GPU codegen (`xlc_gpu.py`, targets `wgsl` and `cuda`)

`python xlc_gpu.py module.xl --target wgsl|cuda -o module.wgsl|module.cu`
emits the `@export` kernels of a module as GPU kernels. With `--host`
(`--target cuda` only), it also emits an `xl_launch_<kernel>` host wrapper per
kernel (allocate, copy in, launch, synchronize, copy back, free; `0` on
success). An `@export` kernel is mapped in parallel only when every top-level
`for` loop can be proven independent and nothing outside those loops writes
memory:

- elementwise loop (writes indexed by the loop variable, no cross-iteration
  read of what it writes): emitted as a grid-stride loop
  (`i += blockDim.x * gridDim.x` in CUDA, `i += 64u * num_workgroups.x` in
  WGSL at `@workgroup_size(64)`);
- reduction (`s = s + e`, `m = m * e`, `if v > m { m = v }`, ... with a single
  accumulator declared outside the loop): per-thread partials plus a
  shared-memory / workgroup tree reduction, then the result is broadcast to
  every thread.

Otherwise the kernel keeps a single-thread form (`if (_gid.x > 0u) { return; }`
/ `if (blockIdx.x != 0 || threadIdx.x != 0) return;`) preceded by a comment
naming the reason, so a kernel is never silently raced. Reduction kernels must
be launched with exactly one block / one workgroup (stated in the generated
comment): there is no cross-block reduction. Non-`@export` functions are
emitted as device helpers and stay serial. The CUDA output is compiled as C++
against a shim in `tests/test_gpu_and_simd.py`; no GPU executes it in CI.

Errors in a single-file compile are `xlc: error: line:col: message`. When a
module graph is involved the file is named too: `xlc: error: file.xl:line:col:
message`, followed by the source line and a caret pointing at the failing
token or statement.

## 8. XL v2.0 Additions

- **Modular architecture**: `xlc.py` is a thin v2.0.0 façade over `xlc_core/{ast_nodes,lexer,parser,ir,checker,codegen_c,bindings,cli,certs,ed25519,wasm,superspear,paths,facts,propcheck,jit}.py`.
- **Dynamic array shapes**: function parameters may use `f32[n]` or `f32[m][n]` where `n`/`m` are read-only scalar `usize` parameters. Supported across C99 (with SIMD), freestanding 0-import WASM32, CUDA, and WGSL (`array<T>` storage buffers). Dynamic shapes are rejected inside `struct` fields and local `let` arrays (no VLAs). Pass `--bounds-check` to emit `xl_bounds_check` traps.
- **Capabilities, `--facts` receipts, and `@prop` testing (PR #60)**: `@no_alloc` and `@no_io` enforce zero heap allocation / zero I/O statically; `--facts` (available on `check`, `build`, and legacy mode) emits signed `xlc.facts.v1` JSON reports (`receipt_sha256`); `@prop` kernels run deterministic boundary + random trials with counterexample shrinking via `xlc test` or `--check-props` (`--prop-runs`, `--prop-seed`, `--prop-json`).
- **Exact Kulisch superaccumulators**: `@kulisch` supports `+=`, `-=`, `*=`, `/=`; `@kulisch("exact")` lowers dot-product loops to zero-malloc `xl_kulisch92_dot_f64` (92×48-bit limbs, 0 ULP `f64`) and `xl_kulisch32_dot_f32` (16×48-bit limbs, 0 ULP `f32`).
- **Signed `@certified` Bernstein proofs**: pure-stdlib RFC 8032 Ed25519 signing/verification (`xlc cert keygen|sign|verify`, `--cert-pubkey`, `--require-cert-sig`) with strict `schema` allowlisting and mandatory domain clamping + NaN propagation inside emitted C/CUDA/WGSL evaluators.
- **Algebraic Jewels builtins** (clean-room MIT from `bahira/xeno-algebraic-jewels`, Parts 1 & 2):
  - Mersenne-61 field $\mathbb{F}_{2^{61}-1}$: `add_m61`, `sub_m61`, `mul_m61`, `freivalds_matmul_m61`, `freivalds_matvec_m61`, `freivalds_bf16_matvec_m61`, `freivalds_conv1d_m61`, `freivalds_dist2_m61`, and `@verify_freivalds` on `i64`/`u64` 2D arrays (plus `>512` `malloc`/arena fallback and atomic nonces).
  - Exact reductions & statistics: `kulisch92_dot_f64`, `kulisch32_dot_f32`, `welford_mean_f32`, `welford_var_f32` (zero-malloc 16-limb mean + 92-limb centered variance; lazily emitted in freestanding 0-import WASM32 and CUDA).
  - Prefilters, sign-safe bounds & histogram softmax: `valuation_rbf_ucut`, `valuation_rbf_keep_f32` (0-mul IEEE-754 order-preserving cutoff, 0 false negatives; `xl_log_d` in C99/WASM, `+2u` pad in WGSL), `hist_logsumexp_u8`, `up_signsafe`, `down_signsafe`, `box_dot_ub`, `box_abs_lb`.
- **Developer tooling (`xlc.py` / `xlc_core/jit.py` / `editors/vscode/`)**: browser-safe dynamic `node:fs/promises` ES module loader, `skipped_exports` JSON + `stderr` warnings in `xlc build`, clean `if (cond)` / `while (cond)` C99 output (zero Clang `-Wparentheses-equality`), opt-in `--line-directives`, inline SHA-256-cached `xlc.jit` / `xlc.compile_and_load`, and `editors/vscode/` TextMate + `xl-lsp` extension.
- **GPU v2.0 (`xlc_gpu.py`)**: reuses `xlc_core.ir.LoopAnalyzer` (`52/63` void kernels parallelized in `bench/kernels.xl`), adds flattened 2D grid-stride (`elementwise_2d`), hoisted thread-private scratch arrays, sound non-zero reduction init, non-power-of-2 `blockDim.x` tree reduction, multi-warp `@warp_reduce(16)` folding, monomorphized generics, WGSL structs and scalar helpers, `--auto-2pass`, `--skip-non-void`, lazy CUDA Jewels device helpers, and strict `@certified` checks in CLI.
- **LSP (`xl_lsp.py`)**: `Checker.check_all()` multi-diagnostics, imported-error line mapping, stdlib `lib/` resolution, RFC 8089 URI parsing, UTF-16 positions, identifier-token `name_line`/`name_col` spans, scoped locals/params, unsaved import overlays, per-version cache, `references`/`rename`/`signatureHelp`/`formatting`/`codeAction`, 119/119 builtin hover docs, and `.` completion for `struct`, generic `view1d`/`view2d`, and typed `view1d_*`/`view2d_*` fields.

