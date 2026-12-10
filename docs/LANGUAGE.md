# XL v0.1 - Xeno-AI Language reference

XL is a statically shaped, fast-math array language that compiles to C99.
Everything is a scalar or a flat row-major array. There is no heap, no struct,
no string, no closure, no exception.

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
- Declarations: `const name: type = const_expr`, `fn`, and `extern fn` (a C
  function declared elsewhere: emitted verbatim and callable directly).
- Attributes: `@export` (emits `xl_<name>` with external linkage and adds the
  function to the manifest), `@inline` (accepted, ignored). Any other
  attribute is a compile error.

## 2. Types

Scalars: `f32 f64 i8 i16 i32 i64 u8 u16 u32 u64 usize bool void`.

Arrays: `base[d0][d1]...` where every dimension is a compile-time constant
expression over `const` declarations. Arrays are row-major and flat in C.

```xl
fn gemv(y: f32[256], A: f32[256][256], x: f32[256]) -> void {
  for i in 0..256 {
    let acc: f32 = 0.0
    for k in 0..256 { acc += A[i, k] * x[k] }
    y[i] = acc
  }
}
```

- Parameters: arrays become `T *restrict`, scalars become `T`.
- `let` locals: scalars or fixed-size arrays. Locals are zero-initialized
  (`let t: f32[64]` gives sixty-four zeros; `let t: f32[64] = 1.0` fills 1.0;
  `let t: f32[4] = [1.0, 2.0, 3.0, 4.0]` initializes element by element).
- No array return. Mutate an out parameter instead.
- No global mutable state.

## 3. Statements

`let`, assignment (`= += -= *= /= %= &= |= ^= <<= >>=`), `for i in a..b`,
`while`, `if`/`else if`/`else`, `return`, `break`, `continue`, expression
statements.

`for i in a..b` is `i: usize`, ascending by one, `a` inclusive, `b` exclusive.
The bounds must be integers, the end bound is evaluated once, and the loop
variable is read-only.

## 4. Expressions

- Arithmetic `+ - * / %`, comparisons `== != < <= > >=`, logic `&& || !`,
  bitwise `& | ^ ~ << >>`, ternary `c ? a : b`.
- Calls to user functions and to builtins.
- Indexing `a[i]`, `m[i, j]`, `t[i, j, k]` (a prefix of the dimensions yields a
  sub-array pointer, which can be passed to a function).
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
| `softplus mish normcdf huber smoothstep smootherstep lorentz` | 1 | SuperSpear-derived f32 primitives |
| `swiglu(g, u)` | 2 | `u * silu(g)` |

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

## 6. Compiler

```
python xeno-lang/xlc.py module.xl -o module.c --manifest module.json
gcc -std=c11 -O3 -mavx2 -mfma -ffast-math -fopenmp-simd \
    -I xeno-lang/runtime module.c driver.c -o bench.exe
```

The manifest lists every `@export` function with its arguments
(`name`, `base`, `dims`, `len`, `array`) and return type; the benchmark driver
is generated from it.

Errors are reported as `xlc: error: line:col: message`, followed by the source
line and a caret pointing at the failing token or statement.
