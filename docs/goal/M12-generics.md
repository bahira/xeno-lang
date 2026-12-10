# M12 - Generics over shapes (issue #3)

Status: done. Function shape-generics with monomorphization.

## Issue

> Kernels are fixed to a global N today.
> Acceptance: `fn f(x: f32[N])` with N as a function parameter; monomorphization
> in codegen; multi-arg shape unification with clear errors on mismatch.

## Syntax

```xl
fn sum<S: usize>(x: f32[S]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..S { acc += x[i] }
  return acc
}

@export
fn run(a: f32[4], b: f32[8]) -> f32 { return sum(a) + sum(b) }
```

- Shape parameters are declared after the function name: `fn f<S: usize, T: usize>(...)`.
- `usize` is the only accepted bound. These are compile-time dimensions, not
  type parameters (no type classes, no runtime generics, no variadic generics).
- `S` is usable as an array dimension (`f32[S]`, `f32[S][S]`), as a `usize`
  value in expressions (`S`, `0..S`), and in local types (`let t: f32[S]`).
- Generic structs are not implemented; the issue and its acceptance criteria
  are about functions (`fn f(x: f32[N])`).

## Implementation (xlc.py)

- AST: `Fn.generics: list[str]`; `parse_generics()` parses `<S: usize, ...>`.
  Dimensions stay ordinary expressions, so `f32[S]` needs no parser change.
- Checker:
  - Generic functions are registered in `Checker.gfns` instead of `fns`; their
    signature is not resolved at declaration time (it depends on `S`).
  - `Checker.genv` holds the active `S -> dimension` bindings. `eval_const`
    and `resolve` consult it, so dimensions, local array types and scalar uses
    of `S` all work; `_infer` types an `S` identifier as `usize`.
  - `infer_generic_call` unifies every argument against its parameter pattern
    (`_bind_generic`): the first occurrence binds `S`, later occurrences must
    match exactly (multi-arg/multi-dim unification). A mismatch reports
    `shape parameter S is 4 in one argument and 8 in b; all arguments must agree`.
  - Every parameter must be inferred from an argument, otherwise
    `cannot infer shape parameter 'S' from the arguments`.
  - A dimension that mentions a parameter but is not the bare parameter
    (`f32[2 * S]`) is rejected with a clear error.
  - `_instantiate` resolves the concrete signature, then checks the body with
    concrete dimensions (index bounds, local array sizes, return checks). The
    same instantiation is checked once; recursion with the same shape is
    allowed, recursion into a new shape is rejected (it would monomorphize
    forever).
  - Misuse errors: unknown `S` in a type (`unknown shape parameter or constant`),
    bad bound (`must be bounded by usize`), duplicate generic parameter,
    collision with a normal parameter, shadowing by `let`/`for`, and using a
    shape parameter as a type name.
- Codegen:
  - One C function per distinct shape: `xl_<fn>__gen_S4` (segments per
    parameter in declaration order, e.g. `xl_mm__gen_S4_K8`). The `__gen_`
    suffix is reserved; a user function colliding with a generated name is a
    compile error.
  - Instances are emitted in deterministic order (function declaration order,
    then sorted shape tuple), with forward declarations.
  - `Call.binds` recorded by the checker selects the specialization at the
    call site.
  - The body is re-checked before each specialization is emitted, so the AST
    annotations (`ty`) match that shape (needed when one body has several
    instantiations).
  - `@export` on a generic function exports one symbol per shape and adds one
    manifest entry per shape (`dot__gen_S4`, ...), so the benchmark driver can
    address each specialization.

## Tests

`tests/test_generics.py` (15 tests): two instantiations codegen, dedup of the
same shape, 2-D/multi-arg unification, local arrays sized by `S`, `S` as a
value, shape mismatch, unknown/uninferable parameter, bad bound, duplicate
parameter, parameter collision, non-bare dimension, same-shape recursion,
exported-generic manifest, and a gcc end-to-end run.

Results: `test_generics.py` 15/15 OK, `test_xlc.py` 57/57 OK (72 total).

## Limitations / residual risk

- Generic structs are not supported (only functions).
- A dimension must be the bare parameter; `f32[2 * S]` is rejected rather than
  solved by symbolic unification.
- An uninstantiated generic function is never checked (no code emitted). This
  is intentional (no concrete shape to check against) but means dead generic
  code can hide errors until it is called.
- Monomorphization is compile-time and unbounded in count: a program calling a
  generic at many shapes produces many C functions. There is no cap; shapes
  come from static types, so the set is finite per program.
- Specialization names encode shape values only, not pointer/struct bases; two
  instantiations of the same function always have the same parameter bases, so
  the name is unique.
