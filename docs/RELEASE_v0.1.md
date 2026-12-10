# XL v0.1 - release notes

XL (Xeno-AI Language) is a small, statically shaped, AI-native language that
compiles to C99. Shapes are part of the type system, AI primitives are
builtins, and one backend specializes the same source for scalar or AVX2+FMA
targets.

## What is in v0.1

**Language.** Scalar types `f32 f64 i8..i64 u8..u64 usize bool str`, flat
row-major arrays of any rank with compile-time dimensions, functions,
constants, mutation, `for`/`while`/`if`, full arithmetic/comparison/logical/
bitwise expressions, ternary, casts, indexing and sub-array slicing, array
literals, `extern fn` declarations, structs and record types (nested records,
array fields, `&T` pointers, arrays of structs), heap allocation (`alloc`/
`free`, manual ownership) and strings, and `import name` to compile several
`.xl` files into one translation unit.

**Builtins.** libm math, bit reinterpretation, PRNG, and SuperSpear-derived AI
primitives (`mish`, `swiglu`, `normcdf`, `huber`, ...), in f32 and exact f64
forms.

**Runtime.** Header-only `runtime/xl_runtime.h`: math, clamping, string and
heap helpers, compensated accumulation (Neumaier/Kahan plus a fast-math-safe
accumulator), data movement and stride-aware tensor helpers.

**Tooling.** `xlc.py` (compiler + JSON manifest of `@export` kernels),
`bench/run_bench.py` (73-kernel benchmark against C `-O2`, C at equal flags,
C++, a hand-written AVX2 subset, a native control and XL, with per-element
parity, special-value parity, provenance and variance), `docs/site.py`
(static docs site), and 57 compiler/runtime/library tests.

## Measured (full run, 73 kernels, 15 trials, i7-7660U)

- Parity: 0 failures; special-value parity: 0 failures.
- vs C `-O2`: 71/73 win, geomean 5.75x.
- vs C at the same flags: 72/73 win, geomean 2.48x (the honest comparison).
- vs C++: 54/73 win, geomean 2.05x.
- vs hand-written AVX2 asm (3 kernels): 3/3, geomean 1.02x.
- vs C native control: 71/73 win, geomean 5.36x.

The median run-to-run spread is large on a 2-core laptop, so single ratios
are noisy - parity and the test suite are the proof.

## Known limits

Not yet supported: generics over shapes (in progress), closures, exceptions,
unions, a dynamic tensor, GPU targets, automatic differentiation, a module
system with qualified names (imports share one flat namespace), and a
first-class view/slice type. The XENO codec and the XPv4 engine are libraries
in progress, not language intrinsics. Use-after-free is only tracked linearly
inside a block. XL is not a production language yet.

## Install and run

Requirements: Python 3.10+, a C compiler (gcc verified on Windows/MinGW and
Linux), AVX2+FMA for the benchmark's timed flags.

```powershell
python xlc.py tests\smoke.xl -o smoke.c --manifest smoke.json
python tests\test_xlc.py
python bench\run_bench.py
python docs\site.py
```
