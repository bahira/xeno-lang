# XL - Xeno-AI Language

[![CI](https://github.com/bahira/xeno-lang/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-lang/actions/workflows/ci.yml)

A small, statically shaped, AI-native language that compiles to C99.
XL makes tensor shapes part of the type system, exposes AI primitives as
builtins, and lets one backend specialize the same source for scalar or
AVX2+FMA targets.

This is **v0.1**: a real compiler, a real runtime, and a reproducible
50-kernel benchmark against C. It is not yet a production language.

## Quick start

```powershell
# compile a module
python xeno-lang\xlc.py xeno-lang\tests\smoke.xl -o smoke.c --manifest smoke.json

# compiler tests
python xeno-lang\tests\test_xlc.py

# full 50-kernel benchmark (builds C -O2, C native and XL variants)
python xeno-lang\bench\run_bench.py
```

Requirements verified here: Python 3.10, gcc 15.2 (MinGW-w64), Windows 11,
Intel i7-7660U (AVX2+FMA, 2C/4T). No cmake, ninja, clang or GPU needed.

## Layout

| Path | What |
|---|---|
| `xlc.py` | The compiler: lexer, parser, shape checker, C99 codegen |
| `runtime/xl_runtime.h` | Header-only runtime: math, bit reinterpretation, PRNG, SuperSpear primitives |
| `bench/kernels.xl` | The 50 benchmark kernels written in XL |
| `bench/cref.c` | The plain-C reference implementations |
| `bench/run_bench.py` | Driver generator, parity verifier, three-tier timing harness |
| `docs/LANGUAGE.md` | Language reference |
| `docs/PLAN.md` | Master plan and gates |
| `docs/DESIGN.md` | Design rationale and material integration |
| `docs/RESULTS_50.md` | Measured results (generated) |
| `docs/FASTSLOT_PASS.md` | Before/after report of the optimization pass |
| `docs/CODEX_AUDIT.md` | Which codex claims were verified, applied or rejected, and why |
| `bench/verify_codex.py` | Runnable check of the 24 machine-checkable codex claims |
| `docs/materials/` | Audits of the papers, SuperSpear, XENO-2765 and bahira repos |
| `tests/` | Compiler tests and a mini end-to-end benchmark |

## What v0.1 supports

- Scalar types `f32 f64 i8..i64 u8..u64 usize bool`, and flat row-major arrays
  of any rank with compile-time dimensions.
- Functions, constants, `let`, mutation, `for i in a..b`, `while`,
  `if/else if/else`, `return`, `break`, `continue`.
- Full arithmetic, comparison, logical and bitwise expressions, ternary,
  casts, indexing and sub-array slicing.
- Builtins for libm math, bit reinterpretation, PRNG, and SuperSpear-derived
  AI primitives (`mish`, `swiglu`, `normcdf`, `huber`, ...).
- `@export` functions with a generated JSON manifest for tooling.

## What v0.1 does not support (yet)

Structs, strings, heap allocation, generics over shapes, closures, modules,
exceptions, GPU targets, and automatic differentiation. Shapes are static;
there is no dynamic tensor. The XENO codec and the full XPv4 engine are not
yet language intrinsics - the benchmark includes hand-written XL versions of
XPv4 top-k retrieval and XENO-style BF16 packing instead.

## Honest benchmark framing

The primary comparison is XL (`-O3 -mavx2 -mfma -ffast-math`) against plain C
(`-O2`). A native C control (`-O3 -march=native -ffast-math`, vectorizer
disabled) is reported too. XL does not claim to beat optimized native C on
every kernel; `docs/RESULTS_50.md` reports every win and every loss.

Latest run on the machine above: 50/50 kernels faster than C `-O2` (geomean
7.85x), 48/50 faster than C native (geomean 6.63x), 0 parity failures. The two
kernels just behind native (`argmax_f32` 1.05x, `top_k_f32` 1.06x) are scalar
max scans within the +/-10-20% run-to-run noise of this laptop, not regressions.
