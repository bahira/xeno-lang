# XL v0.1 compiler audit - `xlc.py` and `runtime/xl_runtime.h`

Machine: Windows 11, Python 3.10, gcc 15.2 (MinGW-w64).
Scope: the compiler side only (lexer, parser, checker, codegen, driver) plus the
header-only runtime. No tracked file was modified.
Method: read `xlc.py` (1168 lines) and `runtime/xl_runtime.h` (90 lines), then
probed the compiler with ~160 small XL programs. For each accepted program the
generated C was compiled with
`gcc -std=c11 -O2 -Wall -Wextra -Werror -I runtime -fsyntax-only`, so every
"the C fails" claim below is a real gcc diagnostic, not a guess. Probe scripts
live in `%TEMP%\opencode\probe{1..5}.py`.

Legend for size: **small** = a local check of a few lines, **medium** = a new
pass / data structure of tens of lines, **large** = a new language subsystem.

Test suite status: `python tests\test_xlc.py` -> `Ran 7 tests ... OK`.
(PowerShell reports a nonzero wrapper exit code because unittest's banner goes
to stderr, but the unittest result is OK.)

---

## A. Heap allocation and strings

### G-C1 - There is no heap, no allocator and no pointer type
**Evidence:** `xlc.py:35-38` (`BASE_TYPES` has only scalars), `xlc.py:1074-1114`
(`Codegen.call` knows only math builtins and `xl_*` helpers - no allocator).
`docs/LANGUAGE.md:4-5` states it explicitly.
**Impact:** every buffer must be a compile-time-sized local or parameter. A
kernel that needs a size known only at run time (`let buf: f32[n]` with `n` a
parameter) cannot be written; there is no way to return or grow data.
**Fix size:** large. New type kind (`TypeRef.base` pointer/owned), a runtime
allocator in `xl_runtime.h`, ownership rules in `Checker`, and `param_decl` /
`gen_stmt` changes.

### G-C2 - No string or char type, no string literals
**Evidence:** the lexer has no quote handling; `xlc.py:119` raises
`unexpected character '"'`. `BASE_TYPES` (`xlc.py:35-38`) has no `char`/`str`.
**Impact:** `let s: u8[3] = "abc"` fails with `line 2: unexpected character '"'`.
There is no way to name a kernel, print, or store text.
**Fix size:** large (lexer token, a string type or `u8[]` literal, codegen).

### G-C3 - No array/aggregate literals
**Evidence:** `Parser.parse_primary` (`xlc.py:545-567`) handles only numbers,
identifiers, bools, casts and `( )`. `[` is only consumed as a postfix index
(`xlc.py:536-541`).
**Impact:** `let t: f32[N] = [1.0, 2.0, 3.0]` fails with
`unexpected token '['`; the only initializers are a scalar fill or a copy from
another array (`xlc.py:935-945`).
**Fix size:** medium (`parse_primary` + a `Let` codegen branch + checker element
type unification).

### G-C4 - Shapes are fully static; there is no dynamic tensor
**Evidence:** `Checker.resolve` (`xlc.py:624-633`) evaluates every dim with
`eval_const`, which only accepts numbers, const names, unary minus and
`+ - * / %` (`xlc.py:604-622`).
**Impact:** `fn f(n: usize, a: f32[n])` fails with `unknown constant 'n'`.
Rows of a ragged matrix, variable sequence lengths, etc. are impossible.
**Fix size:** large (same machinery as G-C7).

---

## B. Structs / record types

### G-C5 - No struct, enum, union or record declarations
**Evidence:** `Parser.parse` (`xlc.py:339-346`) accepts only `const` and `fn`.
`parse_type` (`xlc.py:391-398`) is `ident` + `[expr]` dims; `Type` (`xlc.py:134-151`)
is `base + dims` only.
**Impact:** `struct S { x: f32 }` fails with `expected 'fn', got 'struct'`.
Kernels cannot group related values (e.g. a layer's weights + bias + shape).
**Fix size:** large. New AST nodes, a nominal type table in `Checker.fns`, field
layout in `Codegen.ctype`, and a member-access path in `parse_postfix`.

### G-C6 - No field access, tuples or multiple return values
**Evidence:** `parse_postfix` (`xlc.py:523-543`) only loops on `(` and `[`; the
`.` token exists in `PUNCT` (`xlc.py:27`) but is never consumed by the parser.
`Checker.check_stmt` `Return` (`xlc.py:727-736`) rejects arrays and only checks
one expression.
**Impact:** even if a struct existed, `s.x` would be a parse error. A function
cannot return `(status, value)`; the only way out is a mutable out-parameter.
**Fix size:** medium once G-C5 exists (`parse_postfix` + `infer` + `expr`).

---

## C. Generics over shapes

### G-C7 - Array dimensions cannot depend on function parameters
**Evidence:** `Checker.resolve` (`xlc.py:624-633`) looks dims up in
`self.consts` only; `check_fn` (`xlc.py:650-660`) resolves parameter types before
building `env`.
**Impact:** the canonical generic kernel
`fn dot(n: usize, a: f32[n], b: f32[n]) -> f32` fails with
`unknown constant 'n'`. Every kernel is locked to one global `const N`, so the
same source cannot serve two sizes without editing the file.
**Fix size:** large. `Type` would need symbolic dims (e.g. `Dim = int | str`),
`resolve` would need a shape environment, and `infer_call` would need to bind
`n` from the argument dims.

### G-C8 - No unification across several arguments
**Evidence:** `Checker.infer_call` (`xlc.py:802-813`) compares each argument to
the already-fixed parameter type with exact equality
(`at.dims != pt.dims or at.base != pt.base`).
**Impact:** `fn g(a: f32[N], b: f32[N])` called as `g(x, y)` with `f32[N]` and
`f32[8]` fails (`g(b): expected f32[4], got f32[8]`) - correct - but there is no
way to express "both args have the same unknown M". Two shapes can never be
equated across arguments; the checker can only reject, never infer.
**Fix size:** medium (unification variables + a substitution map in `Checker`).

### G-C9 - Builtins are not shape-polymorphic
**Evidence:** `xlc.py:814-818` rejects any array argument to `sqrt`, `exp`,
`mish`, ... (`if at.is_array: raise XLError`).
**Impact:** `sqrt(x)` on `f32[N]` fails; the user must write
`for i in 0..N { y[i] = sqrt(x[i]) }` by hand for every elementwise op. This is
the main ergonomic cost of "generics over shapes" in the builtin set.
**Fix size:** medium (elementwise lowering in `Codegen.call` over the argument
shape + a broadcast rule).

### G-C10 - No generic type parameters / monomorphization
**Evidence:** `Fn` (`xlc.py:284-291`) has only `params` and `ret`; there is no
type-parameter list, and `Checker.fns` (`xlc.py:601`) stores one concrete
signature per name.
**Impact:** you cannot write `fn max_of<T>(a: T, b: T) -> T`; each numeric type
needs its own copy of the function.
**Fix size:** large (a monomorphization pass before `Codegen`).

---

## D. Modules / multiple files

### G-C11 - Single file only, no import/use/module system
**Evidence:** `Parser.parse` (`xlc.py:339-346`) accepts only top-level `const`
and `fn`; `import other` fails with `expected 'fn', got 'import'`.
**Impact:** one 1000-line file per program, no namespaces, no sharing of helper
kernels between programs except copy-paste.
**Fix size:** large (a module resolver, an import AST node, and a symbol table
keyed by module).

### G-C12 - No separate compilation, linking or header emission
**Evidence:** `compile_source` (`xlc.py:1121-1142`) returns one C string;
`main` (`xlc.py:1145-1163`) takes exactly one `input` and writes one `.c` file.
There is no `-c` mode, no `.h` generation and no object linking.
**Impact:** two XL modules cannot call each other: there is no declaration of
`xl_foo` in a header the other module could include. Every build recompiles the
whole program.
**Fix size:** large (per-function prototype emission, name mangling, a link
step in the driver).

### G-C13 - No `extern` / FFI declarations
**Evidence:** `Codegen.call` (`xlc.py:1074-1114`) can only reach the builtins it
hard-codes; there is no syntax for declaring an external C symbol.
**Impact:** an XL program cannot call libc, a BLAS routine or a user C library
except through the fixed builtin list. The runtime header itself is not
reachable from XL source.
**Fix size:** medium (an `extern fn` declaration + a `Codegen.call` branch that
emits the C name verbatim).

---

## E. Error messages with source spans

### G-C14 - Tokens carry a line only: no column, no span, no caret, no filename
**Evidence:** `Tok` (`xlc.py:48-53`) is `kind, val, line`. `XLError`
(`xlc.py:55-56`) is a bare `Exception`. `Parser.expect` (`xlc.py:324-330`)
formats `line {tok.line}: expected {val!r}, got {tok.val!r}`.
**Impact:** the user gets `line 5: expected identifier, got '->'` with no column
and no source line, so on a dense one-line expression they must count tokens by
hand. No editor can jump to the error.
**Fix size:** medium (add `col` to `Tok`, thread a source buffer into
`XLError`, render `file:line:col` plus the line and a `^` marker in `main`).

### G-C15 - Checker errors often have no position at all
**Evidence:** `Checker.resolve` (`xlc.py:626`) raises
`unknown type {tr.base!r}`; `eval_const` (`xlc.py:609`) raises
`unknown constant {e.name!r}`; `infer` (`xlc.py:755`) raises
`unknown identifier {e.name!r}`. None of these know a line.
**Impact:** `fn f(n: usize, a: f32[n])` prints only `unknown constant 'n'` -
no file, no line. In a multi-function module the user must search.
**Fix size:** medium (attach `line` to AST nodes and use it in every
`XLError`).

### G-C16 - Internal Python exceptions leak instead of diagnostics
**Evidence:** `eval_const` (`xlc.py:614-619`) builds a dict with only
`+ - * / %`, so `1 << 10` raises `KeyError: '<<'` and `1 < 2` raises
`KeyError: '<'`. `eval_const` line 606 calls `float(e.raw)` whenever the text
contains `e`, so `const N: usize = 0xE` raises
`ValueError: could not convert string to float: '0xE'`. `Codegen.is_zero`
(`xlc.py:1019-1020`) does `float(e.raw)`, so `let t: f32[N] = 0x0` raises
`ValueError: could not convert string to float: '0x0'`.
**Impact:** the user sees a Python traceback, not `xlc: error: ...`. Three
common XL spellings (hex with an `e` digit, shifts, comparisons in a const
dimension) crash the compiler.
**Fix size:** small (make `eval_const` total over the AST, parse hex
correctly, and wrap the driver in a catch-all that reports an internal error).

### G-C17 - The driver only catches `XLError`
**Evidence:** `main` (`xlc.py:1151-1157`) catches `xlc.XLError` only. A missing
input file raises `FileNotFoundError`; G-C16's errors escape as tracebacks.
**Impact:** `python xlc.py nope.xl -o nope.c` prints a traceback instead of
`xlc: error: cannot open nope.xl`.
**Fix size:** small (`OSError` + a defensive `except Exception` in `main`).

---

## F. Checker soundness holes

### G-C18 - `let` array initialization ignores dimensions and element type (memory over-read)  [CRITICAL]
**Evidence:** `xlc.py:685-687`:
```python
if t.is_array:
    if not et.is_array and not is_num(et):
        raise XLError(f"let {s.name}: expected array or scalar fill")
```
It never compares `et.dims` to `t.dims` or `et.base` to `t.base`. Codegen then
emits `memcpy` of the destination size (`xlc.py:936-938`):
```python
self.emit(f"{self.ctype(t)} {s.name}[{t.flat}];")
self.emit(f"memcpy({s.name}, {self.expr(s.expr)}, sizeof({s.name}));")
```
Verified: `fn f(x: f32[2]) -> f32 { let t: f32[4] = x; return t[0] }` compiles
to `float t[4]; memcpy(t, x, sizeof(t));` - a 16-byte read from an 8-byte
parameter (out-of-bounds read). `let t: f32[4] = b` with `b: i32[4]` silently
reinterprets integer bits as floats.
**Impact:** buffer over-read and silent type punning, both accepted by the
checker and clean under gcc.
**Fix size:** small (compare `et.dims == t.dims and et.base == t.base`, allow
only the documented scalar fill).

### G-C19 - Scalar `let`/assignment from an array is not rejected
**Evidence:** the `Let` check (`xlc.py:680-691`) only guards arrays when the
declared type `t.is_array`; for a scalar target it accepts any `et`.
**Impact:** `let s: f32 = x` with `x: f32[N]` compiles to `float s = x;`
(gcc: `incompatible types when initializing type 'float' using type 'float *'`).
`let s: f32 = 0.0; s = x` fails the same way.
**Fix size:** small (one `if et.is_array: raise` in the scalar branch).

### G-C20 - `returns()` is unsound: it accepts a function that can fall off the end
**Evidence:** `xlc.py:662-673`:
```python
if isinstance(s, If):
    if s.otherwise is not None:
        o = s.otherwise
        if isinstance(o, Block) and self.returns(o):
            return True
```
It returns `True` if the *else* branch returns, without checking that the
*then* branch does too.
**Impact:** `fn f(x: f32) -> f32 { if x > 0.0 { let y: f32 = 1.0 } else { return 2.0 } }`
is accepted; for `x > 0` the C function falls off the end of a non-void
function - undefined behaviour, garbage return value.
**Fix size:** small (return the conjunction of both branches, and of every
statement path).

### G-C21 - Return value type is not checked against the declared type
**Evidence:** `xlc.py:727-736` only rejects arrays and void/non-void
mismatches; it never compares `t` to `self.current_ret`.
**Impact:** `fn f() -> u8 { return 1000 }` silently truncates; `fn f() -> f32 { return g() }`
with `g() -> void` is accepted and then gcc rejects
`void value not ignored as it ought to be`.
**Fix size:** small (numeric-compatible check like the assignment one).

### G-C22 - Scalar argument types are not checked at call sites
**Evidence:** `infer_call` (`xlc.py:806-812`) checks arrays exactly, but for a
scalar parameter it only rejects array arguments:
```python
elif at.is_array:
    raise XLError(f"{e.name}({pname}): expected scalar, got {at}")
```
**Impact:** `fn g(x: i32) -> i32` called as `g(x)` with `x: f32` is accepted
and gcc inserts an implicit float->int conversion (surprising rounding), not an
error. Passing a `bool` where a pointer-like type is expected would be worse
once more types exist.
**Fix size:** small (numeric-compatible check).

### G-C23 - Assignment targets are not checked to be lvalues
**Evidence:** `check_stmt` `Assign` (`xlc.py:699-706`) only compares types.
**Impact:** `N = 5` for a const emits `4 = 5;` (`lvalue required`); `g(x) = 1.0`
emits `xl_g(x) = 1.0f;` (`lvalue required`). Both are checker-accepted.
**Fix size:** small (target must be `Ident` bound in `env`, or `Index` of one).

### G-C24 - No redeclaration / scope-collision check
**Evidence:** `env[s.name] = t` overwrites silently (`xlc.py:690`, `697`);
codegen does the same (`xlc.py:934`).
**Impact:** `let a: f32 = 1.0; let a: f32 = 2.0` emits two `float a` in one
block (`redefinition of 'a'`); `fn f(x: f32) { let x: f32 = 1.0 }` emits
`'x' redeclared as different kind of symbol`.
**Fix size:** small (reject a `let` whose name already exists in the current
scope).

### G-C25 - XL and C keywords are accepted as identifiers
**Evidence:** the lexer emits keywords as ordinary `id` tokens
(`xlc.py:82-87`), and `expect_id` (`xlc.py:332-337`) accepts any `id`.
**Impact:** `let if: f32 = 1.0` is accepted and emits `float if = 1.0f;`
(gcc: `expected identifier or '(' before 'if'`). The same happens for C-only
keywords (`int`, `float`, `return`, `static`, ...) which are not in
`KEYWORDS` (`xlc.py:30-33`).
**Fix size:** small (reject `KEYWORDS` plus a C keyword set in `expect_id`, or
mangle names).

### G-C26 - User function names can collide with runtime symbols
**Evidence:** codegen always prefixes `xl_` (`xlc.py:904`, `918`), and the
runtime already defines `xl_clamp` (macro, `xl_runtime.h:39`), `xl_popcount`
(`:36`), `xl_exp_fast` (`:65`), `xl_mish`, etc.
**Impact:** `fn clamp(...)` emits `float xl_clamp(...)`, which collides with
the macro (`expected identifier or '(' before 'float'`). `fn popcount(...)`
and `fn exp_fast(...)` give `redefinition of 'xl_popcount'` /
`redefinition of 'xl_exp_fast'`.
**Fix size:** small-medium (reserve the runtime names, or mangle with a
per-module prefix).

### G-C27 - `break` / `continue` outside a loop are accepted
**Evidence:** `check_stmt` (`xlc.py:737-738`) returns immediately for
`Break`/`Continue`; there is no loop-depth state.
**Impact:** `fn f() -> void { break }` is accepted and emits a bare
`break;` (`break statement not within loop or switch`).
**Fix size:** small (a loop-depth counter in `Checker`).

### G-C28 - Float indices are accepted
**Evidence:** `xlc.py:792`:
```python
if it.is_array or not (is_int(it) or it.base in ("f32", "f64")):
    raise XLError("index must be an integer")
```
**Impact:** `a[1.5]` is accepted and emits `(a)[1.5f];`
(`array subscript is not an integer`).
**Fix size:** small (drop the float allowance).

### G-C29 - Arrays are accepted by scalar-only builtins
**Evidence:** the `min`/`max` branch (`xlc.py:833-840`), `select`
(`841-847`), `bits_f32` (`848-852`), `from_bits_f32` (`853-857`), `lcg_next`
(`858-862`) and `popcount` (`863-867`) infer args but never check `is_array`.
**Impact:** `let z: f32[N] = min(x, y)` emits
`z[_i1] = ((x) < (y) ? (x) : (y))` - pointer comparison assigned to float
(`incompatible types when assigning to type 'float' from type 'float *'`).
`bits_f32(x)` on an array emits `xl_bits_f32(x)`
(`incompatible type for argument 1`).
**Fix size:** small (one shared `require_scalar` helper).

### G-C30 - `void` is accepted as a value, parameter and local type
**Evidence:** `BASE_TYPES` includes `void` (`xlc.py:37`); `check_stmt`
`Let` (`xlc.py:680-698`) and `Return` (`727-736`) never reject a `void`
operand or local. `let x = g()` with `g() -> void` is accepted (line 694).
**Impact:** `let v: void` emits `void v = 0;`; `fn f(v: void)` emits
`void xl_f(void v)`; `fn f() -> f32 { return g() }` (g void) emits
`return xl_g();` - all rejected by gcc.
**Fix size:** small (reject `void` outside the return position).

### G-C31 - Compound assignment operator is not type-checked
**Evidence:** `xlc.py:699-706` compares only base types.
**Impact:** `x %= 2.0` on `f32` emits `x %= 2.0f;`
(`invalid operands to binary %`); `x &= 2.0` fails the same way.
**Fix size:** small (operator/operand table).

### G-C32 - Binary operator/operand combinations are not checked
**Evidence:** `infer` `Bin` (`xlc.py:764-774`) only rejects arrays; it never
validates that `%`, `&`, `|`, `^`, `<<`, `>>` get integers, or that `+` is not
applied to `bool`.
**Impact:** `f32 % f32` and `f32 & f32` are accepted (`return (x % 2.0f);`) and
then rejected by gcc; `bool + bool` is accepted and silently promotes to
`int` before being converted back to `bool`.
**Fix size:** small (same operator table as G-C31).

### G-C33 - Conditions are not required to be bool/scalar
**Evidence:** `While` (`xlc.py:714-715`), `If` (`718-719`) and `Ternary`
(`775-776`) only call `infer` on the condition.
**Impact:** `if a { }` with `a: f32[N]` compiles to `if (a)` - a pointer test
that is always true; `while a` loops forever. No diagnostic.
**Fix size:** small (require `bool` or scalar, reject arrays).

### G-C34 - `restrict` parameters may alias (undefined behaviour)
**Evidence:** `param_decl` (`xlc.py:890-893`) marks every array parameter
`restrict`; `Codegen.call` (`xlc.py:1077-1078`) passes arguments through with
no alias check.
**Impact:** `fn g(a: f32[N], b: f32[N])` called as `g(x, x)` is accepted;
gcc reports `passing argument 1 to 'restrict'-qualified parameter aliases with
argument 2`, and under `-O3` the compiler may assume no alias and produce wrong
results. `relu(out, x)` with `out == x` is the same trap.
**Fix size:** medium (drop `restrict`, or add an alias analysis in the checker;
the simplest correct fix is to not emit `restrict`).

### G-C35 - No bounds check for constant indices; negative indices accepted
**Evidence:** `infer` `Index` (`xlc.py:784-794`) only checks the index *type*.
**Impact:** `a[4]` on `f32[4]` is accepted (out-of-bounds read); `a[-1]` is
accepted and emits `(a)[(-1)]` (reads before the buffer).
**Fix size:** small (when the index is a `Num` and the dim is constant, check
`0 <= i < dim`).

### G-C36 - Index expressions are not normalized to `usize`
**Evidence:** `xlc.py:792` accepts any integer type; `index_parts`
(`xlc.py:1056-1072`) emits the index expression verbatim.
**Impact:** `fn f(a: f32[N], k: i64)` emits `(a)[k]`; a negative `k` is a
negative offset (UB). `i8` indices are sign-extended inconsistently.
**Fix size:** small (emit `(size_t)(idx)` and reject signed negative constants).

### G-C37 - `for` semantics are loose
**Evidence:** `xlc.py:956-958`:
```python
self.emit(f"for (size_t {v} = (size_t)({self.expr(s.start)}); {v} < (size_t)({self.expr(s.end)}); ++{v}) {{")
```
The loop variable is a normal mutable `size_t`, and `s.end` is re-emitted
inside the condition, so it is re-evaluated on every iteration.
**Impact:** (a) `for i in 0..N { i = 2 }` compiles - the user can corrupt the
loop; (b) `for i in 0..n()` calls `n()` every iteration (side effects repeat,
and it is slower); (c) `for i in 0.5..2.5` silently truncates to `0..2`;
(d) `for i in N..0` emits `i < 0u` (gcc: `comparison of unsigned expression
in '< 0' is always false`).
**Fix size:** small (hoist `end` into a temporary, make the variable
read-only, require integer bounds).

### G-C38 - Const evaluation loses type and precision; duplicate consts silently override
**Evidence:** `self.consts: dict[str, int] = {}` (`xlc.py:600`); line 606
truncates floats with `int(float(e.raw))`; the const loop
(`xlc.py:636-638`) writes into the dict without a duplicate check.
**Impact:** `const PI: f32 = 3.14159` becomes `3` - `x * PI` emits `(x * 3)`.
`const N: usize = 4.9` becomes 4. `const N = 4; const N = 8` silently keeps 8.
A `bool` const (`const B: bool = true`) raises `constant expression required`.
**Fix size:** small-medium (store typed const values, reject duplicates,
reject non-integer dims).

### G-C39 - Const evaluation silently ignores `~` and `!`
**Evidence:** `xlc.py:611-613`:
```python
if isinstance(e, Un):
    v = self.eval_const(e.expr)
    return -v if e.op == "-" else v
```
**Impact:** `const N: usize = ~5` yields 5 (should be -6), `!5` yields 5
(should be 0). A dimension written that way is silently wrong.
**Fix size:** small.

### G-C40 - Consts cannot forward-reference
**Evidence:** the const loop (`xlc.py:636-638`) evaluates in source order.
**Impact:** `const A: usize = B; const B: usize = 4` fails with
`unknown constant 'B'`; declarations must be topologically sorted by hand.
**Fix size:** small-medium (iterate to a fixed point, or build a dependency
graph).

---

## G. Codegen bugs

### G-C41 - Hex literals containing the letter `e` are silently miscompiled
**Evidence:** `infer` `Num` (`xlc.py:745-746`) treats any literal whose text
contains `e` as a float; `expr` `Num` (`xlc.py:1023-1026`) then appends the `f`
suffix. Verified: `return 0x1e` emits `return 0x1ef;` (30 -> 495), and
`f32(0xFE)` emits `((float)(0xFEf))` (254 -> 4079).
**Impact:** silent wrong numeric constants - the worst kind of bug, no
diagnostic at all.
**Fix size:** small (classify hex separately in `infer` and `expr`).

### G-C42 - f64 arguments to SuperSpear/fast builtins are silently narrowed
**Evidence:** `Codegen.call` (`xlc.py:1096-1099`) emits `xl_mish`, `xl_exp_fast`,
... which are `float`-only (`xl_runtime.h:46-88`), while the checker
(`xlc.py:814-832`) returns `f64` when any argument is f64.
**Impact:** `fn f(x: f64) -> f64 { return mish(x) }` compiles to
`return xl_mish(x);` - the double is truncated to float, losing ~29 bits of
precision, while the declared type says f64.
**Fix size:** small (either reject f64 for these builtins, or add `_d`
variants in the runtime).

### G-C43 - Builtin result type ignores arguments after the first
**Evidence:** the checker promotes to `f64` if *any* argument is f64
(`xlc.py:830-832`), but codegen picks the suffix from `args[0]` only
(`xlc.py:1087-1090`).
**Impact:** `pow(x: f32, y: f64)` is typed `f64` but emits `powf(x, y)` -
computed in single precision, then widened.
**Fix size:** small (derive the suffix from the promoted type).

### G-C44 - `XL_EXPORT` is defined but never emitted
**Evidence:** `xl_runtime.h:20-26` defines `XL_EXPORT`; codegen uses
`quals = "" if "export" in d.attrs else "static inline "` (`xlc.py:903`,
`917`) and never emits `XL_EXPORT`.
**Impact:** on Linux with `-fvisibility=hidden` (common for shared libraries)
the exported kernels disappear from the symbol table despite `@export` and the
manifest.
**Fix size:** small (emit `XL_EXPORT` for exported functions).

### G-C45 - Array fill evaluates the initializer once per element
**Evidence:** `xlc.py:941-943`:
```python
self.emit(f"for (size_t {k} = 0; {k} < {t.flat}; ++{k}) {s.name}[{k}] = {self.expr(s.expr)};")
```
**Impact:** `let t: f32[N] = g(x)` calls `g` N times. If `g` writes an out
parameter or advances a PRNG seed, the result differs from the obvious
"evaluate once, fill" semantics.
**Fix size:** small (hoist the expression into a temporary).

### G-C46 - Generated temporaries can collide with user identifiers
**Evidence:** `self.tmp += 1; k = f"_i{self.tmp}"` (`xlc.py:941-942`).
**Impact:** a user variable named `_i1` in the same scope produces a C
redeclaration.
**Fix size:** small (use a prefix that cannot be a user identifier, or check
the scope).

---

## H. Runtime (`xl_runtime.h`)

### G-C47 - `xl_popcount` is GCC/Clang-only and truncates u64
**Evidence:** `xl_runtime.h:36`:
```c
static inline int xl_popcount(uint32_t x) { return __builtin_popcount(x); }
```
**Impact:** (a) `popcount(x)` with `x: u64` is accepted (checker
`xlc.py:863-867` infers it but does not check the type) and silently truncates
to 32 bits - wrong count for any value above 2^32; (b) `__builtin_popcount`
does not exist on MSVC, so the runtime is not portable to `cl.exe`.
**Fix size:** small (take `uint64_t`, use `__builtin_popcountll` with a
portable fallback).

### G-C48 - `xl_clamp` is a macro that double-evaluates its arguments
**Evidence:** `xl_runtime.h:39`:
```c
#define xl_clamp(x, lo, hi) ((x) < (lo) ? (lo) : ((x) > (hi) ? (hi) : (x)))
```
**Impact:** `clamp(f(a), lo, hi)` calls `f` up to three times. With out-param
side effects the result is wrong; with a random source it is unpredictable.
(The docs warn about `min`/`max` but not `clamp`.)
**Fix size:** small (a `static inline` function on floats, or `_Generic`).

### G-C49 - Common math builtins are missing
**Evidence:** `MATH1`/`MATH2`/`MATH3` (`xlc.py:574-579`) cover
`sqrt..fabs, pow..copysign, fma, clamp` but not `abs`, `trunc`, `sinh`, `cosh`,
`asin`, `acos`, `expm1`, `log1p`, `erfc`.
**Impact:** the user must write `x < 0 ? -x : x` for `abs`, and has no way to
call `sinh` at all except a cast trick.
**Fix size:** small (extend the sets and add the `xl_*` wrappers).

### G-C50 - No f64 versions of the SuperSpear / fast primitives
**Evidence:** `xl_runtime.h:46-88` declares every activation as `float`.
**Impact:** combined with G-C42, f64 users silently lose precision; there is
no exact-double `mish`, `swiglu`, `exp_fast`.
**Fix size:** small-medium (templated or `_d` duplicates).

---

## I. Parser / lexer

### G-C51 - No newline sensitivity: `return` on its own line swallows the next expression
**Evidence:** `xlc.py:436-441`:
```python
if self.at("return"):
    self.expect("return")
    expr = None
    if not self.at("}"):
        expr = self.parse_expr()
```
**Impact:** in a void function
`return` followed by `exp(x)` on the next line is parsed as `return exp(x)` and
fails with `return with value in void function`; in a non-void function it
silently returns the following expression. Statements are supposed to be
whitespace-separated (`docs/LANGUAGE.md:23`), so this is surprising.
**Fix size:** small-medium (track newlines in tokens, or require `;` after
`return` with no value).

### G-C52 - Unknown attributes are silently ignored
**Evidence:** `parse_attrs` (`xlc.py:357-370`) stores any `@name`; codegen
only tests `"export"` (`xlc.py:903`) and `docs/LANGUAGE.md:27` says `@inline`
is ignored.
**Impact:** a typo like `@exprot` compiles happily but the function is not
exported and not in the manifest - a silent behaviour change.
**Fix size:** small (a whitelist in `parse_attrs`).

---

## J. Test coverage

`python tests\test_xlc.py` runs 7 tests (`test_xlc.py:20-111`), all passing:

| Test | What it actually checks |
|---|---|
| `test_dot` | the signature string and `manifest[0]` name/len |
| `test_bitwise_and_hex` | only that `"0xFFFF"` and `"^"` are substrings of the C |
| `test_2d_index` | the substring `(m)[(i)*8 + 0]` |
| `test_local_array_and_ternary` | the substring `float t[4] = {0};` |
| `test_array_copy` | the substring `memcpy(t, x, sizeof(t));` |
| `test_shape_error` | one shape mismatch raises `XLError` |
| `test_end_to_end_gcc` | `dot` compiles with gcc `-Werror` (does not run it) |

**Not covered at all:**
- Executing generated code - the end-to-end test only compiles; no kernel is
  ever run, so a wrong constant (G-C41) or a wrong index would pass.
- The runtime: `tests/test_runtime.c` is never invoked by `test_xlc.py` (it
  needs a separate gcc command), so `xl_exp_fast`, `xl_mish`, `xl_clamp`, ...
  are untested in the suite.
- Every checker hole in section F (array-copy shape G-C18, `returns` G-C20,
  lvalue G-C23, keywords G-C25, `void` G-C30, ...).
- Const evaluation (G-C16, G-C38, G-C39, G-C40).
- Error messages / spans (section E) - no test asserts the text or position.
- f64, bool, void, casts, `while`, `break`, `continue`, recursion, subarray
  passing, 3D indexing, `min`/`max`/`select`, bit reinterpretation, the
  manifest JSON content, the CLI, or multiple files.
- Negative tests beyond the single shape mismatch.

**Fix size:** medium (a table-driven test that compiles and *runs* each
snippet, plus a negative-test table asserting `XLError`).

---

## Top 5 gaps ranked by impact / effort

1. **G-C18 - `let` array copy ignores shape and base (memory over-read).**
   Critical memory-safety bug, accepted silently, fix is a few lines in
   `check_stmt`. Highest ratio.
2. **G-C41 - hex literals with an `e` digit are miscompiled (`0x1e` -> `0x1ef`).**
   Silent wrong numbers, tiny fix in `infer`/`expr`.
3. **G-C16 - const evaluation crashes with Python tracebacks
   (`1 << 10`, `0xE`, `0x0` initializer).** Common spellings crash the
   compiler; a total `eval_const` fixes it.
4. **G-C20 - `returns()` accepts a function that falls off the end
   (undefined behaviour).** Small fix, real UB today.
5. **G-C23/G-C25/G-C30/G-C24 - the "checker accepts, gcc rejects" family
   (non-lvalue assignment, keyword identifiers, `void` values,
   redeclaration).** Each is a few lines, together they are the bulk of
   confusing failures users hit.

Runner-up: **G-C34 - `restrict` aliasing** is a real undefined-behaviour trap
but its correct fix (drop `restrict` or add alias analysis) is medium effort.

---

### What was verified vs. not

- Verified by execution: every "C fails" / "PY BUG" claim in sections E-I was
  reproduced with the probe scripts and gcc diagnostics quoted above.
- Verified by reading + probes: the missing-subsystem claims (sections A-D).
- Not checked: runtime numerical accuracy beyond `test_runtime.c`'s
  assertions, the benchmark harness (`bench/`), and platform behaviour other
  than Windows/MinGW. `xl_runtime.h` was compiled only through generated
  programs, not by running `test_runtime.c`.
