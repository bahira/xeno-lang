# M5: heap allocation and strings (issue #1)

Status: done in this worktree. `python tests/test_xlc.py` -> **Ran 47 tests ... OK**
(41 before, 6 new heap/str tests).

Issue acceptance: an allocator exposed as a builtin, a `str` type with concat
and compare, one end-to-end test in `tests/`. All three are delivered.

## Design

XL keeps its static-shape model: the heap is a raw byte buffer and a `str` is
an immutable byte slice. Both are plain C values, lowered without a runtime
object model.

```xl
let buf: &u8 = alloc(n)   // uint8_t * buf = malloc(n)
buf[i] = u8(i)           // (buf)[i] = ...
free(buf)                // free(buf)

let c: str = str_concat("hi", " there")
if c == "hi there" { }    // xl_str_eq
str_free(c)              // release the owned buffer
```

Pipeline changes, all in `xlc.py`:

| Stage | Change |
|---|---|
| Lexer | `"..."` token (raw body, escapes decoded later), `"` punctuation; `str` added to `BASE_TYPES` |
| AST | `StrLit` |
| Parser | string literal primary; `str` is a base type usable anywhere a type is |
| Checker | `str`/heap-pointer predicates; heap indexing `p[i]`; `alloc`/`free`/`str_*` builtins; casts to/from `str` rejected; a per-block dead-variable set for use-after-free |
| Codegen | `xl_str` C type; `xl_str_lit((const uint8_t *)"...", len)`; `malloc`/`free`; `xl_str_*` calls; `==`/`!=` on str desugar to `xl_str_eq`; `{0}` for a zero str |

Runtime (`runtime/xl_runtime.h`):

```c
typedef struct xl_str { const uint8_t *data; size_t len; bool owned; } xl_str;
```

plus `xl_str_lit`, `xl_str_len`, `xl_str_eq`, `xl_str_cmp`, `xl_str_concat`
(malloc + memcpy, NUL-terminated), `xl_str_free` (frees only when owned, so a
literal is safe to pass).

## Ownership rules (XL has no GC and no lifetimes)

- `alloc(n)` returns `&u8`, or NULL when malloc fails. `free(p)` is `free`.
- The caller owns every allocation: exactly one `free` per `alloc` on every path.
- `str` literals are static and never freed. `str_concat` returns an owned str
  that must reach `str_free`. `str_free` on a literal is a no-op.
- The checker enforces the cheap, local cases only:
  - `free` of a non-heap value (scalar, `str`, `&T` not from `alloc`) is an error.
  - After `free(p)`, any use of `p` in the same block is an error until `p` is
    reassigned or rebound.
  - double free is therefore caught as a use after free.
- Aliases, branches and returns are not tracked: freeing through one alias and
  using another is the programmer's responsibility, exactly as in C.

## Checker rules (also in docs/LANGUAGE.md)

- `str` is not a number: arithmetic, ordering, bitwise, ternary, math builtins
  reject it. `==`/`!=` between two str is allowed; mixed str/number is not.
- A str is not indexable, not addressable, and cannot be cast to or from
  anything.
- A heap pointer (`&u8`) indexes with exactly one index and yields `u8`; it is
  not an array (no shape, no array parameter matching) and has no pointer
  arithmetic or pointer casts.
- `alloc` takes an integer count; `str_*` take str arguments; arity is checked.

## Tests added (tests/test_xlc.py)

- `test_heap_alloc_free_codegen`: malloc/free/index C output.
- `test_heap_errors`: 8 negative cases (free of i32, of `&S`, use after free,
  double free, pointer arithmetic, float count, pointer cast, `&f32` mismatch).
- `test_str_codegen`: concat/len/eq/cmp/free C output, `==` desugaring.
- `test_str_literal_escapes`: escape decoding, byte length, bad escape,
  unterminated literal.
- `test_str_errors`: 12 negative cases (arithmetic, indexing, non-str args,
  arity, ordering, free, address-of, cast, condition, ternary, unary, min).
- `test_heap_strings_end_to_end_gcc`: generated C compiled with
  `gcc -std=c11 -O2 -Wall -Wextra -Werror`, executed, checks 1111
  (concat equality + length + compare + a byte-sum over a malloc'd buffer).

## What was verified

- Full suite green on this machine (47 tests), including the new gcc
  end-to-end heap/string test and the existing runtime/struct/plato tests.
- Generated C inspected by hand and compiled warning-free under `-Werror`.
- Error messages for each rejected construct were exercised by the tests.

## What was not verified / residual risk

- Use after free is only tracked linearly in one block: through an alias,
  across branches (a free in one branch), after a loop body, or across a
  function call it is not detected.
- `alloc` is untyped bytes: there is no `alloc` of `f32`/records and no
  reinterpreting cast, so typed heap storage is unsupported. Use a fixed-size
  array local for typed data.
- Leaks are not diagnosed: a `str_concat` result that never reaches
  `str_free` (or an unfreed `alloc`) leaks silently.
- `str_concat` failure on OOM returns an empty non-owned str instead of
  aborting; the bytes are lost.
- No bounds checks on `p[i]` (as in C), no string formatting, no `str` in
  const expressions, no slices or substrings.
- The manifest records a `str` parameter as `base: "str", array: false`; a
  bench driver that only knows numeric bases would need updating if a kernel
  ever exported one (none does today).
