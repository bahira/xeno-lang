# M4: structs and record types (issue #2)

Status: done in this worktree. `python tests/test_xlc.py` -> **Ran 41 tests ... OK**
(34 before, 7 new struct tests).

## Design

XL records are fixed-size value types, lowered to plain C structs.

```xl
struct Vec2 { x: f32 y: f32 }
struct Particle { pos: Vec2 mass: f32 history: f32[4] }
```

Pipeline changes, all in `xlc.py`:

| Stage | Change |
|---|---|
| AST | `TypeRef.ptr`, `Type.ptr`, `Field`, `AddrOf`, `StructDecl` |
| Parser | `struct Name { field: type ... }` at top level; `&T` in a type; `.field` postfix; prefix `&` expression |
| Checker | `Checker.structs` (field name -> `Type`); struct resolution before functions; field access, address-of, pointer rules; structs rejected where C would not compile |
| Codegen | `typedef struct T { ... } T;` before functions; struct/pointer `ctype`; `{0}` for a zero record; `p->x` for field access through a pointer |

Semantics:

- **Pass by value**: a record parameter/return/local is `T` in C; assignment is
  C struct assignment (array fields are copied too).
- **Pointer for mutation**: `&T` is `T *`; `&lvalue` is the only way to make one
  (`&p`, `&a[i]`, `&p.pos`). Field access through it auto-dereferences.
- **Nested records** and **arrays of records** fall out of the existing type
  representation (`base` is the struct name, `dims` the array shape).
- **Declaration before use**: a field may only name an earlier struct. This
  keeps every record a complete C type and makes recursive records impossible.

## Checker rules (also in docs/LANGUAGE.md)

- Field access requires a record; an array must be indexed first; an unknown
  field is an error naming the struct.
- Records are not numbers: arithmetic, bitwise, ordering, logical, ternary,
  math builtins, casts, compound assignment and `==`/`!=` on record values are
  rejected, so `if p { }` needs `p != 0`.) Pointer equality is allowed, pointer arithmetic is not.
- `&` needs an lvalue, cannot take a whole array; pointer-to-pointer and
  pointer-to-array are unsupported.
- Record arguments must match exactly (same name and pointer-ness); arrays of
  records match by shape.
- Zero `let` of a record emits `T v = {0};`.

## Tests added (tests/test_xlc.py)

`test_struct_codegen`, `test_struct_nested_and_array_fields`,
`test_struct_pass_by_value_and_return`, `test_struct_pointer_param`,
`test_struct_array`, `test_struct_errors` (12 negative cases), and
`test_struct_end_to_end_gcc` (generated C compiled with
`gcc -std=c11 -O2 -Wall -Wextra -Werror` and executed, checking the value 17).

## What was verified

- The full suite (41 tests) is green on this machine, including the gcc
  end-to-end struct test.
- Generated C for nested structs, array fields, pointer params, record arrays
  and record returns was inspected and compiled by gcc.
- Existing 34 tests were green before the change and after it (no regression
  in the array/scalar paths).

## What was not verified / residual risk

- The 50-kernel bench was not rebuilt (bench/ is out of scope here and no
  bench kernel uses structs). The manifest still has no `ptr` key: an exported
  function with a `&T` parameter would not be understood by the bench driver.
- No struct literals, methods, generics, unions, inheritance, self-referential
  records or pointer arithmetic. `&T` fields are representable but a record
  cannot point to itself or a later type.
- Struct values are copied by C assignment; for large records that is a real
  copy (no move or reference optimization).
- Pointer lifetime is unchecked, as in C: returning `&local` would be UB; only
  the type rules are enforced.
