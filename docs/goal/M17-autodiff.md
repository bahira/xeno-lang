# M17 - Automatic differentiation (issue #9)

Status: done for the parts XL can express today.

## Issue

> Acceptance
> - reverse mode over the tensor stdlib
> - gradcheck against finite differences

## What was implemented

`lib/autodiff.xl` is reverse-mode AD over `lib/tensor.xl`. It `import tensor`
and reuses the stdlib's forward math (`tensor_add`, `tensor_mul`,
`tensor_matmul`, `tensor_sum`, `tensor_relu`, `tensor_softmax`); the tape only
adds recording and the vector-Jacobian products.

### The tape

```xl
const ADCAP: usize = 64          // tape nodes (fixed capacity)
const ADNONE: usize = 4294967295  // "no node": a failed push, never a valid index
const OP_LEAF: u32 = 0           // + ADD, MUL, MATMUL, SUM, RELU, SOFTMAX

struct ADNode {
  op: u32
  a: usize          // first parent
  b: usize          // second parent (ADNONE for unary ops)
  val: Tensor       // forward value
  adj: Tensor       // accumulated adjoint
  saved: Tensor     // op-specific saved value (softmax: its output)
}

struct Tape { n: usize nodes: ADNode[ADCAP] }
```

`ADCAP` is a constant for the same reason `TCAP` is: a record is a fixed-size
value and XL heap pointers are `&u8` byte buffers with no pointer cast, so a
dynamically grown array of records cannot be built (see "What XL cannot
express").

Invariant: a node's parents always have a smaller index (nodes are appended in
forward order), so the reverse sweep visits every node after its children and an
adjoint update never aliases the adjoint it reads. `ad_mul` relies on this for
`a * a` (both parents are the same node): it reads the saved forward values,
never the adjoints it writes.

### Exported surface

| Op | Signature | Backward rule |
|---|---|---|
| `ad_leaf` | `(t, x: &Tensor) -> usize` | seed of a variable |
| `ad_add` | `(t, a, b) -> usize` | `da += dy`, `db += dy` |
| `ad_mul` | `(t, a, b) -> usize` | `da += dy*b`, `db += dy*a` |
| `ad_matmul` | `(t, a, b) -> usize` | `dA = dC B^T`, `dB = A^T dC` (f64 accumulation) |
| `ad_sum` | `(t, a) -> usize` | broadcast the scalar adjoint to every element |
| `ad_relu` | `(t, a) -> usize` | `da += dy` where the input was `> 0` |
| `ad_softmax` | `(t, a) -> usize` | `dS = S * (dY - sum(dY * S))` per row |
| `ad_backward` | `(t) -> void` | zero adjoints, seed the last node with 1, sweep down |
| `ad_value` / `ad_grad` | `(t, i, out: &Tensor) -> bool` | read a node's value / gradient |

Every op that cannot be recorded returns `ADNONE` instead of corrupting the
tape: tape full, a shape mismatch, or an out-of-range node index. `ad_backward`
zeroes all adjoints first, so it is repeatable on the same tape.

## Tests

`tests/test_autodiff.py` compiles `lib/autodiff.xl` with `xlc.compile_path`,
links the generated C with a hand-written driver, and runs it.

The driver, for six graphs, builds the analytic gradient (record the scalar
loss, `xl_ad_backward`, read the leaf adjoints) and the central finite
difference gradient (`eps = 1e-2`, perturb one element, re-run the forward graph
on a fresh tape), and fails when the worst *relative* error is `>= 1e-4`:

| Graph | Loss | Worst rel. error |
|---|---|---|
| add | `sum(a*b + a)` | 2.2e-5 |
| mul | `sum((a*a) * b)` | 2.9e-6 |
| matmul | `sum(A(3x4) * B(4x5))` | 1.8e-5 |
| relu | `sum(relu(a + b))` | 9.5e-7 |
| softmax | `sum(softmax(a) * b)` | 4.1e-6 |
| chain | `sum(softmax(relu(A(2x3)*B(3x3) + W(2x3))))` | 6.0e-6 |

The driver also checks the error paths: `ad_add` rejects `2x3 + 3x4` and
accepts `2x3 + 2x3`; `ad_matmul` rejects `3x4 * 2x3` and accepts `2x3 * 3x4`;
`ad_sum` rejects an out-of-range node; `ad_leaf` rejects a `17x16 = 272 > TCAP`
tensor; the tape accepts exactly `ADCAP` nodes and rejects the next one.

The Python side parses the hex-float gradients and re-checks AN vs NUM for all
12 leaf gradients independently of the C tolerance (worst < 1e-4). numpy is not
required.

Results on this worktree:

- `python tests\test_autodiff.py` -> **1 test, OK**.
- `python tests\test_xlc.py` -> **57 tests, OK** (no regression; no compiler
  change was needed).

The finite-difference error is dominated by f32 round-off in the forward
pass (the stdlib accumulates matmul/sum in f64, but the perturbation and the
tangent values are f32), which is why `eps` is 1e-2 and the tolerance 1e-4
rather than machine epsilon.

## What XL cannot express (documented, not silently skipped)

- **Dynamic tape growth**: `Tape` is `ADNode[ADCAP]` with `ADCAP = 64`. There is
  no growable array of records: `alloc` returns `&u8`, there is no pointer cast,
  and a record is a fixed-size value. A larger tape means raising `ADCAP`
  (and it is a stack/record value, so it is copied by value like `Tensor`).
- **Gradients of heap-allocated tensors**: tensors are fixed-capacity records
  (`Tensor`, `TCAP = 256`), not owning views of a heap buffer, so the gradients
  are records too. There is no autodiff through `alloc`/`free`.
- **Higher-order gradients**: the backward pass reads `val`/`saved` and writes
  `adj` as plain floats; adjoints are not themselves tape nodes, so there is no
  gradient-of-gradient. A double pass would need the backward rules recorded on
  the tape.
- **Control flow that depends on values**: `ad_relu`'s mask is saved implicitly
  (`val > 0`), which is correct for a fixed forward run, but a graph whose
  branch depends on a gradient (not just a value) is not expressible.
- **Arbitrary user functions**: the tape only knows the seven recorded ops. To
  differentiate a new function it must be written in terms of them (or a new op
  plus its backward rule added to `ad_backward_node`).
- **Non-scalar seeds / Jacobian-vector products**: `ad_backward` seeds the last
  node with 1 (a scalar loss). A general seed vector would just be writing
  `adj` before the sweep, but there is no API for it yet.
- **Empty tensors**: like the tensor stdlib, ops assume a non-empty extent.

## Risks

- The driver re-declares the C layout of `ADNode`, `Tape` and `Tensor` by hand
  (there is no generated header). `offsetof`/`sizeof` `_Static_assert`s guard
  every field offset, so a reorder or size change fails at compile time.
- `Tape` is large (`64 nodes * 3 Tensor`s = ~200 KB) and copied by value like
  any record: pass `&Tape`, never a `Tape` by value, or the copy dominates.
- `ad_*` ops mutate the tape in place; the returned index must be checked
  against `ADNONE` before use. The driver does, but nothing in XL forces it.
- Finite differences agree with the analytic gradient only away from `relu`'s
  kink; the checks use inputs where the kink is not crossed.
- The test builds without `-ffast-math`; the AD math uses the same f64
  accumulation as the stdlib, but that combination was not exercised here.
