# Plato's Key in XL

An experiment: can the "Plato's Key" concept from `xpv4-plato-d128` and
`xpv4-plato-telepathy` live inside the XL language itself? Yes - it is now
three XL kernels in `bench/kernels.xl`, checked against the C reference and
against the true key in `tests/test_plato.c`.

## The concept

Two frozen models (a donor and a receiver) have latent spaces related by
`b = s R a`, with `R` orthogonal and `s > 0`. The key `(R, s)` is fitted on a
few hundred anchor pairs by the orthogonal Procrustes polar factor (Higham
iteration `R <- (R + R^-T)/2`) with `s = trace(R^T M) / ||A||_F^2`, `M = B A^T`.
Because `<q_B, s R k_A> = <s R^T q_B, k_A>`, the receiver's query is mapped
with the adjoint, the donor index is queried unchanged, and only the retrieved
value is mapped back.

## The XL kernels

| kernel | what |
|---|---|
| `plato_fit_f64(R, A, B) -> f64` | `M = B A^T`, 40 Higham iterations (each a Gauss-Jordan inverse), returns `s` and writes `R` |
| `plato_adjoint_f64(out, R, q, s)` | `out = s R^T q` (receiver query into the donor space) |
| `plato_transfer_f64(out, R, v, s)` | `out = s R v` (donor value back into the receiver space) |

The inverse is a helper (`plato_inv`), not an exported kernel. `D = 128` and
512 anchors match the C source.

## Experiment: does the fit recover the true key?

`tests/test_plato.c` builds the same synthetic problem as the C repo: a
random orthogonal `R_true`, `s_true = 1.85`, anchors `b = s_true R_true a +
0.02 noise`, then checks the XL result:

```
s   XL=1.850087  C=1.850087  true=1.85000
max|R_XL - R_C|=0.000e+00   orth_err=1.890e-12   adjoint_id_err=4.974e-14
query alignment cos=0.999992   control (no adjoint)=0.03783
RESULT: PASS
```

XL recovers `s` to 5e-5, the fitted `R` is orthogonal to 1.9e-12, the adjoint
identity holds to 5e-14, and the adjoint-mapped query aligns with the true one
at 0.999992 (0.038 without the adjoint). XL and the C reference agree bit for
bit on this build.

## Benchmark (53 kernels, short run, this laptop)

From a `--trials 3 --rounds 2` run (median run-to-run spread 19%):

| kernel | XL ns | C -O2 ns | C same flags ns | vs -O2 | vs same flags | vs C++ |
|---|---:|---:|---:|---:|---:|---:|
| `plato_fit_f64` | 275,785,600 | 988,081,700 | 240,690,400 | 3.58x | 0.87x | 0.95x |
| `plato_adjoint_f64` | 12,187 | 26,417 | 10,389 | 2.17x | 0.85x | 0.89x |
| `plato_transfer_f64` | 10,986 | 39,950 | 10,094 | 3.64x | 0.92x | 0.88x |

Honest reading: XL wins big against plain `-O2` C, and is at or slightly
behind C when C gets the same `-O3 -mavx2 -mfma -ffast-math` flags. The fit is a
276 ms call dominated by 40 serial matrix inversions - there is little to
vectorize, and the margin is within this machine's noise (90% spread on the
fit). No claim of a win over optimized C.

## Reproduce

```powershell
python xlc.py bench\kernels.xl -o kernels.c --manifest kernels.json   # 53 kernels
python tests\test_xlc.py                                             # includes the Plato check
python bench\run_bench.py --trials 3 --rounds 2 --no-native          # all 53 kernels
```

## Honest limits

- The anchors are synthetic (a known random orthogonal matrix plus noise),
  not real model hidden states. This is a clean recovery, not evidence of
  cross-model telepathy.
- The fit runs in f64 like the C original; the production XPv4 kernel is
  int8-quantized.
- The timing margin at equal flags is inside the noise on a 2-core laptop.
