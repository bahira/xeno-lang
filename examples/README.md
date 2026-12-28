# XL examples

Each example is a small `.xl` program compiled and run with the repo's own
compiler and libraries:

```sh
python examples/build.py hello
```

`build.py` stages the example and a copy of `lib/*.xl` in a temporary
directory outside the repository (`$TMPDIR/xl_examples_build` by default, or
the path passed to `--out DIR`), compiles with `xlc`, links with gcc and runs
it.

| Example | Shows |
|---|---|
| `hello.xl` | `const`, a record passed by value, `print`, an owned `str`, a `for` loop, a ternary |
| `tensor_demo.xl` | `import tensor`: shape-generic elementwise ops, reductions, softmax and a 2-D matmul |
| `autodiff_demo.xl` | `import autodiff`: a tape, `ad_backward`, and gradient descent on `(w*x - y)^2` |
| `train_mlp.xl` | `import autodiff`: a 2-layer MLP `[8,4] -> [4,16] -> relu -> [16,1]` trained end to end on the tape with Adam (loss 4.61 -> 1.55); the optimizer is written in XL |
| `train_spear_fast.xl` | `import autodiff`: zero-transcendental tiny-dataset MLP (`16` samples) using `ad_spear_sigmoid` + Adam (loss `1.76671827 -> 0.0435107872` in CI/tests) |
| `nn_quant_demo.xl` | `import nn`, `import quant`: dynamic RMSNorm, RoPE, SwiGLU, stable softmax, and IEEE f16 / bf16 / int8 / int4 round trips |
| `xeno_demo.xl` | `import xeno`: the XENO codec round trip (9 bits/weight) with the measured error |
| `xpv4_demo.xl` | `import xpv4`: branch-and-bound top-k over a 1024 x 64 database, 15 of 16 pages pruned, checked against brute force |
| `spear_demo.xl` | `import spear`: shape-generic softmax, log-sum-exp and the Pareto exp surrogate |
| `certified_risk_scorer.xl` | `@certified("tanh")` Bernstein risk scorer (`score_batch_certified` + dynamic `score_batch_dyn`) and `@kulisch` exact portfolio PnL (`bench_certified_risk.py`) |
| `tiny_gpt.xl` | A two-layer decoder-only Transformer with learned positions, RMSNorm, causal attention, SwiGLU, full prefill and incremental KV-cache decode |

The Tiny1M Llama examples are driven by Python harnesses rather than `build.py`:
`llama_tiny1m.xl` + `hf_tiny1m.py` compare full-prefill logits against
PyTorch for `shibatch/tiny1m`, and `llama_tiny1m_kv.xl` + `hf_tiny1m_kv.py` run
batched prefill (`forward`) followed by incremental KV-cache decode, with the
same PyTorch parity check.

Run the inference showcase from the repository root:

```sh
python examples/tiny_gpt_infer.py --prompt 1,3,7 --steps 5
python tests/test_gpt_forward.py
```

The tiny GPT uses deterministic synthetic weights by default. It demonstrates
XL compilation, the exported C ABI, prefill/decode parity and K/V cache
indexing; it is not a pretrained model and does not claim language quality.
