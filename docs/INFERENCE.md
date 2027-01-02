# Transformer & Q8H inference in XL

This repository ships two inference paths:

1. **Tiny GPT demo (`examples/tiny_gpt.xl`, `examples/tiny_gpt_infer.py`)** — a
   deliberately small, deterministic 32-token decoder-only Transformer used to
   exercise XL's end-to-end ABI and KV-cache inference path with zero PyTorch
   dependency.
2. **Real Hugging Face decoder runner (`notebooks/models_xl.py`, `notebooks/models_xl_q8h.py`)** —
   compiles decoder checkpoints (e.g., `Qwen/Qwen2.5-0.5B-Instruct`,
   `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, and hybrid conv+attention `Lfm2`)
   to native C99 shared libraries with `f32`, `bf16`, and quantized `q8h`
   (int8 + block-FWHT Hadamard) backends.

## 1. Tiny GPT inference demo (`examples/tiny_gpt.xl`)

### Architecture

- Vocabulary: 32 token IDs
- Context: 8 positions
- Width: 32, 2 attention heads, 2 decoder blocks
- Learned token and position embeddings
- Pre-norm RMSNorm, causal attention, SwiGLU MLP, residual connections
- Full-sequence prefill that populates caller-owned K/V caches, followed by incremental decode

### Run

From the repository root, with Python 3.10+, NumPy, and GCC installed:

```sh
python -m pip install numpy
python examples/tiny_gpt_infer.py --prompt 1,3,7 --steps 5
python tests/test_gpt_forward.py
```

The runner compiles `examples/tiny_gpt.xl` to C99, builds a temporary shared
library, performs prompt prefill in one pass through the exported `forward`
function (which fills the per-layer K/V caches), then generates greedily with
`decode` on the same cache.

For custom weights, pass a NumPy `.npy` file containing a contiguous float32
vector of exactly 22,944 values in the documented flat layout (`--show-layout`).
Default synthetic weights do not produce meaningful natural language.

### Correctness contract

`tests/test_gpt_forward.py` compares both the full-prefix `forward` path and
the incremental cached `decode` path against an independent float64 NumPy
implementation at every prefix length from 1 through 8. This catches causal
masking, positional embedding, attention scaling, residual, MLP, and cache
indexing regressions.

## 2. Hugging Face checkpoints & Q8H CPU inference (`notebooks/models_xl.py`, `notebooks/models_xl_q8h.py`)

`notebooks/models_xl.py` lowers full Hugging Face causal-LM configs (RMSNorm,
RoPE, GQA attention with `QD != D`, optional `qk_norm`, optional biases, tied
embeddings, and hybrid `conv`/`attn` layers) into specialized XL/C99 shared
libraries. `notebooks/models_xl_q8h.py` adds symmetric `int8` quantization in
the unnormalized Sylvester Walsh-Hadamard (`FWHT-64`) basis with SHA-256
verified `.q8h` caches, host-dispatched `AVX-512 VNNI` (`vpdpbusd`) and
portable `AVX2` kernels (auto-fallback `use_vnni > use_avx2 > scalar`,
`XL_AVX2=0` opt-out), weight-reusing tiled GEMM prefill, and opt-in
`--omega-lm-head` Split-4bit LM-head pruning.

### Run

```sh
# Self-test against NumPy reference (no download, no torch)
python notebooks/models_xl.py --self-test

# Real Hugging Face checkpoint with Q8H + SHA-256 cache + OpenMP
python notebooks/models_xl.py --hf Qwen/Qwen2.5-0.5B-Instruct \
    --dtype q8h --q8-group 64 --q8-cache qwen25_05b.q8h --openmp --threads 4 --gen 12
```

Supported CLI flags include `--dtype {f32,bf16,q8h}`, `--q8-group`, `--q8-cache`,
`--no-vnni`, `--omega-lm-head` (requires `--dtype q8h`), `--hf-tiny`,
`--openmp`, `--threads`, and `--gen`.

### Measured `Qwen/Qwen2.5-0.5B-Instruct` CPU results

Measured on a 4-vCPU Intel Xeon Platinum 8581C (CPU-only, 4 threads, Q8H `g=64`):

| Metric | Value | Notes |
| --- | --- | --- |
| Prefill (`XL-VNNI`, `T=64..128`) | `341.8–373.9 tok/s` | `1.50×` (`T=64`) / `1.38×` (`T=128`) vs PT-BF16 (best of 5) |
| Prefill (`XL-AVX2`, `T=64..128`) | `275.0–282.6 tok/s` | `1.20×` (`T=64`) / `1.05×` (`T=128`) vs PT-BF16 (best of 5) |
| Decode (`Q8H-VNNI` + `--omega-lm-head`) | `53.48 tok/s` | `18.699 ms/tok` median (min `17.938 ms/tok`, `21` interleaved A/B runs; standard `Q8H-VNNI`: `51.79 tok/s`) |
| Weight RAM | `-60.8%` weight RAM | Site ledger figure; raw `g=64` `.q8h` footprint is `500.8 MiB` (`-46.9%` vs `942.3 MiB` BF16, `-73.4%` vs `1,884.6 MiB` FP32; `--omega-lm-head` adds `+69.55 MiB`) |
| Accuracy / parity | Exact argmax match, `cos >= 0.999605` | vs PT-BF16/FP32 across prefill backends |

### Honest scope notes

- `examples/tiny_gpt.xl` / `examples/tiny_gpt_infer.py` remains a standalone
  32-token synthetic correctness/ABI showcase; it does not load tokenizers or
  Hugging Face checkpoints directly.
- Hugging Face checkpoint loading lives in `notebooks/models_xl.py` and
  `notebooks/models_xl_q8h.py` and requires the optional `[huggingface]` extras
  (`torch`, `transformers`, `safetensors`, `huggingface_hub`, `sentencepiece`,
  `numpy`). The core `xlc` compiler remains zero-dependency.
- The prefill throughput numbers above are single-host Xeon Platinum 8581C
  4-thread best-of-5 measurements (note: `PT-FP32 T=128` showed high run
  variance: best `387.7 ms`, median `489.0 ms`).
- `XLQ8HModel` targets local CPU inference and research parity, not general
  GPU/distributed serving (see also [`docs/HF_TINY1M.md`](HF_TINY1M.md)).
