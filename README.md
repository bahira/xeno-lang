# XL - Xeno-AI Language

[![CI](https://github.com/bahira/xeno-lang/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-lang/actions/workflows/ci.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25120894-blue.svg)](https://doi.org/10.5281/zenodo.25120894)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Site-1f6feb?logo=github)](https://bahira.github.io/xeno-lang/)
[![Tests](https://img.shields.io/badge/pytest-598%20passed%20%7C%207%20skipped-3fb950.svg)](#v200-upgrade)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/bahira/xeno-lang/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/xl-lang.svg)](https://pypi.org/project/xl-lang/)
[![C99](https://img.shields.io/badge/output-C99-lightgrey.svg)](#)
[![kernels](https://img.shields.io/badge/benchmark-79%20kernels-brightgreen.svg)](https://github.com/bahira/xeno-lang/blob/main/bench/kernels.xl)
[![parity](https://img.shields.io/badge/parity-79%2F79-brightgreen.svg)](https://github.com/bahira/xeno-lang/blob/main/docs/ci/ci_results_run50789043063_bb5cf07.md)
[![GPU](https://img.shields.io/badge/GPU-CUDA%20%2B%20WGSL-76b900.svg)](https://github.com/bahira/xeno-lang/blob/main/docs/v1.0/T4_GPU_RUN.md)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Sponsor-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

<p align="center">
 <img src="https://raw.githubusercontent.com/bahira/xeno-lang/main/docs/dashboard.svg" alt="XL benchmark dashboard" width="100%">
</p>

A small, statically & dynamically shaped, AI-native language that compiles to C99.
This is **v2.7.0**: modular `xlc_core/` architecture with thin `xlc.py` façade, dynamic shapes (`f32[n]`, `f32[m][n]`) across C99/WASM32/CUDA, 1-command `xlc build --target python|js|cpp|c` (auto-emitting `.d.ts` and C++17 `.hpp`, browser-safe dynamic `node:fs/promises` + `skipped_exports` warning) plus `xlc init|doctor|run|check --json|test|fmt|bench|info|cert`, `--facts` signed `xlc.facts.v1` receipts, `@no_alloc`/`@no_io` capability checks, `@prop` shrinking (`--check-props`, PR #60), `--line-directives`, and `xlc.jit` ([`docs/CLI.md`](https://github.com/bahira/xeno-lang/blob/main/docs/CLI.md), [`docs/API.md`](https://github.com/bahira/xeno-lang/blob/main/docs/API.md)), GPU backend v2.0 (flattened 2D grid-stride, `52/63` `bench/kernels.xl` parallelism, `--auto-2pass`, `--skip-non-void`, CUDA `xl_popcount` + forward declarations, WGSL flattened chained ND indexing, monomorphized generics, WGSL structs & runtime-sized storage), clean-room Algebraic Jewels (Parts 1 & 2) from [`bahira/xeno-algebraic-jewels`](https://github.com/bahira/xeno-algebraic-jewels) across C99, freestanding 0-import WASM32, CUDA, and WGSL (Mersenne-61 Freivalds incl. `freivalds_bf16_matvec_m61` / `freivalds_conv1d_m61` / `freivalds_dist2_m61`, zero-malloc `kulisch92_dot_f64` / `kulisch32_dot_f32` / `welford_mean_f32` / `welford_var_f32`, 0-mul `valuation_rbf_ucut` / `valuation_rbf_keep_f32`, `up_signsafe` / `down_signsafe` / `box_dot_ub` / `box_abs_lb`, `hist_logsumexp_u8`), clean-room stdlib kernels `lib/dice_bole.xl` (DICE PRNG + Bole DeltaNet tree verify/commit) and `lib/anchorkv_dp.xl` (AnchorKV exact DP planner), RFC 8032 Ed25519 + exact-rational Bernstein `@certified("name")` proofs, `xl_lsp` v3.1 + [`editors/vscode/`](https://github.com/bahira/xeno-lang/blob/main/editors/vscode/README.md) snippets, and the zero-CDN interactive [XL v2.1 Studio Playground](https://bahira.github.io/xeno-lang/playground.html) (`xl_unified.wasm` `16,822 B`, `0` imports, live Algebraic Jewels). All v1.8 capabilities remain intact: AVX-512F/DQ/VL/BW + explicit FMA/FMSUB/FNMADD/sqrt/min/max SIMD, 4-way reductions, pure-XL batch loops, `view1d`/`view2d`, `--from-superspear`, `@packed("fitq2"|"exl3")`, `@spear_fast`, `@parallel_det`, `@verify_freivalds`, `@pure`, `@soa`, `@kulisch`, `@warp_reduce`, `@persistent`, CUDA 13.0 (`sm_75/80/90/121` + Graphs), 79-kernel parity/benchmark suite, and tiny decoder-only Transformer with incremental K/V-cache inference.

## Quick start

```
pip install xl-lang                                       # or `pip install -e .` from a checkout
xlc --version                                             # xlc 2.7.0
xlc info                                                  # host SIMD flags, compilers, wasm-ld, node
xlc check myops.xl                                        # type & shape check only
xlc build myops.xl --target python -o out_py/             # .so + .h + zero-dep ctypes .py wrapper
xlc build myops.xl --target js -o out_js/                 # 0-import .wasm + .mjs (loadModule) + .d.ts
xlc build myops.xl --target c -o out_c/                   # standalone C99 + header + manifest
xlc run myops.xl --fn add2 -- 1.0 2.0                     # compile & invoke a single @export kernel
xlc cert verify examples/certified_risk_cert.json         # SHA-256 / Ed25519 Bernstein cert check
xlc tests/smoke.xl -o smoke.c --manifest smoke.json
xlc tests/unified_primitives.xl --target wasm -o xl_unified.wasm
xlc my_ledger.json --from-superspear --target all -o out_dir/
gcc -O3 -mavx2 -mfma -std=c11 -I runtime smoke.c -lm -o smoke
python examples/build.py hello                            # compile, link and run examples/hello.xl
```

Python 3.10+, a C compiler on `PATH`.

### XENO-MIND v3 (`xl-mind` zero-dep CLI + interactive demo)

```bash
xl-mind doctor --json                                     # self-test C99 headers + WASM PoT v2 (< 50 ms)
xl-mind qubo --input problem.json --json                  # exact B&B (n<=32) or decomp/LNS (n<=256)
xl-mind tans --check-trace trace.json --json              # GPR-only tANS-11 sterile-cycle detector
xl-mind lie --dim 64 --steps 100 --scale 0.08 --json      # isometric Block-SO(3) RevNet rollout
xl-mind pot --wasm docs/assets/xeno_pot_v2.wasm --json    # 0-import Fiat-Shamir SHA-256 PoT v2 verify
xl-mind-mcp --self-test                                   # zero-dep stdio MCP 2025-06-18 (11 tools / 3 res / 2 prompts)
xl-mind mcp-config                                        # print Claude/Cursor/Codex JSON config
xl-mind vertical portfolio --input portfolio.json --json  # auditable Ed25519 receipt (portfolio|placement|scheduling)
```

Full reference: [`docs/XENO_MIND.md`](https://github.com/bahira/xeno-lang/blob/main/docs/XENO_MIND.md) · Lean 4 proofs (`0 sorry / 0 axiom`, `97` theorems): [`proofs/XenoMind.lean`](https://github.com/bahira/xeno-lang/blob/main/proofs/XenoMind.lean) · MCP guide & fixtures: [`docs/MCP.md`](https://github.com/bahira/xeno-lang/blob/main/docs/MCP.md) & [`examples/mcp/`](https://github.com/bahira/xeno-lang/tree/main/examples/mcp) · Live 0-CDN demos: [QUBO WASM Solver](https://bahira.github.io/xeno-lang/xeno_qubo_solver.html) · [SE(3)+QUBO Planner](https://bahira.github.io/xeno-lang/xeno_se3_planner.html) · [PoT v2 Demo](https://bahira.github.io/xeno-lang/xeno_mind_demo.html) · [Ed25519 Receipt Verifier](https://bahira.github.io/xeno-lang/xeno_receipt_verifier.html).

### Real Hugging Face checkpoint

XL can import the pinned `shibatch/tiny1m` Llama-family checkpoint, use its
SentencePiece tokenizer and compare the complete 512-logit output against
Transformers/PyTorch. The verified run achieved a maximum absolute error of
`6.91414e-06` and cosine similarity of `0.999999940`.
See [the integration guide](https://github.com/bahira/xeno-lang/blob/main/docs/HF_TINY1M.md) and
[the passing parity workflow](https://github.com/bahira/xeno-lang/actions/runs/49421123055).
Install the optional stack with `python -m pip install -e '.[huggingface]'`.

Incremental Llama KV-cache decoding is available separately:
`python examples/hf_tiny1m_kv.py --prompt "Tom and Jerry are " --new-tokens 16`.
It compares each generated-token logit vector and greedy token with CPU PyTorch,
then reports prefill and steady-state decode latency. See the same integration guide.

#### `Qwen/Qwen3-0.6B` (`QD=2048 != D=1024`, Q8H-VNNI)

`notebooks/models_xl.py` and `notebooks/models_xl_q8h.py` support `QD = NH * HD != D` (with dedicated `cv_b` buffer for hybrid conv+attn models). Verified on 4 vCPU (`torch 2.16.0+cpu`, `transformers 5.27.1`, `SMAX=144`, `ROUNDS=3` median, 12 decode steps from `P=5`, all variants `13/13` greedy exact vs `PT FP32`):

| Backend | Weights (MiB) | Decode (tok/s) | Prefill `P=5 / 32 / 128` (tok/s) | `cos` vs FP32 (`P=5 / 128`) |
|---|---:|---:|---:|---:|
| `PT FP32 4T` | 2273.75 | 13.05 | 38.25 / 116.77 / 260.41 | ref |
| `PT BF16 4T` | 1136.88 | 15.63 | 55.36 / 147.92 / 216.82 | 0.999876 / 0.999931 |
| `XL BF16 4T` | 1136.88 | 25.88 | 74.41 / 204.14 / 254.39 | 1.000000 / 1.000000 |
| `XL Q8H-XL 4T` (`--no-vnni`) | 604.15 | 28.65 | 71.21 / 155.04 / 193.70 | 0.999669 / 0.999812 |
| **`XL Q8H-VNNI 4T`** | **604.15** | **43.41** | **79.65 / 204.41 / 280.31** | 0.999703 / 0.999679 |
| **`XL Q8H-VNNI 4T --omega-lm-head`** | 604.15 (+79.4) | **46.31** | 74.93 / 201.08 / 247.77 | 0.999703 / 0.999679 |

- `.q8h` cache (`604.15 MiB`): `pack=24.65s`, `save=0.68s`, `reload=0.75s` (**`33.07x`** vs pack). Streaming `state_dict_to_q8h()` is bit-exact vs `f32_to_q8h(hf_weights)` while cutting Python peak RAM from `2,950.7 MiB` to **`676.93 MiB` (`-77.1%`)** and pack time `32.28s -> 24.60s`.
- 512-token teacher-forced PPL (`n_pred=511`): `PT FP32` `5.0489` vs **`XL Q8H-VNNI 4T`** **`5.0480`** (`506/511` = `99.02%` top-1 agreement).
- At `P=64`, `XL BF16` (`252.57 tok/s`) slightly edges `XL Q8H-VNNI` (`247.94 tok/s`); both beat `PT FP32` (`179.58`) and `PT BF16` (`190.36`).
- **Pre-RoPE Gauge KV snapshots (`runtime/xl_kv_gauge.h` + `notebooks/xl_kv_snap.py`, `xlvks-v2`, 256-tok passkey `847291`)**:

| Model (raw KV f32) | Variant | Size (ratio) | `K / V` SQNR (dB) | `cos` / `g16` | Passkey |
|---|---|---:|---:|---:|---|
| `Qwen2.5-0.5B` (`6144.0 KiB`) | `q4_spear` post-RoPE naïve | 1092.6 KiB (5.62x) | 17.62 / 20.18 | 0.731440 / 3/16 | FAIL |
| `Qwen2.5-0.5B` | **`q4_spear` Pre-RoPE+FWHT64+zlib** | **810.6 KiB (7.58x)** | **39.35 / 21.17** | **0.997493 / 16/16** | **OK** |
| `Qwen2.5-0.5B` | `q3_gauss` post-RoPE naïve | 900.6 KiB (6.82x) | 8.28 / 13.04 | 0.602172 / 0/16 | FAIL |
| `Qwen2.5-0.5B` | **`q3_gauss` Pre-RoPE+FWHT64+zlib** | **634.2 KiB (9.69x)** | **33.65 / 15.42** | 0.922737 / **16/16** | **OK** |
| `Qwen3-0.6B` (`57344.0 KiB`) | `q4_spear` post-RoPE naïve | 8176.6 KiB (7.01x) | 14.23 / 20.42 | 0.842031 / 1/16 | FAIL |
| `Qwen3-0.6B` | **`q4_spear` Pre-RoPE+FWHT64+zlib** | **7569.4 KiB (7.58x)** | **31.03 / 21.14** | **0.995588 / 16/16** | **OK** |
| `Qwen3-0.6B` | `q3_gauss` post-RoPE naïve | 6384.6 KiB (8.98x) | 4.50 / 14.13 | 0.570049 / 0/16 | FAIL |
| `Qwen3-0.6B` | **`q3_gauss` Pre-RoPE+FWHT64+zlib** | **5919.6 KiB (9.69x)** | **24.76 / 15.39** | 0.944945 / 4/16 | **OK** |
| `Qwen3-1.7B` (`57344.0 KiB`) | `q4_spear` post-RoPE naïve | 8512.6 KiB (6.74x) | 14.67 / 20.47 | 0.349593 / 0/16 | FAIL |
| `Qwen3-1.7B` | **`q4_spear` Pre-RoPE+FWHT64+zlib** | **7580.1 KiB (7.57x)** | **30.57 / 21.04** | **0.989844** / 4/16 | **OK** |
| `Qwen3-1.7B` | `q3_gauss` post-RoPE naïve | 6720.6 KiB (8.53x) | 4.68 / 14.28 | 0.502299 / 0/16 | FAIL |
| `Qwen3-1.7B` | **`q3_gauss` Pre-RoPE+FWHT64+zlib** | **5931.0 KiB (9.67x)** | **24.60 / 15.28** | 0.656824 / 4/16 | **OK** |

#### `Qwen/Qwen3-1.7B` (`1.72B`, streaming `state_dict_to_q8h`)

- Packed directly from native BF16 without allocating theoretical flat `f32` (`6563.47 MiB`): **`q8h=1743.77 MiB`** (`-46.9%` vs BF16 `3281.74 MiB`, `-73.4%` vs FP32), `pack=89.25s`, `py_peak=2034.8 MiB`; `.q8h` cache `save=7.71s`, **`reload=8.37s` (`10.66x` vs pack)**.
- **`XL Q8H-VNNI 4T`** (`13/13` greedy exact vs `PT BF16`, `cos=0.998982..0.999813`): decode **`18.18 tok/s`** vs `PT BF16` `7.06 tok/s` (**`2.58x`**), prefill `P=5/16/32/64/128` **`31.37 / 69.89 / 81.79 / 99.60 / 102.96 tok/s`** vs `PT BF16` `23.77 / 48.53 / 63.48 / 76.08 / 83.38 tok/s` (**`1.23x–1.44x`**).
- `--omega-lm-head` (`+158.23 MiB`, `13/13` greedy exact): `18.08 tok/s` (`-0.5%`, neutral at `1.7B` where the 28 layers dominate LM-head cost).

## Dashboard

Every number below comes from GitHub Actions runs (`ubuntu-latest`, 4 vCPUs, `gcc 15.2.0`), not from this file.

| Metric | Value |
|---|---|
| Benchmark kernels | **79** (77 archived + `online_evict_step` + `decode_hist_softmax_f64`) |
| Parity failures (XL vs the C reference) | **0** (79/79 rows, run `50812888165`) |
| Special-value parity failures | **0** (over 50 float kernels, run `50812888165`) |
| Compiler & library tests (pytest) | **408 passed, 1 skipped** (`tests/test_xlc.py` **65/65**, `verify_codex` **31/31**) |
| Speedup vs C `-O2` (geomean) | **4.98x** (76/79 win — baseline omits `-O3 -mavx2 -mfma -ffast-math`) |
| Speedup vs C at the *same* flags (geomean) | **1.59x** (54/79 win — includes algorithmic/layout diffs in `cref.c`) |
| Speedup vs C++ (same source, g++) (geomean) | **1.59x** (49/79 win) |
| Speedup vs hand-written AVX2 asm (3-kernel subset) | **1.02x** (2/3 win) |
| Speedup vs C native control (geomean) | **5.90x** (77/77 win, archived 77-kernel run `49662063428`; autovectorization disabled via `-fno-tree-vectorize -fno-tree-slp-vectorize`) |
| Median run-to-run spread | **0%** (CI `--rounds 1 --trials 3`, so spread is tautologically 0%; a 3-round Linux Xeon re-run measured **7%** median spread) |

The 79-kernel run is archived verbatim in [`docs/ci/ci_results_run50812888165_e842e85.md`](https://github.com/bahira/xeno-lang/blob/main/docs/ci/ci_results_run50812888165_e842e85.md) (Auto-Improve & Parity Loop run `50812888165`, commit `e842e85`): `dropout_f32` **52.65x**, `fp8_dequant_f32` **31.16x**, `rope_f32` **23.51x**, `gemm_f32` **18.89x**, `decode_hist_softmax_f64` **7.55x** vs C `-O2`; only 3 kernels are below 1.05x (`bf16_unpack_f32` 0.96x, `radix_sort_f32` 0.98x, `multinomial_f32` 1.00x). The push CI run `50811169063` on the same commit measured **5.55x** (78/79) — runner noise, reported rather than hidden. [`docs/RESULTS_50.md`](https://github.com/bahira/xeno-lang/blob/main/docs/RESULTS_50.md) remains the archived 77-kernel table and the source of the native-control row.

> **Reading the speedups honestly:** Most of the gap against C `-O2` (e.g., `dropout_f32` 52.65x vs `-O2`, 1.04x at equal flags) comes from compiler flags (`-O3 -mavx2 -mfma -ffast-math -fopenmp-simd`). Part of the equal-flags geomean (`1.59x` in CI, `1.60x` on a 3-round Linux Xeon re-run) also reflects algorithmic/loop-order differences between `bench/kernels.xl` and `bench/cref.c` (`rope_f32` precomputes sin/cos vs recomputing `powf/cosf/sinf`; `gemm_f32` uses `i-k-j` vs `i-j-k`; `online_softmax_f32` uses 2-pass `exp_fast` vs serial `expf`; `decode_hist_softmax_f64` prunes tails `< e^-28` vs brute force). Genuine `xlc.py` codegen wins at equal flags include `fp8_dequant_f32` (u8->f32 LUT hoisting) and `top_k_f32` / `top_k16_f32` (AVX2 threshold pre-filter); on matched-algorithm scalar/elementwise kernels, XL typically tracks GCC `-O3 -mavx2 -mfma -ffast-math` at ~0.95–1.09x.

See [`docs/RESULTS_50.md`](https://github.com/bahira/xeno-lang/blob/main/docs/RESULTS_50.md), [`docs/ci/2026-12-15_RUNS.md`](https://github.com/bahira/xeno-lang/blob/main/docs/ci/2026-12-15_RUNS.md), [`docs/XPv4_CONTEXT.md`](https://github.com/bahira/xeno-lang/blob/main/docs/XPv4_CONTEXT.md), and the [Interactive Showcase](https://bahira.github.io/xeno-lang/) for full leaderboards, XPv4 retrieval benchmarks, and reproducibility instructions.

### CI proof

Every number above comes from a green run, not from this file. The latest run of each workflow - CI (compiler and library tests, wheel smoke, arm64 NEON), sanitizers (ASan/UBSan on clang and gcc), XL Auto-Improve & Parity Loop, XPv4 Bucket-Factored CI, XENO Synthetic Parity CI, The Sentinel triage and Deploy GitHub Pages - is snapshotted with its run ID, result and step list in [`docs/CI.md`](https://github.com/bahira/xeno-lang/blob/main/docs/CI.md), regenerated by `python docs/ci_runs.py`.

## XPv4 Bucket-Factored x XPv4 (v0.4.1.1)

`runtime/xl_v04_bucket_xpv4.h` implements exact bucket-factored dual-bound retrieval with Freivalds verification over F_{2^61-1}, an AVX2 `vpmaddwd` path, NEON/MSVC portability, a portable mod61 gate and a 3-tier SoA index (super-pages -> chunks -> payload) with Top-K and batch Freivalds. `tests/test_v04_bucket_xpv4.c` checks exact parity against brute force, Top-8 recovery, a rejected 1-LSB tamper, `INT64_MIN` / `INT8_MIN*INT16_MIN` edges, and D=64/D=128. The workflow `XPv4 Bucket-Factored CI` builds with `-Werror` across GCC ASan/UBSan, GCC portable mod61, GCC AVX2 D=64/D=128 and Clang AVX2.

Latest green run `50833217892` (commit `dbfb2c1`, 23s):

| Build (N=16,384 tokens, 1,024 chunks, 8 planted needles) | SoA3 vs brute force | SoA3 vs AoS | Freivalds |
|---|---:|---:|---|
| GCC ASan/UBSan D=64 | 32.6x | 6.8x | PASS |
| GCC portable mod61 D=64 | 39.0x | 4.7x | PASS |
| GCC O3 AVX2 D=64 | 48.9x | 5.1x | PASS |
| GCC O3 AVX2 D=128 | 27.4x | 4.2x | PASS |
| Clang O3 AVX2 D=64 | 41.6x | 5.3x | PASS |

This is a synthetic 16,384-token workload with 8 planted high-SNR needles (and a cold 1-shot BF loop vs 200 warm `SoA3` iterations), not an end-to-end benchmark: pruning gains depend strongly on score distribution. On isotropic uniform `[-1, 1)` vectors at `D=128, N=65,536` (`benchmarks/xpv4_unified_simd_kv_rag.c`), dual-bound pruning drops to **0/256 pages and 0/4,096 chunks pruned (0%)** due to high-dimensional concentration. Local MinGW GCC 15.2.0 on the author's laptop measured 39.4x vs brute force and 8.7x vs AoS (D=64 AVX2); ASan/UBSan and Clang were verified in CI, not locally. See [`docs/CI.md`](https://github.com/bahira/xeno-lang/blob/main/docs/CI.md) for the live snapshot.

## Showcase

### Library demos

Every terminal line below is real output, rendered by `tools/make_showcase.py`.

Gradient descent on a reverse-mode autodiff tape - the tape records `loss = (w*x - y)^2`, sweeps it backwards for the analytic gradient, and the loop descends (`examples/autodiff_demo.xl`):

![Reverse-mode autodiff gradient descent](https://raw.githubusercontent.com/bahira/xeno-lang/main/docs/assets/showcase/autodiff.gif)

The XENO codec - 8 weights per block, one shared exponent, 9 bits per weight instead of 32 (`examples/xeno_demo.xl`):

![XENO codec round trip](https://raw.githubusercontent.com/bahira/xeno-lang/main/docs/assets/showcase/xeno.png)

### Kernel benchmarks

Three kernels every AI stack runs, with charts generated from the measured table ([`docs/showcase/`](https://github.com/bahira/xeno-lang/blob/main/docs/showcase/README.md)):

| Kernel | XL | C `-O2` | XL vs `-O2` | XL vs C at the same flags |
|---|---:|---:|---:|---:|
| `attention_f32` (4 heads x 128 keys x 64 dims) | **245.3 us** | 3.61 ms | **14.73x** | **11.53x** |
| `gemm_f32` (128x128 x 128x128) | **71.8 us** | 1.37 ms | **19.05x** | **19.11x** |
| `softmax_f32` (256 rows x 128) | **14.3 us** | 123.5 us | **8.63x** | **1.10x** |

![attention_f32: XL vs the C baselines](https://raw.githubusercontent.com/bahira/xeno-lang/main/docs/showcase/attention_f32.png)

![gemm_f32: XL vs the C baselines](https://raw.githubusercontent.com/bahira/xeno-lang/main/docs/showcase/gemm_f32.png)

![softmax_f32: XL vs the C baselines](https://raw.githubusercontent.com/bahira/xeno-lang/main/docs/showcase/softmax_f32.png)

Full write-up with the per-build tables and the honest caveats: [`docs/showcase/README.md`](https://github.com/bahira/xeno-lang/blob/main/docs/showcase/README.md).

## GPU: CUDA and WGSL backends

`python xlc_gpu.py module.xl --target cuda|wgsl -o module.cu|module.wgsl` emits the `@export` kernels of a module as GPU kernels:

- elementwise loops become grid-stride loops over the whole launch;
- reductions (one accumulator, `+ * max min`) become shared-memory / workgroup tree reductions with the result broadcast;
- a kernel that cannot be proven parallel keeps an explicit single-thread fallback, named in a comment - never a silent race.

Measured on a Tesla T4 (sm_75, 40 SMs), same XL source compiled to CUDA and to C99, identical inputs, compared element by element - `notebooks/t4_gpu_verify.ipynb`:

| Check | Result |
|---|---|
| reduction kernel (`pack_and_scale`) | **bit-exact**, 64/64 int8 |
| elementwise 128 and 65536 elements | max diff **2.4e-07** and **4.8e-07** |
| elementwise 65536, GPU vs CPU time | **118x - 122x** faster on the T4 |

The generated CUDA is compiled by the real `nvcc` in CI ([`docs/v1.0/GPU_CI.md`](https://github.com/bahira/xeno-lang/blob/main/docs/v1.0/GPU_CI.md)); execution, limits and caveats: [`docs/v1.0/GPU.md`](https://github.com/bahira/xeno-lang/blob/main/docs/v1.0/GPU.md), [`docs/v1.0/T4_GPU_RUN.md`](https://github.com/bahira/xeno-lang/blob/main/docs/v1.0/T4_GPU_RUN.md).

The generated WGSL has a runnable WebGPU demo in `tools/webgpu_demo.html` (bind groups, dispatch, readback, checked against a CPU reference; open it in a WebGPU browser - it prints `ALL PASS`). Its XL source is `tools/webgpu_demo.xl`. The same kernels compiled to C and to WGSL, benchmarked CPU vs GPU at three sizes, are in `tools/webgpu_bench.html` (`python tools/webgpu_sweep.py`; numbers and caveats in [`docs/VERIFIED.md`](https://github.com/bahira/xeno-lang/blob/main/docs/VERIFIED.md) §9): on this laptop's iGPU the elementwise kernel converges to CPU parity as N grows (2.9x slower at 64K, 1.3x at 1M), while the reduction stays 23-37x behind because the WGSL reduction spans a single workgroup - a backend limit (cross-workgroup reduction, #38), not the hardware.

## Language and libraries

- [`docs/LANGUAGE.md`](https://github.com/bahira/xeno-lang/blob/main/docs/LANGUAGE.md): the reference - static & dynamic shapes, structs, heap and strings, shape generics, modules, SIMD codegen, GPU codegen, Algebraic Jewels.
- [`docs/CLI.md`](https://github.com/bahira/xeno-lang/blob/main/docs/CLI.md): v2.0+ CLI reference (`xlc build`, `xlc run`, `xlc check`, `xlc test`, `xlc fmt`, `xlc bench`, `xlc info`, `xlc cert`, and legacy compile flags).
- [`docs/API.md`](https://github.com/bahira/xeno-lang/blob/main/docs/API.md): every function of every library, with real signatures.
- `lib/xeno.xl` (XENO codec, binding `lib/xenopy.py`), `lib/xpv4.xl` (exact top-k retrieval, binding `lib/xpv4py.py`), `lib/tensor.xl`, `lib/autodiff.xl`, `lib/spear.xl`, and `libxl` (`lib/xl.h` + `libxl.a`).
- [`examples/`](https://github.com/bahira/xeno-lang/blob/main/examples/README.md): runnable programs (`python examples/build.py hello`), including SPEAR zero-transcendental autodiff training (`examples/train_spear_fast.xl`: `1.7667 -> 0.0435` loss on 16 samples) and a two-layer decoder-only Transformer with learned positions and incremental K/V-cache decoding checked against NumPy ([`docs/INFERENCE.md`](https://github.com/bahira/xeno-lang/blob/main/docs/INFERENCE.md)).
- [`docs/codegraph/`](https://github.com/bahira/xeno-lang/blob/main/docs/codegraph/README.md): definitions, call edges and the C runtime surface of the compiler.

## Otherwise applied

Applied elsewhere: [omega-inference](https://github.com/bahira/omega-inference) ports its exact integer margin table and acquire to XL and benchmarks them against Python and numpy - see the [report](https://bahira.github.io/omega-inference/) and [`benchmarks/xl/`](https://github.com/bahira/omega-inference/tree/main/benchmarks/xl).

The XL kernels are checked bit for bit against the Python implementation (same margin table, same read counts, same winners), then timed against the pure-Python and numpy paths of the same library (one full run on a loaded machine (ratios move up to 3x with the load), i64-safe regime):

| primitive | d | C | pure Python | numpy | XL kernel | XL vs Python |
|---|---:|---:|---:|---:|---:|---:|
| `certify` | 64 | 32 | 29.2 ms | 2.53 ms | **0.059 ms** | **493x** |
| `certify` | 128 | 64 | 278 ms | 9.13 ms | **0.531 ms** | **524x** |
| `certify` | 256 | 128 | 1,830 ms | 69.5 ms | **4.22 ms** | **434x** |
| `acquire` (3 strategies) | 64/128 | 32/64 | 57 - 1,353 ms | - | **0.53 - 5.9 ms** | **88 - 317x** |
| `envelope_sample` (64 draws) | - | - | 19.8k draws/s | - | **4.75M draws/s** | **241x** |

Read the ratios as orders of magnitude: different languages and call overheads, and the XL SIMD pattern matcher does not vectorize these integer kernels (GCC auto-vectorizes the emitted C instead). Full method, caveats and raw data: [`docs/goal/xl-benchmarks.md`](https://github.com/bahira/omega-inference/blob/main/docs/goal/xl-benchmarks.md) and [`results.json`](https://github.com/bahira/omega-inference/blob/main/benchmarks/xl/results.json).

## Clean-Room Milestones & Fair Benchmark (2026-12-21)

Merged in [PR #48](https://github.com/bahira/xeno-lang/pull/48) (`f58e013`, 6/6 CI workflows green including `cuda-compile`, `sanitizers`, and `XPv4 Bucket-Factored CI`). **133/133** Python tests PASS, `verify_codex` **31/31**.

```mermaid
flowchart LR
  Src["XL Source (.xl)<br/>ternlog.xl / kan.xl"] --> XLC["xlc Compiler v2.7.0"]
  XLC --> C99["C99 + Runtime Dispatch<br/>AVX-512 vpternlogd / AVX2"]
  XLC --> CUDA["CUDA PTX lop3.b32<br/>(__CUDA_ARCH__ >= 500)"]
  XLC --> WGSL["WGSL Compute Helper"]
  XLC --> Tool["PDF Type 4 & GSUB .otf<br/>(888 B, 103 551 inputs/s)"]
```

### `M3` `XL-TERNLOG` & `M10` `XPv4-ADAPTIVE`

| Milestone | Measured Performance | Details |
| :--- | :--- | :--- |
| **`M3` `XL-TERNLOG`** | **`116.43 GSamples/s`** (`22.51 ms`, **`1.74×`** vs scalar `66.87 GS/s`, **`1.14×`** vs AVX2 `102.25 GS/s`) | Runtime-dispatched AVX-512 `vpternlogd` (`256/256 imm8` PASS, `0 B` weights), CUDA PTX `lop3.b32` (`nvcc sm_75` CI), WGSL helper |
| **`M10` `XPv4-ADAPTIVE`** | Needles **`20.5×–43.0×`** (`SOA3`, `98.4–99.7%` pruned); Gaussian/uniform **`0.84×–0.96×`** (`FLAT`) | ABI `0x00040101u`, MD5 `10b5527a...` identical across `xeno`, `xeno-lang`, `SpearVM`; `100%` exact + Freivalds PASS |
| **Wheel (PR #48 baseline; now `v2.1.0`) & Tools** | `xl_gsub_compiler.py`: **`888 B .otf`**, **`103 551 inputs/s`** | Includes `xl_v04_bucket_xpv4.h`, `ternlog.xl`, `kan.xl`, `xenopy.py`, `xpv4py.py`, `build_libxl.py`, `tools/xl_to_pdf_type4.py` |

### Fair Same-Algorithm Benchmark (11 Kernels, 3 Rounds, GCC 13.3 — Geomean `1.36×`)

| Kernel | Speedup vs Equal-Flags C | Kernel | Speedup vs Equal-Flags C |
| :--- | ---: | :--- | ---: |
| `top_k_f32` | **`5.02×`** | `softmax` | `0.98×` |
| `top_k16_f32` | **`3.51×`** | `online_softmax` | `0.97×` |
| `fp8_dequant_f32` | **`1.90×`** | `axpy` | `0.94×` |
| `gemm_f32` (`i-k-j`) | **`1.15×`** | `rope` | `0.93×` |
| `relu` | **`1.02×`** | `silu` | `0.89×` |
| `dot` | `0.98×` | **Geomean (11 kernels)** | **`1.36×`** |

## Persistent Mode XL v2.0 & `XVM v5`

Deadline-driven optimization runtime native to XL (wall-clock deadline, no fixed effort cap), documented in [`docs/PERSISTENT_MODE_AND_XVM_MAP.md`](https://github.com/bahira/xeno-lang/blob/main/docs/PERSISTENT_MODE_AND_XVM_MAP.md):

- **First-class `@persistent(deadline_s)` attribute** (`xlc.py`, default `86400` s): emits `#define XL_PERSISTENT_<FN>_DEADLINE_S` in C99 and `manifest["persistent"]`.
- **10 `@export` native XL C99 kernels** (`tests/persistent_engine.xl`): clock phase machine (`EXPLORE` → `EXPLOIT` → `VERIFY_HARDEN` → `SAFE_LAND` → `STOP`), horizon guard, deterministic UCB1, plateau restart temperature, aging-utility `XVM v5` eviction, strict Pareto acceptance & dominance, risk-adjusted branch scoring, stagnation slope, and budget pacing.
- **`XVMPersistentArena` (`XVM v5`) & safety stack** (`tools/persistent_runner.py`): `zlib` cold slabs with `SHA-256` verified restore and bounded hot RAM (pinned champion immune to eviction), `ParetoFrontierArchive`, exhaustive `FalsifierOracle`, isolated `deepcopy` speculative branch tournament, and `SHA-256` hash-chained JSONL WAL (`verify_wal_chain` / `resume_from_journal`).

Reproduce: `pytest tests/test_persistent_mode.py -v` (`12/12 PASS`) and `python tools/persistent_runner.py --demo --deadline 0.25s`.

### State-Gated Model Specializer (`c63975a`)

Clean-room governance workflow inspired by `arXiv:2612.25603v2`:

- **4 `@export` native XL kernels** (`tests/specializer_gates.xl`): `spec_stage_gate_i32`, `spec_select_metric_i32`, `spec_baseline_retain_f64`, and `spec_route_strategy_i32` (exact `f64` ratios avoiding `xlc.py`'s `f` literal suffix).
- **Pipeline & adversarial gates** (`tools/state_gated_specializer.py`, `tests/test_state_gated_specializer.py`): `StateGatedPipeline` locked by disk SHA-256 artifacts, `EvidenceGroundingAuditor`, `BaselineRetentionGate`, `check_entity_disjoint`, and 3-persona `AdversarialPersonaHarness` (`17/17` attacks blocked). `26/26` pytest PASS (`14` specializer + `12` persistent); Shift-Left `errors=0 warnings=0`.

### `SimpleLoop` XL Runtime, Autotuner & PDL Profiler (`7b77e49`)

Clean-room looped-LLM compiler/runtime tooling inspired by `fscdc/SimpleLoop`:

- **6 `@export` native XL kernels** (`tests/loop_runtime.xl`): `loop_depth_prefix_active_i32`, `loop_state_ckpt_rows_i64`, `loop_depth_head_choose_i32`, `loop_curriculum_prob_f64`, `loop_rank_override_i32`, and `loop_pdl_exclusive_us_f64` (zero warnings under `gcc -O2 -shared -fPIC -Wall -Wextra -Werror`).
- **Python runtime** (`tools/loop_autotuner.py`, `tests/test_loop_runtime.py`): DP-synchronized SHA-256 `(seed, step, micro)` `DepthPolicy` family (`Fixed`, `Uniform`, `Categorical`, `PoissonLognormal`, `Curriculum`, `Schedule`, `RankOverride`, `parse_depth_spec`), `probe_hardware`, `AutotuneCache` keyed by hardware fingerprint + ABI `0x00040101u` (explicit args always override), `PDLCriticalPathProfiler`, and `ScaleRLTConsistencyGate`. `38/38` pytest PASS; Shift-Left `errors=0 warnings=0`.

### Unified Single-Source Primitives (`@packed`, `@warp_reduce`, `@kulisch`, CUDA Graphs & `wasm32 -msimd128`)

Single `.xl` source compiled simultaneously to **CPU C99** (AVX-512/AVX2/NEON/scalar), **freestanding 0-import `wasm32 -msimd128`**, **CUDA** (with optional **`--cuda-graph`**), and **WGSL**:

- **`@packed([fmt])`**: `__attribute__((packed))` structs (`raw|xbt1|tcq8|b243|int4`, rejects `@packed`+`@align`) and built-ins `b243_pack5`, `b243_unpack`, `int4_pack2`, `int4_lo`, `int4_hi`, `bf16_to_f32`, `f32_to_bf16`.
- **`@warp_reduce([16|32])`**: CUDA `__shfl_down_sync` (full-warp `0xffffffffu` or half-warp masks) + compact cross-warp shared-memory reduction; deterministic chunked tree reduction on CPU/WASM.
- **`@kulisch`**: compiler-automated Ogita-Rump-Oishi TwoSum + TwoProd (`fma`/Veltkamp split on WASM32, `__dadd_rn`/`__fadd_rn` on CUDA, `volatile`-hardened under `-ffast-math`). Composes with `@warp_reduce` via `(sum, comp)` pair shuffles.
- **`--cuda-graph` (`xlc_gpu.py` / `xlc.py --target cuda --cuda-graph`)**: emits `xl_graph_<name>_{t,capture,replay,destroy}` + module `xl_graph_pipeline_{begin,end,replay,destroy}` with `CUDART_VERSION >= 12000` guard.
- **Freestanding `wasm32 -msimd128` (`--target wasm` / `--target all`)**: zero-stdlib C99 + `<wasm_simd128.h>` (`wasm_f32x4_*`), bump allocator (`xl_wasm_alloc`/`xl_wasm_reset`), and built-in binary check asserting **`imports == 0`** (`tests/unified_primitives.xl` -> `16,822 B`, `imports=0`, `has_simd128=True`).

```bash
python xlc.py tests/unified_primitives.xl --target all --host --cuda-graph -o out/ --manifest out/manifest.json
python xlc.py tests/unified_primitives.xl --target wasm -o out/unified.wasm   # 0-import wasm32 -msimd128
python tests/test_unified_targets.py -v
```

## Honest Limits

- **WGSL reduction backend (`#38`)**: default single-workgroup reduction stays 23–37× slower than CPU on integrated GPUs; opt-in `--auto-2pass` enables cross-block/workgroup 2-pass reductions in `xlc_gpu.py`.
- **CI runner noise & equal-flags comparisons**: single-round CI reports `0%` spread tautologically; 3-round Linux Xeon re-runs measure `~7%` median spread. See the caveats above under [Dashboard](#dashboard).
- **`spear_fast` vs `xl_exact`**: pure-ALU `spear_fast_*` activations are algebraic approximations (e.g. shifted ReLUs in `XVM v4`), not drop-in bit-exact replacements for `libm` / `xl_exact`.
- **Persistent Mode / Specializer / Loop Autotuner outer loops**: the exported decision, eviction, gate, checkpoint, and PDL kernels execute in XL-compiled C99 via `ctypes`, while orchestration, JSON cache persistence, `zlib` slab storage, and JSONL WAL/artifact I/O run in Python stdlib.

## `v2.0.0` Upgrade

Modular `xlc_core/` refactor + thin `xlc.py` façade, dynamic shapes (`f32[n]`, `f32[m][n]`), 1-command `xlc build` (`python`/`js`/`c` with browser-safe dynamic `node:fs/promises` + `skipped_exports` warning), `xlc run|check|test|fmt|bench|info|cert`, `--facts` signed `xlc.facts.v1` receipts, `@no_alloc`/`@no_io` capability checks, `@prop` shrinking (`--check-props`, PR #60), `--line-directives`, `xlc.jit`, GPU backend v2.0 (`LoopAnalyzer` 2D grid-stride, `--auto-2pass`, `--skip-non-void`, CUDA `xl_popcount` + forward declarations, WGSL structs/helpers + flattened chained ND indexing), clean-room Algebraic Jewels Parts 1 & 2 (`bahira/xeno-algebraic-jewels`) across C99/WASM32/CUDA/WGSL, RFC 8032 Ed25519 + exact-rational Bernstein certs, `xl_lsp` v3 + `editors/vscode/`, CI `nvcc`/`naga`/`v2.0` gates, and zero-CDN XL v2.0 Studio playground (verified 2026-12-28, Linux x86_64, GCC 13.3 / Clang 18.1.3 / `wasm-ld` 18.1.3 / Node 22.23.5):

| Check / Metric | Measured Result |
| :--- | :--- |
| `XL_REQUIRE_WASM=1 pytest -q` | **`408 passed, 1 skipped, 30 subtests passed`** (`137.71s`) |
| `tests/test_xlc.py` / `bench/verify_codex.py` / `tests/test_facts_and_capabilities.py` | **`65/65 OK`** (`11.945s`) / **`31/31 PASS`** / **`7/7 OK`** |
| `bench/run_bench.py --trials 3 --rounds 1 --no-native` | **`0/79` parity fails, `0/50` special fails**; `74/79` (`5.47x`) vs `-O2`, `54/79` (`2.31x`) vs equal-flags, `64/79` (`2.50x`) vs C++, `1/3` (`1.15x`) vs asm |
| `bench/kernels.xl` GPU void parallelism | **`21/63` → `52/63`** (`5` inherently serial kernels kept safely serial; `--skip-non-void` emits `63` CUDA kernels; CUDA `xl_popcount` + forward decls mock `g++17` clean; WGSL chained ND flattened with zero `][`) |
| `examples/bench_certified_risk.py` (exact Bernstein `tanh`, `[-1.5, 1.5]`, deg 15) | **`PASS`**, `sup_bound = 1.5341400000000005e-06`, `1024/1024` parity, `xl_kulisch = 126.0` (`err = 0.0`), **`72.9x`** vs Python (`21.58 us` vs `1573.49 us`, `47,454,895 rows/s`) |
| `docs/assets/xl_unified.wasm` | **`16,822 B`**, **`imports: 0`**, `has_simd128: true` (12 kernels incl. Algebraic Jewels) |
| C sanitizers (`-std=c11 -O2 -Wall -Wextra -Werror`) | `test_runtime.c`, `test_v04_bucket_xpv4.c`, `test_plato.c` PASS (GCC ASan+UBSan & Clang, **no `-Wno-parentheses-equality`**) |
| Header macro-hygiene (`xl_runtime.h`) | PASS GCC (`-DA,-DB,-DC,-DD,-DK,-DQ,-DU,-DW`) & Clang (`-DC,-DD,-DK,-DQ,-DU,-DW`) |
| Wheel (`xl_lang-2.1.0-py3-none-any.whl`) + isolated venv | `xlc info` (`2.1.0`), `xlc build --target python`, `--target js` (`imports: 0`, Node `loadModule`), `xlc run`, `xlc fmt`, `xlc bench`, `xlc.jit` |
| `notebooks/models_xl.py` + `models_xl_q8h.py` (`Qwen/Qwen2.5-0.5B-Instruct`, 4-vCPU Xeon Platinum 8581C, `ROUNDS=3`) | **`XL Q8H-VNNI 4T`** (`int8` + `FWHT-64` + host-dispatched `vpdpbusd`, **`500.8 MiB`**, `.q8h` SHA-256 cache `load=2.84s` = `8.5x` pack): decode **`19.31 ms/tok` (`51.79 tok/s`, C-loop `52.54 tok/s`)** (**`1.85x`** XL BF16, **`2.92x`** PT BF16 4T, **`3.28x`** PT FP32 4T); opt-in **`--omega-lm-head`** (`+69.55 MiB`, 21 A/B runs): **`18.699 ms/tok` (`53.48 tok/s`, min `17.938 ms/tok`, `1.040x`)**, `96.89%` pruned, exact match; prefill **`55.44`/`90.20`/`126.77`/`207.50`/`400.23 ms`** (`P=5..128`); `13/13` greedy match, `cos=0.999621650`, C-binary 512-tok **`PPL=8.7335`** (`505/511` top-1 vs FP32 `8.7367`; `XL BF16 4T`: `942.3 MiB`, `cos=1.000000000`, `max \|xl-hf\| = 2.289e-05`) |
| `Q8HOmegaHead` / `xl_quad_mmr.h` / `MoEExpertPager` / `Freivalds OS CSPRNG` | **`Q8HOmegaHead`** FP32 exact: `top-1` **`6.753 ms` (`1.72x`)**, `top-5` **`6.448 ms` (`1.80x`)**, `0/5.47M` violations; **`DISK_SVD`** `r=8`: **`159/768` blocks** (`2.35x` vs `SEP_BALL`, distinct `QUAD_MMR4`); **`MoEExpertPager`** (`Qwen2.5-0.5B` BF16 tiles): `zlib_bp` `0.7081`, `hit_rate=0.8701`, strict `7.0 MiB` LRU + M61 tamper check; OS CSPRNG default seeding (`seed==0`) + `xeno.freivalds.bf16.receipt.v1` + Clang `#pragma STDC FP_CONTRACT OFF` |
| Downstream consumer: [`bahira/Vaektor`](https://github.com/bahira/Vaektor) (`b1892ff`) | `xl/vaektor_swarm_f32.xl` (`@export @no_alloc @no_io`) compiled by XL v2.1.0 to 0-import WASM32 SIMD128 (`docs/vaektor-xl-simd.wasm`), WGSL `@compute @workgroup_size(64)`, and `--facts` JSON (`xl/vaektor_swarm_f32.facts.json`) |

## `v1.8.0` Max-Perf Activation & Pure-XL Batch Loops

Auto-activated host AVX-512F/DQ/VL/BW (`XL_AVX512=0` / `XL_AVX2=0` overrides), explicit FMA/FMSUB/FNMADD/sqrt/min/max intrinsics, 4-way multi-accumulator single-`sum`/`max` reductions, `default_c_flags()` (`-fno-finite-math-only` when `fast_math=True`), CUDA SFU + warp-shuffle tail, WASM32 `-mbulk-memory`, and zero-FFI-crossing batch kernels (Xeon 2.0 GHz AVX-512, GCC 13.3):

| Benchmark | BEFORE (`v1.7.0`) | AFTER (`v1.8.0`) | Delta |
| :--- | ---: | ---: | ---: |
| `loop_pdl_exclusive` (`1000×32`) | `433.797 ms` | **`15.878 ms`** | **`27.32×`** |
| `loop_depth_prefix` (`1000×8`) | `84.980 ms` | **`17.205 ms`** | **`4.94×`** |
| `persistent_tournament` (`1000×8`) | `24.406 ms` | **`7.045 ms`** | **`3.46×`** |
| `dot(4096)` microbench (IEEE) | `1.673 µs` | **`1.259 µs`** | **`1.33×`** |
| `xenopy` `262k` encode / decode | `2.492` / `0.804 ms` | **`2.294` / `0.705 ms`** | **`1.09×` / `1.14×`** |
| `79`-kernel `run_bench.py` vs equal-flags C | `46/79` (`1.63×`) | **`55/79` (`2.56×`)** | `0` parity / `0` special fails |
| `79`-kernel `run_bench.py` vs asm subset | `2/3` (`0.99×`) | **`3/3` (`1.45×`)** | `dot_f32` `2.01×` vs AVX2 asm |

Honest trade-off: `-fno-finite-math-only` preserves `0/79` parity under AVX-512F by avoiding glibc finite-only libmvec drift on `rope_f32`/`rope_backward_f32`, which slows `softmax_scaling_large_f32` (`334.7 → 693.5 µs`) and `rope_f32` (`18.4 → 57.1 µs`); on small/medium Transformer shapes on this 2.0 GHz Xeon, `XL_AVX512=0` measured faster (`med-4L`: `1.149 ms` AVX2 vs `1.376 ms` AVX-512F).

## XENO Ecosystem

| Repository | Role | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Ecosystem Observatory Hub & Top 10 `M1`–`M10` Portal | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16` codec, `XPv4-ADAPTIVE`, `XENO-PTE`, `XENO-LAZARUS`, CUDA `sm_75+`, Lean 4 | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL` v2.7.0 AI-native language → C99 / AVX-512F+FMA / WASM32 / CUDA 2D / WGSL | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent compressed VFS (`LD_PRELOAD` / Win32 IAT), `XENO-PTE`, `XENO-LAZARUS`, `XVM` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-64` & `SPUR-TERNLOG` W^X JIT, `SPUR-KAN`, `XPv4` | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP`, `H264-BIPRED-CNN` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Certified minimax kernels (Bernstein + exact rational) & `KILO-PDF` `/FunctionType 4` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel decoding `XENO` containers (`xeno_core.h`) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |

---

## Enterprise Support & Custom Kernel Compilation

Need custom C99 / AVX2 / NEON code generation, domain-specific AI primitives, or zero-materialization GEMV/XPv4 pipelines tailored to your hardware?

- **Custom Compiler Backends & Kernels:** Bespoke SIMD code generation and parity-verified C99/AVX2/NEON runtime integration.
- **Inference & Retrieval Optimization:** End-to-end latency tuning paired with [XENO](https://github.com/bahira/xeno) lossless BF16 compression.

**Inquiries & Sponsorship:** Reach out via [GitHub Issues](https://github.com/bahira/xeno-lang/issues) or support open-source development on [Ko-fi](https://ko-fi.com/bahira).
