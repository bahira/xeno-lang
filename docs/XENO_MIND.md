# XENO-MIND v3

Unified, MIT clean-room System-2 & verifiable-edge stack shipped in `bahira/xeno-lang`.
Every primitive runs locally on CPU or freestanding 0-import WASM32 SIMD128 with zero external runtime dependencies in the core `xl-mind` CLI.

Interactive demos: [`docs/xeno_qubo_solver.html`](xeno_qubo_solver.html) · [`docs/xeno_se3_planner.html`](xeno_se3_planner.html) · [`docs/xeno_mind_demo.html`](xeno_mind_demo.html) · [`docs/xeno_receipt_verifier.html`](xeno_receipt_verifier.html) · [`docs/playground.html`](playground.html) · MCP guide: [`docs/MCP.md`](MCP.md) · Lean 4 proofs: [`proofs/XenoMind.lean`](../proofs/XenoMind.lean)

## Architecture

| Layer | Files | Purpose |
| :--- | :--- | :--- |
| **Unified CLI & zero-dep API** | `xlc_core/mind.py`, `xl_mind.py` | Bare Python 3.10+ stdlib facade (`xl-mind info\|doctor\|qubo\|tans\|lie\|se3\|pot`), `.so` cache under `<tempdir>/xl_mind_cache` |
| **Trained adaptive loop** | `runtime/xl_mind_loop.h`, `notebooks/xeno_mind_trained.py` | Fused `CertStop-K` Cauchy-Schwarz halting + GPR-only `tANS-11` lag-XOR sterile-cycle breaker (`XL_MIND_HALT_CERTSTOP=1`, `XL_MIND_HALT_CYCLE_TANS=2`, `XL_MIND_HALT_MAX_STEPS=3`) |
| **Exact / LNS QUBO solver** | `runtime/xl_qubo_bnb.h`, `runtime/xl_qubo_decomp.h`, `notebooks/xeno_qubo_scale.py` | Exact B&B (`N<=32`), exact multi-component split (`N<=256`, `certified=1` iff all `|C|<=32` finish), honest monotone Exact-Block LNS (`certified=0` for coupled `|C|>32`) |
| **Isometric Lie transport** | `runtime/xl_lie_so3.h`, `notebooks/xeno_lie_latent.py` | FP64/FP32 `Block-SO(3)` Rodrigues + 2-half invertible RevNet coupling (`norm_ratio=1.0`) |
| **Certified SE(3) + QUBO planner** | `runtime/xl_se3_planner.h`, `notebooks/xeno_se3_planner.py` | Hybrid discrete-continuous SE(3) contact scheduler compiling to exact QUBO B&B + norm-preserving `Block-SO(3)` latent transport (`xl-mind se3`, MCP `xl_mind_plan_se3`) |
| **GPR-only entropy halting** | `runtime/xl_tans11.h`, `notebooks/xeno_tans_halting.py` | Framed `XT11` 8-lane `tANS-11` codec (`-mno-sse -mno-mmx`, `0` FP/SIMD ops) |
| **Verifiable WASM32 PoT v2** | `examples/proof_of_thought_v2_wasm.xl`, `docs/assets/xeno_pot_v2.wasm`, `docs/xeno_mind_demo.html` | Pure-XL FIPS 180-4 SHA-256 weight/transcript commitment, exact algebraic `y_m61` witness, dual Fiat-Shamir challenges `(r1, r2) ∈ F_{2^61-1}*`, dual Freivalds |
| **Neuro-symbolic local agent** | `notebooks/xeno_neuro_agent.py` | `XLQ8HModel` (`Q8H-VNNI`) + `xlvks-v2` `Q4-SPEAR` COW KV-fork + `xl_qubo_bnb.h` exact tool-call |

## Quick Start (`xl-mind`)

```bash
xl-mind info --json
xl-mind doctor --json
xl-mind qubo --input problem.json --json                 # exact (n<=32) or --decomp (n<=256)
xl-mind tans --check-trace trace.json --threshold 0.35 --json
xl-mind lie --dim 64 --steps 100 --scale 0.08 --json
xl-mind se3 --scenario quadruped_gait --horizon 12 --json
xl-mind pot --wasm docs/assets/xeno_pot_v2.wasm --tamper none --json
```

## Three Concrete Use Cases

1. **Local CPU neuro-symbolic agent (0 GPU)**: prefill a shared system prompt once with `Qwen/Qwen3-0.6B` (`Q8H-VNNI`), save an `xlvks-v2` `Q4-SPEAR` snapshot (`6.08×` file compression, `7.53×` KV pack), fork in `O(1)` COW (`41.78 us`), and delegate hard binary decisions (`portfolio`, `placement`, `scheduling`) to `xl_qubo_bnb.h` (`90/90` certified, `0.722 ms` mean, `< 5 ms` max at `NQ=24`).
2. **Auditable client-side micro-AI (`14.6 KiB` WASM)**: `docs/assets/xeno_pot_v2.wasm` runs with `0` imports and SIMD128 in Node/browser, producing a FIPS 180-4 SHA-256 + dual `M61` Freivalds Proof-of-Thought (`24.28 us`/prove, `67.76 us`/verify) that rejects `96/96` forgery and adaptive-replay attacks (`0` false accepts).
3. **CPU System-2 latent reasoning lab**: train a compact `MicroXLTransformer` (`149,824` params) matching `XLModel`, export straight to C99 (`max_abs_diff=1.93e-5`), and run `CertStop-K` + `tANS-11` lag-XOR halting (`0/768` false cycle halts, sterile 2/3-cycles broken at `step=2/3`).

## Verified Metrics (`v3` + `v2`)

| Pillar | Key Verified Numbers | Honest Caveats |
| :--- | :--- | :--- |
| **Trained `CertStop-K` + `tANS-11`** (`tests/test_mind_trained.py`) | `26.47s` CPU train (1T); C99 vs PT `1.93e-5`, `32/32` argmax; fused vs Python `k_mismatch=0`, **`1.90×`** (`310.5 us` vs `591.2 us`); val-calibrated `alpha=8.0`: `H1=0.984 (1.03)`, `H2=0.977 (2.03)`, `H3=0.969 (3.10)`, `OOD4=0.883 (4.04)` vs fixed `K=6` (`0.812 / 0.789 / 0.859 / 0.820`); strict CS `alpha=1.0`: `H1..H3 mean=0.880`; `0/768` false cycle halts; 2/3-cycles intercepted @ `step=2/3` (`10 B`, ratio `0.15625`) | `alpha_cert=8.0` is empirical (strict CS `alpha=1.0` reported separately). `OOD H5/H6` under `CertStop-K` (`0.391 / 0.227`) trail fixed `K=6` (`0.594 / 0.336`). `xl_tans11_compress()` internally allocates scratch; `v2.7.0` adds zero-malloc `xl_tans11_{compress,decompress}_with_scratch` APIs |
| **QUBO Scaling** (`tests/test_qubo_decomp.py`) | Multi-component `NQ=64` (`4×16`) & `NQ=128` (`8×16`, `6×20+8`): **`9/9` `certified=1`**, `0.275 ms` mean, `max_err=2.27e-13`, `+33.48` vs greedy. Dense `NQ=64/128`: **`6/6` honest `certified=0`**, strictly monotone (`3.581 ms` mean, `+1.78` vs warm start, `+4.49` vs independent `py_ls16`, `+49.58` vs greedy, `max_cond_err=2.49e-14`) | Single-trajectory LNS on 2 frustrated dense spin-glass seeds trailed an independent RNG seed `py_ls16` (`-3.30`, `-2.42`); exact global optimality is strictly limited to components `|C| <= 32` |
| **WASM32 PoT v2 Fiat-Shamir** (`tests/test_wasm_pot_v2.py`) | **`14,632 B`**, **`0` imports**, `SIMD128=True`; SHA-256 KAT bit-exact (`7/7` single-block, `3/3` `8192 B` weights, `256/256` `588 B` transcripts vs `hashlib.sha256`); **`256/256`** honest pass (FP32 err `<= 7.15e-7`); **`96/96`** forgery/replay rejected (`0` false accepts); **`24.28 us`/prove**, **`67.76 us`/verify** | Proves exact quantized `y_m61 = W_emb_q · hn_q (mod 2^61-1)` over `F_{2^61-1}^2` (soundness error `<= 1/M61^2`); not a general-purpose ZK-SNARK |
| **Neuro-Symbolic Agent** (`tests/test_neuro_agent.py`) | 90-instance offline benchmark (`portfolio`/`placement`/`scheduling`, `NQ=16/20/24`): `bnb` **`90/90` cert & feasible** (`0.722 ms` mean, `4.734 ms` max @ `NQ=24`) vs `greedy 0/90`, `ls16 37/90` exact opt (`beats_bnb=0`). Live `Qwen/Qwen3-0.6B` (`Q8H-VNNI 4T`): `1.50 GB → 633 MB`, `xlvks-v2` `Q4-SPEAR` **`6.08×`** file ratio (`kv_pack=7.53×`, `k_cos=0.99955`, `v_cos=0.99620`), `O(1)` COW fork **`41.78 us`**, decode `37.27 / 3.98 / 36.68 tok/s` | The `Qwen3-0.6B` prompt includes the target JSON schema line (`3/3` direct JSON). `placement` decode hit a transient 4-vCPU contention spike (`3.98 tok/s`) during parallel verification |
| **`xl-mind` CLI** (`tests/test_xl_mind_cli.py`) | `7/7` pass in bare Python (zero NumPy); `doctor ok: true` across all 6 headers + `xeno_pot_v2.wasm` + WASM toolchain | Requires a C compiler on `PATH` (and `node` for live WASM PoT verification) |

### Earlier v2 Highlights (`d55e9b8`)
- `CertStop-K` fused XL micro-bench (Gaussian weights): `5.73×` latent-cert (`107.21 us` vs `613.97 us`), `2.82×` E2E.
- `QUBO B&B` `NQ=24` (`16.77M` states): `10/10` cert, `5.898 ms`, `98.71%` pruned.
- `Block-SO(3) RevNet`: FP64 parity `0.0`, `K=500` drift `7.19e-14`, `401.1 ns/step` (`norm_ratio=1.0` vs Residual `37.55×`); Lyapunov chaos sweep logged for `scale=0.50..0.80`.
- `tANS-11` GPR-only: `0` FP/SIMD ops, `177.18 MB/s` @ `64 KiB`, lag-XOR sterile-cycle AUROC **`1.000`** (vs `L2-delta 0.426`).
- `PoT v1` WASM: `8,525 B`, `0` imports, `2.657 us`/thought, `0.840 us`/verify.

## MCP Server (`xl-mind-mcp`, zero-dep stdio `2025-06-18`)

Pure Python 3.10+ stdlib server (`xlc_core/mcp_mind.py`, `xl_mind_mcp.py`, also `xl-mind mcp`) supporting NDJSON and `Content-Length` framing, batch arrays, and notification suppression.

```bash
xl-mind-mcp --self-test     # handshake + 15 tools + templates + depth guard + NQ=4 check
xl-mind mcp-config          # print client JSON config
```

```json
{
  "mcpServers": {
    "xl-mind": {
      "command": "xl-mind-mcp",
      "args": []
    }
  }
}
```

- **21 tools in `2.9.0`**: `xl_mind_info`, `xl_mind_doctor`, `xl_mind_solve_qubo`, `xl_mind_optimize_vertical`, `xl_mind_verify_receipt`, `xl_mind_tans_compress`, `xl_mind_tans_decompress`, `xl_mind_tans_cycle_check`, `xl_mind_lie_rollout`, `xl_mind_pot_verify`, `xl_mind_plan_se3`, `xl_mind_check_xl`, `xl_mind_verify_wasm`, `xl_mind_verify_chain`, `xl_mind_conformal_predict`, `xl_mind_tropical_solve`, `xl_mind_symplectic_sim`, `xl_mind_compile_inequality`, `xl_mind_diff_receipts`, `xl_mind_fmt_xl`, `xl_mind_optimize_csv`.
- **5 resources + 2 URI templates in `2.9.0`**: `xl-mind://info`, `xl-mind://doctor`, `xl-mind://headers`, `xl-mind://lean-proofs`, `xl-mind://receipt-schemas` (`xl-mind://header/{name}`, `xl-mind://stdlib/{mod}`).
- **6 prompts in `2.9.0`**: `neuro_symbolic_qubo_audit`, `verifiable_edge_scorer`, `se3_motion_audit`, `conformal_calibration_audit`, `tropical_path_proof`, `symplectic_drift_check`.
- **Sandbox flags**: `--allow-tools`, `--read-only`, `--no-exec` restrict MCP execution surface.
- **Registry manifests**: [`mcp-server.json`](../mcp-server.json), [`smithery.yaml`](../smithery.yaml) (stdio `xl-mind-mcp`).

## Auditable Verticals & SE(3) Receipts (`xlc_core/verticals.py`, `xl-mind vertical|se3`)

Bare Python 3.10+ stdlib wrappers producing canonical sorted-JSON SHA-256 receipts (`xl.mind.vertical.receipt.v1`, `xl.mind.score.receipt.v1`, and `xl.mind.se3.receipt.v1`) with honest `certified` propagation and optional RFC 8032 Ed25519 signatures:

```bash
xl-mind vertical portfolio --input portfolio.json --json
xl-mind vertical portfolio --input receipt.json --verify --json
xl-mind se3 --scenario quadruped_gait --horizon 12 --receipt --json
```

Domains: `portfolio` (return vs covariance risk, cardinality, `max_per_sector >= 1` via exact binary slack-bit cardinality encoding, conflict pairs), `placement` (priority, pairwise cost, anti-affinity), `scheduling` (coverage, fatigue, conflicts), `score_verifiable_edge` (0-import WASM PoT v2 receipt), and `plan_se3_receipt` (`xl.mind.se3.receipt.v1` hybrid SE(3)+QUBO contact schedule receipt).

## License
SPDX-License-Identifier: MIT (clean-room).
